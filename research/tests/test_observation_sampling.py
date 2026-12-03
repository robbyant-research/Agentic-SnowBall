"""Same public robot channels as native capture, with zero camera/physics calls."""
import ast,copy,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from snowball.deployment import DEPLOYMENT_ROOT
from archive_fixtures import require_robodojo

require_robodojo()

from snowball.observation_sampling import sample_proprioception,finite_snapshot


class ObservationSampling(unittest.TestCase):
    def environment(self):
        robots=[SimpleNamespace(type='target',robot_type='arm',arm_name=a+'_arm',
            gripper_name=a+'_gripper',ee_type='gripper',gripper_scale=[0,.044],gripper_move={'sign':sign})
            for a,sign in [('left',1),('right',-1)]]
        control=SimpleNamespace(prev_control=[{'left_ee_joint_state':{'position':[.005,.003]},
            'right_ee_joint_state':{'position':[.04,.04]}}])
        class Manager:
            robot_list=robots;target_arm_nums=2;control_manager=control
            def get_joint(self,*,robot,env_idx_list):return {0:np.arange(6,dtype=np.float32)*.1}
            def get_real_endpose(self,*,robot,env_idx_list):return {0:np.array([.2,.3,.9,1.,0,0,0])}
            def get_end_effector_real_val(self,*,robot,env_idx_list):return {0:np.array([.005,.003],dtype=np.float32)}
            def restore_name(self,key):return key.removesuffix('_ee_joint_state')+'_gripper'
            def get_robot_by_gripper_name(self,name):return next(r for r in robots if r.gripper_name==name)
        def forbidden(*a,**kw):raise AssertionError('No camera, full observation or physics call allowed')
        return SimpleNamespace(robot_manager=Manager(),get_obs=forbidden,render=forbidden,step=forbidden)

    def test_native_state_semantics_match_without_rendering(self):
        env=self.environment();observation,fingers=sample_proprioception(env,7,instruction='public task')
        source=(DEPLOYMENT_ROOT / 'RoboDojo/env/observation_manager/obs_manager.py')
        tree=ast.parse(source.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ObsManager')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='get_obs')
        namespace={'np':np,'deepcopy':copy.deepcopy}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),str(source),'exec'),namespace)
        native=SimpleNamespace(num_envs=1,instruction=['public task'],collect_freq=25,
            camera_manager=None,capture_manager=None,robot_manager=env.robot_manager,
            robot_cfg={'joint_states':True,'world_ee_state':True})
        expected=namespace['get_obs'](native,[0])[0]['state']
        self.assertEqual(set(expected),set(observation.state))
        for key in expected:np.testing.assert_array_equal(expected[key],observation.state[key])
        self.assertEqual(observation.images,{});self.assertEqual(observation.step,7)
        self.assertEqual(observation.extra['capture_mode'],'proprioception_only')
        self.assertNotAlmostEqual(float(fingers['left'][0]),observation.state['left_ee_joint_state'][0])

    def test_missing_or_nonfinite_telemetry_is_not_replaced_by_commanded_pose(self):
        for value in (np.full(6,np.nan),np.zeros(5)):
            env=self.environment();env.robot_manager.get_joint=lambda **kw:{0:value}
            with self.assertRaises(ValueError):sample_proprioception(env,0,instruction='task')

    def test_actual_native_command_conversion_and_actuator_readback_share_units_and_direction(self):
        import yaml
        from snowball.execution import opened_grip_invalidations
        root=(DEPLOYMENT_ROOT / 'RoboDojo')
        cfg=yaml.safe_load((root/'Assets/Robots/x5/robot_config.yml').read_text())
        namespace={'np':np,'deepcopy':copy.deepcopy,'print':lambda *a,**k:None}
        tree=ast.parse((root/'src/eval_client/eval_env.py').read_text())
        method=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='take_action_batch')
        control=ast.parse((root/'env/robot_manager/control_manager.py').read_text())
        meta=next(n for n in control.body if isinstance(n,ast.ClassDef) and n.name=='MetaControl')
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method,meta],type_ignores=[])),'native_channel_methods','exec'),namespace)
        for sign in (1,-1):
            env=self.environment();manager=env.robot_manager;mapped={}
            for robot in manager.robot_list:
                robot.gripper_scale=cfg['gripper_scale'];robot.gripper_move={**cfg['gripper_move'],'sign':sign}
            manager.process_name=lambda name:name.replace('_arm','_arm_joint_state').replace('_gripper','_ee_joint_state')
            manager.get_robot_obs_name=lambda:list(mapped)
            manager.control_manager.push=lambda ids,seqs:mapped.update(seqs[0][0])
            env.physx_monitor_enabled=False;env.num_envs=1;env.take_action_cnt=[0];env.step_lim=999;env.end_flag=[False]
            env.validate_action_dict=lambda action:None;env.get_action_type=lambda action:'joint'
            env.process_control_info=lambda info,idx:[info];env.have_empty=lambda ids:True
            env.reward_manager=SimpleNamespace(step=lambda **kw:None);env.is_episode_end=lambda:False
            previous=None
            for value in (0.,0.,1.,1.,.5,.5,.1,.1,.3,.3,0.):
                action={key:np.full(size,value if 'ee_joint' in key else 0.,dtype=np.float32)
                    for arm in ('left','right') for key,size in ((arm+'_arm_joint_state',6),(arm+'_ee_joint_state',1))}
                namespace['take_action_batch'](env,[action],[0])
                # A converged public actuator sensor isolates conversion semantics from physical tracking.
                manager.get_end_effector_real_val=lambda robot,env_idx_list:{0:np.asarray(mapped[robot.arm_name.removesuffix('_arm')+'_ee_joint_state']['position'])}
                manager.control_manager.prev_control[0]=namespace['MetaControl'](mapped).get_action(manager,0)
                observation,_=sample_proprioception(env,0,instruction='channel test')
                for arm in ('left','right'):self.assertAlmostEqual(observation.state[arm+'_ee_joint_state'][0],float(np.float32(value)),places=12)
                if previous is not None:
                    changes=opened_grip_invalidations(action,'receipt',before={'state':previous.state},
                        attachment={a:{'state':'visually_supported'} for a in ('left','right')})
                    self.assertEqual(bool(changes),value>old_value,(sign,old_value,value,previous.state))
                previous=observation;old_value=value

    def test_fault_snapshot_marks_unknown_without_inventing_zero(self):
        cleaned,paths=finite_snapshot({'q':np.array([1.,np.nan,np.inf]),'missing':None})
        self.assertEqual(cleaned,{'q':[1.,None,None],'missing':None})
        self.assertEqual(paths,['.q[1]','.q[2]'])

    def test_unknown_binding_readback_fails_closed_and_comparison_uses_native_clip(self):
        from snowball.execution import opened_grip_invalidations
        supported={'left':{'state':'visually_supported'}}
        for invalid in (None,[],[np.nan],[np.inf],[1e300],[0.,1.]):
            with self.assertRaises(ValueError):opened_grip_invalidations({'left_ee_joint_state':[1.]},'receipt',
                before={'state':{'left_ee_joint_state':invalid}},attachment=supported)
        for command in (None,[],[np.nan],[np.inf]):
            with self.assertRaises(ValueError):opened_grip_invalidations({'left_ee_joint_state':command},'receipt',
                before={'state':{'left_ee_joint_state':[0.]}},attachment=supported)
        for command,readback,expected in ((2.,1.,{}),(2.,0.,{'attachment:left':'receipt'}),(-1.,0.,{})):
            self.assertEqual(opened_grip_invalidations({'left_ee_joint_state':[command]},'receipt',
                before={'state':{'left_ee_joint_state':[readback]}},attachment=supported),expected)


if __name__=='__main__':unittest.main()
