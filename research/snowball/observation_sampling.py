"""Public robot telemetry without camera rendering, scene state or evaluator reads."""
from __future__ import annotations
import copy
import numpy as np
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.types import Observation


def sample_proprioception(environment,policy_step,*,instruction):
    """Same robot channels as ObsManager.get_obs, plus its existing finger sensor.

    ee_joint_state preserves the native normalized actuator reading, including
    its clipping/interpolation. It is NOT the measured finger displacement.
    No get_obs/render/camera/physics-step call is made here.
    """
    manager=environment.robot_manager;index=0;state={};fingers={}
    for robot in manager.robot_list:
        if robot.type!='target':continue
        arm=robot.arm_name.removesuffix('_arm')
        if robot.robot_type!='arm':raise ValueError('Proprioception sampling requires the configured arm embodiment')
        state[robot.arm_name+'_joint_state']=np.asarray(manager.get_joint(robot=robot,env_idx_list=[index])[index]).copy()
        state[arm+'_ee_pose']=np.asarray(manager.get_real_endpose(robot=robot,env_idx_list=[index])[index]).copy()
        fingers[arm]=np.asarray(manager.get_end_effector_real_val(robot=robot,env_idx_list=[index])[index]).copy()
    for key,data in manager.control_manager.prev_control[index].items():
        if not key.endswith('ee_joint_state'):continue
        robot=manager.get_robot_by_gripper_name(manager.restore_name(copy.deepcopy(key)))
        position=copy.deepcopy(data['position'])
        if robot.ee_type=='gripper':
            lower,upper=robot.gripper_scale
            value=((position[0]-lower) if robot.gripper_move['sign']==1 else (upper-position[0]))/(upper-lower)
            state[key]=[value]
        else:state[key]=position
    for arm in ('left','right'):
        for suffix,size in (('arm_joint_state',6),('ee_joint_state',1),('ee_pose',7)):
            value=np.asarray(state.get(arm+'_'+suffix),dtype=float)
            if value.shape!=(size,) or not np.isfinite(value).all():raise ValueError('Public proprioception channel unavailable: '+arm+'_'+suffix)
        if np.asarray(fingers.get(arm)).shape!=(2,) or not np.isfinite(fingers[arm]).all():
            raise ValueError('Public measured finger channel unavailable: '+arm)
    return Observation(images={},state=state,instruction=instruction,step=policy_step,remaining_steps=None,
        extra={'depth_frames':{},'measured_finger_joints_m':fingers,'capture_mode':'proprioception_only'}),fingers


def finite_snapshot(value,path=''):
    """For fault evidence only: preserve unknowns as null, never invent a pose."""
    if hasattr(value,'tolist'):value=value.tolist()
    if isinstance(value,dict):
        result={};invalid=[]
        for key,item in value.items():
            result[key],bad=finite_snapshot(item,path+'.'+str(key));invalid+=bad
        return result,invalid
    if isinstance(value,(list,tuple)):
        result=[];invalid=[]
        for i,item in enumerate(value):
            clean,bad=finite_snapshot(item,path+'['+str(i)+']');result.append(clean);invalid+=bad
        return result,invalid
    if isinstance(value,float) and not np.isfinite(value):return None,[path]
    return value,[]
