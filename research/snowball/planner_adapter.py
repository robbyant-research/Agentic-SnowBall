"""Use the existing RoboDojo solver with explicit, labelled joint start states."""
from __future__ import annotations
import copy
import numpy as np
from .robot_kinematics import RobotKinematics


class PlannerAdapter:
    def __init__(self,environment):
        self.manager=environment.robot_manager;self.env_index=int(getattr(environment,'env_idx',0))
        self.robots={arm:self.manager.get_robot_by_arm_name(arm+'_arm') for arm in ('left','right')}
        self.kinematics={arm:RobotKinematics(r.urdf_path,r.entity_origin_pose,r.arm_joints_name,
            base_link=r.base_link,tip_link=r.ee_link_name) for arm,r in self.robots.items()}
        self.finger_limits={arm:{name:self.kinematics[arm].joint_limits[name] for name in r.gripper_joints_name}
            for arm,r in self.robots.items()}

    def __call__(self,*,arm,target_pose):
        robot=self.robots[arm]
        start=self.manager.get_joint(robot,env_idx_list=[self.env_index])[self.env_index]
        return self.plan_from(arm=arm,target_pose=target_pose,start_joints=start)

    def plan_from(self,*,arm,target_pose,start_joints):
        start=np.asarray(start_joints,dtype=np.float32)
        if start.shape!=(6,) or not np.isfinite(start).all():raise ValueError('Explicit planner start requires six finite joint radians')
        robot=self.robots[arm];planner=self.manager.planner.get(robot.robot_name)
        if planner is None:return {'status':'Unavailable'}
        return planner.plan_path(start.copy(),copy.deepcopy(target_pose),real_robot_pose=copy.deepcopy(robot.entity_origin_pose))

    def flange(self,arm,joints):return self.kinematics[arm].flange(joints)
