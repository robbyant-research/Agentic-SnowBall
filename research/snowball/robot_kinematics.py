"""Public URDF forward kinematics for nominal robot paths, never scene prediction."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF import pose


def axis_quaternion(axis,angle):return np.r_[np.cos(angle/2),np.asarray(axis)*np.sin(angle/2)]


class RobotKinematics:
    def __init__(self,urdf_path,mount,controlled_joints,*,base_link='base_link',tip_link='link6'):
        path=Path(urdf_path);raw=path.read_bytes();root=ET.fromstring(raw)
        self.joint_limits={}
        for j in root.findall('joint'):
            limit=j.find('limit')
            if limit is not None and 'lower' in limit.attrib and 'upper' in limit.attrib:
                bounds=[float(limit.get('lower')),float(limit.get('upper'))]
                if not np.isfinite(bounds).all() or bounds[0]>bounds[1]:raise ValueError('Malformed public joint limits')
                self.joint_limits[j.get('name')]=bounds
        self.names=list(controlled_joints);self.mount=np.asarray(mount,dtype=float)
        if len(self.names)!=6 or len(set(self.names))!=6 or self.mount.shape!=(7,) or not np.isfinite(self.mount).all():
            raise ValueError('A public six-joint model and finite xyz/quaternion mount are required')
        if np.linalg.norm(self.mount[3:])<1e-12:raise ValueError('Mount quaternion is missing')
        by_child={j.find('child').get('link'):j for j in root.findall('joint')}
        chain=[];link=tip_link;seen=set()
        while link!=base_link:
            if link in seen or link not in by_child:raise ValueError('URDF tip must have an acyclic chain to the declared base')
            seen.add(link);joint=by_child[link];chain.append(joint);link=joint.find('parent').get('link')
        self.chain=[];moving=[]
        for joint in reversed(chain):
            origin=joint.find('origin');attrs=origin.attrib if origin is not None else {}
            xyz=np.fromstring(attrs.get('xyz','0 0 0'),sep=' ');rpy=np.fromstring(attrs.get('rpy','0 0 0'),sep=' ')
            if xyz.shape!=(3,) or rpy.shape!=(3,) or not np.isfinite([*xyz,*rpy]).all():raise ValueError('Malformed public URDF origin')
            rotation=pose.quat_multiply(axis_quaternion([0,0,1],rpy[2]),pose.quat_multiply(
                axis_quaternion([0,1,0],rpy[1]),axis_quaternion([1,0,0],rpy[0])))
            kind=joint.get('type');name=joint.get('name');axis_node=joint.find('axis')
            axis=np.fromstring(axis_node.get('xyz','1 0 0') if axis_node is not None else '1 0 0',sep=' ')
            if kind not in ('fixed','revolute','continuous','prismatic') or axis.shape!=(3,) or not np.isfinite(axis).all() or np.linalg.norm(axis)<1e-12:
                raise ValueError('Unsupported public URDF joint')
            axis=axis/np.linalg.norm(axis)
            if kind!='fixed':moving.append(name)
            self.chain.append((name,kind,xyz,rotation,axis))
        if set(moving)!=set(self.names):raise ValueError('Controlled joint names must match the public base-to-tip chain')
        self.identity=hashlib.sha256(raw+json.dumps({'mount':self.mount.tolist(),'joints':self.names,
            'base':base_link,'tip':tip_link},sort_keys=True).encode()).hexdigest()

    def flange(self,joints):
        q=np.asarray(joints,dtype=float)
        if q.shape!=(6,) or not np.isfinite(q).all():raise ValueError('Six finite joint radians required')
        values=dict(zip(self.names,q));position=self.mount[:3].copy();rotation=pose.quat_normalize(self.mount[3:])
        for name,kind,xyz,origin_rotation,axis in self.chain:
            position+=pose.quat_to_matrix(rotation)@xyz
            rotation=pose.quat_multiply(rotation,origin_rotation)
            if kind in ('revolute','continuous'):
                rotation=pose.quat_multiply(rotation,axis_quaternion(axis,values[name]))
            elif kind=='prismatic':position+=pose.quat_to_matrix(rotation)@(axis*values[name])
        return np.r_[position,pose.quat_normalize(rotation)]
