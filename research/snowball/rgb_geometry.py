"""Local RGB evidence: exact crops and qualified texture motion, with no scene truth."""
from __future__ import annotations
import numpy as np

VERSION='rgb-local-flow-v1'
QUALIFICATION=('Pixel estimates from caller-selected regions, not object identity, 3D pose, contact, '
    'holding or slip verification. Tracked texture may be background; camera motion, occlusion '
    'and viewpoint change remain alternative explanations.')


def image_rgb(image):
    a=np.asarray(image)
    if a.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]!=3 or min(a.shape[:2])<1:
        raise ValueError('Expected a nonempty uint8 RGB image')
    return a


def pixel_box(image,box):
    a=image_rgb(image)
    if (not isinstance(box,(list,tuple)) or len(box)!=4 or
            any(type(v) is not int for v in box)):
        raise ValueError('ROI must be four integer pixels [left,top,right,bottom]')
    x0,y0,x1,y1=box
    if not 0<=x0<x1<=a.shape[1] or not 0<=y0<y1<=a.shape[0]:
        raise ValueError('ROI must lie wholly inside the source image; no implicit clamping')
    return (x0,y0,x1,y1)


def crop_rgb(image,box):
    a=image_rgb(image);x0,y0,x1,y1=pixel_box(a,box)
    return a[y0:y1,x0:x1].copy()


def compare_rgb(before,after,regions,*,camera_before,camera_after):
    a=image_rgb(before);b=image_rgb(after)
    if not isinstance(regions,dict) or not 1<=len(regions)<=4 or any(
            not isinstance(name,str) or not 0<len(name)<=80 for name in regions):
        raise ValueError('Provide one to four named source ROIs')
    boxes={name:pixel_box(a,box) for name,box in regions.items()}
    base={'algorithm':VERSION,'units':'pixels','qualification':QUALIFICATION,
          'camera_motion':'unresolved','regions':{},'relative_motion':[]}
    if (not isinstance(camera_before,str) or not camera_before or camera_before!=camera_after
            or a.shape!=b.shape):
        return {**base,'status':'unknown','reason':'same_camera_and_image_shape_required'}
    try:import cv2
    except ImportError:return {**base,'status':'unknown','reason':'local_RGB_tracker_unavailable'}
    # Arrays already follow XPolicyLab's RGB contract. This is luminance, not a BGR swap.
    ga=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY);gb=cv2.cvtColor(b,cv2.COLOR_RGB2GRAY)
    for name,(x0,y0,x1,y1) in boxes.items():
        level=min(3,max(0,int(np.log2(min(x1-x0,y1-y0)/24))))
        point=cv2.goodFeaturesToTrack(ga[y0:y1,x0:x1],maxCorners=80,qualityLevel=.01,minDistance=3)
        item={'source_roi':[x0,y0,x1,y1],'status':'unknown','reason':'insufficient_consistent_texture',
              'selected_features':0,'accepted_features':0,'displacement_px':None}
        base['regions'][name]=item
        if point is None:continue
        point=point+np.array([[[x0,y0]]],dtype=np.float32);item['selected_features']=len(point)
        forward,ok1,photo= cv2.calcOpticalFlowPyrLK(ga,gb,point,None,winSize=(21,21),maxLevel=level)
        if forward is None:continue
        backward,ok2,_=cv2.calcOpticalFlowPyrLK(gb,ga,forward,None,winSize=(21,21),maxLevel=level)
        if backward is None:continue
        p=point[:,0];q=forward[:,0];back=backward[:,0]
        error=np.linalg.norm(back-p,axis=1)
        valid=(ok1[:,0].astype(bool)&ok2[:,0].astype(bool)&np.isfinite(q).all(axis=1)&
            np.isfinite(error)&(error<=1.5)&np.isfinite(photo[:,0])&(photo[:,0]<=15)&
            (q[:,0]>=0)&(q[:,0]<b.shape[1])&(q[:,1]>=0)&(q[:,1]<b.shape[0]))
        accepted=int(valid.sum());item['accepted_features']=accepted
        item['accepted_fraction']=accepted/len(point)
        if accepted<max(6,.5*len(point)):continue
        delta=q[valid]-p[valid];shift=np.median(delta,axis=0)
        item.update(status='estimate',reason=None,displacement_px=shift.astype(float).tolist(),
            median_forward_backward_error_px=float(np.median(error[valid])),
            displacement_dispersion_px=float(np.median(np.linalg.norm(delta-shift,axis=1))),
            source_centroid_px=np.median(p[valid],axis=0).astype(float).tolist(),
            tracked_centroid_px=np.median(q[valid],axis=0).astype(float).tolist())
    names=list(regions)
    for i,left in enumerate(names):
        for right in names[i+1:]:
            x,y=base['regions'][left],base['regions'][right]
            relation={'regions':[left,right],'status':'unknown','delta_left_minus_right_px':None}
            if x['status']==y['status']=='estimate':
                relation.update(status='estimate',delta_left_minus_right_px=(
                    np.asarray(x['displacement_px'])-np.asarray(y['displacement_px'])).tolist())
            base['relative_motion'].append(relation)
    return {**base,'status':'estimate' if any(x['status']=='estimate' for x in base['regions'].values()) else 'unknown'}
