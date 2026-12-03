"""Decision-specific RGB views; original observations and source permissions survive."""
from __future__ import annotations
import hashlib,json,time
import numpy as np
from XPolicyLab.utils.process_data import decode_image_bit,encode_image_bit
from .media import rgb_parts
from .rgb_geometry import crop_rgb,pixel_box,compare_rgb
from .vision.source_rgb import observation_rgb, verified_rgb_bytes


class DerivedViewUnavailable(ValueError):
    """Only an optional transform failed; never source or archive integrity."""


def feedback_schema():
    return {'type':'object','description':'Optional next natural feedback only. Default: every full camera. '
        'Select cameras/ROIs to answer the next question; a crop includes a small scene thumbnail. '
        'Original full RGB remains archived and inspect_rgb can retrieve it. No model token saving is guaranteed.',
        'properties':{'cameras':{'type':'array','minItems':1,'maxItems':3,'uniqueItems':True,'items':{'type':'string'}},
            'rois':{'type':'object','additionalProperties':{'type':'array','minItems':4,'maxItems':4,'items':{'type':'integer'}}}},
        'required':['cameras'],'additionalProperties':False}


def validate_feedback(value,observation):
    if value is None:return None
    if not isinstance(value,dict) or set(value)-{'cameras','rois'}:raise ValueError('Unknown feedback selection fields')
    names=value.get('cameras')
    if not isinstance(names,list) or not 1<=len(names)<=3 or any(not isinstance(n,str) or n not in observation.images for n in names) or len(set(names))!=len(names):
        raise ValueError('Select one to three distinct available feedback cameras')
    rois=value.get('rois',{})
    if not isinstance(rois,dict) or set(rois)-set(names):raise ValueError('Feedback ROIs must name selected cameras')
    for camera,box in rois.items():pixel_box(observation.images[camera],box)
    return {'cameras':list(names),'rois':{k:list(v) for k,v in rois.items()}}


def _frame_parts(rgb,source,*,observation_id,camera,role,roi=None,source_raw=None):
    frames=[]
    def add(array,kind,box=None):
        raw=source_raw if kind=='full' and source_raw is not None else encode_image_bit(array,quality=95)
        ref={'observation_id':observation_id,'camera':camera,'sha256':hashlib.sha256(raw).hexdigest(),
            'source_RGB_sha256':source['sha256'],'view_kind':kind,'source_resolution_wh':[rgb.shape[1],rgb.shape[0]],
            'resolution_wh':[array.shape[1],array.shape[0]],'roi_xyxy':box,
            'qualification':'RGB view of this exact source; no segmentation, depth, object identity or holding certificate'}
        frames.append((ref,raw))
    if roi is None:add(rgb,'full')
    else:
        add(crop_rgb(rgb,roi),'crop',list(roi))
        try:import cv2
        except ImportError as error:raise DerivedViewUnavailable('Optional thumbnail backend unavailable') from error
        h,w=rgb.shape[:2];scale=min(1.,160/w,120/h)
        try:thumb=cv2.resize(rgb,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
        except cv2.error as error:raise DerivedViewUnavailable('Optional thumbnail transform failed') from error
        add(thumb,'thumbnail')
    return rgb_parts(frames,temporal_role=role),[f[0] for f in frames]


def _verified_rgb(ref):
    """Archive faults are host failures, never actor-parameter repair or optional fallback."""
    raw=verified_rgb_bytes(ref)
    try:
        image=decode_image_bit(raw)
    except (OSError,ValueError,TypeError,KeyError) as error:
        raise RuntimeError('Source RGB unavailable or undecodable') from error
    return image,raw


def natural(policy,observation,message,selection):
    session=policy.research;source=session.current_observation
    if source['id']!=observation.extra['evidence_id']:raise ValueError('Selected feedback requires the actual current observation')
    started=time.perf_counter();parts=[message['content'][0]];manifest=[]
    for camera in selection['cameras']:
        ref=source['data']['images'][camera]
        image,raw=_verified_rgb(ref)
        rendered,refs=_frame_parts(image,ref,observation_id=source['id'],camera=camera,role='new_observation',roi=selection['rois'].get(camera),source_raw=raw)
        parts+=rendered;manifest+=refs
    parts[0]['text']+='\nSelected feedback cameras='+json.dumps(selection['cameras'])+'. Other cameras and full sources are available through inspect_rgb; omission is not evidence of no change.'
    session.trace.event('rgb_delivery',{'source_observation':source['id'],'selection':selection,'views':manifest,
        'wall_s':time.perf_counter()-started,'inference_calls':0,'qualification':'Pixel/image size accounting only; token benefit requires actual model usage.'})
    return {**message,'content':parts}


def _load(session,identifier,camera):
    ref=observation_rgb(session,identifier,camera)
    image,raw=_verified_rgb(ref)
    return image,ref,raw


def inspect(session,arguments):
    allowed={'observation_id','camera','roi','compare_to','points'}
    if set(arguments)-allowed:raise ValueError('Unknown RGB inspection fields')
    identifier=arguments.get('observation_id');camera=arguments.get('camera')
    if identifier!=session.current_observation['id']:raise ValueError('Use the exact current observation ID')
    started=time.perf_counter();image,source,raw=_load(session,identifier,camera);roi=arguments.get('roi')
    if roi is not None:pixel_box(image,roi)
    parts,refs=_frame_parts(image,source,observation_id=identifier,camera=camera,role='local_rgb_evidence',roi=roi,source_raw=raw)
    result={'observation_id':identifier,'camera':camera,'source_RGB_sha256':source['sha256'],
        'status':'observed_RGB','views':refs,'executed_actions':0,'estimates':{},
        'qualification':'Caller-selected pixels/texture. Neither object identity, holding, slip, contact nor 3D geometry is certified.'}
    earlier=arguments.get('compare_to')
    if earlier is not None:
        if earlier==identifier:raise ValueError('Before/after comparison requires distinct observations')
        a=session.store.db.execute('SELECT sequence FROM evidence WHERE id=?',(earlier,)).fetchone()
        b=session.store.db.execute('SELECT sequence FROM evidence WHERE id=?',(identifier,)).fetchone()
        if a is None or a[0]>=b[0]:raise ValueError('Comparison source must precede the current observation')
        old,old_source,old_raw=_load(session,earlier,camera)
        old_parts,old_refs=_frame_parts(old,old_source,observation_id=earlier,camera=camera,role='local_rgb_evidence',roi=roi,source_raw=old_raw)
        parts=old_parts+parts;result.update(compare_to=earlier,before_source_RGB_sha256=old_source['sha256'],views=old_refs+refs)
        if roi is not None:
            try:shadow=compare_rgb(old,image,{'selected_roi':roi},camera_before=camera,camera_after=camera)
            except Exception as error:
                import cv2
                if not isinstance(error,cv2.error):raise
                shadow={'status':'unknown','reason':'optional_tracker_transform_failed'}
            session.trace.event('rgb_tracking_shadow',{'before':earlier,'post':identifier,'camera':camera,
                'before_source_RGB_sha256':old_source['sha256'],'post_source_RGB_sha256':source['sha256'],
                'result':shadow,'qualification':'Offline diagnostic only; not supplied to actor or used as a continuation gate'})
    points=arguments.get('points')
    if points is not None:
        if not isinstance(points,dict) or not 2<=len(points)<=4 or any(not isinstance(k,str) or not 1<=len(k)<=80 for k in points):
            raise ValueError('Provide two to four named pixel points')
        h,w=image.shape[:2]
        for p in points.values():
            if not isinstance(p,list) or len(p)!=2 or any(type(x) is not int for x in p) or not 0<=p[0]<w or not 0<=p[1]<h:
                raise ValueError('Points must lie inside the full source RGB in integer pixels')
        keys=list(points);relations=[]
        for i,x in enumerate(keys):
            for y in keys[i+1:]:relations.append({'points':[x,y],'second_minus_first_px':(np.asarray(points[y])-points[x]).tolist()})
        result['estimates']['marked_pixel_relationships']={'points':points,'relations':relations,
            'qualification':'Exact arithmetic on actor-marked pixels; labels and landmark locations are interpretations, not sensor estimates.'}
    result['wall_s']=time.perf_counter()-started
    ref=session.evidence('rgb_inspection',result)
    return [{'type':'text','text':json.dumps({**result,'evidence_id':ref['id']})}]+parts


def tool():
    from .knowledge import function
    return function('inspect_rgb','Read a selected current RGB camera/ROI, optionally paired with an exact earlier observation in this episode. '
        'No motion, depth, calibration or manager call. Crops include scene thumbnails. Optional marked-pixel differences '
        'answer local questions; same pixels in a moving wrist camera are not the same scene region. Not a grasp/slip detector. '
        'Use only when the answer can change the next action or observation boundary; one extra actor round has a cost.',
        {'observation_id':{'type':'string'},'camera':{'type':'string'},
         'roi':{'type':'array','minItems':4,'maxItems':4,'items':{'type':'integer'}},
         'compare_to':{'type':'string'},
         'points':{'type':'object','minProperties':2,'maxProperties':4,'additionalProperties':{'type':'array','minItems':2,'maxItems':2,'items':{'type':'integer'}}}},['observation_id','camera'])
