"""Finite, explicitly seeded compilation; no physics or future observations."""
from __future__ import annotations
import copy,hashlib,json,math,time,uuid
from dataclasses import dataclass
import numpy as np
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF import pose
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.types import Action,ActionChunk
from .trace import plain

POSE_AXES=('x','y','z','pitch_deg','roll_deg','yaw_deg')
MAX_STAGES=4
MAX_PREVIEW_BYTES=24*1024


@dataclass
class PlanningStart:
    kind:str
    source:str
    origin:str
    state:dict
    held:dict

    @property
    def extra(self):
        return {'evidence_id':self.origin,'planning_start_kind':self.kind,'planning_start_source':self.source}

    @classmethod
    def measured(cls,policy,observation):
        names=[a+'_'+k for a in ('left','right') for k in ('arm_joint_state','ee_joint_state')]
        state={k:np.asarray(observation.state[k],dtype=np.float32).copy() for k in names}
        return cls('measured',observation.extra['evidence_id'],observation.extra['evidence_id'],
            state,policy._held_action_data(observation))

    def nominal(self,chunk,source):
        state={k:np.asarray(v,dtype=np.float32).copy() for k,v in chunk.actions[-1].data.items()}
        return PlanningStart('nominal',source,self.origin,state,copy.deepcopy(state))


def commands_hash(actions):
    return hashlib.sha256(json.dumps([plain(a.data) for a in actions],sort_keys=True,
        ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def chunk_hash(chunk):
    return hashlib.sha256(json.dumps({'commands':commands_hash(chunk.actions),
        'action_meta':[plain(a.meta) for a in chunk.actions],'control_hz':chunk.control_hz,'meta':plain(chunk.meta)},
        sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def compile_segment(policy,request,start,*,session,plan_from,anchor=False):
    """Reuse the SDK's target semantics, weighted resampler and arm-then-jaw schedule."""
    by_arm,error=policy._parse_targets(request.get('targets'))
    if error:raise ValueError(error)
    scale=request.get('speed_scale',1.)
    if isinstance(scale,bool) or not isinstance(scale,(int,float)) or not math.isfinite(scale) or not .25<=scale<=1:
        raise ValueError('speed_scale must be in [0.25,1], relative to the configured arm step budgets')
    limits={arm:np.asarray(v)*scale for arm,v in policy._arm_step_limits.items()}
    paths={};targets={};planning_refs=[]
    for arm in sorted(by_arm):
        axes={k:v for k,v in by_arm[arm].items() if k!='gripper'}
        if not axes:continue
        if set(axes)!=set(POSE_AXES):raise ValueError('Each moving segment arm needs all six absolute pose dimensions')
        target=pose.values_to_pose(axes)
        planned=plan_from(arm=arm,target_pose=target,start_joints=start.state[arm+'_arm_joint_state'])
        if session is not None:
            ref=session.record_plan(arm,target,planned,policy.calls,start={'kind':start.kind,'source':start.source,
                'joint_angles_rad':plain(start.state[arm+'_arm_joint_state'])})
            planning_refs.append(ref['id'])
        if planned.get('status')!='Success' or planned.get('position') is None:
            raise ValueError('Explicit-start planner did not return a usable path; no segment executed')
        path=np.asarray(planned['position'],dtype=np.float32)
        if path.ndim!=2 or path.shape[1]!=6 or not len(path) or not np.isfinite(path).all():
            raise RuntimeError('Explicit-start planner returned malformed joint samples')
        paths[arm]=np.vstack((start.state[arm+'_arm_joint_state'],path));targets[arm]=target
    grippers={arm:(float(start.state[arm+'_ee_joint_state'][0]),axes['gripper'])
        for arm,axes in by_arm.items() if axes.get('gripper') is not None}
    arm_steps=max((int(np.ceil(policy._path_step_coordinates(p,limits[a])[-1])) for a,p in paths.items()),default=0)
    grip_steps=max((int(np.ceil(abs(target-q)/policy._gripper_step_limits[a]))
        for a,(q,target) in grippers.items()),default=0)
    steps=arm_steps+grip_steps
    if steps>policy._max_steps:raise ValueError('Segment exceeds the configured motion duration cap; split it')
    if not steps:arm_steps=steps=1
    sync={a:policy._resample_path(p,max(1,arm_steps),limits[a]) for a,p in paths.items()}
    actions=[]
    for index in range(steps):
        data=copy.deepcopy(start.held)
        for arm in by_arm:
            if arm in sync:data[arm+'_arm_joint_state']=sync[arm][min(index,len(sync[arm])-1)]
            if arm in grippers and index>=arm_steps:data[arm+'_ee_joint_state'][:]=grippers[arm][1]
        actions.append(Action(data=data,meta={'chunk_final':True} if index==steps-1 else {}))
    if anchor:
        actions.insert(0,Action(data=copy.deepcopy(start.held)))
        steps+=1
        if steps>policy._max_steps:raise ValueError('Segment with join anchor exceeds the motion duration cap')
    guard=policy._path_validator(actions,start) if policy._path_validator is not None else {'status':'unavailable'}
    if guard['status'] not in ('PASS','unavailable'):raise ValueError('Compiled segment failed the configured body path guard')
    travel={}
    for arm in ('left','right'):
        previous=np.asarray(start.state[arm+'_arm_joint_state'],dtype=float);total=np.zeros(6)
        for action in actions:
            current=np.asarray(action.data[arm+'_arm_joint_state'],dtype=float);total+=np.abs(current-previous);previous=current
        travel[arm]=np.rad2deg(total).tolist()
    stats={'full_planned_actions':len(actions),'full_duration_s':len(actions)/policy.action_spec.control_hz,
        'cumulative_joint_travel_deg':travel,'max_single_joint_travel_deg':max(v for values in travel.values() for v in values)}
    for field,metric in [('max_duration_s','full_duration_s'),('max_joint_travel_deg','max_single_joint_travel_deg')]:
        value=request.get(field)
        if value is not None and (isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0):
            raise ValueError(field+' must be positive and finite')
        if value is not None and stats[metric]>value:raise ValueError('Compiled segment exceeds '+field)
    trace={'tool':'move_eef','mode':'bimanual' if len(by_arm)==2 else 'single_arm',
        'arms':{arm:{'named':{arm+'_'+k:v for k,v in sorted(by_arm[arm].items())},
            'target_pose':targets[arm].round(6).tolist() if arm in targets else None,
            'source_waypoints':len(paths[arm]) if arm in paths else 0} for arm in sorted(by_arm)},
        'plan_status':'Success','planned_waypoints':steps,'arm_waypoints':arm_steps,
        'gripper_waypoints':grip_steps,'normalized_from_parallel_calls':False}
    chunk=ActionChunk(actions=actions,control_hz=policy.action_spec.control_hz,meta={'trace':trace,**stats,
        'selected_actions':steps,'selected_stop_reason':'full_plan_selected',
        'join_anchor_actions':int(anchor),
        'planning_start_kind':start.kind,'planning_start_source':start.source})
    if session is not None:
        ref=session.evidence('validated_action_plan',{'source_observation':start.origin,
            'planning_start_kind':start.kind,'planning_start_source':start.source,'stats':stats,
            'actions':[plain(a.data) for a in actions],'qualification':'Compiled nominal commands; no executed or observed future state'})
        chunk.meta['full_plan_ref']=ref['id']
    return chunk,guard,planning_refs


@dataclass(frozen=True)
class PlanExecution:
    """Host-owned compiled commands, never populated from actor JSON."""
    plan:dict


def validate_request(arguments,policy):
    allowed={'stages','memory_context','attachment_updates','feedback','experience_basis','boundary_reason'}
    if not isinstance(arguments,dict) or set(arguments)-allowed:raise ValueError('Unknown plan fields')
    values=arguments.get('stages')
    if not isinstance(values,list) or not 1<=len(values)<=MAX_STAGES:raise ValueError('Provide one to four ordered stages')
    allowed_stage={'targets','observe_after','expect_note','speed_scale','max_position_error_m',
        'max_orientation_error_deg','expect_fingers_m','max_duration_s','max_joint_travel_deg'}
    for i,stage in enumerate(values):
        if not isinstance(stage,dict) or set(stage)-allowed_stage:raise ValueError('Unknown stage fields')
        _,error=policy._parse_targets(stage.get('targets'))
        if error:raise ValueError(error)
        if type(stage.get('observe_after')) is not bool:raise ValueError('Every stage needs observe_after')
        if not isinstance(stage.get('expect_note'),str) or not 1<=len(stage['expect_note'])<=500:
            raise ValueError('State the expected response and uncertainty in expect_note')
        for field in ('max_position_error_m','max_orientation_error_deg','max_duration_s','max_joint_travel_deg'):
            v=stage.get(field)
            if v is not None and (type(v) not in (int,float) or not math.isfinite(v) or v<=0):raise ValueError(field+' must be positive and finite')
        fingers=stage.get('expect_fingers_m',{})
        if not isinstance(fingers,dict) or set(fingers)-{'left','right'}:raise ValueError('Unknown finger arm')
        for v in fingers.values():
            if not isinstance(v,list) or len(v)!=2 or any(type(x) not in (int,float) or not math.isfinite(x) for x in v) or v[0]>v[1]:
                raise ValueError('Finger interval must be [lower_m,upper_m] for both measured fingers')
    end=next((i+1 for i,s in enumerate(values) if s['observe_after']),len(values))
    for s in values[:-1]:
        if s['observe_after']:continue
        arms,_=policy._parse_targets(s['targets'])
        if any(set(a)-{'gripper'} for a in arms.values()) and any(
                s.get(f) is None for f in ('max_position_error_m','max_orientation_error_deg')):
            raise ValueError('Continuing after arm movement requires declared arrival tolerances')
    return copy.deepcopy(values),end


def _receipt_id(session):return session.last_receipt['id'] if session.last_receipt else None


def _identity(policy,session,observation):
    data=session.current_observation['data']
    joints=np.concatenate([np.asarray(observation.state[a+'_arm_joint_state'],dtype=np.float32) for a in ('left','right')])
    if joints.shape!=(12,) or not np.isfinite(joints).all():raise ValueError('Cached plan needs finite measured arm joints')
    current=np.concatenate([np.asarray(data['state'][a+'_arm_joint_state'],dtype=np.float32) for a in ('left','right')])
    if current.tobytes()!=joints.tobytes():raise ValueError('Actor body state differs from the current measured source')
    return {'owner_run':session.episode,'owner_nonce':policy._plan_owner_nonce,
        'physical_identity':{'physics_step':data.get('capture_timing',{}).get('physics_step_after'),
            'env_step':data.get('env_step'),'joint_state_sha256':hashlib.sha256(joints.tobytes()).hexdigest()},
        'source_receipt':_receipt_id(session),
        'dependencies':dict(session.dependencies),'policy_state':{
            'gripper_goals':plain(policy._gripper_goals),
            'pending_commands':commands_hash(getattr(policy,'_awaiting_confirmation',[])),
            'last_confirmed_command':plain(policy._last_executed_action)}}


def _path_preview(policy,chunk,planner,start):
    """FK of cached command samples, not straight lines between target poses."""
    result={}
    indices=sorted(set(np.linspace(0,len(chunk.actions),min(5,len(chunk.actions)+1),dtype=int).tolist()))
    for arm in chunk.meta['trace']['arms']:
        if chunk.meta['trace']['arms'][arm].get('target_pose') is None:continue
        points=[];all_flange=[np.asarray(planner.flange(arm,start.state[arm+'_arm_joint_state']),dtype=float)]+[
            np.asarray(planner.flange(arm,a.data[arm+'_arm_joint_state']),dtype=float) for a in chunk.actions]
        all_xyz=np.asarray([f[:3]+pose.GRASP_POINT_OFFSET_M*pose.tool_axis(f[3:]) for f in all_flange])
        for i in indices:
            flange=all_flange[i]
            values=pose.pose_to_values(flange)
            points.append({'command_index':i-1,'grasp_xyz_m':[round(values[a],5) for a in ('x','y','z')],
                'pitch_roll_yaw_deg':[round(values[a],2) for a in POSE_AXES[3:]]})
        chord=all_xyz[-1]-all_xyz[0];length=float(np.linalg.norm(chord))
        line=all_xyz[0]+np.clip(((all_xyz-all_xyz[0])@chord)/(length**2 or 1.),0,1)[:,None]*chord
        deviation=np.linalg.norm(all_xyz-line,axis=1);target=chunk.meta['trace']['arms'][arm]['target_pose']
        target_xyz=np.asarray(target[:3])+pose.GRASP_POINT_OFFSET_M*pose.tool_axis(np.asarray(target[3:]))
        angular=sum(pose.orientation_error_deg(a[3:],b[3:]) for a,b in zip(all_flange,all_flange[1:]))
        geodesic=pose.orientation_error_deg(all_flange[0][3:],all_flange[-1][3:])
        travel=chunk.meta['cumulative_joint_travel_deg'][arm];joint=int(np.argmax(travel))
        result[arm]={'samples':points,'position_path_m':float(np.linalg.norm(np.diff(all_xyz,axis=0),axis=1).sum()),
            'position_chord_m':length,'max_chord_deviation_m':float(deviation.max()),'max_chord_deviation_tick':int(np.argmax(deviation))-1,
            'orientation_path_deg':float(angular),'orientation_geodesic_deg':float(geodesic),
            'end_command_target_position_error_m':float(np.linalg.norm(all_xyz[-1]-target_xyz)),
            'end_command_target_orientation_error_deg':float(pose.orientation_error_deg(all_flange[-1][3:],target[3:])),
            'max_travel_joint':arm+'_joint'+str(joint+1),'max_joint_travel_deg':travel[joint]}
    return result


def prepare(policy,arguments,observation):
    session=policy.research;planner=policy._planner
    stages,end=validate_request(arguments,policy)
    if not callable(getattr(planner,'plan_from',None)) or not callable(getattr(planner,'flange',None)):
        raise ValueError('Explicit-start planning and public robot FK are required')
    if policy._path_validator is None:raise ValueError('The configured body path guard is required')
    if session.current_observation['id']!=observation.extra['evidence_id']:raise ValueError('Plan source must be the exact current observation')
    feedback=copy.deepcopy(arguments.get('feedback'))
    session.consume(arguments,observation)
    started=time.perf_counter();start=PlanningStart.measured(policy,observation)
    chunks=[];preview=[];total=0;window_actions=0;windows=[];window_start=0
    plan_id='plan_'+uuid.uuid4().hex
    for i,stage in enumerate(stages):
        chunk,guard,refs=compile_segment(policy,stage,start,session=session,plan_from=planner.plan_from,anchor=bool(i))
        if guard.get('status')!='PASS':raise ValueError('Body path validation unavailable')
        total+=len(chunk.actions)
        window_actions+=len(chunk.actions)
        if window_actions>policy._max_steps:
            raise ValueError('Continuous execution before the next actor observation exceeds the single-motion time cap; shorten that window or choose an informative observe_after boundary')
        if stage['observe_after'] or i+1==len(stages):
            windows.append({'first_stage':window_start,'last_stage':i,'actions':window_actions,
                'duration_s':window_actions/policy.action_spec.control_hz})
            window_actions=0;window_start=i+1
        chunk.meta.update(stage_plan=plan_id,stage_index=i,stage_arguments=copy.deepcopy(stage),
            execution_strategy={k:copy.deepcopy(arguments[k]) for k in ('experience_basis','boundary_reason','feedback') if k in arguments},
            stage_constraints={k:copy.deepcopy(stage[k]) for k in ('observe_after','expect_note','expect_fingers_m',
                'max_position_error_m','max_orientation_error_deg') if k in stage},
            decision_source_observation_id=observation.extra['evidence_id'])
        chunks.append(chunk)
        path=_path_preview(policy,chunk,planner,start)
        for arm,p in path.items():
            for key,metric in [('max_position_error_m','end_command_target_position_error_m'),
                    ('max_orientation_error_deg','end_command_target_orientation_error_deg')]:
                if stage.get(key) is not None and p[metric]>stage[key]:
                    raise ValueError('Nominal end-command residual already exceeds '+key+'; choose a feasible target/tolerance before execution')
        ranges=copy.deepcopy(getattr(planner,'finger_limits',{}))
        wide=unrestricted_fingers(stage,ranges)
        chunk.meta['public_finger_limits_m']=ranges
        preview.append({'stage':i,'actions':len(chunk.actions),'duration_s':len(chunk.actions)/chunk.control_hz,
            'speed_scale':stage.get('speed_scale',1.),'max_joint_travel_deg':chunk.meta['max_single_joint_travel_deg'],
            'path_samples':path,'public_finger_limits_m':ranges,
            'unchecked_jaw_continuations':[a for a,v in policy._parse_targets(stage['targets'])[0].items()
                if i+1<len(stages) and not stage['observe_after'] and 'gripper' in v and (a not in stage.get('expect_fingers_m',{}) or a in wide)],
            'jaw_events':{a:{'command':v['gripper'],'first_tick':chunk.meta['trace']['arm_waypoints']+int(bool(i)),
                'dwell_ticks':chunk.meta['trace']['gripper_waypoints']} for a,v in policy._parse_targets(stage['targets'])[0].items() if 'gripper' in v},
            'arm_then_jaw':True,'observe_after':stage['observe_after'],'expect_note':stage['expect_note'],
            'checks':{k:v for k,v in chunk.meta['stage_constraints'].items() if k not in ('observe_after','expect_note')},
            'body_guard':{k:guard[k] for k in ('status','minimum_cross_arm_gap_m') if k in guard},
            'join_anchor_actions':int(bool(i)),'planning_start_kind':start.kind})
        start=start.nominal(chunk,plan_id+':'+str(i)+':last_command')
    snapshot=copy.deepcopy({'id':plan_id,'handle':plan_id,'cursor':0,'continuation':False,
        'source_observation':observation.extra['evidence_id'],'proposal_source_observation':observation.extra['evidence_id'],
        **_identity(policy,session,observation),
        'coordinate_contract':session.current_observation['data'].get('canonical_state',{}).get('coordinate_contract',{}).get('id'),
        'stages':stages,'committed_count':end,'chunks':chunks,'feedback':feedback,
        'command_hashes':[commands_hash(c.actions) for c in chunks],'chunk_hashes':[chunk_hash(c) for c in chunks]})
    elapsed=time.perf_counter()-started
    ref=session.evidence('compiled_plan_preview',{'plan_id':plan_id,**_identity(policy,session,observation),
        'stage_previews':preview,'command_hashes':snapshot['command_hashes'],'physics_steps':0,
        'planning_wall_s':elapsed,'qualification':'Nominal cached command path from public robot FK. '
            'No RGB projection, object motion, scene collision, grasp or retention certification.'})
    result={'status':'preview','plan_id':plan_id,'evidence_id':ref['id'],'executed_actions':0,
        'committed_count':end,'cached_tail_stages':len(stages)-end,
        'stages':preview,'full_duration_s':total/policy.action_spec.control_hz,
        'execution_windows':windows,'window_duration_cap_s':policy._max_steps/policy.action_spec.control_hz,
        'planning_wall_s':elapsed,'feedback':feedback,
        'approval':'Inspect this cached path; execute_plan approves one window using its exact single-use handle. '
            'Normal observation boundaries retain the tail for a new approval; changed physical/control state invalidates it.',
        'cost':'Preview and approval cost two actor turns before feedback. Use short move_eef when batching does not justify these costs.',
        'qualification':'Nominal prediction, not future observation. Jaw commands and body checks do not verify holding.'}
    size=len(json.dumps(result).encode())
    if size>MAX_PREVIEW_BYTES:
        raise ValueError(f'Complete preview is {size} UTF-8 bytes, above {MAX_PREVIEW_BYTES}; shorten the plan or notes. '
            'No preview fields were truncated and no executable handle was issued')
    # Publish a handle only after its complete, bounded preview is available.
    policy._compiled_plan=snapshot
    return result


def admit(policy,arguments,observation):
    if set(arguments)-{'plan_id'}:raise ValueError('execute_plan accepts only plan_id; it cannot change cached targets')
    record=getattr(policy,'_compiled_plan',None)
    if record is None or arguments.get('plan_id')!=record['handle']:raise ValueError('Unknown, superseded or already consumed execution handle')
    if record.get('continuation') and not record.get('delivered'):
        raise ValueError('Review the new actual observation before approving its continuation handle')
    policy._compiled_plan=None  # consume even when admission fails
    if any(record[k]!=v for k,v in _identity(policy,policy.research,observation).items()):
        raise ValueError('Plan source observation, receipt, body/frame/planner/execution pins or jaw goals changed; plan again')
    if any(chunk_hash(c)!=h for c,h in zip(record['chunks'],record['chunk_hashes'])):
        raise RuntimeError('Cached commands changed after preview')
    if record['cursor'] and not anchor_matches_confirmed(policy,record):
        raise ValueError('Cached tail anchor no longer matches the last confirmed arm/jaw commands')
    if record['cursor'] and any(record['physical_identity'][k] is None for k in ('physics_step','env_step')):
        raise ValueError('Continuation requires a known unchanged physical epoch')
    record['approval_source_observation']=observation.extra['evidence_id']
    record['approval_delivery']=copy.deepcopy(policy._actor_observation_delivery)
    return PlanExecution(copy.deepcopy(record))


def anchor_matches_confirmed(policy,record):
    chunk=record['chunks'][record['cursor']]
    confirmed=policy._last_executed_action
    if not confirmed or chunk.meta.get('join_anchor_actions')!=1 or plain(chunk.actions[0].data)!=plain(confirmed):return False
    for arm,goal in policy._gripper_goals.items():
        if float(chunk.actions[0].data[arm+'_ee_joint_state'][0])!=goal:return False
    return True


def note_delivery(policy,delivery):
    """Called only after a model response, with the actual RGB input manifest."""
    policy._actor_observation_delivery=copy.deepcopy(delivery)
    record=getattr(policy,'_compiled_plan',None)
    if (record is not None and record.get('continuation') and policy.calls>record['issued_call_index']
            and delivery['physical_identity']==record['physical_identity']
            and delivery['observation_id']==policy.research.current_observation['id'] and delivery['views']):
        record['delivered']=True
        record['approval_delivery']=copy.deepcopy(delivery)


def entry_check(policy,chunk,observation):
    """No catch-up motion: admission only, using the first cached native command."""
    try:
        for arm,cap in policy._arm_step_limits.items():
            q=np.asarray(observation.state[arm+'_arm_joint_state'],dtype=float)
            target=np.asarray(chunk.actions[0].data[arm+'_arm_joint_state'],dtype=float)
            if q.shape!=(6,) or not np.isfinite(q).all():return 'entry_state_unknown'
            if np.any(np.abs(target-q)>np.asarray(cap)+1e-6):return 'cached_first_command_too_far'
        for key,value in observation.state.items():
            if key.endswith('_ee_joint_state') and not np.isfinite(value).all():return 'entry_state_unknown'
    except (KeyError,ValueError,TypeError):return 'entry_state_unknown'
    return None


def unrestricted_fingers(stage,ranges):
    result=set()
    for arm,interval in stage.get('expect_fingers_m',{}).items():
        limits=list(ranges.get(arm,{}).values())
        if limits and interval[0]<=min(v[0] for v in limits) and interval[1]>=max(v[1] for v in limits):result.add(arm)
    return result


def execute(policy,record,observation,*,session,capture,execute_chunk,call_id,execution_ended=lambda:False):
    from .stages import measured_check
    from .execution import opened_grip_invalidations
    origin=record['approval_source_observation'];records=[];stopped=False;reason='plan_complete'
    cursor=record['cursor'];next_cursor=cursor;expected_dependencies=dict(record['dependencies'])
    def observed(step,*,fault=False):
        started=time.perf_counter();result=capture(step,expose=True,**({'fault':True} if fault else {}))
        session.trace.event('plan_capture_cost',{'plan_id':record['id'],'wall_s':time.perf_counter()-started,
            'observation_id':result.extra['evidence_id']})
        return result
    # A fresh capture costs no actor call, and is not renamed as the plan source.
    observation=observed(observation.step+1)
    for i in range(cursor,len(record['chunks'])):
        chunk=record['chunks'][i]
        if session.stop_requested():reason='operator_stop';stopped=True;break
        if execution_ended():reason='host_stop';stopped=True;break
        if session.dependencies!=expected_dependencies:
            reason='dependencies_changed';break
        contract=session.current_observation['data'].get('canonical_state',{}).get('coordinate_contract',{}).get('id')
        if not contract or contract!=record['coordinate_contract']:
            reason='coordinate_contract_changed_or_unknown';break
        reason=entry_check(policy,chunk,observation)
        if reason:break
        checked=time.perf_counter();guard=policy._path_validator(chunk.actions,observation)
        session.trace.event('plan_check_cost',{'plan_id':record['id'],'stage':i,'wall_s':time.perf_counter()-checked,'status':guard.get('status')})
        if guard.get('status')!='PASS':reason='actual_start_body_path_guard';break
        before=session.current_observation['data'];stage=record['stages'][i]
        attachment_before=copy.deepcopy(session.attachment)
        if chunk_hash(chunk)!=record['chunk_hashes'][i]:raise RuntimeError('Cached commands changed before execution')
        session.trace.event('stage_request',{'tool':'execute_plan','call_id':call_id,'stage_plan':record['id'],
            'stage_index':i,'arguments':stage,'decision_source_observation_id':origin,
            'proposal_source_observation_id':record['proposal_source_observation'],
            'planning_start_kind':chunk.meta['planning_start_kind'],
            'admission_observation_id':observation.extra['evidence_id'],
            'qualification':'Cached commands; no replanning from this measured admission state'})
        from dataclasses import replace
        runtime_chunk=replace(chunk,meta={**chunk.meta,'decision_source_observation_id':origin,
            'proposal_source_observation_id':record['proposal_source_observation'],
            'approval_source_observation_id':origin,'approval_delivery':record['approval_delivery'],
            'following_stage_count':len(record['chunks'])-i-1,
            'execution_handle':record['handle'],'cache_chunk_sha256':record['chunk_hashes'][i]})
        policy.select_chunk(runtime_chunk,targets={arm:detail['target_pose'] for arm,detail in chunk.meta['trace']['arms'].items()
            if detail.get('target_pose') is not None})
        played,stopped=execute_chunk(runtime_chunk,observation)
        policy.confirm_executed(played)
        if hasattr(policy,'observe_execution_tracking'):policy.observe_execution_tracking(session.last_receipt['data'])
        observation=observed(observation.step+1,fault=session.last_receipt['data'].get('tracking',{}).get('status') in ('interrupted','unreached','unknown'))
        receipt=session.last_receipt
        # Only a confirmed opening may invalidate its prior visual binding in-window.
        # Read-only retrieval changes no pin; a different binding/event must stop the tail.
        if played:
            expected_dependencies.update(opened_grip_invalidations(chunk.actions[played-1].data,
                receipt['id'],before=before,attachment=attachment_before))
        dependency_error='dependencies_changed' if session.dependencies!=expected_dependencies else None
        records.append({'index':i,'receipt':receipt['id'],'post_observation':observation.extra['evidence_id'],
            'executed_actions':played,'command_hash':record['command_hashes'][i]})
        wide=unrestricted_fingers(stage,chunk.meta.get('public_finger_limits_m',{}))
        gating=copy.deepcopy(stage)
        gating['expect_fingers_m']={a:v for a,v in stage.get('expect_fingers_m',{}).items() if a not in wide}
        tracking=receipt['data'].get('tracking',{}).get('status')
        tracking_reason=('development_probe_interrupted' if receipt['data'].get('stop_reason')=='development_tracking_probe'
            else 'body_tracking_'+tracking if tracking in ('interrupted','unreached','unknown') else None)
        reason=dependency_error or tracking_reason or measured_check(gating,receipt['data'],before,session.current_observation['data'],
            require_arrival=i+1<len(record['chunks']) and not stage['observe_after']) or 'stage_complete'
        fingers=session.current_observation['data'].get('measured_finger_joints_m',{})
        declared=stage.get('expect_fingers_m',{});checks={}
        for arm,axes in policy._parse_targets(stage['targets'])[0].items():
            if 'gripper' not in axes:continue
            interval=declared.get(arm);measured=fingers.get(arm)
            valid=measured is not None and len(measured)==2 and np.isfinite(measured).all()
            status=('unchecked_configuration_range_only' if arm in wide else 'unchecked_no_interval_declared' if interval is None else 'unknown' if not valid else
                'within_numeric_interval' if all(interval[0]<=x<=interval[1] for x in measured) else 'outside_numeric_interval')
            checks[arm]={'status':status,'measured_finger_joints_m':measured,'declared_interval_m':interval}
        records[-1].update(check_return=reason,finger_checks=checks)
        if execution_ended():reason='host_stop';stopped=True
        if stopped or reason!='stage_complete':break
        next_cursor=i+1
        if stage['observe_after']:
            reason='observation_boundary';break
        reason='plan_complete'
    tail=None
    if not stopped and reason=='observation_boundary' and next_cursor<len(record['chunks']):
        tail=copy.deepcopy(record);tail.update(_identity(policy,session,observation))
        tail.update(handle='resume_'+uuid.uuid4().hex,cursor=next_cursor,continuation=True,delivered=False,
            source_observation=observation.extra['evidence_id'],issued_call_index=policy.calls)
        if not anchor_matches_confirmed(policy,tail):reason='tail_anchor_disagrees_with_confirmed_commands';tail=None
        elif entry_check(policy,tail['chunks'][next_cursor],observation):reason='tail_entry_state_disagrees';tail=None
        elif policy._path_validator(tail['chunks'][next_cursor].actions,observation).get('status')!='PASS':
            reason='tail_actual_start_body_path_guard';tail=None
        if tail is not None:policy._compiled_plan=tail
    result={'plan_id':record['id'],'source_observation':origin,'stages':records,'return_reason':reason,
        'remaining_commands_discarded':next_cursor<len(record['chunks']) and tail is None,
        'next_execution_handle':tail['handle'] if tail else None,'next_stage':next_cursor if tail else None,
        'remaining_stage_count':len(record['chunks'])-next_cursor,
        'recovery':'Review the current actual RGB. Approve the new single-use continuation handle to reuse its unchanged tail, '
            'or choose a new plan/short action. No automatic continuation or replay of partially executed stages.',
        'qualification':'Body/finger checks only. Actual RGB must establish object response; no automatic grasp certification.'}
    session.evidence('compiled_plan_return',result)
    policy._messages.append({'role':'user','content':json.dumps(result)})
    policy._next_feedback=record['feedback'] if reason in ('observation_boundary','plan_complete') and not stopped else None
    return observation,stopped
