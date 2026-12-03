"""Execute an existing action chunk and close its receipt even on partial failure."""
from __future__ import annotations

from typing import Any, Callable
import time
import copy
import math
import hashlib
import json
import numpy as np

from .trace import plain

TRACKING_RATIO_LIMIT = 4.0
TRACKING_PERSISTENCE_S = 0.12
TRACKING_FAULTS = frozenset(('interrupted','unreached','unknown'))


def opened_grip_invalidations(action,receipt_id,*,before,attachment):
    """Binding pins invalidated by a confirmed opening; this never claims release."""
    changes={}
    for arm,binding in attachment.items():
        if binding['state']!='visually_supported':continue
        value=np.asarray(action.get(f'{arm}_ee_joint_state'),dtype=float)
        previous=np.asarray(before.get('state',{}).get(f'{arm}_ee_joint_state'),dtype=float)
        if value.shape!=(1,) or previous.shape!=(1,) or not (np.isfinite(value).all() and np.isfinite(previous).all()):
            raise ValueError('Unknown normalized gripper channel for binding transition: '+arm)
        # Native commands are float32; normalize→metres→normalize adds float64
        # roundoff. Compare at command precision so a held aperture is not an opening.
        with np.errstate(over='ignore'):readback=np.float32(previous[0])
        if not np.isfinite(readback):raise ValueError('Unrepresentable normalized gripper readback: '+arm)
        if np.float32(np.clip(value[0],0,1))>readback:
            changes[f'attachment:{arm}']=receipt_id
    return changes


def decide_while_frozen(environment,decide):
    """This harness requires synchronous physics during model/tool deliberation."""
    before=(int(environment.sim.sim.current_time_step_index),int(environment.take_action_cnt[0]))
    result=decide()
    after=(int(environment.sim.sim.current_time_step_index),int(environment.take_action_cnt[0]))
    if after!=before:raise RuntimeError('Physics/control advanced during model deliberation; no returned action may execute')
    return result


def execute_chunk(environment: Any, chunk: Any, *, trace: Any, session: Any,
                  capture: Callable, observation: Any, call_id: str | None,
                  tracking_limits=None,sample=None,failure_capture=None) -> tuple[int, bool]:
    wall_start=time.perf_counter();command_seconds=0.;capture_seconds=0.
    intent = trace.event("action_intent", {
        "call_id": call_id, "policy_step": observation.step,
        "plan": plain(chunk.meta), "actions": [plain(action.data) for action in chunk.actions]})
    first_step = int(environment.take_action_cnt[0])
    physics_start = int(environment.sim.sim.current_time_step_index)
    execution_dependencies = dict(session.dependencies)
    if chunk.meta.get('mode') == 'complete_scene_action_prefix_replay_no_new_plan_or_model':
        # Exact old commands bypass the new resampler; do not relabel their dynamics.
        execution_dependencies.pop('execution', None)
    played, stop = 0, False
    operator_stop=False;shadow={'samples':0,'unknown_samples':0,'max_ratio':None,'last_ratio':None}
    tracking_status='unmonitored';bad_ticks=0;trigger_sample=None
    if tracking_limits is not None:
        hz=float(chunk.control_hz)
        if not math.isfinite(hz) or hz<=0:raise ValueError('Tracking requires a positive known control rate')
        required_ticks=max(1,math.ceil(TRACKING_PERSISTENCE_S*hz-1e-9))
        tracking_status='tracked'
    stop_reason="selected_chunk_complete"
    command_refs = []
    in_flight = None
    failure = None
    last_frame = None
    try:
        # Validate binding channels before dispatch; a missing baseline is not
        # evidence of no opening. No transition is published by this check.
        if chunk.actions:opened_grip_invalidations(chunk.actions[-1].data,None,
            before=session.current_observation['data'],attachment=session.attachment)
        for index, action in enumerate(chunk.actions):
            if session.stop_requested():
                operator_stop=True;stop_reason='operator_stop';break
            if action.meta.get("request_stop"):
                stop = True
                stop_reason="policy_stop"
                break
            if int(environment.take_action_cnt[0]) >= environment.step_lim:
                stop_reason='external_execution_limit'
                break
            before = int(environment.sim.sim.current_time_step_index)
            command = trace.event("command", {"intent": intent["id"], "index": index,
                                             "action": plain(action.data)})
            command_refs.append(command["id"])
            in_flight = command["id"]
            count_before = int(environment.take_action_cnt[0])
            started=time.perf_counter()
            try:environment.take_action(copy.deepcopy(action.data))
            finally:command_seconds+=time.perf_counter()-started
            if int(environment.take_action_cnt[0]) != count_before + 1:
                raise RuntimeError("Command returned without an accepted environment action")
            played += 1
            in_flight = None
            trace.event("command_receipt", {"command": command["id"],
                "physics_start": before,
                "physics_end": int(environment.sim.sim.current_time_step_index),
                "env_step": int(environment.take_action_cnt[0])})
            started=time.perf_counter()
            try:frame = sample(observation.step) if sample is not None else capture(observation.step, expose=False)
            finally:capture_seconds+=time.perf_counter()-started
            last_frame = frame.extra["evidence_id"]
            if tracking_limits is not None:
                try:
                    ratios=[]
                    for arm,limits in tracking_limits.items():
                        q=np.asarray(frame.state[arm+'_arm_joint_state'],dtype=float)
                        target=np.asarray(action.data[arm+'_arm_joint_state'],dtype=float)
                        cap=np.asarray(limits,dtype=float)
                        if q.shape!=(6,) or target.shape!=(6,) or cap.shape!=(6,) or not (
                                np.isfinite(q).all() and np.isfinite(target).all() and
                                np.isfinite(cap).all() and (cap>0).all()):raise ValueError('Unknown tracking sample')
                        ratios.extend((np.abs(q-target)/cap).tolist())
                    ratio=max(ratios);shadow['samples']+=1;shadow['last_ratio']=ratio
                    shadow['max_ratio']=max(shadow['max_ratio'] or 0.,ratio)
                    bad_ticks=bad_ticks+1 if ratio>TRACKING_RATIO_LIMIT else 0
                    probe=chunk.meta.get('development_tracking_probe_after')
                    injected=type(probe) is int and probe>0 and played>=probe
                    if bad_ticks>=required_ticks or injected:
                        tracking_status='interrupted'
                        stop_reason='development_tracking_probe' if injected else 'body_tracking_interrupted'
                        trigger_sample=last_frame
                        break
                except (ValueError,TypeError,KeyError,AttributeError):
                    shadow['unknown_samples']+=1
                    tracking_status='unknown';trigger_sample=last_frame
                    stop_reason='body_measurement_unknown'
                    break
            if environment.is_episode_end():
                stop_reason="external_execution_limit"
                break
    except BaseException as error:
        failure = type(error).__name__
        stop_reason="execution_exception"
        raise
    finally:
        if (tracking_status=='tracked' and played and shadow['last_ratio'] is not None
                and shadow['last_ratio']>TRACKING_RATIO_LIMIT):
            tracking_status='unreached';stop_reason='body_tracking_unreached';trigger_sample=last_frame
        tracking={'status':tracking_status,'ratio_limit':TRACKING_RATIO_LIMIT,
            'intervention':'development_software_probe' if stop_reason=='development_tracking_probe' else None,
            'persistence_seconds':TRACKING_PERSISTENCE_S,'max_ratio':shadow['max_ratio'],
            'last_ratio':shadow['last_ratio'],'trigger_sample':trigger_sample,
            'required_ticks':required_ticks if tracking_limits is not None else None,
            'physics_state':'unverified' if failure or in_flight else 'physics_frozen_at_observed_state',
            'qualification':'Public arm joint tracking only; frozen integration is not physical settling, object retention or contact evidence.'}
        if tracking_status in TRACKING_FAULTS and chunk.actions:
            endpoint={arm:plain(chunk.actions[-1].data.get(arm+'_arm_joint_state')) for arm in ('left','right')}
            fingerprint=hashlib.sha256(json.dumps(endpoint,sort_keys=True).encode()).hexdigest()
            counts=getattr(session,'_tracking_fault_fingerprints',{})
            tracking.update(endpoint_fingerprint=fingerprint,previous_same_endpoint=counts.get(fingerprint,0))
            counts[fingerprint]=counts.get(fingerprint,0)+1;session._tracking_fault_fingerprints=counts
        data = {
            "intent": intent["id"], "call_id": call_id, "before_observation": observation.extra["evidence_id"],
            "dependencies": execution_dependencies, "executed_actions": played,
            "accepted_actions": int(environment.take_action_cnt[0]) - first_step,
            "planned_actions": len(chunk.actions),
            "selected_command_coverage":"complete" if played==len(chunk.actions) else "partial",
            "tracking":tracking,
            "full_planned_actions":chunk.meta.get("full_planned_actions",len(chunk.actions)),
            "selected_actions":len(chunk.actions),
            "stop_reason":stop_reason if stop_reason!="selected_chunk_complete" else chunk.meta.get("selected_stop_reason",stop_reason), "command_refs": command_refs,
            "env_start": first_step, "env_end": int(environment.take_action_cnt[0]),
            "physics_start": physics_start,
            "physics_end": int(environment.sim.sim.current_time_step_index),
            "unknown_command": in_flight, "policy_stop": stop,
            "execution": ("outcome_unknown" if in_flight else "partial" if failure or operator_stop or tracking_status in ('interrupted','unknown') or
                          (played < chunk.meta.get("full_planned_actions",len(chunk.actions)) and not stop) else "complete"),
            "failure_type": failure, "last_recorded_execution_frame": last_frame,
            "tick_capture_mode":"proprioception_only" if sample is not None else "full_RGB_legacy",
            "plan": plain(chunk.meta),
        }
        receipt = session.evidence("receipt", data)
        if played:
            session.invalidate_opened_grips(dict(chunk.actions[played - 1].data), receipt["id"])
        if failure:
            fault_observation=None
            if failure_capture is not None:
                try:
                    fault_frame=failure_capture(observation.step+1)
                    fault_observation=fault_frame.extra['evidence_id']
                    trace.event('failure_RGB_capture',{'receipt':receipt['id'],'observation':fault_frame.extra['evidence_id'],
                        'unknown_command':in_flight,'qualification':'Current fault snapshot only; no command or inference retried'})
                except Exception as capture_error:
                    trace.event('failure_RGB_unavailable',{'receipt':receipt['id'],'error_type':type(capture_error).__name__,
                        'qualification':'Fault snapshot unavailable; keep original failure and known/unknown command coverage'})
            trace.event("terminal_pending", {"receipt": receipt["id"],
                "post_observation_status": "available" if fault_observation else "missing",
                "post_observation":fault_observation,"last_recorded_execution_frame": last_frame,
                "unknown_command": in_flight, "reason": "partial_execution_exception"})
        elapsed=time.perf_counter()-wall_start
        trace.event('execution_cost',{'receipt':receipt['id'],'command_wall_s':command_seconds,
            'capture_wall_s':capture_seconds,'other_host_wall_s':max(0.,elapsed-command_seconds-capture_seconds),
            'total_wall_s':elapsed,'tracking_shadow':shadow,
            'qualification':'Passive joint tracking statistics, not object/contact/holding checks. '
                'Wall interval ends before this audit record; not additional model input.'})
    return played, stop or operator_stop
