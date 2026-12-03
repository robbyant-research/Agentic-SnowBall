"""Finite actor proposals, executed from measured starts without a plan scheduler."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, replace

MAX_STAGES = 4
MAX_COMMITTED_STAGES = 2
POSE_AXES = ('x', 'y', 'z', 'pitch_deg', 'roll_deg', 'yaw_deg')


@dataclass(frozen=True)
class StageProposal:
    """A high-level proposal, not a chunk of native robot actions."""
    plan: dict


def validate(arguments, parse_targets):
    if set(arguments) - {'stages', 'preview', 'camera', 'memory_context', 'attachment_updates'}:
        raise ValueError('Unknown stage-plan fields')
    if type(arguments.get('preview', False)) is not bool:
        raise ValueError('preview must be boolean')
    stages = arguments.get('stages')
    if not isinstance(stages, list) or not 1 <= len(stages) <= MAX_STAGES:
        raise ValueError('Provide one to four stages')
    parsed = []
    allowed = {'targets', 'observe_after', 'expect_note', 'expect_fingers_m',
               'max_position_error_m', 'max_orientation_error_deg',
               'execute_max_s', 'max_duration_s', 'max_joint_travel_deg'}
    for stage in stages:
        if not isinstance(stage, dict) or set(stage) - allowed:
            raise ValueError('Unknown stage fields')
        arms, error = parse_targets(stage.get('targets'))
        if error:
            raise ValueError(error)
        for arm, axes in arms.items():
            if set(axes) - {'gripper'} and not set(POSE_AXES) <= set(axes):
                raise ValueError('Each moving arm needs all six absolute pose dimensions')
        if type(stage.get('observe_after')) is not bool:
            raise ValueError('Every stage needs observe_after')
        if not isinstance(stage.get('expect_note'), str) or not 1 <= len(stage['expect_note']) <= 500:
            raise ValueError('State a short expected visible response, including uncertainty')
        for key in ('max_position_error_m', 'max_orientation_error_deg', 'execute_max_s',
                    'max_duration_s', 'max_joint_travel_deg'):
            value = stage.get(key)
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
                raise ValueError(key + ' must be positive and finite')
        fingers = stage.get('expect_fingers_m', {})
        if not isinstance(fingers, dict) or set(fingers) - {'left', 'right'}:
            raise ValueError('expect_fingers_m maps arms to a measured two-finger interval')
        for limits in fingers.values():
            if (not isinstance(limits, list) or len(limits) != 2 or
                    any(type(x) not in (int, float) or not math.isfinite(x) for x in limits) or limits[0] > limits[1]):
                raise ValueError('Finger interval must be [lower_m, upper_m] for both measured fingers')
        parsed.append(arms)
    # Jaw commands are information boundaries, even repeated ones. The model
    # can propose a longer intent, but at most two stages are committed here.
    end = min(len(stages), MAX_COMMITTED_STAGES)
    for i, (stage, arms) in enumerate(zip(stages, parsed)):
        if stage['observe_after'] or any('gripper' in axes for axes in arms.values()):
            end = min(end, i + 1)
    for i, stage in enumerate(stages[:end - 1]):
        if any(set(x) - {'gripper'} for x in parsed[i].values()) and any(
                stage.get(key) is None for key in ('max_position_error_m', 'max_orientation_error_deg')):
            raise ValueError('To continue automatically, declare acceptable measured arm position/orientation error')
    proposed = copy.deepcopy(stages)
    digest = hashlib.sha256(json.dumps(proposed, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return {'id': digest, 'stages': proposed, 'committed_count': end}


def measured_check(stage, receipt, before, post, *, require_arrival):
    """Only body telemetry. Never infer object holding or physical task success."""
    from .state import tracking_residual
    import numpy as np
    if receipt.get('execution') != 'complete' or receipt.get('unknown_command'):
        return 'execution_partial_or_unknown'
    moving = [a for a, d in receipt.get('plan', {}).get('trace', {}).get('arms', {}).items() if d.get('target_pose')]
    if moving:
        old,new=before.get('canonical_state',{}),post.get('canonical_state',{})
        contract=old.get('coordinate_contract',{}).get('id')
        if not contract or contract!=new.get('coordinate_contract',{}).get('id'):
            return 'body_comparison_unknown'
        for arm in moving:
            old_body=before.get('dependencies',{}).get('body') or old.get('arms',{}).get(arm,{}).get('part_version')
            new_body=post.get('dependencies',{}).get('body') or new.get('arms',{}).get(arm,{}).get('part_version')
            if old_body is None or old_body!=new_body:return 'body_comparison_unknown'
        try:residual = tracking_residual(receipt, post)
        except (ValueError,TypeError,KeyError,ZeroDivisionError):return 'body_measurement_unknown'
        for arm in moving:
            value = residual['measured_differences'].get(arm, {})
            delta = value.get('grasp_position_current_minus_source_m')
            angle = value.get('orientation_difference_deg')
            if delta is None or angle is None or not np.isfinite([*delta, angle]).all():
                return 'body_measurement_unknown'
            if stage.get('max_position_error_m') is None or stage.get('max_orientation_error_deg') is None:
                if require_arrival:return 'arrival_tolerance_not_declared'
                continue
            if np.linalg.norm(delta) > stage['max_position_error_m'] or angle > stage['max_orientation_error_deg']:
                return 'measured_arm_deviation'
    # A closing command is allowed to stop on an object. Its commanded endpoint
    # is not a tracking target for this check; only the actor's explicit interval.
    for arm, (lower, upper) in stage.get('expect_fingers_m', {}).items():
        value = post.get('measured_finger_joints_m', {}).get(arm)
        if value is None or len(value) != 2 or not np.isfinite(value).all():
            return 'finger_measurement_unknown'
        if any(not lower <= x <= upper for x in value):
            return 'measured_finger_deviation'
    return None


def execute(policy, plan, observation, *, session, capture, execute_chunk, call_id):
    """No inference here. Every stage invokes the existing live-start planner."""
    from .trace import plain
    origin = observation.extra['evidence_id']
    records = []
    reason = 'checkpoint'
    stopped = False
    next_proposal=0
    for i, stage in enumerate(plan['stages'][:plan['committed_count']]):
        if session.stop_requested():
            reason, stopped = 'operator_stop', True
            break
        request = {'targets': stage['targets'], 'note': stage['expect_note'], **{
            k: stage[k] for k in ('execute_max_s', 'max_duration_s', 'max_joint_travel_deg') if k in stage}}
        # Distinct invocation, same actor call. Binds digest limits/provenance to
        # exactly this stage, rather than interpreting the list as a single move.
        session.trace.event('stage_request', {'tool': 'move_eef', 'arguments': request,
            'call_id': call_id, 'observation_id': origin,
            'decision_source_observation_id': origin,
            'planning_start_observation_id': observation.extra['evidence_id'],
            'stage_plan': plan['id'], 'stage_index': i, 'origin': origin,
            'qualification': 'Actor-proposed stage; host did not select its target.'})
        outcome = policy._handle_motion('move_eef', request, observation)
        if outcome.chunk is None:
            reason = 'stage_plan_refused'
            records.append({'index': i, 'control_executed': False, 'feedback': outcome.tool_result})
            break
        chunk = replace(outcome.chunk, meta={**outcome.chunk.meta,
            'stage_plan': plan['id'], 'stage_index': i, 'stage_arguments': request,
            'stage_constraints':{k:stage[k] for k in ('observe_after','expect_note','expect_fingers_m',
                'max_position_error_m','max_orientation_error_deg') if k in stage},
            'decision_source_observation_id': origin,
            'planning_start_observation_id': observation.extra['evidence_id']})
        before=session.current_observation['data']
        played, stopped = execute_chunk(chunk, observation)
        policy.confirm_executed(played)
        observation = capture(observation.step + 1, expose=True)
        receipt = session.last_receipt
        records.append({'index': i, 'control_executed': bool(played), 'receipt': receipt['id'],
            'post_observation': observation.extra['evidence_id'], 'expect_note': stage['expect_note']})
        reason = measured_check(stage, receipt['data'], before,session.current_observation['data'],
            require_arrival=i+1<plan['committed_count']) or 'checkpoint'
        if receipt['data'].get('execution')=='complete' and not receipt['data'].get('unknown_command'):
            next_proposal=i+1
        if stopped or reason != 'checkpoint':
            break
    result = {'stage_plan': plan['id'], 'source_observation': origin,
        'proposed_count': len(plan['stages']), 'committed_count': plan['committed_count'],
        'stages': records, 'return_reason': reason, 'remaining_proposals': plain(plan['stages'][next_proposal:]),
        'qualification': 'Stale unfinished/uncommitted proposals, never latched. An interrupted stage may have an executed prefix: '
                         'read its receipt before replanning; these are not all zero-action stages. '
                         'First compare actual RGB with the expectations; then replace or resubmit. Executed controls do not prove object response.'}
    session.trace.event('stage_plan_return', result)
    policy._messages.append({'role': 'user', 'content': json.dumps(result)})
    return observation, stopped
