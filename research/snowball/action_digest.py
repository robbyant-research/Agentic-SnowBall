"""Historical request, execution coverage and body measurements, kept distinct."""
from __future__ import annotations

import hashlib,json,math
from .state import body_transition, requested_change


def approval_summary(delivery):
    if delivery is None:return None
    return {'current_observation_id':delivery.get('observation_id'),
        'current_view_count':len(delivery.get('views',[])),
        'historical_view_count':len(delivery.get('historical_views',[])),
        'first_current_view_delivery':delivery.get('first_current_view_delivery'),
        'approval_native_attempt_id':delivery.get('approval_native_attempt_id'),
        'provenance':delivery.get('provenance'),
        'delivery_set_sha256':hashlib.sha256(json.dumps(delivery,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest(),
        'qualification':'Compact controller provenance only. Original receipt archive retains the full delivered-view list; '
            'this summary grants no image/raw permission and does not prove current retention, interpretation, applicability or success.'}


def digest(receipt, *, before=None, post=None, physics_dt_s=None, request=None):
    plan = receipt.get('plan', {})
    stage=plan.get('stage_arguments',{})
    speed=stage.get('speed_scale') if isinstance(stage,dict) else None
    explicit_speed=(isinstance(speed,(int,float)) and not isinstance(speed,bool) and math.isfinite(speed) and .25<=speed<=1.)
    if 'stage_arguments' in plan:request=plan['stage_arguments']
    result = {
        'requested': {
            'named_dimensions': {arm: detail.get('named', {}) for arm, detail in plan.get('trace', {}).get('arms', {}).items()},
            'planner_targets': {arm: detail.get('target_pose') for arm, detail in plan.get('trace', {}).get('arms', {}).items()},
            'limits': {key: (request or {}).get(key) for key in
                       ('preview', 'execute_max_s', 'max_duration_s', 'max_joint_travel_deg')},
            'limits_source': 'recorded_policy_arguments' if request is not None else 'unknown_no_linked_policy_decision',
            'limits_absent_from_request': [key for key in ('preview', 'execute_max_s', 'max_duration_s', 'max_joint_travel_deg')
                                          if request is not None and key not in request],
            'speed_scale':speed if explicit_speed else None,
            'speed_scale_source':'recorded_stage_arguments.speed_scale' if explicit_speed else 'unknown_no_valid_explicit_stage_scale',
            'frame': 'Recorded action contract; named world positions and planner flange poses are distinct.'},
        'plan': {key: plan.get(key) for key in ('full_planned_actions', 'full_duration_s',
                    'cumulative_joint_travel_deg', 'max_single_joint_travel_deg',
                    'selected_actions', 'selected_stop_reason', 'full_plan_ref')},
        'execution': {key: receipt.get(key) for key in ('execution', 'executed_actions',
                      'accepted_actions', 'planned_actions', 'stop_reason', 'failure_type', 'unknown_command')},
        'source_dependencies': receipt.get('dependencies', {}),
        'decision_provenance': {key:plan.get(key) for key in ('stage_plan','stage_index',
            'decision_source_observation_id','planning_start_observation_id','planning_start_kind',
            'planning_start_source','stage_constraints','execution_strategy','proposal_source_observation_id',
            'approval_source_observation_id','execution_handle','cache_chunk_sha256')},
        'measured': None,
        'qualification': 'Historical observations, not a current action plan, preference, contact or holding proof. '
                         'Command completion does not certify target arrival. Missing fields remain unknown.'}
    result['decision_provenance']['approval_delivery']=approval_summary(plan.get('approval_delivery'))
    if before is not None and post is not None:
        transition = body_transition(before, receipt, post, physics_dt_s)
        goal_difference = transition.pop('measured_target_residual')
        scope = plan.get('selected_stop_reason')
        whole = (scope == 'full_plan_selected' and receipt.get('execution') == 'complete'
            and receipt.get('unknown_command') is None and bool(receipt.get('executed_actions'))
            and receipt.get('executed_actions') == plan.get('selected_actions'))
        result['requested']['world_change_from_measured_before'] = requested_change(receipt, before)
        result['measured'] = {
            'pose_sources': 'Exact source-time poses are in the separately delivered before/post body observations.',
            'arm_joint_angles_rad': {
                phase: {key: value for key, value in payload.get('state', {}).items()
                        if key.endswith('_arm_joint_state')}
                for phase, payload in (('before', before), ('post', post))},
            'world_body_transition': {key:transition[key] for key in ('measured_change','physics_steps','physics_duration_s',
                 'physics_dt_s','readout_qualification','qualification')},
            'requested_goal_difference': goal_difference,
            'goal_comparison_scope': 'full_selected_plan' if whole else
                'full_request_only_not_selected_endpoint; arrival_not_assessed; do not treat a deliberate prefix as tracking failure',
            'selected_endpoint_pose_comparison': 'unknown_no_selected_endpoint_EEF_pose' if not whole
                else 'same_as_full_requested_goal'}
    return result
