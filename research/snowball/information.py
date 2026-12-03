"""The model-visible boundary; immutable source records remain untouched.

This is an information policy, not a claim that historical interpretations were
formed without labels. Public controller receipts are not task outcome labels.
"""
from __future__ import annotations

import re
import copy
import json


SENSOR_SOURCE_KINDS = frozenset({
    'observation', 'execution_frame', 'receipt', 'known_config',
    'surface_inspection', 'grasp_offset_measurement', 'path_validation', 'planning_feedback',
    'screen_direction_estimate',
    'planning_result', 'validated_action_plan', 'attachment_change',
    'attachment_observation', 'task_specification', 'task_contract_amendment',
    'task_clarification_request', 'policy_decision', 'episode_chain',
    'episode_outline', 'episode_cost', 'prefix_replay_complete',
})

# The same projection applies to source pages and their compact readouts. In
# particular, nesting a result in a case must not reopen the evaluation channel.
PRIVATE_FIELDS = frozenset({
    'official_success', 'official_end_flag', 'task_outcome',
    'source_episode_results', 'episode_result_scope', 'result_ref',
    'process_score_100', 'process_score_protocol', 'process_score_error', 'score_cut',
    'native_process_score', 'process_score_action_count',
    'env_step', 'env_steps', 'env_actions', 'env_start', 'env_end', 'remaining_steps',
    'step_lim', 'step_limit', 'env_step_limit', 'simulation_budget',
    'physics_step', 'physics_steps', 'physics_start', 'physics_end',
    'physics_step_before', 'physics_step_after', 'physics_time',
    'physics_dt', 'physics_dt_s', 'capture_timing',
})
PRIVATE_END_REASONS = frozenset({
    'native_episode_end', 'official_environment_end', 'official_success',
    'official_end_without_success', 'policy_stop_before_environment_end',
    'ended_without_official_environment_boundary',
})


def model_view(value):
    """Return a copy without simulator counters or outcome-derived fields."""
    if isinstance(value, dict):
        return {key: model_view(item) for key, item in value.items()
                if key not in PRIVATE_FIELDS}
    if isinstance(value, (list, tuple)):
        return [model_view(item) for item in value]
    if isinstance(value, str) and value in PRIVATE_END_REASONS:
        return 'recorded_execution_boundary; cause_not_available'
    if isinstance(value, str) and _EXPLICIT_PRIVILEGE.search(value):
        return '[Historical evaluation text unavailable; read physical sources for the applicable observation.]'
    return value


def source_view(kind, value):
    if kind not in SENSOR_SOURCE_KINDS:
        raise ValueError('This record is not an available physical/task evidence source')
    if not text_available(value):
        raise ValueError('This source contains unavailable historical evaluation information; request physical endpoints instead')
    return model_view(value)


def _text_view(text):
    prefix = 'RGB_REFERENCE ' if text.startswith('RGB_REFERENCE ') else ''
    raw = text[len(prefix):]
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        for tag in ('SNOWBALL_CONTEXT', 'SNOWBALL_PREPARATION'):
            opening, closing = '<'+tag+'>', '</'+tag+'>'
            if opening in text and closing in text:
                start, rest = text.split(opening, 1)
                middle, end = rest.split(closing, 1)
                leading=middle[:len(middle)-len(middle.lstrip())]
                trailing=middle[len(middle.rstrip()):]
                return start+opening+leading+_text_view(middle.strip())+trailing+closing+end
        return text
    return prefix+json.dumps(model_view(parsed), ensure_ascii=False)


def model_messages(messages):
    """Project before native request hashing, persistence and session deltas."""
    result = copy.deepcopy(messages)
    for message in result:
        content = message.get('content')
        if isinstance(content, str):
            message['content'] = _text_view(content)
        elif isinstance(content, list):
            for part in content:
                if part.get('type') == 'text':
                    part['text'] = _text_view(part.get('text', ''))
    return result


_EXPLICIT_PRIVILEGE = re.compile(
    r'\b(?:native_episode_end|official_environment_end|remaining_steps|step_lim(?:it)?|env_steps?|env_actions|physics_steps?|physics_dt(?:_s)?|physics_time)\b'
    r'|\bofficial_success[\"\x27]?\s*[=:]'
    r'|\b(?:process_score_100|native_process_score|process_score_action_count)[\"\x27]?\s*[=:]'
    r'|\bofficial\s+(?:success|failure|outcome)\s*(?:is\s+|[:=]\s*)(?:true|false|0|1|pass|fail)\b'
    r'|\b(?:(?:successful|failed)\s+whole[- ](?:trace|episode)|whole[- ](?:trace|episode)\s+(?:success|failure|outcome))\s+labels?\b'
    r'|\b(?:env\s+steps?\s+remaining|remaining\s+(?:environment\s+)?steps?)\b',
    re.IGNORECASE)


def text_available(value):
    """Block explicit privileged text before either retrieval branch.

    This narrow guard does not certify arbitrary prose or erase legacy training
    history. Statements that an observation does not prove success stay useful.
    """
    if isinstance(value, str):
        return _EXPLICIT_PRIVILEGE.search(value) is None
    if isinstance(value, dict):
        return all(text_available(item) for key, item in value.items()
                   if key not in PRIVATE_FIELDS and not (
                       key in ('termination','stop_reason') and isinstance(item,str) and item in PRIVATE_END_REASONS))
    if isinstance(value, (list, tuple)):
        return all(text_available(item) for item in value)
    return True
