"""Measure end-effector displacement at a publicly recorded completion stop."""

import json
import math

from ..state import compare_states


def _measured_state(observation):
    state = observation.get('canonical_state')
    if observation.get('body_measurement_status') != 'host_measured' or not state:
        return None
    if observation.get('coordinate_derivation') is not None:
        return None
    if not isinstance(state, dict):
        return None
    contract, arms = state.get('coordinate_contract'), state.get('arms')
    if not isinstance(contract, dict) or not contract.get('id') or not isinstance(arms, dict) or not arms:
        return None
    for arm in arms.values():
        if not isinstance(arm, dict):
            return None
        pose = arm.get('action_pose_world_m_wxyz', [])
        if (
            not isinstance(pose, (list, tuple))
            or len(pose) != 7
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in pose)
            or not math.isclose(math.hypot(*pose[3:]), 1.0, abs_tol=1e-5)
            or not arm.get('part_id')
            or not arm.get('part_version')
            or not isinstance(arm.get('action_dimensions'), dict)
            or not arm.get('action_dimensions')
        ):
            return None
    return state


def measure_at_stop(configuration, start, observed, stop, confirmation):
    """Compare the reset and the model's exact source frame at a zero-control stop."""
    events = (start, configuration, observed, stop, confirmation)
    if (
        tuple(event['kind'] for event in events)
        != ('observation', 'known_config', 'observation', 'receipt', 'observation')
        or len({event['id'].rsplit(':e', 1)[0] for event in events}) != 1
        or not all(a['sequence'] < b['sequence'] for a, b in zip(events, events[1:]))
    ):
        return None
    prior, config, end, receipt, last = (event['payload'] for event in events)
    reference = config.get('episode_start_reference') or {}
    end_trace = (receipt.get('plan') or {}).get('trace') or {}
    if (
        reference.get('source_observation') != start['id']
        or prior.get('after_receipt') is not None
        or end_trace.get('tool') != 'finish_task'
        or receipt.get('policy_stop') is not True
        or receipt.get('execution') != 'complete'
        or type(receipt.get('executed_actions')) is not int
        or receipt['executed_actions'] != 0
        or receipt.get('unknown_command') is not None
        or receipt.get('before_observation') != observed['id']
        or last.get('after_receipt') != stop['id']
    ):
        return None

    initial, final, confirmed = map(_measured_state, (prior, end, last))
    if not initial or not final or final != confirmed:
        return None
    contract = initial['coordinate_contract']
    initial_arms, final_arms = initial['arms'], final['arms']
    if (
        contract != config.get('coordinate_contract')
        or contract != final['coordinate_contract']
        or initial_arms.keys() != final_arms.keys()
        or any(
            (arm['part_id'], arm['part_version'])
            != (final_arms[name]['part_id'], final_arms[name]['part_version'])
            for name, arm in initial_arms.items()
        )
    ):
        return None
    initial_dimensions = {
        key: value for arm in initial_arms.values()
        for key, value in arm['action_dimensions'].items()
    }
    if reference.get('grasp_point_dimensions') != initial_dimensions:
        return None
    comparison = compare_states({'canonical_state': initial}, {'canonical_state': final})
    return {
        'source_refs': {
            'start_observation': start['id'],
            'start_configuration': configuration['id'],
            'source_observation': observed['id'],
            'stop_receipt': stop['id'],
            'confirmation_observation': confirmation['id'],
        },
        'coordinate_contract_id': contract['id'],
        'arms': {
            name: {
                'translation_mm': math.hypot(*difference['grasp_position_current_minus_source_m']) * 1000,
                'rotation_deg': difference['orientation_difference_deg'],
            }
            for name, difference in comparison['measured_differences'].items()
        },
        'qualification': 'Displacement of the measured end-effector action reference point from '
                         'episode start, with the shortest rotation angle. Apply task tolerances '
                         'from the public contract.',
    }


def read_at_completion(store, *, run, chain, configuration, through):
    """Resolve only source-time records inside this episode's request frontier."""
    summary = store.db.execute(
        "SELECT json_extract(episode.summary, '$.public_model_assessment') "
        'FROM episode_records AS episode JOIN evidence AS source ON source.id=episode.chain_ref '
        "WHERE episode.run=? AND source.id=? AND source.run=? "
        "AND source.kind='episode_chain' AND source.sequence<=?",
        (run, chain, run, through),
    ).fetchone()
    if summary is None or summary[0] is None:
        return None
    assessment = json.loads(summary[0])
    if not isinstance(assessment, dict) or (assessment.get('verdict'), assessment.get('role')) != (
        'model_declared_complete', 'primary'
    ):
        return None

    def read(kind, identifier):
        row = store.db.execute(
            'SELECT id, kind, sequence, payload FROM evidence '
            'WHERE id=? AND kind=? AND run=? AND sequence<=?',
            (identifier, kind, run, through),
        ).fetchone()
        return {**dict(row), 'payload': json.loads(row['payload'])} if row else None

    config = read('known_config', configuration)
    if config is None:
        return None
    reference = config['payload'].get('episode_start_reference') or {}
    start = read('observation', reference.get('source_observation'))
    observed = read('observation', assessment.get('source_observation'))
    stop = read('receipt', assessment.get('stop_receipt'))
    confirmation = read('observation', assessment.get('confirmation_observation'))
    if not all((start, observed, stop, confirmation)):
        return None
    attempt = assessment.get('native_attempt')
    if not attempt or stop['payload'].get('call_id') != attempt:
        return None
    return measure_at_stop(config, start, observed, stop, confirmation)
