"""Check a recorded model proposal in a reconstructed scene before any new inference."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import time

import numpy as np

from .execution import decide_while_frozen, execute_chunk
from .proposal_observation import load_anchor, matching_public_state
from .replay import load_prefix, replay_prefix
from .snapshots import sha256_file
from .trace import write_once


EXECUTION_PARAMETERS = ('control_hz', 'physics_dt', 'effective_parameters', 'public_action_contract_sha256')


class MotionCheckFinished(Exception):
    """Exit a diagnostic through the runner's ordinary cleanup."""


class InferenceDisabled:
    def complete(self, *args, **kwargs):
        raise RuntimeError('A public motion check cannot request model inference')


@dataclass(frozen=True)
class RecordedMotionCheck:
    prefix: dict
    proposal: dict
    source_files: dict[str, str]
    execution_parameters: dict
    live_exchange: Path | None
    proposal_observation: dict | None = None

    @property
    def provenance(self):
        return {'run': self.prefix['run'], 'endpoint': self.prefix['endpoint'],
                'recorded_proposal': self.proposal['attempt_id'], 'source_files': self.source_files,
                **({'proposal_observation': self.proposal_observation['id']} if self.proposal_observation else {})}


def load_check(config, *, runs, task, layout):
    run = (runs / config['source_run']).resolve()
    if run.parent != runs.resolve() or not (run/'final_memory.manifest.json').is_file():
        raise ValueError('Expected a sealed source under the configured runs directory')
    files = {str(run/'events.jsonl'): config['public_index_sha256']}
    for name in ('request', 'result', 'public_response'):
        files[config[name]['path']] = config[name]['sha256']
    if any(sha256_file(Path(path)) != expected for path, expected in files.items()):
        raise ValueError('Public replay inputs differ from their registration')

    request = json.loads(Path(config['request']['path']).read_bytes())
    proposal = json.loads(Path(config['result']['path']).read_bytes())
    if (proposal['state'] != 'complete'
            or proposal['attempt_id'] != request['attempt_id']
            or proposal['wire_sha256'] != request['wire_sha256']
            or proposal['public_response_sha256'] != config['public_response']['sha256']):
        raise ValueError('Expected the registered public move_eef proposal')
    observation = None
    if 'proposal_observation' in config:
        if 'live_exchange' in config:
            raise ValueError('Choose one admitted proposal source')
        anchor = config['proposal_observation']
        observation = load_anchor(anchor, runs=runs, request=request, proposal=proposal,
                                  public_response=config['public_response']['path'])
        files[anchor['path']] = anchor['sha256']
    elif proposal['tool'] != 'move_eef' or set(proposal['arguments']) != {'targets', 'note'}:
        raise ValueError('Expected the original registered move_eef proposal')
    prefix = load_prefix(run, config['observation'], task=task, layout=layout)
    chunks = [entry['actions'] for entry in prefix['chunks']]
    commands = json.dumps(chunks, separators=(',', ':')).encode()
    if (sha256(commands).hexdigest() != config['command_stream_sha256']
            or prefix['env_actions'] != config['recorded_controls']):
        raise ValueError('The public controls differ from the registered prefix')

    reset_only = not chunks
    if reset_only and (observation is None or observation['id'] != prefix['initial']['id']
                       or prefix['env_actions'] != 0):
        raise ValueError('A reset-only proposal requires the exact zero-control initial observation')
    reference, = [
        row for line in (run/'events.jsonl').read_text().splitlines()
        if (row := json.loads(line))['kind'] == 'known_config'
        and row['visibility'] == 'policy'
        and (reset_only or row['sequence'] < prefix['chunks'][-1]['post']['sequence'])
    ]
    path = Path(reference['path'])
    if path.resolve().parent != (run/'events').resolve() or sha256_file(path) != reference['sha256']:
        raise ValueError('The public execution parameters no longer match their source')
    event = json.loads(path.read_bytes())
    if any(event[key] != reference[key] for key in ('id', 'kind', 'sequence', 'visibility')):
        raise ValueError('The execution configuration has a different public event identity')
    if reset_only:
        start = event['payload'].get('episode_start_reference', {})
        if start.get('source_observation') != prefix['initial']['id']:
            raise ValueError('The recorded execution configuration does not bind the initial observation')
    execution = event['payload']['execution_protocol']
    exchange = Path(config['live_exchange']) if 'live_exchange' in config else None
    if exchange is not None and (not exchange.is_absolute() or not exchange.is_dir()):
        raise ValueError('The live comparison requires an admitted observation exchange directory')
    return RecordedMotionCheck(prefix, proposal, {**files, str(path): reference['sha256']},
                               {k: execution[k] for k in EXECUTION_PARAMETERS}, exchange, observation)


def depth_comparison(source, observed):
    original, current = source['depth_snapshots'], observed['depth_snapshots']
    if not original or set(original) != set(current):
        raise ValueError('Public depth view sets differ')
    results = {}
    for camera, a in original.items():
        b = current[camera]
        if any(sha256_file(Path(item['path'])) != item['sha256'] for item in (a, b)):
            raise ValueError('A recorded public depth frame no longer matches its digest')
        exact = a['sha256'] == b['sha256']
        result = {'exact': exact, 'source_depth_sha256': a['sha256'], 'observed_depth_sha256': b['sha256'],
                  'source_rgb_sha256': source['images'][camera]['sha256'],
                  'observed_rgb_sha256': observed['images'][camera]['sha256']}
        if not exact:
            u, v = (np.load(item['path'], allow_pickle=False) for item in (a, b))
            if u.shape != v.shape:
                raise ValueError('Public depth frame dimensions differ')
            finite_u, finite_v = np.isfinite(u), np.isfinite(v)
            diff = np.abs(u[finite_u & finite_v] - v[finite_u & finite_v])
            result.update(finite_mask_difference=int(np.count_nonzero(finite_u != finite_v)),
                          compared_pixels=int(diff.size),
                          mean_difference_m=float(np.mean(diff)) if diff.size else None,
                          pixels_over_half_mm=int(np.count_nonzero(diff > .0005)),
                          max_difference_m=float(np.max(diff)) if diff.size else None)
        results[camera] = result
    return results


def live_proposal(check, trace, session, frame, observation):
    exchange = check.live_exchange
    observed = observation.extra['evidence_id']
    path = trace.root / 'events' / (observed.split(':')[-1] + '.json')
    ready = exchange/'READY.json'
    ready_sha = write_once(ready, {
        'source_endpoint': check.prefix['endpoint'], 'scene_comparison': frame['id'],
        'observed': observed, 'event': str(path), 'event_sha256': sha256_file(path),
        'selected_arm': 'words_and_continuation',
    })
    output = exchange/'COMPARED_CHOICES.json'
    deadline = time.monotonic() + 600
    while not output.exists():
        if session.stop_requested() or (exchange/'STOP').exists() or time.monotonic() >= deadline:
            trace.event('live_public_comparison_ended', {'observation': observed, 'reason': 'no_verified_choices'})
            return None
        time.sleep(.2)
    result = json.loads(output.read_bytes())
    if result['ready_sha256'] != ready_sha or result['observed'] != observed:
        raise ValueError('The two choices do not belong to the frozen current observation')
    trace.event('live_public_comparison_result', {'observation': observed, 'path': str(output),
                                                  'sha256': sha256_file(output), 'status': result['status']})
    if result['status'] != 'complete':
        return None
    rows = result['arms']
    if set(rows) != {'words', 'words_and_continuation'} or rows['words']['attempt_id'] == rows['words_and_continuation']['attempt_id']:
        raise ValueError('Two separate public gateway replies are required')
    choice = rows['words_and_continuation']
    if any(row['state'] != 'complete' for row in rows.values()):
        raise ValueError('A comparison arm has no accepted tool reply')
    return choice


def run_check(check, *, environment, policy, trace, session, capture, observation, execution_protocol):
    sample = lambda step: capture(step, expose=False, rgb=False)
    observation, last_action, replay = replay_prefix(
        environment, check.prefix, trace=trace, session=session, capture=capture,
        observation=observation, sample=sample,
    )
    chunks = check.prefix['chunks']
    original = (chunks[-1]['post'] if chunks else check.prefix['initial'])['payload']
    actual = session.current_observation['data']
    fingerprints = {key: original['dependencies'][key] == actual['dependencies'][key]
                    for key in ('body', 'cameras', 'planner')}
    fingerprints['execution_parameters'] = all(execution_protocol[k] == check.execution_parameters[k]
                                               for k in EXECUTION_PARAMETERS)
    # The recorded hash includes package names and unused scoring code.
    execution_identity = {key: value['dependencies']['execution']
                          for key, value in (('source', original), ('replica', actual))}
    comparison = depth_comparison(original, actual)
    check_frame = session.evidence('public_motion_check_scene', {
        'source': check.prefix['endpoint'], 'observed': observation.extra['evidence_id'],
        'replay': replay['id'], 'configuration_matches': fingerprints, 'depth_views': comparison,
        'execution_fingerprints': execution_identity,
    })
    result = {
        'prefix_validation': check_frame['id'], 'prefix_controls': check.prefix['env_actions'],
        'recorded_proposal': check.proposal['attempt_id'], 'proposal_controls': 0,
        'receipt': None, 'post_observation': None, 'proposal_status': 'scene_comparison_only',
    }
    if not all(fingerprints.values()):
        return result
    if check.proposal_observation is not None:
        received = check.proposal_observation
        expected = received['payload']
        same = matching_public_state(expected, actual)
        public_depth = depth_comparison(expected, actual)
        same['depth_camera_bytes'] = all(row['exact'] for row in public_depth.values())
        anchor = session.evidence('proposal_observation_comparison', {
            'model_proposal': check.proposal['attempt_id'], 'submitted_observation': received['id'],
            'recaptured_observation': observation.extra['evidence_id'], 'matched': same,
            'views': public_depth,
        })
        result['proposal_observation_comparison'] = anchor['id']
        if not all(same.values()):
            return result
        proposal = check.proposal
    elif check.live_exchange is None:
        if not all(row['exact'] for row in comparison.values()):
            return result
        proposal = check.proposal
    else:
        proposal = decide_while_frozen(environment, lambda: live_proposal(
            check, trace, session, check_frame, observation,
        ))
        result['proposal_status'] = 'no_verified_live_choice'
        if proposal is None:
            return result
        result.update(live_attempt=proposal['attempt_id'], live_tool=proposal['tool'])
        if proposal['tool'] != 'move_eef':
            result['proposal_status'] = 'live_choice_no_direct_motion'
            return result

    if last_action is not None:
        policy.resume_executed_gripper_goals(last_action)
    candidate = session.evidence('replayed_public_proposal', {
        'original_attempt': proposal['attempt_id'], 'original_response': proposal['response_id'],
        'tool': proposal['tool'], 'arguments': proposal['arguments'], 'live_observation': check.live_exchange is not None,
        'before_observation': observation.extra['evidence_id'], 'scene_comparison': check_frame['id'],
    })
    outcome = decide_while_frozen(environment, lambda: policy._handle_motion(
        proposal['tool'], proposal['arguments'], observation,
    ))
    result.update(proposal=candidate['id'], proposal_status='rejected_by_host', tool_result=outcome.tool_result)
    if outcome.chunk is None:
        if proposal['tool'] == 'plan_motion' and not outcome.repairable:
            result['proposal_status'] = 'planning_only'
        return result
    controls, _ = execute_chunk(
        environment, outcome.chunk, trace=trace, session=session, capture=capture, observation=observation,
        call_id=proposal['attempt_id'], tracking_limits=policy._arm_step_limits, sample=sample,
        failure_capture=lambda step: capture(step, expose=True, fault=True),
    )
    receipt = session.last_receipt
    policy.confirm_executed(controls)
    policy.observe_execution_tracking(receipt['data'])
    post = capture(observation.step + 1, expose=True)
    result.update(proposal_status=receipt['data']['execution'], proposal_controls=controls,
                  receipt=receipt['id'], post_observation=post.extra['evidence_id'])
    return result
