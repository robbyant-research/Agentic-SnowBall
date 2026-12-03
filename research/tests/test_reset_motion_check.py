"""Keep the initialized policy gripper state when no command has run."""

from types import SimpleNamespace
from unittest.mock import Mock

from snowball import public_motion_replay


def test_zero_control_reset_preserves_policy_gripper_defaults(monkeypatch):
    clock = {key: 0 for key in public_motion_replay.EXECUTION_PARAMETERS}
    source = {'dependencies': dict.fromkeys(('body', 'cameras', 'planner', 'execution'), 'same')}
    observation = SimpleNamespace(extra={'evidence_id': 'fresh:e000003'})
    check = public_motion_replay.RecordedMotionCheck(
        prefix={'initial': {'payload': source}, 'chunks': [], 'endpoint': 'source:e000003', 'env_actions': 0},
        proposal={'attempt_id': 'native', 'response_id': 'response', 'tool': 'move_eef', 'arguments': {}},
        source_files={}, execution_parameters=clock, live_exchange=None,
    )
    monkeypatch.setattr(public_motion_replay, 'replay_prefix',
                        lambda *args, **kwargs: (observation, None, {'id': 'reset-proof'}))
    monkeypatch.setattr(public_motion_replay, 'depth_comparison',
                        lambda *args: {'cam_head': {'exact': True}})
    monkeypatch.setattr(public_motion_replay, 'decide_while_frozen', lambda _env, callback: callback())
    session = Mock()
    session.current_observation = {'data': source}
    session.evidence.side_effect = lambda kind, data: {'id': kind}
    policy = Mock()
    policy._handle_motion.return_value = SimpleNamespace(chunk=None, tool_result='fixture plan rejected')
    result = public_motion_replay.run_check(check, environment=None, policy=policy, trace=None, session=session,
                                            capture=None, observation=observation, execution_protocol=clock)
    policy.resume_executed_gripper_goals.assert_not_called()
    policy._handle_motion.assert_called_once_with('move_eef', {}, observation)
    assert result['proposal_status'] == 'rejected_by_host' and result['proposal_controls'] == 0
