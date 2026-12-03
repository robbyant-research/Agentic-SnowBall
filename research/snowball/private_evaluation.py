"""Native scoring state, isolated from robot control and model observations.

Only the first native terminal judgement on the executed prefix is recorded.
Stopping early does not force final checks or append physical actions. A missing
terminal judgement is distinct from a native failure in the private report.
"""
from __future__ import annotations

from types import MethodType

OFFICIAL_PROCESS_SCORE = 'robodojo_official_executed_prefix_v1'
MAKE_TOAST_PROCESS_SCORE = 'robodojo_make_toast_executed_prefix_v1'
PROCESS_SCORE_FIELDS = ('process_score_100', 'process_score_protocol', 'score_cut', 'process_score_error',
                        'native_process_score', 'process_score_action_count')


def process_score_mode(task, setting=True):
    if setting is False or setting is None:
        return False
    if setting is True or setting == OFFICIAL_PROCESS_SCORE:
        return OFFICIAL_PROCESS_SCORE
    if setting == MAKE_TOAST_PROCESS_SCORE and task == 'make_toast':
        return MAKE_TOAST_PROCESS_SCORE
    raise ValueError('Invalid process-score protocol for this task')


def process_score_fields(result):
    return {field: result[field] for field in PROCESS_SCORE_FIELDS if field in result}


class PrivateEvaluation:
    def __init__(self, environment, trace, *, process_score=False):
        if environment.num_envs != 1:
            raise ValueError('An isolated episode requires one environment instance')
        if any(environment.end_flag):
            raise ValueError('Cannot install evaluation isolation on an ended or invalid initial scene')
        self.environment = environment
        self.trace = trace
        self.first_terminal = None
        # The direct Boolean opt-in predates the general benchmark score mode.
        self.process_score = MAKE_TOAST_PROCESS_SCORE if process_score is True else process_score
        self.score_at_first_terminal = None
        self.has_native_score = False
        if self.process_score == MAKE_TOAST_PROCESS_SCORE:
            environment.get_score()
            self.has_native_score = True
            manager = environment.reward_manager
            meta = manager.score_meta[0]
            if meta['mode'] != 'transition' or meta['gradient'] != [25, 50] or len(manager.score_list[0]) != 2:
                raise ValueError('Native make_toast transition score did not register')
        elif self.process_score == OFFICIAL_PROCESS_SCORE:
            # Match RoboDojo's evaluation client. A task without a separate
            # scorer receives binary credit from its native outcome.
            register = getattr(environment, 'get_score', None)
            if callable(register):
                register()
                self.has_native_score = True
        environment.is_episode_end = MethodType(lambda _environment: self.poll(), environment)

    def control_exhausted(self):
        env = self.environment
        return int(env.take_action_cnt[0]) >= env.step_lim

    def poll(self):
        env = self.environment
        if self.first_terminal is None:
            final_check = self.control_exhausted() or not env.success[0]
            reward = env.reward_manager.get_reward(final_check=final_check)[0]
            reached = reward > 1 - 1e-3
            if reached or self.control_exhausted() or not env.success[0]:
                self.first_terminal = {
                    'official_success': bool(reached),
                    'native_terminal_action_count': int(env.take_action_cnt[0]),
                    'final_check': bool(final_check),
                    'qualification': 'First native terminal judgement on the executed prefix; not a current-state or stability predicate.',
                }
                if self.process_score:
                    self.score_at_first_terminal = self._cached_score()
                self.trace.event('first_native_terminal', self.first_terminal, visibility='private')
        # Do not set end_flag, render a last frame, reject commands on reward,
        # or expose the scorer's success/alive flag to the actor or manager.
        return self.control_exhausted()

    def _cached_score(self):
        if not self.has_native_score:
            return 0.0
        try:
            native = float(self.environment.reward_manager.get_score()[0])
        except (IndexError, TypeError, ValueError, OverflowError):
            return None
        if self.process_score == MAKE_TOAST_PROCESS_SCORE:
            return native if native in (0, 25, 50) else None
        return native if 0 <= native <= 100 else None

    def result(self):
        result = {
            'official_success': (self.first_terminal or {}).get('official_success'),
            'native_terminal_observed': self.first_terminal is not None,
            'first_terminal': self.first_terminal,
            'qualification': 'Research evaluation only. No terminal judgement means the executed prefix ended before a native verdict; no forced final check or padding.',
        }

        if self.process_score:
            # Both outcome and score use the first terminal prefix when it exists.
            native = self.score_at_first_terminal if self.first_terminal is not None else self._cached_score()
            if self.process_score == OFFICIAL_PROCESS_SCORE:
                result['native_process_score'] = native
                result['process_score_action_count'] = (
                    self.first_terminal['native_terminal_action_count'] if self.first_terminal is not None
                    else int(self.environment.take_action_cnt[0])
                )
            result['process_score_protocol'] = self.process_score
            result['score_cut'] = 'first_native_terminal' if self.first_terminal is not None else 'executed_prefix_end'
            if result['official_success'] is True and self.process_score == OFFICIAL_PROCESS_SCORE:
                result['process_score_100'] = 100
            elif native is None:
                result['process_score_error'] = ('unexpected_native_make_toast_score'
                    if self.process_score == MAKE_TOAST_PROCESS_SCORE else 'unexpected_native_process_score')
            else:
                result['process_score_100'] = 100 if result['official_success'] is True else native
        return result
