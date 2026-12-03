"""An opt-in comparison of when a naturally requested public witness arrives."""

from hashlib import sha256
import json

from ..information import model_view
from .witness_readout import digest


class WitnessTiming:
    modes = ('immediate', 'deferred')
    request_window = 3

    def __init__(self, mode, trace):
        if mode not in self.modes:
            raise ValueError('Unknown witness timing assignment')
        self.mode, self.trace = mode, trace
        self.seen = set()
        self.trigger = None
        self.pending = None
        self.motion = None
        self.closed = False

    @property
    def withheld_receipt(self):
        return self.trigger['source_receipt'] if self.pending is not None else None

    def read(self, result, parts, *, attempt, used, observation):
        view = result.get('view')
        if result['status'] != 'PASS' or view not in ('body', 'rgb'):
            return result, parts
        source = result['witness']['receipt']['id']
        if source == self.withheld_receipt:
            self.trace.event('witness_timing_withheld_read', {
                'read_attempt': attempt, 'source_receipt': source, 'view': view,
            })
            return self._queued(result)
        if view == 'body' and self.trigger is None and source not in self.seen:
            packet = model_view(result)
            self.trigger = {
                'mode': self.mode, 'read_attempt': attempt, 'primary_request_count': used,
                'observation': observation, 'source_receipt': source,
                'packet_sha256': digest(packet),
            }
            self.trace.event('witness_timing_trigger', self.trigger)
            if self.mode == 'deferred':
                self.pending = packet
                return self._queued(result)
        if view == 'body':
            self.seen.add(source)
        return result, parts

    @staticmethod
    def _queued(result):
        return {'status': 'deferred', 'view': result['view'], 'witness_id': result['witness_id'],
                'qualification': 'The requested public interval is queued for later delivery.',
                'executed_actions': 0}, []

    def note_motion(self, name, arguments, attempt, observation, admitted):
        if (self.trigger is None or self.closed or self.motion is not None
                or name not in ('move_eef', 'execute_plan', 'hold')
                or (name == 'move_eef' and arguments.get('preview') is True)):
            return
        self.motion = {'attempt': attempt, 'tool': name, 'observation': observation, 'admitted': admitted}

    def before_request(self, messages, used, last_receipt):
        if self.trigger is None or self.closed:
            return
        if self.motion is not None:
            boundary = 'first_physical_attempt'
        elif used >= self.trigger['primary_request_count'] + self.request_window:
            boundary = 'primary_request_window'
        else:
            return
        after_receipt = ((last_receipt or {}).get('id') if self.motion is not None
                         and (last_receipt or {}).get('data', {}).get('call_id') == self.motion['attempt'] else None)
        record = {'boundary': boundary, 'motion': self.motion, 'after_receipt': after_receipt,
                  'primary_request_count': used, 'read_attempt': self.trigger['read_attempt']}
        if self.pending is not None:
            content = json.dumps({
                'kind': 'scheduled_public_interval_delivery',
                'read_attempt': self.trigger['read_attempt'],
                'interval': self.pending,
            }, ensure_ascii=False)
            messages.append({'role': 'user', 'content': content})
            record['scheduled_input_sha256'] = sha256(content.encode()).hexdigest()
        self.trace.event('witness_timing_window_closed', record)
        self.pending = None
        self.closed = True

    def close(self, used):
        if not self.closed:
            self.trace.event('witness_timing_window_closed', {
                'boundary': 'terminal' if self.trigger else 'no_qualifying_read',
                'read_attempt': self.trigger['read_attempt'] if self.trigger else None,
                'motion': self.motion, 'primary_request_count': used,
            })
            self.pending = None
            self.closed = True
