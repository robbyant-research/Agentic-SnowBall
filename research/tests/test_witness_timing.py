"""The timing comparison withholds one admitted packet without changing its body."""

import json
from types import SimpleNamespace

from snowball.body_index import query
from snowball.experience.witness_timing import WitnessTiming


def witness(view='body', receipt='source:e0002'):
    return {'status': 'PASS', 'view': view, 'witness_id': receipt,
            'witness': {'receipt': {'id': receipt}}, 'after_measured_body': {'measured': 'fixture'}}


def timing(mode):
    events = []
    return WitnessTiming(mode, SimpleNamespace(event=lambda kind, data: events.append((kind, data)))), events


def read(window, packet, *, attempt='read', used=4):
    return window.read(packet, [], attempt=attempt, used=used, observation='run:e0150')


def test_immediate_keeps_authorized_result_and_skips_previously_seen_sources():
    window, events = timing('immediate')
    window.seen.add('source:e0002')
    assert read(window, witness()) == (witness(), [])
    assert not events
    second = witness(receipt='source:e0003')
    assert read(window, second) == (second, [])
    assert events[0][1]['source_receipt'] == second['witness_id']
    assert window.withheld_receipt is None
    window.note_motion('hold', {}, 'motion', 'run:e0150', True)
    messages = []
    window.before_request(messages, 5, {'id': 'run:e0180', 'data': {'call_id': 'motion'}})
    assert not messages
    assert events[-1][1]['after_receipt'] == 'run:e0180'


def test_deferred_blocks_equivalent_reads_until_a_rejected_physical_attempt():
    window, events = timing('deferred')
    original = witness()
    frozen, _ = read(window, original)
    assert frozen['status'] == 'deferred' and 'after_measured_body' not in frozen
    assert window.withheld_receipt == original['witness_id']
    alias, _ = read(window, witness('rgb'), attempt='alias', used=5)
    assert alias['status'] == 'deferred'
    assert events[-1][1]['read_attempt'] == 'alias'
    window.note_motion('move_eef', {'preview': True}, 'preview', 'run:e0150', False)
    messages = []
    window.before_request(messages, 6, None)
    assert not messages
    window.note_motion('move_eef', {}, 'rejected', 'run:e0150', False)
    window.before_request(messages, 7, None)
    assert json.loads(messages[0]['content'])['interval'] == original
    assert messages[0]['role'] == 'user'
    assert events[-1][1]['motion']['admitted'] is False
    assert window.withheld_receipt is None
    window.before_request(messages, 8, None)
    assert len(messages) == 1


def test_deferred_is_bounded_by_three_requests_or_terminal():
    window, events = timing('deferred')
    read(window, witness())
    messages = []
    window.before_request(messages, 6, None)
    assert not messages
    window.before_request(messages, 7, None)
    assert json.loads(messages[0]['content'])['interval'] == witness()
    assert events[-1][1]['boundary'] == 'primary_request_window'
    other, terminal_events = timing('deferred')
    read(other, witness())
    other.close(4)
    other.before_request(messages, 8, None)
    assert len(messages) == 1 and terminal_events[-1][1]['boundary'] == 'terminal'


def test_body_index_removes_only_the_withheld_receipt():
    def endpoint(receipt):
        fields = ('arm', 'before', 'post', 'execution', 'executed_actions', 'duration_s',
                  'requested', 'position_error_m', 'orientation_error_deg')
        return {'run': 'source', 'sequence': 3, 'payload': json.dumps({
            **dict.fromkeys(fields), 'id': receipt, 'run': 'source', 'receipt': receipt,
            'execution': 'complete', 'executed_actions': 2, 'unknown_command': None, 'sequence': 3,
            'measured': {'grasp_world_m_wxyz': [0., 0., 0., 1., 0., 0., 0.]},
        })}

    store = SimpleNamespace(db=SimpleNamespace(
        execute=lambda sql, parameters: [endpoint('source:e0002'), endpoint('source:e0004')],
    ))
    settings = {'config': {}, 'run': 'current', 'frontier': {'source': 3}, 'arm': 'left', 'target': {'x': 0.}}
    assert len(query(store, **settings)['records']) == 2
    rows = query(store, **settings, withheld_receipt='source:e0002')['records']
    assert [row['receipt'] for row in rows] == ['source:e0004']
