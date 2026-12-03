"""Complete retained reads can support a declaration. Pointers and stale inputs cannot."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from snowball.experience.witness_attribution import BASIS, record_attribution, witness_delivery
from snowball.experience.witness_readout import digest
from snowball.trace import RunTrace
from snowball.transport.actor_context import ActorTurn


class WitnessAttributionTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        trace = RunTrace(root / 'live', {})
        self.observation = 'live:e000005'
        self.session = SimpleNamespace(
            trace=trace, current_observation={'id': self.observation},
            source_archive=SimpleNamespace(
                current_scope=lambda _: True,
                index={'stages': {'stage_a': {
                    'source': 'past', 'members': ['past:e000010'], 'first_receipt': 'past:e000010',
                }}},
            ),
        )
        self.basis = {'witness_id': 'stage_a', 'view': 'stage',
                      'observed': 'Observed a similar public condition.', 'changed_choice': True}

    def turn(self, attempt, *, tool, arguments=None, conversation=()):
        return ActorTurn(
            attempt=attempt, session='same_session', input_sha256=f'sha-{attempt}',
            tool=tool, arguments=arguments or {}, conversation=conversation,
            observation=self.observation,
        )

    def window(self, query, packet, *, basis=None):
        return (
            query,
            self.turn('decision', tool='move_eef', arguments={BASIS: basis or self.basis},
                      conversation=({'role': 'tool', 'tool_call_id': query.attempt,
                                     'content': json.dumps(packet)},)),
        )

    def register_stage(self, mode):
        query = self.turn('read', tool='query_experience', arguments={'level': 'case'})
        stage = {'witness_id': 'stage_a'}
        if mode == 'full':
            stage['original_actor_statement'] = {'observation': 'Original wording.'}
        packet = {'read_handle': 'case_reply', 'original_actor_stages': {'mode': mode, 'stages': [stage]}}
        self.session.trace.event('authored_case_stage_offer', {
            'query_attempt': query.attempt, 'native_session_id': query.session,
            'query_input_sha256': query.input_sha256, 'case_read_handle': packet['read_handle'],
            'mode': mode, 'packet_hashes': {'stage_a': digest(stage)},
        })
        return query, packet

    def test_stage_requires_the_original_full_reply(self):
        query, packet = self.register_stage('full')
        window = self.window(query, packet)
        received = witness_delivery(self.session, 'stage_a', 'stage', window, None)
        self.assertEqual(received['read_attempt'], 'read')
        self.assertEqual(received['delivery_attempt'], 'decision')
        self.assertEqual(received['read_reply_sha256'], digest(packet))
        packet['original_actor_stages']['stages'][0]['original_actor_statement']['observation'] = 'Edited.'
        self.assertIsNone(witness_delivery(self.session, 'stage_a', 'stage', self.window(query, packet), None))

    def test_pointers_and_context_without_its_read_do_not_bind(self):
        query, packet = self.register_stage('pointer')
        self.assertIsNone(witness_delivery(self.session, 'stage_a', 'stage', self.window(query, packet), None))
        query, packet = self.register_stage('full')
        self.assertIsNone(witness_delivery(self.session, 'stage_a', 'stage', self.window(query, packet)[1:], None))

    def test_source_page_full_words_only(self):
        query = self.turn('page', tool='view_observed_interval')
        for mode in ('chronological', 'directory'):
            with self.subTest(mode=mode):
                entry = {'stage': 'stage_a', 'receipt': 'e000010'}
                if mode == 'chronological':
                    entry['notes'] = ['Source wording.']
                packet = {'mode': mode, 'source': 'past', 'entries': [entry], 'status': 'PASS'}
                self.session.trace.event('actor_source_view_offer', {
                    'query_attempt': query.attempt, 'native_session_id': query.session,
                    'query_input_sha256': query.input_sha256, 'mode': mode,
                    'source_page_sha256': digest(packet), 'stage_ids': ['stage_a'],
                })
                link = witness_delivery(self.session, 'stage_a', 'stage', self.window(query, packet), None)
                self.assertEqual(link is not None, mode == 'chronological')

    def interval(self, view):
        receipt = 'past:e000010'
        query = self.turn('read', tool='view_observed_interval',
                          arguments={'witness_id': receipt, 'view': view})
        packet = {'status': 'PASS', 'witness_id': receipt, 'kind': 'observed_interval', 'view': view}
        if view == 'rgb':
            packet['frames'] = [
                {'observation_id': obs, 'camera': 'cam_head', 'sha256': end,
                 'source_episode': 'past', 'witness_id': receipt, 'witness_end': end}
                for obs, end in (('past:e000009', 'before'), ('past:e000011', 'after'))
            ]
        self.session.trace.event('observed_interval_read', {
            'native_attempt_id': query.attempt, 'arguments': query.arguments,
            'status': 'PASS', 'reply_sha256': digest(packet),
        })
        return receipt, query, packet

    def test_body_requires_the_exact_logged_readout(self):
        receipt, query, packet = self.interval('body')
        self.assertIsNotNone(witness_delivery(self.session, receipt, 'body', self.window(query, packet), None))
        packet['body'] = 'Unlogged change.'
        self.assertIsNone(witness_delivery(self.session, receipt, 'body', self.window(query, packet), None))

    def test_rgb_requires_both_frames_on_current_native_input(self):
        receipt, query, packet = self.interval('rgb')
        window = self.window(query, packet)
        images = [{**frame, 'temporal_role': 'historical_observed_interval'} for frame in packet['frames']]
        delivery = {'native_attempt_id': 'decision', 'native_session_id': 'same_session',
                    'input_sha256': 'sha-decision', 'views': images}
        self.assertIsNotNone(witness_delivery(self.session, receipt, 'rgb', window, delivery))
        missing = {**delivery, 'views': images[:1]}
        self.assertIsNone(witness_delivery(self.session, receipt, 'rgb', window, missing))
        later = (*window, self.turn('later', tool='hold'))
        self.assertIsNone(witness_delivery(self.session, receipt, 'rgb', later, delivery))

    def test_record_requires_the_current_native_declaration_and_observation(self):
        query, packet = self.register_stage('full')
        window = self.window(query, packet)
        with patch('snowball.experience.witness_attribution.accepted_actor_context', return_value=window):
            result = record_attribution(self.session, self.basis, 'move_eef', 'decision', None)
            self.assertEqual(result['native_attempt_id'], 'decision')
            self.assertEqual(result['observation'], self.observation)
            self.assertIsNone(record_attribution(
                self.session, {**self.basis, 'changed_choice': False}, 'move_eef', 'decision', None,
            ))
        stale = (*window[:-1], replace(window[-1], observation='old_observation'))
        with patch('snowball.experience.witness_attribution.accepted_actor_context', return_value=stale):
            self.assertIsNone(record_attribution(self.session, self.basis, 'move_eef', 'decision', None))
