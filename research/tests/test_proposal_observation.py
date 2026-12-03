"""The diagnostic executes only a native reply bound to a measured observation."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from snowball.proposal_observation import SAMPLE_FIELDS, load_anchor, matching_public_state


class ProposalObservationTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.args = {'seconds': 0.3}
        self.observation = {
            'id': 'fixture:e000001', 'kind': 'observation', 'visibility': 'policy',
            'payload': {'env_step': 12},
        }
        self.proposal = {'response_id': 'chatcmpl-test-real', 'model': 'actor-fixture', 'tool': 'hold',
                         'arguments': self.args, 'attempt_id': 'a'*32, 'usage': None}
        self.request = {'observed': self.observation['id']}
        self.event = self.root/'fixture/events/e000001.json'
        self.event.parent.mkdir(parents=True)
        content = json.dumps(self.observation).encode()
        self.event.write_bytes(content)
        self.reference = {'path': str(self.event), 'sha256': sha256(content).hexdigest()}
        self.response = self.root/'reply.json'
        choice = {'index': 0, 'finish_reason': 'stop', 'role': 'assistant', 'refused': False,
                  'used_tool': False, 'content': json.dumps({'tool': 'hold', 'arguments_json': json.dumps(self.args)})}
        self.response.write_text(json.dumps({'id': self.proposal['response_id'], 'model': self.proposal['model'],
                                             'object': 'chat.completion', 'has_error': False, 'choices': [choice]}))

    def test_exact_public_observation_and_visible_arguments(self):
        actual = load_anchor(self.reference, runs=self.root, request=self.request,
                             proposal=self.proposal, public_response=self.response)
        self.assertEqual(actual, self.observation)
        with self.assertRaises(ValueError):
            load_anchor(self.reference, runs=self.root, request=self.request, public_response=self.response,
                        proposal={**self.proposal, 'arguments': {'seconds': 0.4}})
        with self.assertRaises(ValueError):
            load_anchor(self.reference, runs=self.root, proposal=self.proposal, public_response=self.response,
                        request={'observed': 'fixture:e000002'})

    def test_public_motion_uses_exact_body_clock_and_static_scope(self):
        public = {**dict.fromkeys(SAMPLE_FIELDS, 0), 'dependencies': {'execution': 'frozen', 'attachment:left': 'old'}}
        actual = {**public, 'dependencies': {'execution': 'frozen', 'attachment:left': 'new'}}
        self.assertEqual(matching_public_state(public, actual), {'body_and_clock': True, 'receiving_dependencies': True})
        self.assertFalse(matching_public_state(public, {**actual, 'env_step': 1})['body_and_clock'])
        self.assertFalse(matching_public_state(public, {**actual, 'dependencies': {}})['receiving_dependencies'])
