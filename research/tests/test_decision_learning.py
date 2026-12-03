"""Public witnesses, sealed carry and actor decisions across an inherited snapshot."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import test_cached_plans as fixtures
from snowball import decision_learning as learning, episodes
from snowball.memory import MemoryStore, encoded
from snowball.preparation import PREPARATION_BYTES, pack
from snowball.session import MemorySession
from snowball.trace import RunTrace
from manager_fixtures import PreparationClient


class DecisionAttributionTests(unittest.TestCase):
    setUp = fixtures.CachedPlans.setUp
    tearDown = fixtures.CachedPlans.tearDown
    policy = fixtures.CachedPlans.policy
    capture = fixtures.CachedPlans.capture

    def prepare(self):
        self.session.decision_learning = True
        self.session.manager.decision_question = {'id': 'dq_check', 'check': 'Watch the gap during a bounded hold.',
            'if_confirmed': 'Keep the clearance.', 'otherwise': 'Try a clearance change.'}
        policy = self.policy()
        learning.note_delivery(self.session, {'native_attempt_id': 'actor',
            'decision_question_input': {'id': 'dq_check', 'sha256': 'input_hash'},
            'decision_question_retained': True}, policy.calls)
        use = {'id': 'dq_check', 'branch': 'check', 'observed': 'A visible gap may be settling.',
               'changed_choice': True}
        return policy, use

    def record_execution(self, chunk, actions):
        before = self.session.current_observation['id']
        receipt = self.session.evidence('receipt', {'call_id': 'actor', 'before_observation': before,
            'plan': chunk.meta, 'executed_actions': actions, 'execution': 'complete',
            'env_start': 0, 'env_end': actions})['id']
        self.capture(self.observation.step+1, True)
        return receipt

    def test_dwell_requires_execution_and_only_links_a_check(self):
        policy, use = self.prepare()
        definition = next(tool['function'] for tool in policy._build_tools(self.spec)
                          if tool['function']['name'] == 'hold')
        schema = definition['parameters']['properties']['decision_question_use']
        self.assertEqual(schema['properties']['branch']['enum'], ['check'])
        self.assertNotIn('decision_question_use', definition['parameters']['required'])
        arguments = {'seconds': .4, 'decision_question_use': use}
        dwell = policy._dispatch_motion('hold', arguments, self.observation).chunk
        self.assertEqual(len(dwell.actions), 10)
        self.record_execution(dwell, 0)
        self.assertEqual(learning.attempts(self.session, self.session.source_frontier()), {})
        receipt = self.record_execution(policy._dispatch_motion('hold', arguments, self.observation).chunk, 10)
        self.assertEqual(learning.attempts(self.session, self.session.source_frontier())[receipt]['branch'], 'check')
        invalid = {'seconds': .4, 'decision_question_use': {**use, 'branch': 'confirmed'}}
        dwell = policy._dispatch_motion('hold', invalid, self.observation).chunk
        self.assertEqual(len(dwell.actions), 10)
        self.assertNotIn('decision_question_use', dwell.meta.get('execution_strategy', {}))

    def test_no_path_is_audited_without_attributing_a_later_fallback(self):
        policy, use = self.prepare()
        dwell = policy._dispatch_motion('hold', {'seconds': .4, 'decision_question_use': use}, self.observation).chunk
        held = self.record_execution(dwell, len(dwell.actions))
        before = self.session.current_observation['id']
        def no_path(*, arm, target_pose):
            planned = {'status': 'Fail', 'position': None}
            self.session.record_plan(arm, target_pose, planned, policy.calls)
            return planned

        policy._planner = no_path
        args = {'targets': {'left_z': .96}, 'note': 'Test a new clearance.',
                'decision_question_use': {**use, 'branch': 'otherwise'}}
        self.assertIsNone(policy._dispatch_motion('move_eef', args, self.observation).chunk)
        frontier = self.session.source_frontier()
        rejection = learning.latest_rejection(self.session, frontier)
        self.assertEqual(rejection['executed_actions'], 0)
        self.assertEqual(rejection['planning_result'], self.session.last_planning_result['id'])
        self.assertEqual(rejection['proposed_branch'], 'Try a clearance change.')
        self.assertIsNone(learning.latest_rejection(self.session, {self.session.episode: frontier[self.session.episode]-1}))
        self.assertIsNone(policy._dispatch_motion('move_eef', {**args, 'preview': True}, self.observation).chunk)
        self.assertEqual(learning.latest_rejection(self.session, self.session.source_frontier()), rejection)
        self.assertEqual(self.session.current_observation['id'], before)
        fallback = policy._dispatch_motion('hold', {'seconds': .2}, self.observation).chunk
        self.record_execution(fallback, len(fallback.actions))
        self.assertEqual(set(learning.attempts(self.session, self.session.source_frontier())), {held})
        episodes.begin(self.session, {})
        manager = self.session.manager
        captured = []
        def capture_request(messages, tools):
            captured.append(json.loads(messages[1]['content']))
            raise StopIteration('No terminal inference is needed in this fixture')

        manager.client.complete = capture_request
        with self.assertRaises(StopIteration):
            manager.run('Review the witnessed check', 'learn')
        inputs, = captured
        self.assertEqual(inputs['decision_question_attempt']['executed'][0]['receipt'], held)
        self.assertEqual(inputs['decision_question_rejection'], rejection)


class DecisionLearningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = MemoryStore(self.root / 'work.sqlite')
        self.addCleanup(self.store.close)
        self.session = self.episode('source')
        self.before, self.receipt, self.post = self.motion(self.session)
        episodes.begin(self.session, {})
        self.manager = self.session.manager
        self.manager.purpose = 'learn'
        self.manager.ended_learn = True
        self.manager.question = 'Find an observable change'
        self.manager.request_id = 'terminal'
        self.manager.observation_id = self.post
        self.manager.frontier = self.session.source_frontier()
        self.manager.revision = self.manager.knowledge_revision = 0
        self.manager.targets = {}
        self.manager.allowed = {self.before, self.receipt, self.post}
        self.manager.visible_knowledge = {}
        self.manager.visible_revisions = {}
        self.manager.seen_images = {self.before, self.post}
        self.manager.seen_telemetry = set()
        self.manager.request_dependencies = self.session.dependencies
        self.proposal = {'op': 'propose', 'opportunity': 'Before transferring support',
                         'check': 'See whether the object follows a short change in support',
                         'if_confirmed': 'Transfer support once visibly stable',
                         'otherwise': 'Keep the existing support and check occlusion',
                         'verify': 'Object stays in place after independent withdrawal',
                         'receipts': [self.receipt]}

    def episode(self, name, store=None):
        session = MemorySession(RunTrace(self.root / name, {}), store or self.store,
                                task='example', dependencies={'body': 'body1'}, decision_learning=True)
        session.task_specification = session.evidence('task_specification', {'contract_id': 'contract1'})
        session.evidence('observation', {'dependencies': session.dependencies})
        session.attach_manager(PreparationClient())
        return session

    def motion(self, session, *, use=None, call_id=None, actions=1, approval=None):
        before = session.current_observation['id']
        plan = {'execution_strategy': {'decision_question_use': use} if use else {}}
        if approval:
            plan.update(execution_handle='plan_approval', approval_source_observation_id=approval)
        receipt = session.evidence('receipt', {
            'before_observation': before, 'executed_actions': actions, 'execution': 'complete',
            'call_id': call_id, 'env_start': 0, 'env_end': actions,
            'plan': plan})['id']
        post = session.evidence('observation', {'dependencies': session.dependencies, 'after_receipt': receipt})['id']
        return before, receipt, post

    def publish(self, *operations, manager=None):
        manager = manager or self.manager
        return manager._publish_groups({'expected_version': manager.version, 'answer': 'Scoped evidence',
                                        'groups': [{'decision_learning': list(operations)}]})

    def seal(self, session, result, status='PASS'):
        episodes.note_terminal_consolidation(session, {**result, 'status': status})
        cost = session.evidence('episode_cost', {})['id']
        with session.store.db:
            session.store.db.execute('UPDATE episode_records SET cost_ref=? WHERE run=?', (cost, session.episode))
        return cost

    def test_failed_group_rolls_back_question_and_replay_restores_it(self):
        rejected, done = self.publish(self.proposal, {'op': 'review', 'id': 'unknown'})
        self.assertTrue(done)
        self.assertTrue(rejected['decision_learning_issues'])
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM decision_questions').fetchone()[0], 0)
        result, done = self.publish(self.proposal)
        self.assertTrue(done, result)
        repeated, done = self.publish(self.proposal)
        self.assertTrue(done, repeated)
        self.assertTrue(repeated['committed_groups'][0]['already_committed'])
        self.assertEqual(result['decision_learning'], repeated['decision_learning'])
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM decision_questions').fetchone()[0], 1)

    def test_no_question_when_endpoints_unread(self):
        self.manager.allowed.remove(self.post)
        result, done = self.publish(self.proposal)
        self.assertTrue(done)
        self.assertIn('complete before', result['decision_learning_issues'][0]['reason'])

    def test_navigation_is_bounded_and_does_not_displace_complete_first_material(self):
        navigation = {'id': 'dq', 'when': 'when a decision can change', 'read': {'level': 'decision_question', 'ids': ['dq']}}
        packet = pack({'header': 'x' * (PREPARATION_BYTES - 820)}, [], [], [], decision_question=navigation)
        self.assertEqual(packet['decision_question'], navigation)
        oversized = {**navigation, 'when': 'x' * 1000}
        packet = pack({'header': 'x' * (PREPARATION_BYTES - 820)}, [], [], [], decision_question=oversized)
        self.assertNotIn('decision_question', packet)

    def test_snapshot_carry_receipt_review_and_frontier(self):
        result, _ = self.publish({**self.proposal, 'verify_after_later_motion': True})
        self.assertIsNone(learning.upcoming(self.episode('unsealed'), self.session.source_frontier()))
        cost = self.seal(self.session, result)
        path = self.root / 'sealed.sqlite'
        self.store.freeze(path)
        inherited, _ = MemoryStore.fork_snapshot(path, self.root / 'child.sqlite')
        self.addCleanup(inherited.close)
        next_session = self.episode('next', inherited)
        frontier = next_session.source_frontier()
        old_frontier = {**frontier, self.session.episode: int(cost.rsplit(':e', 1)[1]) - 1}
        self.assertIsNone(learning.upcoming(next_session, old_frontier))
        next_session.manager.run('Prepare','prepare')
        card = next_session.manager.decision_question
        self.assertEqual(card['id'], result['decision_learning'][0]['id'])
        self.assertEqual(next_session.manager.prefix_view()['decision_question']['id'], card['id'])
        args = {'level': 'decision_question', 'ids': [card['id']]}
        self.assertEqual(json.loads(next_session.query_experience(args))['status'], 'NEEDS_WORK')
        learning.note_delivery(next_session, {'native_attempt_id': 'nav', 'decision_question_navigation': card['id']}, 1)
        self.assertEqual(json.loads(next_session.query_experience(args))['decision_question']['id'], card['id'])
        decision = {'id': card['id'], 'branch': 'confirmed', 'observed': 'The object is stable on the table',
                    'changed_choice': True}
        with self.assertRaises(ValueError):
            learning.mark_use(next_session, decision)
        learning.note_delivery(next_session, {'native_attempt_id': 'motion',
            'decision_question_input': {'id': card['id'], 'sha256': hashlib.sha256(b'example').hexdigest()},
            'decision_question_retained': True}, 2)
        use = learning.mark_use(next_session, decision)
        self.assertEqual(learning.attempts(next_session, next_session.source_frontier()), {})
        approval = next_session.current_observation['id']
        next_session.evidence('observation', {'dependencies': next_session.dependencies})
        before, receipt, post = self.motion(next_session, use=use, call_id='motion', approval=approval)
        _, withdrawal, final = self.motion(next_session)
        episodes.begin(next_session, {})
        manager = next_session.manager
        manager.purpose, manager.ended_learn = 'learn', True
        manager.request_id = 'next-terminal'
        manager.observation_id = final
        manager.frontier = next_session.source_frontier()
        manager.allowed, manager.seen_images = {before, receipt, post, withdrawal, final}, {before, post, final}
        manager.seen_telemetry = set()
        manager.decision_attempts = learning.attempts(next_session, manager.frontier)
        self.assertTrue(manager.decision_attempts[receipt]['changed_choice'])
        self.assertEqual(manager.decision_attempts[receipt]['decision_observation'], approval)
        self.assertNotEqual(approval, before)
        base_review = {'op': 'review', 'id': card['id'], 'verdict': 'supported',
                       'receipt': receipt, 'finding': 'Initial post looked retained.'}
        premature, done = self.publish(base_review, manager=manager)
        self.assertTrue(done, premature)
        self.assertIn('later verification', premature['decision_learning_issues'][0]['reason'])
        review, done = self.publish({**base_review, 'verdict': 'contradicted',
                                    'verification_receipt': withdrawal,
                                    'finding': 'Object fell after independent withdrawal.'}, manager=manager)
        self.assertTrue(done, review)
        self.assertEqual(review['decision_learning'][0]['verification']['post'], final)
        later = self.episode('later', inherited)
        self.assertIsNotNone(learning.upcoming(later, later.source_frontier()))
        self.seal(next_session, review)
        carried = learning.upcoming(later, later.source_frontier())
        self.assertEqual(carried['id'], card['id'])
        self.assertEqual(carried['prior_local_feedback']['verdict'], 'contradicted')

    def test_reference_append_compatible_but_revision_change_stops_carry(self):
        db = self.store.db
        fields = ('k1','external','retention_release','Can support change?', 'Old physical scope',
                  '{}','[]','{}','observation','Check support','[]','[]','active')
        with db:
            db.execute('INSERT INTO reusable_knowledge VALUES(NULL,?,?,?,?,?,?,?,?,?,?,?,?,?)', fields)
        self.manager.read_knowledge_versions = {'k1': 1}
        result, done = self.publish({**self.proposal, 'knowledge': 'k1'})
        self.assertTrue(done, result)
        self.seal(self.session, result)
        new = self.episode('next')
        appended = list(fields)
        appended[-2] = encoded([{'type':'evidence','id':self.post}])
        with db:
            db.execute('INSERT INTO reusable_knowledge VALUES(NULL,?,?,?,?,?,?,?,?,?,?,?,?,?)', appended)
        card = learning.upcoming(new, new.source_frontier())
        self.assertEqual(card['knowledge'], {'id': 'k1', 'revision': 1, 'current_revision': 2})
        revised = copy.copy(appended)
        revised[4] = 'Changed physical scope'
        with db:
            db.execute('INSERT INTO reusable_knowledge VALUES(NULL,?,?,?,?,?,?,?,?,?,?,?,?,?)', revised)
        self.assertIsNone(learning.upcoming(new, new.source_frontier()))


if __name__ == '__main__':
    unittest.main()
