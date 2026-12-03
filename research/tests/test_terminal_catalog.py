"""Navigation compression preserves every field, cursor and source boundary."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import test_manager as fixtures
from snowball import interval_catalog as catalog
from snowball.manager import MemoryManager,manager_tools


class CatalogTests(unittest.TestCase):
    setUp=fixtures.ManagerTests.setUp
    tearDown=fixtures.ManagerTests.tearDown
    observation=fixtures.ManagerTests.observation
    attach=fixtures.ManagerTests.attach

    def add_interval(self,note='Visible controller intent',measurement=False):
        before=self.session.current_observation
        self.session.evidence('policy_decision',{'tool':'move_eef','observation_id':before['id'],
            'arguments':{'note':note,'targets':{'left_z':.8}}})
        if measurement:self.session.evidence('surface_inspection',{'before_observation_id':before['id']})
        receipt=self.session.evidence('receipt',{'before_observation':before['id'],
            'execution':'complete','executed_actions':2})
        self.observation(after_receipt=receipt['id'])
        return receipt

    def manager(self):
        m=self.attach([fixtures.publish(0)])
        m.run('Prepare','prepare');m.purpose='learn';m.ended_learn=True
        self.session.episode_ended=True;m.frontier=self.session.source_frontier()
        return m

    def all_legacy(self,m,*,through=None,unprocessed=False):
        rows=[];after=0
        while True:
            page=m._intervals(self.session.episode,after,through=through,unprocessed=unprocessed)
            rows.extend(page['intervals'])
            if page['next_after'] is None:return rows
            self.assertGreater(page['next_after'],after);after=page['next_after']

    def test_encoding_preserves_long_intent_measurements_and_unusual_fields(self):
        row={'sequence':9,'before':'episode:e000003','receipt':'episode:e000009',
            'post':'episode:e000010','execution':'complete','executed_actions':2,
            'measurement_refs':[],
            'intent':{'ref':'episode:e000004','omitted_long_intention':True}}
        encoded=catalog.encode(row,'episode:');self.assertIsInstance(encoded,list)
        self.assertEqual(catalog.expand(encoded,'episode:'),row)
        for change in [{'post':'another:e000010'}, {'new_metadata':'preserve'},
                       {'measurement_refs':[{'id':'episode:e000005','kind':'other',
                                            'observation_id':'episode:e000003'}]}]:
            unusual={**copy.deepcopy(row),**change};encoded=catalog.encode(unusual,'episode:')
            self.assertIsInstance(encoded,dict);self.assertEqual(catalog.expand(encoded,'episode:'),unusual)

    def test_byte_pages_match_all_legacy_rows_and_processed_status(self):
        receipts=[self.add_interval('步骤'+str(i)+' — '+'x'*90,measurement=i==4) for i in range(35)]
        m=self.manager()
        with self.store.db:
            self.store.db.execute('INSERT INTO processed_intervals VALUES(?,?,?)',
                (receipts[4]['id'],'fixture','no_lesson'))
        for only_unprocessed in [False,True]:
            expected=self.all_legacy(m,unprocessed=only_unprocessed);actual=[];after=0;processed=[];pages=0
            with patch.object(catalog,'BUDGET_BYTES',1800):
                while True:
                    page=m._catalog(self.session.episode,after,unprocessed=only_unprocessed)
                    self.assertIsNotNone(page);self.assertLessEqual(catalog.size(page),1800);pages+=1
                    actual.extend(catalog.expand(r,page['id_prefix']) for r in page['intervals'])
                    processed.extend(page['processed'])
                    if page['next_after'] is None:break
                    self.assertGreater(page['next_after'],after);after=page['next_after']
            self.assertGreater(pages,1);self.assertEqual(actual,expected)
            self.assertEqual(processed,[] if only_unprocessed else [receipts[4]['sequence']])

    def test_frontier_and_missing_post_are_not_silently_widened(self):
        self.add_interval();m=self.manager();end=m.frontier[self.session.episode]
        for args in [('missing',0,None),(self.session.episode,-1,None),
                     (self.session.episode,True,None),(self.session.episode,0,end+1),
                     (self.session.episode,end+1,None)]:
            with self.assertRaises(ValueError):m._catalog(args[0],args[1],through=args[2])
        for bound in [self.receipt['sequence'],end-1,end]:
            page=m._catalog(self.session.episode,0,through=bound,unprocessed=False)
            actual=[catalog.expand(x,page['id_prefix']) for x in page['intervals']]
            self.assertEqual(actual,self.all_legacy(m,through=bound))
            self.assertTrue(all(int(x['post'].rsplit(':e',1)[1])<=bound for x in actual))

    def test_catalog_never_grants_read_or_processing_permissions(self):
        m=self.manager();page=m._catalog(self.session.episode,unprocessed=False);m._admit(page)
        self.assertFalse(m.allowed);self.assertFalse(m.seen_images);self.assertFalse(m.seen_telemetry)
        result,done=m._publish_groups({'expected_version':m.version,'answer':'No raw permission',
            'groups':[{'processed':[{'receipt_id':self.receipt['id'],'disposition':'no_lesson'}]}]})
        self.assertFalse(done);self.assertEqual(result['status'],'NEEDS_WORK')
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM processed_intervals').fetchone()[0],0)

    def test_oversized_entry_falls_back_without_advancing_a_cursor(self):
        m=self.manager()
        with patch.object(catalog,'BUDGET_BYTES',1):self.assertIsNone(m._catalog(self.session.episode))
        self.assertEqual(m._intervals(self.session.episode)['intervals'][0]['receipt'],self.receipt['id'])

    def test_oversized_single_row_remains_available_at_the_same_cursor(self):
        before=self.session.current_observation
        for _ in range(100):self.session.evidence('surface_inspection',{'before_observation_id':before['id']})
        later=self.add_interval();m=self.manager()
        with patch.object(catalog,'BUDGET_BYTES',1400):
            first=m._catalog(self.session.episode,unprocessed=False)
            self.assertIsNotNone(first);cursor=first['next_after']
            self.assertEqual(cursor,self.receipt['sequence'])
            self.assertIsNone(m._catalog(self.session.episode,cursor,unprocessed=False))
        legacy=m._intervals(self.session.episode,cursor,unprocessed=False)
        self.assertEqual(legacy['intervals'][0]['receipt'],later['id'])
        self.assertEqual(len(legacy['intervals'][0]['measurement_refs']),100)

    def test_full_catalog_initial_replaces_recent_only_in_ended_learn(self):
        m=self.attach([fixtures.publish(0),fixtures.publish(1),fixtures.publish(2)])
        m.run('Prepare','prepare');m.run('Online organization','learn')
        online=json.loads(self.client.inputs[1][1]['content'])
        self.assertNotIn('interval_catalog',online);self.assertIn('recent_intervals',online)
        self.session.episode_ended=True;m.run('Ended organization','learn')
        ended=json.loads(self.client.inputs[2][1]['content'])
        self.assertIn('interval_catalog',ended);self.assertNotIn('recent_intervals',ended)
        self.assertNotIn('unprocessed',ended)
        self.assertEqual(ended['interval_catalog']['next_after'],None)

    def test_initial_page_preserves_navigation_and_matches_normal_cursor_reads(self):
        for index in range(35):
            self.add_interval(f'Public note {index} ' + ('x' * 84))
        manager = self.attach([fixtures.publish(0), fixtures.publish(1), fixtures.publish(2)])
        manager.run('Prepare', 'prepare')
        self.session.episode_ended = True
        with patch.object(catalog, 'BUDGET_BYTES', 1800):
            manager.run('Original terminal request', 'learn')
            self.session.terminal_catalog_page = True
            manager.run('Terminal request with first page', 'learn')
            original, candidate = (json.loads(turn[1]['content']) for turn in self.client.inputs[1:])
            self.assertNotIn('interval_catalog', original)
            self.assertNotIn('interval_catalog_page', original)
            page = candidate.pop('interval_catalog_page')
            expected = manager._catalog(
                self.session.episode, 0, through=page['through'], unprocessed=False,
            )
            self.assertEqual(page, expected)
            cursor = page['next_after']
            self.assertIsNotNone(cursor)
            self.assertIn('after set to next_after', self.client.inputs[2][2]['content'])
            self.assertEqual(candidate['unprocessed'], original['unprocessed'])
            self.assertFalse(manager.allowed)
            self.assertFalse(manager.seen_images)
            intervals = list(page['intervals'])
            while cursor is not None:
                page = manager._catalog(
                    self.session.episode, cursor, through=page['through'], unprocessed=False,
                )
                intervals.extend(page['intervals'])
                cursor = page['next_after']
        self.assertEqual(
            [catalog.expand(record, page['id_prefix']) for record in intervals],
            self.all_legacy(manager, through=page['through']),
        )

    def test_initial_page_fits_actual_packet_through_exact_last_included_row(self):
        for index in range(30):
            self.add_interval(f'Public note {index} ' + ('q' * 85))
        manager = self.manager()
        with patch.object(catalog, 'BUDGET_BYTES', 1800):
            full = manager._catalog(self.session.episode, unprocessed=False)
        self.assertIsNotNone(full['next_after'])
        before = copy.deepcopy(full)
        packet = {'task': 'Visible evidence', 'existing': 'e' * 500}
        limit_bytes = catalog.size({**packet, 'interval_catalog_page': full}) - 200
        fitted = catalog.fit_initial_page(full, packet, limit_bytes=limit_bytes)
        self.assertEqual(full, before)
        self.assertIsNotNone(fitted)
        self.assertLessEqual(catalog.size({**packet, 'interval_catalog_page': fitted}), limit_bytes)
        self.assertLess(len(fitted['intervals']), len(full['intervals']))
        self.assertEqual(fitted['intervals'], full['intervals'][:len(fitted['intervals'])])
        last = catalog.expand(fitted['intervals'][-1], fitted['id_prefix'])
        self.assertEqual(fitted['next_after'], last['sequence'])
        tail = manager._catalog(self.session.episode, fitted['next_after'], unprocessed=False)
        self.assertEqual(tail['intervals'][0], full['intervals'][len(fitted['intervals'])])
        self.assertIsNone(catalog.fit_initial_page(full, packet, limit_bytes=catalog.size(packet)))

    def test_lead_envelope_cannot_overflow_a_catalog_page(self):
        from snowball import leads
        for i in range(65):self.add_interval('Step '+str(i)+' '+('x'*185))
        payload={'question':'Recorded question','answer':'a'*3000}
        lead=self.session.evidence('lookup_lead',payload)
        with self.store.db:leads.add(self.store,lead,payload)
        m=self.manager();page=m._catalog(self.session.episode,unprocessed=False)
        actual_lead=leads.read(self.store,self.session.episode,lead['id'],m.frontier)
        self.assertGreater(catalog.size({**page,'learning_lead':actual_lead}),catalog.BUDGET_BYTES)
        self.client.turns=[('read_trajectory',{'run':self.session.episode,'after':0,
            'include_processed':True,'lead':lead['id']}),fixtures.publish(m.version)]
        with patch.object(m,'_catalog',wraps=m._catalog) as calls:
            m.run('Review the recorded question','learn')
        self.assertEqual(calls.call_count,1)  # Initial only; lead dispatch stays legacy.
        events=[json.loads(Path(json.loads(x)['path']).read_text())
            for x in (self.trace.root/'events.jsonl').read_text().splitlines()]
        result=next(x['payload']['result'] for x in events if x['kind']=='manager_tool_result'
            and x['payload']['arguments'].get('lead')==lead['id'])
        self.assertNotIn('format',result);self.assertEqual(result['learning_lead'],actual_lead)
        self.assertFalse(m.allowed)

    def test_legacy_schema_and_interval_outputs_match_preserved_parent(self):
        from archive_fixtures import ARCHIVED_WORKSPACES, archived_source

        root=ARCHIVED_WORKSPACES/'v4-runtime44-terminal-learn-20261104-r2/research'
        parent=archived_source(root,'manager.py')
        spec=importlib.util.spec_from_file_location('snowball._r2_catalog_test',parent)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.assertEqual(manager_tools(),module.manager_tools())
        self.add_interval('a'*221,measurement=True);m=self.manager()
        old=module.MemoryManager(self.session,self.client);old.purpose=m.purpose;old.frontier=m.frontier
        for recent in [False,True]:
            self.assertEqual(m._intervals(self.session.episode,recent=recent),
                             old._intervals(self.session.episode,recent=recent))


if __name__=='__main__':unittest.main()
