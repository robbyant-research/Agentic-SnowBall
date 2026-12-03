"""Terminal guidance preserves authority and supports real post-commit revision."""
import importlib.util
import json
from pathlib import Path
import unittest

import test_promotion as fixtures
from manager_fixtures import ScriptedManager
from snowball.manager import MANAGER_INSTRUCTIONS,MODE_INSTRUCTIONS,manager_tools,MemoryManager
from snowball.terminal_prompts import (TERMINAL_QUESTION,TERMINAL_LEARN_INSTRUCTIONS,
    TERMINAL_CONTINUATION_INSTRUCTIONS)


class TerminalPromptContractTests(unittest.TestCase):
    setUp=fixtures.PromotionTests.setUp
    tearDown=fixtures.PromotionTests.tearDown
    observation=fixtures.PromotionTests.observation
    attach=fixtures.PromotionTests.attach
    case_patch=fixtures.PromotionTests.case_patch
    op=fixtures.PromotionTests.op

    def test_tools_and_remaining_authority_match_parent_with_reviewed_guidance_changes(self):
        from archive_fixtures import ARCHIVED_WORKSPACES, archived_source

        root=ARCHIVED_WORKSPACES/'v4-runtime44-terminal-learn-20261104-r2/research'
        parent=archived_source(root,'manager.py')
        spec=importlib.util.spec_from_file_location('snowball._r2_prompt_test',parent)
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        graph_guidance = (
            'Same-group new knowledge may reference another local k handle in any order '
            'when the graph is acyclic; the host sorts it. Related navigation cycles are '
            'also forbidden: retain one direction. Existing-target update/version order is preserved. '
        )
        scope_guidance = next(
            line for line in MANAGER_INSTRUCTIONS.splitlines()
            if line.startswith('Cases with reference_frame=grasp')
        )
        self.assertIn('require conditions.arm=left or right', scope_guidance)
        self.assertIn("true before and matching post must have been read", scope_guidance)
        self.assertIn('lists only condition keys of the K being published', scope_guidance)
        self.assertIn('Do not use refs or unverified conditions to make changed execution', scope_guidance)
        self.assertIn(graph_guidance, MANAGER_INSTRUCTIONS)

        # Compare the legacy paragraphs after accounting for later, separately
        # tested receipt, publication graph and source scope guidance.
        def unchanged_paragraphs(text):
            return [line for line in text.splitlines()
                if not line.startswith(('Use receipt action_digest','Before adding K,','Publish independent atomic groups:'))]
        current = MANAGER_INSTRUCTIONS.replace(scope_guidance + '\n', '').replace(graph_guidance, '')
        self.assertEqual(unchanged_paragraphs(current),unchanged_paragraphs(old.MANAGER_INSTRUCTIONS))
        paragraph=lambda text:next(line for line in text.splitlines() if line.startswith('Before adding K,'))
        self.assertEqual(paragraph(MANAGER_INSTRUCTIONS).split('Preserve counters;',1)[1],
            paragraph(old.MANAGER_INSTRUCTIONS).split('Preserve counters;',1)[1])
        publication=lambda text:next(line for line in text.splitlines() if line.startswith('Publish independent atomic groups:'))
        self.assertEqual(publication(MANAGER_INSTRUCTIONS).split('Use append_refs',1)[0] if 'Use append_refs' in publication(MANAGER_INSTRUCTIONS)
            else publication(MANAGER_INSTRUCTIONS).split('For an existing K,',1)[0],
            publication(old.MANAGER_INSTRUCTIONS).split('Use append_refs',1)[0])
        self.assertEqual(publication(MANAGER_INSTRUCTIONS).split('Separate groups cannot',1)[1],
            publication(old.MANAGER_INSTRUCTIONS).split('Separate groups cannot',1)[1])
        self.assertIn('nominal planning_start is a computed command seed, never a future observation',MANAGER_INSTRUCTIONS)
        prepare = MODE_INSTRUCTIONS['prepare']
        before_forecast, _, forecast = prepare.partition('Initial forecasts cover only their listed candidates. ')
        self.assertTrue(forecast)
        guidance, _, after_forecast = forecast.partition('Selection does not require full provenance')
        self.assertIn('grants no read permission', guidance)
        self.assertIn('Selection may proceed without a matching forecast', guidance)
        self.assertEqual(before_forecast + 'Selection does not require full provenance' + after_forecast,
            old.MODE_INSTRUCTIONS['prepare'])
        self.assertEqual(MODE_INSTRUCTIONS['review'], old.MODE_INSTRUCTIONS['review'])
        self.assertEqual(manager_tools(),old.manager_tools())

    def test_native_tool_schema_only_adds_case_disposition_guidance(self):
        current_tools = manager_tools(native_tool_calls=True)
        publish, = [tool['function'] for tool in current_tools if tool['function']['name'] == 'publish_materials']
        dispositions = publish['parameters']['properties']['groups']['items']['properties']['dispositions']
        self.assertEqual(dispositions.pop('description'),
                         'Keep or defer cases without a knowledge link. Cases in knowledge_ops refs '
                         'already have a disposition and must be omitted here.')
        self.assertEqual(current_tools,manager_tools())

    def test_current_request_retains_preamble_and_terminal_guidance(self):
        for ended in [False,True]:
            self.session.episode_ended=ended
            for purpose in ['prepare','review','learn']:
                with self.subTest(ended=ended,purpose=purpose):
                    self.client=ScriptedManager([fixtures.publish(0)])
                    m=MemoryManager(self.session,self.client)
                    result=m.run(TERMINAL_QUESTION if ended and purpose=='learn' else 'Bounded question',purpose)
                    messages=self.client.inputs[0]
                    self.assertEqual(len(messages),3 if ended and purpose=='learn' else 2)
                    self.assertTrue(messages[0]['content'].startswith(MANAGER_INSTRUCTIONS+'\nMODE: '+MODE_INSTRUCTIONS[purpose]))
                    if ended and purpose=='learn':
                        self.assertEqual(messages[2],{'role':'user','content':TERMINAL_LEARN_INSTRUCTIONS})
                    self.assertNotIn(TERMINAL_CONTINUATION_INSTRUCTIONS,messages[0]['content'])
                    self.assertTrue(result['complete'])
        self.assertLessEqual(len(TERMINAL_QUESTION),1200)

    def test_partial_note_is_delivered_once_and_final_does_not_repeat_it(self):
        self.session.episode_ended=True
        m=self.attach([fixtures.publish(0,complete=False),fixtures.publish(1)])
        result=m.run(TERMINAL_QUESTION,'learn')
        self.assertTrue(result['complete']);self.assertNotIn('continuation_note',result)
        events=[json.loads(Path(json.loads(line)['path']).read_text())
            for line in (self.trace.root/'events.jsonl').read_text().splitlines()]
        pubs=[e['payload'] for e in events if e['kind']=='manager_group_publication']
        self.assertEqual(len(pubs),2)
        self.assertEqual(pubs[0]['continuation_note'],TERMINAL_CONTINUATION_INSTRUCTIONS)
        self.assertNotIn('continuation_note',pubs[1])
        self.assertIn(TERMINAL_CONTINUATION_INSTRUCTIONS,json.dumps(self.client.inputs[1]))
        self.assertFalse(m.allowed);self.assertFalse(m.seen_images);self.assertFalse(m.seen_telemetry)

    def test_later_evidence_can_revise_a_committed_relation_under_original_permissions(self):
        m=self.attach([fixtures.publish(0)])
        m.run('Prepare','prepare');m.purpose='learn';m.ended_learn=True
        self.session.episode_ended=True;m.allowed={self.post['id']}
        ref={'type':'case','local':'c1','relation':'support','reason':'Supports the narrow candidate.'}
        first,done=m._publish_groups({'expected_version':m.version,'answer':'Scoped first observation',
            'complete':False,'groups':[{'memory_patch':[self.case_patch()],
                'knowledge_ops':[self.op([ref],local='k1')]}]})
        self.assertFalse(done);self.assertEqual(first['issues'],[])
        case=first['memory_updates'][0];knowledge=first['knowledge_updates'][0]
        more,_=m._evidence({'ids':[self.before['id']]});m._admit(more)
        revision_patch={**self.case_patch(),'op':'revise','claim_id':case['claim_id'],
            'evidence':[self.before['id'],self.post['id']],'text':'A narrower relation after checking the original source.'}
        revision_patch.pop('local')
        known_ref={'type':'case','id':case['claim_id'],'relation':'support','reason':'Supports the narrower candidate.'}
        final,done=m._publish_groups({'expected_version':m.version,'answer':'Retain the revised boundary',
            'groups':[{'memory_patch':[revision_patch],
                'knowledge_ops':[{**self.op([known_ref]),'op':'revise','id':knowledge['id'],
                    'text':'A narrower candidate; the mechanism and repeatability remain unknown.'}]}]})
        self.assertTrue(done,final);self.assertEqual(final['issues'],[])
        self.assertEqual(final['knowledge_updates'][-1]['id'],knowledge['id'])
        self.assertGreater(final['knowledge_updates'][-1]['revision'],knowledge['revision'])
        self.assertEqual(m.allowed,{self.before['id'],self.post['id']})
        self.assertEqual(self.store.db.execute('SELECT COUNT(DISTINCT id) FROM reusable_knowledge').fetchone()[0],1)


if __name__=='__main__':unittest.main()
