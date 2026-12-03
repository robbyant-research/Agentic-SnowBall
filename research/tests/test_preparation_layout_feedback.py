"""Packing feedback is bounded metadata, never a statement read or selection."""
import copy,hashlib,json,unittest
from types import SimpleNamespace
from unittest.mock import patch
from snowball.manager import MemoryManager
from snowball.preparation import pack
from snowball.readout import size


def record(identifier='n1',revision=1,eligible=True):
    return {'id':identifier,'revision':revision,'layer':'knowledge','view':'statement',
        'strength':'observation','drill_down':{},'statement_complete':True,'complete_record':False,
        'default_eligible':eligible,'family':'visual_action','question':'When to inspect?',
        'text':'A bounded candidate, not current physical state.','conditions':{'entry':'Must be checked'},
        'unknowns':['Holding is unknown'],'use':'Choose a bounded observation','params':[],
        'depends_on':['body'],'applicability':{'changed_dependencies':[]}}


class PreparationLayouts(unittest.TestCase):
    def manager(self,purpose='prepare'):
        m=MemoryManager.__new__(MemoryManager);m.purpose=purpose;m.version=0
        for key in ('read_knowledge_versions','selectable_knowledge','visible_revisions','visible_knowledge','read_pages','read_page_lengths'):setattr(m,key,{})
        for key in ('allowed','seen_images','seen_telemetry'):setattr(m,key,set())
        m._prepare_layout_cards={};m._prepare_layout_context={'base':{'version':0},'episodes':[],'amendments':{}}
        m._prepare_layout_signature=None;m._prepare_layout_rev=0;m._prepare_layout_visible_rev=None;m._prepare_layout_disabled=None
        m._prepare_layout_last_shown_rev=None
        return m

    def test_predicts_the_actual_packet_including_non_inline_navigation(self):
        m=self.manager();m._admit({'records':[record('n1'),record('n2')]})
        before=copy.deepcopy(m._prepare_layout_context);received=m._prepare_layout_feedback({'status':'PASS'},6000)
        table=received['preparation_layouts'];self.assertEqual(m._prepare_layout_context,before)
        for first,full,process,bytecount in table['rows']:
            ids=[x[0] for x in table['basis']];order=[ids[first]]+[v for i,v in enumerate(ids) if i!=first]
            p=pack({'version':table['material_version']},[m._prepare_layout_cards[i] for i in order],[],{})
            self.assertEqual(bytecount,p['packing']['experience_serialized_bytes'])
            self.assertEqual([ids[i] for i in full],[x['id'] for x in p['knowledge']]);self.assertFalse(process)
        self.assertEqual(m.allowed,set())

    def test_navigation_cannot_become_a_candidate_and_new_version_withdraws_old(self):
        m=self.manager();m._admit({'records':[record()]});m._prepare_layout_feedback({},6000)
        m._admit({'records':[{'id':'n1','revision':2,'layer':'knowledge','view':'navigation'}]})
        self.assertEqual(m._prepare_layout_cards,{})
        self.assertEqual(m.read_knowledge_versions,{'n1':1})
        self.assertEqual(m._prepare_layout_feedback({},6000)['preparation_layouts']['rows'],[])

    def test_old_navigation_does_not_retire_a_newer_read_statement(self):
        m=self.manager();m._admit({'records':[record(revision=2)]})
        m._admit({'records':[{'id':'n1','revision':1,'default_eligible':False}]})
        self.assertEqual(m._prepare_layout_cards['n1']['revision'],2)
        m._admit({'records':[{'id':'n1','revision':2,'default_eligible':False}]})
        self.assertFalse(m._prepare_layout_cards)

    def test_tight_budget_and_invalid_budget_preserve_every_source_field(self):
        m=self.manager();m._admit({'records':[record()]});payload={'conditions':{'q':'x'*5700},'unknowns':['Keep me']};saved=copy.deepcopy(payload)
        for budget in (None,0,size(payload)):
            self.assertEqual(m._prepare_layout_feedback(payload,budget),payload)
        self.assertEqual(payload,saved);self.assertIsNone(m._prepare_layout_visible_rev)

    def test_duplicate_reads_do_not_repeat_feedback(self):
        m=self.manager();m._admit({'records':[record()]});m._prepare_layout_feedback({},6000)
        m._admit({'records':[record()]});self.assertEqual(m._prepare_layout_feedback({'status':'PASS'},6000),{'status':'PASS'})

    def test_next_material_version_and_scope_withdrawal_are_explicit(self):
        m=self.manager();m.version=9;m._admit({'records':[record()]})
        self.assertEqual(m._prepare_layout_feedback({},6000)['preparation_layouts']['material_version'],10)
        m._prepare_layout_cards.clear();m._prepare_layout_disabled='publication_changed_scope'
        z=m._prepare_layout_feedback({},6000)['preparation_layouts']
        self.assertEqual(z['unavailable'],'publication_changed_scope');self.assertEqual(z['rows'],[])

    def test_learn_does_not_cache_or_emit_preparation_metadata(self):
        m=self.manager('learn');m._admit({'records':[record()]})
        self.assertFalse(m._prepare_layout_cards);self.assertEqual(m._prepare_layout_feedback({},6000),{})

    def test_large_read_pool_is_bounded_without_store_access(self):
        m=self.manager();m._admit({'records':[record('n'+str(i)) for i in range(50)]})
        self.assertEqual(len(m._prepare_layout_cards),12)
        table=m._prepare_layout_feedback({},6000)['preparation_layouts']
        self.assertEqual(len(table['rows']),12);self.assertLessEqual(size(table),3072)

    def test_retirement_is_auditable_and_cannot_recache_or_repeat(self):
        m=self.manager();m._admit({'records':[record()]})
        first=m._prepare_layout_feedback({},6000)['preparation_layouts']['rev']
        m._retire_prepare_layouts('publication_changed_scope')
        m._admit({'records':[record('later')]})
        self.assertFalse(m._prepare_layout_cards)
        m.default_ids=[];m.default_versions={};m.history_ids=[];m.history_versions={}
        m.material_scope=lambda:{}
        m._render_materials=lambda:(pack({'version':1},[],[],{}),[],{})
        manifest=m.material_delivery()['preparation_layout_feedback']
        self.assertEqual(manifest,{'last_shown_rev':first,'current':False,'unavailable':'publication_changed_scope'})
        table=m._prepare_layout_feedback({},6000)['preparation_layouts']
        self.assertEqual(table['unavailable'],'publication_changed_scope')
        m._retire_prepare_layouts('publication_changed_scope')
        self.assertEqual(m._prepare_layout_feedback({},6000),{})

    def test_complete_detail_pages_only_enter_after_verified_reassembly(self):
        m=self.manager();r=record();r.update(view='detail',complete_record=True,statement_complete=False)
        r['dependencies']={'body':'somepin'};r.pop('depends_on')
        raw=json.dumps(r,ensure_ascii=False,separators=(',',':'));split=len(raw)//2
        def page(start,end):
            return {'layer':'knowledge','id':r['id'],'revision':r['revision'],
                'view':'detail_page','complete_record':False,'total_characters':len(raw),
                'offset':start,'fragment':raw[start:end],'content_sha256':hashlib.sha256(raw.encode()).hexdigest()}
        m._admit({'records':[page(split,len(raw))]})
        self.assertFalse(m._prepare_layout_cards);self.assertFalse(m.read_knowledge_versions)
        m._admit({'records':[page(0,split)]})
        self.assertEqual(m.read_knowledge_versions,{'n1':1})
        self.assertEqual(m._prepare_layout_cards['n1']['depends_on'],['body'])
        self.assertEqual(m._prepare_layout_feedback({},6000)['preparation_layouts']['basis'],[['n1',1]])

    def test_selection_only_republication_does_not_relabel_old_material_version(self):
        m=self.manager();m._admit({'records':[record()]})
        shown=m._prepare_layout_feedback({},6000)['preparation_layouts']['rev']
        m.default_ids=[];m.default_versions={};m.history_ids=[];m.history_versions={}
        m.material_scope=lambda:{}
        m._render_materials=lambda:(pack({'version':m.version},[],[],{}),[],{})
        m.version=1
        self.assertEqual(m.material_delivery()['preparation_layout_feedback'],{'last_shown_rev':shown,'current':True})
        m.version=2
        self.assertEqual(m.material_delivery()['preparation_layout_feedback'],{'last_shown_rev':shown,'current':False})

    def test_effective_search_budget_matches_backend_without_a_hidden_clamp(self):
        m=self.manager();m.frontier={};m.revision=0;m.knowledge_revision=0;m.retrieval_owner='test'
        m.session=SimpleNamespace(episode='now')
        from snowball.knowledge import read_experience
        default=read_experience.__kwdefaults__['budget_bytes']
        def backend(session,**args):
            self.assertEqual(m._prepare_layout_output_budget,args.get('budget_bytes',default))
            return {'records':[]},[]
        with patch('snowball.manager.read_experience',side_effect=backend):
            for args,budget in [({},default),({'ids':['a','b'],'view':'statement'},8192),
                    ({'ids':['a','b'],'view':'statement','budget_bytes':16000},16000),
                    ({'budget_bytes':4321},4321)]:
                m._search(args);self.assertEqual(m._prepare_layout_output_budget,budget)

    def test_query_condition_override_retires_frozen_global_forecast(self):
        m=self.manager();m.frontier={};m.revision=0;m.knowledge_revision=0;m.retrieval_owner='test'
        m.session=SimpleNamespace(episode='now');m._admit({'records':[record()]})
        m._prepare_layout_feedback({},6000)
        with patch('snowball.manager.read_experience',return_value=({'records':[]},[])):
            m._search({'conditions':{'entry':'different'}})
        self.assertEqual(m._prepare_layout_disabled,'query_conditions_override')
        self.assertFalse(m._prepare_layout_cards);self.assertIsNone(m._prepare_layout_visible_rev)

    def test_successful_prepare_write_then_republication_cannot_mark_old_table_current(self):
        import test_promotion as fixtures
        f=fixtures.PromotionTests('test_target_requires_disposition_and_keep_is_valid');f.setUp()
        try:
            case=f.add_body_case();m=f.manager();f.read_case(m,case)
            m.purpose='prepare';m.targets={case['claim_id']:case['revision']}
            m._prepare_layout_context={'base':{'version':1},'episodes':[],'amendments':{}}
            m._admit({'records':[record()]})
            shown=m._prepare_layout_feedback({},6000)['preparation_layouts']['rev']
            result,_=m._publish({'expected_version':1,'answer':'Keep the scoped case.',
                'dispositions':[{'case':case['claim_id'],'action':'keep','reason':'No transferable gain established.'}]})
            self.assertEqual(result['status'],'PASS')
            self.assertEqual(m._prepare_layout_disabled,'publication_changed_scope')
            self.assertEqual(m.material_delivery()['preparation_layout_feedback'],{'last_shown_rev':shown,'current':False,'unavailable':'publication_changed_scope'})
            m.targets={}
            m._publish({'expected_version':2,'answer':'Selection unchanged.','default_knowledge':[]})
            self.assertEqual(m.material_delivery()['preparation_layout_feedback'],{'last_shown_rev':shown,'current':False,'unavailable':'publication_changed_scope'})
        finally:f.tearDown()

    def test_projection_failure_does_not_change_original_admission_or_permissions(self):
        m=self.manager();m._admit({'records':[record()]});m._prepare_layout_feedback({},6000)
        with patch('snowball.manager.readout.statement',side_effect=RuntimeError('Injected projection failure')):
            m._admit({'records':[record('next')]})
        self.assertEqual(m.read_knowledge_versions,{'n1':1,'next':1})
        self.assertEqual(m.selectable_knowledge,{'n1':1,'next':1})
        self.assertFalse(m.allowed);self.assertFalse(m.visible_knowledge);self.assertFalse(m.visible_revisions)
        self.assertEqual(m._prepare_layout_disabled,'feedback_error');self.assertIsNone(m._prepare_layout_visible_rev)

    def test_packer_failure_returns_identical_tool_result_and_retires_prediction(self):
        m=self.manager();m._admit({'records':[record()]});payload={'records':[record('next')],'unknowns':['Keep every IF']}
        with patch('snowball.preparation.pack',side_effect=RuntimeError('Injected packer failure')):
            self.assertIs(m._prepare_layout_feedback(payload,6000),payload)
        self.assertEqual(m._prepare_layout_disabled,'feedback_error');self.assertIsNone(m._prepare_layout_visible_rev)

    def test_request_reset_cannot_inherit_previous_table_audit(self):
        import test_manager as fixtures
        f=fixtures.ManagerTests('test_prepare_once_and_does_not_inject_scene_or_case_archive');f.setUp()
        try:
            m=f.attach([fixtures.publish(0),fixtures.publish(1)])
            m.run('First request','prepare');m._admit({'records':[record()]})
            m._prepare_layout_feedback({},6000)
            self.assertIsNotNone(m._prepare_layout_last_shown_rev)
            # Production permits prepare once. Explicitly release that guard to
            # exercise reset for a future lifecycle reusing the same object.
            m.prepared=False;m.run('Reset request with no K','prepare')
            self.assertIsNone(m._prepare_layout_last_shown_rev);self.assertIsNone(m._prepare_layout_visible_version)
            self.assertNotIn('preparation_layout_feedback',m.material_delivery())
        finally:f.tearDown()

if __name__=='__main__':unittest.main()
