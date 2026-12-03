"""Model-facing tool contracts for historical experience and publication."""
from __future__ import annotations
from . import library
from .experience.reading import read_experience
from .experience.record_reads import conditional_card

def function(name,description,properties,required):
    return {'type':'function','function':{'name':name,'description':description,
        'parameters':{'type':'object','properties':properties,'required':required,'additionalProperties':False}}}

def query_properties():
    return {'mode':{'type':'string','enum':['search','browse'],'description':'browse lists an explicit domain/family without lexical matching; use when navigating a known small category or query/source languages differ. No automatic scope relaxation.'},'view':{'type':'string','enum':['auto','statement','detail'],'description':'Knowledge text search delivers complete statements plus bounded navigation. For knowledge detail select exact IDs or a record continuation. Detail adds provenance for a specific source question or required write permission. Explicit statement stays statement when paged; no view drops conditions or grants raw permission.'},
        'continuation':{'type':'string','description':'Pass candidate_continuation or selection_continuation here for the remaining fixed selection; omit conditions/scope and keep its view. Whole requested records are returned before remaining ones; unread qualifications are not delivered. A navigation.continuation reads that single immutable statement. A statement/detail page token continues its same view; a complete statement token explicitly drills into optional detail. Question may be omitted. Navigation and partial pages do not grant raw evidence permission.'},
        'question':{'type':'string','description':'Required for text search. Omit for explicit ids/case_refs, a continuation, or structured browse.'},'level':{'type':'string','enum':['knowledge','case','episode','contract']},
        'task':{'type':'string','description':'Exact task identifier for level=episode; not a physical applicability test.'},
        'source_episode':{'type':'string','minLength':1,'maxLength':300,
            'description':'Knowledge text search only: restrict to K whose exact case provenance or direct evidence references this registered source-run ID (episode_candidate.id or case source_episodes). Exact capture only, no ancestor/restart expansion. Source overlap is not relevance or applicability; other sources are not searched. Omit with ids, case_refs, browse, other levels or any continuation.'},
        'domain':{'type':'string','enum':list(library.FAMILIES)},
        'family':{'type':'string','enum':list(sum(library.FAMILIES.values(),()))},
        'roles':{'type':'object','description':'Navigation labels in an explicit family. Knowledge derives them from support cases; unknown old labels remain candidates. Inspect actual role_facets; never guess keys/values.',
                 'additionalProperties':{'type':'string'}},
        'conditions':{'type':'object','description':'Declared applicability context, not measured facts or an episode/task locator. For current unorganized actions use trajectory/segment/evidence tools; a case search cannot retrieve a case that has not been written.',
                      'additionalProperties':{'type':'string'}},
        'case_refs':{'type':'array','maxItems':4,'items':{'type':'object','properties':{
            'id':{'type':'string'},'revision':{'type':'integer'}},'required':['id','revision']}},
        'ids':{'type':'array','items':{'type':'string'},'minItems':1,'maxItems':6,
               'description':'Exact IDs in the selected layer, in requested order; case IDs resolve at the visible snapshot. Use case_refs for pinned case revisions. Do not combine selectors.'}}

def policy_memory_tools():
    from .body_index import tool
    return [tool(),function('query_experience','Use when a historical body relation or physical response could change the next action, '
        'its extent, or its observation boundary: e.g. retention during reorientation, contact-height response, '
        'or a camera/action mapping. Ask one specific question; no Sol call or motion. '
        'Default knowledge; level=case drills into conditional observations when finer detail is needed or knowledge is absent. '
        'Default view=statement preserves text, IF conditions and limitations without full provenance. Use view=detail '
        'or a continuation when exact source history is needed; navigation previews are not statements. '
        'Read level=episode with source_episodes IDs for conditional process history, not certified task outcomes. The memory index is a hint, not an exhaustive allowlist. Do not query for current pixels/depth/pose, '
        'facts already supplied, or an action adequately determined by current observations. '
        'Use domain alone if the family is uncertain; contact_response covers action-induced object responses, '
        'retention_release covers holding/release evidence. Results are candidates: check the object, action and conditions; '
        'a mismatched object or sequence does not answer the question. Deliberately revise the scope when needed. '
        'domain/family/roles are structured filters; inspect actual role_facets before using role filters.',
        query_properties(),[]),
        function('manage_memory','Ask Sol/xhigh when a consequential question needs comparison or reinterpretation of cases, '
        'a conflict or changed conditions need review, or a useful batch of success/failure experience needs organization. '
        'State the small uncertainty, not a source-ID list. Use direct query for already-organized facts and measurement '
        'for current geometry. Manager returns evidence, limits and updates, never EEF targets. '
        'Sol rounds are recorded separately from primary calls; missing knowledge alone is not a reason to invent a rule.',
        {'question':{'type':'string'},'purpose':{'type':'string','enum':['review','learn']},
         'conditions':{'type':'object','additionalProperties':{'type':'string'}},
         'episode_outline':outline_schema()},['question','purpose'])]

def outline_schema():
    return {'type':'array','maxItems':6,'description':'Terminal only, before result delivery: brief whole-process interpretation, including grasp/relative pose, downstream transformations and gaps. Order by first receipt; spans may overlap for concurrent work and are not an executable sequence. No need to repeat raw poses. Empty is valid; at most 4096 UTF-8 bytes of compact serialized stages, excluding outer tool/event/context envelopes.',
        'items':{'type':'object','properties':{'summary':{'type':'string'},'first_receipt':{'type':'string'},
            'last_receipt':{'type':'string'},'conditions':{'type':'object','additionalProperties':{'type':'string'}},
            'unknowns':{'type':'array','items':{'type':'string'}}},
            'required':['summary','first_receipt','last_receipt','conditions','unknowns'],'additionalProperties':False}}

def patch_schema():
    return {'type':'array','items':{'type':'object','properties':{
        'op':{'type':'string','enum':['new','support','revise','counterexample']},
        'local':{'type':'string','description':'New case handle, e.g. c1; not stored. Required for a new case.'},
        'claim_id':{'type':'string'},
        'reading_role':{'type':'string','enum':['intrinsic_candidate','binding_geometry','scene_observation','interaction']},
        'kind':{'type':'string','enum':['body','external']},
        'module':{'type':'string','enum':list(sum(library.FAMILIES.values(),()))},
        'observed_entity':{'type':'string','enum':['robot_part','tool_part','scene_object','unknown']},
        'observable':{'type':'string','enum':['configuration','relative_geometry','pixel_position','visibility','local_response','interaction_effect','unknown']},
        'relation_type':{'type':'string','enum':['observed_interaction']},
        'pending_event_id':{'type':'string','description':'Optional exact registered host pending-event ID, not an observation/receipt. Omit for historical receipt-backed interactions; retain relation_type=observed_interaction and source evidence.'},'text':{'type':'string','maxLength':1800,'description':'Conditional case: at most1800 Unicode characters, not a raw pose table.'},
        'conditions':{'type':'object','additionalProperties':{'type':'string'}},
        'reference_frame':{'type':'string','enum':['image','world','tool_local','grasp']},
        'depends_on':{'type':'array','description':'Source dependency field names, e.g. body, cameras or depth; never hash values.','items':{'type':'string'}},
        'epistemic':{'type':'string','enum':['visually_inferred','telemetry_inferred','hypothesis']},
        'evidence':{'type':'array','items':{'type':'string'}},
        'receipt_id':{'type':'string','description':'Select the single actually read, executed receipt witnessing this interaction, with its true before and exact registered post in evidence; this selection does not certify an entire workflow.'},
        'post_observation_id':{'type':'string','description':'Use that receipt\'s exact post observation; for an external interaction, every cited surface inspection must be captured at this post or the same receipt\'s before, so measurements from other stages need their own correctly witnessed cases.'},
        'navigation':{'type':'object','description':'Optional source-backed navigation labels, not proof of operation success. Missing labels stay unknown.',
            'properties':{k:{'type':'string','maxLength':100} for k in ('object','part','operation')},'additionalProperties':False}},
        'required':['op','reading_role','kind','module','text','conditions','reference_frame','epistemic','evidence']}}

def knowledge_schema():
    return {'type':'array','items':{'type':'object','properties':{
        'op':{'type':'string','enum':['add','revise','retire','append_refs'],'description':'append_refs supplies only id and new refs: host preserves meaning, parameters and existing refs. Exact duplicate is a no-op; changed source version/relation requires revise. add/revise supply the full record.'},'id':{'type':'string','description':'Existing knowledge ID. For append_refs, a complete current statement or detail in this transaction is sufficient for the target; each new source still needs its own required read permissions. For revise/retire, first read the complete current view=detail, including every page. Appending references cannot change meaning or existing sources.'},'local':{'type':'string','description':'New knowledge handle k1; usable by later knowledge refs and default selection in this batch.'},'reason':{'type':'string'},
        'domain':{'type':'string','enum':list(library.FAMILIES)},
        'family':{'type':'string','enum':list(sum(library.FAMILIES.values(),()))},
        'question':{'type':'string','maxLength':600,'description':'At most600 UTF-8 bytes; host checks bytes.'},'text':{'type':'string','maxLength':1800,'description':'At most1800 UTF-8 bytes; host checks bytes.'},'conditions':{'type':'object','maxProperties':5,'additionalProperties':{'type':'string'}},
        'strength':{'type':'string','enum':['configuration','observation','hypothesis']},
        'use':{'type':'string','maxLength':900,'description':'The specific decision or query influenced; at most900 UTF-8 bytes, not future EEF targets.'},
        'unknowns':{'type':'array','items':{'type':'string'}},
        'params':{'type':'array','items':{'type':'object','properties':{
            'name':{'type':'string'},'value':{'anyOf':[{'type':'number'},{'type':'array','items':{'type':'number'}}]},
            'unit':{'type':'string'},'frame':{'type':'string'},'source':{'type':'string','description':'Exact supporting evidence/case id or local case handle from refs; host resolves it. Navigation references cannot supply parameter values.'}},
            'required':['name','value','unit','frame','source']}},
        'depends_on':{'type':'array','description':'Source dependency field names, e.g. body, cameras or depth; never hash values.','items':{'type':'string'}},
        'refs':{'type':'array','items':{'type':'object','properties':{
            'type':{'type':'string','enum':['case','knowledge','evidence'],'description':'Knowledge refs require relation=related and a specific reason: navigation only, no support, dependency pins or parameter source. Related case refs are also navigation. Direct evidence must match the supporting-case contract; read permission and compatibility are independent.'},'id':{'type':'string'},
            'local':{'type':'string','description':'Use local instead of id for a newly created case or knowledge item.'},
            'relation':{'type':'string','enum':['support','counter','related'],'description':'Required for case and knowledge references; knowledge must use related.'},
            'reason':{'type':'string','minLength':1,'description':'Required for case and knowledge references: why this exact source supports, counters or only relates to this statement. Knowledge is navigation only.'},
            'unverified_conditions':{'type':'array','items':{'type':'string'}},'resolution':{'type':'string'}},'required':['type'],
            'allOf':[{'if':{'properties':{'type':{'enum':['case','knowledge']}},'required':['type']},
                      'then':{'required':['relation','reason']}},
                     {'if':{'properties':{'type':{'const':'knowledge'}},'required':['type']},
                      'then':{'properties':{'relation':{'const':'related'}}}}]}}},'required':['op']}}
