"""Actor schemas and optional, accountable experience declarations."""
from .knowledge import function
from .rgb_views import feedback_schema


def experience_schema():
    return {'experience_basis':{'type':'array','maxItems':4,'items':{'type':'object',
        'properties':{'level':{'type':'string','enum':['knowledge','case']},'id':{'type':'string'},
            'revision':{'type':'integer','minimum':1}},'required':['level','id','revision'],'additionalProperties':False},
        'description':'Optional exact statements actually supplied that influenced this action extent or observation boundary. Delivery is not proof of benefit.'},
        'boundary_reason':{'type':'string','maxLength':300,'description':'Optional concise condition that permits continuation, or requires the next observation. No extra narrative is required for routine moves.'}}


def validate_experience(session,arguments):
    reason=arguments.get('boundary_reason')
    if reason is not None and (not isinstance(reason,str) or len(reason)>300):raise ValueError('boundary_reason must be at most300 characters')
    refs=arguments.get('experience_basis',[])
    if not isinstance(refs,list) or len(refs)>4:raise ValueError('experience_basis has at most4 exact statements')
    from .readout import delivered_statement
    for r in refs:
        if not isinstance(r,dict) or set(r)!={'level','id','revision'} or r['level'] not in ('knowledge','case') or not isinstance(r['id'],str) or type(r['revision']) is not int or r['revision']<1:
            raise ValueError('Experience references require exact level/id/revision')
        prefix=(r['level']=='knowledge' and (r['id'],r['revision']) in getattr(session,'_actor_prefix_deliveries',set()))
        if not prefix and not delivered_statement(session,'policy:'+session.episode,r['level'],r['id'],r['revision']):
            raise ValueError('Experience statement was not delivered in this episode')
    if refs or reason is not None:
        session.evidence('execution_strategy',{'experience_basis':refs,'boundary_reason':reason,
            'source_observation':session.current_observation['id'],
            'qualification':'Actor-declared use of delivered statements; not host-certified applicability, success or causal savings.'})


def plan_tools(targets,memory):
    stage={'type':'object','properties':{'targets':targets,'observe_after':{'type':'boolean'},
        'expect_note':{'type':'string','maxLength':500},'speed_scale':{'type':'number','minimum':.25,'maximum':1},
        'max_position_error_m':{'type':'number','exclusiveMinimum':0},
        'max_orientation_error_deg':{'type':'number','exclusiveMinimum':0},
        'expect_fingers_m':{'type':'object','description':'Optional arm -> interval in metres applied to EACH of the two measured finger joints independently, never their sum/opening width. Omission or a full configuration-range interval is explicitly unchecked, never a holding certificate.',
            'additionalProperties':{'type':'array','minItems':2,'maxItems':2,'items':{'type':'number'}}},
        'max_duration_s':{'type':'number','exclusiveMinimum':0},'max_joint_travel_deg':{'type':'number','exclusiveMinimum':0}},
        'required':['targets','observe_after','expect_note'],'additionalProperties':False}
    return [function('plan_motion','Compile and preview one to four ordered stages without moving. '
        'The reviewed native commands are cached; execute_plan never silently replans. RGB-only is supported. '
        'Each moving arm needs all six absolute pose dimensions, with the same semantics as move_eef. '
        'Arms move then jaws change within a stage. speed_scale in [0.25,1] slows configured arm step budgets; jaw dwell is unchanged. '
        'A true observe_after pauses after this prefix; unchanged cached tail stages may be approved using a new continuation handle after reviewing actual RGB. '
        'Choose false only when proceeding requires no new visual judgment. Closing may be followed by a bounded diagnostic lift before observation. '
        'Place a checkpoint where its stage-end image can answer the next decision question; common follow-up motions may go in its approved tail or the next plan. '
        'Measured arm tolerances are required to continue after arm movement; optional measured finger intervals never prove holding. '
        'Every continuous window between actor observations is bounded by the existing single-action cap; the full cached plan may span several windows. '
        'Complete preview JSON is bounded at24KiB; excessive plans are rejected without truncating constraints. '
        'Preview includes actual cached FK path samples, orientation, jaw events and costs. '
        'It is not scene collision/contact/retention simulation. Preview plus approval costs two actor turns; use short move_eef for uncertain or unprofitable fragments.',
        {'stages':{'type':'array','minItems':1,'maxItems':4,'items':stage},'feedback':feedback_schema(),**memory,**experience_schema()},['stages']),
        function('execute_plan','Approve the exact cached preview after checking the path, jaw events, observation boundary and costs. '
            'Use the initial plan_id or the newly returned next_execution_handle in plan_id. Every handle is single use. '
            'Changed physical state, receipt, protocol/dependencies or jaw goals rejects it; read-only inspections do not. '
            'At a normal observation checkpoint, first review actual RGB, then choose tail reuse, a new plan or a short move. '
            'Partial/unknown execution, deviations or faults invalidate the executable tail. Never replay an interrupted stage.',
            {'plan_id':{'type':'string','description':'Exact initial plan_id or latest next_execution_handle; no predictable cursor arithmetic.'}},['plan_id'])]
