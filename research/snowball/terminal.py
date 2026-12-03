"""Public terminal archive and same-episode consolidation, without evaluator input."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from .management.startup import EMPTY_PREPARATION, restore_empty_preparation
from .model_accounting import attempt_archive, run_transport
from .session import MemorySession
from .trace import write_once


from .terminal_prompts import TERMINAL_QUESTION


def _ledger_certificate(budget):
    if budget is None:return None
    view=budget.view();path=Path(budget.path).resolve()
    return {'path':str(path),'limit':view['limit'],'used':view['used'],
        'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def _state_certificate(session):
    # Final mechanical cost/episode metadata may be appended after learning;
    # physical sources, material revisions, links and commit records may not change.
    digest=hashlib.sha256()
    tables=[r[0] for r in session.store.db.execute("SELECT name FROM sqlite_master WHERE type='table' "
        "AND name NOT LIKE 'sqlite_%' AND name!='episode_records' ORDER BY name")]
    for name in tables:
        quoted='"'+name.replace('"','""')+'"'
        sql='SELECT * FROM '+quoted+(" WHERE kind!='episode_cost'" if name=='evidence' else '')+' ORDER BY rowid'
        digest.update(json.dumps([name,[list(row) for row in session.store.db.execute(sql)]],
            ensure_ascii=False,separators=(',',':')).encode())
    root = session.trace.root
    calls, _ = attempt_archive(root, run_transport(root))
    certificate = {'material_and_source_sha256':digest.hexdigest(),
        'primary_ledger':_ledger_certificate(getattr(session,'budget',None)),
        'manager_ledger':_ledger_certificate(getattr(session.manager.client,'budget',None)),
        'native_calls_sha256':hashlib.sha256(calls.read_bytes()).hexdigest() if calls.exists() else None}
    manager_transport = run_transport(root, 'manager')
    if manager_transport != 'codex_cli':
        manager_calls, archive = attempt_archive(root / 'management', manager_transport)
        manager_field = ('manager_responses_sha256' if manager_transport == 'openai_responses'
                         else f'manager_{archive.name}_calls_sha256')
        certificate[manager_field] = (
            hashlib.sha256(manager_calls.read_bytes()).hexdigest() if manager_calls.exists() else None
        )
    return certificate


def _verify_completed(session, result):
    if result.get('state_certificate')!=_state_certificate(session):
        raise RuntimeError('Terminal checkpoint database/ledger mismatch; reconcile without inference')
    if result['status']=='PASS':
        request_file=session.trace.root/'terminal_management_request.json'
        if not request_file.exists():raise RuntimeError('Terminal request identity missing')
        request=json.loads(request_file.read_text())
        if request.get('identity')!=result['identity']:raise RuntimeError('Terminal request identity differs')
        events=_events(session.trace.root,{'manager_group_publication','manager_tool_result'})
        publication=result.get('publication')
        if not any(e['id']==publication and e['kind']=='manager_group_publication'
                   and e['payload'].get('status')=='PASS'
                   and e['payload'].get('complete',True) is True for e in events):
            raise RuntimeError('Terminal completed publication missing')
        if not any(e['kind']=='manager_tool_result' and e['payload'].get('request')==request['request']
                   and e['payload'].get('tool')=='publish_materials'
                   and e['payload'].get('result',{}).get('publication')==publication
                   and e['payload'].get('result',{}).get('status')=='PASS'
                   and e['payload'].get('result',{}).get('complete',True) is True for e in events):
            raise RuntimeError('Terminal publication lacks its completed request result')


def consolidate(session, *, host_boundary=None):
    """One public-only terminal learning transaction on the existing manager ledger.

    A started transaction without a completed checkpoint requires reconciliation;
    it is never automatically retried, even if its native outcome is unknown.
    """
    if not getattr(session, 'episode_ended', False):
        raise ValueError('Terminal consolidation requires ended physical execution')
    if session.manager is None:
        raise RuntimeError('Terminal consolidation requires the configured episode manager')
    last = session.last_receipt
    receipt = (last or {}).get('data', {})
    tool = receipt.get('plan', {}).get('trace', {}).get('tool') if receipt.get('policy_stop') else None
    observation = session.current_observation or {}
    accepted_end = (tool in ('finish_task', 'give_up') and receipt.get('execution') == 'complete'
        and receipt.get('unknown_command') is None and last['id'].startswith(session.episode + ':')
        and observation.get('data', {}).get('after_receipt') == last['id'])
    if not accepted_end:
        if host_boundary is None:
            return {'status': 'SKIPPED', 'reason': 'no_accepted_actor_end_claim', 'robot_actions': 0}
        from .episodes import read as read_episodes
        public = read_episodes(session.store, ids=[session.episode], limit=1)[0]
        if public['mechanical_gaps'].get('unknown_execution_outcome'):
            raise RuntimeError('Unknown execution outcome at host boundary')
        if not public['executed_actions']:
            return {'status': 'SKIPPED', 'reason': 'no_executed_interval_at_host_boundary', 'robot_actions': 0}
    root = session.trace.root
    complete = root / 'terminal_consolidation.json'
    started = root / 'terminal_consolidation_started.json'
    source_hashes = root / 'source_hashes.json'
    identity = {'episode': session.episode,
        'source_identity': hashlib.sha256(source_hashes.read_bytes()).hexdigest() if source_hashes.exists() else None}
    if accepted_end:
        identity['accepted_stop_receipt'] = last['id']
        trigger = 'primary_completion_claim' if tool == 'finish_task' else 'primary_give_up'
    else:
        identity['host_boundary'] = host_boundary
        trigger = host_boundary
    if complete.exists():
        result = json.loads(complete.read_text())
        if result.get('identity') != identity or result.get('status') not in ('PASS', 'DEFERRED_ALLOWANCE'):
            raise RuntimeError('Terminal consolidation is incomplete; reconcile the existing transaction')
        _verify_completed(session,result)
        from .episodes import note_terminal_consolidation
        note_terminal_consolidation(session, result)
        return result
    if started.exists():
        raise RuntimeError('Terminal consolidation outcome requires reconciliation; no automatic retry')
    if session.stop_requested():
        return {'status': 'SKIPPED', 'reason': 'operator_stop', 'robot_actions': 0}
    budget = getattr(session.manager.client, 'budget', None)
    before = budget.view() if budget is not None else None
    record = {'episode': session.episode, 'identity': identity, 'trigger': trigger,
        'final_observation_ref': session.current_observation['id'] if session.current_observation else None,
        'last_receipt_ref': session.last_receipt['id'] if session.last_receipt else None,
        'manager_allowance_before': before, 'robot_actions': 0, 'policy_cli_invocations': 0,
        'qualification': 'Public physical evidence only; actor end claims are not certified outcomes. '
            'All inference uses the same episode manager allowance; no evaluator input.'}
    if before is not None and before['remaining'] == 0:
        result = {**record, 'status': 'DEFERRED_ALLOWANCE', 'reason': 'manager_call_allowance_exhausted',
            'state_certificate':_state_certificate(session)}
        write_once(complete, result)
        from .episodes import note_terminal_consolidation
        note_terminal_consolidation(session, result)
        session.trace.event('terminal_consolidation_deferred', result)
        return result
    write_once(started, record)
    session.trace.event('terminal_consolidation_started', record)
    def capture_request(request):
        write_once(root / 'terminal_management_request.json', {'identity': identity, 'request': request['id']})

    result = session.manager.run(TERMINAL_QUESTION, 'learn', request_callback=capture_request)
    after = budget.view() if budget is not None else None
    calls_field = ('manager_cli_invocations' if run_transport(root, 'manager') == 'codex_cli'
                   else 'manager_model_attempts')
    summary = {**record, 'status': result['status'], 'publication': result.get('publication'),
        'manager_allowance_after': after,
        calls_field: after['used'] - before['used'] if before is not None and after is not None else None,
        'memory_updates': result.get('memory_updates', []),
        'knowledge_updates': result.get('knowledge_updates', [])}
    if result.get('decision_learning'):
        summary['decision_learning'] = result['decision_learning']
    if result.get('decision_learning_issues'):
        summary['decision_learning_issues'] = result['decision_learning_issues']
    if result.get('reason') == 'manager_call_allowance_exhausted':
        summary.update(status='DEFERRED_ALLOWANCE', reason=result['reason'])
    intervals=[]
    for row in session.store.db.execute("SELECT id,payload FROM evidence WHERE run=? AND kind='receipt' "
            "AND json_extract(payload,'$.executed_actions')>0 ORDER BY sequence",(session.episode,)):
        data=json.loads(row['payload'])
        post=session.store.db.execute("SELECT id FROM evidence WHERE run=? AND kind='observation' "
            "AND json_extract(payload,'$.after_receipt')=? ORDER BY sequence LIMIT 1",(session.episode,row['id'])).fetchone()
        intervals.append((row['id'], bool(post and {row['id'],data['before_observation'],post['id']}<=session.manager.allowed)))
    summary['coverage']={'nonzero_action_intervals':len(intervals),
        'complete_raw_witnesses_read':sum(read for _,read in intervals),
        'unread_raw_witnesses':sum(not read for _,read in intervals),
        'rgb_observations_viewed':len(session.manager.seen_images),
        'qualification':'Delivered complete raw witnesses, not an estimate of useful knowledge or a success certificate. '
            'Navigation and existing case/K reads are not counted as raw witness reads.'}
    summary['state_certificate']=_state_certificate(session)
    write_once(complete, summary)
    if summary['status'] in ('PASS','DEFERRED_ALLOWANCE'):
        from .episodes import note_terminal_consolidation
        note_terminal_consolidation(session, summary)
    session.trace.event('terminal_consolidation_completed', summary)
    if summary['status'] not in ('PASS', 'DEFERRED_ALLOWANCE'):
        raise RuntimeError('Terminal consolidation is incomplete; committed materials and ledgers are retained')
    return summary


def finalize(session, manifest, *, env_steps, env_limit, evaluate,
             allowance_stop=False, operator_stop=False):
    """Finish public learning before reporting private results, retaining both failures."""
    result={'status':'NEEDS_WORK'}
    try:
        operator_stop = operator_stop or session.stop_requested()
        result['terminal_archive']=archive(session,manifest,env_steps=env_steps,env_limit=env_limit,
            allowance_stop=allowance_stop,operator_stop=operator_stop)
        result['execution_termination']=result['terminal_archive']['execution_termination']
        stopped = operator_stop or session.stop_requested()
        if stopped:
            result['terminal_consolidation'] = {'status':'SKIPPED', 'reason':'operator_stop', 'robot_actions':0}
        else:
            host_boundary = None
            if env_steps >= env_limit:
                host_boundary = 'external_execution_limit'
            elif allowance_stop:
                if not session.action_allowance_low():
                    raise RuntimeError('Unverified primary allowance at terminal boundary')
                host_boundary = 'model_allowance_boundary'
            result['terminal_consolidation']=consolidate(session,host_boundary=host_boundary)
        result['terminal_archive']['consolidation']=result['terminal_consolidation']['status']
        stopped=stopped or session.stop_requested() or result['terminal_consolidation'].get('reason')=='operator_stop'
        result['status']='NEEDS_WORK' if stopped else 'PASS'
        if stopped:result['diagnostic_stop']=True
    except BaseException as error:
        result.update(status='NEEDS_WORK',terminal_error_type=type(error).__name__,error_type=type(error).__name__)
        result.setdefault('terminal_consolidation',{'status':'INTERRUPTED','requires_reconciliation':True})
        session.trace.event('terminal_public_finalization_failure',{'error_type':type(error).__name__,
            'qualification':'No retry; keep original sources, committed groups and cumulative ledgers.'})
    evaluation=None
    try:
        evaluation=evaluate()
    except BaseException as error:
        result.update(status='NEEDS_WORK',evaluation_error_type=type(error).__name__)
        result.setdefault('error_type',type(error).__name__)
        session.trace.event('terminal_evaluation_reporting_failure',{'error_type':type(error).__name__},visibility='private')
    return result,evaluation


def _events(root, kinds):
    result = []
    for line in (root / 'events.jsonl').read_text().splitlines():
        ref = json.loads(line)
        if ref['kind'] not in kinds:
            continue
        path = Path(ref['path'])
        if path.parent != root / 'events' or hashlib.sha256(path.read_bytes()).hexdigest() != ref['sha256']:
            raise ValueError('Terminal source evidence changed')
        result.append(json.loads(path.read_text()))
    return result


def restore_session(trace, store, source_run, manager_client):
    """Restore the current management state, without replaying physics or old writes."""
    source_run = Path(source_run).resolve()
    if not (source_run / 'report.json').is_file():
        raise ValueError('Terminal review requires a closed episode report')
    manifest = json.loads((source_run / 'manifest.json').read_text())

    def record(kind, *, last=True):
        order = 'DESC' if last else 'ASC'
        row = store.db.execute(f'SELECT * FROM evidence WHERE run=? AND kind=? ORDER BY sequence {order} LIMIT 1',
                               (source_run.name, kind)).fetchone()
        if row is None:
            raise ValueError(f'Missing terminal source: {kind}')
        return {**dict(row), 'data': store.evidence_payload(row['id'])}

    current = record('observation')
    session = MemorySession(trace, store, task=manifest['task'], dependencies=current['data']['dependencies'],
        perception_profile=manifest['perception_profile'],
        archive_actor_observations=manifest.get('archive_actor_observations', False),
        terminal_body_return=manifest.get('terminal_body_return', False),
        separate_measurement_body=manifest.get('separate_measurement_body', False))
    session.decision_learning_archived=True
    session.episode = source_run.name
    session.current_observation = current
    session.body_prior = record('known_config', last=False)
    session.task_specification = record('task_specification', last=False)
    session.task_instruction = session.task_specification['data']['instruction']
    rid = current['data'].get('after_receipt')
    if rid:
        session.last_receipt = {'id': rid, 'data': store.evidence_payload(rid)}
    session.attach_manager(manager_client)
    events = _events(source_run, {'manager_group_publication', 'manager_tool_result', EMPTY_PREPARATION,
                                  'attachment_change', 'attachment_observation'})
    publications = [event for event in events if event['kind'] == 'manager_group_publication']
    manager = session.manager
    if publications:
        publication = publications[-1]
        saved = publication['payload']
        if 'default_ids' not in saved:
            raise ValueError('Archived management uses an unsupported publication format')
        manager.default_ids = saved['default_ids']
        manager.default_versions = saved['default_versions']
        manager.history_ids = saved['history_ids']
        manager.history_versions = saved['history_versions']
        manager.version, manager.prepared = saved['version'], True
        manager.frontier = saved['source_frontier']
        manager.publication = publication['id']
        # Committed defaults/version may come from a partial group publication.
        # The working interpretation independently needs a matching completed PASS.
        completions = [event for event in events if event['kind'] == 'manager_tool_result']
        for candidate in reversed(publications):
            if any(manager.remember_completed_result(candidate, event) for event in reversed(completions)):
                break
    elif manifest.get(EMPTY_PREPARATION) is True:
        checkpoints = [event for event in events if event['kind'] == EMPTY_PREPARATION]
        if len(checkpoints) != 1:
            raise ValueError('Completed episode has no unique empty preparation checkpoint')
        restore_empty_preparation(session, checkpoints[0])
    else:
        raise ValueError('Completed episode has no task preparation')
    for event in events:
        payload = event['payload']
        if event['kind'] in {'attachment_change', 'attachment_observation'}:
            session.attachment[payload['arm']] = payload['new']
    # The latest observation's pins remain authoritative; old declarations are only interpretations.
    return session, manifest



def archive(session, manifest, *, env_steps, env_limit, allowance_stop=False, operator_stop=False):
    from . import episodes
    termination=episodes.termination_reason(env_steps=env_steps,env_limit=env_limit,
        allowance_stop=allowance_stop,last_receipt=session.last_receipt)
    if operator_stop:termination='operator_stop'
    episodes.begin(session,manifest,termination=termination)
    receipt=(session.last_receipt or {}).get('data',{})
    trace=receipt.get('plan',{}).get('trace',{})
    arguments=trace.get('arguments',{}) if receipt.get('policy_stop') and trace.get('tool') in ('finish_task','give_up') else {}
    try:
        episodes.seal(session,arguments.get('episode_outline',[]))
        outline_status='recorded_unreviewed'
    except (KeyError,TypeError,ValueError) as error:
        session.trace.event('episode_outline_unverified',{'reason':str(error),
            'qualification':'No stage interpretation admitted; original controller request retained.'})
        episodes.seal(session,[])
        outline_status='invalid_optional_interpretation_retained_in_original_request'
    return {'robot_actions':0,'policy_cli_invocations':0,'execution_termination':termination,
        'outline_status':outline_status,'consolidation':'deferred_to_next_episode_preparation',
        'qualification':'No terminal model turn, task outcome input or automatic maintenance call.'}
