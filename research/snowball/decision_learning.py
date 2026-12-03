"""A bounded cross-episode physical question and its witnessed use."""
from __future__ import annotations

import hashlib
import json

from . import library
from .contracts import current_contract
from .information import text_available
from .memory import encoded


STATIC_PINS = ('body', 'cameras', 'depth', 'execution', 'planner')
VERDICTS = ('supported', 'contradicted', 'inconclusive')
MAX_CARRIES = 3
FIELDS = {
    'opportunity': 'When this question would change a real decision',
    'check': 'One cheap observation or reversible action using current public inputs',
    'if_confirmed': 'What to choose when the discriminating observation supports it',
    'otherwise': 'What to choose or defer when the observation differs or is unclear',
    'verify': 'What independent subsequent physical observation checks the choice',
}
LEARN_INSTRUCTIONS = (
    'Decision learning is optional within this existing request. If decision_question_attempt is supplied, '
    'read its exact executed branch witness and review its local prediction as supported, contradicted or inconclusive. '
    'A check alone stays inconclusive. A decision_question_rejection is a no-motion planner result and cannot be reviewed as physical evidence. '
    'For persistence, use a later verification_receipt after support changes; '
    'inspect later public evidence if it could reverse the finding. If the move missed the material prerequisite, '
    'record the measured gap and leave the prediction inconclusive. From already-read physical endpoints, '
    'consider one recurring choice that a cheap current observation or reversible move could change. Compare effective '
    'and ineffective attempts when available; a single witness may motivate a conditional test. Give the two choices and '
    'the later observation that would test the prediction; mark verify_after_later_motion when needed. '
    'Publish via decision_learning, with a related case/K in the '
    'same group. One local result can qualify an open question. Apply the existing K evidence standard before '
    'promoting any rule. Use an exact K ID or local k handle if helpful. Do not add calls to fill a quota.'
)
def publication_schema():
    propose = {
        'op': {'type': 'string', 'const': 'propose'},
        **{key: {'type': 'string', 'maxLength': 180, 'description': description}
           for key, description in FIELDS.items()},
        'receipts': {'type': 'array', 'minItems': 1, 'maxItems': 2,
                     'items': {'type': 'string'},
                     'description': 'Exact nonzero before/receipt/post witnesses already read. Include one from this episode.'},
        'knowledge': {'type': 'string', 'description': 'Optional complete-read K ID or same-group k1. The host pins the exact revision.'},
        'verify_after_later_motion': {'type': 'boolean',
            'description': 'True when the first post-action frame is insufficient, e.g. the outcome must persist after a later withdrawal.'},
    }
    review = {
        'op': {'type': 'string', 'const': 'review'},
        'id': {'type': 'string'},
        'verdict': {'type': 'string', 'enum': list(VERDICTS)},
        'receipt': {'type': 'string', 'description': 'An exact linked receipt shown in the current episode learning attempt.'},
        'verification_receipt': {'type': 'string', 'description': 'If later motion supplies the independent outcome, use its exact same-run receipt and read both endpoints.'},
        'finding': {'type': 'string', 'maxLength': 280, 'description': 'Observed local result and the relevant limit. No whole-episode score or causal claim.'},
    }
    return {'type': 'array', 'maxItems': 2,
        'description': 'Optional. At most one new question and one review per episode. Five question texts total at most 560 UTF-8 bytes; keep them short.',
        'items': {'oneOf': [
        {'type': 'object', 'properties': propose,
         'required': [k for k in propose if k not in ('knowledge', 'verify_after_later_motion')],
         'additionalProperties': False},
        {'type': 'object', 'properties': review, 'required': [k for k in review if k != 'verification_receipt'],
         'additionalProperties': False},
    ]}}


def initialize(store):
    store.db.execute('''CREATE TABLE IF NOT EXISTS decision_questions(
        run TEXT PRIMARY KEY REFERENCES episode_records(run), id TEXT NOT NULL UNIQUE, payload TEXT NOT NULL)''')
    store.db.execute('''CREATE TABLE IF NOT EXISTS decision_question_reviews(
        id TEXT NOT NULL REFERENCES decision_questions(id), run TEXT NOT NULL REFERENCES episode_records(run),
        payload TEXT NOT NULL, PRIMARY KEY(id,run))''')


def _row(store, identifier):
    return store.db.execute('SELECT * FROM evidence WHERE id=?', (identifier,)).fetchone()


def _scope(session):
    return {'task': session.context['task'], 'contract': current_contract(session),
            'profile': session.perception.name,
            'pins': {k: session.dependencies[k] for k in STATIC_PINS if k in session.dependencies}}


def _sealed_operation(store, run, summary, identifier, operation, frontier):
    """A group may be committed before the episode finishes its learning request."""
    key = 'decision_questions' if operation == 'propose' else 'decision_reviews'
    terminal = json.loads(summary).get('terminal_consolidation', {})
    if terminal.get('status') != 'PASS' or identifier not in terminal.get(key, ()):
        return False
    cost = store.db.execute('SELECT cost_ref FROM episode_records WHERE run=?', (run,)).fetchone()
    return bool(cost and cost['cost_ref'] and library.source_visible(store, cost['cost_ref'], frontier))


def _description(item, fields):
    result = {}
    for key, limit in fields.items():
        value = item.get(key)
        if not isinstance(value, str) or not value.strip() or len(value.encode()) > limit or not text_available(value):
            raise ValueError(f'{key}: use public evidence and at most {limit} UTF-8 bytes')
        result[key] = value.strip()
    return result


def _witness(manager, receipt_id):
    store = manager.session.store
    row = _row(store, receipt_id) if isinstance(receipt_id, str) else None
    if row is None or row['kind'] != 'receipt':
        raise ValueError('Decision learning requires an exact executed receipt')
    data = json.loads(row['payload'])
    before = _row(store, data.get('before_observation'))
    post = store.db.execute("SELECT * FROM evidence WHERE kind='observation' AND run=? AND "
        "json_extract(payload,'$.after_receipt')=? ORDER BY sequence LIMIT 1", (row['run'], receipt_id)).fetchone()
    if (data.get('executed_actions', 0) <= 0 or data.get('execution') not in ('complete', 'partial')
            or data.get('unknown_command') is not None or data.get('policy_stop')
            or before is None or before['kind'] != 'observation' or post is None
            or before['run'] != row['run'] or not before['sequence'] < row['sequence'] < post['sequence']
            or post['sequence'] > manager.frontier.get(row['run'], -1)):
        raise ValueError('Use a known nonzero execution with matching observed before and after')
    refs = {'before': before['id'], 'receipt': receipt_id, 'post': post['id']}
    if not set(refs.values()) <= manager.allowed:
        raise ValueError('Read the complete before, receipt and post in this request')
    if not {before['id'], post['id']} <= (manager.seen_images | manager.seen_telemetry):
        raise ValueError('Read RGB or measured EEF at both physical endpoints; object effects need RGB')
    archived = store.db.execute('SELECT summary FROM episode_records WHERE run=?', (row['run'],)).fetchone()
    contract = current_contract(manager.session)
    if (not contract or archived is None or json.loads(archived[0]).get('contract_id') != contract):
        raise ValueError('Witness must come from an archived episode of this public task contract')
    pins = _scope(manager.session)['pins']
    if any(json.loads(endpoint['payload']).get('dependencies', {}).get(k) != v
           for endpoint in (before, post) for k, v in pins.items()):
        raise ValueError('Physical witness uses different static dependencies')
    return refs


def apply_publication(manager, operations, handles, versions):
    """Called inside the existing atomic group, after its case and K writes."""
    session = manager.session
    store = session.store
    if (not manager.ended_learn or not getattr(session, 'decision_learning', False)
            or getattr(session, 'decision_learning_archived', False)):
        raise ValueError('Decision learning writes require the live ended-episode learn transaction')
    if len(operations) > 2:
        raise ValueError('At most one new question and one review')
    results = []
    for item in operations:
        if item.get('op') == 'propose':
            if set(item) - {'op', 'receipts', 'knowledge', 'verify_after_later_motion', *FIELDS}:
                raise ValueError('Unknown decision question fields')
            fields = _description(item, dict.fromkeys(FIELDS, 180))
            if sum(len(v.encode()) for v in fields.values()) > 560:
                raise ValueError('Keep the five decision fields within 560 UTF-8 bytes total')
            ids = item.get('receipts')
            if (not isinstance(ids, list) or not 1 <= len(ids) <= 2
                    or any(not isinstance(v, str) for v in ids) or len(set(ids)) != len(ids)):
                raise ValueError('Use one or two distinct receipt IDs')
            witnesses = [_witness(manager, receipt) for receipt in ids]
            if not any(ref['receipt'].rsplit(':', 1)[0] == session.episode for ref in witnesses):
                raise ValueError('At least one physical witness must be from this ended episode')
            identifier = 'dq_' + hashlib.sha256(session.episode.encode()).hexdigest()[:20]
            record = {'id': identifier, 'source_run': session.episode, **fields, 'witnesses': witnesses}
            later = item.get('verify_after_later_motion', False)
            if type(later) is not bool:
                raise ValueError('verify_after_later_motion must be boolean')
            if later:record['verify_after_later_motion']=True
            pending = manager.decision_question
            if pending and all(record[k].casefold() == pending[k].casefold() for k in FIELDS):
                raise ValueError('The carried question already states this same test')
            if 'knowledge' in item:
                key = item['knowledge']
                if not isinstance(key, str) or (key in handles and not key.startswith('k')):
                    raise ValueError('Use a complete-read K ID or an added K handle in this group')
                kid, revision = handles.get(key, (key, versions.get(key)))
                row = store.db.execute('SELECT * FROM reusable_knowledge WHERE id=? AND revision=?',
                                       (kid, revision)).fetchone()
                if row is None or row['status'] != 'active':
                    raise ValueError('The exact active K must have been read or written in this group')
                record['knowledge'] = {'id': kid, 'revision': revision}
            if store.db.execute('SELECT 1 FROM decision_questions WHERE run=?', (session.episode,)).fetchone():
                raise ValueError('This episode already published its decision question')
            store.db.execute('INSERT INTO decision_questions VALUES(?,?,?)',
                             (session.episode, identifier, encoded({'scope': _scope(session), 'card': record})))
            results.append({'op': 'propose', **record})
        elif item.get('op') == 'review':
            required = {'op', 'id', 'verdict', 'receipt', 'finding'}
            if not required <= set(item) <= required | {'verification_receipt'} or item['verdict'] not in VERDICTS:
                raise ValueError('Review requires ID, linked receipt, verdict and observed finding')
            attempt = manager.decision_attempts.get(item['receipt']) if isinstance(item['receipt'], str) else None
            if attempt is None or attempt['id'] != item['id']:
                raise ValueError('Review a delivered question with a linked current executed decision')
            if attempt['branch'] == 'check' and item['verdict'] != 'inconclusive':
                raise ValueError('A check alone does not validate a choice; review the executed confirmed/otherwise branch')
            if (manager.decision_question.get('verify_after_later_motion') and item['verdict']!='inconclusive'
                    and 'verification_receipt' not in item):
                raise ValueError('This question needs a later verification receipt before closure')
            refs = _witness(manager, item['receipt'])
            finding = _description(item, {'finding': 280})
            result = {'op': 'review', 'id': item['id'], 'verdict': item['verdict'], **finding,
                      'witness': refs, 'branch': attempt['branch'], 'decision': attempt['decision'],
                      'changed_choice': attempt['changed_choice']}
            if 'verification_receipt' in item:
                verification = _witness(manager, item['verification_receipt'])
                post = _row(store, refs['post'])
                later = _row(store, verification['receipt'])
                if later['run'] != post['run'] or later['sequence'] <= post['sequence']:
                    raise ValueError('Verification must be later executed motion in the same episode')
                result['verification'] = verification
            store.db.execute('INSERT INTO decision_question_reviews VALUES(?,?,?)',
                             (item['id'], session.episode, encoded(result)))
            results.append(result)
        else:
            raise ValueError('Unknown decision learning operation')
    return results


def _same_statement(old, new):
    return all(old[k] == new[k] for k in old.keys() if k not in ('revision', 'refs'))


def _review_sources_visible(store, review, frontier):
    return all(library.source_visible(store, ref, frontier)
               for field in ('witness', 'verification') for ref in review.get(field, {}).values())


def _feedback(store, identifier, frontier):
    reviews = store.db.execute("SELECT r.run,r.payload,ep.summary FROM decision_question_reviews r "
        "JOIN episode_records ep ON ep.run=r.run WHERE r.id=? ORDER BY ep.rowid DESC", (identifier,))
    return [value for review in reviews
            if _sealed_operation(store, review['run'], review['summary'], identifier, 'review', frontier)
            and _review_sources_visible(store, (value := json.loads(review['payload'])), frontier)]


def upcoming(session, frontier):
    """Use only completed, compatible archives; no search over a growing transcript."""
    if not getattr(session, 'decision_learning', False) or session.frozen_revision is not None:
        return None
    store = session.store
    scope = _scope(session)
    if scope['contract'] is None:
        return None
    rows = store.db.execute("SELECT ep.run,ep.chain_ref,ep.summary,q.payload FROM episode_records ep "
        "LEFT JOIN decision_questions q ON q.run=ep.run WHERE ep.task=? AND ep.run!=? "
        "ORDER BY ep.rowid DESC LIMIT ?", (scope['task'], session.episode, MAX_CARRIES)).fetchall()
    for age, row in enumerate(rows, 1):
        if not row['payload'] or not library.source_visible(store, row['chain_ref'], frontier):
            continue
        data = json.loads(row['payload'])
        if (data['scope'] != scope or not _sealed_operation(store, row['run'], row['summary'],
                data['card']['id'], 'propose', frontier)):
            continue
        card = data['card']
        if any(not library.source_visible(store, ref, frontier)
               for witness in card['witnesses'] for ref in witness.values()):
            continue
        feedback = _feedback(store, card['id'], frontier)
        k = card.get('knowledge')
        if k:
            old = store.db.execute('SELECT * FROM reusable_knowledge WHERE id=? AND revision=?',
                                   (k['id'], k['revision'])).fetchone()
            newest = store.db.execute('SELECT * FROM reusable_knowledge WHERE id=? ORDER BY revision DESC LIMIT 1',
                                      (k['id'],)).fetchone()
            if (old is None or newest is None or not _same_statement(old, newest)
                    or not library.knowledge_visible(store, newest, store.revision, newest['revision'], frontier)):
                continue
            card['knowledge'] = {**k, 'current_revision': newest['revision']}
        if feedback:
            latest = next((item for item in feedback if item['verdict']=='contradicted'), feedback[0])
            card['prior_local_feedback'] = {key: latest[key] for key in ('verdict', 'branch', 'finding')}
        return {**card, 'age': age}
    return None


def navigation(card):
    if card is None:
        return None
    return {'id': card['id'], 'when': card['opportunity'],
            'read': {'level': 'decision_question', 'ids': [card['id']]},
            'use': 'Read only if applicable and uncertain. Optional decision_question_use on an influenced move, plan approval or hold check.'}


def actor_read(session, args):
    card = session.manager.decision_question if session.manager is not None else None
    if (set(args) != {'level', 'ids'} or card is None or args['ids'] != [card['id']]
            or session.decision_question_navigation != card['id']):
        raise ValueError('Use the exact decision_question ID from preparation, with only level and ids')
    result = {'status': 'PASS', 'decision_question': {k: card[k] for k in ('id', *FIELDS)},
              'qualification': 'A conditional question from earlier observed actions. Compare current public evidence; no required action.'}
    if 'knowledge' in card:
        result['related_knowledge_navigation'] = card['knowledge']
    if 'prior_local_feedback' in card:
        result['prior_local_feedback'] = {**card['prior_local_feedback'],
            'scope':'One observed local result. Recheck its applicability in the current scene.'}
    if card.get('verify_after_later_motion'):
        result['decision_question']['verify_after_later_motion']=True
    session.trace.event('decision_question_read', {
        'id': card['id'], 'observation': session.current_observation['id'], 'result': result})
    return json.dumps(result, ensure_ascii=False)


def note_delivery(session, transport, call_index):
    card = session.manager.decision_question if session.manager is not None else None
    if card is None or not transport or not transport.get('native_attempt_id'):
        return
    identifier = card['id']
    if transport.get('decision_question_navigation') == identifier and session.decision_question_navigation != identifier:
        session.decision_question_navigation = identifier
        session.trace.event('decision_question_navigation_delivery', {
            'id': identifier, 'native_attempt_id': transport['native_attempt_id'], 'policy_call_index': call_index})
    declared = transport.get('decision_question_input')
    if declared and declared['id'] == identifier:
        session.decision_question_input = {'id': identifier, 'native_attempt_id': transport['native_attempt_id'],
            'policy_call_index': call_index, 'prompt_sha256': declared['sha256']}
        session.trace.event('decision_question_delivery', session.decision_question_input)
    retained = transport.get('decision_question_retained', False)
    delivery = session.decision_question_input
    session.decision_question_delivered = delivery if delivery and retained else None
    session.decision_question_decision = transport['native_attempt_id']


def use_schema(*, for_hold=False):
    branches = ['check'] if for_hold else ['check', 'confirmed', 'otherwise']
    action = 'hold check' if for_hold else 'move or plan approval'
    return {'type': 'object', 'properties': {
        'id': {'type': 'string'},
        'branch': {'type': 'string', 'enum': branches},
        'observed': {'type': 'string', 'maxLength': 180},
        'changed_choice': {'type': 'boolean', 'description': 'True if this experience changed this action or observation boundary.'},
    }, 'required': ['id', 'branch', 'observed', 'changed_choice'], 'additionalProperties': False,
        'description': f'Optional when a queried decision question influenced this {action}. State the current evidence; ordinary actions need no annotation.'}


def mark_use(session, item, *, tool=None, rejected_plan=None):
    """Invalid optional attribution has no effect on the already validated action."""
    delivered = session.decision_question_delivered
    if (not isinstance(item, dict) or set(item) != {'id', 'branch', 'observed', 'changed_choice'}
            or delivered is None or item['id'] != delivered['id']
            or item['branch'] not in ('check', 'confirmed', 'otherwise')
            or type(item['changed_choice']) is not bool):
        raise ValueError('Decision use requires the exact question retained in the current input')
    if tool == 'hold' and item['branch'] != 'check':
        raise ValueError('A timed hold can record a check of this question')
    observed = _description(item, {'observed': 180})
    payload = {
        'id': item['id'], 'branch': item['branch'], **observed, 'changed_choice': item['changed_choice'],
        'observation': session.current_observation['id'], 'delivery': delivered,
        'native_attempt_id': session.decision_question_decision,
    }
    if rejected_plan is not None:
        return session.evidence('decision_question_plan_rejected', {
            **payload, 'tool': tool, 'planning_result': rejected_plan, 'executed_actions': 0})['id']
    decision = session.evidence('decision_question_use', payload)
    return decision['id']


def latest_rejection(session, frontier):
    card = session.manager.decision_question
    if card is None:
        return None
    row = session.store.db.execute(
        "SELECT id,payload FROM evidence WHERE kind='decision_question_plan_rejected' AND run=? "
        "AND sequence<=? AND json_extract(payload,'$.id')=? ORDER BY sequence DESC LIMIT 1",
        (session.episode, frontier.get(session.episode, -1), card['id'])).fetchone()
    if row is None:
        return None
    value = json.loads(row['payload'])
    branch_field = {'check': 'check', 'confirmed': 'if_confirmed', 'otherwise': 'otherwise'}[value['branch']]
    return {'event': row['id'], 'proposed_branch': card[branch_field], **{k: value[k] for k in (
        'id', 'branch', 'changed_choice', 'observed', 'planning_result', 'executed_actions')}}


def attempts(session, frontier):
    """Join recorded actor use to real receipts. Keep at most two review candidates."""
    card = session.manager.decision_question
    if card is None:
        return {}
    db = session.store.db
    rows = db.execute("SELECT id,sequence,payload FROM evidence WHERE kind='receipt' AND run=? AND sequence<=? "
        "AND json_extract(payload,'$.executed_actions')>0 "
        "AND json_extract(payload,'$.plan.execution_strategy.decision_question_use') IS NOT NULL ORDER BY sequence",
        (session.episode, frontier.get(session.episode, -1))).fetchall()
    result = {}
    for row in rows:
        data = json.loads(row['payload'])
        plan = data['plan']
        use = plan['execution_strategy']['decision_question_use']
        decision = _row(session.store, use)
        if decision is None or decision['run'] != session.episode or decision['kind'] != 'decision_question_use':
            continue
        value = json.loads(decision['payload'])
        source = plan.get('approval_source_observation_id') if plan.get('execution_handle') else data['before_observation']
        if (value['id'] != card['id'] or value['observation'] != source
                or decision['sequence'] >= row['sequence']
                or value['delivery']['id'] != card['id']
                or value['native_attempt_id'] != data.get('call_id')
                or data.get('unknown_command') is not None or data.get('policy_stop')):
            continue
        post = db.execute("SELECT id FROM evidence WHERE kind='observation' AND run=? AND sequence<=? "
            "AND json_extract(payload,'$.after_receipt')=? ORDER BY sequence LIMIT 1",
            (session.episode, frontier[session.episode], row['id'])).fetchone()
        if post:
            result[row['id']] = {'id': card['id'], 'decision': use, 'before': data['before_observation'],
                'receipt': row['id'], 'post': post['id'], 'branch': value['branch'],
                'decision_observation': source,
                'observed': value['observed'], 'changed_choice': value['changed_choice']}
    if len(result) <= 2:
        return result
    # Preserve a real check and the latest executed choice, not intermediate retries.
    check = next((key for key,value in result.items() if value['branch']=='check'), next(iter(result)))
    choice = next((key for key in reversed(result) if result[key]['branch']!='check'), next(reversed(result)))
    return {key: result[key] for key in result if key in (check, choice)}
