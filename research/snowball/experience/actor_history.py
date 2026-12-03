"""Rank archived actor words inside the public episode and observation scope."""

import json

from ..contracts import STATIC_KEYS, current_contract
from ..embedding_client import EmbeddingError
from ..readout import _continuation, size
from ..retrieval import content_terms, sufficient_overlap
from .actor_observations import read_archived


DEFERRED_OBSERVATION = 'deferred_actor_observation'
OBSERVATION_CONTINUATION = 'original_actor_observation_continuation'
ALTERNATE_OBSERVATION = 'alternate_actor_observation'


def _observation_navigation(token, *, compact):
    if compact:
        return {OBSERVATION_CONTINUATION: token}
    return {'original_actor_observation_navigation': {
        'continuation': token,
        'qualification': 'Navigation only. Use query_experience with this continuation for the original observation.',
    }}


def observation_navigation_fits(packet, budget_bytes, *, compact=False):
    """Check whether a bounded observation pointer can accompany this readout."""
    placeholder = _observation_navigation('0' * 32, compact=compact)
    return size({**packet, **placeholder}) <= budget_bytes


def index_archive(store, run, records):
    """Index the quoted words in the transaction that registers the sealed episode."""
    store.db.execute('''CREATE TABLE IF NOT EXISTS actor_observation_search(
        run TEXT NOT NULL REFERENCES episode_records(run),
        receipt TEXT NOT NULL REFERENCES evidence(id),
        attempt TEXT NOT NULL,
        wording TEXT NOT NULL,
        PRIMARY KEY(receipt, attempt)
    )''')
    store.db.execute('CREATE INDEX IF NOT EXISTS actor_observation_search_run ON actor_observation_search(run)')
    store.db.executemany(
        'INSERT INTO actor_observation_search(run,receipt,attempt,wording) VALUES(?,?,?,?)',
        ((run, receipt, note['native_attempt'], '\n'.join(note['words'].values()))
         for receipt, record in records.items() for note in record['actor_words']),
    )


def _eligible_sources(session, frontier, source_episode, contract):
    task = session.context['task']
    expected = {key: session.dependencies.get(key) for key in STATIC_KEYS}
    if (contract is None or not all(expected[key] for key in ('body', 'cameras', 'execution', 'planner'))
            or getattr(session, 'contract_amendments', ())):
        return []
    return [
        row['run'] for row in session.store.db.execute(
            '''SELECT episode.run, episode.summary, chain.sequence
               FROM episode_records AS episode JOIN evidence AS chain ON chain.id=episode.chain_ref
               WHERE episode.task=? AND episode.run!=? AND (? IS NULL OR episode.run=?)''',
            (task, session.episode, source_episode, source_episode),
        ) if row['sequence'] <= frontier.get(row['run'], -1)
        and _matching_summary(json.loads(row['summary']), contract, expected)
    ]


def _matching_summary(summary, contract, expected):
    pins = summary.get('entry_configuration', {})
    return (summary.get('contract_id') == contract and summary.get('contract_amendments') == []
            and all(pins.get(key) == signature for key, signature in expected.items()))


def _candidates(session, frontier, source_episode, terms, contract):
    db = session.store.db
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='actor_observation_search'").fetchone():
        return {}
    runs = _eligible_sources(session, frontier, source_episode, contract)
    out = {}
    for start in range(0, len(runs), 400):
        scope = runs[start:start + 400]
        selectors = ','.join('?' for _ in scope)
        rows = db.execute(
            f'''SELECT run, receipt, attempt, wording
                FROM actor_observation_search WHERE run IN ({selectors})
                ORDER BY run, receipt, attempt''', scope,
        )
        out.update({(row['run'], row['receipt'], row['attempt']): row['wording']
                    for row in rows if sufficient_overlap(terms, row['wording'])})
    return out


def _original_offer(session, frontier, run, receipt, attempt):
    record = read_archived(
        session.store, frontier, receipt, native_attempt=attempt,
        include_continuation=getattr(session, 'actor_continuations', False),
    )
    if 'actor_words' not in record:
        return None, record
    note, = record['actor_words']
    return {
        'source_episode': run, 'receipt': receipt, 'executed_controls': record['executed_controls'],
        'execution': record['execution'], 'observation': note['observation'], 'original_attempt': attempt,
        'words': note['words'],
        'qualification': 'The original actor’s wording at this linked historical observation. '
                         'Check the current evidence before reuse.',
    }, record


def _deferred_response(session, offered, question):
    return {
        'question': question, 'level': 'episode', 'status': 'observation_found', 'records': [],
        'original_actor_observation': offered, 'read_handle': session.episode + ':e' + '9' * 20,
    }


def read_deferred_observation(session, selection, *, frontier, reader_owner, question, budget_bytes):
    """Recheck a deferred original observation in the same policy reader's scope."""
    owner = 'policy:' + session.episode
    if selection['owner'] != owner or reader_owner != owner or not session.retrieve_actor_observations:
        raise ValueError('Original observation continuation belongs to its policy reader')
    offered = selection['observation']
    run = offered['source_episode']
    contract = current_contract(session)
    if selection['contract'] != contract or run not in _eligible_sources(session, frontier, run, contract):
        raise ValueError('Original observation continuation is outside the current source scope')
    reopened, _ = _original_offer(session, frontier, run, offered['receipt'], offered['original_attempt'])
    if reopened != offered:
        raise ValueError('Original observation was not available at this source frontier')
    answer = _deferred_response(session, reopened, question)
    if size(answer) > budget_bytes:
        raise ValueError('Read budget cannot fit the complete original observation')
    answer.pop('read_handle')
    return answer


def _with_alternate(session, frontier, packet, candidate, budget_bytes):
    note, archive = _original_offer(session, frontier, *candidate)
    if note is None:
        return packet
    alternate = {'original_actor_observation': note}
    if 'checked_continuation' in archive:
        alternate['checked_continuation'] = archive['checked_continuation']
    proposed = {**packet, ALTERNATE_OBSERVATION: alternate}
    return proposed if size(proposed) <= budget_bytes else packet


def add_original_observation(session, packet, question, *, budget_bytes, frontier,
                             source_episode=None, compact_navigation=False, include_alternate=False):
    """Offer original notes within the answer's existing space and source scope."""
    terms = content_terms(question)
    if not terms:
        return packet
    contract = current_contract(session)
    documents = _candidates(session, frontier, source_episode, terms, contract)
    if not documents:
        return packet
    audit = {'source_scope': source_episode, 'eligible_notes': len(documents)}
    try:
        if len(documents) == 1:
            ordered = list(documents)
        else:
            ordered, _ = session.get_retrieval_index().rank(
                question, documents, schema='public-actor-observation-words-v1',
                limit=-1 if include_alternate else 1,
            )
    except EmbeddingError:
        session.trace.event('actor_observation_offer', {**audit, 'status': 'encoder_unavailable'})
        return packet
    if not ordered:
        return packet
    run, receipt, attempt = ordered[0]
    offered, original = _original_offer(session, frontier, run, receipt, attempt)
    if offered is None:
        session.trace.event('actor_observation_offer', {**audit, 'status': 'source_unavailable',
                            'source_episode': run, 'receipt': receipt, 'original_attempt': attempt})
        return packet
    proposed = {**packet, 'original_actor_observation': offered}
    if 'prior_planner_feedback' in original:
        enriched = {**offered, 'prior_planner_feedback': original['prior_planner_feedback']}
        with_feedback = {**packet, 'original_actor_observation': enriched}
        if size(with_feedback) <= budget_bytes:
            proposed = with_feedback
    if 'checked_continuation' in original:
        with_continuation = {**proposed, 'checked_continuation': original['checked_continuation']}
        if size(with_continuation) <= budget_bytes:
            proposed = with_continuation
    fits = size(proposed) <= budget_bytes
    answer, status = (proposed, 'packed') if fits else (packet, 'response_full')
    if fits and include_alternate:
        candidate = next((key for key in ordered[1:] if key[1] != receipt), None)
        if candidate is not None:
            answer = _with_alternate(session, frontier, proposed, candidate, budget_bytes)
    if not fits and (source_episode is not None or compact_navigation):
        standalone = _deferred_response(session, offered, 'Continue selected immutable record')
        if size(standalone) <= budget_bytes and observation_navigation_fits(
                packet, budget_bytes, compact=compact_navigation):
            owner = 'policy:' + session.episode
            selection = {'view': DEFERRED_OBSERVATION, 'owner': owner, 'contract': contract,
                         'observation': offered}
            token = _continuation(session, selection, owner=owner)
            answer = {**packet, **_observation_navigation(token, compact=compact_navigation)}
            status = 'deferred'
    session.trace.event('actor_observation_offer', {
        **audit, 'status': status, 'source_episode': run,
        'receipt': receipt, 'original_attempt': attempt,
        'base_bytes': size(packet), 'extended_bytes': size(proposed), 'budget_bytes': budget_bytes,
        **({'continuation_rows': len(answer['checked_continuation']['motions'])}
           if 'checked_continuation' in answer else {}),
            **({'alternate_receipt': answer[ALTERNATE_OBSERVATION]['original_actor_observation']['receipt']}
               if ALTERNATE_OBSERVATION in answer else {}),
    })
    return answer
