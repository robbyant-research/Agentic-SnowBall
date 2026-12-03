"""Bind a receipt-backed original actor archive to its frozen source library."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

from ..contracts import STATIC_KEYS, amendment_cards, current_contract
from ..information import model_view, text_available
from .archive_scope import ReceiptReplayScope, frozen_document, load_receiving_scope


def public_record(store, ref, kind, source, frontier=None):
    row = store.db.execute(
        'SELECT run,kind,sha256,path,sequence,payload FROM evidence WHERE id=?', (ref['id'],),
    ).fetchone()
    if (row is None or row['run'] != source or row['kind'] != kind or row['sha256'] != ref['sha256']
            or frontier is not None and row['sequence'] > frontier.get(source, -1)):
        raise ValueError('Witness registration differs from its allowed source')
    raw = Path(row['path']).read_bytes()
    if sha256(raw).hexdigest() != row['sha256']:
        raise ValueError('Witness file differs from the registered bytes')
    event = json.loads(raw)
    payload = json.loads(row['payload'])
    if (event['id'] != ref['id'] or event['kind'] != kind or event['visibility'] != 'policy'
            or event['sequence'] != row['sequence'] or event['payload'] != payload):
        raise ValueError('Witness is outside the registered public record')
    return payload


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r'[a-f0-9]{64}', value) is not None


def _validate_index(data, seed_sha256):
    contract = data['contract']
    pins, stages, members, sources = (data[key] for key in ('static_pins', 'stages', 'members', 'unamended_sources'))
    if (data['prepared_seed_sha256'] != seed_sha256 or not _sha(seed_sha256) or not _sha(contract)
            or not isinstance(data['task'], str) or not data['task'] or data['approved_answers'] != []
            or set(pins) not in (STATIC_KEYS, STATIC_KEYS - {'depth'}) or not all(_sha(pin) for pin in pins.values())
            or not stages or not members or 'compatibility_certificate' in data):
        raise ValueError('Original actor archive requires its exact public contract, scope and prepared library')
    if set(sources) != {stage['source'] for stage in stages.values()}:
        raise ValueError('Every original actor source requires registered public task authority')
    for source in sources.values():
        if (source.get('public_task_contract') != contract or not source.get('native_session_id')
                or not source.get('current_attempt') or not source.get('source_task_specification')):
            raise ValueError('The source public task authority is incomplete')
    for key, member in members.items():
        refs = member['physical_witness']
        public_material = [member[name] for name in ('actor_observations', 'surface_reads')]
        if (member['source'] not in sources or member['public_task_contract'] != contract
                or set(refs) != {'before', 'receipt', 'after'} or refs['receipt']['id'] != key
                or member['execution'] not in ('complete', 'partial')
                or type(member['executed_actions']) is not int or member['executed_actions'] < 1
                or not isinstance(member['actor_question'], str) or not text_available(member['actor_question'])
                or not all(isinstance(value, list) for value in public_material)
                or model_view(public_material) != public_material or not text_available(public_material)
                or any(not ref['id'].startswith(member['source'] + ':e') or not _sha(ref['sha256'])
                       for ref in refs.values())):
            raise ValueError('The original actor member lacks an exact executed public receipt')
    related = set()
    for key, stage in stages.items():
        entries = stage['members']
        if (stage['id'] != key or stage['historical_task_contract'] != contract or not entries
                or len(set(entries)) != len(entries)
                or stage['first_receipt'] != entries[0] or stage['last_receipt'] != entries[-1]
                or any(member not in members or members[member]['source'] != stage['source'] for member in entries)
                or not text_available(stage['authored_statement'])):
            raise ValueError('The stage does not match its registered original actor receipts')
        related.update(entries)
    if related != set(members):
        raise ValueError('The original actor archive has unbound members')
    excluded = data.get('query_excluded_stage_ids', [])
    if (not isinstance(excluded, list) or len(set(excluded)) != len(excluded)
            or any(key not in stages for key in excluded)):
        raise ValueError('Query exclusions must name distinct enrolled stages')


@dataclass(frozen=True)
class SourceArchive:
    index: dict
    index_sha256: str
    observations: str
    case_stages: str
    receiving_scope: ReceiptReplayScope | None = None

    def scope_provenance(self):
        if self.receiving_scope is None:
            return {}
        return {'historical_read_scope': self.receiving_scope.provenance}

    def current_scope(self, session):
        bank = self.index
        pins = bank['static_pins']
        if self.receiving_scope is not None:
            pins = {**pins, 'execution': self.receiving_scope.receiving_execution}
        if (session.context['task'] != bank['task'] or current_contract(session) != bank['contract']
                or any(session.dependencies.get(key) != value for key, value in pins.items())
                or session.perception.depth != ('depth' in pins)
                or amendment_cards(session) or session.store.db.execute(
                    "SELECT 1 FROM evidence WHERE run=? "
                    "AND kind IN ('task_clarification_request','task_contract_amendment') LIMIT 1",
                    (session.episode,),
                ).fetchone() is not None):
            raise ValueError('Archive access requires the registered unamended public task and physical scope')
        return self.index['contract']

    def prepare(self, session):
        """Open the same resident prefix with the published memory tables empty."""
        self.current_scope(session)
        manager = session.manager
        if (manager.prepared or manager.version != 0 or manager.publication is not None
                or manager.previous_result is not None or manager.client.budget is None
                or manager.client.budget.view()['used'] != 0):
            raise ValueError('Archive preparation requires a fresh zero-call manager')
        for table in ('claims', 'reusable_knowledge', 'decision_questions', 'publication_groups'):
            if session.store.db.execute(f'SELECT 1 FROM {table} LIMIT 1').fetchone():
                raise ValueError('An organized memory library requires ordinary preparation')
        registered = {row[0] for row in session.store.db.execute('SELECT run FROM episode_records')}
        if registered != set(self.index['unamended_sources']):
            raise ValueError('The prepared library differs from its enrolled source archive')
        prefix = manager.prefix_view()
        if (prefix['version'] != 0 or prefix.get('knowledge') or prefix.get('decision_question')
                or prefix.get('operator_clarifications', {}).get('statements')):
            raise ValueError('Unexpected published content in the original actor archive')
        session.trace.event('source_archive_resident_initialized', {
            'index_sha256': self.index_sha256,
            'archive_source_count': len(registered),
            'task_contract_ref': session.task_specification['id'],
            'manager_native_invocations': 0, 'publication': None, 'material_version': 0,
            **self.scope_provenance(),
        })
        manager.prepared = True


def load_source_archive(root, settings, seed_sha256, *, process_score=None):
    if settings is None:
        return None
    if not isinstance(settings, dict) or set(settings) - {
            'index', 'sha256', 'observations', 'case_stages', 'receiving_replays'}:
        raise ValueError('Source archive settings must specify an index and digest')
    root = Path(root).resolve()
    data, digest = frozen_document(root, settings.get('index'), settings.get('sha256'), 'Source archive index')
    observations, case_stages = settings.get('observations', 'chronological'), settings.get('case_stages', 'full')
    if observations not in ('chronological', 'directory') or case_stages not in ('full', 'pointer', 'off'):
        raise ValueError('Unrecognized original actor archive views')
    _validate_index(data, seed_sha256)
    scope = load_receiving_scope(root, settings.get('receiving_replays'), data, process_score=process_score)
    return SourceArchive(data, digest, observations, case_stages, scope)
