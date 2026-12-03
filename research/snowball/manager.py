"""Question-scoped memory transactions; no raw-interval or working-packet injection."""
from __future__ import annotations
import json
import sqlite3
import uuid

from . import decision_learning, library, readout
from .experience.reading import read_experience
from .management import (
    evidence,
    materials,
    publication,
    publication_graph,
    publication_groups,
    tool_execution,
    trajectory,
)
from .management import request as request_input
from .management.protocol import (
    MANAGER_INSTRUCTIONS,
    MODE_INSTRUCTIONS,
    manager_tools,
    with_evidence_image_limit,
)
from .terminal_prompts import TERMINAL_LEARN_INSTRUCTIONS, TERMINAL_PAGED_LEARN_INSTRUCTIONS

_EXPERIENCE_DEFAULT_BUDGET = read_experience.__kwdefaults__["budget_bytes"]
SelectionRejected = publication.SelectionRejected
_local_publication_graph = publication_graph._local_publication_graph


class MemoryManager:
    def __init__(self, session, client):
        self.session, self.client = session, client
        library.initialize(session.store)
        self.version = 0
        self.prepared = False
        self.default_ids = []
        self.default_versions = {}
        self.publication = None
        self.history_ids = []
        self.history_versions = {}
        self.read_knowledge_versions = {}
        self.previous_result = None
        self.ended_learn = False
        self.decision_question = None
        self.decision_attempts = {}
        self._navigation_cache = None
        self.retrieval_owner = 'manager:' + uuid.uuid4().hex

    def remember_completed_result(self, publication, completion):
        """Retain one completed interpretation, never a source/read permission."""
        pub = publication['payload']
        done = completion['payload']
        result = done.get('result', {})
        if (
            publication.get('kind') != 'manager_group_publication'
            or pub.get('status') != 'PASS'
            or pub.get('issues')
            or pub.get('complete', True) is not True
            or completion.get('kind') != 'manager_tool_result'
            or done.get('tool') != 'publish_materials'
            or result.get('status') != 'PASS'
            or result.get('issues')
            or result.get('complete', True) is not True
            or result.get('publication') != publication['id']
            or result.get('version') != pub.get('version')
            or completion['sequence'] <= publication['sequence']
            or completion['id'].rsplit(':', 1)[0] != publication['id'].rsplit(':', 1)[0]
        ):
            return False
        answer = pub['answer']
        question = pub['question']
        if (
            not isinstance(answer, str)
            or len(answer.encode()) > 1800
            or not isinstance(question, str)
        ):
            raise ValueError('Invalid completed management interpretation')
        title = question.encode()[:240].decode('utf-8', errors='ignore')
        record = {
            'logical_episode': self.session.episode,
            'perception_profile': self.session.perception.name,
            'publication': publication['id'],
            'completion': completion['id'],
            'purpose': pub['purpose'],
            'question_title': title,
            'question_truncated': title != question,
            'answer': answer,
            'request_read_view': {
                'case_revision': pub['case_revision_at_request'],
                'knowledge_revision': pub['knowledge_revision_at_request'],
            },
            'publication_material_scope': pub['delivery_manifest']['render_scope'],
            'qualification': 'Previous completed manager interpretation, not current physical facts or source/write permission. '
            'A search finding covers its returned material, not proof of library-wide absence. '
            'Read-view revisions do not cover later writes in that transaction; see the publication for those. '
            'Current revisions are a comparison, not proof that state or applicability is unchanged. Recheck when consequential.',
        }
        # One full <=1800-byte answer plus a bounded question label and fixed metadata.
        # No growing transcript, truncation of the answer, or negative-search cache.
        if readout.size(record) + 128 > 16384:
            raise ValueError('Completed management interpretation exceeds its bounded record')
        self.previous_result = record
        return True

    def _available(self, source):
        return evidence.available(self, source)

    def _record(self, source, *, body='none', delivered_ids=()):
        return evidence.read_record(self, source, body=body, delivered_ids=delivered_ids)

    def _interval_bounds(self, run, after, through):
        return trajectory.interval_bounds(self, run, after, through)

    def _interval_record(self, run, row, end):
        return trajectory.interval_record(self, run, row, end)

    def _intervals(self, run, after=0, *, limit=6, recent=False, unprocessed=True, through=None):
        return trajectory.read_intervals(
            self, run, after, limit=limit, recent=recent, unprocessed=unprocessed, through=through
        )

    def _catalog(self, run, after=0, *, through=None, unprocessed=True):
        return trajectory.read_catalog(self, run, after, through=through, unprocessed=unprocessed)

    def _search(self, args):
        # An explicitly selected pair is already bounded; avoid a model round
        # trip solely because two complete K statements exceed the search cap.
        # Keep caller budgets, continuations, detail/case reads and discovery intact.
        ids = args.get('ids')
        if (
            'budget_bytes' not in args
            and args.get('level', 'knowledge') == 'knowledge'
            and args.get('view') == 'statement'
            and args.get('mode', 'search') == 'search'
            and 'continuation' not in args
            and 'case_refs' not in args
            and isinstance(ids, list)
            and len(ids) == 2
            and all(isinstance(i, str) and i for i in ids)
            and len(set(ids)) == 2
        ):
            args = {**args, 'budget_bytes': 8192}
        if self.purpose == 'prepare':
            self._prepare_layout_output_budget = args.get(
                'budget_bytes', _EXPERIENCE_DEFAULT_BUDGET
            )
            if args.get('conditions'):
                self._retire_prepare_layouts('query_conditions_override')
        answer, items = read_experience(
            self.session,
            **args,
            frontier=self.frontier,
            revision=self.revision,
            knowledge_revision=self.knowledge_revision,
            version_snapshot={
                'cases': getattr(self, 'own_cases', {}),
                'knowledge': getattr(self, 'own_knowledge', {}),
            },
            reader_owner=self.retrieval_owner,
        )
        if self.purpose == 'prepare':
            filtered = []
            for record in answer['records']:
                refs = record.get('drill_down', {}).get('evidence', [])
                if any(source.startswith(self.session.episode + ':') for source in refs):
                    continue
                filtered.append(record)
            answer['records'] = filtered
        return answer

    def _validate_knowledge_projection(self, text):
        return evidence.validate_knowledge_projection(self, text)

    def _segments(self, args):
        return trajectory.read_segments(self, args)

    def _episode_index(self):
        return trajectory.read_episode_index(self)

    def _process_timeline(self, run, after, through):
        return trajectory.read_process_timeline(self, run, after, through)

    def _admit(self, result):
        return evidence.admit_read(self, result)

    def _evidence_identity(self, source):
        return evidence.evidence_identity(self, source)

    def _evidence_media(self, records, body, cameras):
        """Validate all requested media before selection; this grants no permission."""
        return evidence.evidence_media(self, records, body, cameras)

    def _evidence_deliver(self, result, selected, media):
        """Only the selected response can update image/contract/telemetry reads."""
        return evidence.deliver_evidence(self, result, selected, media)

    def _evidence_page(self, token, *, first=False, media=None, contracts=None):
        return evidence.read_evidence_page(
            self, token, first=first, media=media, contracts=contracts
        )

    def _evidence(self, args):
        max_images = getattr(self.client, 'evidence_max_images', 6)
        return evidence.read_evidence(self, args, max_images=max_images)

    def _case_batch(self, targets):
        return evidence.read_target_cases(self, targets, read_experience=read_experience)

    def _resolve_ref(
        self,
        ref,
        locals_,
        previous_refs,
        visible_cases,
        visible_knowledge,
        *,
        related_statement_versions=None,
    ):
        return publication.resolve_reference(
            self,
            ref,
            locals_,
            previous_refs,
            visible_cases,
            visible_knowledge,
            related_statement_versions=related_statement_versions,
        )

    def _publish(self, args, *, select_defaults=True, emit=True, group_digest=None):
        return publication.publish(
            self, args, select_defaults=select_defaults, emit=emit, group_digest=group_digest
        )

    def _publish_groups(self, args):
        """Each explicit group is atomic; unrelated accepted groups survive a rejection."""
        return publication_groups.publish_groups(self, args)

    def _begin_request(self, question, purpose):
        """Open one native transaction and reset its read and publication state."""
        if self.session.stop_requested():
            raise RuntimeError('Stopped before management request')
        if (
            purpose not in ('prepare', 'review', 'learn')
            or not isinstance(question, str)
            or not 0 < len(question) <= 1200
        ):
            raise ValueError('One bounded management question required')
        if purpose == 'prepare' and self.prepared:
            raise ValueError('Preparation already completed')
        self.question, self.purpose = question, purpose
        self.ended_learn = purpose == 'learn' and self.session.episode_ended
        self.frontier = self.session.source_frontier()
        self.request_dependencies = dict(self.session.dependencies)
        learn_decision = (
            self.ended_learn
            and getattr(self.session, 'decision_learning', False)
            and not getattr(self.session, 'decision_learning_archived', False)
        )
        self.revision = (
            self.session.frozen_revision
            if self.session.frozen_revision is not None
            else self.session.store.revision
        )
        self.observation_id = (
            self.session.current_observation['id'] if self.session.current_observation else None
        )
        self.session._read_continuations = {}
        self._read_continuations = {}
        self._evidence_page_context = {}
        self.allowed = set()
        self.read_pages = {}
        self.read_page_lengths = {}
        self.seen_images = set()
        self.seen_telemetry = set()
        self.sent_contracts = set()
        self.visible_revisions = {}
        self.visible_knowledge = {}
        self.selectable_knowledge = {}
        self.read_knowledge_versions = {}
        self._prepare_layout_cards = {}
        self._prepare_layout_context = None
        self._prepare_layout_signature = None
        self._prepare_layout_rev = 0
        self._prepare_layout_visible_rev = None
        self._prepare_layout_last_shown_rev = None
        self._prepare_layout_visible_version = None
        self._prepare_layout_unavailable_reason = None
        self._prepare_layout_disabled = None
        self.knowledge_revision = (
            self.session.frozen_knowledge_revision
            if self.session.frozen_knowledge_revision is not None
            else self.session.store.db.execute(
                'SELECT COALESCE(MAX(revision),0) FROM reusable_knowledge'
            ).fetchone()[0]
        )
        self.targets = {}
        self.group_commits = {}
        self.own_cases = {}
        self.own_knowledge = {}
        self.request_updates = []
        self.request_memory = []
        self.request_handles = {}
        self.request_decision_learning = []
        self.retrieval_owner = 'manager:' + uuid.uuid4().hex
        self.client.start_transaction()
        return learn_decision

    def run(self, question, purpose, *, targets=None, request_callback=None):
        """Answer one bounded question with the existing tool and publication loop."""
        learn_decision = self._begin_request(question, purpose)
        initial = request_input.initial_request(
            self, question, purpose, targets, learn_decision=learn_decision
        )
        request = self.session.trace.event('management_request', initial)
        self.request_id = request['id']
        if request_callback is not None:
            request_callback(request)
        # CLI restores the system contract on every native resume. Task authority
        # must survive compaction for the manager too, without a second copy in
        # the initial user payload. The immutable trace above retains the full request.
        resident_contract = {
            'task': self.session.task_instruction,
            'task_contract_ref': initial['task_contract_ref'],
            'perception_profile': self.session.perception.name,
            'operator_clarifications': initial['operator_clarifications'],
        }
        self.client.operator_contract = initial['operator_clarifications']
        request_materials = {k: v for k, v in initial.items() if k != 'operator_clarifications'}
        request_materials = self._prepare_layout_feedback(request_materials, 24576)
        evidence_max_images = getattr(self.client, 'evidence_max_images', 6)
        messages = [
            {
                'role': 'system',
                'content': with_evidence_image_limit(MANAGER_INSTRUCTIONS, evidence_max_images)
                + '\nMODE: '
                + MODE_INSTRUCTIONS[purpose]
                + '\nRESIDENT PUBLIC TASK CONTRACT:\n'
                + json.dumps(resident_contract, ensure_ascii=False),
            },
            {'role': 'user', 'content': json.dumps(request_materials, ensure_ascii=False)},
        ]
        if purpose == 'learn' and self.session.episode_ended:
            instructions = (
                TERMINAL_PAGED_LEARN_INSTRUCTIONS if 'interval_catalog_page' in request_materials
                else TERMINAL_LEARN_INSTRUCTIONS
            )
            messages.append({'role': 'user', 'content': instructions})
            if learn_decision:
                messages.append({'role': 'user', 'content': decision_learning.LEARN_INSTRUCTIONS})
        while True:
            if self.session.stop_requested():
                raise RuntimeError('Stopped before management inference')
            if self.client.budget is not None and self.client.budget.view()['remaining'] == 0:
                result = {
                    'status': 'NEEDS_WORK',
                    'reason': 'manager_call_allowance_exhausted',
                    'answer': 'Manager allowance exhausted; committed groups remain saved. Any pending issues are unresolved.',
                    'version': self.version,
                    'publication': self.publication,
                    'knowledge_updates': list(self.request_updates),
                    'memory_updates': list(self.request_memory),
                    'unresolved_targets': self.targets,
                    'preparation_completed': self.prepared,
                    'action_effect': 'none',
                }
                if self.request_decision_learning:
                    result['decision_learning'] = list(self.request_decision_learning)
                self.session.trace.event('management_allowance_exhausted', result)
                return result
            actor_observations = self.ended_learn and self.session.archive_actor_observations
            tools = manager_tools(
                learn_decision=learn_decision,
                actor_observations=actor_observations,
                separate_measurement_body=self.session.separate_measurement_body,
                native_tool_calls=getattr(self.client, 'native_tool_calls', False),
                evidence_max_images=evidence_max_images,
            )
            if self.client.budget is not None:
                remaining = self.client.budget.view()['remaining']
                if remaining == 1:
                    tools = [
                        tool for tool in tools if tool['function']['name'] == 'publish_materials'
                    ]
                    messages.append(
                        {
                            'role': 'user',
                            'content': 'One manager call remains in the episode allowance. Publish the supported answer now with complete=true; unresolved issues and no writes are valid.',
                        }
                    )
                elif remaining <= 4:
                    messages.append(
                        {
                            'role': 'user',
                            'content': f'{remaining} manager calls remain for this episode, including final publication. Use only consequential exact detail/page repairs or publish the supported answer; avoid new broad discovery and preserve a final publication call.',
                        }
                    )
            response = self.client.complete(messages, tools)
            message = response['choices'][0]['message']
            calls = message.get('tool_calls', [])
            if len(calls) != 1:
                raise ValueError('Manager must choose one host tool')
            call = calls[0]
            name = call['function']['name']
            args = {}
            messages.append(message)
            parts = []
            done = False
            try:
                args = json.loads(call['function']['arguments'])
                if not isinstance(args, dict):
                    raise ValueError('Manager tool arguments must be a JSON object')
                result, parts, done = tool_execution.execute(
                    self, name, args, actor_observations=actor_observations
                )
            except (KeyError, TypeError, ValueError, sqlite3.IntegrityError) as error:
                result = {'status': 'NEEDS_WORK', 'reason': str(error)}
            tool_payload = {
                'request': request['id'],
                'native_call_id': call['id'],
                'processing_episode': self.session.episode,
                'consolidation_source_episode': (
                    initial.get('previous_episode_to_consolidate') or {}
                ).get('source_episode'),
                'tool': name,
                'arguments': args,
                'result': result,
            }
            completion = self.session.trace.event('manager_tool_result', tool_payload)
            if done:
                source = result['publication']
                if source.rsplit(':', 1)[0] != self.session.trace.root.name:
                    raise ValueError('Completed publication belongs to another trace')
                publication = json.loads(
                    (
                        self.session.trace.root / 'events' / (source.rsplit(':', 1)[1] + '.json')
                    ).read_text()
                )
                if publication['id'] != source:
                    raise ValueError('Completed publication identity mismatch')
                if not self.remember_completed_result(
                    publication, {**completion, 'payload': tool_payload}
                ):
                    raise ValueError(
                        'Completed management publication lacks its matching PASS result'
                    )
                return result
            tool_message = {
                'role': 'tool',
                'tool_call_id': call['id'],
                'content': json.dumps(result, ensure_ascii=False),
            }
            messages.append(tool_message)
            if parts:
                messages.append(
                    {
                        'role': 'user',
                        'content': [
                            {'type': 'text', 'text': 'Explicit historical RGB evidence.'},
                            *parts,
                        ],
                    }
                )
            self._admit(result)
            if self.purpose == 'prepare':
                if (
                    result.get('memory_updates')
                    or result.get('knowledge_updates')
                    or result.get('case_dispositions')
                ):
                    self._retire_prepare_layouts('publication_changed_scope')
                # Use the search's real effective budget, including the existing two-ID exception.
                if name == 'search_experience':
                    enriched = self._prepare_layout_feedback(
                        result, self._prepare_layout_output_budget
                    )
                    tool_message['content'] = json.dumps(enriched, ensure_ascii=False)

    def _retire_prepare_layouts(self, reason):
        return materials.retire_preparation_layouts(self, reason)

    def _prepare_layout_consider(self, record, *, complete=False):
        """Cache only already-admitted statements; navigation can only withdraw a row."""
        return materials.consider_preparation_layout(self, record, complete=complete)

    def _prepare_layout_feedback(self, result, budget):
        """Pure packing predictions within the existing source-result budget; no store reads."""
        return materials.add_preparation_feedback(self, result, budget)

    def _prefix_sources(self):
        return materials.prefix_sources(self)

    def material_scope(self):
        return materials.material_scope(self)

    def _render_materials(self):
        return materials.render_materials(self)

    def prefix_view(self):
        return self._render_materials()[0]

    def material_delivery(self):
        return materials.material_delivery(self)

    def _selection_forecast(self, defaults, history, *, material_version=None):
        return materials.forecast_selection(
            self, defaults, history, material_version=material_version
        )

    def _prefix_packet(self, knowledge, episodes, navigation, history=(), *, material_version=None):
        return materials.prefix_packet(
            self, knowledge, episodes, navigation, history, material_version=material_version
        )

    def view(self):
        return {
            'version': self.version,
            'active_knowledge_ids': self.default_ids,
            'history_refs': [
                {'id': i, 'revision': self.history_versions[i]} for i in self.history_ids
            ],
            'publication': self.publication,
        }
