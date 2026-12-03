"""Connect existing policy turns to body state, readouts and transactional updates."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from .experience import actor_delivery, actor_protocol, evidence as actor_evidence
from .experience.reading import read_experience
from .memory import MemoryStore
from .trace import RunTrace


class MemorySession:
    def __init__(
        self,
        trace: RunTrace,
        store: MemoryStore,
        *,
        task: str,
        dependencies: dict[str, str],
        frozen_revision: int | None = None,
        perception_profile: str = 'rgbd_calibrated',
        retrieval_index=None,
        decision_learning: bool = False,
        relative_depth_estimator=None,
        archive_actor_observations: bool = False,
        retrieve_actor_observations: bool = False,
        actor_continuations: bool = False,
        case_alternate_observation: bool = False,
        screen_direction_camera: str | None = None,
        terminal_catalog_page: bool = False,
        terminal_body_return: bool = False,
        empty_library_preparation: bool = False,
        exact_next_knowledge: bool = False,
        separate_measurement_body: bool = False,
        source_archive=None,
        witness_timing=None,
    ):
        self.trace, self.store = trace, store
        self.episode = trace.root.name
        self.context: dict[str, Any] = {"task": task}
        self.dependencies = dict(dependencies)
        from .perception import select, validate_screen_direction_camera

        self.perception = select(perception_profile)
        self.screen_direction_camera = validate_screen_direction_camera(self.perception, screen_direction_camera)
        self.screen_motion_tracks = {}
        if self.perception.relative_depth_order != (relative_depth_estimator is not None):
            raise ValueError('The relative-depth estimator must match the frozen perception profile')
        self.relative_depth_estimator = relative_depth_estimator
        self.archive_actor_observations = archive_actor_observations
        self.retrieve_actor_observations = retrieve_actor_observations
        self.actor_continuations = actor_continuations
        self.case_alternate_observation = case_alternate_observation
        self.terminal_catalog_page = terminal_catalog_page
        self.terminal_body_return = terminal_body_return
        self.empty_library_preparation = empty_library_preparation
        self.exact_next_knowledge = exact_next_knowledge
        self.separate_measurement_body = separate_measurement_body
        self.source_archive = source_archive
        self.witness_timing = witness_timing
        self.archive_attempt = None
        self.retrieval_index = retrieval_index
        self.perception.check_memory(store)
        self.frozen_revision = frozen_revision
        from .library import initialize

        initialize(store)
        self.frozen_knowledge_revision = (
            store.db.execute('SELECT COALESCE(MAX(revision),0) FROM reusable_knowledge').fetchone()[
                0
            ]
            if frozen_revision is not None
            else None
        )
        self.budget = None
        self._auto_pending = None
        self._auto_packet = None
        self._auto_last = None
        self._auto_seen_anomalies = set()
        self._auto_serial = 0
        self._auto_planning_delivery = None
        self._auto_native_delivery = None
        self._auto_packet_scope = None
        self._auto_repeat = None
        self._auto_repeats_disabled = False
        self.automatic_repeat_sink = None
        self._automatic_observations = {}
        self.pause_after_preparation = False
        self.allowed: set[str] = set()
        self.cutoff: dict[str, int] = {}
        self.current_observation: dict | None = None
        self.last_receipt: dict | None = None
        self.attachment = {
            arm: {"tool": "unknown", "state": "unknown"} for arm in ("left", "right")
        }
        self.task_instruction = task
        self.manager = None
        self.task_specification = None
        self.last_decisions: list[dict] = []
        self.body_prior: dict | None = None
        self.last_path_validation: dict | None = None
        self.previous_observation: dict | None = None
        self.public_task_recipe = None
        self.resolved_task_amendment = None
        self.episode_ended = False
        self.contract_amendments = []
        self.decision_learning = decision_learning
        self.decision_question_input = None
        self.decision_question_delivered = None
        self.decision_question_navigation = None
        self.decision_question_decision = None
        if decision_learning:
            from .episodes import initialize as initialize_episodes
            from .decision_learning import initialize as initialize_questions

            initialize_episodes(store)
            initialize_questions(store)

    def get_retrieval_index(self):
        if self.retrieval_index is None:
            from .embeddings import VectorIndex

            self.retrieval_index = VectorIndex(
                self.trace.root / 'retrieval_index.sqlite',
                line_id=self.episode,
                profile=self.perception.name,
            )
        return self.retrieval_index

    def close_retrieval(self):
        if self.retrieval_index is not None:
            self.retrieval_index.close()
            self.retrieval_index = None

    def action_allowance_low(self) -> bool:
        return self.budget is not None and self.budget.view()['remaining'] == 0

    def stop_requested(self) -> bool:
        return (self.trace.root / 'STOP').exists()

    def evidence(self, kind: str, payload: dict) -> dict:
        return actor_evidence.record_evidence(self, kind, payload)

    def queue_next_experience(self, question, *, wait_for_motion):
        return actor_delivery.queue_next_experience(self, question, wait_for_motion=wait_for_motion)

    def _automatic_experience(self):
        """One next-decision answer, outside stable instructions; no model call."""
        return actor_delivery.automatic_experience(self, read_experience=read_experience)

    def note_automatic_delivery(self, *, policy_call_index, native_attempt_id, delivery=None):
        return actor_delivery.note_automatic_delivery(
            self,
            policy_call_index=policy_call_index,
            native_attempt_id=native_attempt_id,
            delivery=delivery,
        )

    def record_plan(
        self, arm: str, target_pose: Any, planned: dict, policy_call_index: int, *, start=None
    ) -> dict:
        return actor_evidence.record_plan(
            self, arm, target_pose, planned, policy_call_index, start=start
        )

    def inspect_surface(self, arguments: dict, observation: Any) -> str:
        return actor_evidence.inspect_surface(self, arguments, observation)

    def source_frontier(self) -> dict:
        return {
            row['run']: row['sequence']
            for row in self.store.db.execute(
                'SELECT run,MAX(sequence) sequence FROM evidence GROUP BY run'
            )
        }

    def attach_manager(self, client) -> None:
        from .manager import MemoryManager

        if self.manager is not None:
            raise ValueError('Manager already attached')
        self.manager = MemoryManager(self, client)

    def register_task_specification(self) -> None:
        """Bind the public goal and any previously authorized amendment."""
        from .contracts import amendment_cards, task_contract_id

        source = self.current_observation
        if source and source['data'].get('instruction'):
            self.task_instruction = source['data']['instruction']
        contract = task_contract_id(
            self.context['task'], self.task_instruction, self.public_task_recipe
        )
        self.task_specification = self.evidence(
            'task_specification',
            {
                'instruction': self.task_instruction,
                'public_recipe': self.public_task_recipe,
                'contract_id': contract,
                'source_observation_id': source['id'] if source else None,
            },
        )
        if self.resolved_task_amendment is not None:
            resolved = self.resolved_task_amendment
            if resolved['contract_id'] != contract:
                raise ValueError(
                    'Previously approved public clarification has a different task contract'
                )
            self.evidence(
                'task_contract_amendment',
                {
                    'request_id': 'previously_resolved_public_requirement',
                    'contract_id': contract,
                    'episode': self.episode,
                    'parent_contract': self.task_specification['id'],
                    'question': 'Previously resolved public instruction/recipe conflict for this experiment entry.',
                    'answer': resolved['answer'],
                    'provided_by': 'operator',
                    'reuse_scope': 'episode',
                    'authorization': resolved['user_delegation'],
                    'source_research': resolved['sources'],
                    'qualification': 'Existing operator-delegated public requirement, scoped to the same frozen entry. No runtime task outcome or object-state information.',
                },
            )
        self.contract_amendments = [c['id'] for c in amendment_cards(self)]

    def refresh_context(self, messages: list[dict], observation: Any) -> None:
        if self.manager is None:
            raise RuntimeError('Task preparation manager required')
        if self.witness_timing is not None and not self.action_allowance_low():
            self.witness_timing.before_request(messages, self.budget.view()['used'], self.last_receipt)
        if not self.manager.prepared:
            from .management.startup import prepare_empty_library

            self.register_task_specification()
            if self.source_archive is not None:
                self.source_archive.prepare(self)
            elif not (self.empty_library_preparation and prepare_empty_library(self)):
                self.manager.run(
                    'Select concise applicable reusable knowledge and query routes for the resident prefix. '
                    'Keep individual case details and current state out of that prefix. When a previous episode is provided, '
                    'you may inspect and consolidate a useful unprocessed physical response before selecting current materials. '
                    'Empty knowledge is valid.',
                    'prepare',
                )
            if not self.manager.prepared:
                raise RuntimeError(
                    'Task preparation ended without a committed publication; no primary request permitted'
                )
            if self.pause_after_preparation:
                (self.trace.root / 'PAUSE').write_text(
                    'Internal input review; no model or physics advance. Remove to continue same episode.\n'
                )
                self.trace.event(
                    'preparation_review_pause', {'knowledge': self.manager.prefix_view()}
                )
        prefix = self.manager.prefix_view()
        if not hasattr(self, '_actor_prefix_deliveries'):
            self._actor_prefix_deliveries = set()
        self._actor_prefix_deliveries.update(
            (r['id'], r['revision']) for r in prefix.get('knowledge', [])
        )
        signature = json.dumps(prefix, sort_keys=True)
        if not hasattr(self, '_prefix_signature'):
            first_rgb = next(
                (i for i, m in enumerate(messages) if isinstance(m.get('content'), list)),
                len(messages),
            )
            messages.insert(
                first_rgb,
                {
                    'role': 'user',
                    'content': '<SNOWBALL_PREPARATION>\n'
                    + json.dumps(prefix, ensure_ascii=False)
                    + '\n</SNOWBALL_PREPARATION>',
                },
            )
        elif signature != self._prefix_signature:
            messages.append(
                {
                    'role': 'user',
                    'content': 'KNOWLEDGE_REPLACEMENT version='
                    + str(prefix['version'])
                    + ' Previous default versions not in this set are no longer current; old history is not erased.',
                }
            )
        self._prefix_signature = signature
        payload = {
            'current_observation_id': self.current_observation['id'],
            'control_elapsed_s': self.current_observation['data'].get('control_elapsed_s'),
            'manager_call_budget': self._manager_call_budget(),
            'measured_finger_joints_m': self.current_observation['data'].get(
                'measured_finger_joints_m', {}
            ),
            'attachment_declarations': self.attachment,
            'qualification': 'Prior attachment interpretations need confirmation in current RGB.',
            'knowledge_version': self.manager.version,
        }
        payload.update(self._automatic_experience())
        if self.automatic_repeat_sink is not None:
            self.automatic_repeat_sink(self._auto_repeat)
        if self.last_receipt:
            data = self.last_receipt['data']
            payload['previous_execution'] = {
                'id': self.last_receipt['id'],
                **{
                    k: data.get(k)
                    for k in (
                        'execution',
                        'executed_actions',
                        'planned_actions',
                        'failure_type',
                        'stop_reason',
                        'tracking',
                        'selected_command_coverage',
                    )
                },
            }
        self.trace.event(
            'decision_materials',
            {
                **payload,
                'preparation_sha256': hashlib.sha256(
                    json.dumps(prefix, ensure_ascii=False).encode()
                ).hexdigest(),
                'material_scope': self.manager.material_scope(),
            },
        )
        for message in reversed(messages):
            parts = message.get('content')
            if (
                message.get('role') == 'user'
                and isinstance(parts, list)
                and any(p.get('type') == 'image_url' for p in parts)
            ):
                references = [
                    json.loads(p['text'].removeprefix('RGB_REFERENCE '))
                    for p in parts
                    if p.get('type') == 'text' and p.get('text', '').startswith('RGB_REFERENCE ')
                ]
                if not references or any(
                    r.get('observation_id') != self.current_observation['id']
                    or r.get('temporal_role') != 'new_observation'
                    for r in references
                ):
                    continue
                parts[0]['text'] = (
                    parts[0]['text'].split('\n<SNOWBALL_CONTEXT>', 1)[0]
                    + '\n<SNOWBALL_CONTEXT>\n'
                    + json.dumps(payload, ensure_ascii=False)
                    + '\n</SNOWBALL_CONTEXT>'
                )
                return
        raise ValueError('No RGB message for the exact current observation')

    def view_case_witness(self, arguments: dict) -> list:
        from .witness import read

        try:
            result, parts = read(self, arguments)
        except (KeyError, TypeError, ValueError, OSError) as error:
            result, parts = {
                'status': 'NEEDS_WORK',
                'reason': str(error),
                'executed_actions': 0,
            }, []
        # Keep the trace free of base64 and do not register raw/source write grants.
        self.trace.event('case_witness_delivery', {'arguments': arguments, 'result': result})
        return [{'type': 'text', 'text': json.dumps(result, ensure_ascii=False)}, *parts]

    def query_experience(self, arguments: dict) -> str:
        try:
            query = {k: v for k, v in arguments.items() if k != 'attachment_updates'}
            if (
                getattr(self, 'decision_learning', False)
                and query.get('level') == 'decision_question'
            ):
                from .decision_learning import actor_read

                return actor_read(self, query)
            if not query.get('continuation'):
                query = {'view': 'statement', **query}
            answer, _ = read_experience(self, **query, _actor_case_read=True)
            if self.source_archive is not None:
                from .experience.witness_access import augment_case_read

                answer = augment_case_read(self, query, answer, self.archive_attempt)
            if answer.get('records') and not arguments.get('continuation'):
                from .leads import add

                payload = {
                    'question': answer['question'],
                    'lookup_handle': answer.get('read_handle'),
                    'candidate_refs': [
                        {
                            **{k: r[k] for k in ('id', 'revision', 'view') if k in r},
                            'level': answer['level'],
                        }
                        for r in answer['records']
                    ],
                    'qualification': 'Candidates delivered; no adoption, action outcome or causal benefit established',
                }
                ref = self.evidence('lookup_lead', payload)
                with self.store.db:
                    add(self.store, ref, payload)
            return json.dumps(answer, ensure_ascii=False)
        except ValueError as error:
            return json.dumps({'status': 'NEEDS_WORK', 'reason': str(error), 'executed_actions': 0})

    def _manager_call_budget(self):
        budget = self.manager.client.budget if self.manager is not None else None
        if budget is None:
            return None
        view = budget.view()
        return {key: view[key] for key in ('limit', 'used', 'remaining')}

    def manage_memory(self, arguments: dict) -> str:
        if self.manager is None:
            raise RuntimeError('No configured manager')
        if self.witness_timing is not None and not self.episode_ended:
            return json.dumps({'status': 'terminal_only', 'executed_actions': 0,
                               'qualification': 'Management is scheduled for terminal review.'})
        if (
            arguments.get('purpose') not in ('review', 'learn')
            or not isinstance(arguments.get('question'), str)
            or not 0 < len(arguments['question']) <= 1200
        ):
            return (
                'NEEDS_WORK: provide one question and purpose review or learn; no manager called.'
            )
        conditions = arguments.get('conditions')
        if conditions is not None:
            self.consume({'memory_context': conditions}, None)
        if 'episode_outline' in arguments:
            from .episodes import seal

            try:
                seal(self, arguments['episode_outline'])
            except ValueError as error:
                return json.dumps(
                    {'status': 'NEEDS_WORK', 'reason': str(error), 'executed_actions': 0}
                )
        if self.episode_ended and arguments['purpose'] == 'learn':
            from .episodes import initialize

            initialize(self.store)
            row = self.store.db.execute(
                'SELECT outline_ref FROM episode_records WHERE run=?', (self.episode,)
            ).fetchone()
            if row and not row[0]:
                return json.dumps(
                    {
                        'status': 'NEEDS_WORK',
                        'reason': 'Before first terminal learning supply episode_outline explicitly ([] is valid); omission does not mean no useful process. No outcome delivered or manager called.',
                        'executed_actions': 0,
                    }
                )
        before = self._manager_call_budget()
        result = self.manager.run(arguments.get('question'), arguments.get('purpose'))
        after = self._manager_call_budget()
        # The complete publication stays in the audit. Policy receives the answer and
        # update handles; selected material is already in the resident preparation.
        answer = {
            key: result[key]
            for key in ('status', 'answer', 'publication', 'version', 'knowledge_updates')
        }
        answer['manager_call_usage'] = (
            None
            if before is None or after is None
            else {'native_calls_this_invocation': after['used'] - before['used'], **after}
        )
        return json.dumps(answer, ensure_ascii=False)

    def query_body_history(self, arguments: dict) -> str:
        from .body_index import query

        timing = self.witness_timing
        try:
            result = query(
                self.store,
                config=self.body_prior['data'] if self.body_prior else {},
                run=self.episode,
                frontier=self.source_frontier(),
                withheld_receipt=timing.withheld_receipt if timing is not None else None,
                **arguments,
            )
        except (TypeError, ValueError) as error:
            return json.dumps({'status': 'NEEDS_WORK', 'reason': str(error), 'executed_actions': 0})
        ref = self.trace.event('body_history_query', result)
        if timing is not None:
            timing.seen.update(row['receipt'] for row in result['records'])
        if result['records']:
            from .leads import add

            payload = {
                'question': 'Body endpoint lookup ' + json.dumps(arguments, ensure_ascii=False),
                'lookup_handle': ref['id'],
                'source_refs': [r['post'] for r in result['records']],
                'qualification': 'Numerical candidates delivered; not adopted, current reachability or retention proof',
            }
            lead = self.evidence('lookup_lead', payload)
            with self.store.db:
                add(self.store, lead, payload)
        return json.dumps(result, ensure_ascii=False)

    def read_body(self, arguments: dict) -> str:
        if not self.perception.calibrated_camera:
            return 'NEEDS_WORK: RGB-only observation contract; camera projections are unavailable. No action executed.'
        if arguments.get('observation_id') != self.current_observation['id']:
            return 'NEEDS_WORK: body geometry requires the current observation ID; no motion.'
        body = self.current_observation['data'].get('body_visual_reference', {})
        camera = arguments.get('camera')
        if not isinstance(camera, str) or camera not in body.get('views', {}):
            return 'NEEDS_WORK: select an available current camera.'
        result = {
            'observation_id': self.current_observation['id'],
            'camera': camera,
            'projection': body['views'][camera],
            'inner_face_windows_flange_m': body.get('inner_face_windows_flange_m'),
            'interpretation': body.get('interpretation'),
            'occlusion': 'unknown',
        }
        self.trace.event('body_query', result)
        return json.dumps(result, ensure_ascii=False)

    def consume(self, arguments: dict, observation: Any) -> None:
        """Updates concern past observed actions even if the next plan is refused."""
        return actor_evidence.consume_observation(self, arguments, observation)

    def invalidate_opened_grips(self, action: dict, receipt_id: str) -> None:
        return actor_evidence.invalidate_opened_grips(self, action, receipt_id)

    def instructions(self) -> str:
        return actor_protocol.instructions(depth=self.perception.depth)

    @staticmethod
    def tool_properties() -> dict:
        return actor_protocol.tool_properties()
