"""Validate the evidence and persist conditional case revisions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .encoding import encoded
from ..qualification import ROLES


def normalize_patch(store, patch: dict) -> dict:
    """Explicit action witnesses are sources, including their real starting observation."""
    patch = dict(patch)
    sources = patch['evidence']
    if not isinstance(sources, list) or not all(isinstance(s, str) for s in sources):
        raise ValueError('evidence_must_be_string_ids')
    pair = (patch.get('receipt_id'), patch.get('post_observation_id'))
    if any(s is not None for s in pair):
        if not all(isinstance(s, str) and s for s in pair):
            raise ValueError('explicit_receipt_requires_post_observation')
        receipt = store.db.execute(
            "SELECT payload FROM evidence WHERE id=? AND kind='receipt'", (pair[0],)
        ).fetchone()
        if receipt is None:
            raise ValueError('explicit_receipt_not_found')
        before = json.loads(receipt[0]).get('before_observation')
        if not isinstance(before, str):
            raise ValueError('explicit_receipt_requires_before_observation')
        sources = [*sources, before, *pair]
    if patch.get('pending_event_id'):
        pending = store.db.execute(
            'SELECT capsule FROM pending_events WHERE event_id=?', (patch.get('pending_event_id'),)
        ).fetchone()
        if pending is not None:
            sources = [*sources, *json.loads(pending[0])['evidence']]
    patch['evidence'] = sorted(set(sources))
    return patch


def submit_case(
    store,
    patch: dict,
    *,
    allowed_sources: set[str],
    cutoff: dict[str, int],
    dependencies: dict[str, str],
    episode: str,
    visible_revisions: dict[str, int] | None = None,
) -> dict:
    """Accept an auditable provisional claim, never certify VLM text as measurement."""
    try:
        patch = store.normalize_patch(patch)
        role = patch['reading_role']
        if role not in ROLES:
            raise ValueError('unknown_reading_role')
        kind = patch["kind"]
        if kind not in {"body", "external"}:
            raise ValueError("unknown_kind")
        physical_effect = kind == 'external' and role == 'interaction'
        if kind == 'external' and role not in {'interaction', 'scene_observation'}:
            raise ValueError('external_requires_interaction_reading_role')
        epistemic = patch.get("epistemic", "visually_inferred")
        if epistemic not in {"visually_inferred", "telemetry_inferred", "hypothesis"}:
            raise ValueError("model_claim_is_not_a_host_measurement")
        if epistemic == 'telemetry_inferred' and not (
            kind == 'body'
            and role == 'intrinsic_candidate'
            and patch.get('observed_entity') == 'robot_part'
            and patch.get('observable') in ('configuration', 'relative_geometry')
            and patch.get('reference_frame') == 'world'
        ):
            raise ValueError(
                'telemetry_inferred_only_source_time_world_body_configuration_or_geometry'
            )
        relation = patch.get("relation_type") if physical_effect else None
        if physical_effect and relation != "observed_interaction":
            raise ValueError("external_requires_observed_interaction")
        pending = None
        capsule = None
        if physical_effect and patch.get("pending_event_id"):
            if epistemic != "visually_inferred":
                raise ValueError("transition_requires_observed_event_not_hypothesis")
            pending = store.db.execute(
                "SELECT * FROM pending_events WHERE event_id=?", (patch.get("pending_event_id"),)
            ).fetchone()
            if pending is None:
                raise ValueError(
                    "transition_requires_host_pending_event: pending_event_id="
                    + str(patch.get('pending_event_id'))
                    + "; use an exact registered host pending-event ID, not an observation or receipt ID. "
                    "For a historical receipt-backed interaction, omit this optional field and retain "
                    "relation_type=observed_interaction with its before/receipt/post evidence; all evidence checks still apply."
                )
            capsule = json.loads(pending["capsule"])
            if patch.get("op", "new") not in {"new", "revise"}:
                raise ValueError("transition_is_an_event_not_statistical_support_or_counterexample")
            if pending["status"] == "resolved" and patch.get("op", "new") == "new":
                raise ValueError("event_already_resolved_not_a_second_experience")
        if not isinstance(patch["text"], str):
            raise ValueError("claim_text_must_be_string")
        text = patch["text"].strip()
        if patch.get("observed_entity", "unknown") not in {
            "robot_part",
            "tool_part",
            "scene_object",
            "unknown",
        }:
            raise ValueError("unknown_observed_entity")
        if patch.get("observable", "unknown") not in {
            "configuration",
            "relative_geometry",
            "pixel_position",
            "visibility",
            "local_response",
            "interaction_effect",
            "unknown",
        }:
            raise ValueError("unknown_observable")
        if not text or len(text) > 1800:
            raise ValueError(
                'text: ' + str(len(text)) + ' Unicode characters; required1..1800 characters'
            )
        conditions = patch.get("conditions", {})
        from ..information import text_available

        if not text_available(encoded({'text': text, 'conditions': conditions})):
            raise ValueError(
                'experience_requires_observable_physical_information_not_simulator_counters_or_outcomes'
            )
        if not isinstance(conditions, dict) or any(
            not isinstance(v, (str, bool, int, float)) for v in conditions.values()
        ):
            raise ValueError("conditions_must_be_scalar_fields")
        if not isinstance(patch["evidence"], list) or not all(
            isinstance(s, str) for s in patch["evidence"]
        ):
            raise ValueError("evidence_must_be_string_ids")
        sources = sorted(set(patch["evidence"]))
        if capsule is not None:
            sources = sorted(set(sources) | set(capsule["evidence"]))
        patch['evidence'] = sources
        if not sources or not set(sources) <= allowed_sources:
            decision = store._decision(patch, False, "source_not_exposed_to_policy", None)
            decision["invalid_sources"] = sorted(set(sources) - allowed_sources)
            return decision
        evidence = []
        for source in sources:
            row = store.db.execute("SELECT * FROM evidence WHERE id=?", (source,)).fetchone()
            if row is None or row["run"] not in cutoff or row["sequence"] > cutoff[row["run"]]:
                raise ValueError("source_outside_visible_lineage_or_cutoff")
            from ..contracts import INTERPRETATION_KINDS

            if row['kind'] in INTERPRETATION_KINDS:
                raise ValueError('episode_candidate_is_not_physical_case_evidence')
            if hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("source_modified")
            evidence.append(row)
        if epistemic == 'telemetry_inferred':
            observations = [
                json.loads(e['payload']) for e in evidence if e['kind'] == 'observation'
            ]
            if not observations or any(
                not o.get('canonical_state', {}).get('coordinate_contract', {}).get('id')
                or not o['canonical_state'].get('arms')
                for o in observations
            ):
                raise ValueError('telemetry_inferred_requires_recorded_EEF_coordinate_contract')
            if len({o['canonical_state']['coordinate_contract']['id'] for o in observations}) != 1:
                raise ValueError('telemetry_inferred_sources_mix_coordinate_contracts')
        witnessed = []
        for receipt in [r for r in evidence if r["kind"] == "receipt"]:
            data = json.loads(receipt["payload"])
            for observation in [r for r in evidence if r["kind"] == "observation"]:
                observed = json.loads(observation["payload"])
                if (
                    data.get("executed_actions", 0) > 0
                    and data.get("execution") != "outcome_unknown"
                    and data.get("unknown_command") is None
                    and observed.get("after_receipt") == receipt["id"]
                    and observation["run"] == receipt["run"]
                    and observation["sequence"] > receipt["sequence"]
                ):
                    annotation = store.db.execute(
                        "SELECT pins FROM observation_dependencies WHERE observation_id=?",
                        (observation["id"],),
                    ).fetchone()
                    if annotation is not None:
                        witnessed.append(
                            {
                                **data,
                                "receipt_id": receipt["id"],
                                "post_observation_id": observation["id"],
                                "post_dependencies": json.loads(annotation["pins"]),
                            }
                        )
        if (
            epistemic == 'telemetry_inferred'
            and any(e['kind'] == 'receipt' for e in evidence)
            and not (patch.get('receipt_id') and patch.get('post_observation_id'))
        ):
            raise ValueError('telemetry_motion_requires_explicit_before_receipt_post_pair')
        explicit = (
            (capsule["receipt_id"], capsule["post_observation_id"])
            if capsule
            else (patch.get("receipt_id"), patch.get("post_observation_id"))
        )
        if any(explicit):
            witnessed = [
                w for w in witnessed if (w['receipt_id'], w['post_observation_id']) == explicit
            ]
            if len(witnessed) != 1:
                raise ValueError('explicit_pair_requires_known_executed_action_and_matching_post')
            w = witnessed[0]
            before = next(
                (
                    r
                    for r in evidence
                    if r['id'] == w.get('before_observation') and r['kind'] == 'observation'
                ),
                None,
            )
            receipt_row = next(r for r in evidence if r['id'] == w['receipt_id'])
            if (
                before is None
                or before['run'] != receipt_row['run']
                or before['sequence'] >= receipt_row['sequence']
                or w.get('execution') not in {'complete', 'partial'}
            ):
                raise ValueError('explicit_pair_requires_true_before_and_known_execution')
        if physical_effect and epistemic != "hypothesis":
            if any(explicit):
                witnessed = [
                    w for w in witnessed if (w["receipt_id"], w["post_observation_id"]) == explicit
                ]
            if len(witnessed) != 1:
                raise ValueError("effect_requires_one_explicit_or_unique_interaction_pair")
        if physical_effect and epistemic != "hypothesis" and not witnessed:
            raise ValueError("no_bound_executed_action_and_post_observation")
        module = patch.get("module", "interaction")
        frame = patch.get("reference_frame", "image")
        depends_on = patch.get("depends_on", [])
        if not isinstance(depends_on, list) or not all(isinstance(key, str) for key in depends_on):
            raise ValueError("depends_on_must_be_string_keys")
        # Physical applicability is compared at read time, not a global hard gate.
        dependency_keys = set(depends_on)
        if kind == 'body':
            dependency_keys.add('body')
        if physical_effect and witnessed:
            # Derive participating/changed arms from actual execution, not model omissions.
            w = witnessed[0]
            arms = set(w.get("plan", {}).get("trace", {}).get("arms", {}))
            arms.update(
                k.split(":", 1)[1]
                for k, v in w.get("dependencies", {}).items()
                if k.startswith("attachment:") and v != w["post_dependencies"].get(k)
            )
            dependency_keys.update(f"attachment:{arm}" for arm in arms)
            if 'execution' in w.get('dependencies', {}):
                dependency_keys.add('execution')
        if frame == "image":
            dependency_keys.add("cameras")
        elif frame not in {"world", "tool_local", "grasp"}:
            raise ValueError("unknown_reference_frame")
        # Tool-local is a reference convention, not a task-derived identity.
        if any(e['kind'] == 'surface_inspection' for e in evidence):
            dependency_keys.update(('depth', 'cameras'))
        if frame == "grasp" or module == "attachment":
            arm = conditions.get("arm")
            if arm not in {"left", "right"}:
                raise ValueError("attachment_requires_arm")
            dependency_keys.add(f"attachment:{arm}")
        if not dependency_keys <= dependencies.keys():
            raise ValueError("unknown_dependency")
        witness = (
            witnessed[0] if physical_effect and epistemic != "hypothesis" and witnessed else None
        )
        source_dependencies = witness.get("dependencies", {}) if witness else dependencies
        if witness is None and any(e['run'] != episode for e in evidence):
            # Historical hypotheses have no execution witness. Their source
            # configuration still cannot be replaced by the current robot.
            snapshots = [json.loads(e['payload']).get('dependencies') for e in evidence]
            snapshots = [pins for pins in snapshots if isinstance(pins, dict)]
            if not snapshots or any(not dependency_keys <= pins.keys() for pins in snapshots):
                raise ValueError('historical_case_requires_source_dependency_snapshot')
            if any(
                any(pins[key] != snapshots[0][key] for key in dependency_keys) for pins in snapshots
            ):
                raise ValueError('historical_case_requires_consistent_source_dependencies')
            source_dependencies = snapshots[0]
        if kind == "body" or role == "scene_observation":
            planning_sources = [
                json.loads(e['payload'])
                for e in evidence
                if e['kind'] in ('planning_result', 'path_validation', 'planning_feedback')
            ]
            if planning_sources:
                dependency_keys.add('planner')
            if any(e['kind'] == 'planning_feedback' for e in evidence):
                # Costs use the execution contract's resampling, step limits and frequency.
                dependency_keys.add('execution')
            source_states = [
                json.loads(e["payload"]).get("dependencies", {})
                for e in evidence
                if e["kind"] == "observation"
            ]
            if not source_states or any(not dependency_keys <= s.keys() for s in source_states):
                raise ValueError("body_requires_source_observation_dependency_versions")
            if any(
                any(s[k] != source_states[0][k] for k in dependency_keys) for s in source_states
            ):
                raise ValueError("body_sources_mix_dependency_versions")
            if any(
                any(p['dependencies'].get(k) != source_states[0][k] for k in dependency_keys)
                or p['before_observation_id'] not in sources
                for p in planning_sources
            ):
                raise ValueError(
                    'planning_source_requires_matching_before_observation_and_versions'
                )
            source_dependencies = source_states[0]
        offset_sources = [
            json.loads(e['payload']) for e in evidence if e['kind'] == 'grasp_offset_measurement'
        ]
        for measurement in offset_sources:
            oid = measurement['observation_id']
            observed = next(
                (
                    json.loads(e['payload'])
                    for e in evidence
                    if e['kind'] == 'observation' and e['id'] == oid
                ),
                None,
            )
            if (
                observed is None
                or observed.get('images', {}).get(measurement['camera'], {}).get('sha256')
                != measurement['source_rgb_sha256']
            ):
                raise ValueError('grasp_offset_requires_its_exact_observation_and_RGB_source')
            depth_sha = measurement.get('source_depth_sha256')
            if (
                depth_sha is not None
                and observed.get('depth_snapshots', {}).get(measurement['camera'], {}).get('sha256')
                != depth_sha
            ):
                raise ValueError('grasp_offset_depth_requires_its_exact_aligned_source')
            pins = measurement['dependencies']
            if not {'body', 'cameras'} <= pins.keys() or any(
                value is None
                or value != observed['dependencies'].get(key)
                or value != source_dependencies.get(key)
                for key, value in pins.items()
            ):
                raise ValueError('grasp_offset_requires_matching_geometry_versions')
            if (
                kind == 'external'
                and witness
                and oid not in {witness['before_observation'], witness['post_observation_id']}
            ):
                raise ValueError('grasp_offset_requires_a_selected_interaction_endpoint')
            dependency_keys.update(pins)
        surface_sources = [
            (e['id'], json.loads(e['payload']))
            for e in evidence
            if e['kind'] == 'surface_inspection'
        ]
        for measurement_id, measurement in surface_sources:
            observation_sources = [
                json.loads(e['payload'])
                for e in evidence
                if e['kind'] == 'observation' and e['id'] == measurement['before_observation_id']
            ]
            if len(observation_sources) != 1:
                raise ValueError('surface_source_requires_its_exact_observation')
            observed_pins = observation_sources[0]['dependencies']
            if any(
                measurement['dependencies'].get(k) is None
                or measurement['dependencies'].get(k) != observed_pins.get(k)
                or measurement['dependencies'].get(k) != source_dependencies.get(k)
                for k in ('body', 'cameras', 'depth')
            ):
                raise ValueError('surface_source_requires_matching_geometry_and_depth_versions')
            if (
                kind == 'external'
                and witness
                and measurement['before_observation_id']
                not in {witness['before_observation'], witness['post_observation_id']}
            ):
                raise ValueError(
                    'surface_effect_requires_selected_interaction_endpoint: '
                    + json.dumps(
                        {
                            'measurement_id': measurement_id,
                            'measurement_observation': measurement['before_observation_id'],
                            'selected_receipt': witness['receipt_id'],
                            'allowed_observations': [
                                witness['before_observation'],
                                witness['post_observation_id'],
                            ],
                        }
                    )
                    + '; select the actually corresponding read interaction, or split distinct stages into separate cases. '
                    'Do not change IDs merely to pass validation; endpoint agreement does not certify the full narrative.'
                )
        if not dependency_keys <= source_dependencies.keys():
            raise ValueError("missing_execution_dependency_snapshot")
        pins = {key: source_dependencies[key] for key in sorted(dependency_keys)}
        claim_id = patch.get("claim_id")
        op = patch.get("op", "new")
        transitions = [
            key
            for key in pins
            if key.startswith("attachment:")
            and witness
            and pins[key] != witness["post_dependencies"].get(key)
        ]
        if op in {"support", "counterexample"} and transitions:
            raise ValueError("transition_cannot_support_or_refute_stable_relation")
        if op == "counterexample" and epistemic == "hypothesis":
            raise ValueError("a_hypothesis_is_not_an_observed_counterexample")
        previous = None
        if claim_id:
            if op == "new":
                previous = store._latest(claim_id)
            else:
                read_revision = patch.get("claim_revision")
                if visible_revisions is None or visible_revisions.get(claim_id) != read_revision:
                    raise ValueError("update_requires_actually_read_claim_revision")
                previous = store.db.execute(
                    "SELECT * FROM claims WHERE id=? AND revision=?", (claim_id, read_revision)
                ).fetchone()
                latest = store._latest(claim_id)
                if previous is not None and latest["revision"] != read_revision:
                    raise ValueError("stale_claim_revision")
        if op not in {"new", "support", "revise", "counterexample"}:
            raise ValueError("unknown_update_op")
        if op != "new" and previous is None:
            raise ValueError("missing_claim_to_update")
        if op == "new" and previous is not None:
            raise ValueError("existing_claim_requires_explicit_update")
        if previous is not None:
            if (
                op != 'revise'
                and store.db.execute(
                    'SELECT 1 FROM claim_reviews WHERE revision=?', (previous['revision'],)
                ).fetchone()
            ):
                raise ValueError('suspended_claim_requires_explicit_revision')
            if previous["kind"] != kind:
                raise ValueError("cannot_change_claim_kind")
            previous_reading = store.db.execute(
                'SELECT role,reference_frame FROM claim_reading WHERE revision=?',
                (previous['revision'],),
            ).fetchone()
            if op in {'support', 'counterexample'} and (
                previous_reading['role'] != role or previous_reading['reference_frame'] != frame
            ):
                raise ValueError('changed_reading_role_or_frame_requires_revision')
            if (
                kind == "external"
                and (previous_reading["role"] == "interaction") != physical_effect
            ):
                raise ValueError("changed_static_or_interaction_semantics_requires_new_case")
            if physical_effect:
                previous_interaction = store.db.execute(
                    "SELECT * FROM interaction_evidence WHERE revision=?", (previous["revision"],)
                ).fetchone()
                if (
                    previous_interaction is None
                    or previous_interaction["relation_type"] != relation
                ):
                    raise ValueError("cannot_change_external_relation_type")
                if physical_effect and patch.get("pending_event_id"):
                    old_capsule = json.loads(previous_interaction["capsule"])
                    if old_capsule["attachment_event_id"] != pending["event_id"]:
                        raise ValueError("cannot_change_transition_event_identity")
                    if pending["status"] != "resolved":
                        raise ValueError("event_first_publication_requires_new")
            if pending is not None and pending["resolved_revision"] is not None:
                recorded = store.db.execute(
                    "SELECT id FROM claims WHERE revision=?", (pending["resolved_revision"],)
                ).fetchone()
                if recorded["id"] != previous["id"]:
                    raise ValueError("transition_revision_must_revise_same_event_claim")
            if (
                op in {"support", "counterexample"}
                and json.loads(previous["conditions"]) != conditions
            ):
                raise ValueError("different_conditions_require_a_new_cell")
            if op in {"support", "counterexample"} and json.loads(previous["dependencies"]) != pins:
                raise ValueError("changed_dependency_is_not_comparable_evidence")
            if op == "support":
                if json.loads(previous["dependencies"]) != pins:
                    raise ValueError("changed_dependency_is_not_same_support")
                old_sources = store.evidence_ids(previous["revision"])
                if set(sources) <= set(old_sources):
                    return store._decision(patch, False, "duplicate_evidence", previous["revision"])
                sources = sorted(set(sources) - set(old_sources))
                text = previous["text"]
            elif op == "counterexample":
                sources = sorted(set(sources) - set(store.evidence_ids(previous["revision"])))
                text = previous["text"] + "\nCounterexample: " + text
        if not claim_id:
            claim_id = (
                "k"
                + hashlib.sha256(encoded([kind, module, text, conditions]).encode()).hexdigest()[
                    :16
                ]
            )
            if store._latest(claim_id):
                return store._decision(patch, False, "duplicate_claim_use_support", None)
        status = (
            "contested"
            if op == "counterexample"
            or (previous is not None and previous["status"] == "contested")
            else "provisional"
        )
        scope = episode if module == "attachment" else None
        with store.transaction():
            cur = store.db.execute(
                "INSERT INTO claims(id,kind,module,text,conditions,dependencies,epistemic,status,scope) VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    claim_id,
                    kind,
                    module,
                    text,
                    encoded(conditions),
                    encoded(pins),
                    epistemic,
                    status,
                    scope,
                ),
            )
            revision = cur.lastrowid
            store.db.executemany(
                "INSERT INTO claim_evidence VALUES(?,?)", [(revision, source) for source in sources]
            )
            store.db.execute('INSERT INTO claim_reading VALUES(?,?,?)', (revision, role, frame))
            store._search_revision = None
            store.db.execute(
                "INSERT INTO claim_grounding VALUES(?,?,?,?)",
                (
                    revision,
                    patch.get("observed_entity", "unknown"),
                    patch.get("observable", "unknown"),
                    episode,
                ),
            )
            if physical_effect:
                interaction = (
                    capsule
                    if capsule is not None
                    else {
                        "witness": witness,
                        "execution_dependencies": source_dependencies,
                        "before_observation_id": witness.get("before_observation")
                        if witness
                        else None,
                        "receipt_id": witness.get("receipt_id") if witness else None,
                        "post_observation_id": witness.get("post_observation_id")
                        if witness
                        else None,
                        "changed_attachment_keys": transitions,
                        "qualification": "Observed interval, attachment declarations are not contact or causal proof",
                    }
                )
                store.db.execute(
                    "INSERT INTO interaction_evidence VALUES(?,?,?)",
                    (revision, relation, encoded(interaction)),
                )
            if pending is not None:
                store.db.execute(
                    "UPDATE pending_events SET status='resolved',resolved_revision=? WHERE event_id=?",
                    (revision, pending["event_id"]),
                )
            store.db.execute(
                "INSERT INTO decisions(patch,accepted,reason,revision) VALUES(?,1,?,?)",
                (encoded(patch), "published_provisional_not_certified", revision),
            )
        return dict(
            accepted=True,
            reason="published_provisional_not_certified",
            claim_id=claim_id,
            revision=revision,
            status=status,
        )
    except (KeyError, TypeError, ValueError) as error:
        return store._decision(patch, False, str(error), None)
