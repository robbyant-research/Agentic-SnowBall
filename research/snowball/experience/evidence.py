"""Record actor observations, geometry, and attachment evidence in the working session."""
from __future__ import annotations

import json
from typing import Any

from ..context import surface_readout
from ..trace import plain


def record_evidence(session, kind: str, payload: dict) -> dict:
    session.perception.check_payload(kind, payload)
    if kind == 'known_config':
        payload = {
            **payload,
            'dependencies': dict(session.dependencies),
            'perception_profile': session.perception.name,
        }
        if session.perception.relative_depth_order:
            payload['relative_depth_model'] = session.perception.relative_depth_identity()
        if session.screen_direction_camera is not None:
            payload['screen_direction_camera'] = session.screen_direction_camera
    reference = session.trace.event(kind, payload)
    session.store.register(reference, plain(payload))
    session.allowed.add(reference["id"])
    session.cutoff[session.trace.root.name] = reference["sequence"]
    if kind in (
        'surface_inspection',
        'grasp_offset_measurement',
        'rgb_inspection',
        'attachment_change',
        'attachment_observation',
    ):
        session._automatic_observations[kind] = reference["id"]
    if kind == "observation":
        if session.current_observation is None and payload.get('instruction'):
            session.task_instruction = payload['instruction']
        session.previous_observation = session.current_observation
        session.current_observation = {**reference, "data": plain(payload)}
        from ..body_index import index_observation

        with session.store.db:
            index_observation(session.store, reference['id'])
    elif kind == "receipt":
        session.last_receipt = {**reference, "data": plain(payload)}
        if (
            payload.get('executed_actions', 0) <= 0
            and session._auto_pending
            and session._auto_pending.get('wait_for_motion')
        ):
            session._auto_pending = None
    elif kind == 'compiled_plan_return':
        if (
            session._auto_pending
            and session._auto_pending.get('wait_for_motion')
            and session._auto_pending.get('previous_receipt')
            == (session.last_receipt['id'] if session.last_receipt else None)
        ):
            session._auto_pending = None
    elif kind == "known_config":
        session.body_prior = {**reference, "data": plain(payload)}
    elif kind == 'path_validation':
        session.last_path_validation = {**reference, 'data': plain(payload)}
    elif kind == 'planning_result':
        session.last_planning_result = {**reference, 'data': plain(payload)}
    return reference


def record_plan(
    session, arm: str, target_pose: Any, planned: dict, policy_call_index: int, *, start=None
) -> dict:
    from XPolicyLab.policy.GPT_6_Astra_Direct_EEF import pose

    if session.current_observation is None:
        raise ValueError('Planning evidence requires the actual source observation')
    # Preserve the received path before BasePolicy converts/prepends/resamples.
    # The observed start below is not an internal solver-input dump.
    import numpy as np
    import os, hashlib

    position = planned.get('position')
    artifact = None
    if position is not None:
        raw = np.array(position, copy=True, order='K')
        path = session.trace.root / 'planner' / f"reply_{session.trace.sequence+1:06d}_{arm}.npy"
        path.parent.mkdir(exist_ok=True)
        with path.open('xb') as stream:
            np.save(stream, raw, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        artifact = {
            'path': str(path),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'dtype': str(raw.dtype),
            'shape': list(raw.shape),
            'units': 'radian',
            'column_order': 'Unmodified columns from this arm planner reply',
        }
    reference = session.evidence(
        'planning_result',
        {
            'before_observation_id': session.current_observation['id'],
            'policy_call_index': policy_call_index,
            'arm': arm,
            'resolved_grasp_target': pose.pose_to_values(target_pose),
            'flange_target_xyz_m_quat_wxyz': plain(target_pose),
            'start_joint_angles_rad': start['joint_angles_rad']
            if start is not None
            else session.current_observation['data']['state'][f'{arm}_arm_joint_state'],
            **(
                {'start_kind': start['kind'], 'start_source': start['source']}
                if start is not None
                else {}
            ),
            'dependencies': dict(session.dependencies),
            'status': str(planned.get('status', 'unspecified')),
            'path_returned': planned.get('position') is not None,
            'received_planner_position': artifact,
            'planner_reply_qualification': 'Wrapper-received planner return before float32 conversion, start prepend and resampling; not executed actions. '
            + (
                'start_joint_angles_rad is the explicit '
                + start['kind']
                + ' planning input, not a future observation. '
                if start is not None
                else 'start_joint_angles_rad is from the capture, not an internal solver-input dump. '
            )
            + 'No branch normalization applied.',
            'reason': 'unspecified_by_existing_planner',
            'executed_actions': 0,
            'interpretation': 'Computational planning result under these settings; failure does not prove '
            'physical impossibility, and success does not prove actual tracking.',
        },
    )
    return reference


def inspect_surface(session, arguments: dict, observation: Any) -> str:
    if not session.perception.depth:
        return 'NEEDS_WORK: RGB-only observation contract; depth queries are unavailable. No action executed.'
    from ..surface import inspect_surface

    if set(arguments) - {
        'observation_id',
        'samples',
        'acting_arm',
        'attachment_updates',
        'correspondences',
        'fit_local_planes',
    }:
        return 'NEEDS_WORK: inspect_surface accepts only current measurement fields; use query_experience for history. No action executed.'
    if (
        session.current_observation is None
        or arguments.get('observation_id') != session.current_observation['id']
        or observation.extra.get('evidence_id') != session.current_observation['id']
    ):
        return 'NEEDS_WORK: surface queries require the exact current observation ID; no action executed.'
    try:
        result = inspect_surface(
            session.current_observation['data'],
            arguments['samples'],
            fit_local_planes=arguments.get('fit_local_planes', False),
        )
        if arguments.get('correspondences'):
            from ..geometry_relations import planar_correspondence

            result['planar_alignment'] = planar_correspondence(
                result['samples'], arguments['correspondences']
            )
    except (KeyError, TypeError, ValueError) as error:
        return f'NEEDS_WORK: invalid surface query ({type(error).__name__}); no action executed.'
    ref = session.evidence(
        'surface_inspection',
        {
            **result,
            'before_observation_id': session.current_observation['id'],
            'dependencies': dict(session.dependencies),
        },
    )
    output = {'evidence_id': ref['id'], **surface_readout(result, arguments.get('acting_arm'))}
    return json.dumps(output)


def consume_observation(session, arguments: dict, observation: Any) -> None:
    """Updates concern past observed actions even if the next plan is refused."""
    session.last_decisions = []
    attachments = arguments.get("attachment_updates", [])
    if not isinstance(attachments, list):
        session.last_decisions.append(
            {
                "accepted": False,
                "update_type": "attachment",
                "reason": "attachment_updates_must_be_list",
            }
        )
        attachments = []
    for index, change in enumerate(attachments):
        if isinstance(change, dict) and 'evidence' not in change and session.current_observation:
            change = {**change, 'evidence': [session.current_observation['id']]}
        if (
            not isinstance(change, dict)
            or not isinstance(change.get("evidence"), list)
            or not all(isinstance(s, str) for s in change["evidence"])
            or not all(
                isinstance(change.get(k, "unknown"), str)
                for k in ("arm", "tool", "state", "grip_region")
            )
        ):
            session.last_decisions.append(
                {
                    "accepted": False,
                    "update_type": "attachment",
                    "index": index,
                    "reason": "malformed_attachment_update",
                }
            )
            continue
        sources = set(change["evidence"])
        valid = (
            session.current_observation is not None
            and session.current_observation["id"] in sources
            and sources <= session.allowed
            and change.get("arm") in session.attachment
            and change.get("state") in {"visually_supported", "unknown", "released", "slipped"}
        )
        if not valid:
            session.last_decisions.append(
                {
                    "accepted": False,
                    "update_type": "attachment",
                    "index": index,
                    "reason": "attachment_requires_current_visual_source",
                }
            )
            continue
        arm = change["arm"]
        state = {k: change.get(k, "unknown") for k in ("tool", "state", "grip_region")}
        old = session.attachment[arm]
        lost = {"slipped", "released"}
        loss_event = state["state"] in lost and old["state"] not in lost
        regained = state["state"] == "visually_supported" and old["state"] in lost
        physical = (
            loss_event
            or regained
            or state["tool"] != old["tool"]
            or change.get("binding_event") in {"regrasp", "contact_region_changed"}
        )
        if physical and session.store.attachment_event_at(session.current_observation["id"], arm):
            session.last_decisions.append(
                {
                    "accepted": False,
                    "update_type": "attachment",
                    "index": index,
                    "reason": "duplicate_physical_interpretation_of_same_observation",
                }
            )
            continue
        if state != old or physical or state["state"] == "visually_supported":
            payload = {
                "arm": arm,
                "old": session.attachment[arm],
                "new": state,
                "epistemic": "visually_inferred",
                "rigidity": "unknown",
                "evidence": sorted(sources),
                "observation_id": session.current_observation["id"],
                "binding_changed": physical,
                "binding_event": change.get("binding_event", "not_declared"),
            }
            ref = session.trace.event(
                "attachment_change" if physical else "attachment_observation", payload
            )
            session._automatic_observations[ref['kind']] = ref['id']
            if physical:
                session.dependencies[f"attachment:{arm}"] = ref["id"]
            session.attachment[arm] = state
            capsule = None
            if (
                physical
                and loss_event
                and state["state"] == "slipped"
                and session.last_receipt is not None
            ):
                receipt = session.last_receipt["data"]
                post = session.current_observation
                if post["data"].get("after_receipt") == session.last_receipt["id"]:
                    before_id = receipt["before_observation"]
                    before = session.store.evidence_payload(before_id)
                    view_names = {"cam_head", f"cam_{arm}_wrist"}
                    images = []
                    for oid, data in [(before_id, before), (post["id"], post["data"])]:
                        images += [
                            {
                                "observation_id": oid,
                                "camera": name,
                                "policy_step": data.get("policy_step"),
                                **image,
                            }
                            for name, image in data.get("images", {}).items()
                            if name in view_names
                        ]
                    capsule = {
                        "before_observation_id": before_id,
                        "receipt_id": session.last_receipt["id"],
                        "post_observation_id": post["id"],
                        "attachment_event_id": ref["id"],
                        "arm": arm,
                        "before_attachment": old,
                        "after_attachment": state,
                        "execution_dependencies": receipt["dependencies"],
                        "post_dependencies": dict(session.dependencies),
                        "execution": receipt,
                        "before_state": before.get("state", {}),
                        "post_state": post["data"].get("state", {}),
                        "before_finger_joints_m": before.get("measured_finger_joints_m", {}),
                        "post_finger_joints_m": post["data"].get("measured_finger_joints_m", {}),
                        "evidence_images": images,
                        "evidence": [before_id, session.last_receipt["id"], post["id"], ref["id"]],
                        "qualification": "visually_inferred_state_transition_after_execution_not_single_step_causality",
                    }
            session.store.publish_attachment(
                ref,
                payload,
                observation_id=session.current_observation["id"],
                dependencies=session.dependencies,
                capsule=capsule,
            )
            session.allowed.add(ref["id"])
            session.cutoff[session.episode] = ref["sequence"]
        session.last_decisions.append(
            {
                "accepted": True,
                "update_type": "attachment",
                "index": index,
                "reason": "current_visual_inference_not_rigidity_measurement",
                "arm": arm,
            }
        )
    if session.last_decisions:
        session.trace.event(
            "memory_update",
            {"decisions": session.last_decisions, "knowledge_revision": session.store.revision},
        )
    if 'memory_context' in arguments:
        declared = arguments['memory_context']
        valid = (
            isinstance(declared, dict)
            and len(declared) <= 24
            and all(
                isinstance(k, str)
                and isinstance(v, str)
                and len(k) <= 80
                and len(v) <= 300
                and k not in {'task', 'phase', 'episode'}
                for k, v in declared.items()
            )
        )
        if valid:
            # Replace, rather than silently carrying old contact conditions forward.
            session.context = {
                k: v for k, v in session.context.items() if k in {'task', 'phase'}
            } | declared
        session.last_decisions.append(
            {
                'accepted': valid,
                'update_type': 'memory_context',
                'reason': 'current_model_declaration_not_physical_verification'
                if valid
                else 'invalid_physical_context',
            }
        )
    if isinstance(arguments.get("phase"), str):
        session.context["phase"] = arguments["phase"][:120]
    if "predict" in arguments:
        session.trace.event(
            "prediction",
            {
                "about": "next_action_not_observed",
                "prediction": arguments["predict"],
                "targets": arguments.get("targets"),
                "observation": session.current_observation["id"],
            },
        )


def invalidate_opened_grips(session, action: dict, receipt_id: str) -> None:
    if session.current_observation is None:
        return
    from ..execution import opened_grip_invalidations

    changes = opened_grip_invalidations(
        action,
        receipt_id,
        before=session.current_observation['data'],
        attachment=session.attachment,
    )
    session.dependencies.update(changes)
    for arm in session.attachment:
        if f'attachment:{arm}' in changes:
            session.attachment[arm] = {
                'tool': 'unknown',
                'state': 'unknown',
                'reason': 'opening_command_executed;release_not_visually_confirmed',
            }
