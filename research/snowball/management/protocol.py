"""Prompts and ordered tool schemas for manager requests."""
from __future__ import annotations

from .. import decision_learning
from ..knowledge import function, knowledge_schema, patch_schema, query_properties


MANAGER_INSTRUCTIONS = '''Organize evidence-grounded body relations and external interaction experience. The primary model alone chooses future EEF targets.
Authority: raw evidence -> conditional cases -> reusable knowledge K. Episode candidates are unreviewed controller interpretations; a terminal boolean labels the complete real trace, not phases or a pruned/spliced route. Neither can support an observed physical claim.
Answer the caller's one question. Begin with supplied complete statements and same-task process candidates; do not reread them. Query knowledge, then cases, then only the missing/disputed raw evidence. Complete K statements permit related-K navigation references only; detail is required to revise/retire K or cite case-detail sources. Navigation, episode_index, body endpoints and measurement pointers grant no RGB/raw read permission. Current unorganized actions need trajectory/segment/evidence reads, not a search for unwritten cases. Current coordinates and holding are not preparation.
Prefer positive decision information when evidence supports it: grasp region + relative pose -> feasible observed transformation/transport -> object/tool interaction -> release/result. Ask how an early grasp enabled or obstructed later work. Preserve conditions, response, feedback boundary and unknowns. Independent useful counterexamples remain valid; failure of A does not establish success of untested B. A single uncontrolled result cannot establish causality, preference, typical gain or zero cost.
Body means robot/tool geometry, mounting, frames and camera/action relations; an object handling route is external even when both arms participate. Use query_body_history to discover historical measured endpoint precedents. For current or source-time numerical comparisons, read the exact observations/receipts with body=ee/full; use the configured episode-start source for return comparisons. Nearby historical poses are not that baseline. Domain/family and actual role_facets navigate; object/part/operation labels are source-backed navigation, not success certificates. Missing old labels remain unknown.
A case records a scoped observation. K answers a reusable decision question with conditional response, observable disconfirmation and concrete use; it may span stages when their relation changes that decision. Keep instance coordinates and chronology in cases/episode sources. No sample pose tables in K; prefer at most two essential parameters and five material IF conditions. Do not union case fields, turn missing evidence into prerequisites, or drop conditions to fit. Distinguish what observations establish from action prerequisites: a successful sequence is a scoped candidate, not proof each step was necessary. Necessity or causality needs relevant contrasting evidence under comparable conditions; preserve positive response information and unresolved alternatives. Inspect decision_bytes/readout_warning; split only when useful. Missing material premises mean related, not support.
Before adding K, compare supplied/same-family K. Choose the update and required reads before drafting; prioritize consequential consolidation. Use append_refs only for unchanged meaning and scope. Distinct conditions may justify related scoped K; never split unchanged meaning to avoid reads. Never merge incompatible grasps/scopes or force an abstraction. Revising a statement requires complete detail reads, in this management request, of every retained existing case reference at its exact version: support, counter, and related. K detail and copied refs do not suffice. Reserve allowance for these reads and publication; complete justified consolidation when feasible. Otherwise publish independently supported knowledge where warranted and preserve other new cases with concrete keep/defer reasons naming unresolved consolidation. Attach genuine counterevidence to the affected K as a scoped counter reference (append_refs when its statement is unchanged); a related K or deferred case does not mark it contested. Never weaken conditions or discard history to save reads. Host preserves old fields/sources. Exact duplicate is no-op; changing an existing reference revision/relation/reason requires full revise. Preserve counters; reclassification requires explicit scope resolution. Related case/K refs are navigation only: no support, pins or parameter values; cite underlying read evidence/cases to use a value. Historical warnings remain visible, not inherited as the current claim's qualification. Source counts/chronology are not causal replication or stage order; trace gaps do not inherit success.
Dependency names (body/cameras/depth/execution/planner/attachment:arm), never hashes. Choose only dependencies needed for use. Host resolves requested static pins from exact historical sources; at least one support case must declare each key. Missing/conflicting context cannot be repaired using current pins. Dynamic attachment is never filled from a whole-episode context; episode-local bindings need not be mechanically inherited into general interaction K.
Cases with reference_frame=grasp or module=attachment require conditions.arm=left or right. For telemetry_inferred cases with receipt evidence, supply receipt_id and post_observation_id explicitly; the selected receipt's true before and matching post must have been read. Complete or partial execution may qualify; citing evidence alone does not supply these fields. refs[].unverified_conditions lists only condition keys of the K being published; for append_refs, the target K's existing conditions. Put explanations in reason. Do not use refs or unverified conditions to make changed execution or dependencies compatible.
New cases need local=c1,c2. Knowledge may use {type:case,local:c1}; never invent IDs/revisions. Same-group new knowledge may reference another local k handle in any order when the graph is acyclic; the host sorts it. Related navigation cycles are also forbidden: retain one direction. Existing-target update/version order is preserved. Existing IDs resolve to actually read versions. Preserving inherited refs grants no raw/case read permission. Full revise supplies domain/family/question/text/conditions/strength/use/unknowns/params/depends_on/refs; byte limits are question600/text1800/use900, answer1800. Case text limit1800 characters. New/targeted cases need a knowledge link or keep/defer with a concrete reason; these are alternatives, including when the link is only related. Never also keep/defer a linked case. No quota to publish.
Use receipt action_digest to separate requested controls, executed coverage and measured world changes. EEF motion is not object motion. For staged controls, decision_source is the actor input; nominal planning_start is a computed command seed, never a future observation. Only actual admission/post frames are physical evidence, not fresh model decisions. Execution_strategy records declared experience use and boundaries, not causality. Summarize reusable continuation/observation conditions from witnessed responses when useful; test or qualify them against partial execution, remeasurement and recovery, without inventing optimality or token savings. New execution pins remain changed dependencies; golden command fixtures never make historical pins automatically compatible. New visual cases require cited RGB actually viewed this transaction; read only necessary cameras. telemetry_inferred is only body/intrinsic_candidate/robot_part configuration or relative_geometry, non-image frame, with exact EEF sources delivered body=ee/full; never contact or holding. New interaction cases need complete before/receipt/post with exact witness endpoints and observed effects. Binding changes do not erase an interval or certify causality.
read_evidence receipts/measurements expands exact endpoints. Both selector forms return at most6 RGB and24KiB result JSON (separate RGB-reference text is not included). Continue remaining_selectors without changing body/cameras. A single oversized raw record uses immutable detail pages; finish its continuation before claiming the source was read. Receipt action_digest already supplies planned cost, executed coverage, requests and measured endpoints; read a large plan action array only for a per-command question. Use the measurement directory to locate samples by time and original labels, including samples without a following action. Labels do not certify object identity or replace action/context reads. Raw ids remain an explicit read choice. Mark processed only complete actually-read intervals, including useful successful/neutral portions. read_trajectory/read_segments are navigation, not evidence.
Publish independent atomic groups: cases and their dependent K/disposition/processed operations stay together. Several cases affecting the same existing K belong in one group with one combined knowledge operation. For an existing K, append_refs preserves meaning and conditions; a revision changing them requires the prior case-detail reads above. Separate groups cannot write the same target. Inspect committed_groups/issues; repair only rejected groups at returned version, never replay committed groups. Return a concise answer with evidence limits/unknowns, not future EEF targets. Insufficient evidence and no writes are valid.
'''

MODE_INSTRUCTIONS = {
    'prepare': 'Read complete statement views to select up to 12 useful knowledge IDs, most useful first; at most two are inlined. '
    'If previous_episode_to_consolidate is supplied, optionally organize one useful observed response or multi-stage relation from its unprocessed historical physical sources in this same transaction, then select current task materials. '
    'Prior consolidation is not an obligation to read the whole trajectory or exhaust its pending work. Prefer already organized experience; do not duplicate it. Preserve the allowance needed for current selection/publication. '
    'Current known configuration/task are read-only: they cannot support historical writes, parameter values or processing marks. No current-scene sources or task outcome labels are available. '
    'Only default_eligible entries belong in default_knowledge. Optionally select up to two already-read, supported, active nonhypothesis ineligible IDs as history_refs: leftover-space navigation only, not extra claims. Do not search merely to fill navigation slots. '
    'Use decision_packet_forecast to judge the actual byte allowance and supplied candidates that fit. Further discovery should change the useful selection, not fill an unseen list. '
    'Initial forecasts cover only their listed candidates. When preparation_layouts is present, basis lists at most12 already-read [K id,revision] pairs, not the whole library; each row is [zero-based first basis index, complete K indices, complete process boolean, experience bytes], with the remaining order equal to basis minus the first. '
    'scope identifies frozen request materials; material_version predicts the next selection-only publication, not a request expected_version. Within that scope, unchanged eligible first id/revision and material_version, process delivery and first-card completeness hold for any later order/subset and leftover-space history. '
    'Other complete indices and bytes assume the full listed basis, the stated remaining order and empty history_refs. They do not apply to another order/subset/history or changed scope, qualification, first revision or version. It predicts capacity, not relevance or physical support, and grants no read permission. '
    'Weigh useful statement and process conditions for the current question; the table is not a ranking. Selection may proceed without a matching forecast; do not make calls just to obtain a table. If no current table is attached, do not assume an older table describes newly supplied candidates. '
    'Selection does not require full provenance; use detail only for a specific missing source question. Do not reread already complete statements. '
    'Choose task preparation, not a script, old coordinates, current holding or scene state. The navigation reports visible knowledge counts; do not search empty knowledge families. Empty knowledge is valid; case routes remain available.',
    'review': 'Answer the one consequential uncertainty. Start with qualified statement views; detail is for a specific missing provenance question or an intended write requiring full-source permission. '
    'A complete statement already supports conditional reading; do not finish its optional detail continuation just because it exists. '
    'Knowledge first, then relevant cases, raw only for a missing or disputed detail. '
    'Use the shared episode manager allowance to resolve the caller\'s next decision. Once the evidence supports a bounded answer, '
    'or establishes what the available record cannot distinguish, publish that answer and the missing observation that could change it. '
    'Organize already-read evidence when useful; do not extend raw retrieval solely to complete a historical route. '
    'An insufficient-evidence answer with no writes is valid.',
    'learn': 'Organize each targeted case and any new cases. Compare same-family candidates supplied or query them. '
    'Prefer a small correct synthesis over trial narratives. Before rewriting K, identify a specific decision-relevant semantic change. Do not revise merely to update counts, synchronize related navigation versions, or add a trial narrative. A counter reference must name the actual claim, prediction or decision-use premise of this K, the observed applicability evidence, and the incompatible result. Do not strengthen a conditional candidate into a guarantee in order to contest it. A failure merely instantiating the statement\'s diagnostic boundary is not automatically a counter; naming a disconfirmer does not excuse evidence against a claimed capability, prediction or boundary. Repeated bounded failures can change decision value. When applicability is uncertain, preserve that uncertainty rather than forcing support or counter. Preserve negative observations and unresolved premises in their actual evidence role. Genuine counters remain attached to the affected K under the existing append/revise rules; do not set semantic questions aside to save reads. Preserve what an actual action or measurement distinguished, '
    'including scoped counterexamples and unresolved variables from earlier diagnostic questions, rather than only the last retention/release result. '
    'Observed response contrasts may remain observations without a causal mechanism. Untested explanations or variants remain hypotheses, not action preferences. '
    'Ask whether the statement changes a future decision or measurement boundary; keep instance coordinates in cases. '
    'When a complete, actually observed operation has a supported response, lead with identifiable IF conditions -> the tried operation as a conditional candidate -> visible feedback or disconfirmation, even when its individual contributions are not isolated; leave future EEF targets to the primary model. '
    'Preserve useful cross-stage context in the applicable cases/episode. Include a grasp -> transformation -> interaction -> release candidate in K only when that relation answers its decision question; retain conditions, gaps and unknowns rather than retelling each trial. '
    'In added or legitimately revised K, preserve uncontrolled-source, changed-condition and unknown-mechanism/repeatability limits in stable wording; host source counts carry cardinality. Do not broaden physical scope or migrate old K only to change wording. Do not promote a candidate to a preference or guarantee, propose untried variants, or change its epistemic strength. '
    'Failure of A does not establish success of untested B. Compare subsequent responses with previously delivered knowledge where relevant; delivery alone is not adoption. '
    'No obligation to create knowledge or reread raw pixels already represented by cases.'
    ' Combine exact receipt intervals already jointly needed for the same unresolved question in one existing receipts request when their necessary camera/body selections match and complete groups are expected to fit the current limits; keep reads sequential when the later selection depends on an earlier result, never add evidence or omit needed views/fields merely to batch, and continue still-needed remaining_selectors unchanged without treating requested-but-undelivered sources as read.',
}


def _evidence_image_limit(count):
    # Preserve default instructions for existing API and CLI sessions.
    return 'at most6 RGB' if count == 6 else f'at most {count} original RGB images'


def with_evidence_image_limit(instructions, evidence_max_images):
    return instructions.replace('at most6 RGB', _evidence_image_limit(evidence_max_images))


def manager_tools(
    *, learn_decision=False, actor_observations=False, separate_measurement_body=False, native_tool_calls=False,
    evidence_max_images=6,
):
    from ..body_index import tool

    dispositions = {
        'type': 'array',
        'items': {
            'type': 'object',
            'properties': {
                'case': {'type': 'string'},
                'action': {'type': 'string', 'enum': ['keep', 'defer']},
                'reason': {'type': 'string'},
            },
            'required': ['case', 'action', 'reason'],
            'additionalProperties': False,
        },
    }
    if native_tool_calls:
        dispositions['description'] = (
            'Keep or defer cases without a knowledge link. Cases in knowledge_ops refs '
            'already have a disposition and must be omitted here.'
        )
    tools = [
        tool(),
        function(
            'search_experience',
            'Read knowledge or explicitly selected cases via structured navigation. '
            'Writing a new case reference requires complete view=detail in this transaction, including its pages; statement/preview only supports reading.',
            query_properties(),
            [],
        ),
        function(
            'read_trajectory',
            'Index complete interaction intervals, not raw data or successful outcomes. Continue with next_after. '
            'For interval reads use an explicit through bound and include_processed=true to inspect previously organized intervals. '
            'For directory reads omit include_processed and lead; these modes are mutually exclusive.',
            {
                'run': {'type': 'string'},
                'after': {'type': 'integer', 'minimum': 0},
                'through': {'type': 'integer', 'minimum': 0},
                'include_processed': {'type': 'boolean', 'default': False},
                'directory': {
                    'type': 'string',
                    'enum': ['questions', 'leads', 'motion', 'measurements', 'process'],
                    'description': 'Page question/lead pointers, motion requests/plans/checks, chronological process windows, or measurement pointers (depth profiles only). Process windows cover the whole public timeline, not inferred task phases. Navigation only, no XYZ or read permission; continue next_after.',
                },
                'lead': {
                    'type': 'string',
                    'description': 'Optional exact learning-lead ID from review_followups: return its complete interpretation, not physical evidence or read permission.',
                },
            },
            ['run', 'after'],
        ),
        function(
            'read_segments',
            'Find one bounded historical motion window by question and measured entry configuration. '
            'Navigation only; read its exact before/receipt/post before writing. Use run to isolate a known episode.',
            {
                'question': {'type': 'string', 'maxLength': 1200},
                'run': {
                    'type': 'string',
                    'description': 'Optional exact source run from the episode/index pointers.',
                },
                'max_receipts': {'type': 'integer', 'minimum': 1, 'maximum': 5, 'default': 1},
            },
            ['question'],
        ),
        function(
            'read_evidence',
            'Read exact sources. Choose ids OR receipts/measurements OR continuation alone. Receipt groups expand exact before/receipt/post; measurements include their observation. Both selector forms return '
            + _evidence_image_limit(evidence_max_images)
            + ' and24576 bytes of result JSON, excluding separate RGB-reference text. Complete groups/records are delivered first; retry remaining_selectors unchanged. A single oversized ID is paged losslessly; incomplete pages grant no raw/telemetry read permission. A receipt/measurement group too large alone returns its expanded IDs for explicit reading. Navigation grants no read permission.',
            {
                'continuation': {
                    'type': 'string',
                    'description': 'Exact manager-owned raw detail-page token; use alone.',
                },
                'ids': {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 6},
                'receipts': {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 2},
                'measurements': {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 2},
                'cameras': {
                    'type': 'array',
                    'items': {
                        'type': 'string',
                        'enum': ['cam_head', 'cam_left_wrist', 'cam_right_wrist'],
                    },
                    'default': [],
                },
                'body': {
                    'type': 'string',
                    'enum': ['none', 'ee', 'full'],
                    'default': 'none',
                    'description': 'Observation ee adds compact EEF state and enables measured endpoint action digests; full additionally includes body_visual_reference and depth_snapshots. Surface none preserves sensor samples; ee adds flange/grasp coordinates, omitting pad details. Choose full only for needed pad/camera/depth reference fields; it can greatly enlarge a pack. Cite only delivered fields.',
                },
                **(
                    {'measurement_body': {
                        'type': 'string',
                        'enum': ['none', 'ee', 'full'],
                        'description': 'Optional body detail for surface inspection records only. Use body=ee and measurement_body=full to retain pad geometry without adding full body and depth references to the observation endpoints.',
                    }}
                    if separate_measurement_body else {}
                ),
            },
            [],
        ),
        function(
            'publish_materials',
            'Commit explicit independent groups. Each group is atomic, with c/k handles unique throughout this management request. '
            'Put dependent cases and all writes to the same knowledge target in one group. '
            'Valid unrelated groups survive a rejected group. Repair only rejected groups at the returned version. '
            'Default selection is separate and atomic; failure retains the old selection. '
            'Only ended-episode learn may set complete=false to commit and continue the same request; default true finishes it.',
            {
                'expected_version': {'type': 'integer'},
                'answer': {
                    'type': 'string',
                    'maxLength': 1800,
                    'description': 'At most1800 UTF-8 bytes; include limits/unknowns, no future EEF targets.',
                },
                'complete': {'type': 'boolean', 'default': True},
                'default_knowledge': {
                    'type': 'array',
                    'maxItems': 12,
                    'items': {'type': 'string'},
                    'description': 'Ranked eligible knowledge pool; unchanged packing selects at most two complete cards. Ineligible choices reject the selection component.',
                },
                'history_refs': {
                    'type': 'array',
                    'maxItems': 2,
                    'items': {'type': 'string'},
                    'description': 'Optional explicit IDs of active, supported, nonhypothesis but default-ineligible knowledge fully read this transaction. Host pins read revisions. Navigation only, uses leftover packet space; may be omitted. Empty clears, omission retains prior selection. Never put a new local handle here.',
                },
                'groups': {
                    'type': 'array',
                    'maxItems': 8,
                    'description': 'Independent writes. Cases affecting the same existing knowledge belong in one group with one appropriate knowledge operation per target. Normal append/revise/retire permissions still apply. Repair rejected groups only; do not replay committed cases.',
                    'items': {
                        'type': 'object',
                        'properties': {
                            'memory_patch': patch_schema(),
                            'knowledge_ops': knowledge_schema(),
                            **(
                                {'decision_learning': decision_learning.publication_schema()}
                                if learn_decision
                                else {}
                            ),
                            'dispositions': dispositions,
                            'processed': {
                                'type': 'array',
                                'items': {
                                    'type': 'object',
                                    'properties': {
                                        'receipt_id': {'type': 'string'},
                                        'disposition': {
                                            'type': 'string',
                                            'enum': ['case', 'knowledge', 'no_lesson'],
                                        },
                                    },
                                    'required': ['receipt_id', 'disposition'],
                                    'additionalProperties': False,
                                },
                            },
                        },
                        'additionalProperties': False,
                    },
                },
            },
            ['expected_version', 'answer'],
        ),
    ]
    if actor_observations:
        tools.append(function(
            'read_actor_observations',
            'Read the original actor wording at a verified public observation after one exact receipt. '
            'An attribution has no raw evidence or publication permission. Use read_evidence for physical sources.',
            {'receipt': {'type': 'string'},
             'native_attempt': {'type': 'string', 'description': 'Select one original attempt if the record needs a shorter read.'}},
            ['receipt'],
        ))
    return tools
