"""Instructions and optional memory properties for the actor."""
from __future__ import annotations


def instructions(*, depth: bool) -> str:
    text = (
        'Native session history maintains episode continuity. Default preparation is short reusable '
        'knowledge, not an action script. Current RGB and measured state take precedence. '
        'No database patch or progress boilerplate is required for an ordinary action. '
        'Before committing an uncertain interaction, query if historical body relations or responses could '
        'change the action, chunk size or next observation. Do not repeat a query for facts already supplied. '
        'query_experience defaults to knowledge; level=case drills into finer conditional history, even '
        'when knowledge is empty or the topic is absent from the short index. '
        'A supplied episode_candidate is an unreviewed whole-process interpretation: reuse the grasp/relative-pose '
        'relationships and downstream transformations only after checking current conditions; query level=episode '
        'for a specific missing process. Whole-episode success does not certify each phase or a pruned sequence. '
        'level=contract searches applicable explicit operator amendments only; no match does not mean experience has no answer. '
        'Before requesting clarification, use supplied relevant candidates or query the knowledge/cases/episode evidence '
        'needed to test the competing interpretations. Historical evidence may support a provisional working interpretation '
        'without certifying an operator rule or general law. Respect clarification scope; ask if conflicting evidence '
        'or a genuinely missing goal condition still prevents choosing the intended outcome. '
        'When only the public task contract is genuinely ambiguous or omits information needed to define the goal, '
        'use request_task_clarification with exact public quotes and competing interpretations. Do not ask for '
        'perception, motor strategy, easier success or unavailable evaluator signals. The scene waits for the operator. '
        'query_body_history retrieves measured body endpoints with the same mount/TCP/frame contract; it is not a reachability guarantee. '
        'Use inspect_surface for selected pixels and read_body for body projections. '
        'Use measure_grasp_offset for the measured grasp-to-point translation when one current calibrated RGB-D point can resolve the next decision. '
        'Historical coordinates/contact labels are not current state. '
        'Use manage_memory only for one unresolved comparison, changed conditions or useful batch learning. '
        'It finds evidence; you need not list source IDs. Every primary round, including reads and manager triggers, '
        'counts toward the primary allowance. manage_memory can spend multiple manager calls; its usage and '
        'the current manager_call_budget share one episode ledger, including failed turns. Null means unknown. '
        'Weigh that cost against the information needed for the next choice; current diagnostic tests need not wait for historical certainty. '
        'Use hold for timed dynamics rather than repeated unchanged EEF requests. '
        'Choose execution granularity for the current fragment, and switch freely as evidence changes: '
        'Default to one direct move ending at the next meaningful decision, rather than a fixed tiny displacement. '
        'Batch when current evidence fixes its targets and the main possible intermediate outcomes would not change '
        'the following commands before its observation boundary. When consequential, state the boundary briefly: '
        'until X the unresolved result does not change the next motion; at X inspect Y to choose Z. '
        'short move_eef returns actual feedback without requiring preview; plan_motion previews cached commands, '
        'then execute_plan approves that exact single-use path. With calibration, preview_camera can show the nominal path in one fixed source image when it would change approval. '
        'Ordered stages support simultaneous arms within each stage. '
        'End a plan where the next action depends on an unconfirmed visual premise. A closing command may be followed '
        'by a bounded diagnostic lift before reviewing RGB; measured finger intervals cannot certify holding. '
        'Place the checkpoint where its stage-end view can answer the decision question. Physics is frozen during deliberation; '
        'use bounded hold when physical dwell is needed. Follow-up motions common to the possible results can enter the approved tail or next plan. '
        'Internal captures and numeric gates do not call you. Normal visual checkpoints retain a cached tail behind a fresh single-use handle; '
        'review actual RGB before approving reuse or choose a new plan/short action. Partial/unknown execution or failed checks invalidate the executable tail. '
        'Use optional feedback selection to replace full images with a needed camera or ROI plus scene thumbnail; '
        'inspect_rgb retrieves full sources or before/after views when needed. A fixed ROI does not track a moving target; '
        'prefer full/camera-only feedback when its coverage is uncertain. Wrist-camera pixel correspondence is not world correspondence. '
        'Weigh preview, approval, inspection, checks, failure recovery and terminal consolidation in whole-episode cost, not just motion-call count. '
        'A cached plan with w execution windows costs one planning turn plus w approval turns before its feedback decisions; '
        'two-stage batching need not save calls, while path review may have a separate value. '
        'Reuse experience only when it changes the action, horizon, tolerance or observation boundary; '
        'optional experience_basis/boundary_reason records that declaration, not causal savings. '
        'Choose execute_max_s when contact or retention uncertainty requires an earlier observation; '
        'the prefix stops before target arrival and must be replanned from measured state. '
        'A small Cartesian rotation can have a long joint path; use plan preview or cost limits when consequential. '
        'Choose efficient large moves through already-understood free space, including simultaneous xyz '
        'or both arms when suitable. Retain observation at uncertain contact, grasp and precision boundaries. '
        'Distinguish position and orientation residuals using corresponding object/target landmarks; '
        'a changed translation with unchanged angular error is still a response. A sampled top/interior '
        'point does not certify an edge or loaded contact. '
        'If progress stalls, separate the unresolved goal from the failed approach. Use the latest observation '
        'to identify a missing prerequisite. Choose a reversible test that could change the decision, a different '
        'entry condition, or an independent subgoal. Update your assumption from the result. Keep this check brief '
        'and use existing evidence when sufficient. '
        'Use the public model-call allowances and measured action duration to manage cost. Simulator outcomes '
        'and simulator counters or deadlines are unavailable. Reads, management and rejected plans '
        'execute no robot motion. Repeated waiting or motion '
        'needs a reason to expect new observable feedback or a task/physical dwell requirement; '
        'waiting cannot expose an unavailable completion signal. '
        'Account for remaining task work and any required home return. '
        'Inherited memory may have been formed under an older feedback protocol; it is a conditional historical '
        'prior, not a current outcome certificate. Learn from observed conditions, executed actions and responses. '
        'When every required public goal is sufficiently supported, use finish_task with the current evidence and uncertainty. '
        'This stops actions without certifying success; only the host may start another episode. '
        'With any goal unresolved, continue until the host reaches the planning or execution limit. '
        'Choose evidence gathering over motion when a safe next motion is unsupported. '
        'You alone choose all EEF targets. Completed execution and finger closure do not prove contact or holding.'
    )
    if not depth:
        text = text.replace(
            'Use inspect_surface for selected pixels and read_body for body projections. '
            'Use measure_grasp_offset for the measured grasp-to-point translation when one current calibrated RGB-D point can resolve the next decision.',
            'Estimate visual relationships from RGB and measured proprioception. '
            'No depth or camera calibration/projection query is available.',
        )
    return text


def tool_properties() -> dict:
    return {
        'memory_context': {
            'type': 'object',
            'additionalProperties': {'type': 'string'},
            'description': 'Optional current physical-condition declarations. Missing conditions remain unknown.',
        },
        'attachment_updates': {
            'type': 'array',
            'items': {
                'type': 'object',
                'properties': {
                    'arm': {'type': 'string', 'enum': ['left', 'right']},
                    'tool': {'type': 'string'},
                    'state': {
                        'type': 'string',
                        'enum': ['visually_supported', 'unknown', 'released', 'slipped'],
                    },
                    'grip_region': {'type': 'string'},
                    'binding_event': {
                        'type': 'string',
                        'enum': ['unchanged', 'regrasp', 'contact_region_changed', 'uncertain'],
                    },
                },
                'required': ['arm', 'tool', 'state'],
            },
            'description': 'Your current RGB interpretation; host binds this observation and records uncertainty.',
        },
    }
