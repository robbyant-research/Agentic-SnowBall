"""Supplement whole-episode native usage with measured host work, never savings."""
import json
from collections import Counter


def summarize(session):
    kinds=('execution_cost','compiled_plan_preview','compiled_plan_return','plan_capture_cost','plan_check_cost','rgb_delivery','rgb_inspection')
    groups={k:[] for k in kinds}
    # Cost-only trace events are not authority evidence. Read their verified event
    # files by exact references, without loading trajectories or native history.
    import hashlib
    from pathlib import Path
    for line in (session.trace.root/'events.jsonl').read_text().splitlines():
        ref=json.loads(line)
        if ref['kind'] not in groups:continue
        raw=Path(ref['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=ref['sha256']:raise ValueError('Cost trace changed')
        groups[ref['kind']].append(json.loads(raw)['payload'])
    def total(kind,field):return sum(r.get(field,0.) for r in groups[kind])
    return {'compiled_plans':len(groups['compiled_plan_preview']),
        'plan_return_reasons':dict(Counter(r['return_reason'] for r in groups['compiled_plan_return'])),
        'measured_host_wall_s':{'execution_including_tick_capture':total('execution_cost','total_wall_s'),
            'successful_plan_compile_and_preview':total('compiled_plan_preview','planning_wall_s'),
            'actual_start_path_checks':total('plan_check_cost','wall_s'),
            'plan_admission_and_boundary_captures':total('plan_capture_cost','wall_s'),
            'selected_feedback_rendering':total('rgb_delivery','wall_s'),'RGB_inspection':total('rgb_inspection','wall_s')},
        'feedback_deliveries':len(groups['rgb_delivery']),'inspections':len(groups['rgb_inspection']),
        'qualification':'Host intervals are partial diagnostics, not total episode latency or causal savings. '
            'Failed compilation/serialization/audit overhead may be outside these intervals. Use full report wall_seconds '
            'and cumulative primary+manager native usage, including previews, reads, failed turns, recovery and terminal consolidation. '
            'Image pixels and model calls alone do not establish token benefit; execution reuse is a separate conditional comparison.'}
