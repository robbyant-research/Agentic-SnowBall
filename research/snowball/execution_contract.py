"""Identity of command execution, separate from policy, memory and dialogue identity."""
from __future__ import annotations
import ast
import hashlib
import inspect
import json
from pathlib import Path

FORBIDDEN = frozenset(('policy', 'manager', 'knowledge', 'session', 'clarification',
    'perception', 'preparation', 'library', 'readout'))
NATIVE_SOURCES = ('src/eval_client/eval_env.py','env/environment/base_env.py',
    'env/robot_manager/control_manager.py','env/robot_manager/robot_manager.py',
    'env/observation_manager/obs_manager.py','env/camera_manager/capture/render_sync.py')


def local_closure(roots):
    package=Path(__file__).resolve().parent
    namespace = __package__ + '.'
    pending=[Path(p).resolve() for p in roots];result={}
    while pending:
        path=pending.pop()
        if path in result:continue
        if path.parent!=package or path.stem in FORBIDDEN:
            raise ValueError('Motion kernel imports interaction code: '+str(path))
        raw=path.read_bytes();result[path]=hashlib.sha256(raw).hexdigest()
        for node in ast.walk(ast.parse(raw)):
            modules=[]
            if isinstance(node,ast.ImportFrom):
                if node.level==1:
                    modules=[node.module] if node.module else [a.name for a in node.names]
                elif node.module and node.module.startswith(namespace):
                    modules=[node.module.removeprefix(namespace)]
                elif node.module==__package__:
                    modules=[a.name for a in node.names]
                elif node.level:
                    raise ValueError('Motion imports outside its explicit package boundary')
            elif isinstance(node,ast.Import):
                modules=[a.name.removeprefix(namespace) for a in node.names if a.name.startswith(namespace)]
            for module in modules:
                dependency=package.joinpath(*module.split('.')).with_suffix('.py')
                if not dependency.is_file():raise ValueError('Unresolved motion dependency: '+module)
                pending.append(dependency)
    return {f'{__package__}/{p.name}':sha for p,sha in sorted(result.items())}


def build(*, control_hz, physics_dt, effective_parameters, action_contract):
    from .execution import TRACKING_RATIO_LIMIT,TRACKING_PERSISTENCE_S
    from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.policy import EefAgentPolicy as FrozenBase
    package=Path(__file__).resolve().parent
    sources=local_closure([package/'motion_core.py',package/'execution.py',package/'body_guard.py',
                          package/'private_evaluation.py',package/'stages.py',package/'plans.py',package/'planner_adapter.py',
                          package/'observation_sampling.py'])
    adapter=Path(inspect.getfile(FrozenBase)).resolve().parent
    # The mature base includes its own non-motion dispatch. Pin that whole
    # subsystem; do not recursively refactor it to manufacture a pure closure.
    for p in sorted(adapter.rglob('*.py')):
        sources['frozen_eef/'+str(p.relative_to(adapter))]=hashlib.sha256(p.read_bytes()).hexdigest()
    repository=adapter.parents[2]
    for name in NATIVE_SOURCES:
        sources['native/'+name]=hashlib.sha256((repository/name).read_bytes()).hexdigest()
    protocol={
        'scope':'Given command, measured state and planner response: native actions, rejection and execution-state updates. Not whole-policy or physical-outcome equivalence.',
        'resampling':'weighted_Linf_polyline_arc_length_including_measured_start',
        'adaptive_motion_protocol':'reviewed_cached_nominal_segments_v2',
        'continuation':'actor-approved single-use checkpoint handles; complete-stage cursor only; no partial-stage replay',
        'horizon_limit':'single-motion cap applies to each window between actor observations; whole plan bounded by stage count and complete preview bytes',
        'segment_join':'one_cached_nominal_anchor_no_replan; first-command measured admission',
        'observations':'per-tick public proprioception; RGB at actor boundaries, process evidence points and faults; actor only at selected boundary or anomaly',
        'arm_tracking_guard':{'ratio_limit':TRACKING_RATIO_LIMIT,'persistence_seconds':TRACKING_PERSISTENCE_S,
            'endpoint':'last-sample band check even before persistence; coverage is separate from tracking/arrival',
            'stop':'stop dispatch into synchronous frozen integration; no settling or hold command injected',
            'recovery':'fresh measured-start motion; failed hold reference blocked; interrupted stage/tail not replayable',
            'support':'current pinned robot/controller configuration; not asynchronous hardware or contact certification',
            'development_probe':'explicit command metadata may force detector outcome in a tagged development episode; never a natural failure'},
        'control_hz':float(control_hz),'physics_dt':float(physics_dt),
        'effective_parameters':effective_parameters,'motion_sources':sources,
        'public_action_contract_sha256':hashlib.sha256(action_contract.encode()).hexdigest(),
        'qualification':'Historical pins are never rewritten or mapped to this identity. Planner settings retain their separate pin.'}
    return protocol,hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
