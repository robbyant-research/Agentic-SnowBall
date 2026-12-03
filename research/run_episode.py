"""Run the existing DirectEEF policy with grounded trace/memory instrumentation."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import shutil
import signal
import time
from dataclasses import replace
from pathlib import Path

from snowball.trace import RunTrace, plain, write_once
from snowball.codex_cli import PrimaryCapacityAtAllowanceBoundary
from snowball.deployment import DATA_ROOT as DATA, DEPLOYMENT_ROOT as ROOT, source_archive_path
from snowball.memory import MemoryStore
from snowball.private_evaluation import PrivateEvaluation, process_score_fields, process_score_mode
from snowball.session import MemorySession
from snowball.execution import execute_chunk,decide_while_frozen
from snowball.body_visual import BodyVisualReference
from snowball.robodojo_adapter import canonical_state
from snowball.transport.providers import credential_variables, make_client, model_attempts, model_settings
from snowball.public_motion_replay import MotionCheckFinished

REPO = ROOT / "RoboDojo"
WORKSPACE = Path(__file__).resolve().parents[1]
PLANNER_CONFIG = ROOT / 'artifacts/body_collision_candidate/original_padding/curobo.yml'
EXPERIMENT = None
parser = argparse.ArgumentParser()
parser.add_argument("--experiment-dir", required=True,type=Path)
parser.add_argument("--task", required=True)
parser.add_argument("--layout", type=int, required=True)
parser.add_argument('--call-budget', type=int, required=True)
parser.add_argument('--budget-ledger', type=Path, required=True)
parser.add_argument('--manager-call-budget', type=int, required=True)
parser.add_argument('--manager-budget-ledger', type=Path, required=True)
parser.add_argument('--input-memory', type=Path, required=True)
parser.add_argument('--public-reset-only', action='store_true',
                    help='Capture an independent public reset and close before either model is started.')
args = parser.parse_args()
from snowball.resources import seal_kit_lease
seal_kit_lease(int(os.environ.pop('SNOWBALL_GPU_EPISODE_LEASE_FD')))
EXPERIMENT=args.experiment_dir.resolve()
protocol=json.loads((EXPERIMENT/'PROTOCOL.json').read_text())
if args.public_reset_only and protocol.get('validation_kind') != 'development_deployment':
    parser.error('--public-reset-only requires an independent development protocol')
process_score = process_score_mode(args.task, protocol.get('process_score', True))
motion_check = None
if protocol.get('validation_kind') == 'public_motion_replay':
    from snowball.public_motion_replay import load_check
    motion_check = load_check(protocol['public_motion_replay'], runs=DATA/'runs', task=args.task, layout=args.layout)
diagnostic_only = args.public_reset_only or motion_check is not None
from snowball.perception import select as select_perception
layouts=json.loads((EXPERIMENT/'LAYOUTS.json').read_text())
from snowball.runtime import call_limits,configuration,model_options,select,resolved_episode_contract
try:
    perception=select_perception(protocol['perception_profile'])
    selected=select(layouts,args.task,args.layout)
    runtime_root,server_port,runtime_gpu=configuration(protocol)
    decision_learning,service_tiers=model_options(protocol)
    models = model_settings(protocol)
    archive_actor_observations = protocol.get('archive_actor_observations', False)
    retrieve_actor_observations = protocol.get('retrieve_actor_observations', False)
    actor_continuations = protocol.get('actor_continuations', False)
    case_alternate_observation = protocol.get('case_alternate_observation', False)
    terminal_catalog_page = protocol.get('terminal_catalog_page', False)
    terminal_body_return = protocol.get('terminal_body_return', False)
    empty_library_preparation = protocol.get('empty_library_preparation', False)
    exact_next_knowledge = protocol.get('exact_next_knowledge', False)
    separate_measurement_body = protocol.get('separate_measurement_body', False)
    if type(archive_actor_observations) is not bool:
        raise ValueError('archive_actor_observations must be a boolean')
    if type(retrieve_actor_observations) is not bool:
        raise ValueError('retrieve_actor_observations must be a boolean')
    if type(actor_continuations) is not bool:
        raise ValueError('actor_continuations must be a boolean')
    if type(case_alternate_observation) is not bool:
        raise ValueError('case_alternate_observation must be a boolean')
    if type(terminal_catalog_page) is not bool:
        raise ValueError('terminal_catalog_page must be a boolean')
    if type(terminal_body_return) is not bool:
        raise ValueError('terminal_body_return must be a boolean')
    if type(empty_library_preparation) is not bool:
        raise ValueError('empty_library_preparation must be a boolean')
    if type(exact_next_knowledge) is not bool:
        raise ValueError('exact_next_knowledge must be a boolean')
    if type(separate_measurement_body) is not bool:
        raise ValueError('separate_measurement_body must be a boolean')
    resolved_contract=resolved_episode_contract(protocol,selected)
    limits = call_limits(protocol, selected)
except (KeyError,TypeError,ValueError) as error:parser.error(str(error))
runtime_root.mkdir(parents=True,exist_ok=True)
(runtime_root/'kit_logs').mkdir(exist_ok=True)
if (args.call_budget,args.manager_call_budget)!=(limits['primary'],limits['manager']):
    parser.error('Both budgets must match the authorized protocol')
relative_depth_estimator = None
relative_depth_metadata = {}
screen_direction_camera = protocol.get('screen_direction_camera')
if screen_direction_camera is not None:
    try:
        import cv2
    except ImportError:
        parser.error('Install the vision dependency group to use screen_direction_camera')
if perception.relative_depth_order:
    from snowball.vision.relative_depth import estimator_type

    relative_depth_estimator = estimator_type(perception.relative_depth_backend)(local_files_only=True)
    relative_depth_metadata['relative_depth_model'] = perception.relative_depth_identity()
from snowball.budget import CallBudget, BudgetExhausted
api_scopes = {
    'openai_responses': 'all official Responses POST attempts assigned to this ledger',
    'anthropic_messages': 'all Messages POST attempts assigned to this ledger',
    'chat_completions': 'all Chat Completions POST attempts assigned to this ledger',
}
budget=CallBudget(args.budget_ledger,args.call_budget,
                  scope=api_scopes.get(models['primary'].backend))
manager_budget=CallBudget(args.manager_budget_ledger,args.manager_call_budget,
                          scope=api_scopes.get(models['manager'].backend))
run_id = os.environ["SNOWBALL_RUN_ID"]
private_environment = set(credential_variables(models))
env_vars = {key: value for key, value in os.environ.items() if key not in private_environment}
env_vars.update(L4_INSPECT_MODEL="gpt-6-astra", L4_INSPECT_PLANNER="astra",
    L4_INSPECT_API_STYLE="responses", L4_INSPECT_REASONING_EFFORT="medium",
    L4_INSPECT_DEPTH="surface_queries" if perception.depth else "off")
os.environ.update(env_vars)
os.environ["ROBODOJO_RUN_ID"] = run_id

input_manifest=json.loads(args.input_memory.with_suffix('.manifest.json').read_text())
from snowball.experience.source_archive import load_source_archive
from snowball.experience.witness_timing import WitnessTiming
try:
    source_archive = load_source_archive(EXPERIMENT, protocol.get('source_archive'), input_manifest['sha256'],
                                         process_score=process_score)
    if source_archive is not None and (
        not decision_learning or motion_check is not None or models['primary'].background_timeout is not None
    ):
        raise ValueError('Source archive requires episode queries, an audited actor transport and the ordinary episode loop')
    timing_mode = protocol.get('development', {}).get('witness_timing')
    if timing_mode is not None and (
        timing_mode not in WitnessTiming.modes
        or protocol.get('validation_kind') != 'development_deployment'
        or not models['primary'].native_tool_calls
        or source_archive is None
        or process_score
        or protocol.get('human_action_guidance')
        or protocol.get('development', {}).get('actor_directive')
    ):
        raise ValueError('Witness timing requires independent unguided native Chat with a public source archive')
except (OSError, KeyError, TypeError, ValueError) as error:
    parser.error(str(error))
initial_revision=input_manifest['revision']
trace = RunTrace(DATA / "runs" / run_id, {
    "task":args.task,"layout":args.layout,"protocol":protocol.get('validation_kind','official'),
    "development":protocol.get('development'),"human_action_guidance":bool(protocol.get('human_action_guidance',False)),
    "experiment_order":selected['order'],"runtime":protocol['runtime'],
    "model":models['primary'].model,"effort":models['primary'].effort,"transport":models['primary'].backend,
    "manager_model":models['manager'].model,"manager_effort":models['manager'].effort,
    "manager_transport":models['manager'].backend,
    "primary_service_tier":service_tiers['primary'] or 'default',
    "manager_service_tier":service_tiers['manager'],
    "primary_requested_service_tier":service_tiers['primary'],
    "manager_requested_service_tier":service_tiers['manager'],
    "authentication":{role: ('saved_cli_login' if value.backend == 'codex_cli' else 'api_credential')
                      for role, value in models.items()},
    "perception_profile":perception.name,
    **relative_depth_metadata,
    **({'screen_direction_camera': screen_direction_camera} if screen_direction_camera is not None else {}),
    "perception_protocol":("RGB-D_local_readonly_surface_queries;unmodified_RGB_no_task_object_GT" if perception.depth
        else "RGB_proprioception_public_instruction;no_depth_camera_calibration_or_task_object_GT"),
    "initial_knowledge_revision":initial_revision,"input_snapshot":input_manifest,
    "input_memory":str(args.input_memory),"memory_read_mode":"online_per_transaction_frontiers",
    "reasoning_visibility":"opaque_protocol_items_stored_locally_never_rendered",
    "research_source":str(Path(inspect.getfile(MemorySession)).parent.parent),
    "call_allowance":budget.view(),"budget_ledger":str(args.budget_ledger),
    "manager_call_allowance":manager_budget.view(),"manager_budget_ledger":str(args.manager_budget_ledger),
    "memory_protocol":"knowledge_first_structured_cases_native_episode_session",
    "decision_learning":decision_learning,
    **({'archive_actor_observations': True} if archive_actor_observations else {}),
    **({'retrieve_actor_observations': True} if retrieve_actor_observations else {}),
    **({'actor_continuations': True} if actor_continuations else {}),
    **({'case_alternate_observation': True} if case_alternate_observation else {}),
    **({'terminal_catalog_page': True} if terminal_catalog_page else {}),
    **({'terminal_body_return': True} if terminal_body_return else {}),
    **({'empty_library_preparation': True} if empty_library_preparation else {}),
    **({'exact_next_knowledge': True} if exact_next_knowledge else {}),
    **({'separate_measurement_body': True} if separate_measurement_body else {}),
    **({'source_archive_index_sha256': source_archive.index_sha256, **source_archive.scope_provenance()}
       if source_archive is not None else {}),
    "retrieval":protocol['retrieval'],
    "prefix_replay":motion_check.provenance if motion_check else None,
    "experiment_protocol_sha256":hashlib.sha256((EXPERIMENT/'PROTOCOL.json').read_bytes()).hexdigest(),
    "layout_manifest_sha256":hashlib.sha256((EXPERIMENT/'LAYOUTS.json').read_bytes()).hexdigest(),
    "harness_version":json.loads((EXPERIMENT/'HARNESS.json').read_text())['version'],
    **({'infrastructure_restart': protocol['episode_restarts'][str(selected['order'])]}
       if str(selected['order']) in protocol.get('episode_restarts', {}) else {}),
})
from snowball.runtime import retain_call_accounting
accounting_history=retain_call_accounting(protocol,selected,trace.root,{'primary':budget,'manager':manager_budget})
if accounting_history is not None:
    trace.event('protocol_transition_accounting',accounting_history,visibility='private')
store, _ = MemoryStore.fork_snapshot(args.input_memory, trace.root / "memory.sqlite")
perception.check_memory(store)
from snowball.runtime import validate_history_lineage
validate_history_lineage(store, protocol)
from snowball.embeddings import VectorIndex
from snowball import hybrid,library
retrieval_index=VectorIndex(protocol['retrieval']['cache_path'],
    line_id=protocol['retrieval']['line_id'],profile=perception.name)
try:
    retrieval_frontier={row[0]:row[1] for row in store.db.execute('SELECT run,MAX(sequence) FROM evidence GROUP BY run')}
    retrieval_rows=library.visible_knowledge(store,frontier=retrieval_frontier)
    retrieval_index.encoder.encode([])  # validate/load even an empty library, before Kit/hosted requests
    _,_,retrieval_preparation=retrieval_index.prepare(
        {(row['id'],row['revision']):hybrid.index_text(row) for row in retrieval_rows},schema=hybrid.SCHEMA,
        identities={(row['id'],row['revision']):hybrid.authority_identity(row) for row in retrieval_rows})
except Exception as error:
    trace.event('retrieval_index_not_ready',{'error':type(error).__name__,'reason':str(error),
        'hosted_model_calls':0,'simulation_actions':0})
    retrieval_index.close()
    store.close()
    raise
trace.event('retrieval_index_preparation',{**retrieval_preparation,'policy_id':hybrid.POLICY,
    'scope':'Derived local CPU index only; no new facts, hosted requests or physics',
    'line_id':protocol['retrieval']['line_id'],'profile':perception.name})

source_files = [Path(__file__)]
source_files += sorted(Path(inspect.getfile(MemorySession)).parent.rglob("*.py"))
source_files += [Path(inspect.getfile(MemorySession)).parent/'retrieval_encoder.json']
from snowball.execution_contract import NATIVE_SOURCES
source_files += [REPO/name for name in NATIVE_SOURCES]
source_files += list((REPO / "XPolicyLab/policy/GPT_6_Astra_Direct_EEF").glob("*.py"))
source_files += list((REPO / "XPolicyLab/policy/GPT_6_Astra_Direct_EEF/inspect").glob("*.py"))
planner_sources = [REPO/'env/planner_manager/curobo_planner.py',
                   REPO/'env/robot_manager/robot_manager.py',
                   REPO/'env/robot_manager/robot_class/x5.py',
                   PLANNER_CONFIG, REPO/'Assets/Robots/x5/X5A.urdf']
source_files += planner_sources
source_files += [REPO/'env/camera_manager/camera_manager.py', REPO/'utils/rotations.py',
    REPO/'env_cfg/camera/template.py', REPO/'Assets/Robots/x5/robot_config.yml',
    REPO/'Assets/Robots/x5/meshes/link7.STL', REPO/'Assets/Robots/x5/meshes/link8.STL',
    REPO/'env/camera_manager/capture/camera_view.py', REPO/'env/camera_manager/capture/tiled_capture_manager.py',
    REPO/'env/observation_manager/obs_manager.py', REPO/'env_cfg/arx_x5.yml',
    REPO/'env_cfg/camera/camera_config.yml']
source_hashes = {}
for source in source_files:
    source_hashes[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = trace.root / "sources" / source_archive_path(source, WORKSPACE)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
if resolved_contract is not None:
    source_hashes[resolved_contract['path']]=resolved_contract['sha256']
    write_once(trace.root/'inputs/approved_public_task_contract.json',resolved_contract['data'])
write_once(trace.root / "source_hashes.json", source_hashes)
print(f"[SNOWBALL] run: {trace.root}", flush=True)

from isaaclab.app import AppLauncher
from env.camera_manager.capture.render_sync import zero_delay_kit_args, zero_delay_active, dispatcher_time
app = AppLauncher(headless=True, enable_cameras=True, device=f"cuda:{runtime_gpu}",
    kit_args=f"--portable --portable-root {runtime_root}/kit "
             f"--/app/logDir={runtime_root}/kit_logs "
             f"--ext-folder {runtime_root}/extensions "
             "--/telemetry/enable=false " + zero_delay_kit_args()).app
import numpy as np
from omegaconf import OmegaConf
from env.global_configs import ENV_CONFIG_PATH
from src.eval_client.eval_env import create_eval_env
from utils.load_file import load_yaml
from utils.pipeline_utils import process_config, process_randomization
from XPolicyLab.utils.process_data import encode_image_bit
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF import deploy as eef_deploy
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect import deploy as joint_deploy
from snowball.policy import EefAgentPolicy
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.docs import eef_docs_from_joint_docs

environment = None
session = None
policy = None
client = None
manager_client = None
report = {"status": "NEEDS_WORK", "run": str(trace.root), "model_policy_test": False,
          "validation_kind":protocol.get('validation_kind','official')}
started = time.monotonic()
image_index = 0
body_visual = BodyVisualReference(REPO/'Assets/Robots/x5/X5A.urdf', .1501) if perception.calibrated_camera else None


def capture(policy_step: int, *, expose: bool,rgb: bool=True,fault: bool=False):
    global image_index
    image_index += 1
    physics_before = environment.sim.sim.current_time_step_index
    dispatched_before = dispatcher_time()
    if rgb:
        observation = joint_deploy._observation(environment, policy_step)
        if not observation.images:raise RuntimeError('Requested full RGB acquisition returned no camera images')
        fingers = {robot.arm_name.removesuffix("_arm"): plain(
            environment.robot_manager.get_end_effector_real_val(robot, env_idx_list=[0])[0])
            for robot in environment.robot_manager.robot_list if robot.type == "target"}
    else:
        if expose or fault:raise ValueError('Telemetry-only tick is not an actor RGB observation')
        from snowball.observation_sampling import sample_proprioception
        observation,fingers=sample_proprioception(environment,policy_step,
            instruction=session.current_observation['data'].get('instruction'))
    timing = {"zero_delay_active": zero_delay_active(),
              "dispatcher_before": dispatched_before, "dispatcher_after": dispatcher_time(),
              "physics_step_before": physics_before,
              "physics_step_after": environment.sim.sim.current_time_step_index,
              "physics_time": environment.sim.sim.current_time}
    assert timing["zero_delay_active"] and timing["physics_step_before"] == timing["physics_step_after"]
    if rgb:assert timing["dispatcher_after"] is not None and timing["dispatcher_after"] != dispatched_before
    images = {}
    for name, color in observation.images.items():
        assert color.dtype == np.uint8 and color.shape == (480, 640, 3) and np.isfinite(color).all()
        path = trace.root / "observations" / f"{image_index:06d}_{name}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        data = encode_image_bit(color, quality=95)
        with path.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        images[name] = {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}
    from snowball.observation_sampling import finite_snapshot
    state,invalid=finite_snapshot(observation.state,'state')
    fingers,bad=finite_snapshot(fingers,'measured_finger_joints_m');invalid+=bad
    if invalid and not fault:raise ValueError('Nonfinite public body channel; robot motion must stop')
    canonical=None
    if not invalid:
        try:canonical=canonical_state(state,fingers,session.dependencies['body'])
        except (ValueError,TypeError,KeyError):
            if not fault:raise
    depths={}
    if perception.depth and set(observation.extra['depth_frames'])!=set(images):
        raise RuntimeError('Required synchronized RGB-D camera sets differ')
    if not perception.depth and observation.extra.get('depth_frames'):
        raise RuntimeError('RGB-only simulator unexpectedly produced depth')
    for name,depth in observation.extra['depth_frames'].items():
        if depth.shape!=(480,640) or depth.dtype!=np.float32:
            raise RuntimeError('Required float32 optical-Z depth shape changed')
        path=trace.root/'observations'/f'{image_index:06d}_{name}_depth.npy'
        with path.open('xb') as stream:
            np.save(stream,depth,allow_pickle=False);stream.flush();os.fsync(stream.fileno())
        depths[name]={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'encoding':'float32_optical_Z_metres','aligned_RGB_sha256':images[name]['sha256']}
    payload = {"state": state, "images": images,
               "canonical_state":canonical,
               "capture_mode":"full_RGB" if rgb else "proprioception_only",
               "actor_delivery_at_capture":False,
               "body_measurement_status":"host_measured" if canonical else "unknown",
               **({'invalid_body_channels':invalid} if invalid else {}),
               "measured_finger_joints_m": fingers, "capture_timing": timing,
               "instruction": observation.instruction, "policy_step": policy_step,
               "control_elapsed_s":float(environment.sim.sim.current_time-control_clock_start),
               "env_step": int(environment.take_action_cnt[0]),
               "remaining_steps": observation.remaining_steps,
               "after_receipt": session.last_receipt["id"] if session.last_receipt else None,
               "dependencies": dict(session.dependencies)}
    if perception.depth:
        payload['depth_snapshots']=depths
    if perception.calibrated_camera and rgb and canonical:
        payload['body_visual_reference']=body_visual.capture(environment.camera_manager,observation.state,fingers,images)
    if expose:
        reference = session.evidence("observation", payload)
    else:
        reference = trace.event("execution_frame", payload, visibility="recorded_not_exposed")
        session.store.register(reference,plain(payload))
    return replace(observation,state=state,remaining_steps=None, extra={
                   **{k:v for k,v in observation.extra.items() if k!='env_step'},
                   "measured_finger_joints_m": fingers, "evidence_id": reference["id"]})


signal.signal(signal.SIGINT, signal.default_int_handler)
try:
    eval_cfg = load_yaml(Path(ENV_CONFIG_PATH) / "arx_x5.yml")
    eval_cfg.update(task_name=args.task, num_envs=1, device_id=runtime_gpu, eval_batch=False,
        policy_name="demo_policy", additional_info=run_id, seed=0, eval_num=1,
        physx_monitor_enabled=False)
    eval_cfg['observation']['vision'].update(depth=perception.depth,approximate_depth=False)
    cfg = OmegaConf.create({
        "sim": load_yaml(Path(ENV_CONFIG_PATH) / "sim/sim_config.yml"),
        "scene": load_yaml(Path(ENV_CONFIG_PATH) / "scene/default.yml"),
        "camera": load_yaml(Path(ENV_CONFIG_PATH) / "camera/camera_config.yml"),
        "robot": load_yaml(Path(ENV_CONFIG_PATH) / "robot/dual_x5.yml"),
        "task_env": load_yaml(REPO / f"task/RoboDojo/config/{args.task}.yml"),
        "eval_cfg": eval_cfg,
        "deploy_cfg": {"policy_name": "demo_policy", "host": "127.0.0.1", "port": server_port}})
    cfg.sim.scene.num_envs = 1
    cfg.sim.seed = [0]
    cfg.camera.default_frequency = 25
    for annotators in cfg.camera.annotator.values():
        for name in list(annotators):
            if isinstance(annotators[name],dict) and annotators[name].get('type') in ('distance_to_image_plane','distance_to_camera'):
                del annotators[name]
        if perception.depth and annotators.get('enabled',False):
            annotators['depth_capture']={'type':'distance_to_image_plane','device':'cpu'}
    cfg = process_randomization(cfg)
    cfg, _ = process_config(cfg, task_name=args.task)
    for robot_config in cfg.robot.robots:
        robot_config.planner_config_path = str(PLANNER_CONFIG)
    environment = create_eval_env(cfg, app)
    # Official SeedManager enumerates the complete numeric filename catalog.
    # Restore that metadata mapping when only selected layout files are installed.
    inventory=json.loads((EXPERIMENT/'layout_inventory.json').read_text())['files']
    from snowball.layout import bind_layout
    native_layout_index=bind_layout(environment.seed_manager,selected,inventory,DATA)
    trace.event('layout_binding',{'catalog_filename_id':args.layout,'native_layout_index':native_layout_index,
        'selected_path':str(DATA/selected['path']),'catalog_source_sha256':hashlib.sha256((EXPERIMENT/'layout_inventory.json').read_bytes()).hexdigest()})
    environment.reset(seed=[native_layout_index])
    environment.run_reward()
    if not diagnostic_only:
        private_evaluation=PrivateEvaluation(environment,trace,process_score=process_score)
    control_clock_start=float(environment.sim.sim.current_time)
    spec = joint_deploy._action_spec(environment)
    sdk_action_docs = eef_docs_from_joint_docs(spec.docs)
    from snowball.operating_notes import for_perception
    spec = replace(spec, docs=for_perception(sdk_action_docs, perception))
    if not args.public_reset_only:
        trace.event('numeric_action_contract',{'labels':list(spec.labels),'low':plain(spec.low),
            'high':plain(spec.high),'max_step':plain(spec.max_step),'control_hz':spec.control_hz,
            'qualification':'Host-only numeric execution configuration for reproducible command tests; not a model observation.'},visibility='private')
    body_hash = hashlib.sha256((REPO / "Assets/Robots/x5/X5A.urdf").read_bytes()).hexdigest()
    actual_camera_config=OmegaConf.to_container(cfg.camera,resolve=True)
    rgb_camera_identity=json.loads(json.dumps(actual_camera_config))
    for annotators in rgb_camera_identity['annotator'].values():
        for name in list(annotators):
            if isinstance(annotators[name],dict) and annotators[name].get('type')=='distance_to_image_plane':
                del annotators[name]
    camera_hash = hashlib.sha256(json.dumps(rgb_camera_identity,sort_keys=True).encode()).hexdigest()
    depth_protocol={'type':'distance_to_image_plane','encoding':'float32_optical_Z_metres',
        'approximate_depth':False,'capture':'same_raw_snapshot_as_RGB',
        'surface_query_code':source_hashes[str(Path(inspect.getfile(MemorySession)).parent/'surface.py')],
        'body_surface_geometry_code':source_hashes[str(Path(inspect.getfile(MemorySession)).parent/'body_visual.py')]}
    depth_hash=hashlib.sha256(json.dumps(depth_protocol,sort_keys=True).encode()).hexdigest()
    planner_setup = {'files': {str(p.relative_to(ROOT)):source_hashes[str(p)] for p in planner_sources},
        'mounts':{robot.arm_name:[float(v) for v in robot.entity_origin_pose] for robot in environment.robot_manager.robot_list
                  if robot.type=='target'}, 'control_hz':spec.control_hz,
        'physics_dt':environment.sim.sim.get_physics_dt()}
    from snowball.execution_contract import build as execution_contract
    execution_protocol,execution_hash=execution_contract(control_hz=spec.control_hz,
        physics_dt=environment.sim.sim.get_physics_dt(),
        effective_parameters=EefAgentPolicy.execution_parameters(spec,env_vars),action_contract=sdk_action_docs)
    session = MemorySession(trace, store, task=args.task, perception_profile=perception.name,retrieval_index=retrieval_index, dependencies={
        "body": body_hash, "cameras": camera_hash, **({'depth':depth_hash} if perception.depth else {}),
        'execution':execution_hash,
        'planner': hashlib.sha256(json.dumps(planner_setup,sort_keys=True).encode()).hexdigest(),
        "attachment:left": f"{run_id}:left_unknown", "attachment:right": f"{run_id}:right_unknown"},
        frozen_revision=None, decision_learning=decision_learning, relative_depth_estimator=relative_depth_estimator,
        archive_actor_observations=archive_actor_observations,
        retrieve_actor_observations=retrieve_actor_observations,
        actor_continuations=actor_continuations,
        case_alternate_observation=case_alternate_observation,
        terminal_catalog_page=terminal_catalog_page,
        terminal_body_return=terminal_body_return,
        empty_library_preparation=empty_library_preparation,
        exact_next_knowledge=exact_next_knowledge,
        separate_measurement_body=separate_measurement_body,
        source_archive=source_archive,
        witness_timing=WitnessTiming(timing_mode, trace) if timing_mode is not None else None,
        screen_direction_camera=screen_direction_camera)
    session.budget=budget
    session.resolved_task_amendment=resolved_contract['data'] if resolved_contract else None
    from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.policy import task_recipe,use_task_recipe
    recipe=task_recipe(args.task) if use_task_recipe(env_vars) else None
    session.public_task_recipe=recipe[1] if recipe else None
    observation = capture(0, expose=True)
    if screen_direction_camera is not None and screen_direction_camera not in observation.images:
        raise ValueError('The configured fixed RGB camera is unavailable in this episode')
    from snowball.state import evidence_state
    reset_state=evidence_state(session.current_observation['data'])
    known_config={"action_spec": spec.docs, "body_hash": body_hash,
                                     'perception_profile':perception.name,
                                     'coordinate_contract':reset_state['coordinate_contract'],
                                     'episode_start_reference':{
                                         'source_observation':session.current_observation['id'],
                                         'grasp_point_dimensions':reset_state['grasp_point_dimensions'],
                                         'qualification':'Fixed episode-start return reference, not current state.'},
                                     'execution_protocol':execution_protocol,
                                     'observation_sampling':{'tick':'public_proprioception_only','stage_end':'full_RGB_archive_without_actor_inference',
                                         'model_deliberation':'synchronous physics/control must remain frozen; asserted before accepting the returned action',
                                         'actor_boundary':'full_RGB_source_with_optional_selected_delivery',
                                         'native_video':'sparse_capture_frames; frame index does not represent uniform control time; use trace timestamps',
                                         'fault':'one_best_effort_current_RGB_snapshot_after_receipt; no action or inference retry'},
                                     'planner_setup':planner_setup,
                                     "source": "public_configuration_not_trajectory_learning"}
    if perception.calibrated_camera:
        known_config.update(actual_RGBD_camera_config=actual_camera_config,RGB_camera_identity=rgb_camera_identity)
    if perception.depth:
        known_config['depth_protocol']=depth_protocol
    session.evidence('known_config',known_config)
    from snowball.planner_adapter import PlannerAdapter
    planner = PlannerAdapter(environment)
    hold_roots = [EXPERIMENT]
    if protocol.get('launch_control'):
        control = Path(protocol['launch_control'])
        hold_roots.extend((control, control.parent))
    hold_paths = tuple(root / marker for root in hold_roots for marker in ('PAUSE', 'STOP'))
    if not diagnostic_only:
        client = make_client(trace.root, role='policy', settings=models['primary'], budget=budget, hold_paths=hold_paths)
        manager_client = make_client(
            trace.root / "management", role='manager', settings=models['manager'], budget=manager_budget,
            hold_paths=hold_paths,
        )
        session.attach_manager(manager_client)
        client.knowledge_provider=session.manager.prefix_view
        policy_client = client
    else:
        from snowball.public_motion_replay import InferenceDisabled
        policy_client = InferenceDisabled()
    from snowball.body_guard import BodyPathGuard
    policy = EefAgentPolicy(action_spec=spec, env=env_vars, client=policy_client,
                            planner=planner, research=session,
                            preview_renderer=body_visual.preview if body_visual else None,
                            path_validator=BodyPathGuard(environment.robot_manager,session))
    if args.public_reset_only:
        session.register_task_specification()
        if source_archive is not None:
            source_archive.current_scope(session)
        reset = {
            'observation': session.current_observation['id'],
            'task_specification': session.task_specification['id'],
            'perception_profile': perception.name,
            'controls': int(environment.take_action_cnt[0]),
            'primary_attempts': budget.view()['used'],
            'manager_attempts': manager_budget.view()['used'],
        }
        if any(reset[key] for key in ('controls', 'primary_attempts', 'manager_attempts')):
            raise ValueError('A public reset requires fresh zero-control and zero-call ledgers')
        event = trace.event('public_reset_check', reset)
        report.update(status='PASS', task_outcome='not_measured', public_reset_check=event['id'])
        raise MotionCheckFinished
    if motion_check is not None:
        from snowball.public_motion_replay import run_check
        result = run_check(motion_check, environment=environment, policy=policy, trace=trace,
                           session=session, capture=capture, observation=observation,
                           execution_protocol=execution_protocol)
        report.update(status='PASS', public_motion_check=result)
        raise MotionCheckFinished
    if protocol.get('validation_kind')=='development_deployment':
        directive=protocol.get('development',{}).get('actor_directive')
        if directive:
            if not isinstance(directive,str) or len(directive.encode())>8192:raise ValueError('Development instruction must be bounded UTF-8 text')
            policy.prepare(observation)  # Original public goal first; operator test scope follows it.
            ref=session.evidence('development_operator_instruction',{'text':directive,
                'provided_by':'operator_delegated_deployment_test','scope':'development_only','human_action_guidance':True,
                'observation':observation.extra['evidence_id'],'qualification':'Directed mechanism test, not spontaneous choice or physical evidence'})
            policy._messages.append({'role':'user','content':'DEVELOPMENT OPERATOR INSTRUCTION '+ref['id']+'\n'+directive})
        # A real-scene resource/camera check before any primary/manager request.
        # This host wait never advances the synchronous simulator.
        marker=EXPERIMENT/'RELEASE_MODELS'
        ready={'physics_step':int(environment.sim.sim.current_time_step_index),
            'env_steps':int(environment.take_action_cnt[0]),'observation':observation.extra['evidence_id'],
            'profile':perception.name,'primary_calls':budget.view()['used'],'manager_calls':manager_budget.view()['used']}
        write_once(trace.root/'DEVELOPMENT_READY.json',ready)
        deadline=time.monotonic()+1800
        while not marker.exists():
            if (trace.root/'STOP').exists() or (EXPERIMENT/'STOP').exists():raise RuntimeError('Development startup stopped; no model request sent')
            if time.monotonic()>deadline:raise RuntimeError('Development model release not supplied; no model request sent')
            time.sleep(.2)
        assert int(environment.sim.sim.current_time_step_index)==ready['physics_step'] and int(environment.take_action_cnt[0])==ready['env_steps']
        trace.event('development_models_released',ready)
    step = observation.step
    final_capacity_rejection = object()

    def decide():
        try:
            return policy.act(observation)
        except PrimaryCapacityAtAllowanceBoundary:
            return final_capacity_rejection

    while not environment.is_episode_end():
        if session.action_allowance_low():
            trace.event('allowance_action_boundary',budget.view())
            report['allowance_action_stop']=True
            break
        if (trace.root / "STOP").exists():
            trace.event("operator_stop", {"boundary": "post_observation_before_policy"})
            report["diagnostic_stop"] = True
            break
        chunk = decide_while_frozen(environment,decide)
        if (trace.root / "STOP").exists():
            trace.event("operator_stop", {"boundary": "policy_return_before_execution",
                                         "ignored_call": client.last_attempt_id})
            report["diagnostic_stop"] = True
            break
        if chunk is final_capacity_rejection or getattr(chunk, 'meta', {}).get('trace', {}).get('tool') == 'call_budget_boundary':
            # The last paid turn may have failed explicitly, returned a measurement, or been rejected.
            if not session.action_allowance_low():
                raise RuntimeError('Unverified primary allowance boundary')
            trace.event('allowance_action_boundary', budget.view())
            report['allowance_action_stop'] = True
            break
        from snowball.plans import PlanExecution,execute as execute_plan
        if isinstance(chunk,PlanExecution):
            from snowball.experience.witness_attribution import attach_plan_declarations

            def execute_stage(stage_chunk,stage_observation):
                stage_chunk = attach_plan_declarations(stage_chunk, chunk.plan)
                # Explicit development intervention; never inferred from task truth.
                spec=protocol.get('development',{}).get('tracking_probe',{})
                marker=trace.root/'DEVELOPMENT_TRACKING_PROBE.json'
                if (spec.get('enabled') is True and protocol.get('human_action_guidance') is True
                        and not marker.exists() and len(stage_chunk.actions)>=4
                        and stage_chunk.meta.get('following_stage_count',0)>=1):
                    import numpy as np
                    opened=all(float(np.asarray(stage_observation.state.get(arm+'_ee_joint_state',[float('nan')]))[0])>=.8
                        and all(float(np.asarray(a.data.get(arm+'_ee_joint_state',[float('nan')]))[0])>=.95
                            for a in stage_chunk.actions[:2]) for arm in ('left','right'))
                    if opened:
                        stage_chunk=replace(stage_chunk,meta={**stage_chunk.meta,'development_tracking_probe_after':2})
                        write_once(marker,{'kind':'development_software_detector_intervention','after_actions':2,
                            'source_observation':stage_observation.extra['evidence_id'],
                            'qualification':'Public open-gripper eligibility; no collision/contact injection. Not a natural physical failure.'})
                        trace.event('development_tracking_probe_armed',json.loads(marker.read_text()))
                return execute_chunk(environment,stage_chunk,trace=trace,session=session,
                    capture=capture,observation=stage_observation,call_id=client.last_attempt_id,
                    tracking_limits=policy._arm_step_limits,
                    sample=lambda step:capture(step,expose=False,rgb=False),
                    failure_capture=lambda step:capture(step,expose=True,fault=True))
            observation,stop=execute_plan(policy,chunk.plan,observation,
                session=session,capture=capture,execute_chunk=execute_stage,call_id=client.last_attempt_id,
                execution_ended=environment.is_episode_end)
            if session.last_receipt and session.last_receipt['data'].get('stop_reason')=='development_tracking_probe':
                from snowball.plans import admit
                before_probe_check=environment.take_action_cnt[0]
                try:admit(policy,{'plan_id':chunk.plan['handle']},observation)
                except ValueError as error:
                    trace.event('development_stale_tail_rejected',{'plan_id':chunk.plan['handle'],
                        'reason':str(error),'commands_issued':environment.take_action_cnt[0]-before_probe_check,
                        'observation':observation.extra['evidence_id']})
                else:raise RuntimeError('Interrupted development probe left an executable stale tail')
            step=observation.step
        else:
            if any(action.meta.get('request_stop') for action in chunk.actions):
                stop_trace = chunk.meta.get('trace', {})
                if (stop_trace.get('tool') != 'finish_task' or
                        stop_trace.get('arguments', {}).get('all_required_conditions_supported') is not True):
                    raise RuntimeError('Unrecognized policy stop; execution requires reconciliation')
            played, stop = execute_chunk(environment, chunk, trace=trace, session=session,
                capture=capture, observation=observation, call_id=client.last_attempt_id,
                tracking_limits=policy._arm_step_limits,
                sample=lambda step:capture(step,expose=False,rgb=False),
                failure_capture=lambda step:capture(step,expose=True,fault=True))
            policy.confirm_executed(played)
            policy.observe_execution_tracking(session.last_receipt['data'])
            step += 1
            observation = capture(step, expose=True,
                fault=session.last_receipt['data'].get('tracking',{}).get('status') in ('interrupted','unreached','unknown'))
        if stop:
            if session.stop_requested():report['diagnostic_stop']=True
            break
    trace.event("terminal_pending", {"observation": observation.extra["evidence_id"],
                                    "receipt": session.last_receipt["id"] if session.last_receipt else None})
    from snowball.terminal import finalize
    public_finalization,evaluation=finalize(session,json.loads((trace.root/'manifest.json').read_text()),
        env_steps=int(environment.take_action_cnt[0]),env_limit=environment.step_lim,
        allowance_stop=bool(report.get('allowance_action_stop')),operator_stop=bool(report.get('diagnostic_stop')),
        evaluate=private_evaluation.result)
    report.update(public_finalization)
    report.update(policy_calls=policy.calls,env_steps=int(environment.take_action_cnt[0]),
                  env_step_limit=environment.step_lim,terminal_consolidation_protocol='actor_or_budget_public_v1')
    if evaluation is not None:
        trace.event("evaluation", evaluation, visibility="private")
        report.update(process_score_fields(evaluation))
        report['task_outcome']='PASS' if evaluation['official_success'] is True else 'NEEDS_WORK'
        report['native_terminal_observed']=evaluation['native_terminal_observed']
    else:
        report['task_outcome']='UNKNOWN'
    report['evaluation_protocol']='isolated_first_native_terminal_on_executed_prefix'
    write_once(trace.root/'terminal_checkpoint.json', {
        'report_before_review':report,
        'checkpoint_phase':'after_public_terminal_consolidation_before_final_snapshot',
        'final_observation_ref':session.current_observation['id'],
        'last_receipt_ref':session.last_receipt['id'] if session.last_receipt else None,
        'policy_native_session_id':client.session_id,
        'manager_native_session_id':manager_client.session_id,
        'source_hashes_sha256':hashlib.sha256((trace.root/'source_hashes.json').read_bytes()).hexdigest(),
        'qualification':'Physics and terminal inference have ended; private evaluation is for report recovery only, never model input.'})

except MotionCheckFinished:
    pass
except BaseException as error:
    import traceback
    report.update(status="NEEDS_WORK", error_type=type(error).__name__)
    report.setdefault('task_outcome','UNKNOWN')
    # Never echo an SDK exception or a whole request, which could include credentials.
    trace.event("run_failure", {"error_type": type(error).__name__, "frames": [
        {"file": frame.filename, "line": frame.lineno, "function": frame.name}
        for frame in traceback.extract_tb(error.__traceback__)]})
    if session is not None and session.last_receipt is not None:
        trace.event("terminal_pending", {"reason": "exception_no_automatic_extra_request",
            "receipt": session.last_receipt["id"],
            "observation": session.current_observation["id"] if session.current_observation else None,
            "post_observation_status": ("available" if session.current_observation and
                session.current_observation["data"].get("after_receipt") == session.last_receipt["id"] else "missing")})
    if isinstance(error,BudgetExhausted):report['allowance_exhausted']=True
    print(f"[SNOWBALL] failure: {type(error).__name__}; inspect local evidence", flush=True)
finally:
    if session is not None and session.witness_timing is not None:
        session.witness_timing.close(budget.view()['used'])
    if policy is not None:
        write_once(trace.root / "policy_transcript.json", policy.transcript())
    transport = client.summary() if client else {
        'transport': models['primary'].backend, 'model_attempts': 0, 'cli_invocations': 0,
    }
    management_transport = manager_client.summary() if manager_client else {
        'transport': models['manager'].backend, 'model_attempts': 0, 'cli_invocations': 0,
    }
    report['call_allowance']=budget.view()
    report['budget_role']='policy'
    if session is not None:
        from snowball.contracts import current_contract
        report['public_task_contract_id']=current_contract(session)
        report['operator_clarification_refs']=list(session.contract_amendments)
        report['operator_clarification_note']='Public requirement amendments only; preserve original evaluator. Assistance is explicitly identified, not silently counted as unassisted.'
    report['manager_call_allowance']=manager_budget.view()
    report['management_transport']=management_transport
    if not diagnostic_only and session is not None and session.current_observation is not None:
        from snowball.episodes import close
        termination='operator_stop' if report.get('diagnostic_stop') or session.stop_requested() else 'run_exception:'+report.get('error_type','closed_before_terminal_review')
        try:
            close(session,json.loads((trace.root/'manifest.json').read_text()),transport,management_transport,
                  budget.view(),manager_budget.view(),termination=termination)
            report['episode_archive_status']='PASS'
        except Exception as archive_error:
            report['episode_archive_status']='NEEDS_WORK';report['status']='NEEDS_WORK'
            trace.event('episode_archive_failure',{'error_type':type(archive_error).__name__,
                'qualification':'Archive did not pass verification; no inference/action retried. Preserve original failure, ledgers and snapshot.'})
    report['total_cli_invocations'] = transport.get('cli_invocations', 0) + management_transport.get('cli_invocations', 0)
    report['total_model_attempts'] = model_attempts(transport) + model_attempts(management_transport)
    report.update(model_transport=transport, model_policy_test=model_attempts(transport) > 0, knowledge_revision=store.revision,
                  wall_seconds=time.monotonic()-started,
                  sources_unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha
                                        for p,sha in source_hashes.items()))
    if not report["sources_unchanged"]:
        report["status"] = "NEEDS_WORK"
        report["source_changed"] = True
    if not diagnostic_only:
        report['final_memory']=store.freeze(trace.root/'final_memory.sqlite')
    write_once(trace.root / "report.json", report)
    for model_client in (client, manager_client):
        close_client = getattr(model_client, 'close', None)
        if close_client is not None:
            close_client()
    store.close()
    retrieval_index.close()
    if environment is not None:
        environment.close()
    app.close()
