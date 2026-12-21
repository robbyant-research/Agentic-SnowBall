# Deploy SnowBall on a real robot

Use SnowBall to give your policy access to previous executions. Keep your existing robot host in charge of the hardware. This guide covers the interface between the two, from the first read-only observation to stopping and resuming a session.

**Start here if you have your own robot stack.** You can use the Python memory interfaces directly. This path requires neither RoboDojo nor XPolicyLab. For the simulator and paper experiments, see the [reproduction guide](reproduction.md).

| Component | Responsibility |
| --- | --- |
| Your robot host | Time-align sensor data, own control authority, plan and monitor motion, stop the robot and report what ran. |
| Your inference code | Read the current instruction, observations and applicable cases. Propose one goal or abstain. |
| SnowBall | Record evidence, retrieve cases and preserve a versioned experience library across sessions. |
| [Offline interface check](../examples/real_robot/check_adapter.py) | Exercise the data flow with synthetic feedback. It has no hardware driver, model client or live mode. |

[Offline check](#1-check-the-memory-path-offline) · [Robot interface](#2-define-the-robot-boundary) · [Model integration](#3-connect-your-model-in-read-only-mode) · [Execution](#4-bind-a-proposal-to-one-execution) · [Memory](#5-carry-evidence-into-the-next-session) · [Commissioning](#6-bring-up-stop-and-resume) · [Other controllers](#other-control-interfaces)

For a physical installation, follow the manufacturer's commissioning procedure and the risk assessment for the complete cell, including the end effector. Have a qualified integrator validate protective functions and stopping behavior independently of Python, network access and model responses. See [OSHA's overview of industrial robot systems and safeguards](https://www.osha.gov/otm/section-4-safety-hazards/chapter-4).

## 1. Check the memory path offline

From the repository root on Linux or WSL with Python 3.11+, use the environment from [Quickstart](../README.md#quickstart) or create one here.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
python examples/real_robot/check_adapter.py
```

Expected output

```text
Recorded one synthetic echo and sealed its evidence.
Recalled: The synthetic loopback reported the same tool pose and jaw gap in both samples.
Abstained. No second request.
```

The first call sends the synthetic host its own measured state. The host echoes the state with a later timestamp. The check compares both samples, records a conditional case and seals the store. A fresh session retrieves the case and deliberately sends nothing. This checks the software handoff. It provides no evidence of real reachability, calibration or model quality.

To inspect the evidence, run the check again with a **new** output directory. The default run uses temporary storage.

```sh
python examples/real_robot/check_adapter.py --output adapter-trace
python - <<'PY'
import json
from pathlib import Path

for name in ("record", "recall"):
    for path in sorted((Path("adapter-trace") / name / "events").glob("e*.json")):
        event = json.loads(path.read_text())
        print(event["id"], event["kind"], event["payload"].get("request_id", ""))
PY
```

In `record`, find the observation before the proposal. The proposal and receipt share a request ID. The next observation links back to the receipt through `after_receipt`. In `recall`, look for `experience_query`, the retrieved reference in `lookup_lead` and a final `abstained`. Keep these synthetic traces separate from real data.

## 2. Define the robot boundary

Implement two operations in your existing host. The type names below belong to the [example](../examples/real_robot/check_adapter.py). They are ordinary Python types you can map to local calls or messages.

```text
observe() -> Observation
execute_if_current(request_id, basis, goal) -> Receipt

Observation   epoch, sequence, captured_ns, arms
Target        arm, xyz_m, wxyz, opening_m
Receipt       request_id, status, completed_ns, after
```

`basis` is the exact observation used for inference. The host associates it with the corresponding robot state and sensor samples. In `Observation.arms`, each `Target` holds **measured** values. In a proposal, it holds **requested** values. Never populate the former by copying the latter.

### Agree on coordinates before connecting inference

| Field | Convention in the check | What to verify on your robot |
| --- | --- | --- |
| `arm` | Stable string, unique within the observation | Match each identifier to a physical controller, tool and calibration. Keep it stable across restarts. |
| `xyz_m` | Absolute tool center point (TCP) in a shared right-handed world frame, in metres | Confirm the base-to-world transform for each arm. Identify which point the driver reports and which point it commands. |
| `wxyz` | Unit quaternion rotating tool coordinates into world coordinates, scalar first | Convert the driver's ordering and rotation direction at the boundary. Check a known non-identity rotation. |
| `opening_m` | Total distance between jaws, in metres | Distinguish full gap from per-finger travel, encoder counts, force and normalized commands. Verify the sign and calibration. |
| `epoch` | Host-issued control generation | Invalidate on takeover, reset, control loss or changes to the active configuration. Prevent reuse across restarts. |
| `sequence`, `captured_ns` | Increasing sample ID and capture time on the host's monotonic clock | Map device timestamps to the host time base. Check image/state skew and age at capture and again before dispatch. |

For a driver that reports flange pose, use the calibrated transform `T_world_tcp = T_world_flange @ T_flange_tcp`. Here `T_a_b` maps coordinates from frame `b` into frame `a`. If the driver accepts flange targets, convert back with `T_world_flange = T_world_tcp @ inverse(T_flange_tcp)`. A driver that already reports and accepts TCP poses needs no second offset.

The example records `canonical_state.coordinate_contract` with an ID, world frame, units and `flange_to_action_translation_m`. Each arm carries `action_pose_world_m_wxyz` and named `action_dimensions`. The [compact body reader](../research/snowball/state.py) assumes a shared local translation and aligned flange and action axes. The fixture uses zero because its two origins coincide. For a rotated tool frame or different offsets per arm, retain the full calibrated transforms and adapt the state conversion and reader before relying on derived flange values. Change the contract ID when its meaning changes.

**Read-only acceptance check.** With dispatch disconnected, compare reported TCP poses and jaw gaps against trusted controller readings at several known configurations. Round-trip driver state through your conversion in both directions. A round trip alone can hide a consistently wrong frame. Compare against an independent reference as well.

### Add sensors and multiple arms

For vision, pair each frame with the measured state at exposure. Carry the camera ID, capture time, calibration version and a frame reference alongside the observation. Decode and validate the frame before inference. Reject stale, missing or unsynchronized inputs using limits validated for your installation. The check only exercises telemetry. Its `rgb_only` profile disables depth requirements and supplies no image.

A single arm produces a one-element tuple. For multiple arms, capture all measured states together and include every arm in collision checks. Each call here addresses one arm. For coordinated motion, use a group goal with a shared basis, one coordinated plan and per-arm feedback. Independent calls do not guarantee synchronization.

## 3. Connect your model in read-only mode

Create a [RunTrace](../research/snowball/trace.py), a [MemoryStore](../research/snowball/memory.py) and a [MemorySession](../research/snowball/session.py) for the episode. Use a unique trace directory name. Record `known_config` before the first observation. Supply your own task identifier, perception profile and dependency versions for the body, tool, cameras and planner. Include any other versions that affect interpretation, such as calibration and execution settings.

Start with the model process unable to dispatch commands. Log what it would request. The following **integration pseudocode** uses the example's `record` helper. Your application supplies the host, configuration, instruction, retrieval question, model, case selection and output parser.

```python
import json
from snowball.memory import MemoryStore
from snowball.session import MemorySession
from snowball.trace import RunTrace
from examples.real_robot.check_adapter import record

def infer(frame, cases):
    views = images_for_sample(frame.epoch, frame.sequence)
    context = select_applicable(cases, frame)
    answer = model(instruction, views, frame.arms, context)
    return parse_target_or_abstain(answer)

trace = RunTrace(new_trace_dir, {"source": "read_only"})
store = MemoryStore(working_db)
try:
    session = MemorySession(trace, store, task=task_id, dependencies=versions,
                            perception_profile="rgb_only")
    session.evidence("known_config", {"coordinate_contract": contract})
    frame = host.observe()
    record(session, frame, contract, instruction=instruction)
    answer = json.loads(session.query_experience({"question": question, "level": "case"}))
    if "records" not in answer:
        raise RuntimeError("Check the retrieval result before continuing")
    proposal = infer(frame, answer["records"])
    log_for_review(proposal)
finally:
    store.close()
```

Use absolute `Path` values for `new_trace_dir` and `working_db`. The import from `examples` assumes the checkout root is on the Python path. The installed wheel contains `snowball` only. Keep a session open for the episode, replacing the single read above with your decision loop once validated.

Pass a question about the current decision. An empty list is a normal first run. A failed lookup needs explicit handling. Inspect each record's conditions, dependencies and `applicability` before using it. Check for changed or unknown dependencies and different or unknown conditions. A previous pose belongs to its recorded frame and scene. Recompute the goal from fresh measurements.

Parse the response into a single typed target or `None`. Reject malformed, ambiguous or non-finite output. The model cannot assign control authority, issue a request ID, declare execution complete or change controller limits. If it proposes a sequence, preview it through the host without dispatch. A preview can become stale while the model is thinking.

## 4. Bind a proposal to one execution

Follow [`step()`](../examples/real_robot/check_adapter.py) for the order of operations. Its loopback host only accepts an echo of the current synthetic sample. Your live host must implement the remaining checks within its own control path.

1. **Reserve one request ID.** Record the ID, input observation, requested goal and case references. Keep one request in flight. The host must detect duplicate IDs even after a lost reply.
2. **Plan from measured state.** Check the active tool, joint and workspace limits, path, obstacles and other arms. Apply the host's configured motion and tool limits. Record any difference between the proposed and accepted command.
3. **Recheck at dispatch.** In the same control path that sends the command, verify operator enable, current ownership, epoch, deadline, start-state agreement, plan validity and controller readiness. Invalidate pending plans on any change. Keep interlocks, watchdogs and stop handling independent of inference.
4. **Wait for host feedback.** Queue acceptance means the request was received. Report `completed` only after the host confirms completion. Capture a fresh observation after completion, with the same epoch and arm set, a larger sequence number and `captured_ns > completed_ns`.
5. **Decide again from evidence.** Match the request ID before associating a reply. Compare measured state with the accepted command. Evaluate the task outcome separately using the appropriate sensors.

| Feedback | Next action |
| --- | --- |
| Policy abstained | Send nothing. Request a new observation or operator review. |
| Host rejected the request | Log the reason. Resolve it and acquire a fresh basis before replanning. |
| Only part ran | Preserve the executed prefix and measured state. Discard the remaining plan. |
| Timeout, disconnect or wrong ID | Suspend dispatch. Reconcile against the host's command log and actual state. A missing reply can follow real movement. Never retry blindly. |
| Completed, but the next observation is stale or missing | Retain the receipt. Leave the outcome unresolved and withhold the case. |

The check stops on partial or uncertain execution. A live host should retain its own command history so an application restart cannot turn an unresolved request into a duplicate.

## 5. Carry evidence into the next session

Keep the observation before execution, the matched receipt and the subsequent observation linked by their event IDs. Store the actual executed count and feedback. A proposal, model prediction or successful plan cannot substitute for a receipt.

- **Raw evidence.** Use `session.evidence(kind, payload)` for the facts available at each step. Store only approved sensor data. Keep credentials and private controller configuration out of traces.
- **Conditional cases.** The offline check calls `store.submit` with a predefined telemetry claim after comparing the two synthetic samples. For real data, review each claim against its sources and conditions. Use the [memory manager](../research/snowball/manager.py) if you integrate a separate model for this role. A receipt alone cannot establish a physical effect or a reusable rule.
- **Handoff.** Seal a reviewed working store with `store.freeze(snapshot)`. Keep the SQLite file, its companion manifest and the original evidence files at their referenced paths. Open a fresh working copy with `MemoryStore.fork_snapshot(snapshot, new_path)`. Use a new trace and current dependency versions for each session.
- **Fixed-library evaluation.** Start every trial from the same sealed snapshot. Keep trial writes isolated and do not promote them into the next trial.

## 6. Bring up, stop and resume

| Stage | Check before advancing |
| --- | --- |
| Offline | Run the interface check. Verify the receipt links and retrieval in the second session. |
| Recorded inputs | Replay timestamped data without a command channel. Exercise invalid targets, missing sensors and configuration changes. |
| Live observation | Compare the synchronized state and camera views with the controller. Inspect proposals with dispatch disabled. |
| Host preview | Confirm the intended arm, frame, tool, path and limits. Test takeover during inference, stale plans, lost replies and duplicate IDs with motion inhibited. |
| Supervised commissioning | After site approval and independent safeguard checks, have the operator authorize a single host-controlled request under the site's commissioning procedure. Inspect the receipt and post-action state before enabling further decisions. |

**Stop.** Use the host's stop procedure for the situation. Revoke command authority, invalidate the epoch, discard queued proposals and confirm the physical state with the controller. Preserve unresolved requests. Closing a Python process gives no assurance that an accepted command has stopped.

**Resume.** Resolve outstanding IDs and verify the tool, calibration, sensor health and measured state. Require fresh authorization, a new epoch and a new observation. Discard any pre-interruption model response. If the configuration changed, review memory applicability before planning again.

## Other control interfaces

| Existing host | Adaptation |
| --- | --- |
| Joint position control | Keep inverse kinematics, joint order, units, branch choice and trajectory validation in the host. Record the accepted joints and measured TCP separately. |
| Relative pose control | Declare the delta frame and multiplication order. Resolve the delta against its original measured basis exactly once. Discard it if that basis expires. |
| Velocity or impedance control | Use a bounded, host-supervised primitive with termination conditions. Keep the real-time loop and watchdog on the controller. |
| Suction or other tools | Replace jaw width with a typed tool request and measured feedback. Version the tool and its interpretation. Avoid encoding unavailable measurements as zero. |

## Troubleshooting

| Symptom | First thing to inspect |
| --- | --- |
| Poses look plausible but the endpoint is displaced | Check millimetres versus metres, flange versus TCP, quaternion order and whether an offset was applied twice. |
| A fresh image is paired with an old arm state | Compare capture timestamps on the same clock. Arrival order can differ from capture order. |
| Every request expires | Measure sensor, inference and planning latency separately. Reobserve and replan if the basis has expired. |
| A case is missing after restart | Check the snapshot manifest, source paths, task context, dependency versions and the result of case submission. |
| Simulation imports appear in a hardware integration | Start from the memory interfaces used by the offline check. The RoboDojo episode runner and simulator-specific planning helpers have separate dependencies. |
