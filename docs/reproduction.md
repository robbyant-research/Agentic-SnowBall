# Reproduce a SnowBall run

## Verify a fresh installation

Build the wheel and install it in a Python 3.11 virtual environment. Run the commands from a temporary directory to verify that the installed package supplies its own presets and example.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip wheel --no-deps --wheel-dir dist .
python -m pip install dist/snowball_robotics-*.whl
cd "$(mktemp -d)"
snowball demo
printf '{}\n' > draft.json
snowball configure draft.json api.json
snowball configure draft.json cli.json --transport codex_cli
```

The demo should print a snapshot SHA-256 and three event IDs in observation, receipt, observation order. The two configuration commands write role settings with `model_transport` set to `openai_responses` and `codex_cli`, respectively. Both write `"decision_learning": true` for the empty draft. Set the flag to `false` in the draft for a control. A runnable experiment also supplies the layout, asset and memory inputs below. [Demo implementation](../research/snowball/experience/demo.py) · [Bundled presets](../research/snowball/transport/presets)

### Derive body endpoints when importing a public archive

An importer can call `snowball.experience.archive_body.index_projected_body` on its working library after registering the archived observations and receipts. Supply the original public event ledger and its pinned SHA-256, the projected run ID, and the exact original-to-archive event ID map. The index links the recorded source configuration, before and after measurements, and executed command references. Freeze the working library with `MemoryStore.freeze` after indexing. The usual `query_body_history` tool can then retrieve those endpoints when the embodiment matches. Their applicability still depends on the receiving observation. [Archive indexing API](../research/snowball/experience/archive_body.py) · [Snapshot methods](../research/snowball/memory.py)

The optional `view: "action_transition"` argument to `query_body_history` returns the before and after measurements in the recorded action coordinates. It keeps the same matches and receipt IDs as the endpoint view. If an older record lacks the verified coordinate data, the result supplies its ordinary endpoint and marks the transition unavailable. [Body history query](../research/snowball/body_index.py)

With original actor observation retrieval enabled, an exact archived episode query may return `original_actor_observation_navigation` when the ordinary answer and the archived statement exceed the combined byte allowance. Pass its `continuation` to `query_experience` to read the statement and its exact receipt reference. The reader checks the original task contract, physical configuration and visible source frontier when resolving the token. [Original observation reader](../research/snowball/experience/actor_history.py)

An automatic answer to the actor's own next-experience question may include `original_actor_observation` or the compact `original_actor_observation_continuation`. The continuation uses the same `query_experience` parameter. The existing knowledge answer and the handle for its remaining candidates retain their own fields. [Automatic delivery](../research/snowball/experience/actor_delivery.py)

For a comparison of exact selection and automatic text search, enable `"exact_next_knowledge": true` in a new protocol. When the actor ends its own next-experience question with `Retrieve <knowledge ID>.`, the automatic reply reads that one ID at the visible frontier. The usual statement budget, applicability qualifiers and typed continuation apply. A missing ID is reported as unavailable. [Next-decision retrieval](../research/snowball/experience/actor_delivery.py)

## Configure the host paths

SnowBall uses the same host path settings in the coordinator, launcher and episode runner. Export them in the shell or service that starts the coordinator. A separate SnowBall checkout supplies its own runner and archives its source under `sources/snowball/` in the run.

| Environment setting | Contents | Reference value |
| --- | --- | --- |
| `SNOWBALL_DEPLOYMENT_ROOT` | RoboDojo checkout, policy server YAML and planner overlay | `/srv/snowball/robotics` |
| `SNOWBALL_DATA_ROOT` | Python environments, task assets and run output | `/var/lib/snowball` |
| `SNOWBALL_CUDA_HOME` | CUDA toolkit directory | `/usr/local/cuda-12.8` |
| `SNOWBALL_GPU_LEASE_ROOT` | Shared lock directory for all studies using the host's GPUs | `/var/lib/snowball/runtime/gpu_episode_leases` |

Use absolute paths that exist on your host. If several studies use the same GPUs, give them the same lock directory even when their data roots differ. On an existing deployment, use its established lock directory so the old and new coordinators share the same leases.

For Codex CLI, the native process launch state is stored under the selected Codex home. Set `SNOWBALL_CLI_DISPATCH_ROOT` to its existing absolute state directory when sharing the same native launch queue across deployments.

```sh
export SNOWBALL_DEPLOYMENT_ROOT=/srv/snowball/robotics
export SNOWBALL_DATA_ROOT=/mnt/robot-data/snowball
export SNOWBALL_CUDA_HOME=/opt/cuda-12.8
export SNOWBALL_GPU_LEASE_ROOT=/srv/snowball/gpu-episode-leases
```

## Prepare a RoboDojo experiment

The reference deployment uses Linux x86-64, Python 3.11, Isaac Sim 5.1 and CUDA 12.8. Check the driver and vendor extension versions against the frozen experiment manifest. The deployment root contains `RoboDojo/`, `demo_server.yml` and `artifacts/body_collision_candidate/original_padding/curobo.yml`. [Launcher](../run_research.sh) · [Planner configuration binding](../research/run_episode.py)

| Dependency | Where to verify the pinned inputs |
| --- | --- |
| RoboDojo and XPolicyLab | [Public policy patch, exact revisions and offline tests](../integrations/xpolicylab/README.md). Record the patched file hashes for a new study. |
| IsaacLab and cuRobo | The revisions and local planner configuration in the deployment bundle and experiment's `HARNESS.json` |
| Isaac Sim and Kit extensions | The experiment's extension manifest and vendor installation |
| Simulation, policy and CPU encoder environments | `venv`, `policy_venv` and `retrieval_probe_venv` under the data root, with each environment's versions verified independently |
| Local text encoder | The model and package digests in [retrieval_encoder.json](../research/snowball/retrieval_encoder.json) |
| Layouts, task assets and starting snapshot | The study's pinned layout order and asset manifests, and the sealed SQLite file with its manifest |

For a new study, apply the [SnowBall policy patch](../integrations/xpolicylab/README.md) to XPolicyLab under `RoboDojo/`. An unmodified upstream checkout lacks the research session and path validation hooks. The patch can be tested independently of the simulator.

Exact replay still depends on the restricted reference deployment and historical layout manifests. The patch does not supply `demo_server.yml`, the ARX X5 planner configuration, assets or frozen environments. Verify all staged files against the experiment's original manifest. A public adapter build has a different source fingerprint. [Release provenance](../RELEASE.json)

1. From the SnowBall checkout, verify the source with `sha256sum -c SOURCE_SHA256SUMS`.
2. Stage the experiment's `HARNESS.json`, `LAYOUTS.json`, `LAYOUT_FILES.json`, ordered task assets and initial or prior sealed memory. The multi-task and repeated-task coordinators read their respective asset manifests. When preparing a reproduction on another host, pin the staged paths and verify the underlying bytes with the original manifests. Preserve the perception profile, native step limits and per-role call limits.
3. For a new experiment, run `snowball configure draft.json PROTOCOL.json` before freezing its protocol and hashes. This writes a new file. A historical frozen protocol without `model_transport` uses CLI settings. A historical frozen protocol without `decision_learning` keeps decision learning disabled. [Provider settings](architecture.md#model-transports)

Configure the official API credential through `OPENAI_API_KEY` or `OPENAI_API_KEY_FILE`. Keep it outside the experiment directory. The Responses setting stores response-chain state with the provider and sends approved RGB and experience inputs. Use a project with data controls appropriate for those inputs.

To choose a different model for one role, set its model ID and options in the draft before running `snowball configure`. The following primary role uses a pinned vision model without a reasoning setting. The manager uses the default preset.

```json
{
  "primary": {
    "model": "gpt-4.1-mini-2025-04-14",
    "effort": null,
    "service_tier": "default"
  }
}
```

### Select another API transport

For a compatible Chat Completions endpoint, choose `chat_completions` and specify `api.base_url` through the version prefix, `api.credential_env`, and the model ID. Set `api.reported_model` if the endpoint reports a qualified model name. Supply the credential through the selected environment variable or its `_FILE` counterpart. The role uses the endpoint's default service tier.

Set `api.inline_stream` to `true` when the endpoint supports a complete Chat Completions event stream with structured output and usage. Inspect the archived acceptance and terminal metadata before treating a streamed tool as committed. The stream sends the full public history by default.

Set `api.prune_old_images_to_fit` to `true` with an explicit `api.max_request_bytes` to bound repeated historical JPEGs on a Chat role. The request keeps its latest image packet and retires earlier packets only as needed to fit the configured limits. Each omitted packet has a marker beside its original references. This option changes model-visible image context, so record it in experiment comparisons.

Set `api.compact_host_json_to_fit` to `true` with an explicit `api.max_request_bytes` on a Chat role to remove whitespace outside JSON strings from structured host inputs when the normal request exceeds the byte limit. This happens after any configured historical image pruning. The invocation and delivery records include the uncompacted request digest and size. Archive verification reconstructs the exact submitted bytes from the public inputs. If the resulting request still exceeds a limit, the client stops before dispatch. [Chat wire format](../research/snowball/transport/chat_wire.py) · [Archive verification](../research/snowball/transport/history_archive.py)

Set `manager.api.evidence_max_images` to a smaller number when an endpoint needs smaller evidence pages. The manager receives whole groups in selector order and can ask for the remaining selectors through the same tool. A receipt group that exceeds the image allowance yields a read error with its exact source IDs. The original evidence files remain available through the same visibility rules. Keep the page allowance fixed across comparison arms.

```json
{
  "primary": {
    "transport": "chat_completions",
    "model": "example-vision",
    "effort": "medium",
    "api": {
      "base_url": "https://chat.example/v1",
      "credential_env": "SNOWBALL_GATEWAY_KEY",
      "reported_model": "vendor/example-vision"
    }
  }
}
```

Choose `anthropic_messages` for a model supporting the Messages structured output contract. Set the exact response model ID and supply `ANTHROPIC_API_KEY` or `ANTHROPIC_API_KEY_FILE` for the first-party endpoint. Confirm that the chosen model accepts the requested effort and output window. Both transports accept `api.max_output_tokens` and optional request size limits. Set `api.max_request_images` to the model's limit. The first-party Messages API documents 100 images for models with a 200k-token context window. `api.max_request_bytes` caps the entire body. Check context occupancy separately for the selected model. Messages resends earlier images on each turn. [Anthropic structured output](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) · [Anthropic request limits](https://platform.claude.com/docs/en/build-with-claude/vision#request-limits)

For a Chat Completions gateway that reports more than one documented spelling for the same requested model, pin those exact additional names in `api.reported_model_aliases`. The request uses the configured model ID. The native ledger keeps the exact spelling returned by the provider. Streaming checks that the response ID and returned model stay constant for all chunks. [Chat reply verification](../research/snowball/transport/chat_wire.py)

Set `api.native_tool_calls` to `true` per role on a Chat endpoint that supports function calling. Also enable `api.inline_stream` when the endpoint supports streaming function calls. The request supplies the frozen tool definitions once in `tools` and accepts a single complete function proposal. The next request links the exact public result to the provider's tool-call ID. Archived host attempts retain their own IDs for receipts and budget accounting. Verify image-bearing continuation for each configured model before starting a study. [Native function replies and receipts](../research/snowball/transport/chat_functions.py)

## Archive original actor observations

For a registered research comparison of delivery timing, set `development.witness_timing` to `immediate` or `deferred` with native Chat function calls, a public source archive and process scoring disabled. The actor chooses its first eligible historical body read. The deferred arm queues that original packet until the next physical-tool attempt or three further primary requests. Terminal stops end the window. Both arms keep the manager for terminal review. Evaluate these research arms separately from ordinary episodes. [Timing comparison implementation](../research/snowball/experience/witness_timing.py)

Set `"archive_actor_observations": true` in an experimental `PROTOCOL.json`. At the end of execution, SnowBall records the actor's original public wording alongside the matching observation and positive action receipt. It verifies the request, image identity and transport-specific history before accepting the link. When the host captures a fresher view before execution, the archive identifies both the original decision view and the receipt's pre-execution view.

The archive can also include earlier planner feedback at the same physical start. The planner must have executed zero controls, and the next accepted native input must contain the exact feedback reference as a tool result. The archive links that input to the later positive receipt and original actor wording. A planner refusal describes that attempt. Current observations determine whether the material applies elsewhere. [Planner feedback provenance](../research/snowball/experience/planner_feedback.py)

The terminal manager can request this wording by receipt with `read_actor_observations`. The record identifies the exact native response and images that were available to its author. Use the ordinary `read_evidence` tool to obtain physical evidence or publication authority. The successor episode inherits the archive through the normal SQLite snapshot. [Archive implementation](../research/snowball/experience/actor_observations.py)

### Recover observations from earlier closed episodes

For a sealed snapshot that predates actor observation archiving, provide the original run directories and a separate output path. Each selected run must have closed normally, and its original snapshot and public trace must match the episode chain carried in the input.

```sh
snowball recover-actor-observations final_memory.sqlite memory_with_observations.sqlite \
  --runs-dir /var/lib/snowball/runs --run previous_episode
```

Repeat `--run` for other closed sources. The resulting snapshot retains the original episode chains and accumulated cases, knowledge and decision records. Recovered notes follow the same public contract, configuration and evidence frontier checks as observations archived at episode end. They carry original actor wording and execution evidence. Recovery runs locally without model requests or simulation. Use the output file and its manifest as a separately pinned input when preparing a new experiment. [Recovery implementation](../research/snowball/experience/observation_recovery.py)

Add `--include-assessments` to recover the actor's original completion statement and uncertainty when it can be verified against the native response, source observation and zero-control stop. The new snapshot keeps these statements alongside their original episode chains. An exact episode detail request under the matching public contract can retrieve them. The statements express the actor's judgment. A resource limit or an unavailable native response produces no assessment. [Assessment recovery](../research/snowball/experience/assessment_recovery.py)

Set `"retrieve_actor_observations": true` to include one matching original note with a question the policy asks about a selected episode or queues for the next decision. Retrieval uses the source frontier, public contract and recorded perception and execution identities. The original wording and receipt must fit the ordinary response budget. [Retrieval implementation](../research/snowball/experience/actor_history.py)

Set `"actor_continuations": true` alongside `archive_actor_observations` to keep a short sequence of subsequent verified actions with each exact signed observation. Within the same public dialogue, SnowBall follows up to two executed receipts and keeps intervening planner refusals that were delivered to the original actor. The subsequent actor's own wording and observation are included when available. Evidence IDs abbreviated in the continuation refer to the source episode in the original note. The same flag enables delivery with an eligible actor lookup or an exact management read whenever the complete sequence fits. Each read keeps its existing evidence permissions. [Continuation archive](../research/snowball/experience/actor_continuations.py)

Set `"case_alternate_observation": true` with `retrieve_actor_observations` to compare the next ranked distinct receipt in an empty case reply. SnowBall includes the alternate's original note and any stored continuation when both fit after the original reply. A declaration can cite either delivered note by its receipt. The experiment flag defaults to false. [Case observation readout](../research/snowball/experience/actor_history.py)

## Empty-library preparation

Set `"empty_library_preparation": true` in an experimental episode protocol to use the standard preparation renderer with an empty experience library and fresh call ledgers. The public reset observation, configuration and task contract must be the only registered evidence. The trace records a preparation digest without creating a manager publication or debiting a call. Episodes with inherited evidence, knowledge, case material or an active clarification use normal preparation. The next review or terminal learning request uses the configured manager and its actual remaining allowance. Compare this setting with the ordinary flow to measure its effect on total usage and task results.

## Read a frozen archive of public actor observations

A research episode can use a prepared public source library with its companion witness index. Set `source_archive.index` to the index path relative to the experiment and `source_archive.sha256` to the frozen index digest. The index identifies the input snapshot by SHA-256, every enrolled source by its unamended task contract, and the physical dependencies of the source observations. Enable `decision_learning` for the episode so it has access to the normal episode-level query. The source library starts with archived observations and receipts. Its claims, reusable knowledge, decision questions and publication groups must be empty for this preparation path. Initialize ordinary accumulating runs with their normal preparation. [Archive validation](../research/snowball/experience/source_archive.py)

The actor can inspect a selected source episode or a stage or receipt offered in that same verified conversation. It receives the original author statement or asks for exact public body readouts and before/after RGB. The body and RGB views bind to the registered receipt and its observation endpoints. Optionally set `source_archive.observations` to `directory` to list stage handles before delivery or `source_archive.case_stages` to `pointer` to return handles in an otherwise empty case query. The default views deliver chronological source observations and complete stage packets when they fit the read budget. These reads are available with the audited inline Responses, Chat Completions, Messages and Codex CLI transports. [Archive reads](../research/snowball/experience/witness_access.py)

A delivered source page authorizes the exact receipt IDs it names. The actor can use a stage handle for a body or RGB read when that stage has one authorized receipt. For a stage with several receipts, the actor selects the required receipt. [Receipt authorization](../research/snowball/experience/witness_access.py)

With a public source archive enabled, an actor can optionally declare `observed_interval_basis` on a move, hold, plan proposal or approval. SnowBall verifies that the exact complete witness reply is present in the retained native input. A directory entry alone is insufficient. RGB declarations require the exact frames on the current input. Direct actions and cached plan receipts carry the verified reference without changing their commands. A later plan window can cite what informed that approval and retains any verified declaration from the original proposal. These records describe the actor's own account of its choice. [Attribution validation](../research/snowball/experience/witness_attribution.py)

When a receiving deployment has a different execution hash, `source_archive.receiving_replays` can point to frozen public receipt replay reports as relative `path` and `sha256` pairs. Use this option for a scoring-disabled research episode with the same task contract, body, cameras, depth and planner. The reports must identify one receiving execution with the same parameters and successful comparisons at recorded public measurements. Source replies identify both execution hashes. The actor still decides applicability from new public observations. [Replay scope checks](../research/snowball/experience/archive_scope.py)

## Enable RGB relative depth

In the episode Python environment, install the optional dependencies and populate its model cache before freezing a new protocol.

```sh
python -m pip install '.[depth]'
python -c 'from snowball.vision.relative_depth import RelativeDepthEstimator; RelativeDepthEstimator()'
```

Set `"perception_profile": "rgb_relative_depth"` in the draft protocol and stage an empty snapshot or a sealed snapshot from the same profile and model revision. Use a retrieval cache for that experiment. At startup the episode loads the pinned assets from its local cache and verifies their SHA-256 digests. The actor receives the `compare_relative_depth` tool for ordinal estimates within individual RGB frames. [Perception boundary](architecture.md#optional-estimates-for-rgb-input)

For DA3 Mono Large, install the pinned upstream Depth Anything 3 API in the episode environment. Populate the cache with `python -c 'from snowball.vision.da3_depth import MonocularDepthEstimator; MonocularDepthEstimator()'` and select `"perception_profile": "rgb_relative_depth_da3"`. This profile takes an independent memory snapshot. The actor receives the same within-frame ordinal result format. [Upstream API revision](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4)

## Learn screen direction with a fixed RGB camera

Install `snowball-robotics[vision]` or run `python -m pip install '.[vision]'` from the source checkout. Use an RGB-only profile and add the mounted camera's observation name to the draft protocol.

```json
{
  "perception_profile": "rgb_only",
  "screen_direction_camera": "cam_head"
}
```

Keep the camera fixed relative to the robot across episodes. SnowBall stores public receipt and image pairs during normal closure. For the current observation, provide `translation_m` to `predict_screen_direction` for an image direction or `desired_direction_uv` for a unit direction in the recorded action frame. A reverse estimate requires support along two screen axes. The result records the arms and radius of the history it used. Use the current image, choose a displacement and pass any subsequent action through ordinary motion admission. [Direction query](../research/snowball/vision/screen_direction_tool.py)

For an inverse query, the actor can also supply `grasp_uv` as two full-image integers marking the visible jaw centre. SnowBall follows the mark backwards through up to eight consecutive confirmed motions of that arm ending at the requested observation. It needs at least four mutually consistent receipts. A missing frame, broken chain or weak visual track can leave insufficient history. The evidence records each source receipt, image hash and tracked endpoint. [RGB tracking](../research/snowball/vision/screen_history.py)

Mark the jaw centre only when it is visible in the image. A point on the wrist or a held object can also yield a consistent track. [Direction query](../research/snowball/vision/screen_direction_tool.py)

For older episodes already carried in a sealed lineage, the original public archives can supply examples for a fresh RGB memory. Choose the fixed camera and the sealed source runs that recorded it.

```sh
snowball recover-screen-motion final_memory.sqlite rgb_motion_seed.sqlite \
  --runs-dir runs --camera cam_head --run sealed_episode_a --run sealed_episode_b
```

The new snapshot contains the motion samples and their source identities. Use it to start an independent RGB-only line. Each later episode adds its normal experience and any qualifying motion to the same lineage. The tool returns insufficient history until the matching archive supports a stable direction. [Snapshot recovery](../research/snowball/vision/screen_motion_recovery.py)

After a camera remount, give the installation a new camera identity. The inverse query can start learning from at least four qualifying movements confirmed earlier in the same episode. It returns a direction when those movements agree across two image axes. The tool observes normal execution and leaves movement selection to the actor.

## Audit a recorded manager request

Use the exact `management_request` event ID to verify the native manager turns against the public request, intervening tool results and any recorded publication. The command reads the original archive and outputs identities and hashes for Responses, Chat Completions, Anthropic Messages and Codex CLI.

```sh
snowball audit-manager-request ./runs/example example:e000010
```

An accepted native reply whose argument JSON failed to parse appears with an `argument_rejection` field if the public trace records the same rejection. The audit can then verify the later tool results and publications in that request.

Use `--pending-attempt` with the exact native attempt ID when a completed response reached the host before a local failure. The report identifies the last native reply and whether its public tool result exists. Before recovery, check the local publication and memory state for writes that may precede the public result. Use `--management-dir` if the native archive was stored separately from the public trace. Responses archives need the retained request and verified host reply files. [Verifier](../research/snowball/management/archived_request.py)

## Validate before execution

Run from the source directory with the deployment Python and your prepared paths.

```sh
python research/main_experiment.py \
  --experiment-dir /path/to/experiment \
  --round 1 \
  --initial-memory /path/to/sealed.sqlite \
  --preflight-only
```

For a prepared single-task series, run `python research/continual_experiment.py /path/to/study --preflight-only`. The preflight verifies frozen inputs and the starting snapshot. Omit `--preflight-only` to start through the coordinator after those checks pass. Both coordinators advance through the recorded order and carry forward each sealed snapshot.

### Check a public simulator reset

Use a separate development protocol with a fresh run ID, runtime directory, GPU lease, call ledgers and a copy of the starting snapshot. Pass `--public-reset-only` with the normal single-episode arguments to `run_research.sh`. This check uses the deployment's simulator and native reset to capture the starting observation and register the public task specification. It exits at zero controls before either model client is created and requires no model credential.

Inspect the `public_reset_check` event and its referenced observation to compare layout bindings, public task contracts and source configuration across prepared conditions. The check writes a diagnostic `report.json` with `task_outcome` set to `not_measured`. Use the original prepared inputs to start the measured experiment through its coordinator.

## Inspect the run artifacts

The coordinator records the active run path in `STATE.json`. Completed entries identify the published result and the memory snapshot used to advance. Paths below are relative to a run directory.

| Artifact | What it establishes |
| --- | --- |
| `source_hashes.json` and `sources/` | Source and configuration identity for the episode |
| `events.jsonl` and the public events it references | Which observations, deliveries, decisions and execution receipts were recorded |
| `api_calls.jsonl` or `cli_calls.jsonl`, with corresponding files under `management/` | Submitted attempts and provider-reported usage by role |
| `report.json` | Runtime closure and the separate `task_outcome` recorded at seal |
| `final_memory.sqlite` and `final_memory.manifest.json` | Sealed experience and the digest needed to verify the next episode's input |

## Compare two versions

Compare fixed-input traces first. Record the source revision, protocol and snapshot hashes, layout identity, model, effort and tier for both runs. The native ledger records model attempts and provider token usage. Public delivery records and action receipts establish whether a proposal reached physical execution. Sealed results provide an independent outcome for comparison.

Use the original source and adapter for a previously frozen run. The SnowBall package and adapter record their own source identities. Experience qualification uses the identities of the runs that produced and read the evidence.

With a sequential experience library, later layouts can receive different snapshots even when their layout IDs match. Start each comparison from its intended sealed input, and state which differences are part of the experiment. [Episode lifecycle](architecture.md#episode-lifecycle) · [Regression workflow](../CONTRIBUTING.md#behavior-preserving-changes)
