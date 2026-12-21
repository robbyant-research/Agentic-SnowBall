<h1 align="center">SnowBall · Robots Should Not Start Over</h1>

<p align="center">
  Zeyu Lou<sup>1,2</sup>, Yanhong Zeng<sup>2</sup>, Shaohan Yu<sup>1</sup>, Yong Wang<sup>2,3</sup>, Ken Li<sup>1</sup>,<br>
  Jiazhe Wei<sup>1</sup>, Wende Tan<sup>4</sup>, Yujun Shen<sup>2</sup>, Yukang Cao<sup>5</sup>, Chenyang Si<sup>1,†</sup><br>
  <sub><sup>1</sup>Nanjing University · <sup>2</sup>Ant Group · <sup>3</sup>Zhejiang University · <sup>4</sup>Imperial College London · <sup>5</sup>Nanyang Technological University<br>
  <sup>†</sup>Corresponding author</sub>
</p>

<p align="center"><a href="https://robbyant-research.github.io/Agentic-SnowBall/"><b>Project Page</b></a> · <a href="https://arxiv.org/abs/2612.05284"><b>Paper</b></a> · <a href="assets/snowball-demo.mp4"><b>Demo video</b></a> · <a href="#quickstart"><b>Quickstart</b></a> · <a href="docs/real-robot-deployment.md"><b>Real robot deployment</b></a> · <a href="docs/reproduction.md"><b>Reproduction guide</b></a></p>

How can a past attempt guide a robot’s next move? SnowBall lets a frozen vision-language model (VLM) consult earlier robot executions. A memory agent records what the robot tried, under which conditions, and what actually happened. The next episode can inspect those cases, take fresh measurements, and adapt its actions.

[![SnowBall overview from Figure 1 of the paper. Robot actions and observations feed an experience library of raw evidence, conditional cases, and reusable knowledge.](assets/paper-overview.png)](https://arxiv.org/abs/2612.05284)

## How it works

Consider a robot making toast. An earlier tilted press lowered the lever. On a later attempt, the arm finished its commanded motion but the lever stayed high.

1. **Act and observe.** The execution VLM can send one target pose or preview a sequence such as grasp and lift. The robot stays still during the preview and moves when the VLM approves it. The harness records which commands ran and returns a new observation.
2. **Consult an earlier case.** The VLM can retrieve a previous press, inspect its camera views, or ask the memory agent to compare contact. In the later successful press, the robot checks the lever again after withdrawing its gripper.
3. **Revise the library.** The memory agent records both outcomes with their contact conditions. The reusable check is to verify that the lever stays down after the gripper clears. Later episodes can retrieve the check and follow its links back to the observations.

The paper reports **56.50%** mean success across five RoboDojo dimensions. In a separate four-task evaluation on held-out layouts, a fixed experience library raised task-averaged success from **27.3% to 35.5%**. See Figure 2 for the method and Appendix D for the toast trace. [Full paper](https://arxiv.org/abs/2612.05284)

## Quickstart

Use a **Linux shell** (including WSL on Windows) with **Python 3.11+**. The offline example uses synthetic observations and runs on a CPU without model credentials.

```sh
git clone https://github.com/robbyant-research/Agentic-SnowBall.git
cd Agentic-SnowBall
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
snowball demo
```

The example records a wrist observation, one executed action and a second observation. It seals them in SQLite, opens a fresh copy for the next episode and verifies all three records. The printed JSON includes their event IDs and the snapshot SHA-256. [Example implementation](research/snowball/experience/demo.py)

## Deploy on a real robot

Follow the [real robot deployment manual](docs/real-robot-deployment.md) to connect your own model and controller to SnowBall. It covers synchronized observations, end-effector poses and gripper targets, control handoff, execution feedback and memory across sessions. It also explains how to adapt joint, relative and other control interfaces.

After Quickstart, run the [offline interface check](examples/real_robot/check_adapter.py) from the repository root. It uses synthetic telemetry and the SnowBall memory store. It needs no robot, model credentials, RoboDojo or XPolicyLab.

```sh
python examples/real_robot/check_adapter.py
```

## Run a RoboDojo experiment

The [XPolicyLab simulation adapter](integrations/xpolicylab/README.md) is available as a patch with offline tests. Apply it to the pinned XPolicyLab checkout before using SnowBall with RoboDojo. You can test the policy and memory interfaces without Isaac Sim or model credentials.

Full simulator runs still require Linux, Isaac Sim 5.1, robot assets and the [deployment and study inputs](docs/reproduction.md#prepare-a-robodojo-experiment). The reference environments and frozen layouts remain separate.

1. **Configure the two model roles.** For a new study, write the execution and memory settings before freezing the protocol. The default uses the OpenAI Responses API. Set `OPENAI_API_KEY` on the deployment host for live calls. An empty draft is enough to try configuration offline.

   ```sh
   printf '{}\n' > draft.json
   snowball configure draft.json PROTOCOL.json
   ```

2. **Validate and launch.** In the deployment’s Python environment, pass the prepared study directory to the single-task coordinator. The first command checks the pinned inputs and starting snapshot. The second starts the series.

   ```sh
   python research/continual_experiment.py /path/to/prepared-study --preflight-only
   python research/continual_experiment.py /path/to/prepared-study
   ```

3. **Inspect what carried over.** Follow `STATE.json` to the run. Read `events.jsonl` for the observations and executed actions, `report.json` for the outcome, and `final_memory.manifest.json` for the digest of the sealed `final_memory.sqlite` passed to the next episode. [Multi-task runs](docs/reproduction.md#validate-before-execution) · [Simulator reset without model calls](docs/reproduction.md#check-a-public-simulator-reset) · [Run artifacts](docs/reproduction.md#inspect-the-run-artifacts)

## Inside the code

| Follow the implementation | Start here |
| --- | --- |
| Robot, planner and model clients in one episode | [Episode runner](research/run_episode.py) · [Architecture](docs/architecture.md) |
| What the execution VLM can retrieve | [Experience readers](research/snowball/experience) |
| How a case becomes reusable knowledge | [Memory agent](research/snowball/management) · [SQLite storage](research/snowball/storage) |
| How to configure a provider or extend an adapter | [Model transports](docs/architecture.md#model-transports) · [Robot adapters](docs/architecture.md#robot-and-environment-adapters) |
| How to verify a change | [Contributing and offline tests](CONTRIBUTING.md) |

## Citation

```bibtex
@misc{lou2026robotsstart,
  title         = {Robots Should Not Start Over},
  author        = {Zeyu Lou and Yanhong Zeng and Shaohan Yu and Yong Wang and Ken Li and
                   Jiazhe Wei and Wende Tan and Yujun Shen and Yukang Cao and Chenyang Si},
  year          = {2026},
  eprint        = {2612.05284},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.05284}
}
```

[Project site preview and media credits](docs/project-site.md)
