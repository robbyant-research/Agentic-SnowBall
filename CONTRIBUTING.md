# Contributing to SnowBall

Start with the [architecture](docs/architecture.md). It links the current runner, robot interfaces, model transport and evidence flow.

## Offline checks

From the repository root on Linux, use Python 3.11. The offline suite covers the Responses and Codex adapters, memory and publication, and coordinator behavior with local HTTP fixtures, fake subprocesses and temporary SQLite snapshots. Use the [wheel verification](docs/reproduction.md#verify-a-fresh-installation) when changing package data or the installed commands.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
PYTHONPATH=research .venv/bin/python -B -m pytest -q research/tests
```

Verify the released files with `sha256sum -c SOURCE_SHA256SUMS`. The coordinator fixtures use temporary lease directories. Tests that need RoboDojo or historical files report the unavailable prerequisite as a skip.

When preparing a source release, stage new source files before refreshing the manifest. Check the new line count and SHA-256 against `workspace_source_files` and `source_manifest_sha256` in `RELEASE.json`.

```sh
git ls-files -z -- configs examples pyproject.toml research run_research.sh \
  | LC_ALL=C sort -z | xargs -0 sha256sum > SOURCE_SHA256SUMS
wc -l SOURCE_SHA256SUMS
sha256sum SOURCE_SHA256SUMS
```

Use the reference deployment's Python environment and [host paths](docs/reproduction.md#configure-the-host-paths) for the integration cases. Historical workspace sources are read from `workspaces/` below the deployment root, and historical run data and checkpoints come from the data root. Once a replay opens its starting artifact, missing or invalid referenced records fail the test.

## Behavior-preserving changes

Use the last release as the comparison point. For a formatting change, check Python syntax trees with source locations omitted, then run the same relevant tests on each version using its own imports. Compare test identities as well as counts. Preserve the order of CLI requests, budget reservations, physical commands, receipts and memory commits.

For changes across module boundaries, replay fixed tool responses through both versions. Compare the serialized model inputs, public events, ordered commands and logical SQLite contents. Fix the fixture's IDs and clocks so recorded identities remain comparable. A live run also exercises the simulator and service configuration. Its model responses can vary between runs.

Treat source identity as data. [The episode runner](research/run_episode.py) captures source hashes. [The execution contract](research/snowball/execution_contract.py) fingerprints the motion dependency closure. The runtime also fingerprints depth-processing sources. Those fingerprints participate in experience qualification and recovery checks. A formatting edit to a fingerprinted file can change which experience applies. A frozen experiment should be run from its pinned workspace.

For a new robot or transport, trace its [existing integration points](docs/architecture.md) and add coverage for boundary cases before connecting a live device or provider. Keep private outcome and scoring data outside actor and manager inputs. Preserve failed calls in the budget and distinguish explicit failure from a call whose outcome is unknown.
