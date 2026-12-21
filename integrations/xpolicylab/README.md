# SnowBall policy adapter for XPolicyLab

Use [snowball.patch](snowball.patch) to connect the SnowBall research runner to the ARX X5 end-effector policy in RoboDojo. It adds execution parameters, bounded joint-path sampling, gripper replay, path validation and the observation and memory hooks.

The patch targets [XPolicyLab 53c5da5](https://github.com/XPolicyLab/XPolicyLab/commit/53c5da5a01bc720d1cf0e6ab6ed212e8cef0eda2), pinned by [RoboDojo 09bd5f5](https://github.com/RoboDojo-Benchmark/RoboDojo/commit/09bd5f5e762b949f5858ece31347ce62057b3a5e). The same four files and the offline interface tests also work with the policy and utilities from [4973a1a](https://github.com/XPolicyLab/XPolicyLab/commit/4973a1a674081d36e87e2840e10fa335c0a0fe4c). Neither upstream revision alone includes these hooks.

## Check the adapter without Isaac Sim

Start at the root of an updated Agentic-SnowBall checkout on Linux with Python 3.11. These checks use synthetic observations and local test clients. They need no GPU, API keys, robot or deployment bundle.

```bash
set -e
SB="$PWD"
CHECK=$(mktemp -d)
python3.11 -m venv "$CHECK/venv"
. "$CHECK/venv/bin/activate"
python -m pip install -e '.[test]' h5py PyYAML

# Fetch only the policy and its utilities for this offline check.
XPL="$CHECK/XPolicyLab"
export GIT_LFS_SKIP_SMUDGE=1
git clone --filter=blob:none --no-checkout https://github.com/XPolicyLab/XPolicyLab.git "$XPL"
git -C "$XPL" sparse-checkout set --cone policy/GPT_6_Astra_Direct_EEF utils
git -C "$XPL" checkout --detach 53c5da5a01bc720d1cf0e6ab6ed212e8cef0eda2

PATCH="$SB/integrations/xpolicylab/snowball.patch"
git -C "$XPL" apply --check "$PATCH"
git -C "$XPL" apply "$PATCH"
export PYTHONPATH="$SB/research:$CHECK"
python -c 'from XPolicyLab.policy.GPT_6_Astra_Direct_EEF import deploy; print(deploy.__file__)'
python -m pytest -q -rs research/tests/{test_policy_pipeline,test_angle_contract,test_cached_plans,test_rgb_views,test_resampling,test_state_semantics}.py
```

Check that the printed path points into the patched checkout. Tests that read historical run files skip when those files are absent. A skip for an unavailable XPolicyLab adapter indicates a setup problem. Run the commands in Bash so that the list of test files expands.

## Use an existing simulator checkout

Set `XPL="$SNOWBALL_DEPLOYMENT_ROOT/RoboDojo/XPolicyLab"` and `PATCH` to the absolute path of this patch. Run the two `git apply` commands above in a clean checkout at the pinned revision. Use the full simulator checkout with its assets for episodes. The sparse checkout above is only for offline checks.

If `git apply --check` fails, check the revision and local changes. A successful `git -C "$XPL" apply --reverse --check "$PATCH"` indicates that the patch can already be reversed. Use a fresh checkout if the policy has other edits.

SnowBall supplies a model client and enforces the runner's call ledger. An explicit `L4_INSPECT_MAX_LLM_CALLS` can further limit requests. The standalone policy retains its own call limit. A path rejection emits no motion commands.

Full experiments still require the [simulator setup and study inputs](../../docs/reproduction.md#prepare-a-robodojo-experiment). This patch has its own source identity. Record fresh hashes for a new study and keep historical manifests unchanged. No hardware driver, robot-specific calibration or physical safety checks for other arms are included.

## Source and license

The patch modifies `docs.py`, `policy.py`, `inspect/deploy.py` and `inspect/policy.py` under `policy/GPT_6_Astra_Direct_EEF/`. Each modified file carries a change notice. See the [upstream Apache License 2.0](LICENSE) for XPolicyLab. The original deployment's HTTP worker, private configuration, layouts and run records are excluded.
