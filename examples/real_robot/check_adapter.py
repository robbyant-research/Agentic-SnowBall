"""Offline contract check for a robot host. All state and receipts are synthetic."""

import argparse
import json
import math
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Protocol
from uuid import uuid4

from snowball.library import organize_archive
from snowball.memory import MemoryStore
from snowball.session import MemorySession
from snowball.trace import RunTrace


@dataclass(frozen=True)
class Target:
    arm: str
    xyz_m: tuple[float, float, float]  # TCP in the agreed world frame
    wxyz: tuple[float, float, float, float]
    opening_m: float  # total jaw gap


@dataclass(frozen=True)
class Observation:
    epoch: int  # host invalidates this on takeover or reconfiguration
    sequence: int
    captured_ns: int  # host monotonic clock
    arms: tuple[Target, ...]  # measured values, one per arm


@dataclass(frozen=True)
class Receipt:
    request_id: str
    status: Literal["completed", "rejected", "unknown", "partial"]
    completed_ns: int | None = None
    after: Observation | None = None


class Controller(Protocol):
    def observe(self) -> Observation: ...

    def execute_if_current(self, request_id: str, basis: Observation, goal: Target) -> Receipt:
        """The host owns authorization, planning, dispatch, monitoring and fresh feedback."""
        ...


def validate(target: Target):
    values = (*target.xyz_m, *target.wxyz, target.opening_m)
    if (
        not isinstance(target.arm, str)
        or not target.arm.strip()
        or len(target.xyz_m) != 3
        or len(target.wxyz) != 4
        or not all(type(v) in (int, float) and math.isfinite(v) for v in values)
        or target.opening_m < 0
        or abs(math.hypot(*target.wxyz) - 1) > 1e-6
    ):
        raise ValueError("Invalid arm, TCP pose or gripper opening")


def record(session, frame, contract, **links):
    offset = contract.get("flange_to_action_translation_m", ())
    if (
        not contract.get("id")
        or not contract.get("world_frame")
        or contract.get("units", {}).get("position") != "metre"
        or contract.get("units", {}).get("quaternion") != "wxyz"
        or len(offset) != 3
        or not all(math.isfinite(v) for v in offset)
    ):
        raise ValueError("Invalid coordinate contract")
    if any(type(v) is not int or v < 0 for v in (frame.epoch, frame.sequence, frame.captured_ns)):
        raise ValueError("Invalid observation metadata")
    arms = {}
    for arm in frame.arms:
        validate(arm)
        if arm.arm in arms:
            raise ValueError("Duplicate arm")
        arms[arm.arm] = {
            "action_pose_world_m_wxyz": [*arm.xyz_m, *arm.wxyz],
            "action_dimensions": {
                f"{arm.arm}_{axis}": value for axis, value in zip("xyz", arm.xyz_m)
            },
            "opening_m": arm.opening_m,
        }
    if not arms:
        raise ValueError("Missing arm state")
    return session.evidence(
        "observation",
        {
            **links,
            "epoch": frame.epoch,
            "sequence": frame.sequence,
            "captured_ns": frame.captured_ns,
            "dependencies": session.dependencies,
            "canonical_state": {"coordinate_contract": contract, "arms": arms},
        },
    )


def step(
    host: Controller,
    session: MemorySession,
    question: str,
    infer: Callable[[Observation, list[dict]], Target | None],
    *,
    contract: dict,
):
    """One observation and at most one request. A case can inform inference only."""
    frame = host.observe()
    before = record(session, frame, contract)
    result = json.loads(session.query_experience({"question": question, "level": "case"}))
    if "records" not in result:
        raise RuntimeError(result.get("reason", "Case lookup failed"))
    cases = result["records"]
    refs = [{"id": c["id"], "revision": c["revision"]} for c in cases]
    goal = infer(frame, cases)
    if goal is None:
        session.evidence("abstained", {"observation": before["id"], "cases_shown": refs})
        return None
    validate(goal)
    if goal.arm not in {a.arm for a in frame.arms}:
        raise ValueError("Unknown arm")

    key = uuid4().hex
    session.evidence(
        "proposal",
        {"request_id": key, "observation": before["id"], "goal": asdict(goal), "cases_shown": refs},
    )
    # Never resend on timeout. The host may already have acted.
    try:
        reply = host.execute_if_current(key, frame, goal)
    except (TimeoutError, ConnectionError):
        session.evidence("unconfirmed", {"request_id": key, "status": "unknown"})
        raise
    if reply.request_id != key or reply.status != "completed":
        session.evidence(
            "unconfirmed", {"request_id": key, "reply_id": reply.request_id, "status": reply.status}
        )
        raise RuntimeError("Stop and reconcile the request with the host")
    receipt = session.evidence(
        "receipt",
        {
            "request_id": key,
            "before_observation": before["id"],
            "execution": "complete",
            "executed_actions": 1,
            "completed_ns": reply.completed_ns,
            "dependencies": session.dependencies,
        },
    )
    post = reply.after
    if (
        post is None
        or type(reply.completed_ns) is not int
        or post.epoch != frame.epoch
        or post.sequence <= frame.sequence
        or not frame.captured_ns < reply.completed_ns < post.captured_ns
        or {a.arm for a in post.arms} != {a.arm for a in frame.arms}
    ):
        raise RuntimeError("Missing or mismatched post-action evidence")
    after = record(session, post, contract, after_receipt=receipt["id"])
    return receipt["id"], after["id"], post


# Fixtures below this point are solely for the offline check.
CONTRACT = {
    "id": "synthetic-tcp-v1",
    "world_frame": "synthetic-world",
    "flange_to_action_translation_m": [0, 0, 0],
    "units": {"position": "metre", "quaternion": "wxyz"},
}
DEPENDENCIES = {
    "body": "synthetic-arm-v1",
    "tool": "synthetic-tool-v1",
    "cameras": "none",
    "planner": "loopback-v1",
}
QUESTION = "What happened to the tool pose and jaw gap in the synthetic loopback?"
CLAIM = "The synthetic loopback reported the same tool pose and jaw gap in both samples."


class Loopback:
    """Echo measured state only. No simulator, hardware connection or physics."""

    def __init__(self):
        self.frame = Observation(1, 1, 10, (Target("arm", (0, 0, 0), (1, 0, 0, 0), 0),))

    def observe(self):
        return self.frame

    def execute_if_current(self, request_id, basis, goal):
        if basis != self.frame or goal not in self.frame.arms:
            return Receipt(request_id, "rejected")
        self.frame = replace(basis, sequence=basis.sequence + 1, captured_ns=basis.captured_ns + 2)
        return Receipt(request_id, "completed", basis.captured_ns + 1, self.frame)


def open_session(root, store):
    trace = RunTrace(root, {"source": "synthetic"})
    session = MemorySession(
        trace, store, task="adapter_check", dependencies=DEPENDENCIES, perception_profile="rgb_only"
    )
    session.evidence("known_config", {"coordinate_contract": CONTRACT, "source": "synthetic"})
    return session


def run(root: Path):
    host = Loopback()
    initial = host.observe()
    snapshot = root / "sealed.sqlite"
    with closing(MemoryStore(root / "working.sqlite")) as store:
        session = open_session(root / "record", store)
        receipt, after, post = step(
            host, session, QUESTION, lambda frame, cases: frame.arms[0], contract=CONTRACT
        )
        if post.arms != initial.arms:
            raise RuntimeError("Synthetic echo did not match the original state")
        # Only this fixture has a predetermined claim. Never publish it on a robot.
        decision = store.submit(
            {
                "op": "new",
                "kind": "body",
                "module": "geometry",
                "reading_role": "intrinsic_candidate",
                "observed_entity": "robot_part",
                "observable": "configuration",
                "reference_frame": "world",
                "epistemic": "telemetry_inferred",
                "text": CLAIM,
                "conditions": {"task": "adapter_check"},
                "depends_on": ["tool"],
                "receipt_id": receipt,
                "post_observation_id": after,
                "evidence": [receipt, after],
            },
            allowed_sources=session.allowed,
            cutoff=session.cutoff,
            dependencies=session.dependencies,
            episode=session.episode,
        )
        if not decision["accepted"]:
            raise RuntimeError(decision["reason"])
        organize_archive(store)
        store.freeze(snapshot)
        print("Recorded one synthetic echo and sealed its evidence.")

    def inspect(frame, cases):
        if len(cases) != 1 or cases[0]["text"] != CLAIM:
            raise RuntimeError("Missing synthetic case in the new session")
        print(f"Recalled: {cases[0]['text']}")

    fork, _ = MemoryStore.fork_snapshot(snapshot, root / "next.sqlite")
    with closing(fork):
        step(host, open_session(root / "recall", fork), QUESTION, inspect, contract=CONTRACT)
        print("Abstained. No second request.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Keep the trace in a new directory")
    folder = parser.parse_args().output
    if folder is None:
        with TemporaryDirectory() as temp:
            run(Path(temp))
    else:
        folder.mkdir(parents=True, exist_ok=False)
        run(folder.resolve())
