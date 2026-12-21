"""Check the offline robot contract without a simulator, model or device."""

import json
from dataclasses import replace

import pytest
from snowball.memory import MemoryStore

from examples.real_robot import check_adapter as adapter


def events(path):
    return [json.loads(event.read_text()) for event in sorted((path / "events").glob("e*.json"))]


@pytest.fixture
def session(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite")
    try:
        yield adapter.open_session(tmp_path / "check", store)
    finally:
        store.close()


def decide(frame, cases):
    return frame.arms[0]


def step(host, session, infer=decide, contract=adapter.CONTRACT):
    return adapter.step(host, session, adapter.QUESTION, infer, contract=contract)


def test_recall_from_fork_without_a_second_request(tmp_path):
    adapter.run(tmp_path)
    first = events(tmp_path / "record")
    second = events(tmp_path / "recall")
    assert [e["kind"] for e in first].count("receipt") == 1
    assert not any(e["kind"] in ("proposal", "receipt") for e in second)
    abstained = next(e["payload"] for e in second if e["kind"] == "abstained")
    assert len(abstained["cases_shown"]) == 1


def test_one_arm_goal_preserves_the_other_arm(session):
    host = adapter.Loopback()
    other = replace(host.frame.arms[0], arm="other")
    host.frame = replace(host.frame, arms=(*host.frame.arms, other))
    _, _, post = step(host, session, lambda frame, cases: frame.arms[1])
    assert post.arms[1] == other
    assert post.sequence == 2


@pytest.mark.parametrize(
    "bad",
    [
        {"arm": "unknown"},
        {"xyz_m": (0, float("nan"), 0)},
        {"wxyz": (0, 0, 0, 0)},
        {"opening_m": -1},
    ],
)
def test_invalid_goal_never_reaches_host(session, bad):
    host = adapter.Loopback()
    with pytest.raises(ValueError):
        step(host, session, lambda frame, cases: replace(frame.arms[0], **bad))
    assert host.frame.sequence == 1


def test_missing_offset_fails_before_inference(session):
    contract = dict(adapter.CONTRACT)
    del contract["flange_to_action_translation_m"]
    with pytest.raises(ValueError, match="coordinate contract"):
        step(adapter.Loopback(), session, lambda *_: pytest.fail("unexpected inference"), contract)


def test_operator_takeover_during_inference(session):
    host = adapter.Loopback()

    def takeover(frame, cases):
        host.frame = replace(frame, epoch=frame.epoch + 1)
        return frame.arms[0]

    with pytest.raises(RuntimeError, match="reconcile"):
        step(host, session, takeover)
    assert host.frame.sequence == 1


@pytest.mark.parametrize(
    "fault", ["timeout", "wrong_id", "partial", "unknown", "stale", "epoch", "early"]
)
def test_ambiguous_execution_never_retries_or_binds_post(session, tmp_path, fault):
    class BadReply(adapter.Loopback):
        calls = 0

        def execute_if_current(self, request_id, basis, goal):
            self.calls += 1
            reply = super().execute_if_current(request_id, basis, goal)
            if fault == "timeout":
                raise TimeoutError("lost reply after dispatch")
            if fault == "wrong_id":
                return replace(reply, request_id="different")
            if fault in ("partial", "unknown"):
                return replace(reply, status=fault)
            change = {
                "stale": {"sequence": basis.sequence},
                "epoch": {"epoch": basis.epoch + 1},
                "early": {"captured_ns": reply.completed_ns},
            }[fault]
            return replace(reply, after=replace(reply.after, **change))

    host = BadReply()
    with pytest.raises(TimeoutError if fault == "timeout" else RuntimeError):
        step(host, session)
    assert host.calls == 1
    assert not any("after_receipt" in e["payload"] for e in events(tmp_path / "check"))
