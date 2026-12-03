"""Archive native CLI completion events and summarize reported response usage."""
from __future__ import annotations

import json
import shutil

from ..native_usage import merge_usage_snapshots, read_rollout_usage, transport_notices
from ..trace import write_once


def archive_turn(directory, *, codex_home, context_proof=None):
    events, malformed = [], 0
    path = directory / "events.jsonl"
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            events.append(json.loads(line))
        except ValueError:
            malformed += 1  # Interrupted trailing line remains in raw file.
    thread = next((e["thread_id"] for e in events if e["type"] == "thread.started"), None)
    if thread:
        rollouts = list((codex_home / "sessions").glob(f"*/*/*/*{thread}.jsonl"))
        if len(rollouts) == 1:
            shutil.copyfile(rollouts[0], directory / "native_rollout.jsonl")
    completed = [e for e in events if e["type"] == "turn.completed"]
    failed = [e for e in events if e["type"] == "turn.failed"]
    terminals = [e["type"] for e in events if e["type"] in {"turn.completed", "turn.failed"}]
    items = [e["item"] for e in events if "item" in e]
    unexpected = [
        i.get("type") for i in items if i.get("type") not in {"agent_message", "reasoning", "error"}
    ]
    result = {
        "thread_id": thread,
        "usage": completed[-1].get("usage") if completed else None,
        "usage_scope": "native_session_cumulative",
        "completed_turns": len(completed),
        "unexpected_item_types": unexpected,
        "failed_turns": len(failed),
        "explicit_failure": bool(
            failed
            and terminals[-1] == "turn.failed"
            and not completed
            and thread
            and not malformed
            and not unexpected
            and not (directory / "final.json").exists()
        ),
        "terminal_failure": failed[-1].get("error") if failed else None,
        "diagnostics": [i for i in items if i.get("type") == "error"],
        "malformed_event_lines": malformed,
    }
    rollout = directory / "native_rollout.jsonl"
    try:
        snapshot = (
            read_rollout_usage(rollout, context_proof=context_proof)
            if rollout.exists()
            else {"issues": [{"code": "native_archive_unavailable"}]}
        )
    except (OSError, ValueError, TypeError) as error:
        snapshot = {
            "issues": [{"code": "native_archive_unreadable", "error_type": type(error).__name__}]
        }
    result["native_response_usage"] = merge_usage_snapshots([snapshot])
    result["transport_notices"] = transport_notices(events)
    write_once(directory / "native_summary.json", result)
    return result
