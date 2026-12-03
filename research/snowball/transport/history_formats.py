"""Explicit-history wire formats supported at the transport boundary."""

from dataclasses import dataclass, replace
from hashlib import sha256

from . import chat_wire, messages_wire
from .chat_functions import bind_tool_result


HISTORY_FORMATS = {'anthropic_messages': messages_wire, 'chat_completions': chat_wire}


def history_ledger(wire):
    return wire.ARCHIVE + '_calls.jsonl'


@dataclass(frozen=True)
class HistorySubmission:
    body: bytes
    user: dict
    history: list[dict]
    image_count: int
    image_cutoff: int | None
    host_json_compaction: dict[str, int | str] | None = None


def history_submission(wire, contract, instructions, schema, prompt, images, history,
                       prior_image_count, prior_image_cutoff):
    if contract.get('native_tool_calls'):
        prompt, history = bind_tool_result(prompt, history)
    if contract.get('prune_old_images_to_fit'):
        submission = HistorySubmission(*chat_wire.bounded_request_body(
            contract, instructions, schema, prompt, images, history, prior_image_cutoff or 0,
        ))
    else:
        body, user = wire.request_body(contract, instructions, schema, prompt, images, history)
        submission = HistorySubmission(body, user, history, prior_image_count + len(images), None)
    if (wire is not chat_wire or not contract.get('compact_host_json_to_fit')
            or len(submission.body) <= contract['max_request_bytes']):
        return submission
    compacted, changed_fields = chat_wire.compact_host_json(submission.body)
    if not changed_fields:
        return submission
    return replace(submission, body=compacted, host_json_compaction={
        'uncompacted_bytes': len(submission.body),
        'uncompacted_wire_sha256': sha256(submission.body).hexdigest(),
        'changed_fields': changed_fields,
    })
