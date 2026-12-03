"""Serialize the complete native request and preserve its delivery identities."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

from ..automatic_delivery import can_send_pointer
from ..context import latest_context
from ..information import model_view
from ..trace import write_once


_STRUCTURED_TOOL_REPLY = "Return exactly one supplied tool as the final structured JSON. "
_NATIVE_TOOL_REPLY = "Return exactly one supplied tool through the native function-call channel. "


@dataclass(frozen=True)
class PreparedRequest:
    """The exact material sent to Codex and the identities needed to attest delivery."""

    prompt: str
    instructions: str
    signature: str
    tool_names: list[str]
    payload: dict
    preparation: dict | None
    repeat: dict | None
    prompt_sha256: str
    question_input: dict | None
    new_question: dict | None
    statement_input: str | None
    context_proof: dict | None


def prepare_request(client, messages, tools, history, images, inputs, *, native_tool_calls=False) -> PreparedRequest:
    """Keep the ordered schema and context proof tied to the bytes written to disk."""
    names = [t["function"]["name"] for t in tools]
    schema = tools if native_tool_calls else {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "enum": names},
            "arguments_json": {
                "type": "string",
                "description": "A JSON object encoded as a string, matching the chosen robot tool's parameters.",
            },
        },
        "required": ["tool", "arguments_json"],
        "additionalProperties": False,
    }
    write_once(inputs / "schema.json", schema)
    reply_instruction = _NATIVE_TOOL_REPLY if native_tool_calls else _STRUCTURED_TOOL_REPLY
    instructions = (
        (
            "You are a visual robot policy. "
            if client.role == "policy"
            else "You manage conditional robot knowledge, not robot actions. "
        )
        + "Use supplied host messages, prior native session context and numbered RGB "
        "attachments as task evidence. The host role/action contract below defines the embodiment, "
        "and its user entries contain actual observations and conditional memory. Previous tool "
        "results describe planning; only explicit execution receipts prove execution. "
        "Do not use coding tools, external tools, skills, filesystem, or external information. "
        + reply_instruction
        + "The host alone validates it. Management tools cannot execute robot actions. "
        "Previously supplied images may be compacted; when exact historical pixels are unavailable "
        "do not pretend to inspect them now. Use exact observation IDs for memory evidence, never "
        "temporary attachment numbers. The tool calls described in the supplied history are "
        "host tools, not Codex tools."
    )
    host_system = '\n'.join(
        m['content']
        for m in messages
        if m.get('role') == 'system' and isinstance(m.get('content'), str)
    )
    if host_system:
        client._host_system = host_system
    instructions += '\nHOST ROLE AND CONTRACT:\n' + client._host_system
    preparation = client.knowledge_provider() if client.knowledge_provider is not None else None
    if preparation is not None:
        preparation = model_view(preparation)
    preparation_sha256 = None
    if preparation is not None:
        write_once(inputs / 'preparation.json', preparation)
        preparation_sha256 = hashlib.sha256(
            json.dumps(preparation, ensure_ascii=False).encode()
        ).hexdigest()
        instructions += '\nCURRENT STABLE PREPARATION (not current physical state):\n' + json.dumps(
            preparation, ensure_ascii=False
        )
    tool_schema_text = json.dumps([tool['function'] for tool in tools], ensure_ascii=False, separators=(',', ':'))
    tool_contract = '\nAVAILABLE HOST TOOLS (name, description, complete parameter schema):\n' + tool_schema_text
    # The complete contract travels on every request, in one provider location.
    if not native_tool_calls:
        instructions += tool_contract
    (inputs / "instructions.txt").write_text(instructions)
    signature = json.dumps(tools, sort_keys=True)
    payload = {"conversation": history}
    if client.budget is not None:
        payload['call_budget'] = client.budget.view()
        payload['call_budget']['remaining_after_this_call'] = max(
            0, payload['call_budget']['remaining'] - 1
        )
    if client.role == 'policy':
        context = latest_context(messages)
        if context:
            payload['current_readout'] = context
    repeat = None
    proposal = client._automatic_repeat
    if (
        proposal is not None
        and payload.get('current_readout', {}).get('automatic_experience') == proposal['full']
    ):
        # Keep the same retrieval gate when the contract moves to a provider field.
        gate_instructions = (instructions.replace(_NATIVE_TOOL_REPLY, _STRUCTURED_TOOL_REPLY, 1) + tool_contract
                             if native_tool_calls else instructions)
        if can_send_pointer(
            proposal['delivery'],
            images=images,
            input_bytes=len(gate_instructions.encode())
            + len(json.dumps(payload, ensure_ascii=False).encode()),
        ):
            payload['current_readout']['automatic_experience'] = proposal['pointer']
            repeat = proposal['audit']
    prompt = json.dumps(payload, ensure_ascii=False)
    prompt_sha256 = hashlib.sha256(prompt.encode()).hexdigest()
    question_input = client._decision_question_input
    new_question = None
    if client.role == 'policy':
        for entry in history:
            content = entry.get('content')
            if (
                entry.get('role') != 'tool'
                or not isinstance(content, str)
                or '"decision_question"' not in content
            ):
                continue
            try:
                packet = json.loads(content)
            except ValueError:
                continue
            card = packet.get('decision_question') if isinstance(packet, dict) else None
            if isinstance(card, dict) and isinstance(card.get('id'), str):
                new_question = {'id': card['id'], 'sha256': prompt_sha256}
        if new_question:
            question_input = new_question
    auto = payload.get('current_readout', {}).get('automatic_experience') or {}
    statements = auto.get('answer', {}).get('records', ())
    statement_input = (
        prompt_sha256
        if auto.get('source') == 'planning_no_path'
        and any(r.get('statement_complete') for r in statements)
        else client._automatic_statement_input
    )
    context_proof = (
        {'inputs': {prompt_sha256, statement_input}} if statement_input is not None else None
    )
    if question_input:
        if context_proof is None:
            context_proof = {'inputs': {prompt_sha256}}
        context_proof['inputs'].add(question_input['sha256'])
    (inputs / "prompt.txt").write_text(prompt)
    call_tools = {
        c['id']: c['function']['name'] for m in messages for c in (m.get('tool_calls') or [])
    }
    experience_bytes = {}
    for message in history:
        name = call_tools.get(message.get('tool_call_id'))
        if message.get('role') == 'tool' and name in (
            'query_experience',
            'query_body_history',
            'manage_memory',
        ):
            experience_bytes[name] = experience_bytes.get(name, 0) + len(
                json.dumps(message['content'], ensure_ascii=False).encode()
            )
        elif message.get('role') == 'tool' and name == 'view_case_witness':
            experience_bytes[name] = experience_bytes.get(name, 0) + sum(
                len(part['text'].encode())
                for part in message['content']
                if part.get('type') == 'text'
            )
    write_once(
        inputs / 'context_metrics.json',
        {
            'role': client.role,
            'native_session_id': client.session_id,
            'instructions_utf8_bytes': len(instructions.encode()),
            'new_prompt_utf8_bytes': len(prompt.encode()),
            'tools_utf8_bytes': len(tool_schema_text.encode()),
            'preparation_utf8_bytes': len(json.dumps(preparation, ensure_ascii=False).encode())
            if preparation is not None
            else 0,
            'operator_contract_utf8_bytes': len(
                json.dumps(
                    preparation.get('operator_clarifications', {}), ensure_ascii=False
                ).encode()
            )
            if preparation is not None
            else len(json.dumps(client.operator_contract, ensure_ascii=False).encode())
            if client.operator_contract is not None
            else 0,
            'experience_preparation_utf8_bytes': preparation.get('packing', {}).get(
                'experience_serialized_bytes', 0
            )
            if preparation is not None
            else 0,
            'images': len(images),
            'preparation_sha256': preparation_sha256,
            'new_experience_result_utf8_bytes_by_tool': experience_bytes,
            'automatic_experience_utf8_bytes': len(
                json.dumps(
                    payload.get('current_readout', {}).get('automatic_experience'),
                    ensure_ascii=False,
                ).encode()
            )
            if payload.get('current_readout', {}).get('automatic_experience') is not None
            else 0,
            'automatic_navigation_utf8_bytes': len(
                json.dumps(
                    payload.get('current_readout', {}).get('automatic_experience_navigation'),
                    ensure_ascii=False,
                ).encode()
            )
            if payload.get('current_readout', {}).get('automatic_experience_navigation') is not None
            else 0,
            'scope': 'Actual host payload for this call; excludes native retained/compacted context and image tokens. Token usage is separately reported by CLI.',
        },
    )
    return PreparedRequest(
        prompt=prompt,
        instructions=instructions,
        signature=signature,
        tool_names=names,
        payload=payload,
        preparation=preparation,
        repeat=repeat,
        prompt_sha256=prompt_sha256,
        question_input=question_input,
        new_question=new_question,
        statement_input=statement_input,
        context_proof=context_proof,
    )
