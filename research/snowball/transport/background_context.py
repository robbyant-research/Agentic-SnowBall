"""Host message encoding used by existing background Responses experiments."""
from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from ..context import latest_context
from ..information import model_messages, model_view
from ..trace import write_once


@dataclass
class HostRequest:
    payload: dict
    images: list[Path]
    schema: dict
    instructions: str
    preparation: dict | None
    preparation_sha256: str | None
    contract: list[dict]


class HostModelContext:
    failure = RuntimeError

    def _initialize_context(self, root, role, budget):
        self.root = Path(root)
        self.role = role
        self.last_attempt_id = None
        self.last_delivery = None
        self._automatic_statement_input = None
        self._automatic_repeat = None
        self._decision_question_input = None
        self.budget = budget
        self.session_id = None
        self._messages_ref = None
        self._submitted = 0
        self._tools_signature = None
        self._failed = False
        self._last_native = None
        self.knowledge_provider = None
        self.operator_contract = None
        self._host_system = ""
        self.workspace = self.root / f"{role}_workspace"
        self.workspace.mkdir(parents=True, exist_ok=True, mode=0o700)
        (self.workspace / "images").mkdir(exist_ok=True)

    def _project(self, messages):
        # Preserve the host list identity: native continuity uses it as the
        # submitted-prefix owner. Project only the new tail, before hashing.
        projection_start=self._submitted if messages is self._messages_ref else 0
        messages[projection_start:]=model_messages(messages[projection_start:])

    def _input(self, messages, directory):
        """Only newly supplied host messages/images; native history owns continuity."""
        start = self._submitted if messages is self._messages_ref else 0
        if start > len(messages):
            raise self.failure('Host conversation shortened; explicit continuity lost')
        selected = [(i,m) for i,m in enumerate(messages) if i>=start and m.get('role') not in ('assistant','system')
            and not (self.role=='policy' and isinstance(m.get('content'),str) and m['content'].startswith('<SNOWBALL_PREPARATION>'))]
        history, images, manifest, image_cache, pending = [], [], [], {}, {}
        for index,message in selected:
            copied={k:v for k,v in message.items() if k!='content'}
            content=message.get('content')
            if not isinstance(content,list):
                copied['content']=content
            else:
                parts=[]; reference={}
                for part in content:
                    if part.get('type')!='image_url':
                        copy=dict(part)
                        if self.role=='policy' and '\n<SNOWBALL_CONTEXT>' in copy.get('text',''):
                            copy['text']=copy['text'].split('\n<SNOWBALL_CONTEXT>',1)[0]
                        parts.append(copy)
                        if part.get('text','').startswith('RGB_REFERENCE '):
                            reference=json.loads(part['text'].removeprefix('RGB_REFERENCE '))
                        continue
                    uri=part['image_url']['url']
                    if not uri.startswith('data:image/jpeg;base64,'):
                        raise self.failure('Only explicitly supplied JPEG observations accepted')
                    raw=base64.b64decode(uri.split(',',1)[1],validate=True)
                    digest=hashlib.sha256(raw).hexdigest()
                    expected=('explicit_evidence' if self.role=='manager' else
                              {'user':'new_observation','tool':'historical_case_witness'}.get(message.get('role')))
                    if self.role=='policy' and message.get('role')=='tool' and reference.get('temporal_role')=='robot_plan_preview':
                        expected='robot_plan_preview'
                    if self.role=='policy' and message.get('role')=='tool' and reference.get('temporal_role')=='local_rgb_evidence':
                        expected='local_rgb_evidence'
                    if (not reference or reference.get('temporal_role')!=expected
                            or not isinstance(reference.get('observation_id'),str)
                            or not isinstance(reference.get('camera'),str)):
                        raise self.failure('Each JPEG requires its own explicit observation/camera/temporal identity')
                    if reference.get('sha256',digest)!=digest:
                        raise self.failure('Supplied historical JPEG differs from its reference')
                    if expected=='historical_case_witness' and (
                            not reference.get('source_episode') or not reference.get('links')
                            or reference.get('sha256')!=digest):
                        raise self.failure('Historical media requires registered case/witness/source identity')
                    if expected=='robot_plan_preview' and (reference.get('sha256')!=digest or
                            not reference.get('plan_id') or not reference.get('source_RGB_sha256') or
                            not reference.get('public_geometry_sha256')):
                        raise self.failure('Preview media requires source RGB, plan and public geometry identity')
                    if expected=='local_rgb_evidence' or reference.get('view_kind') in ('crop','thumbnail'):
                        if reference.get('sha256')!=digest or not reference.get('source_RGB_sha256') or reference.get('view_kind') not in ('full','crop','thumbnail'):
                            raise self.failure('Local RGB views require their own digest, transform and source RGB identity')
                        if reference.get('view_kind')=='crop' and not reference.get('roi_xyxy'):
                            raise self.failure('Crop identity requires exact source pixel bounds')
                    path=self.workspace/'images'/f'{digest}.jpg'
                    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                        raise self.failure('Immutable image cache changed')
                    pending[path]=raw
                    if digest not in image_cache:
                        images.append(path);image_cache[digest]=len(images)
                    identity={**reference,'attachment':image_cache[digest]}
                    parts.append({'type':'supplied_image',**identity})
                    manifest.append({**identity,'sha256':digest,'path':str(path),'message_index':index})
                    reference={}
                copied['content']=parts
            history.append(copied)
        # Reject the whole packet before writing any new image cache entries.
        for path,raw in pending.items():
            if not path.exists():path.write_bytes(raw)
        write_once(directory / 'context_selection.json', {
            'new_host_messages':len(selected), 'previously_submitted_messages':start,
            'native_session_id':self.session_id,
            'rule':'append_new_host_messages_only_no_reconstructed_native_history'})
        write_once(directory/'image_manifest.json',manifest)
        return history,images

    def _request_material(self, messages, tools, inputs):
        history, images = self._input(messages, inputs)
        names = [t["function"]["name"] for t in tools]
        schema = {"type": "object", "properties": {
            "tool": {"type": "string", "enum": names},
            "arguments_json": {"type": "string", "description":
                "A JSON object encoded as a string, matching the chosen robot tool's parameters."}},
            "required": ["tool", "arguments_json"], "additionalProperties": False}
        write_once(inputs / "schema.json", schema)
        instructions = (
            ("You are a visual robot policy. " if self.role == "policy" else
             "You manage conditional robot knowledge, not robot actions. ") +
            "Use supplied host messages, prior native session context and numbered RGB "
            "attachments as task evidence. The host role/action contract below defines the embodiment, "
            "and its user entries contain actual observations and conditional memory. Previous tool "
            "results describe planning; only explicit execution receipts prove execution. "
            "Do not use coding tools, external tools, skills, filesystem, or external information. "
            "Return exactly one supplied tool as the final structured JSON. The host alone "
            "validates it. Management tools cannot execute robot actions. "
            "Previously supplied images may be compacted; when exact historical pixels are unavailable "
            "do not pretend to inspect them now. Use exact observation IDs for memory evidence, never "
            "temporary attachment numbers. The tool calls described in the supplied history are "
            "host tools, not Codex tools.")
        host_system='\n'.join(m['content'] for m in messages if m.get('role')=='system' and isinstance(m.get('content'),str))
        if host_system:self._host_system=host_system
        instructions+='\nHOST ROLE AND CONTRACT:\n'+self._host_system
        preparation = self.knowledge_provider() if self.knowledge_provider is not None else None
        if preparation is not None:preparation=model_view(preparation)
        preparation_sha256=None
        if preparation is not None:
            write_once(inputs/'preparation.json',preparation)
            preparation_sha256=hashlib.sha256(json.dumps(preparation,ensure_ascii=False).encode()).hexdigest()
            instructions+='\nCURRENT STABLE PREPARATION (not current physical state):\n'+json.dumps(preparation,ensure_ascii=False)
        # The complete host contract is resident on every resume, not dependent on
        # an old user message surviving native compaction. Schemas have one source.
        contract=[tool['function'] for tool in tools]
        instructions+='\nAVAILABLE HOST TOOLS (name, description, complete parameter schema):\n'+json.dumps(contract,ensure_ascii=False,separators=(',',':'))
        (inputs / "instructions.txt").write_text(instructions)
        payload = {"conversation":history}
        if self.budget is not None:
            payload['call_budget'] = self.budget.view()
            payload['call_budget']['remaining_after_this_call']=max(0,payload['call_budget']['remaining']-1)
        if self.role == 'policy':
            context = latest_context(messages)
            if context: payload['current_readout'] = context
        return HostRequest(payload, images, schema, instructions, preparation, preparation_sha256, contract)

    def _write_input_metrics(self, request, messages, inputs, prompt):
        payload = request.payload
        images = request.images
        instructions = request.instructions
        preparation = request.preparation
        preparation_sha256 = request.preparation_sha256
        contract = request.contract
        history=payload['conversation']
        call_tools={c['id']:c['function']['name'] for m in messages for c in (m.get('tool_calls') or [])}
        experience_bytes={}
        for message in history:
            name=call_tools.get(message.get('tool_call_id'))
            if message.get('role')=='tool' and name in ('query_experience','query_body_history','manage_memory'):
                experience_bytes[name]=experience_bytes.get(name,0)+len(json.dumps(message['content'],ensure_ascii=False).encode())
            elif message.get('role')=='tool' and name=='view_case_witness':
                experience_bytes[name]=experience_bytes.get(name,0)+sum(
                    len(part['text'].encode()) for part in message['content'] if part.get('type')=='text')
        write_once(inputs / 'context_metrics.json', {
            'role': self.role, 'native_session_id': self.session_id,
            'instructions_utf8_bytes': len(instructions.encode()),
            'new_prompt_utf8_bytes': len(prompt.encode()),
            'tools_utf8_bytes': len(json.dumps(contract,ensure_ascii=False,separators=(',',':')).encode()),
            'preparation_utf8_bytes': len(json.dumps(preparation,ensure_ascii=False).encode()) if preparation is not None else 0,
            'operator_contract_utf8_bytes': len(json.dumps(preparation.get('operator_clarifications',{}),ensure_ascii=False).encode()) if preparation is not None else
                len(json.dumps(self.operator_contract,ensure_ascii=False).encode()) if self.operator_contract is not None else 0,
            'experience_preparation_utf8_bytes': preparation.get('packing',{}).get('experience_serialized_bytes',0) if preparation is not None else 0,
            'images': len(images),
            'preparation_sha256':preparation_sha256,
            'new_experience_result_utf8_bytes_by_tool': experience_bytes,
            'automatic_experience_utf8_bytes':len(json.dumps(payload.get('current_readout',{}).get('automatic_experience'),ensure_ascii=False).encode()) if payload.get('current_readout',{}).get('automatic_experience') is not None else 0,
            'automatic_navigation_utf8_bytes':len(json.dumps(payload.get('current_readout',{}).get('automatic_experience_navigation'),ensure_ascii=False).encode()) if payload.get('current_readout',{}).get('automatic_experience_navigation') is not None else 0,
            'scope': 'New host input only. Provider-reported usage accounts for the effective context separately.'})

    def _tool_response(self, result, names, attempt, response_id, usage):
        arguments_json = result["arguments_json"]
        try:
            arguments = json.loads(arguments_json)
        except json.JSONDecodeError:
            # The host validates inner arguments and can request a correction.
            if self.role not in ('policy', 'manager'):
                raise
        else:
            if not isinstance(arguments, dict):
                raise self.failure("Model returned an invalid robot tool object")
            arguments_json = json.dumps(arguments)
        # A complete legacy stop request is routed to the policy's
        # zero-action rejection, never advertised as a valid tool.
        stale_stop = self.role == 'policy' and result['tool'] == 'give_up'
        if result["tool"] not in names and not stale_stop:
            raise self.failure("Model returned an invalid robot tool object")
        return {"id": response_id, "model": self.model,
            "choices": [{"message": {"role": "assistant", "content": None,
                "tool_calls": [{"id": attempt, "type": "function", "function": {
                    "name": result["tool"], "arguments": arguments_json}}]},
                "finish_reason": "tool_calls"}], "usage": usage or {}}
