"""Codex CLI policy transport; context and robot execution remain host-owned."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import time
import uuid
from pathlib import Path

from .automatic_delivery import retained_planning_statement
from .native_dispatch import NativeDispatch
from .native_usage import summarize_role
from .trace import append, write_once
from .transport import inputs, transcript
from .transport.request import prepare_request


class CodexCliFailure(RuntimeError):
    pass


class PrimaryCapacityAtAllowanceBoundary(CodexCliFailure):
    """A charged final primary request was explicitly rejected before any response."""


def requested_service_tier(role: str, service_tier: str | None = None) -> str | None:
    if service_tier is None:
        return "fast" if role == "manager" else None
    if service_tier not in ("default", "fast"):
        raise ValueError("Native service_tier must be default or fast")
    return service_tier


class CodexCliClient:
    # One explicit native session per policy episode or manager transaction.
    disabled = (
        "shell_tool",
        "unified_exec",
        "apps",
        "plugins",
        "remote_plugin",
        "skill_search",
        "view_image",
        "multi_agent",
        "browser_use",
        "computer_use",
        "image_generation",
        "tool_suggest",
        "sleep_tool",
        "hooks",
        "memories",
        "code_mode",
        "code_mode_host",
        "workspace_dependencies",
        "goals",
        "browser_use_external",
        "in_app_browser",
    )

    def __init__(
        self,
        root: Path,
        *,
        executable: str = "codex",
        timeout: float = 240,
        role: str = "policy",
        budget=None,
        service_tier: str | None = None,
        model: str | None = None,
        effort: str | None = None,
    ):
        self.root = Path(root).absolute()
        self.executable = shutil.which(executable)
        if self.executable is None:
            raise CodexCliFailure("Codex CLI is not installed")
        self.timeout = timeout
        self.role = role
        self.service_tier = requested_service_tier(role, service_tier)
        default_model, default_effort = {
            "policy": ("gpt-6-astra", "medium"),
            "manager": ("gpt-6.1-sol", "xhigh"),
        }[role]
        self.model = model if model is not None else default_model
        self.effort = effort if effort is not None else default_effort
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
        self.codex_home = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
        self.version = subprocess.run(
            [self.executable, "--version"], check=True, capture_output=True, text=True
        ).stdout.strip()
        self.workspace = self.root / f"{role}_workspace"
        self.workspace.mkdir(parents=True, exist_ok=True, mode=0o700)
        (self.workspace / "images").mkdir(exist_ok=True)

    def _state(self, attempt, state, **fields):
        append(
            self.root / "cli_calls.jsonl",
            {
                "attempt_id": attempt,
                "state": state,
                "role": self.role,
                "model": self.model,
                "effort": self.effort,
                "time": time.time(),
                **fields,
            },
        )

    def start_transaction(self):
        if self.role != 'manager':
            raise ValueError('Policy session is episode-scoped and cannot be reset')
        if self._failed:
            raise CodexCliFailure('Previous transaction failed; no automatic new session')
        self.session_id = None
        self._messages_ref = None
        self._submitted = 0
        self._tools_signature = None

    def set_automatic_repeat(self, proposal):
        """The session proposes a pointer. The final native payload decides."""
        self._automatic_repeat = proposal

    def _input(self, messages, directory):
        """Only newly supplied host messages/images; native history owns continuity."""
        start = self._submitted if messages is self._messages_ref else 0
        return inputs.archive_input(
            messages,
            directory,
            start=start,
            role=self.role,
            workspace=self.workspace,
            session_id=self.session_id,
            failure=CodexCliFailure,
        )

    def _archive(self, directory, context_proof=None):
        return transcript.archive_turn(
            directory, codex_home=self.codex_home, context_proof=context_proof
        )

    def _capacity_resume(self, native):
        """Keep the caller/scene alive; never infer a retry authorization from time."""
        folder = self.root / 'capacity_wait'
        folder.mkdir(exist_ok=True)
        control = folder / (self.last_attempt_id + '.answer.json')
        state = {
            'status': 'WAITING_FOR_CAPACITY_RESUME',
            'failed_attempt': self.last_attempt_id,
            'role': self.role,
            'model': self.model,
            'effort': self.effort,
            'native_session_id': native['thread_id'],
            'answer_path': str(control),
            'reason': native['terminal_failure'],
            'budget': self.budget.view() if self.budget else None,
            'model_calls_while_waiting': 0,
            'simulation_actions_while_waiting': 0,
        }
        pending = self.root / 'CAPACITY_WAIT.json'

        def save():
            temporary = pending.with_suffix('.tmp')
            temporary.write_text(json.dumps(state, ensure_ascii=False))
            os.replace(temporary, pending)

        save()
        while True:
            if control.exists():
                try:
                    response = json.loads(control.read_text())
                    valid = (
                        set(response) == {'failed_attempt', 'action', 'provided_by'}
                        and response['failed_attempt'] == state['failed_attempt']
                        and response['provided_by'] == 'operator'
                        and response['action'] in ('resume', 'stop')
                    )
                except (ValueError, TypeError):
                    valid = False
                if valid:
                    state['status'] = (
                        'RESUME_AUTHORIZED' if response['action'] == 'resume' else 'STOP_AUTHORIZED'
                    )
                    state['answer_sha256'] = hashlib.sha256(control.read_bytes()).hexdigest()
                    save()
                    return response['action'] == 'resume'
            time.sleep(0.25)

    def complete(self, messages, tools):
        while True:
            try:
                return self._complete_with_capacity_model(messages, tools)
            except CodexCliFailure:
                native = self._last_native or {}
                failure = native.get('terminal_failure')
                reason = failure.get('message', '') if isinstance(failure, dict) else ''
                capacity = any(
                    t in reason.lower()
                    for t in (
                        'at capacity',
                        '429 too many requests',
                        'overloaded',
                        '503 service unavailable',
                    )
                )
                if not (native.get('explicit_failure') and capacity and native.get('thread_id')):
                    raise
                if self.session_id is not None and self.session_id != native['thread_id']:
                    raise
                if self.budget is not None:
                    view = self.budget.view()
                    if view['remaining'] == 0:
                        if self.role == 'policy' and view['used'] == view['limit']:
                            raise PrimaryCapacityAtAllowanceBoundary(
                                'Final primary attempt rejected at capacity'
                            )
                        raise
                if not self._capacity_resume(native):
                    raise
                self.session_id = native['thread_id']
                self._failed = False

    def _complete_with_capacity_model(self, messages, tools):
        """One authorized model change for an explicit manager capacity rejection.

        The failed request and replacement both consume the same role allowance.
        The native transaction and host evidence permissions remain intact. No
        result was accepted from the failed turn; only its unaccepted input delta
        is resubmitted. Unknown, malformed or action-policy failures never switch.
        """
        try:
            return self._complete_once(messages, tools)
        except CodexCliFailure:
            native = self._last_native or {}
            failure = native.get('terminal_failure')
            reason = failure.get('message', '') if isinstance(failure, dict) else ''
            capacity = any(
                text in reason.lower()
                for text in (
                    'at capacity',
                    '429 too many requests',
                    'overloaded',
                    '503 service unavailable',
                )
            )
            if not (
                self.role == 'manager'
                and self.model == 'gpt-6.1-sol'
                and native.get('explicit_failure')
                and capacity
                and native.get('thread_id')
                and (self.budget is None or self.budget.view()['remaining'] > 0)
            ):
                raise
            if self.session_id is not None and self.session_id != native['thread_id']:
                raise
            append(
                self.root / 'model_switches.jsonl',
                {
                    'at': time.time(),
                    'failed_attempt': self.last_attempt_id,
                    'native_session_id': native['thread_id'],
                    'reason': reason,
                    'from_model': self.model,
                    'from_effort': self.effort,
                    'to_model': 'gpt-6-astra',
                    'to_effort': 'high',
                    'budget': self.budget.view() if self.budget is not None else None,
                    'scope': 'User-authorized capacity model change; same host transaction and native SID; only unaccepted input delta resubmitted; no host tool replay',
                },
            )
            self.model, self.effort = 'gpt-6-astra', 'high'
            self.session_id = native['thread_id']
            self._failed = False
            return self._complete_once(messages, tools)

    def _complete_once(self, messages, tools):
        from .information import model_messages

        # Preserve the host list identity: native continuity uses it as the
        # submitted-prefix owner. Project only the new tail, before hashing.
        projection_start = self._submitted if messages is self._messages_ref else 0
        messages[projection_start:] = model_messages(messages[projection_start:])
        if self._failed:
            raise CodexCliFailure('Previous call failed; no automatic retry or new session')
        if self.budget is not None and self.budget.view()['remaining'] == 0:
            from .budget import BudgetExhausted

            raise BudgetExhausted('Assigned model allowance exhausted; no request sent')
        while ((self.root.parent if self.role == 'manager' else self.root) / 'PAUSE').exists():
            time.sleep(0.25)
        self._last_native = None
        attempt = uuid.uuid4().hex
        self.last_delivery = None
        self.last_attempt_id = attempt
        directory = self.root / "cli" / attempt
        directory.mkdir(parents=True, mode=0o700)
        inputs = directory / "input"
        inputs.mkdir()
        history, images = self._input(messages, inputs)
        request = prepare_request(self, messages, tools, history, images, inputs)
        command = [
            self.executable,
            "exec",
            "--ignore-user-config",
            "--strict-config",
            "--skip-git-repo-check",
            "--json",
            "--color",
            "never",
            "--sandbox",
            "read-only",
            "-C",
            str(self.workspace),
            "-m",
            self.model,
        ]
        settings = {
            "model_reasoning_effort": self.effort,
            "approval_policy": "never",
            "forced_login_method": "chatgpt",
            "project_doc_max_bytes": 0,
            "web_search": "disabled",
            "memories.use_memories": False,
            "memories.generate_memories": False,
            "features.unbounded_connection_retries": False,
            "model_instructions_file": str(inputs / "instructions.txt"),
        }
        if self.service_tier is not None:
            settings["service_tier"] = self.service_tier
            if self.service_tier == "default":
                settings["features.fast_mode"] = False
        for key, value in settings.items():
            command += ["-c", f"{key}={json.dumps(value)}"]
        for feature in self.disabled:
            command += ["--disable", feature]
        command += ["--enable", "skip_host_skill_discovery"]
        if self.session_id:
            command += ["resume", self.session_id]
        command += [
            "--output-schema",
            str(inputs / "schema.json"),
            "--output-last-message",
            str(directory / "final.json"),
        ]
        for path in images:
            command += ["--image", str(path)]
        command += ["--", "-"]  # Keep the stdin sentinel out of --image's variadic values.
        # Nested Codex must not inherit this desktop thread's remote payload,
        # instructions, permissions, or thread identity. Authentication stays native.
        child_env = {k: v for k, v in os.environ.items() if not k.startswith("CODEX_")}
        child_env["CODEX_HOME"] = str(self.codex_home)
        write_once(
            directory / "invocation.json",
            {
                "argv": command,
                "version": self.version,
                "role": self.role,
                "model": self.model,
                "effort": self.effort,
                "requested_service_tier": self.service_tier,
                "context": "native_episode_or_transaction_session_incremental",
                "resumed_session_id": self.session_id,
                "new_prompt_bytes": len(request.prompt.encode()),
                "native_instruction_bytes": len(request.instructions.encode()),
                "image_count": len(images),
                "http_attempts": None,
                "internal_retries": "not_observable_from_exec_events",
            },
        )
        append(
            self.root / 'native_dispatch_waits.jsonl',
            {
                'attempt_id': attempt,
                'at': time.time(),
                'state': 'waiting',
                'scope': 'Harness clients sharing CODEX_HOME; no model call reserved yet',
            },
        )
        # Acquisition, including interrupted waiting, is outside the request's
        # UNKNOWN handling and timeout. The lock ends immediately after Popen.
        pause_path = (self.root.parent if self.role == 'manager' else self.root) / 'PAUSE'
        admitted = False
        try:
            with NativeDispatch(self.codex_home, pause_path=pause_path) as dispatch:
                admitted = True
                append(
                    self.root / 'native_dispatch_waits.jsonl',
                    {
                        'attempt_id': attempt,
                        'at': time.time(),
                        'state': 'admitted',
                        'wait_seconds': dispatch.wait_seconds,
                        'interval_seconds': dispatch.interval_seconds,
                        'qualification': 'Total pre-dispatch wait, including lock/cooldown and any operator PAUSE; not exclusively pacing time',
                    },
                )
                self._state(attempt, "prepared")
                started = time.monotonic()
                process = None
                native = None
                try:
                    with (directory / "events.jsonl").open("wb") as stdout, (
                        directory / "stderr.log"
                    ).open("wb") as stderr:
                        if self.budget is not None:
                            self.budget.reserve(attempt, self.role)
                        dispatch.prepare_launch(attempt)
                        try:
                            process = subprocess.Popen(
                                command,
                                stdin=subprocess.PIPE,
                                stdout=stdout,
                                stderr=stderr,
                                env=child_env,
                                start_new_session=True,
                            )
                        except OSError:
                            dispatch.spawn_rejected()
                            raise
                        dispatch.process_started()
                        self._state(
                            attempt,
                            "process_started",
                            pid=process.pid,
                            pre_dispatch_wait_seconds=dispatch.wait_seconds,
                        )
                        try:
                            process.communicate(request.prompt.encode(), timeout=self.timeout)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGTERM)
                            try:
                                process.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                os.killpg(process.pid, signal.SIGKILL)
                                process.wait()
                            raise CodexCliFailure(
                                "CLI timed out; outcome unknown; no automatic retry"
                            )
                    native = self._archive(directory, request.context_proof)
                    thread, usage = native["thread_id"] or self.session_id, native["usage"]
                    if self.session_id is not None and thread != self.session_id:
                        raise CodexCliFailure(
                            'Resume returned a different session; no action accepted'
                        )
                    if thread is None:
                        raise CodexCliFailure('Native session identity missing')
                    if (
                        process.returncode
                        or not native["completed_turns"]
                        or native["unexpected_item_types"]
                        or not (directory / "final.json").exists()
                    ):
                        raise CodexCliFailure(
                            "CLI incomplete or used an unexpected tool; inspect local evidence"
                        )
                    result = json.loads((directory / "final.json").read_text())
                    arguments_json = result["arguments_json"]
                    try:
                        arguments = json.loads(arguments_json)
                    except json.JSONDecodeError:
                        # The host rejects malformed inner arguments in the same
                        # session. Only a known tool in a completed turn reaches it.
                        pass
                    else:
                        if not isinstance(arguments, dict):
                            raise CodexCliFailure("CLI returned an invalid robot tool object")
                        arguments_json = json.dumps(arguments)
                    # A complete legacy stop request is routed to the policy's
                    # zero-action rejection, never advertised as a valid tool.
                    stale_stop = self.role == 'policy' and result['tool'] == 'give_up'
                    if result["tool"] not in request.tool_names and not stale_stop:
                        raise CodexCliFailure("CLI returned an invalid robot tool object")
                    response = {
                        "id": f"codex:{thread}:{attempt}",
                        "model": self.model,
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": attempt,
                                            "type": "function",
                                            "function": {
                                                "name": result["tool"],
                                                "arguments": arguments_json,
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": usage or {},
                    }
                    write_once(directory / "visible_response.json", response)
                    self._state(
                        attempt,
                        "turn_complete",
                        thread_id=thread,
                        usage=usage,
                        native_completed_turns=native["completed_turns"],
                        wall_seconds=time.monotonic() - started,
                    )
                    self.session_id = thread
                    self._messages_ref = messages
                    self._submitted = len(messages)
                    self._tools_signature = request.signature
                    manifest = (inputs / 'image_manifest.json').read_bytes()
                    self.last_delivery = {
                        'native_attempt_id': attempt,
                        'native_session_id': thread,
                        'manifest_sha256': hashlib.sha256(manifest).hexdigest(),
                        'automatic_experience_sha256': hashlib.sha256(
                            json.dumps(
                                request.payload['current_readout']['automatic_experience'],
                                sort_keys=True,
                                ensure_ascii=False,
                            ).encode()
                        ).hexdigest()
                        if request.payload.get('current_readout', {}).get('automatic_experience')
                        is not None
                        else None,
                        'views': [
                            {k: v for k, v in row.items() if k != 'path'}
                            for row in json.loads(manifest)
                        ],
                    }
                    if request.statement_input is not None:
                        # After a compaction we require a new full delivery in
                        # the active window, even if a summary might retain it.
                        self.last_delivery.update(
                            retained_planning_statement(
                                request.context_proof,
                                thread,
                                request.prompt_sha256,
                                request.statement_input,
                            )
                        )
                        self._automatic_statement_input = self.last_delivery.get(
                            'automatic_statement_in_context'
                        )
                    navigation = (request.preparation or {}).get('decision_question')
                    if navigation:
                        self.last_delivery['decision_question_navigation'] = navigation['id']
                    if request.question_input:
                        self._decision_question_input = request.question_input
                        self.last_delivery['decision_question_retained'] = bool(
                            retained_planning_statement(
                                request.context_proof,
                                thread,
                                request.prompt_sha256,
                                request.question_input['sha256'],
                            )
                        )
                        if request.new_question:
                            self.last_delivery['decision_question_input'] = request.new_question
                    if request.repeat is not None:
                        self.last_delivery['automatic_experience_repeat'] = {
                            **request.repeat,
                            'prior_input_still_in_native_window': self._automatic_statement_input
                            == request.repeat['prior_input_sha256']
                            and self.last_delivery.get('automatic_context_window')
                            == request.repeat['native_context_window'],
                        }
                    self._automatic_repeat = None
                    return response
                except BaseException as error:
                    self._failed = True
                    if process is not None and process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                    if native is None:
                        native = self._archive(directory)
                    self._last_native = native
                    self._state(
                        attempt,
                        "pre_dispatch_rejected"
                        if process is None
                        else "turn_rejected"
                        if native["completed_turns"]
                        else "turn_failed"
                        if native["explicit_failure"]
                        else "outcome_unknown",
                        error_type=type(error).__name__,
                        thread_id=native["thread_id"],
                        usage=native["usage"],
                        native_completed_turns=native["completed_turns"],
                        wall_seconds=time.monotonic() - started,
                    )
                    raise
        except BaseException as error:
            if not admitted:
                append(
                    self.root / 'native_dispatch_waits.jsonl',
                    {
                        'attempt_id': attempt,
                        'at': time.time(),
                        'state': 'aborted_before_dispatch',
                        'error_type': type(error).__name__,
                        'model_call_reserved': False,
                    },
                )
            raise

    def summary(self):
        meter = summarize_role(self.root)
        invocations = [m for m in meter['models'] if m.get('cli_invocations')]
        return {
            **meter,
            "transport": "codex_cli",
            "role": self.role,
            "model": self.model if len(invocations) <= 1 else 'mixed',
            "effort": self.effort if len(invocations) <= 1 else 'mixed',
            "action_responses_accepted": meter['structured_responses_accepted']
            if self.role == 'policy'
            else 0,
        }
