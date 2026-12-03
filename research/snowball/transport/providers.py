"""Resolve each role's model backend at the episode composition boundary."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Protocol
from urllib.parse import urlsplit

from ..budget import CallBudget
from .history_formats import HISTORY_FORMATS
from .messages_wire import MAX_REQUEST_BYTES, MAX_REQUEST_IMAGES


OPENAI_BASE_URL = 'https://api.openai.com/v1'
ANTHROPIC_BASE_URL = 'https://api.anthropic.com/v1'
ROLE_MODELS = {'primary': ('gpt-6-astra', 'medium'), 'manager': ('gpt-6.1-sol', 'xhigh')}
OPENAI_COMPACTION = {'gpt-6-astra': 200_000, 'gpt-6.1-sol': 380_000}
BACKENDS = ('openai_responses', 'codex_cli', *HISTORY_FORMATS)


class ModelClient(Protocol):
    """The policy and manager consume the same structured host-tool reply."""

    budget: CallBudget
    session_id: str | None
    last_attempt_id: str | None
    last_delivery: dict | None

    def complete(self, messages: list[dict], tools: list[dict]) -> dict: ...
    def start_transaction(self) -> None: ...
    def summary(self) -> dict: ...


@dataclass(frozen=True)
class ModelSettings:
    backend: str
    model: str
    effort: str | None
    tier: str | None
    base_url: str = OPENAI_BASE_URL
    credential_env: str = 'OPENAI_API_KEY'
    compact_threshold: int | None = None
    max_output_tokens: int = 32_768
    background_timeout: int | None = None
    queue_recovery_seconds: int | None = None
    background: bool = False
    max_request_bytes: int | None = None
    max_request_images: int | None = None
    reported_model: str | None = None
    inline_stream: bool = False
    prune_old_images_to_fit: bool = False
    evidence_max_images: int = 6
    reported_model_aliases: tuple[str, ...] = ()
    native_tool_calls: bool = False
    compact_host_json_to_fit: bool = False


def _background_settings(protocol, role, raw, model, effort, tier):
    timeout = protocol.get('responses_background_timeout_seconds', 600)
    if type(timeout) is not int or not 600 <= timeout <= 3600:
        raise ValueError('Responses background timeout must be between 600 and 3600 seconds')
    if 'api' in raw or tier != 'default':
        raise ValueError(f'{role} background Responses requires the official endpoint and default tier')
    for name in ('model', 'effort'):
        if name not in raw:
            raise ValueError(f'{role}.{name} is required for background Responses')
    if effort is None:
        raise ValueError(f'{role}.effort is required for the legacy background transport')
    compact = raw.get('compact_threshold')
    output = raw.get('max_output_tokens')
    for name, value in (('compact_threshold', compact), ('max_output_tokens', output)):
        if type(value) is not int or value < 1:
            raise ValueError(f'{role}.{name} must be a positive integer')
    recovery = raw.get('queue_recovery_seconds')
    if recovery is not None and (type(recovery) is not int or recovery < 60):
        raise ValueError(f'{role}.queue_recovery_seconds must be at least 60')
    return ModelSettings(
        'openai_responses', model, effort, tier, compact_threshold=compact,
        max_output_tokens=output, background_timeout=timeout, queue_recovery_seconds=recovery,
    )


def _endpoint(role, api, default_base, default_env):
    base = api.get('base_url', default_base)
    if not isinstance(base, str):
        raise ValueError(f'{role}.api.base_url must be an HTTPS base URL')
    base = base.rstrip('/')
    url = urlsplit(base)
    if (url.scheme != 'https' or not url.hostname or url.username or url.password
            or url.query or url.fragment or any(c.isspace() for c in base)):
        raise ValueError(f'{role}.api.base_url must be an HTTPS base URL without credentials')
    env = api.get('credential_env', default_env)
    if not isinstance(env, str) or not re.fullmatch(r'[A-Z_][A-Z0-9_]*', env):
        raise ValueError(f'{role}.api.credential_env must be an environment variable name')
    if base != default_base and env == default_env:
        raise ValueError(f'{role} must configure a separate credential variable for a custom endpoint')
    return base, env


def _read_api_settings(role, raw, model, effort, tier):
    api = raw.get('api', {})
    if not isinstance(api, dict) or api.keys() - {
        'base_url', 'credential_env', 'compact_threshold', 'max_output_tokens', 'background',
        'inline_stream', 'reported_model',
    }:
        raise ValueError(f'{role}.api contains an unsupported option')
    base, env = _endpoint(role, api, OPENAI_BASE_URL, 'OPENAI_API_KEY')
    tier = 'priority' if tier == 'fast' else tier or 'default'
    if tier not in ('default', 'priority', 'auto', 'flex', 'scale'):
        raise ValueError(f'{role}.service_tier is unsupported by the Responses backend')
    compact = api.get(
        'compact_threshold', OPENAI_COMPACTION.get(model) if base == OPENAI_BASE_URL else None
    )
    output = api.get('max_output_tokens', 32_768)
    background = api.get('background', False)
    inline = api.get('inline_stream', False)
    reported = api.get('reported_model')
    if compact is not None and (type(compact) is not int or compact < 1):
        raise ValueError(f'{role}.api.compact_threshold must be positive or null')
    if type(output) is not int or output < 1:
        raise ValueError(f'{role}.api.max_output_tokens must be positive')
    if type(background) is not bool:
        raise ValueError(f'{role}.api.background must be a JSON boolean')
    if type(inline) is not bool:
        raise ValueError(f'{role}.api.inline_stream must be a JSON boolean')
    if inline and background:
        raise ValueError(f'{role} must choose either inline streaming or background retrieval')
    if reported is not None and (not isinstance(reported, str) or not reported
                                 or any(char.isspace() for char in reported)):
        raise ValueError(f'{role}.api.reported_model must be an explicit model ID')
    return ModelSettings('openai_responses', model, effort, tier, base, env, compact, output,
                         background=background, inline_stream=inline, reported_model=reported)


def _history_settings(role, backend, raw):
    messages = backend == 'anthropic_messages'
    model, effort = raw.get('model'), raw.get('effort')
    if not isinstance(model, str) or not model or any(char.isspace() for char in model):
        raise ValueError(f'{role}.model must specify an explicit model ID')
    if effort is not None and (not isinstance(effort, str) or not effort.strip()):
        raise ValueError(f'{role}.effort must be a nonempty string or null')
    if messages and effort is not None and effort not in ('low', 'medium', 'high', 'xhigh', 'max'):
        raise ValueError(f'{role}.effort is unsupported by Messages')
    if raw.get('service_tier', 'default') != 'default':
        raise ValueError(f'{role} {backend} sends no service-tier override')
    api = raw.get('api', {})
    allowed = {
        'base_url', 'credential_env', 'max_output_tokens', 'max_request_bytes', 'max_request_images'
    }
    if not messages:
        allowed.update(('reported_model', 'reported_model_aliases', 'inline_stream',
                        'prune_old_images_to_fit', 'native_tool_calls', 'compact_host_json_to_fit'))
        if role == 'manager':
            allowed.add('evidence_max_images')
    if not isinstance(api, dict) or api.keys() - allowed:
        raise ValueError(f'{role}.api contains an unsupported option')
    defaults = (ANTHROPIC_BASE_URL, 'ANTHROPIC_API_KEY') if messages else (None, None)
    base, env = _endpoint(role, api, *defaults)
    reserved = {'OPENAI_API_KEY', 'SNOWBALL_OPENAI_KEY_FILE', 'CREDENTIALS_DIRECTORY'}
    if not messages:
        reserved.add('ANTHROPIC_API_KEY')
    if env in reserved:
        raise ValueError(f'{role} must use a separate credential for this API')
    reported = api.get('reported_model', model)
    if not isinstance(reported, str) or not reported or any(char.isspace() for char in reported):
        raise ValueError(f'{role}.api.reported_model must be a nonempty model ID')
    aliases = api.get('reported_model_aliases', [])
    if (not isinstance(aliases, list)
            or any(not isinstance(name, str) or not name or any(char.isspace() for char in name) for name in aliases)
            or reported in aliases or len(set(aliases)) != len(aliases)):
        raise ValueError(f'{role}.api.reported_model_aliases must list distinct exact additional model IDs')
    output = api.get('max_output_tokens', 32_768 if messages else 4096)
    size = api.get('max_request_bytes', MAX_REQUEST_BYTES if messages else None)
    images = api.get('max_request_images', MAX_REQUEST_IMAGES if messages else None)
    inline = api.get('inline_stream', False)
    native_tools = api.get('native_tool_calls', False)
    prune_images = api.get('prune_old_images_to_fit', False)
    compact_json = api.get('compact_host_json_to_fit', False)
    evidence_images = api.get('evidence_max_images', 6)
    if type(output) is not int or output < 1:
        raise ValueError(f'{role}.api.max_output_tokens must be positive')
    if type(inline) is not bool:
        raise ValueError(f'{role}.api.inline_stream must be a JSON boolean')
    if type(native_tools) is not bool:
        raise ValueError(f'{role}.api.native_tool_calls must be a JSON boolean')
    if type(prune_images) is not bool or (prune_images and size is None):
        raise ValueError(f'{role}.api.prune_old_images_to_fit requires a boolean and a request byte limit')
    if type(compact_json) is not bool or (compact_json and size is None):
        raise ValueError(f'{role}.api.compact_host_json_to_fit requires a boolean and a request byte limit')
    if type(evidence_images) is not int or not 0 <= evidence_images <= 6:
        raise ValueError(f'{role}.api.evidence_max_images must be an integer from zero to six')
    for name, value, max_value in (('max_request_bytes', size, MAX_REQUEST_BYTES),
                                    ('max_request_images', images, MAX_REQUEST_IMAGES)):
        if not messages and value is None:
            continue
        if type(value) is not int or value < 1 or (messages and value > max_value):
            raise ValueError(f'{role}.api.{name} is outside the supported request range')
    return ModelSettings(backend, model, effort, 'default', base, env, max_output_tokens=output,
                         max_request_bytes=size, max_request_images=images, reported_model=reported,
                         inline_stream=inline, prune_old_images_to_fit=prune_images,
                         evidence_max_images=evidence_images, reported_model_aliases=tuple(aliases),
                         native_tool_calls=native_tools, compact_host_json_to_fit=compact_json)


def model_settings(protocol):
    """Resolve frozen settings, including the implicit CLI contract in older files."""
    backend = protocol.get('model_transport', 'codex_cli')
    if backend not in BACKENDS:
        raise ValueError(f'Unsupported model_transport: {backend!r}')
    result = {}
    for role, defaults in ROLE_MODELS.items():
        raw = protocol[role]
        chosen = raw.get('transport', backend)
        if chosen in HISTORY_FORMATS:
            result[role] = _history_settings(role, chosen, raw)
            continue
        model = raw.get('model', defaults[0])
        effort = raw.get('effort', defaults[1])
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f'{role}.model must be a nonempty model ID')
        if effort is not None and (not isinstance(effort, str) or not effort.strip()):
            raise ValueError(f'{role}.effort must be a nonempty string or null')
        if 'service_tier' in raw and raw['service_tier'] is None:
            raise ValueError(f'{role}.service_tier must be a requested tier or omitted')
        tier = raw.get('service_tier', 'fast' if role == 'manager' else None)
        if chosen == 'openai_responses':
            background = 'responses_background_timeout_seconds' in protocol or any(
                name in raw for name in ('compact_threshold', 'max_output_tokens', 'queue_recovery_seconds')
            )
            result[role] = (
                _background_settings(protocol, role, raw, model, effort, tier)
                if background else _read_api_settings(role, raw, model, effort, tier)
            )
        elif chosen == 'codex_cli':
            if 'api' in raw or tier not in (None, 'default', 'fast'):
                raise ValueError(f'{role} Codex client accepts the default and fast tiers')
            if effort is None:
                raise ValueError(f'{role}.effort is required for Codex CLI')
            result[role] = ModelSettings(chosen, model, effort, tier)
        else:
            raise ValueError(f'Unsupported {role} transport: {chosen!r}')
    return result


def api_credential(name):
    """Read a credential supplied by the launcher without putting it into a protocol."""
    direct = os.environ.get(name)
    path = os.environ.get(f'{name}_FILE')
    if direct and path:
        raise ValueError(f'Choose one of {name} and {name}_FILE')
    value = Path(path).read_text().strip() if path else (direct or '').strip()
    if not value or '\n' in value or '\r' in value:
        raise ValueError(f'Supply {name} or {name}_FILE through the environment')
    return value


def credential_variables(models):
    """List model credential inputs to omit from the controller environment."""
    names = {'OPENAI_API_KEY', 'OPENAI_API_KEY_FILE', 'SNOWBALL_OPENAI_KEY_FILE', 'CREDENTIALS_DIRECTORY',
             'ANTHROPIC_API_KEY', 'ANTHROPIC_API_KEY_FILE'}
    for settings in models.values():
        if settings.backend != 'codex_cli':
            names.update((settings.credential_env, settings.credential_env + '_FILE'))
    return sorted(names)


def make_client(root, *, settings, role, budget, timeout=600, hold_paths=()) -> ModelClient:
    if settings.backend == 'codex_cli':
        from ..codex_cli import CodexCliClient

        return CodexCliClient(
            root, role=role, budget=budget, timeout=timeout,
            service_tier=settings.tier, model=settings.model, effort=settings.effort,
        )
    if settings.backend in HISTORY_FORMATS:
        from .explicit_history import ExplicitHistoryClient

        return ExplicitHistoryClient(
            root, settings=settings, role=role, budget=budget, timeout=timeout,
            api_key=api_credential(settings.credential_env),
        )
    if settings.background_timeout is not None:
        from .background_responses import ResponsesClient

        return ResponsesClient(
            root, role=role, budget=budget, timeout=settings.background_timeout,
            service_tier=settings.tier, hold_paths=hold_paths,
            settings={
                'model': settings.model, 'effort': settings.effort,
                'compact_threshold': settings.compact_threshold,
                'max_output_tokens': settings.max_output_tokens,
                'queue_recovery_seconds': settings.queue_recovery_seconds,
            },
        )
    from .openai_responses import OpenAIResponsesClient

    return OpenAIResponsesClient(
        root, settings=settings, role=role, budget=budget, timeout=timeout,
        api_key=api_credential(settings.credential_env),
    )


def model_attempts(summary):
    """Read the role's total without changing the count of historical CLI runs."""
    return summary.get('model_attempts', summary.get('cli_invocations', 0))
