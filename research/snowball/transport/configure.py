"""Resolve model presets while writing a new protocol."""

import json
from importlib.resources import files

from ..runtime import call_limits
from .history_formats import HISTORY_FORMATS
from .providers import model_settings

PRESETS = {
    'openai_responses': 'models-openai.json',
    'codex_cli': 'models-codex.json',
    'anthropic_messages': 'models-anthropic.json',
    'chat_completions': 'models-chat.json',
}


def configure_models(draft, transport='openai_responses'):
    presets = files(__package__).joinpath('presets')
    backend = draft.get('model_transport', transport)
    if backend not in PRESETS:
        raise ValueError(f'Unsupported default transport: {backend!r}')
    protocol = {**draft, 'model_transport': backend}
    for role in ('primary', 'manager'):
        role_settings = draft.get(role, {})
        if not isinstance(role_settings, dict):
            raise ValueError(f'The {role} settings must be a JSON object')
        selected = role_settings.get('transport', backend)
        if selected not in PRESETS:
            raise ValueError(f'Unsupported {role} transport: {selected!r}')
        defaults = json.loads(presets.joinpath(PRESETS[selected]).read_text(encoding='utf-8'))
        protocol[role] = {**defaults[role], **role_settings}
    call_limits(protocol)
    for role, settings in model_settings(protocol).items():
        if settings.backend == 'openai_responses' and settings.background_timeout is None:
            protocol[role]['api'] = {
                'base_url': settings.base_url, 'credential_env': settings.credential_env,
                'compact_threshold': settings.compact_threshold, 'max_output_tokens': settings.max_output_tokens,
            }
            if settings.background:
                protocol[role]['api']['background'] = True
            if settings.inline_stream:
                protocol[role]['api']['inline_stream'] = True
            if settings.reported_model:
                protocol[role]['api']['reported_model'] = settings.reported_model
        elif settings.backend in HISTORY_FORMATS:
            protocol[role]['api'] = {
                'base_url': settings.base_url, 'credential_env': settings.credential_env,
                'max_output_tokens': settings.max_output_tokens, 'max_request_bytes': settings.max_request_bytes,
                'max_request_images': settings.max_request_images,
            }
            if settings.backend == 'chat_completions':
                protocol[role]['api']['reported_model'] = settings.reported_model
                if settings.reported_model_aliases:
                    protocol[role]['api']['reported_model_aliases'] = list(settings.reported_model_aliases)
                if settings.inline_stream:
                    protocol[role]['api']['inline_stream'] = True
                if settings.native_tool_calls:
                    protocol[role]['api']['native_tool_calls'] = True
                if settings.prune_old_images_to_fit:
                    protocol[role]['api']['prune_old_images_to_fit'] = True
                if settings.compact_host_json_to_fit:
                    protocol[role]['api']['compact_host_json_to_fit'] = True
                if settings.evidence_max_images != 6:
                    protocol[role]['api']['evidence_max_images'] = settings.evidence_max_images
    return protocol
