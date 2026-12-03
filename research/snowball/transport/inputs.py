"""Select incremental host messages and materialize their verified image attachments."""
from __future__ import annotations

import base64
import hashlib
import json

from ..trace import write_once


def archive_input(messages, directory, *, start, role, workspace, session_id, failure):
    """Only newly supplied host messages/images; native history owns continuity."""
    if start > len(messages):
        raise failure('Host conversation shortened; explicit continuity lost')
    selected = [
        (i, m)
        for i, m in enumerate(messages)
        if i >= start
        and m.get('role') not in ('assistant', 'system')
        and not (
            role == 'policy'
            and isinstance(m.get('content'), str)
            and m['content'].startswith('<SNOWBALL_PREPARATION>')
        )
    ]
    history, images, manifest, image_cache, pending = [], [], [], {}, {}
    for index, message in selected:
        copied = {k: v for k, v in message.items() if k != 'content'}
        content = message.get('content')
        if not isinstance(content, list):
            copied['content'] = content
        else:
            parts = []
            reference = {}
            for part in content:
                if part.get('type') != 'image_url':
                    copy = dict(part)
                    if role == 'policy' and '\n<SNOWBALL_CONTEXT>' in copy.get('text', ''):
                        copy['text'] = copy['text'].split('\n<SNOWBALL_CONTEXT>', 1)[0]
                    parts.append(copy)
                    if part.get('text', '').startswith('RGB_REFERENCE '):
                        reference = json.loads(part['text'].removeprefix('RGB_REFERENCE '))
                    continue
                uri = part['image_url']['url']
                if not uri.startswith('data:image/jpeg;base64,'):
                    raise failure('Only explicitly supplied JPEG observations accepted')
                raw = base64.b64decode(uri.split(',', 1)[1], validate=True)
                digest = hashlib.sha256(raw).hexdigest()
                expected = (
                    'explicit_evidence'
                    if role == 'manager'
                    else {'user': 'new_observation', 'tool': 'historical_case_witness'}.get(
                        message.get('role')
                    )
                )
                if (
                    role == 'policy'
                    and message.get('role') == 'tool'
                    and reference.get('temporal_role') == 'robot_plan_preview'
                ):
                    expected = 'robot_plan_preview'
                if (
                    role == 'policy'
                    and message.get('role') == 'tool'
                    and reference.get('temporal_role') == 'local_rgb_evidence'
                ):
                    expected = 'local_rgb_evidence'
                observed_interval = (role == 'policy' and message.get('role') == 'tool'
                                     and reference.get('temporal_role') == 'historical_observed_interval')
                if observed_interval:
                    expected = 'historical_observed_interval'
                if (
                    not reference
                    or reference.get('temporal_role') != expected
                    or not isinstance(reference.get('observation_id'), str)
                    or not isinstance(reference.get('camera'), str)
                ):
                    raise failure(
                        'Each JPEG requires its own explicit observation/camera/temporal identity'
                    )
                if reference.get('sha256', digest) != digest:
                    raise failure('Supplied historical JPEG differs from its reference')
                if expected == 'historical_case_witness' and (
                    not reference.get('source_episode')
                    or not reference.get('links')
                    or reference.get('sha256') != digest
                ):
                    raise failure(
                        'Historical media requires registered case/witness/source identity'
                    )
                if observed_interval and (
                        not isinstance(reference.get('source_episode'), str)
                        or not reference['source_episode']
                        or not isinstance(reference.get('witness_id'), str)
                        or not reference['witness_id'].startswith(reference['source_episode'] + ':e')
                        or not reference['observation_id'].startswith(reference['source_episode'] + ':e')
                        or reference.get('witness_end') not in ('before', 'after')
                        or reference.get('sha256') != digest):
                    raise failure('Interval RGB requires an exact source receipt and observation endpoint')
                if expected == 'robot_plan_preview' and (
                    reference.get('sha256') != digest
                    or not reference.get('plan_id')
                    or not reference.get('source_RGB_sha256')
                    or not reference.get('public_geometry_sha256')
                ):
                    raise failure(
                        'Preview media requires source RGB, plan and public geometry identity'
                    )
                if expected == 'local_rgb_evidence' or reference.get('view_kind') in (
                    'crop',
                    'thumbnail',
                ):
                    if (
                        reference.get('sha256') != digest
                        or not reference.get('source_RGB_sha256')
                        or reference.get('view_kind') not in ('full', 'crop', 'thumbnail')
                    ):
                        raise failure(
                            'Local RGB views require their own digest, transform and source RGB identity'
                        )
                    if reference.get('view_kind') == 'crop' and not reference.get('roi_xyxy'):
                        raise failure('Crop identity requires exact source pixel bounds')
                path = workspace / 'images' / f'{digest}.jpg'
                if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise failure('Immutable image cache changed')
                pending[path] = raw
                if digest not in image_cache:
                    images.append(path)
                    image_cache[digest] = len(images)
                identity = {**reference, 'attachment': image_cache[digest]}
                parts.append({'type': 'supplied_image', **identity})
                manifest.append(
                    {**identity, 'sha256': digest, 'path': str(path), 'message_index': index}
                )
                reference = {}
            copied['content'] = parts
        history.append(copied)
    # Reject the whole packet before writing any new image cache entries.
    for path, raw in pending.items():
        if not path.exists():
            path.write_bytes(raw)
    write_once(
        directory / 'context_selection.json',
        {
            'new_host_messages': len(selected),
            'previously_submitted_messages': start,
            'native_session_id': session_id,
            'rule': 'append_new_host_messages_only_no_reconstructed_native_history',
        },
    )
    write_once(directory / 'image_manifest.json', manifest)
    return history, images
