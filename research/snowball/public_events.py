"""Verify an indexed, policy-visible trace record before using its payload."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path


def read_policy_event(run: Path, reference: dict) -> dict:
    path = Path(reference['path']).resolve()
    if (reference['visibility'] != 'policy'
            or path.parent != (run / 'events').resolve()
            or reference['id'] != f"{run.name}:{path.stem}"):
        raise ValueError('Unexpected public source identity')
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != reference['sha256']:
        raise ValueError('The registered public source changed')
    event = json.loads(raw)
    if any(event[key] != reference[key] for key in ('id', 'kind', 'visibility', 'sequence')):
        raise ValueError('The registered public source identity changed')
    return {**event, 'sha256': reference['sha256']}
