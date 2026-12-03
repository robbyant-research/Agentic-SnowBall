"""Bound a historical read to a receiving execution proven by public receipts."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re


def frozen_document(root, path, expected_sha256, label):
    if not isinstance(path, str) or not path or Path(path).is_absolute():
        raise ValueError(f'{label} must be relative to the frozen experiment')
    source = (root/path).resolve()
    if not source.is_relative_to(root):
        raise ValueError(f'{label} lies outside the frozen experiment')
    raw = source.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f'{label} differs from its frozen digest')
    return json.loads(raw), digest


@dataclass(frozen=True)
class ReceiptReplayScope:
    historical_execution: str
    receiving_execution: str
    proof_sha256s: tuple[str, ...]

    @property
    def provenance(self):
        return {
            'historical_execution': self.historical_execution,
            'receiving_execution': self.receiving_execution,
            'public_replay_sha256s': list(self.proof_sha256s),
            'qualification': 'Public receipt replays were checked for these scopes. '
                             'Current applicability depends on the present public evidence.',
        }


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r'[a-f0-9]{64}', value) is not None


def _matching_receipt_replay(proof, archive):
    source = proof['historical']['pins']
    receiver = proof['receiving']['pins']
    if (proof['task'] != archive['task'] or proof['public_task_contract'] != archive['contract']
            or source != archive['static_pins'] or set(receiver) != set(source)
            or any(receiver[key] != value for key, value in source.items() if key != 'execution')
            or receiver['execution'] == source['execution'] or not _digest(receiver['execution'])
            or proof['scoring_enabled'] is not False or proof['new_model_calls'] != 0
            or proof['proposal_controls'] != 0 or type(proof['public_prefix_controls']) is not int
            or proof['public_prefix_controls'] < 1 or proof['all_body_comparison_boundaries_passed'] is not True
            or type(proof['compared_boundaries']) is not int or proof['compared_boundaries'] < 2
            or proof['configuration_delta']['runtime_parameter_fields_differing'] != []
            or not _digest(proof['candidate_source_manifest_sha256'])
            or not _digest(proof['public_receipts_sha256']) or not _digest(proof['admission_sha256'])):
        raise ValueError('Public receipt replay has a different task, score or execution scope')
    return receiver['execution']


def load_receiving_scope(root, proof_refs, archive, *, process_score):
    if proof_refs is None:
        return None
    if process_score is not False or not isinstance(proof_refs, list) or not proof_refs:
        raise ValueError('Receipt-verified historical reads require frozen public replays with scoring disabled')
    received, digests = set(), []
    for record in proof_refs:
        if not isinstance(record, dict) or set(record) != {'path', 'sha256'}:
            raise ValueError('Each public replay requires its relative path and digest')
        proof, digest = frozen_document(root, record['path'], record['sha256'], 'Public receipt replay')
        received.add(_matching_receipt_replay(proof, archive))
        digests.append(digest)
    if len(received) != 1 or len(set(digests)) != len(digests):
        raise ValueError('Public receipt replays must identify one receiving execution')
    return ReceiptReplayScope(archive['static_pins']['execution'], received.pop(), tuple(digests))
