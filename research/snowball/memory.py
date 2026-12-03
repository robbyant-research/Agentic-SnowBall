"""One transactional authority for claims, provenance and read-time dependencies."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .instances import claim_provenance, version_sources
from .segments import SegmentReader
from .snapshots import sha256_file
from .state import evidence_receipt, evidence_state
from .storage import cases, search
from .storage.encoding import encoded as encoded
from .storage.schema import MEMORY_SCHEMA
from .trace import write_once


class MemoryStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(MEMORY_SCHEMA)
        self._search_revision = None
        self._segments = SegmentReader(self.db)
        self._batch_depth = 0

    @contextmanager
    def transaction(self):
        if self._batch_depth:
            yield
        else:
            with self.db:
                yield

    def submit_batch(self, patches, **kwargs):
        """A management publication cannot partially commit claims or pending events."""

        class RejectedBatch(Exception):
            pass

        decisions = []
        try:
            with self.db:
                self._batch_depth += 1
                try:
                    decisions = [self.submit(patch, **kwargs) for patch in patches]
                    if any(not item['accepted'] for item in decisions):
                        raise RejectedBatch()
                finally:
                    self._batch_depth -= 1
        except RejectedBatch:
            self._search_revision = None
            return [
                {
                    **item,
                    'validation_accepted': item['accepted'],
                    'accepted': False,
                    'revision': None,
                    'reason': 'batch_rolled_back' if item['accepted'] else item['reason'],
                }
                for item in decisions
            ], False
        return decisions, True

    def read_segments(self, query: str, **kwargs) -> dict:
        return self._segments.read(query, **kwargs)

    @property
    def revision(self) -> int:
        return self.db.execute("SELECT COALESCE(MAX(revision),0) FROM claims").fetchone()[0]

    def freeze(self, path: Path) -> dict:
        if path.exists():
            raise ValueError("Snapshot path already exists")
        path.parent.mkdir(parents=True, exist_ok=True)
        target = sqlite3.connect(path)
        self.db.backup(target)
        revision = target.execute("SELECT COALESCE(MAX(revision),0) FROM claims").fetchone()[0]
        target.close()
        manifest = {
            "revision": revision,
            "sha256": sha256_file(path),
            "scope": "complete_database_including_evidence_interpretations",
        }
        write_once(path.with_suffix(".manifest.json"), manifest)
        return manifest

    @classmethod
    def fork_snapshot(cls, snapshot: Path, target: Path) -> tuple["MemoryStore", dict]:
        manifest = json.loads(snapshot.with_suffix(".manifest.json").read_text())
        if sha256_file(snapshot) != manifest["sha256"]:
            raise ValueError("Frozen database hash mismatch")
        if target.exists():
            raise ValueError("Evaluation branch already exists")
        source = sqlite3.connect(f"file:{snapshot}?mode=ro&immutable=1", uri=True)
        copied = sqlite3.connect(target)
        try:
            source.backup(copied)
        finally:
            copied.close()
            source.close()
        # Initialize the copied schema: backup replaces indexes made before it.
        branch = cls(target)
        if branch.revision != manifest["revision"]:
            raise ValueError("Frozen database revision mismatch")
        return branch, manifest

    def _register(self, reference: dict, payload: dict) -> None:
        if not (
            reference["visibility"] == "policy"
            or (
                reference["visibility"] == "recorded_not_exposed"
                and reference["kind"] == "execution_frame"
            )
        ):
            raise ValueError("Private evaluation is not eligible memory evidence")
        path = Path(reference["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != reference["sha256"]:
            raise ValueError("Evidence hash mismatch")
        original = json.loads(path.read_text())
        if encoded(original['payload']) != encoded(payload) or any(
            original[key] != reference[key] for key in ('id', 'kind', 'sequence', 'visibility')
        ):
            raise ValueError('Evidence payload or identity differs from its hashed original')
        self.db.execute(
            "INSERT OR IGNORE INTO evidence VALUES(?,?,?,?,?,?,?)",
            (
                reference["id"],
                reference["id"].rsplit(":e", 1)[0],
                reference["sequence"],
                reference["kind"],
                str(path),
                reference["sha256"],
                encoded(payload),
            ),
        )
        if reference["kind"] == "observation" and "dependencies" in payload:
            self.db.execute(
                "INSERT OR IGNORE INTO observation_dependencies VALUES(?,?)",
                (reference["id"], encoded(payload["dependencies"])),
            )

    def register(self, reference: dict, payload: dict) -> None:
        with self.transaction():
            self._register(reference, payload)

    def evidence_payload(self, source: str) -> dict:
        row = self.db.execute("SELECT payload FROM evidence WHERE id=?", (source,)).fetchone()
        if row is None:
            raise ValueError("Unknown evidence")
        payload = json.loads(row[0])
        coordinate = self.db.execute(
            'SELECT canonical,derivation FROM observation_coordinates WHERE observation_id=?',
            (source,),
        ).fetchone()
        if coordinate is not None:
            payload['canonical_state'] = json.loads(coordinate[0])
            payload['coordinate_derivation'] = json.loads(coordinate[1])
        return payload

    def flag_review(self, revision: int, *, reason: str, details: dict) -> None:
        with self.transaction():
            self.db.execute(
                'INSERT INTO claim_reviews VALUES(?,?,?,?)',
                (revision, 'NEEDS_WORK', reason, encoded(details)),
            )

    def _capsule_view(self, capsule: dict) -> dict:
        return {
            **capsule,
            'before_state': evidence_state(self.evidence_payload(capsule['before_observation_id'])),
            'post_state': evidence_state(self.evidence_payload(capsule['post_observation_id'])),
            'execution': evidence_receipt(self.evidence_payload(capsule['receipt_id'])),
        }

    def publish_attachment(
        self,
        reference: dict,
        payload: dict,
        *,
        observation_id: str,
        dependencies: dict,
        capsule: dict | None,
    ) -> None:
        with self.transaction():
            self._register(reference, payload)
            self.db.execute(
                "INSERT OR REPLACE INTO observation_dependencies VALUES(?,?)",
                (observation_id, encoded(dependencies)),
            )
            if capsule is not None:
                self.db.execute(
                    "INSERT INTO pending_events(event_id,episode,event_kind,capsule) VALUES(?,?,?,?)",
                    (
                        reference["id"],
                        reference["id"].rsplit(":e", 1)[0],
                        "slipped",
                        encoded(capsule),
                    ),
                )

    def pending(self, focus_id: str | None = None) -> list[dict]:
        return [
            {"pending_event_id": r["event_id"], **self._capsule_view(json.loads(r["capsule"]))}
            for r in self.db.execute(
                "SELECT * FROM pending_events WHERE status='pending' "
                "ORDER BY (event_id=?) DESC,rowid LIMIT 2",
                (focus_id,),
            )
        ]

    @property
    def pending_count(self) -> int:
        return self.db.execute(
            "SELECT COUNT(*) FROM pending_events WHERE status='pending'"
        ).fetchone()[0]

    def attachment_event_at(self, observation_id: str, arm: str):
        return self.db.execute(
            "SELECT id FROM evidence WHERE kind='attachment_change' "
            "AND json_extract(payload,'$.observation_id')=? AND json_extract(payload,'$.arm')=?",
            (observation_id, arm),
        ).fetchone()

    def annotate_observation(self, observation_id: str, dependencies: dict[str, str]) -> None:
        """Revise derived binding interpretation; the original observation stays immutable."""
        with self.transaction():
            self.db.execute(
                "INSERT OR REPLACE INTO observation_dependencies VALUES(?,?)",
                (observation_id, encoded(dependencies)),
            )

    def evidence_ids(self, revision: int) -> list[str]:
        return version_sources(self.db, revision)

    def provenance_at(self, revision: int) -> dict:
        return claim_provenance(self.db, revision)

    def _latest(self, claim_id: str, at: int | None = None) -> sqlite3.Row | None:
        return self.db.execute(
            "SELECT * FROM claims WHERE id=? AND revision<=? ORDER BY revision DESC LIMIT 1",
            (claim_id, self.revision if at is None else at),
        ).fetchone()

    def normalize_patch(self, patch: dict) -> dict:
        """Explicit action witnesses are sources, including their real starting observation."""
        return cases.normalize_patch(self, patch)

    def submit(
        self,
        patch: dict,
        *,
        allowed_sources: set[str],
        cutoff: dict[str, int],
        dependencies: dict[str, str],
        episode: str,
        visible_revisions: dict[str, int] | None = None,
    ) -> dict:
        """Accept an auditable provisional claim, never certify VLM text as measurement."""
        return cases.submit_case(
            self,
            patch,
            allowed_sources=allowed_sources,
            cutoff=cutoff,
            dependencies=dependencies,
            episode=episode,
            visible_revisions=visible_revisions,
        )

    def _decision(self, patch: dict, accepted: bool, reason: str, revision: int | None) -> dict:
        with self.transaction():
            self.db.execute(
                "INSERT INTO decisions(patch,accepted,reason,revision) VALUES(?,?,?,?)",
                (encoded(patch), int(accepted), reason, revision),
            )
        return dict(accepted=accepted, reason=reason, revision=revision)

    def read(
        self,
        query: str,
        *,
        context: dict,
        dependencies: dict[str, str],
        episode: str,
        at: int | None = None,
        limit: int = 6,
        current_observation: dict | None = None,
        evidence_cutoff: dict | None = None,
        domain: str | None = None,
        family: str | None = None,
        roles: dict | None = None,
        structured: bool = False,
        include_unresolved: bool = False,
        claim_refs: list | None = None,
        browse: bool = False,
        owned_versions: dict | None = None,
    ) -> dict:
        return search.read_cases(
            self,
            query,
            context=context,
            dependencies=dependencies,
            episode=episode,
            at=at,
            limit=limit,
            current_observation=current_observation,
            evidence_cutoff=evidence_cutoff,
            domain=domain,
            family=family,
            roles=roles,
            structured=structured,
            include_unresolved=include_unresolved,
            claim_refs=claim_refs,
            browse=browse,
            owned_versions=owned_versions,
        )

    def close(self) -> None:
        self.db.close()
