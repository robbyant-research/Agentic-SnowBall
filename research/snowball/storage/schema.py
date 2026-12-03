"""Initial case and evidence schema for a working memory database."""
from __future__ import annotations


MEMORY_SCHEMA = """
        CREATE TABLE IF NOT EXISTS evidence(
          id TEXT PRIMARY KEY, run TEXT NOT NULL, sequence INTEGER NOT NULL,
          kind TEXT NOT NULL, path TEXT NOT NULL, sha256 TEXT NOT NULL,
          payload TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS evidence_kind ON evidence(kind);
        CREATE INDEX IF NOT EXISTS evidence_run_sequence_kind ON evidence(run,sequence,kind);
        CREATE INDEX IF NOT EXISTS evidence_contract_amendment
          ON evidence(json_extract(payload,'$.contract_id')) WHERE kind='task_contract_amendment';
        CREATE INDEX IF NOT EXISTS evidence_after_receipt
          ON evidence(json_extract(payload,'$.after_receipt')) WHERE kind='observation';
        CREATE INDEX IF NOT EXISTS evidence_attachment_observation
          ON evidence(json_extract(payload,'$.observation_id'))
          WHERE kind IN ('attachment_change','attachment_observation');
        CREATE TABLE IF NOT EXISTS claims(
          revision INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL,
          kind TEXT NOT NULL, module TEXT NOT NULL, text TEXT NOT NULL,
          conditions TEXT NOT NULL, dependencies TEXT NOT NULL,
          epistemic TEXT NOT NULL, status TEXT NOT NULL, scope TEXT,
          UNIQUE(id,revision));
        CREATE TABLE IF NOT EXISTS claim_evidence(
          revision INTEGER REFERENCES claims(revision),
          evidence_id TEXT REFERENCES evidence(id),
          PRIMARY KEY(revision,evidence_id));
        CREATE TABLE IF NOT EXISTS observation_dependencies(
          observation_id TEXT PRIMARY KEY REFERENCES evidence(id), pins TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS decisions(
          n INTEGER PRIMARY KEY, patch TEXT NOT NULL, accepted INTEGER NOT NULL,
          reason TEXT NOT NULL, revision INTEGER);
        CREATE INDEX IF NOT EXISTS decisions_revision ON decisions(revision) WHERE accepted=1;
        CREATE TABLE IF NOT EXISTS pending_events(
          event_id TEXT PRIMARY KEY REFERENCES evidence(id), episode TEXT NOT NULL,
          event_kind TEXT NOT NULL, capsule TEXT NOT NULL,
          status TEXT NOT NULL DEFAULT 'pending', resolved_revision INTEGER REFERENCES claims(revision));
        CREATE TABLE IF NOT EXISTS interaction_evidence(
          revision INTEGER PRIMARY KEY REFERENCES claims(revision),
          relation_type TEXT NOT NULL, capsule TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS claim_grounding(
          revision INTEGER PRIMARY KEY REFERENCES claims(revision),
          entity TEXT NOT NULL, observable TEXT NOT NULL, source_episode TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS claim_reading(
          revision INTEGER PRIMARY KEY REFERENCES claims(revision),
          role TEXT NOT NULL, reference_frame TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS observation_coordinates(
          observation_id TEXT PRIMARY KEY REFERENCES evidence(id),
          canonical TEXT NOT NULL, derivation TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS claim_reviews(
          revision INTEGER PRIMARY KEY REFERENCES claims(revision), verdict TEXT NOT NULL,
          reason TEXT NOT NULL, details TEXT NOT NULL);
        CREATE VIRTUAL TABLE temp.knowledge_search USING fts5(text, conditions);
        """
