"""Rank eligible documents with a derived, content-addressed vector cache."""
from __future__ import annotations

import array
import hashlib
import heapq
import json
import math
from pathlib import Path
import sqlite3

from .embedding_client import EmbeddingError, LocalEncoder


class ProjectionTooLong(ValueError):
    pass


class ProjectionInfrastructureError(RuntimeError):
    pass


class VectorIndex:
    """Rank the authorized document corpus supplied by a memory reader."""

    def __init__(self, cache_path, *, line_id, profile, encoder=None):
        from .perception import PROFILES

        if not isinstance(line_id, str) or not line_id or profile not in PROFILES:
            raise EmbeddingError('An explicit experiment line and supported perception profile are required')
        self.profile = profile
        self.encoder = encoder or LocalEncoder()
        path = Path(cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        expected = {'line_id': line_id, 'profile': profile, 'encoder': self.encoder.signature}
        if path.exists():
            prior = sqlite3.connect('file:' + str(path) + '?mode=ro', uri=True)
            try:
                tables = {row[0] for row in prior.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                actual = dict(prior.execute('SELECT key,value FROM identity')) if 'identity' in tables else None
            finally:
                prior.close()
            if actual != expected:
                raise EmbeddingError('Derived vector cache line/profile/encoder identity differs or header missing')
        self.db = sqlite3.connect(path)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS identity(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
        actual = dict(self.db.execute('SELECT key,value FROM identity'))
        if actual and actual != expected:
            self.db.close()
            raise EmbeddingError('Derived vector cache line/profile/encoder identity differs')
        with self.db:
            self.db.executemany('INSERT OR IGNORE INTO identity VALUES(?,?)', expected.items())
        self.db.execute(
            'CREATE TABLE IF NOT EXISTS retrieval_vectors('
            'encoder TEXT NOT NULL,profile TEXT NOT NULL,schema TEXT NOT NULL,'
            'digest TEXT NOT NULL,vector BLOB NOT NULL,PRIMARY KEY(encoder,profile,schema,digest))'
        )
        self.db.execute(
            'CREATE TABLE IF NOT EXISTS document_versions('
            'version_key TEXT NOT NULL,schema TEXT NOT NULL,digest TEXT NOT NULL,PRIMARY KEY(version_key,schema))'
        )

    def _decode_vector(self, blob):
        try:
            vector = array.array('f')
            vector.frombytes(blob)
        except (ValueError, TypeError) as error:
            raise EmbeddingError('Corrupt derived vector cache; rebuild before searching') from error
        if (len(vector) != self.encoder.config['dimension'] or any(not math.isfinite(x) for x in vector)
                or abs(sum(x * x for x in vector) - 1) > .001):
            raise EmbeddingError('Corrupt derived vector cache; rebuild before searching')
        return vector

    def prewarm_projection(self, text, *, schema):
        """Validate and cache content only, without binding uncommitted versions."""
        digest = hashlib.sha256(text.encode()).hexdigest()
        key = (self.encoder.signature, self.profile, schema, digest)
        lookup = 'SELECT vector FROM retrieval_vectors WHERE encoder=? AND profile=? AND schema=? AND digest=?'
        try:
            row = self.db.execute(lookup, key).fetchone()
            if row is not None:
                self._decode_vector(row[0])
                return {'encoded_texts': 0}
            try:
                encoded = self.encoder.encode([{'key': digest, 'text': text}])[0]
            except EmbeddingError as error:
                if error.worker_error == 'ValueError' and str(error) == 'Text exceeds encoder token limit: ' + digest:
                    raise ProjectionTooLong('Pinned encoder document token limit exceeded') from error
                raise
            blob = array.array('f', encoded).tobytes()
            self._decode_vector(blob)
            with self.db:
                self.db.execute('INSERT OR IGNORE INTO retrieval_vectors VALUES(?,?,?,?,?)', (*key, blob))
            stored = self.db.execute(lookup, key).fetchone()[0]
            self._decode_vector(stored)
            return {'encoded_texts': 1}
        except ProjectionTooLong:
            raise
        except (EmbeddingError, sqlite3.Error, OSError, IndexError, TypeError) as error:
            raise ProjectionInfrastructureError(
                'Knowledge projection validation infrastructure unavailable; preserve the request and repair the '
                'encoder/cache, do not shorten or rewrite the claim: ' + str(error)
            ) from error

    def prepare(self, documents, *, schema, identities=None):
        """Return vectors for the exact versions and canonical text supplied by the reader."""
        namespace = (self.encoder.signature, self.profile, schema)
        if not documents:
            return {}, {}, {'encoder': self.encoder.signature, 'documents': 0,
                            'encoded_texts': 0, 'cached_texts': 0}
        digests = {key: hashlib.sha256(text.encode()).hexdigest() for key, text in documents.items()}
        vectors, missing = {}, {}
        if identities is not None and (set(identities) != set(documents) or any(
            not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value)
            for value in identities.values()
        )):
            raise EmbeddingError('Every authorized document needs its canonical authority row identity')
        # Include the source row's identity so that lawful forks can use distinct projections.
        versions = {
            key: json.dumps(['authority-row-v1', key, identities[key]] if identities is not None else key,
                            sort_keys=True)
            for key in documents
        }
        previous = {}
        cached = {}
        # Read only the version keys and content hashes authorized by this request.
        version_keys = list(dict.fromkeys(versions.values()))
        unique_digests = list(dict.fromkeys(digests.values()))
        for start in range(0, len(version_keys), 400):
            batch = version_keys[start:start + 400]
            placeholders = ','.join('?' for _ in batch)
            previous.update(self.db.execute(
                'SELECT version_key,digest FROM document_versions WHERE schema=? '
                f'AND version_key IN ({placeholders})', (schema, *batch)
            ))
        for start in range(0, len(unique_digests), 400):
            batch = unique_digests[start:start + 400]
            placeholders = ','.join('?' for _ in batch)
            cached.update(self.db.execute(
                'SELECT digest,vector FROM retrieval_vectors '
                f'WHERE encoder=? AND profile=? AND schema=? AND digest IN ({placeholders})', (*namespace, *batch)
            ))
        for key, digest in digests.items():
            prior = previous.get(versions[key])
            if prior is not None and prior != digest:
                raise EmbeddingError('Immutable document projection changed under the same schema')
            if digest in vectors or digest in missing:
                continue
            if digest in cached:
                vectors[digest] = self._decode_vector(cached[digest])
            else:
                missing[digest] = documents[key]
        items = list(missing.items())
        for start in range(0, len(items), 32):
            batch = items[start:start+32]
            encoded = self.encoder.encode([{'key': digest, 'text': text} for digest, text in batch])
            with self.db:
                for (digest, _), vector in zip(batch, encoded):
                    values = array.array('f', vector)
                    self.db.execute(
                        'INSERT INTO retrieval_vectors VALUES(?,?,?,?,?)', (*namespace, digest, values.tobytes())
                    )
                    vectors[digest] = values
        with self.db:
            self.db.executemany(
                'INSERT OR IGNORE INTO document_versions VALUES(?,?,?)',
                [(versions[key], schema, digest) for key, digest in digests.items() if versions[key] not in previous],
            )
        return vectors, digests, {
            'encoder': self.encoder.signature, 'documents': len(documents),
            'encoded_texts': len(missing), 'cached_texts': len(set(digests.values())) - len(missing),
        }

    def rank(self, question, documents, *, schema, limit=20, identities=None):
        vectors, digests, stats = self.prepare(documents, schema=schema, identities=identities)
        if not documents:
            return [], stats
        query = 'Instruct: ' + self.encoder.config['query_instruction'] + '\nQuery: ' + question
        qvector = self.encoder.encode([{'key': 'query', 'text': query}])[0]
        scores = {key: sum(x * y for x, y in zip(vectors[digest], qvector)) for key, digest in digests.items()}
        order = lambda key: (-scores[key], str(key))
        ranking = heapq.nsmallest(limit, scores, key=order) if limit >= 0 else sorted(scores, key=order)[:limit]
        return ranking, stats

    def close(self):
        self.encoder.close()
        self.db.close()
