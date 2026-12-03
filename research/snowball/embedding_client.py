"""Client for the episode-local, pinned embedding worker."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import select
import subprocess
import time

from .deployment import DATA_ROOT


class EmbeddingError(ValueError):
    def __init__(self, message, *, worker_error=None):
        super().__init__(message)
        self.worker_error = worker_error


class LocalEncoder:
    """Own the subprocess and validate the identity and shape of its replies."""

    def __init__(self):
        self.path = Path(__file__).with_name('retrieval_encoder.json')
        self.config = json.loads(self.path.read_text())
        worker = self.path.with_name('embedding_worker.py')
        self.signature = hashlib.sha256(self.path.read_bytes() + worker.read_bytes()).hexdigest()
        self.process = None
        self.buffer = b''

    def _response(self, timeout=1200):
        deadline = time.monotonic() + timeout
        while b'\n' not in self.buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.process.stdout], [], [], remaining)[0]:
                self.close()
                raise EmbeddingError('Local embedding response timed out; index not ready')
            part = os.read(self.process.stdout.fileno(), 65536)
            if not part:
                self.close()
                raise EmbeddingError('Local embedding worker exited; index not ready')
            self.buffer += part
        line, self.buffer = self.buffer.split(b'\n', 1)
        try:
            return json.loads(line)
        except (ValueError, UnicodeDecodeError) as error:
            self.close()
            raise EmbeddingError('Invalid local embedding protocol') from error

    def encode(self, items):
        if self.process is None:
            try:
                self.process = subprocess.Popen(
                    [
                        str(DATA_ROOT / self.config['python']),
                        str(Path(__file__).with_name('embedding_worker.py')),
                        str(DATA_ROOT / self.config['model_path']),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    env={
                        **os.environ,
                        'HF_HUB_OFFLINE': '1',
                        'TRANSFORMERS_OFFLINE': '1',
                        'TOKENIZERS_PARALLELISM': 'false',
                        'PYTHONNOUSERSITE': '1',
                    },
                )
            except OSError as error:
                raise EmbeddingError('Pinned local encoder could not start; index not ready') from error
            hello = self._response()
            if hello.get('status') != 'READY':
                self.close()
                raise EmbeddingError(hello.get('reason', 'Local encoder startup did not pass'))
            if (hello.get('status'), hello.get('signature'), hello.get('dimension')) != (
                    'READY', self.signature, self.config['dimension']):
                self.close()
                raise EmbeddingError('Local encoder identity mismatch')
        try:
            self.process.stdin.write((json.dumps({'items': items}, ensure_ascii=False) + '\n').encode())
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            self.close()
            raise EmbeddingError('Local embedding worker unavailable') from error
        response = self._response()
        if response.get('status') != 'PASS' or response.get('signature') != self.signature:
            raise EmbeddingError(
                response.get('reason', 'Local encoder did not return PASS'), worker_error=response.get('error')
            )
        vectors = response.get('vectors', [])
        if len(vectors) != len(items):
            raise EmbeddingError('Embedding count mismatch')
        for vector in vectors:
            if (len(vector) != self.config['dimension'] or
                    any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in vector) or
                    abs(sum(x*x for x in vector) - 1) > .001):
                raise EmbeddingError('Invalid normalized embedding')
        return vectors

    def close(self):
        if self.process is not None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process.stdout.close()
            self.process = None
            self.buffer = b''
