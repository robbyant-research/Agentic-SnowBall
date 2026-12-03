"""Canonical JSON used for memory rows and their comparisons."""
from __future__ import annotations

import json
from typing import Any


def encoded(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
