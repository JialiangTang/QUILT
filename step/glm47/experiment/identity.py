"""Stable identities for experiment configurations and derived artifacts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping


def canonical_json(value: Mapping) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def configuration_sha256(value: Mapping) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
