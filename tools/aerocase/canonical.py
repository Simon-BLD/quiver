"""Deterministic serialisation and case checksum (docs/case_schema.md §8).

* Canonical form: the case object WITHOUT the ``integrity`` member, serialised as JSON with sorted keys, separators
  (",", ":"), UTF-8 without escaping, no NaN / Infinity; floats in Python's shortest round-trip repr.
* Case checksum: SHA-256 of the canonical bytes, stored in ``integrity.canonical_sha256``.
* File form (what is written to disk): insertion order kept, indent 1, UTF-8, LF, final newline. Reformatting a file
  (whitespace, key order) does not change its checksum; changing any value does.
"""
from __future__ import annotations

import copy
import hashlib
import json


def canonical_bytes(case: dict) -> bytes:
    c = {k: v for k, v in case.items() if k != "integrity"}
    return json.dumps(c, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def case_checksum(case: dict) -> str:
    return hashlib.sha256(canonical_bytes(case)).hexdigest()


def with_checksum(case: dict) -> dict:
    c = copy.deepcopy(case)
    c["integrity"] = {"canonical_sha256": case_checksum(c)}
    return c


def file_text(case: dict) -> str:
    return json.dumps(case, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def load_strict(text: str) -> dict:
    """json.loads that rejects duplicate keys (ValueError with the key) and NaN / Infinity."""
    def hook(pairs):
        seen = {}
        for k, v in pairs:
            if k in seen:
                raise ValueError(f"duplicate key {k!r}")
            seen[k] = v
        return seen

    def bad_constant(name):
        raise ValueError(f"non-finite number {name} not allowed")
    return json.loads(text, object_pairs_hook=hook, parse_constant=bad_constant)
