"""Structural validation of a case against schemas/aeroelastic-case-1.0.schema.json (docs/case_schema.md §6, level 1).

A deliberately small interpreter of a documented SUBSET of JSON Schema 2020-12 (no third-party package is installed):
  type, required, properties, additionalProperties (bool or schema), enum, const, minimum, maximum, exclusiveMinimum,
  exclusiveMaximum, minItems, maxItems, items, pattern, minLength, oneOf, $ref (local "#/$defs/..."),
  and the annotations $schema, $id, title, description, $defs.
Any other keyword in the schema raises SchemaError, so the schema can never silently use an unsupported rule.
Errors carry the JSON pointer of the offending value, a message and a suggested correction (close matches for unknown
keys, the allowed units of a quantity kind, ...).
"""
from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

SCHEMA_DIR = Path(__file__).resolve().parents[2] / "schemas"
SCHEMAS = {"aeroelastic-case/1.0": SCHEMA_DIR / "aeroelastic-case-1.0.schema.json",
           "aeroelastic-case/1.1": SCHEMA_DIR / "aeroelastic-case-1.1.schema.json",
           "aeroelastic-case/1.2": SCHEMA_DIR / "aeroelastic-case-1.2.schema.json"}
KEYWORDS = {"type", "required", "properties", "additionalProperties", "enum", "const", "minimum", "maximum",
            "exclusiveMinimum", "exclusiveMaximum", "minItems", "maxItems", "items", "pattern", "minLength", "oneOf", "$ref"}
ANNOTATIONS = {"$schema", "$id", "title", "description", "$defs"}


class SchemaError(Exception):
    """The schema itself uses an unsupported keyword or is malformed."""


def load_schema(version: str) -> dict:
    return json.loads(SCHEMAS[version].read_text(encoding="utf-8"))


def ptr(path: tuple) -> str:
    return "/" + "/".join(str(p).replace("~", "~0").replace("/", "~1") for p in path) if path else "/"


def _type_ok(v, t: str) -> bool:
    return {"object": isinstance(v, dict), "array": isinstance(v, list), "string": isinstance(v, str),
            "boolean": isinstance(v, bool), "null": v is None,
            "integer": isinstance(v, int) and not isinstance(v, bool),
            "number": isinstance(v, (int, float)) and not isinstance(v, bool)}[t]


class Validator:
    def __init__(self, schema: dict):
        self.root = schema
        self._check_schema(schema, ())

    def _check_schema(self, s, where):
        if not isinstance(s, dict):
            raise SchemaError(f"schema node at {where} is not an object")
        unknown = set(s) - KEYWORDS - ANNOTATIONS
        if unknown:
            raise SchemaError(f"unsupported schema keywords {sorted(unknown)} at {where}")
        for k in ("properties", "$defs"):
            for name, sub in s.get(k, {}).items():
                self._check_schema(sub, where + (k, name))
        for k in ("items", "additionalProperties"):
            if isinstance(s.get(k), dict):
                self._check_schema(s[k], where + (k,))
        for i, sub in enumerate(s.get("oneOf", [])):
            self._check_schema(sub, where + ("oneOf", i))

    def resolve(self, ref: str) -> dict:
        if not ref.startswith("#/"):
            raise SchemaError(f"only local $ref supported: {ref}")
        node = self.root
        for part in ref[2:].split("/"):
            node = node[part]
        return node

    def errors(self, inst) -> list[dict]:
        out: list[dict] = []
        self._v(inst, self.root, (), out)
        return out

    def _err(self, out, path, code, msg, hint=""):
        out.append({"level": "error", "code": code, "path": ptr(path), "message": msg, "hint": hint})

    def _v(self, v, s, path, out):
        if "$ref" in s:
            s = {**self.resolve(s["$ref"]), **{k: x for k, x in s.items() if k != "$ref"}}
        if "const" in s and v != s["const"]:
            self._err(out, path, "SCHEMA_CONST", f"value {v!r} not allowed", f"must be {s['const']!r}")
            return
        if "enum" in s and v not in s["enum"]:
            key = path[-1] if path else ""
            code = "INVALID_UNIT" if key == "unit" else "SCHEMA_ENUM"
            close = difflib.get_close_matches(str(v), [str(e) for e in s["enum"]], n=1)
            self._err(out, path, code, f"value {v!r} is not one of the allowed options",
                      f"use one of {s['enum']}" + (f" (did you mean {close[0]!r}?)" if close else ""))
            return
        if "oneOf" in s:
            matches = []
            for alt in s["oneOf"]:
                e: list = []
                self._v(v, alt, path, e)
                matches.append(e)
            n_ok = sum(1 for e in matches if not e)
            if n_ok != 1:
                first = min(matches, key=len)
                self._err(out, path, "SCHEMA_ONEOF", f"value {v!r} matches {n_ok} of {len(s['oneOf'])} alternatives",
                          "; ".join(x["hint"] or x["message"] for x in first[:2]))
            return
        if "type" in s:
            ts = s["type"] if isinstance(s["type"], list) else [s["type"]]
            if not any(_type_ok(v, t) for t in ts):
                hint = f"give a value of type {' or '.join(ts)}"
                if "object" in ts and isinstance(v, (int, float)) and not isinstance(v, bool):
                    hint = 'dimensional values must be quantity objects {"value": ..., "unit": ...}'
                self._err(out, path, "SCHEMA_TYPE", f"expected {'/'.join(ts)}, got {type(v).__name__}", hint)
                return
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            for k, op, txt in (("minimum", lambda a, b: a >= b, ">="), ("maximum", lambda a, b: a <= b, "<="),
                               ("exclusiveMinimum", lambda a, b: a > b, ">"), ("exclusiveMaximum", lambda a, b: a < b, "<")):
                if k in s and not op(v, s[k]):
                    self._err(out, path, "SCHEMA_RANGE", f"value {v!r} violates {txt} {s[k]}", f"use a value {txt} {s[k]}")
        if isinstance(v, str):
            if "minLength" in s and len(v) < s["minLength"]:
                self._err(out, path, "SCHEMA_EMPTY", "string too short", f"at least {s['minLength']} characters")
            if "pattern" in s and not re.search(s["pattern"], v):
                self._err(out, path, "SCHEMA_PATTERN", f"{v!r} does not match {s['pattern']}",
                          "identifiers start with a letter and contain only letters, digits, '_', '.', '-'"
                          if s["pattern"].startswith("^[A-Za-z]") else f"use a string matching {s['pattern']}")
        if isinstance(v, list):
            if "minItems" in s and len(v) < s["minItems"]:
                self._err(out, path, "SCHEMA_ITEMS", f"{len(v)} items, at least {s['minItems']} required", f"give at least {s['minItems']} items")
            if "maxItems" in s and len(v) > s["maxItems"]:
                self._err(out, path, "SCHEMA_ITEMS", f"{len(v)} items, at most {s['maxItems']} allowed", f"give at most {s['maxItems']} items")
            if "items" in s:
                for i, x in enumerate(v):
                    self._v(x, s["items"], path + (i,), out)
        if isinstance(v, dict):
            for r in s.get("required", []):
                if r not in v:
                    self._err(out, path + (r,), "MISSING_FIELD", f"required field {r!r} is missing", f"add {r!r}")
            props = s.get("properties", {})
            ap = s.get("additionalProperties", True)
            for k, x in v.items():
                if k in props:
                    self._v(x, props[k], path + (k,), out)
                elif ap is False:
                    close = difflib.get_close_matches(k, list(props), n=1)
                    self._err(out, path + (k,), "UNKNOWN_FIELD", f"unknown field {k!r}",
                              f"did you mean {close[0]!r}?" if close else f"allowed fields: {sorted(props)}")
                elif isinstance(ap, dict):
                    self._v(x, ap, path + (k,), out)
