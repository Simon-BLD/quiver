"""Solver-neutral entry point for structural modal data (M18.1; docs/m18/M18_1_preregistration.md, Amendment A).

Every source of modal data is an *adapter* with declared capabilities. Importing and executing a solver are separate
capabilities, each ``implemented`` or ``planned``. A planned capability is listed but refused (SOURCE_NOT_IMPLEMENTED):
there is never a partial or guessed import.

    ds = modalsource.load(spec_or_path, base_dir)      # -> modaldata.ModalDataset (canonical, SI, unit modal mass)

Accepted specifications:
  * the existing importer specs, dispatched by their own ``schema`` (unchanged): ``aerocase-calculix-import/1``,
    ``aerocase-csv-mapping/1``;
  * the wrapper ``aerocase-modal-source/1``:
      {"schema": "aerocase-modal-source/1", "adapter": <name>, "operation": "import" | "execute",
       "spec": {...} | "<path>", "modal_damping": {"values": [...], "convention": "viscous_zeta" | "hysteretic_g",
       "source": "..."}  (optional)}

Modal-model contract (Amendment A.1): real normal modes, finite positive frequencies, unique ids, one declared global
frame. Complex modes (COMPLEX_MODES) and unresolved local nodal frames (LOCAL_FRAME_UNRESOLVED) are refused.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from . import importers, modaldata
from .modaldata import ModalImportError, problem

WRAPPER = "aerocase-modal-source/1"
_ABSENT = object()
NPZ_SCHEMA = "aerocase-modal-npz/1"


@dataclass(frozen=True)
class SourceAdapter:
    name: str
    description: str
    capabilities: dict                       # operation -> "implemented" | "planned"
    formats: tuple = ()
    provides: tuple = ()                     # quantities the source can deliver natively
    normalisation_evidence: tuple = ()       # evidence kinds it can offer
    spec_schema: str | None = None           # legacy spec schema dispatched to this adapter
    notes: str = ""


def _calculix(spec, base):
    P = _calculix_transform_problems(spec, base)
    if P:
        raise ModalImportError(P)
    return importers.import_calculix(spec, base)


def _csv(spec, base):
    return importers.import_csv(spec, base)


def _modal_dataset(spec, base):
    p = _path(spec, base)
    _check_sha(spec, p)
    return modaldata.load_dataset(p)


REGISTRY = {
    "calculix": SourceAdapter(
        "calculix", "CalculiX 2.22 ASCII results (.frd) with the deck (.inp) and printed output (.dat)",
        {"import": "implemented", "execute": "planned"}, (".frd", ".inp", ".dat"),
        ("coordinates", "translations", "frequencies", "connectivity", "constrained", "generalized_mass"),
        ("generalized_mass", "mass_matrix"), "aerocase-calculix-import/1",
        "execution of a separately installed CalculiX: M18.2"),
    "csv_mapping": SourceAdapter(
        "csv_mapping", "CSV table with an explicit column mapping (units, frame, normalisation evidence)",
        {"import": "implemented"}, (".csv",),
        ("coordinates", "translations", "rotations", "frequencies", "constrained"), ("generalized_mass", "declared"),
        "aerocase-csv-mapping/1"),
    "aerocase_modal_npz": SourceAdapter(
        "aerocase_modal_npz", "generic NPZ aerocase-modal-npz/1 (M9.1), routed into the canonical dataset (M18.1)",
        {"import": "implemented"}, (".npz",),
        ("coordinates", "translations", "rotations", "frequencies", "constrained", "lumped_mass"), ("declared", "mass_matrix")),
    "modal_dataset": SourceAdapter(
        "modal_dataset", "Quiver's own canonical dataset aerocase-modal-dataset/1 or /1.1",
        {"import": "implemented"}, (".npz",), ("everything the dataset was built with",), ()),
    "code_aster": SourceAdapter(
        "code_aster", "Code_Aster modal results (MED or documented text export)", {"import": "planned", "execute": "planned"},
        notes="import planned for M18.3, after a licence and distribution review of any MED reader (Amendment A.9)"),
    "pyfem": SourceAdapter(
        "pyfem", "PyFEM (Python finite-element code)", {"import": "planned", "execute": "planned"},
        notes="to be investigated: licence, result-data access; a copyleft solver is never imported (Amendment A.9)"),
    "nastran_op2": SourceAdapter(
        "nastran_op2", "MSC / Simcenter Nastran modal results (OP2)", {"import": "planned"},
        notes="M22; a proprietary executable is never required by the core"),
}
_LOADERS = {"calculix": _calculix, "csv_mapping": _csv, "aerocase_modal_npz": None, "modal_dataset": _modal_dataset}
LEGACY = {a.spec_schema: a.name for a in REGISTRY.values() if a.spec_schema}


def registry() -> list[dict]:
    """Every adapter with its capabilities (Amendment A.2): the honest list of what exists and what is only planned."""
    return [{"name": a.name, "description": a.description, "capabilities": dict(a.capabilities), "formats": list(a.formats),
             "provides": list(a.provides), "normalisation_evidence": list(a.normalisation_evidence),
             "legacy_spec_schema": a.spec_schema, "notes": a.notes} for a in REGISTRY.values()]


# ------------------------------------------------------------------------------------------------------- helpers
def _path(spec, base) -> Path:
    p = Path(spec["path"] if isinstance(spec, dict) else spec)
    return p if p.is_absolute() else Path(base) / p


def _check_sha(spec, p: Path):
    if isinstance(spec, dict) and "sha256" in spec:
        s = spec["sha256"]
        if not (isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)):
            raise ModalImportError([problem("CHECKSUM", str(p), f"sha256 {s!r} is not 64 lowercase hexadecimal digits")])
    if isinstance(spec, dict) and spec.get("sha256") and spec["sha256"] != modaldata.sha256_file(p):
        raise ModalImportError([problem("CHECKSUM", str(p), "file content differs from the declared sha256",
                                        "the file changed since the specification was written")])


def contract_problems(spec) -> list:
    """Pre-dispatch checks of the modal-model contract that a specification can reveal (Amendment A.1)."""
    P = []
    fr = spec.get("frame") if isinstance(spec, dict) else None
    local = isinstance(fr, dict) and (fr.get("kind") in ("local_nodal", "local") or "local_frames" in fr)
    if local or (isinstance(spec, dict) and "local_frames" in spec):
        P.append(problem("LOCAL_FRAME_UNRESOLVED", "frame", "local nodal coordinate systems are declared",
                         "transform the vectors to one global frame before import, or provide the per-node frame "
                         "definitions in a supported format (none is supported yet)"))
    return P


def _calculix_transform_problems(spec, base) -> list:
    """A CalculiX deck with *TRANSFORM defines local nodal systems; the readers do not resolve them (review B F4).
    Only the main deck is scanned (an *INCLUDE file is not followed); without a deck nothing can be checked."""
    inp = (spec.get("files") or {}).get("inp") if isinstance(spec, dict) else None
    if not isinstance(inp, dict) or "path" not in inp:
        return []
    try:
        text = _path(inp, base).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []                               # the importer reports the missing file with its own code
    if any(ln.lstrip().upper().startswith("*TRANSFORM") for ln in text.splitlines()):
        return [problem("LOCAL_FRAME_UNRESOLVED", "files/inp", "the deck defines local nodal systems (*TRANSFORM)",
                        "results in local nodal systems are not supported; remove *TRANSFORM or export global vectors")]
    return []


# --------------------------------------------------------------------------------------------- generic NPZ adapter
def npz_raw(path) -> tuple[dict, dict]:
    """Raw record (NATIVE units, as stored) and build keyword arguments of an aerocase-modal-npz/1 file. Normalised once,
    by modaldata.build (no double scaling: modal.read's SI conversion is not used)."""
    p = Path(path)
    with np.load(p, allow_pickle=False) as d:
        a = {k: d[k] for k in d.files}
    meta = json.loads(str(a.pop("meta_json")[()])) if "meta_json" in a else {}
    if meta.get("schema") != NPZ_SCHEMA:
        raise ModalImportError([problem("SCHEMA", str(p), f"meta_json schema {meta.get('schema')!r} is not {NPZ_SCHEMA!r}")])
    miss = [k for k in ("point_id", "xyz", "translation", "freq_hz", "mode_id") if k not in a]
    if miss:
        raise ModalImportError([problem("MISSING_MEMBER", str(p), f"required members absent: {miss}",
                                        f"{NPZ_SCHEMA} needs point_id, xyz, translation, freq_hz and mode_id")])
    fr = meta.get("frame")
    P = contract_problems({"frame": fr}) if isinstance(fr, dict) else []
    if P:                                       # review C F2: a 'global' kind never hides a local-frame declaration
        raise ModalImportError(P)
    if fr is not None and not (isinstance(fr, dict) and set(fr) == {"kind"} and fr["kind"] == "global"):
        raise ModalImportError([problem("LOCAL_FRAME_UNRESOLVED", str(p), f"unsupported frame declaration {fr!r}",
                                    "the format stores vectors in one global frame; declare none or {'kind': 'global'}")])
    if "local_frames" in meta:
        raise ModalImportError(contract_problems({"local_frames": True}))
    u = meta.get("units") or {}
    if not u.get("length") or not u.get("mass"):
        raise ModalImportError([problem("UNITS_UNDECLARED", str(p), "meta_json units {length, mass} missing")])
    sha = modaldata.sha256_file(p)
    raw = {"point_id": a["point_id"], "xyz": a["xyz"], "translation": a["translation"], "mode_id": a["mode_id"],
           "frequencies": {"value": np.asarray(a["freq_hz"]).tolist(), "unit": "Hz"},
           "mass_unit": u["mass"], "source_label": p.name}
    if "rotation" in a:
        raw["rotation"] = a["rotation"]
        raw["rotation_representation"] = "rotation_vector"
    if "constrained" in a:                       # absent -> unavailable, never all-false (Amendment A.3)
        raw["constrained"] = a["constrained"]    # validated by modaldata.check_raw (review C F3), cast there
    evidence = []
    if meta.get("modal_mass") is not None:
        evidence.append({"kind": "declared", "modal_mass": {"value": float(meta["modal_mass"]), "unit": u["mass"]},
                         "reference": f"{NPZ_SCHEMA} meta_json declaration of {p.name} (sha256 {sha[:16]}...)"})
    if "lumped_mass" in a:                       # translational lumped mass: incomplete, a cross-check only, never a source
        evidence.append({"kind": "mass_matrix", "matrix": sp.diags(np.asarray(a["lumped_mass"], float)).tocsr(),
                         "unit": u["mass"], "complete": False,
                         "label": "lumped translational mass (incomplete: no rotary inertia)"})
    kw = {"length_unit": u["length"], "evidence": evidence, "sign_rule": "as_provided",
          "meta": {"id": p.stem, "description": meta.get("description", ""), "source_format": NPZ_SCHEMA,
                   "structural_model_id": p.stem,
                   "provenance": {"importer": "tools/aerocase/modalsource.npz_adapter", "spec_schema": NPZ_SCHEMA,
                                  "source_files": [{"role": "npz", "path": p.name, "sha256": sha, "bytes": p.stat().st_size}]}}}
    return raw, kw


def npz_adapter(spec, base) -> modaldata.ModalDataset:
    p = _path(spec, base)
    _check_sha(spec, p)
    raw, kw = npz_raw(p)
    if isinstance(spec, dict) and spec.get("frame") is not None:
        kw["frame"] = spec["frame"]
    return modaldata.build(raw, **kw)


_LOADERS["aerocase_modal_npz"] = npz_adapter


# ------------------------------------------------------------------------------------------------------ dispatch
def _read_json_spec(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except OSError as e:
        raise ModalImportError([problem("FILE_NOT_FOUND", str(p), f"cannot read the specification: {e}")]) from None
    except ValueError as e:
        raise ModalImportError([problem("SPEC", str(p), f"not valid JSON: {e}")]) from None


def _inner(spec, base):
    if isinstance(spec, (str, Path)):
        p = _path(spec, base)
        if p.suffix.lower() == ".json":
            return _read_json_spec(p), p.parent
        return {"path": str(p.resolve())}, p.parent          # a data file (e.g. .npz), not a JSON specification
    return spec, Path(base)


def resolve(spec, base_dir="."):
    """(adapter name, operation, inner spec, base dir, damping record) of a specification; raises with codes."""
    if not isinstance(spec, dict):
        raise ModalImportError([problem("SPEC", "spec", "a modal source specification must be a JSON object")])
    sch = spec.get("schema")
    if sch in LEGACY:
        return LEGACY[sch], "import", spec, Path(base_dir), _ABSENT
    if sch != WRAPPER:
        raise ModalImportError([problem("SOURCE_UNKNOWN", "schema", f"unknown specification schema {sch!r}",
                                        f"one of {sorted(LEGACY)} or {WRAPPER}")])
    name, op = spec.get("adapter"), spec.get("operation")
    if name not in REGISTRY:
        raise ModalImportError([problem("SOURCE_UNKNOWN", "adapter", f"unknown adapter {name!r}", f"one of {sorted(REGISTRY)}")])
    caps = REGISTRY[name].capabilities
    if op not in ("import", "execute"):
        raise ModalImportError([problem("OPERATION_UNKNOWN", "operation", f"unknown operation {op!r}", "import or execute")])
    if caps.get(op) != "implemented":
        raise ModalImportError([problem("SOURCE_NOT_IMPLEMENTED", f"{name}/{op}",
                                        f"{name}: {op} is {caps.get(op, 'not offered')}" + (f" ({REGISTRY[name].notes})" if REGISTRY[name].notes else ""),
                                        "use an implemented adapter (modalsource.registry())")])
    inner, base = _inner(spec.get("spec"), base_dir)
    isch = inner.get("schema") if isinstance(inner, dict) else None
    want = REGISTRY[name].spec_schema
    allowed_data = {"aerocase_modal_npz": (None, NPZ_SCHEMA),
                    "modal_dataset": (None, modaldata.SCHEMA, modaldata.SCHEMA_11)}.get(name, (None,))
    if (want and isch != want) or (not want and isch not in allowed_data):
        raise ModalImportError([problem("SOURCE_CONFLICT", "spec", f"adapter {name!r} does not match the inner specification "
                                        f"schema {isch!r}", f"adapter and specification must name the same source")])
    return name, op, inner, base, spec.get("modal_damping", _ABSENT)


def load(spec, base_dir=".") -> modaldata.ModalDataset:
    """The single entry point: specification (dict or path to a JSON file) -> canonical ModalDataset."""
    if isinstance(spec, (str, Path)):
        p = _path(spec, base_dir)
        spec, base_dir = _read_json_spec(p), p.parent
    name, op, inner, base, damping = resolve(spec, base_dir)
    P = contract_problems(inner) + contract_problems(spec)
    if P:
        raise ModalImportError(P)
    ds = _LOADERS[name](inner, base)
    if damping is not _ABSENT:                  # review C F7: an explicit null is validated (and refused)
        ds = modaldata.with_damping(ds, damping)
    return ds


def provenance(ds: modaldata.ModalDataset) -> dict:
    """Common provenance minimum (Amendment A.5), derived in memory."""
    return modaldata.common_provenance(ds)


__all__ = ["REGISTRY", "registry", "load", "resolve", "provenance", "npz_raw", "npz_adapter", "contract_problems", "WRAPPER"]
