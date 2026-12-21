"""M10.1 graphical FEM-DLM preprocessor: project model, document generation and the build chain.

A GUI project (``aerocase-gui-project/1``) is a RECIPE. Every artefact is generated from it in the existing, versioned
formats and checked by the existing tools, never by new numerics:

  structure     an M9.2 import specification (existing, or a new one written by the GUI) or a deck only
  interface     M9.2 ``interface.extract`` on the imported modal dataset (selection: node ids | deck node set | plane)
                -> <id>.interface.npz (aerocase-interface-field/1)
  geometry      stations (LE / TE from deck node ids, through-thickness node groups or coordinates), spanwise segments,
                chordwise band -> <id>.geometry.json (aerocase-aero-geometry/1.0); M9.3 ``aeroprep.run`` builds the panel
                mesh, its quality report, the planar-DLM suitability and the capability ladder -> <id>.aeromesh.npz
  coupling      M9.4 ``coupling.build`` from <id>.coupling.json (aerocase-coupling-spec/1): IPS / IPS-R, explicit
                transform, unchanged thresholds and ladder
  case / run    <id>.case.json (aeroelastic-case/1.2, kind 'project') and <id>.run.json (aerocase-flutter-run/1, DLM
                computation NOT allowed); validated by ``validate.validate_file`` and planned by ``flutterrun.prepare``

Frames written into the documents (all right-handed by construction, z = x × y; a reflection cannot be expressed):
  aero    root: the aerodynamic frame (x free stream, y span, z up); the viewer shows everything in this frame
  struct  parent aero: the canonical structural frame of the import, placed by a translation and a rotation ABOUT z
          (the M9.4 coupling transform must keep the surface normal, coupling_geom.check_transform)
  deck    parent struct: the native deck frame, p_struct = o + R (L p_deck) (the import specification's frame)

Writes: drafts under work/gui/drafts/<id>/ (Git-ignored) and saved projects under cases/gui_projects/<id>/ only. An
existing project folder is replaced only with explicit confirmation and only if it is a GUI project; nothing else in
the repository is ever written. No DLM, FE or flutter computation is started here.
"""
from __future__ import annotations

import contextlib
import copy
import errno
import glob
import hashlib
import json
import math
import os
import re
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from . import data as D
from . import fem as FEM
from .filelock import FileLock

ROOT = D.ROOT
SCHEMA = "aerocase-gui-project/1"
PROJECTS_DIR = D.WORKSPACE / "cases" / "gui_projects"   # M10.4: workspace (= ROOT in development)
DRAFTS_DIR = D.WORKSPACE / "work" / "gui" / "drafts"
AERO_STORE = D.WORKSPACE / "work" / "m9_5" / "aero_matrices"
LEGACY_REGISTRY = ROOT / "cases" / "flutter_runs" / "legacy_qss_registry.json"
SOLVER_TEMPLATE = ROOT / "cases" / "synthetic_plate" / "synthetic_plate_segmented_m9_5.case.json"
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_\-]{2,63}$")
REF_SURFACES = ("shell_midsurface", "mean_surface", "planform", "user")
SPACINGS = ("uniform", "cosine")
METHODS = ("ips", "ips_r")
MAX_PANELS_PREVIEW = 20000
from aerocase.units import units_of as _units_of          # noqa: E402  (path set by tools/gui/data.py)

_LENGTH_UNITS = tuple(_units_of("length"))


class PrepError(ValueError):
    def __init__(self, problems: list):
        self.problems = problems
        super().__init__("; ".join(f"{p['code']}: {p['message']}" for p in problems))


def problem(code: str, where: str, message: str, level: str = "error") -> dict:
    return {"level": level, "code": code, "where": where, "message": message}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _relpath(p: Path, base: Path) -> str:
    return Path(os.path.relpath(Path(p).resolve(), Path(base).resolve())).as_posix()


def _json_bytes(doc: dict) -> bytes:
    return (json.dumps(doc, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


# ------------------------------------------------------------------------------------------------ project defaults
def new_project(source: dict, pid: str = "new_project", title: str = "") -> dict:
    """A fresh recipe for a structural source ({"spec": path} or {"inp", "length_unit", "frame"}); nothing is built."""
    return {
        "schema": SCHEMA, "id": pid, "title": title or pid, "description": "",
        "structure": copy.deepcopy(source),
        "interface": {"selection": None, "slopes": "mesh_surface_gradient", "slope_surface": None},
        "frames": {"struct_in_aero": {"origin_m": [0.0, 0.0, 0.0], "angle_z_deg": 0.0}},
        "aerodynamics": {"surface_id": "wing", "reference_surface": {"definition": "shell_midsurface", "note": ""},
                         "stations": [], "segments": [], "chordwise": {"n": 8, "spacing": "uniform"},
                         "b_ref_m": None, "symmetry": "symmetric", "kernel": "quartic",
                         "k_values": [0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5], "mach_numbers": []},
        "coupling": {"method": "ips_r", "load_model": "quarter_chord_point", "modes": None,
                     "augmentation": {"edges": {"leading_edge": True, "trailing_edge": True, "tip": True, "root": False},
                                      "delta_fraction": 0.25, "spacing_fraction": 0.1, "augment_constrained": False,
                                      "tol_chord_frac": 1e-4, "tol_span_frac": 1e-9},
                     "normal_offset_m": None},
        "analysis": None,
    }


# ------------------------------------------------------------------------------------------------ checks (GUI level)
def _num(x, where, P, positive=False, integer=False):
    try:
        v = float(x)
    except (TypeError, ValueError):
        P.append(problem("NOT_A_NUMBER", where, f"{x!r} is not a number"))
        return None
    if not math.isfinite(v) or (positive and v <= 0) or (integer and (v != int(v) or v < 1)):
        P.append(problem("BAD_NUMBER", where, f"{x!r}: expected a {'positive integer' if integer else 'positive number' if positive else 'finite number'}"))
        return None
    return int(v) if integer else v


def _column_problems(model: FEM.FemModel, group, where: str, sid, end: str) -> list:
    """A solid station from a node group: at least two nodes, on one straight line (a through-thickness column)."""
    try:
        k = model.index([int(n) for n in group])
    except (KeyError, ValueError, TypeError) as ex:
        return [problem("NODE_UNKNOWN", where, f"node group: {ex}")]
    if len(set(int(n) for n in group)) < 2:
        return [problem("SOLID_SURFACE_NODE", where, f"station {sid!r} {end.upper()}: a node group of ONE node of a solid model is a "
                        "surface node, not the mean surface; use the through-thickness column (at least two nodes)")]
    X = model.xyz[k] - model.xyz[k].mean(axis=0)
    sv = np.linalg.svd(X, compute_uv=False)
    size = float(np.linalg.norm(np.ptp(model.xyz, axis=0))) or 1.0
    off = float(sv[1]) / math.sqrt(len(k)) if len(sv) > 1 else 0.0
    if off > 1e-6 * size:
        return [problem("NOT_A_COLUMN", where, f"station {sid!r} {end.upper()}: the {len(k)} nodes are not on one line (rms offset "
                        f"{off:.3g} m); the centroid is used as given", "warning")]
    return []


def check(prj: dict, model: FEM.FemModel | None = None) -> list:
    """Recipe checks the existing tools cannot express (they all run afterwards on the generated documents)."""
    P = []
    if prj.get("schema") != SCHEMA:
        P.append(problem("SCHEMA", "schema", f"expected {SCHEMA!r}"))
    if not isinstance(prj.get("id"), str) or not ID_RE.match(prj["id"]):
        P.append(problem("BAD_ID", "id", "project id: 3-64 characters a-z 0-9 _ - (lower case, starting with a letter or digit)"))
    a = prj.get("aerodynamics") or {}
    st = a.get("stations") or []
    if len(st) < 2:
        P.append(problem("TOO_FEW_STATIONS", "aerodynamics.stations", "define at least a root and a tip station (LE and TE each)"))
    ids = [s.get("id") for s in st]
    for d in sorted({x for x in ids if ids.count(x) > 1}):
        P.append(problem("DUPLICATE_STATION", "aerodynamics.stations", f"station id {d!r} used twice"))
    for k, s in enumerate(st):
        if not isinstance(s.get("id"), str) or not re.match(r"^[A-Za-z0-9_\-]{1,32}$", s["id"]):
            P.append(problem("BAD_ID", f"aerodynamics.stations[{k}].id", "station id: 1-32 characters A-Z a-z 0-9 _ -"))
        for e in ("le", "te"):
            r = s.get(e)
            w = f"aerodynamics.stations[{k}].{e}"
            if not r:
                P.append(problem("REFERENCE_MISSING", w, f"station {s.get('id')!r}: {e.upper()} not defined"))
                continue
            if "node" in r:
                if model is not None and "hex20" in model.families:
                    P.append(problem("SOLID_SURFACE_NODE", w, f"station {s.get('id')!r} {e.upper()}: a single node of a solid model lies on "
                                     "the physical surface, not on the DLM mean surface; use the through-thickness column "
                                     "(explicit centroid) or enter coordinates"))
            elif "node_group" in r:
                if not r["node_group"]:
                    P.append(problem("EMPTY_NODE_GROUP", w, "empty node group"))
                elif model is not None and "hex20" in model.families:
                    P += _column_problems(model, r["node_group"], w, s.get("id"), e)
            elif "coordinates" in r:
                c = r["coordinates"]
                if not isinstance(c, dict) or len(c.get("value", [])) != 3:
                    P.append(problem("BAD_COORDINATES", w, "coordinates: {value: [x, y, z], unit}"))
                else:
                    for q, v in enumerate(c["value"]):
                        _num(v, f"{w}.coordinates[{q}]", P)
                    if isinstance(c, dict) and c.get("unit", "m") not in _LENGTH_UNITS:
                        P.append(problem("BAD_UNIT", w, f"length unit {c.get('unit')!r}: one of {_LENGTH_UNITS}"))
                if r.get("frame", "aero") not in ("aero", "struct", "deck"):
                    P.append(problem("BAD_FRAME", w, "coordinate frame must be aero, struct or deck"))
            else:
                P.append(problem("REFERENCE_MISSING", w, "reference must be a node, a node group or coordinates"))
    seg = a.get("segments") or []
    if st and len(seg) != len(st) - 1:
        P.append(problem("SEGMENT_COUNT", "aerodynamics.segments", f"{len(st)} stations need {len(st) - 1} segments (consecutive stations)"))
    n_panels = 0
    nc = _num((a.get("chordwise") or {}).get("n"), "aerodynamics.chordwise.n", P, integer=True)
    if (a.get("chordwise") or {}).get("spacing") not in SPACINGS:
        P.append(problem("BAD_SPACING", "aerodynamics.chordwise.spacing", f"spacing must be one of {SPACINGS}"))
    gid = [g.get("id") or f"s{k + 1}" for k, g in enumerate(seg)]
    for d in sorted({x for x in gid if gid.count(x) > 1}):
        P.append(problem("DUPLICATE_SEGMENT", "aerodynamics.segments", f"segment id {d!r} used twice"))
    for k, g in enumerate(seg):
        if g.get("id") is not None and not (isinstance(g["id"], str) and re.match(r"^[A-Za-z0-9_\-]{1,32}$", g["id"])):
            P.append(problem("BAD_ID", f"aerodynamics.segments[{k}].id", "segment id: 1-32 characters A-Z a-z 0-9 _ -"))
        ns = _num(g.get("n_span"), f"aerodynamics.segments[{k}].n_span", P, integer=True)
        if g.get("span_spacing") not in SPACINGS:
            P.append(problem("BAD_SPACING", f"aerodynamics.segments[{k}].span_spacing", f"spacing must be one of {SPACINGS}"))
        if ns and nc:
            n_panels += ns * nc
    if n_panels > MAX_PANELS_PREVIEW:
        P.append(problem("MESH_TOO_LARGE", "aerodynamics", f"{n_panels} panels exceed the preview limit {MAX_PANELS_PREVIEW}"))
    _num(a.get("b_ref_m"), "aerodynamics.b_ref_m", P, positive=True)
    if (a.get("reference_surface") or {}).get("definition") not in REF_SURFACES:
        P.append(problem("BAD_REFERENCE_SURFACE", "aerodynamics.reference_surface", f"definition must be one of {REF_SURFACES}"))
    if a.get("symmetry") not in ("none", "symmetric", "antisymmetric"):
        P.append(problem("BAD_SYMMETRY", "aerodynamics.symmetry", "none | symmetric | antisymmetric"))
    if a.get("kernel") not in ("quartic", "parabolic"):
        P.append(problem("BAD_KERNEL", "aerodynamics.kernel", "quartic | parabolic"))
    kv = a.get("k_values") or []
    kk = [_num(v, "aerodynamics.k_values", P) for v in kv]
    if len(kk) < 2 or any(v is None or v < 0 for v in kk) or any(b <= c for c, b in zip(kk, kk[1:]) if b is not None and c is not None):
        P.append(problem("BAD_K_VALUES", "aerodynamics.k_values", "at least two non-negative, strictly increasing reduced frequencies"))
    fr = (prj.get("frames") or {}).get("struct_in_aero") or {}
    o = fr.get("origin_m", [0, 0, 0])
    if not isinstance(o, list) or len(o) != 3:
        P.append(problem("BAD_FRAME", "frames.struct_in_aero.origin_m", "origin [x, y, z] in metres"))
    else:
        for q, v in enumerate(o):
            _num(v, f"frames.struct_in_aero.origin_m[{q}]", P)
    _num(fr.get("angle_z_deg", 0.0), "frames.struct_in_aero.angle_z_deg", P)
    c = prj.get("coupling") or {}
    if c.get("method") not in METHODS:
        P.append(problem("BAD_METHOD", "coupling.method", f"method must be one of {METHODS}"))
    if c.get("load_model") != "quarter_chord_point":
        P.append(problem("BAD_LOAD_MODEL", "coupling.load_model", "the flutter chain needs the load model quarter_chord_point"))
    sel = (prj.get("interface") or {}).get("selection")
    if sel is not None and not (isinstance(sel, dict) and len(sel) == 1 and next(iter(sel)) in ("point_ids", "node_set", "plane")):
        P.append(problem("BAD_SELECTION", "interface.selection", "selection: {point_ids: [...]} | {node_set: NAME} | {plane: {...}}"))
    if isinstance(sel, dict) and "point_ids" in sel and len(sel["point_ids"]) < 3:
        P.append(problem("TOO_FEW_INTERFACE_POINTS", "interface.selection", "select at least 3 structural interface nodes"))
    itf = prj.get("interface") or {}
    if itf.get("slopes", "none") not in ("mesh_surface_gradient", "none"):
        P.append(problem("BAD_SLOPES", "interface.slopes", "mesh_surface_gradient | none"))
    ss = itf.get("slope_surface")
    if ss is not None and not (isinstance(ss, dict) and len(ss) == 1 and next(iter(ss)) in ("plane", "node_set")):
        P.append(problem("BAD_SLOPE_SURFACE", "interface.slope_surface", "{plane: {point: {value, unit}, normal}} | {node_set: NAME}"))
    if (model is not None and "hex20" in model.families and itf.get("slopes") == "mesh_surface_gradient" and ss is None
            and itf.get("selection")):
        P.append(problem("SLOPE_SURFACE_REQUIRED", "interface.slope_surface", "a solid model needs the face set for the slopes "
                         "(e.g. the mid-plane z = const through the interface nodes, or a deck node set)"))
    an = prj.get("analysis")
    if an:
        if not an.get("states") or not an.get("sweeps"):
            P.append(problem("ANALYSIS_INCOMPLETE", "analysis", "a flight state and a velocity sweep are needed for the case"))
        for k, s in enumerate(an.get("states", [])):
            m = _num(s.get("mach"), f"analysis.states[{k}].mach", P, positive=True)
            if m is not None and m >= 1:
                P.append(problem("SUPERSONIC", f"analysis.states[{k}].mach", "the DLM is subsonic (M < 1)"))
            _num(s.get("density_kg_m3"), f"analysis.states[{k}].density_kg_m3", P, positive=True)
            if s.get("class", "ASM") not in ("EXP", "REF", "CAL", "DIG", "DER", "ASM"):
                P.append(problem("BAD_CLASS", f"analysis.states[{k}].class", "evidence class EXP | REF | CAL | DIG | DER | ASM"))
            if s.get("class", "ASM") != "ASM" and not s.get("source"):
                P.append(problem("SOURCE_MISSING", f"analysis.states[{k}].source", "a non-ASM value needs its source"))
        for k, s in enumerate(an.get("sweeps", [])):
            if s.get("v_start") != "auto":
                _num(s.get("v_start"), f"analysis.sweeps[{k}].v_start", P, positive=True)
            _num(s.get("v_end"), f"analysis.sweeps[{k}].v_end", P, positive=True)
            _num(s.get("v_step"), f"analysis.sweeps[{k}].v_step", P, positive=True)
        _num(an.get("damping_g", 0.0), "analysis.damping_g", P)
        if not isinstance(an.get("reuse_legacy_agard_cache", False), bool):
            P.append(problem("BAD_FLAG", "analysis.reuse_legacy_agard_cache", "true | false"))
    for where, pl in (("interface.selection.plane", (sel or {}).get("plane") if isinstance(sel, dict) else None),
                      ("interface.slope_surface.plane", (ss or {}).get("plane") if isinstance(ss, dict) else None)):
        if pl is None:
            continue
        pt = (pl.get("point") or {}).get("value") if isinstance(pl, dict) else None
        nv = pl.get("normal") if isinstance(pl, dict) else None
        if not (isinstance(pt, list) and len(pt) == 3 and isinstance(nv, list) and len(nv) == 3):
            P.append(problem("BAD_PLANE", where, "plane: point {value: [x, y, z], unit} and normal [nx, ny, nz]"))
            continue
        vals = [_num(v, where, P) for v in pt + nv]
        if None not in vals and math.hypot(*vals[3:]) == 0:
            P.append(problem("BAD_PLANE", where, "zero normal vector"))
    return P


# ------------------------------------------------------------------------------------------------ structure
def load_structure(prj: dict, base: Path = ROOT) -> FEM.FemModel:
    """Structural model of the recipe. Paths in the recipe are relative to ``base`` (the project folder when saved)."""
    s = prj["structure"]
    if "spec" in s:
        return FEM.load({"spec": D.rel(_res(base, s["spec"]))})
    if "inp" in s:
        return FEM.load({"inp": D.rel(_res(base, s["inp"])), "length_unit": s.get("length_unit", "m"), "frame": s.get("frame")})
    raise PrepError([problem("NO_STRUCTURE", "structure", "choose an import specification or a deck")])


def _res(base: Path, p: str) -> Path:
    """p relative to base; relative to the repository root it is an identifier (work/, cases/gui_projects/ -> workspace)."""
    q = Path(p)
    if q.is_absolute():
        return q
    return D.path_of(p).resolve() if Path(base) == ROOT else (Path(base) / q).resolve()


def new_import_spec(inp: str, frd: str | None, dat: str | None, length_unit: str, mass_unit: str, frame: dict | None,
                    dataset_id: str, model_id: str, modes: list | None, target_dir: Path) -> dict:
    """A new aerocase-calculix-import/1 specification (paths relative to target_dir, checksums of the files now)."""
    def rec(rel):
        p = FEM.check_project_path(rel, (".inp", ".frd", ".dat"))
        return {"path": _relpath(p, target_dir), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    files = {}
    if frd:
        files["frd"] = rec(frd)
    files["inp"] = rec(inp)
    if dat:
        files["dat"] = rec(dat)
    spec = {"schema": "aerocase-calculix-import/1",
            "dataset": {"id": dataset_id, "structural_model_id": model_id,
                        "description": "import specification written by the M10.1 GUI preprocessor"},
            "files": files, "units": {"length": length_unit, "mass": mass_unit},
            "normalization": {"evidence": ["frd_generalized_mass", "dat_participation", "deck_mass"]},
            "sign_convention": "as_provided"}
    if modes:
        spec["modes"] = [int(m) for m in modes]
    if frame:
        spec["frame"] = frame
    return spec


def frame_from_nodes(model: FEM.FemModel, root_le: int, root_te: int, tip_le: int) -> dict:
    """Suggested import frame (native deck coordinates): origin at the root LE, x along the root chord, z normal to the
    plane (root LE, root TE, tip LE), y = z × x (span side). Returned for the user to confirm; never applied silently."""
    k = model.index([root_le, root_te, tip_le])
    L = model.transform["length_factor"]
    p = model.xyz_native[k] * L
    x = p[1] - p[0]
    t = p[2] - p[0]
    if np.linalg.norm(x) == 0 or np.linalg.norm(np.cross(x, t)) == 0:
        raise PrepError([problem("DEGENERATE_FRAME", "frame", "the three nodes are coincident or collinear")])
    x = x / np.linalg.norm(x)
    z = np.cross(x, t)
    z = z / np.linalg.norm(z)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])                          # rows: canonical axes in native components -> p_c = R (p_n - p0)
    o = -R @ p[0]
    return {"rotation": R.tolist(), "origin": {"value": o.tolist(), "unit": "m"},
            "rule": "p_canonical = o + R (L p_native): origin at root LE, x along the root chord, z normal to the wing plane"}


# ------------------------------------------------------------------------------------------------ documents
def struct_in_aero(prj: dict) -> tuple[np.ndarray, np.ndarray]:
    fr = prj["frames"]["struct_in_aero"]
    a = math.radians(float(fr.get("angle_z_deg", 0.0)))
    c, s = math.cos(a), math.sin(a)
    if fr.get("angle_z_deg", 0.0) == 0:
        c, s = 1.0, 0.0
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return R, np.asarray(fr.get("origin_m", [0, 0, 0]), float)


def frames_list(prj: dict, model: FEM.FemModel) -> list:
    Rs, os_ = struct_in_aero(prj)
    Rd = np.asarray(model.transform["rotation"], float)
    od = np.asarray(model.transform["origin_m"], float)
    return [
        {"id": "aero", "origin": {"value": [0.0, 0.0, 0.0], "unit": "m"}, "x_axis": [1.0, 0.0, 0.0], "y_axis": [0.0, 1.0, 0.0],
         "description": "aerodynamic frame: x free stream (aft), y span (outboard), z up"},
        {"id": "struct", "parent": "aero", "origin": {"value": os_.tolist(), "unit": "m"}, "x_axis": Rs[:, 0].tolist(),
         "y_axis": Rs[:, 1].tolist(), "description": "canonical structural frame of the import (rotation about z only)"},
        {"id": "deck", "parent": "struct", "origin": {"value": od.tolist(), "unit": "m"}, "x_axis": Rd[:, 0].tolist(),
         "y_axis": Rd[:, 1].tolist(), "description": "native deck frame (import specification: p_struct = o + R L p_deck)"},
    ]


def _deck_path(prj: dict, model: FEM.FemModel, base: Path) -> tuple[Path, str]:
    if model.source["kind"] == "import_spec":
        f = model.source["files"]["inp"]
        return D.path_of(f["path"]), f["sha256"]
    return D.path_of(model.source["inp"]), model.source["sha256"]


def _ref_doc(r: dict) -> dict:
    out = {"label": r.get("label", "")}
    if "node" in r:
        out.update({"node": int(r["node"]), "source": "deck"})
    elif "node_group" in r:
        out.update({"node_group": [int(n) for n in r["node_group"]], "source": "deck", "reduction": "centroid"})
    else:
        out.update({"coordinates": {"value": [float(v) for v in r["coordinates"]["value"]], "unit": r["coordinates"].get("unit", "m")},
                    "frame": r.get("frame", "aero")})
    if not out["label"]:
        del out["label"]
    return out


def surface_doc(prj: dict) -> dict:
    a = prj["aerodynamics"]
    st = a["stations"]
    return {"id": a.get("surface_id", "wing"), "kind": "segmented", "role": "wing",
            "reference_surface": {"definition": a["reference_surface"]["definition"],
                                  "note": a["reference_surface"].get("note") or "defined in the M10.1 GUI preprocessor"},
            "chordwise": {"bands": [{"n": int(a["chordwise"]["n"]), "spacing": a["chordwise"]["spacing"]}]},
            "stations": [{"id": s["id"], "le": _ref_doc(s["le"]), "te": _ref_doc(s["te"])} for s in st],
            "segments": [{"id": g.get("id") or f"s{k + 1}", "stations": [st[k]["id"], st[k + 1]["id"]], "n_span": int(g["n_span"]),
                          "span_spacing": g["span_spacing"]} for k, g in enumerate(a["segments"])]}


def geometry_sources(prj, model, target: Path, interface_file: Path | None) -> list:
    dp, dsha = _deck_path(prj, model, target)
    unit = (model.source.get("units") or {}).get("length") or model.source.get("length_unit") or "m"
    out = [{"id": "deck", "format": "calculix-inp", "path": _relpath(dp, target), "sha256": dsha, "frame": "deck",
            "length_unit": unit, "description": f"structural deck ({model.source.get('model') or D.rel(dp)}), read-only"}]
    if interface_file is not None:
        out.append({"id": "interface", "format": "aerocase-interface-field/1", "path": _relpath(interface_file, target),
                    "sha256": hashlib.sha256(interface_file.read_bytes()).hexdigest(), "frame": "struct",
                    "description": "structural interface points selected in the GUI (M9.2 interface field)"})
    return out


def geometry_doc(prj: dict, model, target: Path, interface_file: Path | None) -> dict:
    a = prj["aerodynamics"]
    doc = {"schema_version": "aerocase-aero-geometry/1.0", "id": prj["id"], "title": prj.get("title") or prj["id"],
           "kind": "project",
           "description": (prj.get("description") or "") + " Aerodynamic surface defined in the M10.1 GUI preprocessor; geometry only.",
           "provenance": {"references": [{"id": "GUI", "citation": "M10.1 GUI preprocessor project", "locator": f"{prj['id']}.project.json"}],
                          "notes": ["structural nodes locate reference points only; the DLM reference surface is "
                                    f"{a['reference_surface']['definition']}"]},
           "frames": frames_list(prj, model),
           "aerodynamics": {"frame": "aero", "formulation": {"symmetry": a["symmetry"]},
                            "geometry_sources": geometry_sources(prj, model, target, interface_file),
                            "reduced_frequencies": {"values": [float(v) for v in a["k_values"]]},
                            "reference": {"semichord_b_ref": {"value": float(a["b_ref_m"]), "unit": "m"}},
                            "surfaces": [surface_doc(prj)]}}
    if interface_file is not None:
        doc["structure_points"] = {"source": "interface"}
    return doc


def coupling_spec(prj: dict, target: Path, interface_file: Path, mesh_file: Path) -> dict:
    c = prj["coupling"]
    Rs, os_ = struct_in_aero(prj)
    spec = {"schema": "aerocase-coupling-spec/1", "id": f"{prj['id']}_{c['method']}",
            "description": f"M10.1 GUI preprocessor coupling of project {prj['id']}",
            "interface_field": _relpath(interface_file, target), "aero_mesh": _relpath(mesh_file, target),
            "transform": {"rotation": Rs.tolist(), "translation_m": os_.tolist()},
            "method": c["method"], "load_model": c["load_model"]}
    if c.get("modes"):
        spec["modes"] = [int(m) for m in c["modes"]]
    if c["method"] == "ips_r":
        ag = c["augmentation"]
        off = float(ag["delta_fraction"]) * float(ag["spacing_fraction"])
        spec["augmentation"] = {"edges": dict(ag["edges"]), "offset_chord_frac": off, "offset_span_frac": off,
                                "augment_constrained": bool(ag.get("augment_constrained", False)),
                                "tol_chord_frac": float(ag.get("tol_chord_frac", 1e-4)), "tol_span_frac": float(ag.get("tol_span_frac", 1e-9))}
    if c.get("normal_offset_m") is not None:
        spec["normal_offset_m"] = float(c["normal_offset_m"])
    return spec


def _template_solver() -> tuple[dict, dict, str]:
    t = json.loads(SOLVER_TEMPLATE.read_text(encoding="utf-8"))
    return copy.deepcopy(t["flutter"]), copy.deepcopy(t["flight_conditions"]["gas"]), D.rel(SOLVER_TEMPLATE)


def case_doc(prj: dict, model, F, target: Path, interface_file: Path) -> dict:
    from aerocase import canonical
    a, c, an = prj["aerodynamics"], prj["coupling"], prj["analysis"]
    flutter, gas, tsrc = _template_solver()
    retained = [int(m) for m in (an.get("modes_retained") or c.get("modes") or F.mode_id.tolist())]
    fids = F.mode_id.tolist()
    freqs = [float(F.freq_hz[fids.index(m)]) for m in retained if m in fids]
    g = float(an.get("damping_g", 0.0))
    if c["method"] == "ips_r":
        ag = c["augmentation"]
        ea = {"enabled": True, "delta_fraction": float(ag["delta_fraction"]), "spacing_fraction": float(ag["spacing_fraction"])}
        excl = "none" if ag.get("augment_constrained") else "constrained"
    else:
        ea, excl = {"enabled": False}, "constrained"
    con = [int(i) for i, k in zip(F.point_id, F.constrained if F.constrained is not None else []) if k]
    states, sweeps = [], []
    for s in an["states"]:
        states.append({"id": s["id"], "mach": float(s["mach"]), "density": {"value": float(s["density_kg_m3"]), "unit": "kg/m^3"},
                       "class": s.get("class") or "ASM", "source": s.get("source") or "user input in the M10.1 GUI preprocessor",
                       "scope": "test"})
    for s in an["sweeps"]:
        v0 = "auto" if s.get("v_start") == "auto" else {"value": float(s["v_start"]), "unit": "m/s"}
        sweeps.append({"id": s["id"], "state": s["state"], "convention": "fixed_mach_density_velocity_sweep",
                       "velocity": {"start": v0, "end": {"value": float(s["v_end"]), "unit": "m/s"},
                                    "step": {"value": float(s["v_step"]), "unit": "m/s"}},
                       "acknowledge_mach_velocity_decoupling": True,
                       "note": "V-g sweep at fixed Mach number and density (user input)"})
    machs = sorted({float(s["mach"]) for s in an["states"]})
    case = {
        "schema_version": "aeroelastic-case/1.2",
        "case": {"id": prj["id"], "title": prj.get("title") or prj["id"], "kind": "project",
                 "description": (prj.get("description") or "") + " Created with the M10.1 GUI preprocessor.",
                 "scope_notes": ["NOT validated: no experimental or reference flutter result is associated with this case",
                                 "flight states are user inputs (class ASM, scope test)",
                                 "planar subsonic DLM; the capability gates of M9.3-M9.5 apply unchanged"]},
        "provenance": {"references": [{"id": "SRC", "citation": model.source.get("model") or model.source.get("inp") or "structural model",
                                       "locator": model.source.get("spec") or model.source.get("inp")},
                                      {"id": "GUI", "citation": "M10.1 GUI preprocessor project", "locator": f"{prj['id']}.project.json"}],
                       "inputs": [{"id": "modes", "path": _relpath(interface_file, target),
                                   "sha256": hashlib.sha256(interface_file.read_bytes()).hexdigest(),
                                   "role": "interface field (aerocase-interface-field/1) extracted with M9.2 interface.extract",
                                   "class": "CAL", "reference": "SRC"}],
                       "generated_by": {"tool": "tools/gui/prep.py"},
                       "software": {"solver_package": "none (configuration only)", "solver_revision": "not executed"}},
        "frames": frames_list(prj, model),
        "structure": {"frame": "struct",
                      "modal_dataset": {"input": "modes", "format": "aerocase-interface-field/1",
                                        "units": {"length": "m", "mass": "kg", "rotation": "rad"},
                                        "rotation_representation": "surface_slopes", "point_count": int(len(F.point_id)),
                                        "point_id_name": "deck node id"},
                      "modes": {"retained": retained, "frequencies": {"value": freqs, "unit": "Hz"}, "frequency_class": "CAL",
                                "normalization": {"convention": "unit_modal_mass", "modal_mass": {"value": 1.0, "unit": "kg"},
                                                  "check": "dataset_metadata"},
                                "sign_convention": {"rule": "as_provided", "note": "imported signs kept"}},
                      "damping": {"model": "hysteretic_uniform" if g else "none", "g": g},
                      "boundary_conditions": {"description": "deck *BOUNDARY (translations 1-3 fixed) at the interface points",
                                              "constrained_point_ids": con},
                      "preload": {"included": False}},
        "aerodynamics": {"frame": "aero", "formulation": {"method": "dlm", "kernel": a["kernel"], "steady_part": "vlm",
                                                          "symmetry": a["symmetry"]},
                         "reference": {"semichord_b_ref": {"value": float(a["b_ref_m"]), "unit": "m"},
                                       "note": "b_ref entered in the GUI (k = omega b_ref / V)"},
                         "surfaces": [surface_doc(prj)], "mach_numbers": machs,
                         "reduced_frequencies": {"definition": "k = omega * b_ref / V", "values": [float(v) for v in a["k_values"]],
                                                 "interpolation": {"method": "cubic", "low_k": "none", "extrapolation": "forbidden"}},
                         "geometry_sources": geometry_sources(prj, model, target, None)},
        "coupling": {"method": {"ips_r": "ips_rot", "ips": "ips"}[c["method"]], "load_transfer": "transpose_of_displacement_spline",
                     "excluded_points": excl, "edge_augmentation": ea, "quality_control": {}},
        "flight_conditions": {"gas": gas, "states": states, "sweeps": sweeps},
        "flutter": flutter,
        "output": {"results": ["flutter_points", "vg_vf_curves"], "formats": ["json", "npz"]},
        "annotations": {"/structure": {"status": "generic_import", "source": "M9.2 import through the M10.1 GUI preprocessor"},
                        "/flutter": {"status": "new_schema_metadata", "source": f"verified solver settings copied from {tsrc}"}},
    }
    return canonical.with_checksum(case)


def run_doc(prj: dict, target: Path) -> dict:
    an = prj["analysis"]
    acks = {k: True for k in ("unverified_dlm_geometry", "structural_damping") if an.get("acknowledge", {}).get(k)}
    # matrix sources: the project store always; the AGARD legacy Q_ss caches (32 x 64 R planform, M3b / M7) only on
    # explicit request - the M9.5 equivalence gates then decide, and a mismatch rejects the run (never a silent fallback)
    sources = ([{"kind": "legacy_registry", "path": _relpath(LEGACY_REGISTRY, target)}] if an.get("reuse_legacy_agard_cache") else []) + \
        [{"kind": "store", "path": _relpath(AERO_STORE, target)}]
    doc = {"schema": "aerocase-flutter-run/1", "id": prj["id"],
           "description": f"GUI preprocessor project {prj['id']} (M10.1). NOT validated. DLM computation is not allowed from this "
                          "run file; the GUI plans it only.",
           "case": f"{prj['id']}.case.json", "coupling": f"{prj['id']}.coupling.json",
           "sweeps": [s["id"] for s in an["sweeps"]],
           "aero_matrices": {"sources": sources,
                             "compute": {"allowed": False, "max_estimated_wall_s": 600}},
           "output": {"dir": _relpath(D.WORKSPACE / "work" / "gui" / "project_results" / prj["id"], target)}}
    if acks:
        doc["acknowledgements"] = dict(acks, reason="acknowledged by the user in the M10.1 GUI preprocessor")
    return doc


# ------------------------------------------------------------------------------------------------ build chain
def _write(p: Path, b: bytes) -> str:
    p.write_bytes(b)
    return sha256_bytes(b)


def _mesh_payload(res) -> dict:
    m, geo = res.mesh, res.geo
    am = m.to_aeromesh(label="preview") if hasattr(m, "to_aeromesh") else None
    nodes = np.asarray(m.nodes, float)
    pn = np.asarray(m.panel_nodes, int)
    st = []
    for s in geo.surfaces:
        for x in s.stations:
            st.append({"surface": s.id, "id": x.id, "le": x.le.tolist(), "te": (x.le + x.chord_vec).tolist(),
                       "chord_vec": x.chord_vec.tolist(), "chord_m": float(np.linalg.norm(x.chord_vec)),
                       "provenance": json.loads(json.dumps(x.provenance, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))})
        segs = []
        for g in s.segments:
            A, B = s.stations[g.i0], s.stations[g.i1]
            d = B.le - A.le
            # display quantities only (the M9.3 mesh is not affected): the leading-edge segment length is the 3-D
            # distance LE_A -> LE_B; the projected span is its extent normal to the free stream (aero x) in y-z
            segs.append({"id": g.id, "stations": [A.id, B.id], "n_span": g.n_span, "span_spacing": g.span_spacing,
                         "span_dir": (d / np.linalg.norm(d)).tolist(), "le_length_m": float(np.linalg.norm(d)),
                         "projected_span_m": float(np.hypot(d[1], d[2])), "dy_m": float(d[1])})
    nrm = np.asarray(am.normal, float) if am is not None else None
    return {"nodes": D.jarr(nodes), "panels": D.jarr(pn), "n_panels": int(len(pn)),
            "panel_key": [str(k) for k in np.asarray(m.panel_key).tolist()] if hasattr(m, "panel_key") else None,
            "collocation": D.jarr(am.point_j), "load_points": D.jarr(am.point_l), "normals": D.jarr(nrm),
            "stations": st, "segments": segs,
            "reference_plane": {"z_m": float(nodes[:, 2].mean()), "normal": [0.0, 0.0, 1.0],
                                "planar": bool(np.ptp(nodes[:, 2]) <= 1e-9 * max(1.0, float(np.abs(nodes).max())))}}


def _coupling_payload(c, model: FEM.FemModel, prj: dict) -> dict:
    gs, F = c.spline, c.field
    nodes = np.asarray(c.panelmesh.nodes, float)
    w_nodes = gs.H(nodes[:, :2]) @ c.phi_s
    q = c.quality
    lad = [{k: l.get(k) for k in ("level", "name", "status", "reasons")} for l in c.ladder]
    l7 = [l for l in c.ladder if l.get("level") == 7]
    ready = len(l7) == 1 and l7[0].get("status") in ("pass", "pass_with_warnings")
    Rs, os_ = struct_in_aero(prj)
    return {"method": gs.method, "n_points": int(len(F.point_id)), "point_id": [int(v) for v in F.point_id],
            "xyz": D.jarr(F.xyz), "constrained": D.jarr(F.constrained), "virtual_xy": D.jarr(gs.virtual),
            "virtual_kind": [str(k) for k in gs.virtual_kind], "mode_id": [int(m) for m in c.mode_id],
            "freq_hz": D.jarr(c.freq_hz), "w_aero_nodes": D.jarr(w_nodes.T),
            "checks": q.get("checks"), "tolerances": q.get("tolerances"), "conditioning": q.get("conditioning"),
            "coverage_geometric": q.get("coverage_geometric"), "coverage_spline": q.get("coverage_spline"),
            "interface": q.get("interface"), "warnings": list(c.warnings), "ladder": lad,
            "ready_for_gaf": bool(ready), "status_text": ("coupled; ready for GAF (coupling level 7) - NOT validated" if ready else
                                                          "NOT ready for flutter execution: coupling level 7 not passed"),
            "transform": {"rotation": Rs.tolist(), "translation_m": os_.tolist(), "rule": "p_aero = R p_struct + t"},
            "disclaimer": q.get("disclaimer")}


def build(prj: dict, target: Path | None = None, base: Path = ROOT, stages=("structure", "interface", "geometry", "coupling", "case")) -> dict:
    """Generate the documents into ``target`` (default: the project's draft folder) and run the existing tools on them.

    Returns {"problems", "stages": {name: {...}}, "files": {name: sha256}}. Stages stop at the first one that cannot run;
    every reason is reported. No DLM, FE or flutter computation.
    """
    from aerocase import aeroprep, interface, meshio
    from aerocase import coupling as cpl
    from aerocase.modaldata import ModalImportError
    from aerocase.units import UnitError
    out = {"problems": [], "stages": {}, "files": {}}
    try:
        model = load_structure(prj, base)
    except (FEM.FemError, PrepError) as e:
        out["problems"].append(problem(getattr(e, "code", "STRUCTURE"), "structure", str(e)))
        return out
    out["stages"]["structure"] = {"summary": FEM.summary(model), "diagnostics": model.diagnostics, "key": model.key,
                                  "modes_note": model.modes_note}
    P = check(prj, model)
    out["problems"] += P
    if any(p["level"] == "error" for p in P) and not set(stages) <= {"structure", "interface"}:
        return out
    pid = prj["id"] if isinstance(prj.get("id"), str) and ID_RE.match(prj["id"]) else "invalid_id"
    target = Path(target) if target is not None else DRAFTS_DIR / pid
    target.mkdir(parents=True, exist_ok=True)
    F, ifile = None, None
    sel = prj["interface"].get("selection")
    if "interface" in stages and sel:
        if model.dataset is None:
            out["problems"].append(problem("NO_MODES", "interface", model.modes_note or "no modal data: the interface field needs the modes"))
        else:
            try:
                sl = {"method": prj["interface"].get("slopes", "none")}
                if prj["interface"].get("slope_surface") is not None and sl["method"] == "mesh_surface_gradient":
                    sl["surface"] = prj["interface"]["slope_surface"]
                F = interface.extract(model.dataset, sel, None, sl)
            except ModalImportError as e:
                out["problems"] += [problem(q["code"], q.get("where", "interface"), q["message"]) for q in e.problems]
            except (UnitError, KeyError, TypeError, ValueError) as e:     # malformed selection reaching M9.2: reported
                out["problems"].append(problem("BAD_SELECTION", "interface", f"{type(e).__name__}: {e}"))
            else:
                ifile = target / f"{pid}.interface.npz"
                out["files"][ifile.name] = _write(ifile, interface.field_bytes(F))
                out["stages"]["interface"] = {"n_points": int(len(F.point_id)), "point_id": [int(v) for v in F.point_id],
                                              "n_constrained": int(np.sum(F.constrained)) if F.constrained is not None else 0,
                                              "slopes": F.meta.get("slopes"), "modes": [int(m) for m in F.mode_id],
                                              "freq_hz": D.jarr(F.freq_hz), "selection_record": F.meta.get("selection")}
    res = None
    if "geometry" in stages and not any(p["level"] == "error" for p in P):
        gdoc = geometry_doc(prj, model, target, ifile)
        gfile = target / f"{pid}.geometry.json"
        out["files"][gfile.name] = _write(gfile, _json_bytes(gdoc))
        res = aeroprep.run(gfile)
        g = {"schema_errors": res.schema_errors, "diagnostics": res.geo.diagnostics if res.geo else [],
             "ladder": res.ladder, "dlm_planar": res.dlm, "agard_equivalent": res.agard_equivalent,
             "quality": None if res.quality is None else json.loads(json.dumps(
                 {k: v for k, v in res.quality.items() if not k.startswith("_")}, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))),
             "coverage": None if res.coverage is None else {k: v for k, v in res.coverage.items() if not k.startswith("_")}}
        if res.mesh is not None:
            g["mesh"] = _mesh_payload(res)
            mfile = target / f"{pid}.aeromesh.npz"
            meta = aeroprep.meta_of(res)
            out["files"][mfile.name] = _write(mfile, meshio.to_bytes(meshio.arrays_of(res.mesh), meta))
            g["array_sha256"] = meta.get("array_sha256") or meshio.read(mfile)[1].get("array_sha256")
        out["stages"]["geometry"] = json.loads(json.dumps(g, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    if "coupling" in stages and res is not None and res.mesh is not None and F is not None:
        cspec = coupling_spec(prj, target, ifile, target / f"{pid}.aeromesh.npz")
        cfile = target / f"{pid}.coupling.json"
        out["files"][cfile.name] = _write(cfile, _json_bytes(cspec))
        try:
            c = cpl.build(cspec, target)
        except cpl.CouplingError as e:
            out["stages"]["coupling"] = {"ready_for_gaf": False, "status_text": "coupling REJECTED by its checks",
                                         "rejected": [problem(q["code"], q.get("where", "coupling"), q["message"]) for q in e.problems]}
        else:
            cp = _coupling_payload(c, model, prj)
            cp["operator_sha256"] = {k: sha256_bytes(np.ascontiguousarray(getattr(c, k)).tobytes()) for k in ("H_j", "H_xj", "H_l", "phi_s")}
            out["stages"]["coupling"] = json.loads(json.dumps(cp, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    if "coupling" in stages and "coupling" not in out["stages"]:
        why = ("no interface field" if F is None else "no DLM mesh" if res is None or res.mesh is None else "not run")
        out["problems"].append(problem("STAGE_SKIPPED", "coupling", f"coupling not built: {why} (see the problems above)", "warning"))
    cready = bool((out["stages"].get("coupling") or {}).get("ready_for_gaf"))
    if "case" in stages and prj.get("analysis") and not cready:
        out["problems"].append(problem("STAGE_SKIPPED", "case", "case and run not generated: the coupling is not ready for the GAF "
                                       "(coupling level 7 not passed, rejected or not built)", "warning"))
    if "case" in stages and prj.get("analysis") and cready and F is not None:
        cdoc = case_doc(prj, model, F, target, ifile)
        cf = target / f"{pid}.case.json"
        out["files"][cf.name] = _write(cf, _json_bytes(cdoc))
        rf = target / f"{pid}.run.json"
        out["files"][rf.name] = _write(rf, _json_bytes(run_doc(prj, target)))
        out["stages"]["case"] = {"validation": _validate(cf), "plan": plan(rf)}
    return out


def _validate(case_path: Path) -> dict:
    from aerocase.validate import validate_file
    rep = validate_file(case_path)
    return json.loads(json.dumps(rep.as_dict(), default=str))


def plan(run_path: Path) -> dict:
    """M9.5 plan of a generated run file (no numerical work; DLM computation is not allowed by the run file)."""
    from aerocase.flutterrun import RunError, plan_text, prepare
    try:
        prep = prepare(run_path)
    except RunError as e:
        return {"accepted": False, "executable": False, "problems": json.loads(json.dumps(e.problems, default=str)),
                "reason": "the generated run is rejected by the checks before execution (see problems)"}
    pl = json.loads(json.dumps(prep.plan, default=str))
    missing = pl["compute"]["missing"]
    return {"accepted": True, "executable": not missing, "text": plan_text(prep), "plan": pl, "missing_matrices": missing,
            "reason": ("all aerodynamic matrices are available (verified cache / store)" if not missing else
                       f"aerodynamic matrices missing for M = {missing}: a DLM computation would be needed (not started "
                       "from the GUI; needs authorisation)")}


# ------------------------------------------------------------------------------------------------ save / open
def _portable(prj: dict, target: Path, base: Path = ROOT) -> dict:
    """Recipe with structure paths relative to the target folder."""
    p = copy.deepcopy(prj)
    s = p["structure"]
    for k in ("spec", "inp"):
        if k in s:
            s[k] = _relpath(_res(base, s[k]), target)
    return p


_SAVE_LOCK = threading.Lock()
SAVE_LOCK_FILE = D.WORKSPACE / "work" / "gui" / "save.lock"      # M14.2: also between two programs on one workspace
SAVE_WAIT_S = 60.0


_PENDING: list = []                              # one entry per save request, also while it waits for another save


@contextlib.contextmanager
def _pending():
    _PENDING.append(1)
    try:
        yield
    finally:
        _PENDING.pop()


@contextlib.contextmanager
def _one_save(wait_s: float = SAVE_WAIT_S):
    """Yields True while this thread alone may change project folders, False when another save holds them for wait_s."""
    if not _SAVE_LOCK.acquire(timeout=wait_s):
        yield False
        return
    fl, t0, ok = FileLock(SAVE_LOCK_FILE), time.monotonic(), False
    try:
        while not (ok := fl.acquire()) and time.monotonic() - t0 < wait_s:
            time.sleep(0.1)
        yield ok
    finally:
        fl.release()
        _SAVE_LOCK.release()


def save(prj: dict, confirm_overwrite: bool = False, accept_incomplete: bool = False, base_revision: str | None = None) -> dict:
    """Write the project to cases/gui_projects/<id>/ (documents regenerated for that folder, then rebuilt and checked).

    Replacing an existing GUI project: the old folder is renamed aside, the new one is written (project file last), and the
    old one is deleted only after the new project is complete; on any failure it is put back, after a killed program at the
    next start or save (recover_saves). Files that are not part of a project (added by the user) are kept (M14.2). One save
    at a time, also between programs. If the FE result files are not on this computer, the interface and coupling files of the
    old version cannot be made again: the save is refused (INCOMPLETE_SAVE) unless accept_incomplete. base_revision: the version
    that was opened or saved last; if another one is on the disk (a second Quiver), the save is refused (CHANGED_ON_DISK)."""
    with _pending(), _one_save() as ok:
        if not ok:
            raise PrepError([problem("SAVE_BUSY", "id", "another save of this workspace is still running: try again")])
        try:
            return _save(prj, confirm_overwrite, accept_incomplete, base_revision)
        except OSError as e:                     # in use by another program, no permission, disk full: an answer, not a fault
            raise PrepError([problem("CANNOT_WRITE", "id", f"the project folder {D.rel(PROJECTS_DIR / str(prj.get('id')))} cannot be "
                             f"written ({e.strerror or type(e).__name__}). Is one of its files open in another program? The "
                             f"version saved before is kept")]) from e


def wait_for_saves(wait_s: float = SAVE_WAIT_S) -> bool:
    """Before the program ends: running and queued saves finish first. False when they did not finish in time."""
    t0 = time.monotonic()
    while _PENDING:
        if time.monotonic() - t0 > wait_s:
            return False
        time.sleep(0.05)
    return True


SAVING = ".quiver-saving"                        # in a project folder while Quiver writes it: such a folder is not complete


def _revision(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_link(p: Path) -> bool:
    return p.is_symlink() or p.is_junction()


def _refuse_links(folder: Path) -> None:
    """A link leads to files outside the project folder: such a folder is neither replaced nor deleted."""
    for p in [folder, *(Path(d) / n for d, dirs, files in os.walk(folder) for n in dirs + files)]:
        if _is_link(p):
            raise PrepError([problem("LINK", "id", f"{D.rel(p.parent) if p != folder else D.rel(folder.parent)}/{p.name} is a link to another folder or "
                                     "file: the project cannot be replaced. Save it with another identifier")])


def _is_project(folder: Path, pid: str) -> bool:
    """folder holds a complete GUI project pid (the project file is written last). A file that exists but cannot be read now is
    an error (OSError), not an incomplete project: nothing is decided then."""
    try:
        d = json.loads((folder / f"{pid}.project.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, NotADirectoryError, ValueError):
        return False
    return isinstance(d, dict) and d.get("schema") == SCHEMA


def _free(folder: Path, name: str) -> Path:
    """folder/name, or the first free name with a number before the suffix."""
    p, n = folder / name, 1
    while p.exists():
        n += 1
        p = folder / f"{Path(name).stem} ({n}){Path(name).suffix}"
    return p


def _copy_user_files(old: Path, new: Path, pid: str) -> list[str]:
    """Copy the files of the replaced folder that Quiver did not write (not in the list of its project file) to the new folder.
    A name that a generated file needs now gets a number. Returns the copied names."""
    doc = json.loads((old / f"{pid}.project.json").read_text(encoding="utf-8"))
    own, done = set(doc.get("artefacts") or {}) | {f"{pid}.project.json", SAVING}, []
    if str((doc.get("recipe") or {}).get("structure", {}).get("spec") or "").endswith(f"{pid}.calculix.json"):
        own.add(f"{pid}.calculix.json")
    for f in sorted(old.rglob("*")):
        rel = f.relative_to(old)
        if not f.is_file() or rel.as_posix() in own:
            continue
        q = new / rel
        same = [q, *q.parent.glob(f"{glob.escape(q.stem)} ([0-9]*){glob.escape(q.suffix)}")]
        if any(x.is_file() and x.read_bytes() == f.read_bytes() for x in same):                  # copied before
            continue
        q.parent.mkdir(parents=True, exist_ok=True)
        q = _free(q.parent, q.name)
        shutil.copy2(f, q)
        done.append(q.relative_to(new).as_posix())
    return done


RENAME_RETRY_S = (0.05, 0.1, 0.2, 0.4, 0.8)      # M16 (OI-85): pauses between attempts, about 1.5 s in all


def _rename_dir(src: Path, dst: Path, same=None) -> None:
    """Rename a project folder, retrying briefly while another program holds a handle inside it (OI-85).

    Windows refuses to rename a folder (error 5, access denied, or 32, sharing violation) while any process has a file in it
    open, for example the search indexer or an editor's file watcher reading files that were just written. Measured in M16:
    2 and 4 failures in 3,000 consecutive saves inside a watched folder, none in an unwatched one. Only these two errors are
    retried, a bounded number of times; a folder that stays locked still fails with the same error, so the save is refused as
    before. ``same()`` (Codex review C, finding 3) is asked before every further attempt: when the folder was replaced or
    changed meanwhile, nothing is renamed and the save is refused (CHANGED_ON_DISK).
    """
    for pause in RENAME_RETRY_S + (None,):
        try:
            src.rename(dst)
            return
        except PermissionError as e:
            if pause is None or getattr(e, "winerror", None) not in (5, 32):
                raise
            time.sleep(pause)
            if same is not None and not same():
                raise PrepError([problem("CHANGED_ON_DISK", "id", f"{D.rel(src)} was changed by another program while Quiver waited "
                                         "to replace it: nothing was replaced")]) from e


def _discard(folder: Path, pid: str) -> None:
    """Delete a replaced or unfinished folder; the files that identify it go last, so an interrupted deletion can be finished."""
    if _is_link(folder):
        raise OSError(f"{folder} is a link: not deleted")
    last = (f"{pid}.project.json", SAVING)
    for p in list(folder.iterdir()):
        if p.name not in last:
            shutil.rmtree(p) if p.is_dir() and not _is_link(p) else p.unlink()
    shutil.rmtree(folder)


def _settle(pid: str) -> None:
    """Finish a replacement that was interrupted: .<id>.replaced is the previous, complete project."""
    target, backup = PROJECTS_DIR / pid, PROJECTS_DIR / f".{pid}.replaced"
    if not ID_RE.match(pid) or _is_link(backup) or _is_link(target) or not _is_project(backup, pid):
        raise PrepError([problem("NOT_A_GUI_PROJECT", "id", f"{D.rel(backup)} exists and is not a GUI project: refused")])
    if _is_project(target, pid):                 # the project file is the last step: the new version was accepted
        _copy_user_files(backup, target, pid)
        (target / SAVING).unlink(missing_ok=True)
        _discard(backup, pid)
        return
    if (target / SAVING).is_file():              # written by the interrupted save
        _discard(target, pid)
    elif target.exists():                        # not written by a save: kept beside it
        target.rename(_free(PROJECTS_DIR, f"{pid}_unknown"))
    backup.rename(target)


def recover_saves() -> list[str]:
    """At the start of the server: settle replacements and first saves that were interrupted. Returns their identifiers."""
    done = []
    if not PROJECTS_DIR.is_dir() or not (any(PROJECTS_DIR.glob(".*.replaced")) or any(PROJECTS_DIR.glob(f"*/{SAVING}"))):
        return done
    with _one_save(0) as ok:
        for b in sorted(PROJECTS_DIR.glob(".*.replaced")) if ok else []:
            pid = b.name[1:-len(".replaced")]
            try:
                _settle(pid)
                done.append(pid)
            except (PrepError, OSError):         # not a project, or in use: left as it is
                continue
        for f in sorted(PROJECTS_DIR.glob(f"*/{SAVING}")) if ok else []:
            pid = f.parent.name
            if not ID_RE.match(pid) or _is_link(f.parent) or (PROJECTS_DIR / f".{pid}.replaced").exists():
                continue
            try:
                _finish_first(pid)
                done.append(pid)
            except OSError:
                continue
    return done


def _finish_first(pid: str) -> None:
    """A folder with the SAVING file and no previous version: complete, or the rest of a first save."""
    target = PROJECTS_DIR / pid
    if _is_project(target, pid):
        (target / SAVING).unlink(missing_ok=True)
    else:
        _discard(target, pid)


def _save(prj: dict, confirm_overwrite: bool, accept_incomplete: bool, base_revision: str | None) -> dict:
    P = check(prj)
    if any(p["code"] in ("BAD_ID", "SCHEMA") for p in P):
        raise PrepError(P)
    pid = prj["id"]
    target = PROJECTS_DIR / pid
    marker = target / f"{pid}.project.json"
    backup = PROJECTS_DIR / f".{pid}.replaced"
    if _is_link(target):
        _refuse_links(target)
    if backup.exists():                       # left by an interrupted save
        _settle(pid)
    elif (target / SAVING).is_file():
        _finish_first(pid)
    if target.exists():
        if not marker.is_file():
            raise PrepError([problem("NOT_A_GUI_PROJECT", "id", f"{D.rel(target)} exists and is not a GUI project: refused")])
        if not confirm_overwrite:
            raise PrepError([problem("EXISTS", "id", f"{D.rel(target)} exists: confirm to replace the GUI project")])
        if not _is_project(target, pid):
            raise PrepError([problem("NOT_A_GUI_PROJECT", "id", "the existing project file is not a GUI project")])
        rev0 = _revision(marker.read_bytes())
        if base_revision is not None and rev0 != base_revision:
            raise PrepError([problem("CHANGED_ON_DISK", "id", f"{D.rel(target)} was saved by another Quiver window after it was opened here")])
        _refuse_links(target)
    spec_mem = None                           # a GUI-written specification inside the folder being replaced
    if "spec" in prj["structure"]:
        sp_old = _res(ROOT, prj["structure"]["spec"])
        if target.resolve() in sp_old.parents and sp_old.is_file():
            spec_mem = json.loads(sp_old.read_text(encoding="utf-8"))

    def accept(files: dict, build_result: dict) -> None:
        """Everything that can refuse or fail, before the project file makes the new version valid."""
        if not backup.exists():
            return
        old = json.loads((backup / marker.name).read_text(encoding="utf-8")).get("artefacts") or {}
        lost = sorted(set(old) - set(files))
        if lost and not accept_incomplete and _sources_missing(build_result):
            raise PrepError([problem("INCOMPLETE_SAVE", "id", "the FE model or its modal results (.frd) cannot be read on this computer. Saving "
                                     "would remove files that cannot be made again here: " + ", ".join(lost))])
        _copy_user_files(backup, target, pid)
    if target.exists():
        def same() -> bool:                   # still the folder that was checked above (Codex review C, finding 3)
            return not _is_link(target) and marker.is_file() and _revision(marker.read_bytes()) == rev0
        _rename_dir(target, backup, same)
        try:
            moved = _revision((backup / marker.name).read_bytes())
        except OSError:
            moved = None
        if moved != rev0:                     # replaced between the checks and the rename, or unreadable: put it back, refuse
            try:
                _rename_dir(backup, target)
            except OSError:                   # .<id>.replaced is then put back by _settle at the next start or save
                pass
            if moved is None:
                raise OSError(errno.EACCES, f"{D.rel(backup)} cannot be read after the rename")
            raise PrepError([problem("CHANGED_ON_DISK", "id", f"{D.rel(target)} was changed by another program during the save: nothing was replaced")])
    made = False
    try:
        target.mkdir(parents=True)
        made = True
        (target / SAVING).write_bytes(b"")
        out = _save_into(prj, target, marker, spec_mem, accept)
    except BaseException:
        if made:
            _discard(target, pid)
        if backup.exists() and not target.exists():          # a folder that another program made here meanwhile stays: see _settle
            try:                                             # Codex review C, finding 4: the same retry; if it still fails, the
                _rename_dir(backup, target)                  # previous version stays complete in .<id>.replaced and _settle puts
            except OSError:                                  # it back at the next start or save; the ORIGINAL error is reported
                pass
        raise
    try:                                      # the new version is valid; what is left over is settled at the next start or save
        (target / SAVING).unlink(missing_ok=True)
        if backup.exists():
            _discard(backup, pid)
    except OSError as e:
        print(f"{D.rel(backup)} could not be removed yet ({e.strerror}); the save itself is complete")
    return out


def _sources_missing(build_result: dict) -> bool:
    """The structural model or its modes could not be read: what depends on them was not built (not a decision of the user)."""
    return "structure" not in build_result["stages"] or any(p["code"] == "NO_MODES" for p in build_result["problems"])


def _save_into(prj: dict, target: Path, marker: Path, spec_mem: dict | None, accept) -> dict:
    recipe = copy.deepcopy(prj)
    sp_old = _res(ROOT, recipe["structure"]["spec"]) if "spec" in recipe["structure"] else None
    if spec_mem is not None:                                                    # GUI specification of the replaced folder
        sp = target / f"{prj['id']}.calculix.json"
        sp.write_bytes(_json_bytes(_retarget_spec(spec_mem, target, target)))
        recipe["structure"] = {"spec": D.rel(sp)}
    elif sp_old is not None and DRAFTS_DIR.resolve() in sp_old.parents:        # a specification written by the GUI
        sp = target / f"{prj['id']}.calculix.json"
        sp.write_bytes(_json_bytes(_retarget_spec(json.loads(sp_old.read_text(encoding="utf-8")), sp_old.parent, target)))
        recipe["structure"] = {"spec": D.rel(sp)}
    res = build(recipe, target)
    accept(res["files"], res)
    doc = {"schema": SCHEMA, "saved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "tool": "tools/gui/prep.py (M10.1)", "commit": _git_head(),
           "recipe": _portable(recipe, target), "artefacts": res["files"],
           "operator_sha256": (res["stages"].get("coupling") or {}).get("operator_sha256"),
           "mesh_array_sha256": (res["stages"].get("geometry") or {}).get("array_sha256"),
           "status": _status(res),
           "note": "GUI preprocessor project: a recipe plus generated documents in the M9.2-M9.5 formats. NOT validated."}
    tmp, data = _free(target, marker.name + ".tmp"), _json_bytes(doc)       # a free name: the folder has the files of the user already
    tmp.write_bytes(data)
    os.replace(tmp, marker)                  # last and in one step: a folder with its project file is complete
    return {"path": D.rel(marker), "dir": D.rel(target), "build": res, "status": doc["status"], "revision": _revision(data)}


def _retarget_spec(spec: dict, spec_dir: Path, target: Path) -> dict:
    s = copy.deepcopy(spec)
    for rec in s["files"].values():
        rec["path"] = _relpath(_res(spec_dir, rec["path"]), target)
    return s


def draft_import(b: dict) -> dict:
    """New M9.2 import specification from deck / result files chosen in the GUI, written to work/gui/drafts/<id>/ and
    checked by loading it (the M9.2 importer runs when an .frd is given)."""
    pid = str(b.get("id") or "")
    if not ID_RE.match(pid):
        raise PrepError([problem("BAD_ID", "id", "project id: 3-64 characters a-z 0-9 _ -")])
    fr = b.get("frame")
    if fr is not None:
        from aerocase.frames import FrameError
        from aerocase.modaldata import ModalImportError, frame_from_spec
        try:
            frame_from_spec(fr)
        except (FrameError, ModalImportError, KeyError, TypeError, ValueError) as e:
            raise PrepError([problem("BAD_FRAME", "frame", f"invalid import frame: {e} (proper rotations only)")]) from None
    from aerocase import units
    for k, kind in (("length_unit", "length"), ("mass_unit", "mass")):
        try:
            units.factor(b.get(k), kind)
        except (KeyError, ValueError, TypeError):
            raise PrepError([problem("BAD_UNIT", k, f"unknown {kind} unit {b.get(k)!r}")]) from None
    target = DRAFTS_DIR / pid
    target.mkdir(parents=True, exist_ok=True)
    try:
        spec = new_import_spec(b.get("inp"), b.get("frd") or None, b.get("dat") or None, b["length_unit"], b["mass_unit"], fr,
                               pid, str(b.get("model_id") or pid), b.get("modes"), target)
    except FEM.FemError as e:
        raise PrepError([problem(e.code, "files", str(e))]) from None
    if "frd" not in spec["files"]:
        raise PrepError([problem("NO_MODES", "frd", "the import specification needs the modal results (.frd); for "
                                 "geometry only, open the deck directly")])
    from aerocase.schema import Validator
    errs = Validator(json.loads((ROOT / "schemas" / "aerocase-calculix-import-1.0.schema.json").read_text(encoding="utf-8"))).errors(spec)
    if errs:
        raise PrepError([problem("SPEC_SCHEMA", e.get("path", ""), e.get("message", "")) for e in errs])
    sp = target / f"{pid}.calculix.json"
    sp.write_bytes(_json_bytes(spec))
    m = FEM.load({"spec": D.rel(sp)})
    return {"spec": D.rel(sp), "summary": FEM.summary(m), "diagnostics": m.diagnostics, "modes_note": m.modes_note,
            "document": spec}


def _git_head() -> str | None:
    try:
        h = (ROOT / ".git" / "HEAD").read_text(encoding="utf-8").strip()
        if h.startswith("ref: "):
            return (ROOT / ".git" / h[5:]).read_text(encoding="utf-8").strip()[:12]
        return h[:12]
    except OSError:
        return None


def _status(res: dict) -> dict:
    st = res["stages"]
    cpl = st.get("coupling") or {}
    case = st.get("case") or {}
    return {"errors": [p for p in res["problems"] if p["level"] == "error"],
            "mesh_built": "geometry" in st and "mesh" in st["geometry"],
            "coupling_ready_for_gaf": bool(cpl.get("ready_for_gaf")),
            "case_status": (case.get("validation") or {}).get("status"),
            "plan_accepted": (case.get("plan") or {}).get("accepted"),
            "plan_executable": (case.get("plan") or {}).get("executable"),
            "validated": False}


def list_projects() -> list:
    out = []
    if PROJECTS_DIR.is_dir():
        for p in sorted(PROJECTS_DIR.glob("*/*.project.json")):
            if p.parent.name.startswith("."):          # a project being replaced (save in progress)
                continue
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                out.append({"path": D.rel(p), "id": d["recipe"]["id"], "title": d["recipe"].get("title"), "status": d.get("status"),
                            "saved_utc": d.get("saved_utc")})
            except (ValueError, KeyError) as e:
                out.append({"path": D.rel(p), "error": str(e)})
    return out


def open_project(rel: str) -> dict:
    """Load a saved project, rebuild it in its draft folder and compare the regenerated artefacts with the saved ones."""
    p = FEM.check_project_path(rel, (".project.json",))
    if PROJECTS_DIR.resolve() not in p.parents:
        raise PrepError([problem("BAD_PATH", "path", "projects are opened from cases/gui_projects/ only")])
    raw = p.read_bytes()
    d = json.loads(raw.decode("utf-8"))
    if d.get("schema") != SCHEMA:
        raise PrepError([problem("SCHEMA", "path", f"not an {SCHEMA} file")])
    recipe = d["recipe"]
    abs_recipe = copy.deepcopy(recipe)
    for k in ("spec", "inp"):
        if k in abs_recipe["structure"]:
            abs_recipe["structure"][k] = D.rel(_res(p.parent, abs_recipe["structure"][k]))
    res = build(abs_recipe)
    saved = d.get("artefacts", {})
    cmp_ = {}
    for name, sha in saved.items():
        f = p.parent / name
        cmp_[name] = {"saved_sha256": sha, "file_present": f.is_file(),
                      "file_unchanged": f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest() == sha}
    rebuilt_if = res["files"].get(f"{recipe['id']}.interface.npz")
    if f"{recipe['id']}.interface.npz" in saved:
        cmp_[f"{recipe['id']}.interface.npz"]["rebuilt_identical"] = rebuilt_if == saved[f"{recipe['id']}.interface.npz"]
    mesh_same = (res["stages"].get("geometry") or {}).get("array_sha256") == d.get("mesh_array_sha256")
    ops_new, ops_old = (res["stages"].get("coupling") or {}).get("operator_sha256"), d.get("operator_sha256")
    ops_same = ops_new == ops_old
    unchecked = not ops_same and _sources_missing(res)                          # M14.2: not built here is not "different"
    if unchecked and f"{recipe['id']}.interface.npz" in saved:
        cmp_[f"{recipe['id']}.interface.npz"]["rebuilt_identical"] = None
    return {"path": D.rel(p), "revision": _revision(raw), "recipe": abs_recipe, "saved": {k: d.get(k) for k in ("saved_utc", "commit", "status", "tool")},
            "build": res, "reproducibility": {"artefacts": cmp_, "mesh_arrays_identical": bool(mesh_same),
                                              "coupling_operators_identical": None if unchecked or not (ops_new or ops_old) else bool(ops_same),
                                              "coupling": "not checked" if unchecked else "none saved" if not (ops_new or ops_old) else "identical" if ops_same else "DIFFERENT",
                                              "all_identical": bool(mesh_same and (ops_same or d.get("operator_sha256") is None)
                                                                    and all(v.get("file_unchanged") for v in cmp_.values())
                                                                    and all(v.get("rebuilt_identical", True) for v in cmp_.values()))}}
