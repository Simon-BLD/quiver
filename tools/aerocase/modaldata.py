"""Generic structural modal dataset ``aerocase-modal-dataset/1`` (M9.2; docs/modal_import.md).

Canonical content (always SI, canonical structural frame, project modal convention of formulation §1.2):
  point_id (n,)            unique integer ids
  xyz (n, 3)               [m] canonical frame
  translation (n, 3, m)    dimensionless (m of displacement per m of modal coordinate), unit modal mass 1 kg
  rotation (n, 3, m)       [rad per m of modal coordinate] rotation vector, ONLY if genuinely provided by the source
                           (NaN components = not defined, e.g. the drilling rotation of a slope dataset)
  freq_hz (m,), mode_id (m,), generalized_mass_kg (m,) (= 1 after normalisation), optional generalized_stiffness_N_m,
  constrained (n,), element connectivity (family -> ids, conn) and meta (JSON, schemas/aerocase-modal-dataset-1.0).

Construction (``build``) from a RAW record in native units and the native frame, in this order:
  1. raw checks (ids, shapes, finiteness, positive frequencies, required components) -> ModalImportError lists
  2. units -> SI; frame transform p_c = o + R L p_n, v_c = R v_n, theta_c = R theta_n (proper rotations only)
  3. normalisation from explicit evidence (never from amplitudes): see ``normalize``; every scale factor recorded
  4. optional deterministic sign convention (display reproducibility; recorded, reversible)
The native vectors are recoverable exactly: native = R^T canonical / scale (``to_native``); scale factors, R, o and
the unit factors are stored in meta.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import units
from .frames import FrameError

SCHEMA = "aerocase-modal-dataset/1"
#: M18.1: written only when a dataset carries an M18.1 feature (modal damping); otherwise /1, byte-identical to before
SCHEMA_11 = "aerocase-modal-dataset/1.1"
DAMPING_CONVENTIONS = ("viscous_zeta", "hysteretic_g")
#: element families for which slopes can be reconstructed from the mesh (interface.py, docs/modal_import.md §5)
SLOPE_FAMILIES = ("quad8", "hex20")
ORTHO_TOL = 1e-10


class ModalImportError(ValueError):
    """Raised with a list of diagnostics {code, where, message, hint}."""

    def __init__(self, problems):
        self.problems = problems
        super().__init__("; ".join(f"[{p['code']}] {p['where']}: {p['message']}" for p in problems[:8]))


def problem(code, where, message, hint=""):
    return {"code": code, "where": where, "message": message, "hint": hint}


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------------------- frames
def proper_rotation(R, tol=ORTHO_TOL) -> np.ndarray:
    R = np.asarray(R, float)
    if R.shape != (3, 3) or not np.all(np.isfinite(R)):
        raise FrameError("rotation matrix must be a finite 3 x 3 array")
    e = np.abs(R.T @ R - np.eye(3)).max()
    if e > tol:
        raise FrameError(f"rotation matrix is not orthonormal (|R^T R - I| = {e:.2e} > {tol:g})")
    if np.linalg.det(R) < 0:
        raise FrameError("rotation matrix has det = -1 (reflection): frames must be right-handed")
    return R


def rotate_partial(R, V) -> np.ndarray:
    """v' = R v for (n, 3, m) vectors whose components may be undefined (NaN, e.g. no drilling rotation): a result
    component is defined only if it receives no contribution (|R_ij| > 1e-15) from an undefined input component."""
    V = np.asarray(V, float)
    nanmask = np.isnan(V)
    out = np.einsum("ij,njm->nim", R, np.nan_to_num(V, nan=0.0))
    undefined = np.einsum("ij,njm->nim", (np.abs(R) > 1e-15).astype(float), nanmask.astype(float)) > 0
    out[undefined] = np.nan
    return out


def frame_from_spec(spec) -> tuple[np.ndarray, np.ndarray]:
    """{"origin": {value, unit}, "x_axis": [...], "y_axis": [...]} or {"rotation": 3x3, "origin": ...} -> (R, o [m]);
    p_canonical = o + R p_native (native coordinates already in metres)."""
    if spec is None:
        return np.eye(3), np.zeros(3)
    o = np.array(units.to_si(spec["origin"], "length"), float) if "origin" in spec else np.zeros(3)
    if "rotation" in spec:
        return proper_rotation(spec["rotation"]), o
    from .frames import rotation_from_axes
    return rotation_from_axes(spec["x_axis"], spec["y_axis"], tol=1e-10), o


# ---------------------------------------------------------------------------------------------------------- dataset
@dataclass
class ModalDataset:
    point_id: np.ndarray
    xyz: np.ndarray
    translation: np.ndarray
    rotation: np.ndarray | None
    freq_hz: np.ndarray
    mode_id: np.ndarray
    generalized_mass_kg: np.ndarray
    constrained: np.ndarray | None
    meta: dict
    generalized_stiffness_N_m: np.ndarray | None = None
    elements: dict = field(default_factory=dict)
    mass_matrix: object = None          # scipy sparse (n x n, SI, canonical node order) or None; not serialised
    node_sets: dict = field(default_factory=dict)   # source node sets (e.g. deck NSETs), in memory only
    modal_damping: np.ndarray | None = None          # M18.1, (m,), in the convention of meta["damping"]; schema /1.1 only
    rotation_representation: str | None = None       # as supplied to build (rotation_vector | surface_slopes); in memory only

    @property
    def n_points(self):
        return len(self.point_id)

    @property
    def n_modes(self):
        return len(self.mode_id)

    def mode_index(self, mode_ids):
        ids = self.mode_id.tolist()
        return [ids.index(m) for m in mode_ids]

    def to_native(self):
        """Inverse of the import: native coordinates, translations and rotations (exact up to round-off)."""
        t = self.meta["transform"]
        R, o, L = np.array(t["rotation"]), np.array(t["origin_m"]), t["length_factor"]
        s = np.array(self.meta["normalization"]["scale_translation"]) * np.array(self.meta["sign_convention"]["signs"])
        sr = np.array(self.meta["normalization"]["scale_rotation"]) * np.array(self.meta["sign_convention"]["signs"])
        xyz = (self.xyz - o) @ R / L
        tr = np.einsum("ji,njm->nim", R, self.translation) / s
        rot = None if self.rotation is None else np.einsum("ji,njm->nim", R, self.rotation) / sr
        return xyz, tr, rot


def check_raw(raw) -> list:
    """Structural checks of a raw record (native units). Returns problems (empty = acceptable)."""
    P = []
    src0 = raw.get("source_label", "dataset")
    cx = [k for k in ("xyz", "translation", "rotation") if raw.get(k) is not None and np.iscomplexobj(np.asarray(raw[k]))]
    if cx:                       # M18.1 contract (Amendment A.1): never cast complex values to real (that drops the phase)
        return [problem("COMPLEX_MODES", src0, f"complex values in {cx}", "only real normal modes are supported; "
                        "complex modes (non-proportional damping, gyroscopic systems) need a different structural model")]
    pid = np.asarray(raw["point_id"])
    n = len(pid)
    src = raw.get("source_label", "dataset")
    P += _integer_id_problems(raw["point_id"], "point_id", src) + _integer_id_problems(raw["mode_id"], "mode_id", src)
    if P:                        # uniqueness below is only meaningful on integer ids
        return P
    u, c = np.unique(pid, return_counts=True)
    if (c > 1).any():
        P.append(problem("DUPLICATE_POINT_ID", src, f"{int((c > 1).sum())} duplicate point ids, e.g. {u[c > 1][:5].tolist()}",
                         "point ids must be unique"))
    if raw.get("translation") is None:
        P.append(problem("MISSING_DISPLACEMENT", src, "no translational mode shapes", "provide the displacement field of every mode"))
        return P
    T = np.asarray(raw["translation"], float)
    m = len(raw["mode_id"])
    if np.asarray(raw["xyz"]).shape != (n, 3):
        P.append(problem("SHAPE", src, f"xyz has shape {np.asarray(raw['xyz']).shape}, expected ({n}, 3)"))
    if T.shape != (n, 3, m):
        P.append(problem("SHAPE", src, f"translation has shape {T.shape}, expected ({n}, 3, {m})"))
        return P
    if not np.all(np.isfinite(np.asarray(raw["xyz"], float))):
        P.append(problem("NONFINITE", src, "non-finite coordinates"))
    bad = np.where(~np.all(np.isfinite(T), axis=(0, 1)))[0]
    for j in bad[:5]:
        P.append(problem("MISSING_COMPONENT", f"{src}, mode {raw['mode_id'][j]}", "missing or non-finite translational components",
                         "every point needs all three translations for every retained mode"))
    mid = list(raw["mode_id"])
    if len(set(mid)) != len(mid):
        P.append(problem("DUPLICATE_MODE", src, f"duplicate mode ids {mid}", "each mode once"))
    f = np.asarray(raw["frequencies"]["value"], float)
    if f.shape != (m,):
        P.append(problem("SHAPE", src, f"{f.size} frequencies for {m} modes"))
    else:
        for j in np.where(~(np.isfinite(f) & (f > 0)))[0]:
            P.append(problem("NONPHYSICAL_FREQUENCY", f"{src}, mode {mid[j]}", f"frequency {f[j]!r} {raw['frequencies']['unit']} is not positive",
                             "elastic modes need positive frequencies; rigid-body or negative-eigenvalue modes cannot be imported"))
    if raw.get("rotation") is not None:
        Rt = np.asarray(raw["rotation"], float)
        if Rt.shape != (n, 3, m):
            P.append(problem("SHAPE", src, f"rotation has shape {Rt.shape}, expected ({n}, 3, {m})"))
        elif np.any(np.isinf(Rt)):
            P.append(problem("NONFINITE", src, "infinite rotation components",
                             "undefined components are NaN; infinite values are never accepted"))
    if raw.get("constrained") is not None:                 # review C F3: never coerce 2, -1 or NaN to True
        C = np.asarray(raw["constrained"])
        ok = C.shape == (n,) and (C.dtype.kind == "b" or (C.dtype.kind in "iuf" and np.all(np.isin(C, (0, 1)))))
        if not ok:
            P.append(problem("CONSTRAINED_INVALID", src, f"constrained must be (n,) booleans or 0 / 1 (shape {C.shape}, "
                             f"dtype {C.dtype})", "flag each point as constrained (1 / true) or free (0 / false)"))
    return P


def _frequencies_hz(fr):
    return np.asarray(units.to_si({"value": list(map(float, fr["value"])), "unit": fr["unit"]}, "frequency"), float)


def normalize(mode_id, translation_c, rotation_c, evidence, length_factor, tolerances=None):
    """Per-mode scale factors to unit modal mass [kg], from explicit evidence (formulation §1.2).

    translation_c / rotation_c: canonical-frame vectors in NATIVE magnitude (frame rotated, not yet scaled).
    evidence: list of dicts, each one of
      {"kind": "mass_matrix", "matrix": sparse (n x n, native mass unit), "unit": u, "complete": bool, "label": str}
      {"kind": "generalized_mass", "values": [...], "unit": u, "label": str}  (u: mass kind -> modal coordinate is a
          length; mass_length2 kind -> modal coordinate is dimensionless and phi carries the length unit)
      {"kind": "declared", "modal_mass": {"value", "unit"}, "reference": str}
    Source priority: generalised masses (solver-reported phi^T M phi with the solver's own complete mass matrix) >
    complete mass matrix (user-supplied or independently assembled; an independent assembly reproduces the solver
    matrix only approximately, so it is a check whenever the solver value exists) > referenced declaration. An
    incomplete mass matrix is never a source. All other evidence is a cross-check with the tolerances (relative).
    Never infers a mass from the vector amplitude.
    Returns the 'normalization' meta record (scale factors, status, checks, not_checkable)."""
    tol = {"generalized_mass": 1e-5, "mass_matrix_complete": 1e-5, "mass_matrix_incomplete": 1e-2, "orthogonality": 1e-4,
           "declared": 1e-6}
    tol.update(tolerances or {})
    m = len(mode_id)
    checks, not_checkable, P = [], [], []
    cand = []
    for ev in evidence:
        k = ev["kind"]
        if k == "mass_matrix":
            M = ev["matrix"]
            Mf = units.factor(ev["unit"], "mass")
            G = sum(translation_c[:, c, :].T @ (M @ translation_c[:, c, :]) for c in range(3)) * Mf      # [kg] (phi dimensionless)
            d = np.diag(G).copy()
            if np.any(~(d > 0)):
                P.append(problem("NONPOSITIVE_MODAL_MASS", ev.get("label", "mass matrix"), "phi^T M phi <= 0 for some mode",
                                 "check the mass matrix and the node ordering"))
                continue
            off = np.abs(G - np.diag(d)) / np.sqrt(np.outer(d, d))
            np.fill_diagonal(off, 0.0)
            cand.append({"kind": k, "label": ev.get("label", "mass matrix"), "mass_kg": d, "complete": bool(ev.get("complete")),
                         "orthogonality": float(off.max()) if m > 1 else 0.0})
        elif k == "generalized_mass":
            v = np.asarray(ev["values"], float)
            if v.shape != (m,):
                P.append(problem("SHAPE", ev.get("label", "generalized mass"), f"{v.size} generalised masses for {m} modes"))
                continue
            kind = units.UNITS.get(ev["unit"], (None,))[0]
            if kind == "mass":
                mk = v * units.factor(ev["unit"], "mass")
            elif kind == "mass_length2":
                mk = v * units.factor(ev["unit"], "mass_length2") / length_factor**2
            else:
                try:
                    units.factor(ev["unit"], "mass")
                except units.UnitError as e:
                    P.append(problem("INVALID_UNIT", ev.get("label", "generalized mass"), str(e),
                                     "generalised mass unit: a mass unit (modal coordinate = length) or mass*length^2 "
                                     "(dimensionless modal coordinate)"))
                    continue
            if np.any(~(np.isfinite(mk) & (mk > 0))):
                P.append(problem("NONPOSITIVE_MODAL_MASS", ev.get("label", "generalized mass"), f"non-positive generalised mass {v.tolist()}"))
                continue
            cand.append({"kind": k, "label": ev.get("label", "generalized mass"), "mass_kg": mk})
        elif k == "declared":
            mk = units.to_si(ev["modal_mass"], "mass")
            if not ev.get("reference"):
                P.append(problem("DECLARATION_WITHOUT_EVIDENCE", "normalization", "a declared normalisation needs a reference "
                                 "(document, verification record)", "cite the source statement and its verification"))
                continue
            cand.append({"kind": k, "label": ev["reference"], "mass_kg": np.full(m, mk)})
        else:
            P.append(problem("UNKNOWN_EVIDENCE", "normalization", f"unknown evidence kind {k!r}"))
    if P:
        raise ModalImportError(P)
    order = sorted(cand, key=lambda c: (0 if c["kind"] == "generalized_mass" else
                                        1 if c["kind"] == "mass_matrix" and c["complete"] else 2 if c["kind"] == "declared" else 3))
    src = order[0] if order and not (order[0]["kind"] == "mass_matrix" and not order[0]["complete"]) else None
    status = {"mass_matrix": "mass_matrix", "generalized_mass": "solver_generalized_mass", "declared": "declared"}[src["kind"]] if src else "unestablished"
    if src is None:
        scale = np.ones(m)
        not_checkable.append("unit modal mass: no mass matrix, generalised masses or referenced declaration was supplied; "
                             "the vectors are kept unscaled and the dataset is NOT production-eligible")
    else:
        scale = 1.0 / np.sqrt(src["mass_kg"])
    for c in cand:
        if c is src:
            continue
        rel = np.abs(c["mass_kg"] * scale**2 - 1.0) if src is not None else None
        if c["kind"] == "mass_matrix":
            t = tol["mass_matrix_complete"] if c["complete"] else tol["mass_matrix_incomplete"]
            if c["complete"]:
                ok = rel is not None and bool(rel.max() <= t)
                checks.append({"name": f"modal mass from {c['label']}", "max_rel_deviation": None if rel is None else float(rel.max()),
                               "tolerance": t, "pass": ok})
            else:
                # incomplete mass (shell rotary inertia neglected): expected slightly below 1, never above
                v = c["mass_kg"] * scale**2 if src is not None else c["mass_kg"]
                ok = src is not None and bool(np.all(v <= 1 + tol["mass_matrix_complete"]) and np.all(v >= 1 - t))
                checks.append({"name": f"modal mass from {c['label']} (incomplete: rotary inertia neglected)",
                               "min": float(v.min()), "max": float(v.max()), "tolerance": [1 - t, 1 + tol["mass_matrix_complete"]],
                               "pass": ok})
        else:
            t = tol["declared"] if c["kind"] == "declared" else tol["generalized_mass"]
            ok = rel is not None and bool(rel.max() <= t)
            checks.append({"name": f"modal mass from {c['label']}", "max_rel_deviation": None if rel is None else float(rel.max()),
                           "tolerance": t, "pass": ok})
    mm = [c for c in cand if c["kind"] == "mass_matrix"]
    for c in mm:
        t = tol["orthogonality"] if c["complete"] else tol["mass_matrix_incomplete"]
        checks.append({"name": f"mass orthogonality |phi_i^T M phi_j| / sqrt(m_i m_j), {c['label']}", "max": c["orthogonality"],
                       "tolerance": t, "pass": c["orthogonality"] <= t})
    if not mm:
        not_checkable.append("mass orthogonality phi_i^T M phi_j = 0: needs a mass matrix (only diagonal generalised masses "
                             "or a declaration were supplied)")
    elif not any(c["complete"] for c in mm):
        not_checkable.append("exact orthogonality: the mass matrix is incomplete (shell rotary inertia); orthogonality "
                             "checked to the incomplete-mass tolerance only")
    out = {"status": status, "source": None if src is None else src["label"], "source_kind": None if src is None else src["kind"],
           "target": "unit modal mass, phi^T M phi = 1 kg, phi dimensionless (m per m of modal coordinate)",
           "native_modal_mass_kg": None if src is None else src["mass_kg"].tolist(),
           "scale_translation": scale.tolist(), "scale_rotation": scale.tolist(),
           "checks": checks, "not_checkable": not_checkable}
    out["production_eligible"] = bool(src is not None and all(c["pass"] for c in checks))
    return out


def deterministic_signs(T) -> np.ndarray:
    """+1/-1 per mode such that the translational component of largest magnitude (first in point-major order on ties
    within 1e-12 relative) is positive. Display convention only; physical relative modal information is unchanged."""
    m = T.shape[2]
    s = np.ones(m)
    for j in range(m):
        a = T[:, :, j].ravel()
        amax = np.abs(a).max()
        if amax == 0:
            continue
        k = int(np.argmax(np.abs(a) >= amax * (1 - 1e-12)))
        s[j] = 1.0 if a[k] > 0 else -1.0
    return s


def build(raw, *, length_unit, frame=None, evidence=(), sign_rule="as_provided", tolerances=None, meta=None,
          rotation_representation=None) -> ModalDataset:
    """Raw record (native units / frame) -> canonical ModalDataset. See module docstring for the steps."""
    P = check_raw(raw)
    try:
        L = units.factor(length_unit, "length")
    except units.UnitError as e:
        P.append(problem("INVALID_UNIT", "units.length", str(e), f"use one of {units.units_of('length')}"))
    try:
        R, o = frame_from_spec(frame)
    except (FrameError, KeyError, units.UnitError) as e:
        P.append(problem("INVALID_FRAME", "frame", str(e), "give a proper rotation (orthonormal, det = +1) and an origin"))
    try:
        f_hz = _frequencies_hz(raw["frequencies"])
    except (units.UnitError, KeyError) as e:
        P.append(problem("INVALID_UNIT", "frequencies", str(e), "frequency unit Hz or rad/s"))
    if P:
        raise ModalImportError(P)
    mode_id = np.asarray(raw["mode_id"], int)
    xyz = (np.asarray(raw["xyz"], float) * L) @ R.T + o
    Tn = np.asarray(raw["translation"], float)
    Tc = np.einsum("ij,njm->nim", R, Tn)
    rot = None
    rep = rotation_representation or raw.get("rotation_representation")
    rep_used = None
    if raw.get("rotation") is not None:
        Rn = np.asarray(raw["rotation"], float)
        if rep == "surface_slopes":                        # (dw/dx, dw/dy, -) in the native frame -> rotation vector
            Rn = np.stack([Rn[:, 1, :], -Rn[:, 0, :], np.full_like(Rn[:, 0, :], np.nan)], 1)
        elif rep != "rotation_vector":
            raise ModalImportError([problem("ROTATION_REPRESENTATION", "rotation", f"unknown representation {rep!r}",
                                            "rotation_vector or surface_slopes")])
        rot = rotate_partial(R, Rn)
        rep_used = rep
    ev = list(evidence)
    nm = normalize(mode_id, Tc, rot, ev, L, tolerances)
    s = np.array(nm["scale_translation"])
    sr = s / L
    nm["scale_rotation"] = sr.tolist()
    Tc = Tc * s
    if rot is not None:
        rot = rot * sr
    signs = deterministic_signs(Tc) if sign_rule == "largest_component_positive" else np.ones(len(mode_id))
    if sign_rule not in ("as_provided", "largest_component_positive"):
        raise ModalImportError([problem("SIGN_RULE", "sign_convention", f"unknown rule {sign_rule!r}",
                                        "as_provided or largest_component_positive")])
    Tc = Tc * signs
    if rot is not None:
        rot = rot * signs
    gm = np.ones(len(mode_id)) if nm["status"] != "unestablished" else np.full(len(mode_id), np.nan)
    gk = None if nm["status"] == "unestablished" else gm * (2 * np.pi * f_hz) ** 2   # derived: omega^2 x unit modal mass
    con = raw.get("constrained")
    md = dict(meta or {})
    md.update({
        "schema": SCHEMA,
        "units": {"native": {"length": length_unit, **({"mass": raw["mass_unit"]} if raw.get("mass_unit") else {})},
                  "canonical": {"length": "m", "mass": "kg", "frequency": "Hz", "translation": "m per m of modal coordinate",
                                "rotation": "rad per m of modal coordinate"}},
        "transform": {"rotation": R.tolist(), "origin_m": o.tolist(), "length_factor": L,
                      "rule": "p_c = o + R (L p_n); v_c = R v_n; theta_c = R theta_n; then scale per mode"},
        "dofs": {"translation": ["ux", "uy", "uz"], "rotation": None if rot is None else ["rx", "ry", "rz"],
                 "array_layout": "(point, component, mode)"},
        "modal_coordinate": {"dimension": "length", "unit": "m"},
        "availability": {"translation": True, "rotation": rot is not None,
                         "rotation_components_defined": None if rot is None else
                         [bool(np.all(np.isfinite(rot[:, c, :]))) for c in range(3)],
                         "connectivity": bool(raw.get("elements")), "constrained": con is not None,
                         "generalized_stiffness": gk is not None, "mass_matrix": any(e["kind"] == "mass_matrix" for e in ev)},
        "frequencies": dict(raw.get("frequency_record", {}), native_unit=raw["frequencies"]["unit"]),
        "normalization": nm,
        "sign_convention": {"rule": sign_rule, "signs": signs.tolist()},
    })
    return ModalDataset(point_id=np.asarray(raw["point_id"], int), xyz=xyz, translation=Tc, rotation=rot, freq_hz=f_hz,
                        mode_id=mode_id, generalized_mass_kg=gm, constrained=None if con is None else np.asarray(con, bool),
                        meta=md, generalized_stiffness_N_m=gk, elements=raw.get("elements") or {},
                        rotation_representation=rep_used)


# ----------------------------------------------------------------------------------------- M18.1: modal damping
def damping_problems(damping, n_modes: int) -> list:
    """Checks of a modal-damping record {"values": (m,), "convention": viscous_zeta | hysteretic_g, "source": str}."""
    P = []
    if not isinstance(damping, dict):
        return [problem("DAMPING_INVALID", "modal_damping", "the damping record must be an object")]
    conv = damping.get("convention")
    if not isinstance(conv, str) or conv not in DAMPING_CONVENTIONS:
        P.append(problem("DAMPING_INVALID", "modal_damping/convention", f"unknown convention {conv!r}",
                         f"one of {DAMPING_CONVENTIONS}"))
    raw_v = damping.get("values")
    if isinstance(raw_v, np.ndarray):
        ok_type = raw_v.dtype.kind in "iuf"
    else:
        ok_type = isinstance(raw_v, (list, tuple)) and all(
            isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_)) for x in raw_v)
    if not ok_type:
        return P + [problem("DAMPING_INVALID", "modal_damping/values", "values must be a list of numbers (no strings, "
                            "booleans or nested lists)")]
    v = np.asarray(raw_v, float)
    if v.shape != (n_modes,):
        P.append(problem("DAMPING_INVALID", "modal_damping/values", f"{v.size} damping values for {n_modes} modes",
                         "one value per mode, in the dataset's mode order"))
    elif not np.all(np.isfinite(v)) or np.any(v < 0):
        P.append(problem("DAMPING_INVALID", "modal_damping/values", f"non-finite or negative damping {v.tolist()}",
                         "damping values must be finite and >= 0 (negative damping is never accepted as an input)"))
    elif conv in DAMPING_CONVENTIONS:
        with np.errstate(over="ignore"):
            g = 2.0 * v if conv == "viscous_zeta" else v
        if not np.all(np.isfinite(g)):
            P.append(problem("DAMPING_INVALID", "modal_damping/values", "the loss factor g = 2 zeta overflows",
                             "damping values must give a finite loss factor"))
    src_ = damping.get("source")
    if not isinstance(src_, str) or not src_.strip():
        P.append(problem("DAMPING_INVALID", "modal_damping/source", "the source of the damping values is not stated",
                         "cite the test, the solver output or the assumption the values come from"))
    return P


def with_damping(ds: ModalDataset, damping) -> ModalDataset:
    """Copy of ``ds`` carrying per-mode damping (schema /1.1). The values are kept in their own convention; the conversion
    g = 2 zeta happens in one place only (``hysteretic_g``). Equivalence of a constant zeta and a constant g holds only at
    each mode's natural frequency (e^{+i omega t}; B = g m omega, K_hyst = m omega^2 (1 + i g))."""
    P = damping_problems(damping, ds.n_modes)
    if P:
        raise ModalImportError(P)
    import copy
    md = copy.deepcopy(ds.meta)
    md["schema"] = SCHEMA_11
    md["availability"] = dict(md["availability"], modal_damping=True)
    md["damping"] = {"convention": damping["convention"], "source": damping["source"],
                     "evidence": damping.get("evidence"), "mode_id": ds.mode_id.astype(int).tolist(),
                     "reference_frequency": "the natural frequency of each mode",
                     "note": "constant viscous zeta and constant hysteretic g are equivalent (g = 2 zeta) only at that frequency"}
    return ModalDataset(point_id=ds.point_id, xyz=ds.xyz, translation=ds.translation, rotation=ds.rotation, freq_hz=ds.freq_hz,
                        mode_id=ds.mode_id, generalized_mass_kg=ds.generalized_mass_kg, constrained=ds.constrained, meta=md,
                        generalized_stiffness_N_m=ds.generalized_stiffness_N_m, elements=ds.elements,
                        mass_matrix=ds.mass_matrix, node_sets=ds.node_sets,
                        modal_damping=np.asarray(damping["values"], float).copy(),
                        rotation_representation=ds.rotation_representation)


def g_from_record(values, convention: str) -> np.ndarray:
    """THE single conversion point (Amendment A.6): hysteretic_g as given; viscous_zeta -> g = 2 zeta."""
    v = np.asarray(values, float)
    if convention in ("hysteretic_g", "viscous_zeta"):
        with np.errstate(over="ignore"):
            g = v.copy() if convention == "hysteretic_g" else 2.0 * v
        if not np.all(np.isfinite(g)):
            raise ModalImportError([problem("DAMPING_INVALID", "modal_damping/values", "non-finite loss factor g")])
        return g
    raise ModalImportError([problem("DAMPING_INVALID", "modal_damping/convention", f"unknown convention {convention!r}")])


def hysteretic_g(ds: ModalDataset) -> np.ndarray | None:
    """Per-mode hysteretic loss factor g of the dataset (via g_from_record), or None."""
    if ds.modal_damping is None:
        return None
    return g_from_record(ds.modal_damping, ds.meta["damping"]["convention"])


# ------------------------------------------------------------------------------- M18.1: provenance and prerequisites
ADAPTER_OF_IMPORTER = {"tools/aerocase/importers.import_calculix": "calculix", "tools/aerocase/importers.import_csv": "csv_mapping",
                       "tools/aerocase/modalsource.npz_adapter": "aerocase_modal_npz"}


def common_provenance(ds: ModalDataset) -> dict:
    """Common provenance minimum (Amendment A.5), DERIVED in memory from the existing meta (never written into /1 files).
    ``nulls`` lists the fields the source cannot state."""
    pv = ds.meta.get("provenance", {})
    solver = pv.get("solver") or {}
    files = [{"role": f.get("role"), "sha256": f.get("sha256"), "bytes": f.get("bytes")} for f in pv.get("source_files", [])]
    out = {"source": ADAPTER_OF_IMPORTER.get(pv.get("importer"), pv.get("importer")), "solver": solver.get("name"),
           "solver_version": solver.get("version"), "analysis": "real normal modes", "files": files,
           "units": ds.meta.get("units", {}).get("native"), "frame": (ds.meta.get("transform") or {}).get("rule")}
    out["nulls"] = [k for k in ("source", "solver", "solver_version", "units", "frame") if out[k] in (None, {}, "")]
    if not files:
        out["nulls"].append("files")
    return out


def _q(state, code=None, required="none", **kw):
    return dict(state=state, code=code, required=required, **kw)


def prerequisites(ds: ModalDataset) -> dict:
    """Dataset-level prerequisites per quantity (Amendment A.4). States: provided | reconstructible |
    established_by_evidence | missing | invalid | unsupported | not_required. The CONTEXT level (selected points, frame,
    planarity, coupling method, augmentation; the flutter run) is NOT assessed here: it is reported by
    adapter.coupling_readiness and by the run preparation, and appears here as 'not_evaluated'."""
    out = {"coordinates": _q("provided", required="dataset"), "translations": _q("provided", required="dataset")}
    if ds.rotation is not None:
        defined = [bool(np.all(np.isfinite(ds.rotation[:, c, :]))) for c in range(3)]
        out["rotations"] = _q("provided", None if all(defined) else "ROTATION_COMPONENTS_PARTIAL", "coupling:ips_rot",
                              kind={"rotation_vector": "physical_rotation", "surface_slopes": "supplied_slopes"}.get(
                                  ds.rotation_representation, "unrecorded"), components_defined=defined)
    elif any(f in SLOPE_FAMILIES for f in ds.elements):
        out["rotations"] = _q("reconstructible", "ROTATION_RECONSTRUCTIBLE_FROM_MESH", "coupling:ips_rot",
                              kind="reconstructed_gradient")
    elif ds.elements:
        out["rotations"] = _q("unsupported", "SLOPES_ELEMENT_FAMILY_UNSUPPORTED", "coupling:ips_rot",
                              families=sorted(ds.elements))
    else:
        out["rotations"] = _q("missing", "ROTATION_ABSENT_NO_CONNECTIVITY", "coupling:ips_rot")
    out["constrained"] = (_q("provided", required="coupling") if ds.constrained is not None
                          else _q("missing", "CONSTRAINED_UNAVAILABLE", "coupling"))
    out["frequencies"] = (_q("provided", required="dataset") if np.all(np.isfinite(ds.freq_hz) & (ds.freq_hz > 0))
                          else _q("invalid", "NONPHYSICAL_FREQUENCY", "dataset"))
    nm = ds.meta["normalization"]
    failed = [c["name"] for c in nm["checks"] if not c["pass"]]
    code = {"solver_generalized_mass": "NORMALISATION_SOLVER_GENERALIZED_MASS", "mass_matrix": "NORMALISATION_MASS_MATRIX",
            "declared": "NORMALISATION_DECLARED"}.get(nm["status"])
    detail = dict(production_eligible=bool(nm.get("production_eligible")), evidence_kind=nm.get("source_kind"),
                  scale=nm.get("scale_translation"), checks=[(c["name"], c["pass"]) for c in nm["checks"]],
                  modal_coordinate=ds.meta.get("modal_coordinate"),
                  native_modal_mass_kg=(None if nm["status"] == "unestablished" else
                                        (1.0 / np.asarray(nm["scale_translation"], float) ** 2).tolist()),
                  per_mode_checks="not recorded (aggregate outcomes only; a per-mode record needs a new dataset version)",
                  not_checkable=nm.get("not_checkable", []))
    if nm["status"] == "unestablished":
        out["normalisation"] = _q("missing", "NORMALISATION_UNESTABLISHED", "dataset", **detail)
        out["generalized_mass"] = _q("missing", "NORMALISATION_UNESTABLISHED", "dataset")
    elif failed:
        out["normalisation"] = _q("invalid", "NORMALISATION_CHECK_FAILED", "dataset", failed=failed, **detail)
        out["generalized_mass"] = _q("invalid", "NORMALISATION_CHECK_FAILED", "dataset")
    else:
        out["normalisation"] = _q("established_by_evidence", code, "dataset", **detail)
        out["generalized_mass"] = _q("established_by_evidence", code, "dataset")
    out["generalized_stiffness"] = (_q("reconstructible", "GENERALIZED_STIFFNESS_DERIVED") if ds.generalized_stiffness_N_m is not None
                                    else _q("missing", "NORMALISATION_UNESTABLISHED"))
    out["damping"] = (_q("provided", convention=ds.meta["damping"]["convention"]) if ds.modal_damping is not None
                      else _q("not_required", "DAMPING_ABSENT_OPTIONAL"))
    out["connectivity"] = _q("provided") if ds.elements else _q("missing", "CONNECTIVITY_ABSENT")
    out["units"] = (_q("provided", required="dataset") if ds.meta.get("units", {}).get("native")
                    else _q("missing", "UNITS_UNDECLARED", "dataset"))
    out["frame"] = (_q("provided", required="dataset") if ds.meta.get("transform") else _q("missing", "FRAME_UNDECLARED", "dataset"))
    pv = common_provenance(ds)
    out["provenance"] = (_q("provided", required="dataset", nulls=[k for k in pv["nulls"] if k in ("solver", "solver_version")])
                         if "files" not in pv["nulls"] else _q("missing", "PROVENANCE_NO_FILES", "dataset", nulls=pv["nulls"]))
    return {"quantities": out, "level": readiness(ds)["level"], "context": "not_evaluated",
            "met": not any(q["required"] == "dataset" and q["state"] in ("missing", "invalid", "unsupported")
                           for q in out.values())}


def readiness(ds: ModalDataset) -> dict:
    """Level 'parsed' or 'structurally_validated' (docs/modal_import.md §7); reasons for not reaching the next level."""
    reasons = []
    nm = ds.meta["normalization"]
    if nm["status"] == "unestablished":
        reasons.append("normalisation not established (no mass evidence)")
    failed = [c["name"] for c in nm["checks"] if not c["pass"]]
    if failed:
        reasons.append(f"normalisation checks failed: {failed}")
    if not np.all(ds.freq_hz > 0):
        reasons.append("non-positive frequency")
    if len(np.unique(ds.point_id)) != ds.n_points:
        reasons.append("duplicate point ids")
    if not ds.meta.get("provenance", {}).get("source_files"):
        reasons.append("no source-file checksums recorded")
    return {"level": "parsed" if reasons else "structurally_validated", "reasons": reasons}


# --------------------------------------------------------------------------------------------------- serialisation
def _npz_bytes(arrays: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for k in sorted(arrays):
            b = io.BytesIO()
            np.lib.format.write_array(b, np.asarray(arrays[k]).copy(order="C"), allow_pickle=False)   # keeps 0-d arrays
            zi = zipfile.ZipInfo(f"{k}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, b.getvalue())
    return buf.getvalue()


def meta_from_npz(arrays: dict, path) -> dict:
    m = arrays.pop("meta_json", None)
    if m is None or m.ndim != 0:
        raise ModalImportError([problem("SCHEMA", str(path), "meta_json missing or not a 0-d string array")])
    return json.loads(str(m[()]))


def dataset_bytes(ds: ModalDataset) -> bytes:
    a = {"point_id": ds.point_id.astype(np.int64), "xyz": ds.xyz, "translation": ds.translation, "freq_hz": ds.freq_hz,
         "mode_id": ds.mode_id.astype(np.int64), "generalized_mass_kg": ds.generalized_mass_kg}
    if ds.rotation is not None:
        a["rotation"] = ds.rotation
    if ds.constrained is not None:
        a["constrained"] = ds.constrained
    if ds.generalized_stiffness_N_m is not None:
        a["generalized_stiffness_N_m"] = ds.generalized_stiffness_N_m
    if ds.modal_damping is not None:                      # M18.1: only in /1.1 datasets
        a["modal_damping"] = ds.modal_damping
    for fam, e in sorted(ds.elements.items()):
        a[f"elements_{fam}_ids"] = np.asarray(e["ids"], np.int64)
        a[f"elements_{fam}_conn"] = np.asarray(e["conn"], np.int64)
    a["meta_json"] = np.array(json.dumps(ds.meta, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return _npz_bytes(a)


def _integer_id_problems(ids, name: str, src: str) -> list:
    """Ids must be integers (or integral, finite reals) so that the cast to int is exact (review B F3)."""
    a = np.asarray(ids)
    if a.ndim != 1:
        return [problem("SHAPE", f"{src}/{name}", f"{name} must be one-dimensional, not of shape {a.shape}")]
    if a.dtype.kind in "iu":
        if a.size == 0 or (int(a.min()) >= -(2**63) and int(a.max()) <= 2**63 - 1):    # review C F4: int64 range
            return []
        return [problem("NONINTEGER_ID", f"{src}/{name}", f"{name} values exceed the signed 64-bit range")]
    if a.dtype.kind == "f" and np.all(np.isfinite(a)) and np.all(a == np.round(a)) and np.all(np.abs(a) < 2.0**53):
        return []
    return [problem("NONINTEGER_ID", f"{src}/{name}", f"{name} values are not integers (dtype {a.dtype})",
                    "ids must be integers; a cast would merge distinct ids")]


def damping_record_problems(rec, values, mode_id, where: str) -> list:
    """Stored damping record (meta 'damping' + array) of a /1.1 dataset or an interface field (review B F2, F7, F11)."""
    if not isinstance(rec, dict):
        return [problem("DAMPING_INVALID", where, "meta 'damping' must be an object")]
    P = damping_problems({"values": np.asarray(values), "convention": rec.get("convention"), "source": rec.get("source")},
                         len(mode_id))
    if rec.get("mode_id") != np.asarray(mode_id).astype(int).tolist():
        P.append(problem("DAMPING_INVALID", where, f"damping mode ids {rec.get('mode_id')} differ from the file's mode ids "
                         f"{np.asarray(mode_id).astype(int).tolist()}"))
    for k in ("reference_frequency", "note"):
        if not isinstance(rec.get(k), str) or not rec[k]:
            P.append(problem("DAMPING_INVALID", where, f"meta 'damping' lacks {k!r}"))
    return P


def canonical_problems(a: dict, src: str) -> list:
    """Contract checks of a stored canonical dataset (Amendment A.1, review B F1): real arrays, integer unique ids,
    consistent shapes, finite coordinates / translations / masses, positive frequencies. Rotations may hold NaN
    (undefined components) but never +-inf."""
    need = ("point_id", "xyz", "translation", "freq_hz", "mode_id", "generalized_mass_kg")
    miss = [k for k in need if k not in a]
    if miss:
        return [problem("SCHEMA", src, f"missing arrays {miss}")]
    cx = [k for k, v in a.items() if isinstance(v, np.ndarray) and np.iscomplexobj(v)]
    if cx:
        return [problem("COMPLEX_MODES", src, f"complex values in {cx}", "only real normal modes are supported")]
    num = ("xyz", "translation", "freq_hz", "generalized_mass_kg", "rotation", "generalized_stiffness_N_m", "modal_damping")
    bad = [k for k in num if k in a and a[k].dtype.kind not in "iuf"]       # review C F6: no strings / objects
    if bad:
        return [problem("DAMPING_INVALID" if bad == ["modal_damping"] else "SHAPE", src, f"non-numeric arrays {bad}")]
    P = _integer_id_problems(a["point_id"], "point_id", src) + _integer_id_problems(a["mode_id"], "mode_id", src)
    fams = {k[len("elements_"):-len("_ids")] for k in a if k.startswith("elements_") and k.endswith("_ids")}
    famc = {k[len("elements_"):-len("_conn")] for k in a if k.startswith("elements_") and k.endswith("_conn")}
    if fams != famc:                                                         # review C F8: paired connectivity members
        P.append(problem("SCHEMA", src, f"unpaired element members {sorted(fams ^ famc)}"))
    if P:
        return P
    n, m = len(a["point_id"]), len(a["mode_id"])
    shp = {"xyz": (n, 3), "translation": (n, 3, m), "freq_hz": (m,), "mode_id": (m,), "point_id": (n,),
           "generalized_mass_kg": (m,), "rotation": (n, 3, m), "constrained": (n,), "generalized_stiffness_N_m": (m,),
           "modal_damping": (m,)}
    P += [problem("SHAPE", src, f"{k} has shape {a[k].shape}, expected {s}") for k, s in shp.items()
          if k in a and a[k].shape != s]
    if P:
        return P
    if len(np.unique(a["point_id"])) != n:
        P.append(problem("DUPLICATE_POINT_ID", src, "duplicate point ids"))
    if len(np.unique(a["mode_id"])) != m:
        P.append(problem("DUPLICATE_MODE", src, "duplicate mode ids"))
    for k in ("xyz", "translation", "generalized_mass_kg", "generalized_stiffness_N_m"):
        if k in a and not np.all(np.isfinite(a[k].astype(float))):
            P.append(problem("NONFINITE", src, f"non-finite values in {k}"))
    if "rotation" in a and np.any(np.isinf(a["rotation"].astype(float))):
        P.append(problem("NONFINITE", src, "infinite values in rotation"))
    if not np.all(np.isfinite(a["freq_hz"].astype(float)) & (a["freq_hz"].astype(float) > 0)):
        P.append(problem("NONPHYSICAL_FREQUENCY", src, "non-positive or non-finite frequencies"))
    if np.any(a["generalized_mass_kg"].astype(float) <= 0):
        P.append(problem("NONPHYSICAL_MASS", src, "non-positive generalised masses"))
    if "constrained" in a and a["constrained"].dtype.kind != "b":
        P.append(problem("SHAPE", src, f"constrained must be boolean, not {a['constrained'].dtype}"))
    return P


def load_dataset(path) -> ModalDataset:
    with np.load(path, allow_pickle=False) as d:
        a = {k: d[k] for k in d.files}
    meta = meta_from_npz(a, path)
    if meta.get("schema") not in (SCHEMA, SCHEMA_11):
        raise ModalImportError([problem("SCHEMA", str(path), f"not an {SCHEMA} or {SCHEMA_11} file ({meta.get('schema')!r})")])
    P = canonical_problems(a, str(path))
    if P:
        raise ModalImportError(P)
    has_arr, has_meta = "modal_damping" in a, "damping" in meta
    if has_arr != has_meta or has_arr != (meta["schema"] == SCHEMA_11):
        raise ModalImportError([problem("DAMPING_INVALID", str(path), "modal_damping array and meta 'damping' must both be "
                                        f"present (schema {SCHEMA_11}) or both absent (schema {SCHEMA})")])
    if (meta.get("availability") or {}).get("modal_damping", False) is not has_arr:     # literal booleans only
        raise ModalImportError([problem("DAMPING_INVALID", str(path), "availability.modal_damping disagrees with the file")])
    if has_arr:
        P = damping_record_problems(meta["damping"], a["modal_damping"], a["mode_id"], str(path))
        if P:
            raise ModalImportError(P)
    els = {}
    for k in list(a):
        if k.startswith("elements_") and k.endswith("_ids"):
            fam = k[len("elements_"):-len("_ids")]
            els[fam] = {"ids": a.pop(k), "conn": a.pop(f"elements_{fam}_conn")}
    return ModalDataset(point_id=a["point_id"], xyz=a["xyz"], translation=a["translation"], rotation=a.get("rotation"),
                        freq_hz=a["freq_hz"], mode_id=a["mode_id"], generalized_mass_kg=a["generalized_mass_kg"],
                        constrained=a.get("constrained"), meta=meta, generalized_stiffness_N_m=a.get("generalized_stiffness_N_m"),
                        elements=els, modal_damping=a.get("modal_damping"))


def mac(A, B) -> np.ndarray:
    """MAC_ij = (a_i . b_j)^2 / ((a_i . a_i)(b_j . b_j)) for column vectors (formulation Eq. 1.5)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    num = (A.T @ B) ** 2
    return num / np.outer(np.einsum("ij,ij->j", A, A), np.einsum("ij,ij->j", B, B))


__all__ = ["ModalDataset", "ModalImportError", "build", "normalize", "readiness", "with_damping", "hysteretic_g",
           "damping_problems", "prerequisites", "common_provenance", "SCHEMA_11", "dataset_bytes", "load_dataset", "mac",
           "deterministic_signs", "proper_rotation", "frame_from_spec", "sha256_file", "check_raw", "problem"]
