"""Versioned coupling-operator file ``aerocase-coupling/1`` (M9.4; docs/coupling_generic.md §6; preregistration F1, F2).

NPZ (ZIP_STORED, fixed timestamps, deterministic) with a JSON metadata string and a SHA-256 per array. The file stores
the SPLINE DEFINITION, not the evaluated operators (5.9 MB each at 32 x 64); the reader re-evaluates them:

  spline_points (n_sp, 2)   real interface points followed by virtual points, aerodynamic frame [m]
  data_map R    (n_sp, n_dof)  spline data = R u  (u = w, or [w; dw/dx; dw/dy])
  coef          (n_sp + 3, n_sp)  inverse saddle-point block of the frozen IPS (scaled coordinates)
  center (2,), scale_L ()   coordinate normalisation of the IPS
  point_j, point_l (n_p, 3) evaluation points (copied from the aero mesh; checked against it on load)
  phi_s (n_dof, m), mode_id (m,), freq_hz (m,)   structural vectors of the selected modes (normalisation in meta)
  interface_point_id, constrained, virtual_source

Consumption (M9.5):  ops, phi_s, meta = load_operators(path)  ->  frozen CouplingOperators accepted by gaf_at(mesh, ops,
phi_s, M, k, b_ref, ...), with mesh = the aero mesh named in meta["inputs"]["aero_mesh"] (SHA-256 verified).
Operator digests (array_sha256 of H_j, H_xj, H_yj, H_l) are recorded; the reader verifies them bitwise (strict) or
reports the max difference (strict=False, other platforms).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .meshio import array_sha
from .modaldata import _npz_bytes

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from agard_flutter.coupling.ips import InfinitePlateSpline  # noqa: E402
from agard_flutter.coupling.operators import CouplingOperators  # noqa: E402

SCHEMA = "aerocase-coupling/1"
GENERATOR = "tools/aerocase/coupling.py (aerocase-coupling/1.0, M9.4)"
ROOT = Path(__file__).resolve().parents[2]


class CouplingFormatError(ValueError):
    pass


def arrays_of(c) -> dict:
    gs = c.spline
    return {"spline_points": np.vstack([gs.xy, gs.virtual]) if len(gs.virtual) else gs.xy.copy(),
            "data_map": gs.R, "coef": gs.sp._Ainv_w, "center": gs.sp.center, "scale_L": np.array(gs.sp.L),
            "point_j": c.aeromesh.point_j, "point_l": c.aeromesh.point_l, "phi_s": c.phi_s,
            "mode_id": c.mode_id.astype(np.int64), "freq_hz": c.freq_hz,
            "interface_point_id": np.asarray(c.field.point_id).astype(np.int64), "constrained": c.field.constrained.astype(bool),
            "virtual_source": gs.virtual_source.astype(np.int64)}


def meta_of(c) -> dict:
    gs = c.spline
    return {"schema": SCHEMA, "generator": GENERATOR, "id": c.spec["id"], "spec": c.spec, "method": gs.method,
            "dof_labels": gs.dof_labels, "n_real_points": int(gs.n), "n_virtual_points": int(len(gs.virtual)),
            "virtual_kind": list(gs.virtual_kind), "load_model": c.spec["load_model"], "inputs": c.inputs,
            "conventions": {"frame": "aerodynamic frame: x streamwise aft, y spanwise, z up (normal of the planar surface)",
                            "units": {"points": "m", "H_j/H_l": "m/m", "H_xj/H_yj": "1/m", "phi_s": "w [m per m of modal "
                                      "coordinate], slopes [1/m per m]"},
                            "normalwash": "W = -(H_xj + i k/b_ref H_j) phi_s  (formulation Eq. 3.2; e^{+i omega t})",
                            "loads": "F_s = H_l^T F_l, F_l = A_p Delta c_p n_z at point_l (baseline quarter_chord_point)",
                            "gaf": "Q_hh = (H_l phi_s)^T F_l [m]; f = q_inf Q xi [N] (unit modal mass when production-eligible)",
                            "slopes": "theta_x = +dw/dy, theta_y = -dw/dx"},
            "normalisation": c.quality["normalisation"], "frames": c.quality["frames"], "quality": c.quality,
            "capability": c.ladder, "ready_for_gaf": c.ready_for_gaf,
            "operator_sha256": {"H_j": array_sha(c.H_j), "H_xj": array_sha(c.H_xj), "H_yj": array_sha(c.H_yj),
                                "H_l": array_sha(c.H_l)},
            "consumption": "load_operators(path) -> (CouplingOperators, phi_s, meta); M9.5 passes them to the frozen gaf_at"}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        v = float(o)
        return v if np.isfinite(v) else None
    return o


def to_bytes(c) -> bytes:
    a = arrays_of(c)
    meta = _clean(meta_of(c))
    meta["array_sha256"] = {k: array_sha(np.asarray(v)) for k, v in sorted(a.items())}
    a = dict(a)
    a["meta_json"] = np.array(json.dumps(meta, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return _npz_bytes(a)


def read(path) -> tuple[dict, dict]:
    with np.load(path, allow_pickle=False) as d:
        a = {k: d[k] for k in d.files}
    m = a.pop("meta_json", None)
    if m is None or m.ndim != 0:
        raise CouplingFormatError(f"{path}: meta_json missing")
    meta = json.loads(str(m[()]))
    if meta.get("schema") != SCHEMA:
        raise CouplingFormatError(f"{path}: not an {SCHEMA} file")
    sums = meta.get("array_sha256", {})
    if set(sums) != set(a):
        raise CouplingFormatError(f"{path}: array set does not match the checksum list")
    bad = [k for k, v in a.items() if array_sha(v) != sums[k]]
    if bad:
        raise CouplingFormatError(f"{path}: checksum mismatch for arrays {bad}")
    return a, meta


def spline_from(a: dict, verify_tol: float = 1e-10) -> InfinitePlateSpline:
    """IPS with the STORED coefficients; the coefficients are re-derived from the points and compared (integrity)."""
    ref = InfinitePlateSpline(a["spline_points"])
    d = np.abs(ref._Ainv_w - a["coef"]).max() / max(np.abs(a["coef"]).max(), 1e-300)
    if d > verify_tol or np.abs(ref.center - a["center"]).max() > 0 or ref.L != float(a["scale_L"]):
        raise CouplingFormatError(f"stored spline coefficients do not match the points (rel. diff {d:.3g})")
    sp = object.__new__(InfinitePlateSpline)
    sp.n, sp.center, sp.L = ref.n, a["center"], float(a["scale_L"])
    sp.xs, sp.A, sp.condition_number = ref.xs, ref.A, ref.condition_number
    sp._Ainv_w = a["coef"]
    return sp


def evaluate(a: dict) -> dict:
    sp = spline_from(a)
    R = a["data_map"]
    return {"H_j": sp.operator(a["point_j"]) @ R, "H_xj": sp.operator_dx(a["point_j"]) @ R,
            "H_yj": sp.operator_dy(a["point_j"]) @ R, "H_l": sp.operator(a["point_l"]) @ R, "condition": sp.condition_number}


def _input_path(path, rel: str) -> Path:
    mp = ROOT / rel
    return mp if mp.exists() else (Path(path).parent / rel).resolve()


def _sha256(p: Path) -> str:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _verify_field_binding(path, a: dict, meta: dict, ma: dict, mmeta: dict) -> None:
    """Bind phi_s, the data map R and the spline points to the recorded interface field (review r2 F2, F3): the field
    file must match its recorded SHA-256, and the transform, mode selection, augmentation and structural vectors are
    re-derived from it with the recorded spec and compared exactly."""
    from . import meshio
    from .coupling_geom import planform_of, transform_field
    from .interface import load_field
    from .spline import build_spline
    fp = _input_path(path, meta["inputs"]["interface_field"]["path"])
    if _sha256(fp) != meta["inputs"]["interface_field"]["sha256"]:
        raise CouplingFormatError(f"{path}: interface field {fp} differs from the recorded SHA-256")
    spec = meta["spec"]
    tr = spec["transform"]
    AF = transform_field(load_field(fp), tr.get("rotation"), tr.get("translation_m"))
    ids = AF.mode_id.tolist()
    if not set(a["mode_id"].tolist()) <= set(ids):
        raise CouplingFormatError(f"{path}: stored mode ids are not in the interface field")
    sel = [ids.index(int(m)) for m in a["mode_id"]]
    if not (np.array_equal(np.asarray(AF.point_id).astype(np.int64), a["interface_point_id"])
            and np.array_equal(AF.constrained, a["constrained"])):
        raise CouplingFormatError(f"{path}: interface point ids / constraint flags differ from the interface field")
    S = None if AF.slopes is None else AF.slopes[:, :, sel]
    gs, _ = build_spline(meta["method"], AF.xyz[:, :2], AF.constrained, planform_of(meshio.to_panelmesh(ma, mmeta)),
                         spec.get("augmentation"), S)
    sp = np.vstack([gs.xy, gs.virtual]) if len(gs.virtual) else gs.xy
    same = {"spline_points": np.array_equal(sp, a["spline_points"]), "data_map": np.array_equal(gs.R, a["data_map"]),
            "virtual_source": np.array_equal(gs.virtual_source.astype(np.int64), a["virtual_source"]),
            "phi_s": np.array_equal(gs.structural_vector(AF.w[:, sel], S), a["phi_s"])}
    if not all(same.values()):
        raise CouplingFormatError(f"{path}: stored arrays are not those derived from the recorded interface field {same}")


def load_operators(path, strict: bool = True, check_mesh: bool = True, check_field: bool = True):
    """(CouplingOperators, phi_s, meta). Verifies array checksums, coefficients, evaluation points vs the aero mesh
    (SHA-256 and coordinates), the operator digests and (check_field) that phi_s, the data map R and the spline points
    are exactly those re-derived from the recorded interface field (SHA-256 verified)."""
    from . import meshio
    a, meta = read(path)
    H = evaluate(a)
    diffs = {k: array_sha(H[k]) == meta["operator_sha256"][k] for k in ("H_j", "H_xj", "H_yj", "H_l")}
    if strict and not all(diffs.values()):
        raise CouplingFormatError(f"{path}: re-evaluated operators differ from the recorded digests {diffs}")
    if check_mesh or check_field:
        mp = _input_path(path, meta["inputs"]["aero_mesh"]["path"])
        if _sha256(mp) != meta["inputs"]["aero_mesh"]["sha256"]:
            raise CouplingFormatError(f"{path}: aero mesh {mp} differs from the recorded SHA-256")
        ma, mmeta = meshio.read(mp)
        if not (np.array_equal(ma["collocation_point"], a["point_j"]) and np.array_equal(ma["doublet_point"], a["point_l"])):
            raise CouplingFormatError(f"{path}: evaluation points differ from the aero mesh")
        if check_field:
            _verify_field_binding(path, a, meta, ma, mmeta)
    ops = CouplingOperators(H_j=H["H_j"], H_xj=H["H_xj"], H_l=H["H_l"], method=f"generic:{meta['method']}",
                            mesh_label=meta["inputs"]["aero_mesh"]["id"] or "", spline_condition=H["condition"])
    meta["_operator_digest_match"] = diffs
    return ops, a["phi_s"], meta
