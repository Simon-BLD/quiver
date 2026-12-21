"""Generic structural-aerodynamic coupling: orchestration, checks, quality report, ladder (M9.4; docs/coupling_generic.md).

    build(spec, base) -> Coupling        (raises coupling_geom.CouplingError with coded problems on rejection)

Spec (``aerocase-coupling-spec/1``, schemas/aerocase-coupling-spec-1.0.schema.json):
    interface_field   M9.2 interface field (.interface.npz), its own target frame
    aero_mesh         M9.3 aero mesh (.aeromesh.npz), aerodynamic frame (x streamwise aft, z up)
    transform         {"rotation": 3x3, "translation_m": [3]}: p_aero = R p_interface + t  (EXPLICIT, identity included)
    method            "ips" | "ips_r";  augmentation (ips_r, every key required; spline.AUG_KEYS)
    load_model        "quarter_chord_point" (baseline) | "quarter_chord_line" | "panel_area" (diagnostic)
    normal_offset_m   optional declared tolerance for interface points off the aerodynamic plane (recorded projection)
    modes             optional list of mode ids (default: all)

Operators (all from ONE spline; columns = structural DOFs u = w (ips) or [w; dw/dx; dw/dy] (ips_r), aero frame):
    H_j  (n_p, n_dof)  w at the 3/4-chord collocation points             [m/m]
    H_xj (n_p, n_dof)  dw/dx at the collocation points                    [1/m]   (DLM normalwash, Eq. 3.2)
    H_yj (n_p, n_dof)  dw/dy at the collocation points                    [1/m]   (diagnostic; unused by planar DLM)
    H_l  (n_p, n_dof)  w at the 1/4-chord load points (point_l)           [m/m]   (baseline load transfer F_s = H_l^T F_l)
Normalwash: W = -(H_xj + i k/b_ref H_j) Phi_s;  GAF (M9.5, frozen gaf_at): Q = (H_l Phi_s)^T diag(A n_z) DCP  [m].
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import coverage as cov3
from . import meshio
from .coupling_geom import (CouplingError, planform_of, point_set_checks, problem, spline_coverage, transform_field)
from .interface import load_field
from .load_transfer import MODELS, load_points, point_forces, resultants, structural_resultants, virtual_work_error
from .spline import build_spline

SPEC_SCHEMA = "aerocase-coupling-spec/1"
LADDER_7 = "structurally_aerodynamically_coupled_ready_for_gaf"
LADDER_8 = "flutter_executable"
TOL = {"S2_value": 1e-11, "S2_slope": 1e-9, "S3": 1e-10, "L1": 1e-13, "L2": 1e-12}
DISCLAIMER = ("A small spline residual or leave-one-out error is NOT evidence of flutter convergence; convergence must be "
              "shown on the GAF / flutter results with interface-point and panel refinement.")


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@dataclass
class Coupling:
    spec: dict
    spline: object
    H_j: np.ndarray
    H_xj: np.ndarray
    H_yj: np.ndarray
    H_l: np.ndarray
    phi_s: np.ndarray
    mode_id: np.ndarray
    freq_hz: np.ndarray
    aeromesh: object                 # frozen AeroMesh
    panelmesh: object
    field: object                    # AeroFrameField
    inputs: dict
    quality: dict
    ladder: list
    meta_mesh: dict
    warnings: list = field(default_factory=list)

    def coupling_operators(self):
        """Frozen ``agard_flutter.coupling.operators.CouplingOperators`` for the frozen GAF ``gaf_at`` (M9.5)."""
        from agard_flutter.coupling.operators import CouplingOperators
        return CouplingOperators(H_j=self.H_j, H_xj=self.H_xj, H_l=self.H_l, method=f"generic:{self.spline.method}",
                                 mesh_label=self.aeromesh.label, spline_condition=self.spline.condition_number)

    @property
    def ready_for_gaf(self) -> bool:
        return self.ladder[6]["status"] in ("pass", "pass_with_warnings")


ROOT = Path(__file__).resolve().parents[2]


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def _resolve(base: Path, p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else (base / q).resolve()


def load_spec(path) -> tuple[dict, Path]:
    path = Path(path)
    spec = json.loads(path.read_text(encoding="utf-8"))
    return spec, path.parent


def build(spec: dict, base: Path, random_seed: int = 0) -> Coupling:
    if spec.get("schema") != SPEC_SCHEMA:
        raise CouplingError([problem("SPEC", "schema", f"expected {SPEC_SCHEMA!r}")])
    from .schema import Validator
    sv = Validator(json.loads((ROOT / "schemas/aerocase-coupling-spec-1.0.schema.json").read_text(encoding="utf-8")))
    errs = sv.errors(spec)
    if errs:
        raise CouplingError([problem("SPEC", e.get("path", ""), e.get("message", "")) for e in errs])
    for k in ("id", "interface_field", "aero_mesh", "transform", "method", "load_model"):
        if k not in spec:
            raise CouplingError([problem("SPEC", k, f"required key {k!r} missing (no defaults)")])
    if spec["load_model"] not in MODELS:
        raise CouplingError([problem("SPEC", "load_model", f"unknown load model {spec['load_model']!r} {MODELS}")])
    fpath, mpath = _resolve(base, spec["interface_field"]), _resolve(base, spec["aero_mesh"])
    F = load_field(fpath)
    a, mmeta = meshio.read(mpath)
    pm = meshio.to_panelmesh(a, mmeta)
    mid = (mmeta.get("source") or {}).get("id") or mpath.stem
    inputs = {"interface_field": {"path": _rel(fpath), "sha256": sha256_file(fpath), "schema": F.meta.get("schema"),
                                  "dataset_id": F.meta.get("dataset_id"), "slope_method": F.meta.get("slopes", {}).get("method")},
              "aero_mesh": {"path": _rel(mpath), "sha256": sha256_file(mpath), "id": mid,
                            "reference": mmeta.get("reference"), "agard_equivalent": mmeta.get("agard_equivalent")}}
    return couple(F, pm, mmeta, spec, inputs, label=mid, random_seed=random_seed)


def couple(F, pm, mmeta: dict, spec: dict, inputs: dict, label: str = "", random_seed: int = 0) -> Coupling:
    """In-memory coupling of an InterfaceField and a PanelMesh (mmeta: aero-mesh metadata, used for the ladder)."""
    for k in ("transform", "method", "load_model"):
        if k not in spec:
            raise CouplingError([problem("SPEC", k, f"required key {k!r} missing (no defaults)")])
    if spec["load_model"] not in MODELS:
        raise CouplingError([problem("SPEC", "load_model", f"unknown load model {spec['load_model']!r} {MODELS}")])
    am = pm.to_aeromesh(label=label)
    pf = planform_of(pm)
    tr = spec["transform"]
    AF = transform_field(F, tr.get("rotation"), tr.get("translation_m"))
    ids = AF.mode_id.tolist()
    if spec.get("modes") is None:
        sel = list(range(len(ids)))
    else:
        req = list(spec["modes"])
        bad = [m for m in req if m not in ids]
        dup = sorted({m for m in req if req.count(m) > 1})
        if bad or dup or not req:
            raise CouplingError([problem("SPEC", "modes", f"mode selection invalid: unknown ids {bad}, duplicate ids {dup}"
                                         f"{', empty list' if not req else ''} (available {ids})")])
        sel = [ids.index(m) for m in req]
    w = AF.w[:, sel]
    S = None if AF.slopes is None else AF.slopes[:, :, sel]
    if not np.all(np.isfinite(w)):
        raise CouplingError([problem("NONFINITE_MODES", "interface", "non-finite normal displacements in the selected modes")])
    xy = AF.xyz[:, :2]
    ps = point_set_checks(xy)
    L = ps["L_m"]
    warnings = []
    dz = AF.xyz[:, 2] - pf.z0
    off_decl = spec.get("normal_offset_m")
    tol_z = max(1e-9 * L, abs(off_decl) if off_decl is not None else 0.0)
    if np.abs(dz).max() > tol_z:
        raise CouplingError([problem("INTERFACE_NOT_COPLANAR", "interface", f"interface points up to {np.abs(dz).max():.3g} m off "
                                     "the aerodynamic plane; declare normal_offset_m to accept a projection along z explicitly")])
    if np.abs(dz).max() > 1e-9 * L:
        warnings.append(f"declared projection along z: interface points up to {np.abs(dz).max():.3g} m off the aerodynamic plane")
    P3 = np.column_stack([xy, np.full(len(xy), pf.z0)])
    geo = cov3.diagnostics(pm, P3, AF.point_id)
    if geo["verdict"] == "incompatible":
        raise CouplingError([problem("GEOMETRY_INCOMPATIBLE", "coverage", r) for r in geo["reasons"]])
    warnings += geo["warnings"]
    gs, cond = build_spline(spec["method"], xy, AF.constrained, pf, spec.get("augmentation"), S)
    if cond["status"] == "warn":
        warnings.append(f"spline condition number {cond['condition_number']:.3g} > {cond['warn_above']:g}")
    ev = np.vstack([am.point_j[:, :2], am.point_l[:, :2]])
    sc = spline_coverage(xy, ev, ps["nn_median_m"], L)
    if sc["status"] == "reject":
        raise CouplingError(sc["problems"])
    warnings += sc["warnings"]
    H_j, H_xj, H_yj, H_l = gs.H(am.point_j), gs.Hx(am.point_j), gs.Hy(am.point_j), gs.H(am.point_l)
    phi = gs.structural_vector(w, S)
    q = quality(gs, am, xy, AF, w, S, phi, H_j, H_xj, H_l, spec["load_model"], random_seed)
    Tsel = F.translation[:, :, sel]
    q["out_of_plane_fraction_per_mode"] = (np.linalg.norm(w, axis=0) / np.maximum(np.linalg.norm(Tsel, axis=(0, 1)), 1e-300)).tolist()
    for mid, fr in zip(AF.mode_id[sel], q["out_of_plane_fraction_per_mode"]):
        if fr < 1e-2:
            warnings.append(f"mode {int(mid)} is essentially in-plane (|w| / |u| = {fr:.3g}): the planar coupling transmits only "
                            "w; its slope errors are not meaningful")
    q.update({"interface": _interface_record(ps, AF, gs, xy), "coverage_geometric": {k: v for k, v in geo.items() if not k.startswith("_")},
              "coverage_spline": sc, "conditioning": cond, "augmentation": gs.augmentation, "warnings": warnings,
              "disclaimer": DISCLAIMER, "m9_2_deviations_carried": F.meta.get("deviations", "see verification_logs/"
                                                                               "M9_2_verification_report.md (A8, A9, R2, T3)")})
    checks_pass = all(q["checks"].values())
    nm = {"status": F.meta.get("normalization_status"), "production_eligible": bool(F.meta.get("normalization_production_eligible")),
          "dataset_normalization": F.meta.get("dataset_normalization"),
          "statement": "operators are normalisation-independent; phi_s carries the interface-field normalisation (unit modal "
                       "mass when production-eligible); Q_hh scales as S Q S under xi -> S xi"}
    q["normalisation"] = nm
    q["frames"] = AF.record
    lad = ladder(mmeta, checks_pass, nm["production_eligible"], warnings)
    return Coupling(spec=spec, spline=gs, H_j=H_j, H_xj=H_xj, H_yj=H_yj, H_l=H_l, phi_s=phi, mode_id=AF.mode_id[sel],
                    freq_hz=F.freq_hz[sel], aeromesh=am, panelmesh=pm, field=AF, inputs=inputs, quality=q, ladder=lad,
                    meta_mesh=mmeta, warnings=warnings)


def _interface_record(ps, AF, gs, xy) -> dict:
    nn = ps["nn"]
    return {"n_points": int(len(xy)), "n_constrained": int(AF.constrained.sum()), "n_virtual": int(len(gs.virtual)),
            "n_spline_points": int(gs.sp.n), "n_dof": int(gs.n_dof), "dof_labels": gs.dof_labels,
            "spacing_m": {"nn_min": ps["nn_min_m"], "nn_median": ps["nn_median_m"], "nn_max": ps["nn_max_m"],
                          "nn_max_over_min": float(nn.max() / nn.min())},
            "extent_m": {"x": [float(xy[:, 0].min()), float(xy[:, 0].max())], "y": [float(xy[:, 1].min()), float(xy[:, 1].max())]},
            "L_m": ps["L_m"]}


def quality(gs, am, xy, AF, w, S, phi, H_j, H_xj, H_l, load_model: str, seed: int) -> dict:
    """Numerical checks S2, S3, S4, L1, L2 and the slope reconstruction (brief Task 10)."""
    rng = np.random.default_rng(seed)
    x0, y0 = float(xy[:, 0].mean()) + 0.123, float(xy[:, 1].mean()) - 0.071     # arbitrary reference point
    rv = gs.rigid_vectors(x0, y0)
    pj, pl = am.point_j, am.point_l
    exact = {"Tz": (np.ones(len(pj)), np.ones(len(pl)), np.zeros(len(pj))),
             "Rx": (pj[:, 1] - y0, pl[:, 1] - y0, np.zeros(len(pj))),
             "Ry": (-(pj[:, 0] - x0), -(pl[:, 0] - x0), -np.ones(len(pj)))}
    scale = max(1.0, float(np.abs(xy).max()) + abs(x0) + abs(y0))
    rig = {}
    for k, u in rv.items():
        ej, el, ex = exact[k]
        rig[k] = {"H_j": float(np.abs(H_j @ u - ej).max() / scale), "H_l": float(np.abs(H_l @ u - el).max() / scale),
                  "H_xj": float(np.abs(H_xj @ u - ex).max())}
    rig_max_v = max(max(r["H_j"], r["H_l"]) for r in rig.values())
    rig_max_s = max(r["H_xj"] for r in rig.values())
    # S3 node residual and S4 leave-one-out
    Hn = gs.H(np.column_stack([xy, np.zeros(len(xy))]))
    res = Hn @ phi - w
    wmax = np.maximum(np.abs(w).max(axis=0), 1e-300)
    loo = gs.loo_residuals(phi)
    # slope reconstruction at free real points
    free = ~AF.constrained
    sl = None
    if S is not None:
        fin = np.all(np.isfinite(S), axis=(1, 2))                            # plain IPS may carry non-finite slopes
        free = free & fin
        P0 = np.column_stack([xy, np.zeros(len(xy))])
        gx, gy = gs.Hx(P0) @ phi, gs.Hy(P0) @ phi
        sl = {"dwdx_rel_err": [float(np.linalg.norm(gx[free, i] - S[free, 0, i]) / max(np.linalg.norm(S[free, 0, i]), 1e-300))
                               for i in range(w.shape[1])],
              "dwdy_rel_err": [float(np.linalg.norm(gy[free, i] - S[free, 1, i]) / max(np.linalg.norm(S[free, 1, i]), 1e-300))
                               for i in range(w.shape[1])],
              "gradient_rel_err": [float(np.sqrt(np.sum((gx[free, i] - S[free, 0, i]) ** 2 + (gy[free, i] - S[free, 1, i]) ** 2))
                                         / max(np.sqrt(np.sum(S[free, 0, i] ** 2 + S[free, 1, i] ** 2)), 1e-300))
                                   for i in range(w.shape[1])],
              "definition": "dwdx/dwdy_rel_err: per component |g_rec - g_ref| / |g_ref| (M5 slope_error_vs_FE definition; "
                            "meaningless when a component vanishes); gradient_rel_err: both components together",
              "points": "non-constrained real interface points", "reference": "interface-field slopes (method recorded in inputs)"}
        if not fin.all():
            sl["points_excluded_nonfinite_slopes"] = int((~fin).sum())
    # L1 / L2 for every load model (the selected one is the operator output; others diagnostic)
    lt = {}
    for model in ("quarter_chord_point", "quarter_chord_line", "panel_area"):
        P, idx, wt = load_points(am, model)
        Hp = H_l if model == "quarter_chord_point" else gs.H(P)
        dcp = rng.standard_normal(len(am.area)) + 1j * rng.standard_normal(len(am.area))
        f = point_forces(dcp, idx, wt)
        du = rng.standard_normal(gs.n_dof)
        vw = virtual_work_error(Hp, f, du)
        lever = np.array([1.0, np.abs(P[:, 1] - y0).max(), np.abs(P[:, 0] - x0).max()])
        rec = {"n_load_points": int(len(P)), "virtual_work_rel_err": vw}
        for name, fp in (("random", f), ("uniform", point_forces(np.ones(len(am.area)), idx, wt))):
            Fs = Hp.T @ fp
            ra = resultants(P, fp, x0, y0)
            rs = structural_resultants(gs, Fs, x0, y0)
            rec[f"equilibrium_{name}_rel_sum_abs"] = float((np.abs(rs - ra) / (np.abs(fp).sum() * lever)).max())
            rec[f"equilibrium_{name}_rel_resultant"] = float(np.abs(rs - ra).max() / max(np.abs(ra).max(), 1e-300))
        rec["equilibrium_rel_err"] = max(rec["equilibrium_random_rel_sum_abs"], rec["equilibrium_uniform_rel_resultant"])
        lt[model] = rec
    checks = {"S2_rigid_values": rig_max_v <= TOL["S2_value"], "S2_rigid_slopes": rig_max_s <= TOL["S2_slope"],
              "S3_node_residual": bool(np.all(np.abs(res).max(axis=0) / wmax <= TOL["S3"])),
              "L1_virtual_work": all(v["virtual_work_rel_err"] <= TOL["L1"] for v in lt.values()),
              "L2_equilibrium": all(v["equilibrium_rel_err"] <= TOL["L2"] for v in lt.values()),
              "finite_operators": bool(np.all(np.isfinite(H_j)) and np.all(np.isfinite(H_xj)) and np.all(np.isfinite(H_l)))}
    return {"checks": checks, "tolerances": TOL, "load_model": load_model,
            "rigid_body_reproduction": {"per_vector": rig, "max_value_err_rel": rig_max_v, "max_slope_err": rig_max_s,
                                        "reference_point_m": [x0, y0]},
            "interpolation_residual_rel": {"max_per_mode": (np.abs(res).max(axis=0) / wmax).tolist(),
                                           "rms_per_mode": (np.sqrt(np.mean(res ** 2, axis=0)) / wmax).tolist()},
            "leave_one_out_rel": {"max_per_mode": (np.abs(loo).max(axis=0) / wmax).tolist(),
                                  "rms_per_mode": (np.sqrt(np.mean(loo ** 2, axis=0)) / wmax).tolist(),
                                  "note": "Rippa leave-one-out at the real points (diagnostic; not a convergence measure)"},
            "slope_reconstruction": sl, "load_transfer": lt,
            "operator_norms": {"max_abs_H_j": float(np.abs(H_j).max()), "max_abs_H_xj_per_m": float(np.abs(H_xj).max()),
                               "max_abs_H_l": float(np.abs(H_l).max()),
                               "max_row_sum_abs_H_j": float(np.abs(H_j).sum(axis=1).max())}}


def ladder(mmeta: dict, checks_pass: bool, norm_ok: bool, warnings: list) -> list:
    """M9.3 levels 1-6 copied verbatim from the aero-mesh file, level 7 (coupling), level 8 (unavailable)."""
    L = [dict(c) for c in mmeta.get("capability", [])[:6]]
    reasons = []
    dlm = L[4]["status"] if len(L) > 4 else "unknown"
    if dlm not in ("verified", "available_unverified"):
        reasons.append(f"aerodynamic level 5 is {dlm!r}")
    if not checks_pass:
        reasons.append("a coupling check failed (see quality.checks)")
    if not norm_ok:
        reasons.append("modal normalisation not production-eligible")
    if reasons:
        st = "fail"
    else:
        st = "pass_with_warnings" if warnings else "pass"
        reasons = ["all coupling checks pass (G, S, L); operators ready for the frozen GAF"]
        if dlm == "available_unverified":
            reasons.append("DLM for this geometry is available but unverified (level 5)")
        reasons += [f"warning: {w}" for w in warnings]
    L.append({"level": 7, "name": LADDER_7, "status": st, "reasons": reasons})
    L.append({"level": 8, "name": LADDER_8, "status": "unavailable",
              "reasons": ["no case-driven GAF / flutter execution path for generic cases (M9.5)"]})
    return L
