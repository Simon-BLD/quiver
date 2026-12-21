"""OI-70 Model B route G2-RB: Delta c_p of the run basis from the frozen basis-free operator X (M12.1, CP-012 / SR-009).

Pre-registration: docs/m12_1_oi70_B_preregistration.md (post-observation criterion; not a retroactive pass of G2).

X (n_panels x 3 n_pts, complex) = AIC^-1 (H_xj + i k_f / b_ref H_j) is the frozen DLM pressure operator of a stored
Delta c_p table, acting on the extended structural vector [w; dw/dx; dw/dy] at the interface points. It contains no
modal data. A table is D_tab = X Phi_tab. For a run whose modal basis Phi_run is defined at the same interface points
(same coordinates, same constrained flags, same spline operators), the run's own table is

    D_run = X Phi_run    [1/m per m of modal coordinate; Delta c_p = c_p,lower - c_p,upper, positive +z; e^{+i omega t}]

at the stored k_f. No transformation, no fit, no pressure target. The original G2 (pressure.basis_sign_map), G3, G4 and
G5 are reused unchanged for RB3, RB5, RB6 and the G5 part of RB7.

Pure NumPy functions: no file I/O, no solver call, no GUI import. Nothing here feeds back into a solver.
"""
from __future__ import annotations

import numpy as np

from .equivalence_a1 import RULE_M86_NEGLIGIBLE_REL, negligible_columns
from .work import generalised_work, panel_work

RB_IDENTITY_TOL = 1e-12        # RB1 / RB2: max|D - X Phi| / max|D| (round-off bound)
RB_OPERATOR_TOL = 1e-12        # RB4: max|H_run - H_ref| / max|H_ref| per spline operator
RB_WORK_IDENTITY_TOL = 1e-9    # RB7: |W_gen - sum W_p| / sum|W_p|


def derive(X: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """D = X Phi. X: (n_panels, 3 n_pts) complex [1/m of joint field]; phi: (3 n_pts, n_modes) real (w, dw/dx, dw/dy
    rows, dimensionless / 1/m). Returns (n_panels, n_modes) complex [1/m per m of modal coordinate]."""
    X = np.asarray(X, complex)
    phi = np.asarray(phi, float)
    if X.shape[1] != phi.shape[0]:
        raise ValueError(f"operator columns {X.shape[1]} != basis rows {phi.shape[0]}")
    return X @ phi


def _identity(D: np.ndarray, X: np.ndarray, phi: np.ndarray, check: str, tol: float) -> dict:
    D = np.asarray(D, complex)
    R = derive(X, phi)
    if D.shape != R.shape:
        return {"check": check, "ok": False, "rel": None, "tol": tol, "reason": f"shape {D.shape} != {R.shape}"}
    scale = float(np.abs(D).max())
    rel = float(np.abs(D - R).max() / scale) if scale > 0 else float("inf")
    ok = bool(rel <= tol)
    return {"check": check, "ok": ok, "rel": rel, "tol": tol,
            "reason": "" if ok else f"max|D - X Phi| / max|D| = {rel:.3e} > {tol:.0e}"}


def operator_identity(D_tab: np.ndarray, X: np.ndarray, phi_tab: np.ndarray, tol: float = RB_IDENTITY_TOL) -> dict:
    """RB1 (operator part): the stored table is X applied to its own basis, D_tab = X Phi_tab."""
    return _identity(D_tab, X, phi_tab, "RB1", tol)


def recomputation(D: np.ndarray, X: np.ndarray, phi: np.ndarray, tol: float = RB_IDENTITY_TOL) -> dict:
    """RB2: the stored derived table equals X Phi_run."""
    return _identity(D, X, phi, "RB2", tol)


def joint_compatibility(xy_run, xy_tab, xy_spline, con_run, con_tab, con_spline) -> dict:
    """RB4 (points): interface x, y [m] of the run basis, of the table basis and of the spline X was built on are
    bitwise equal, and so are the constrained flags (which select the slope columns X uses)."""
    xs = [np.asarray(a, float) for a in (xy_run, xy_tab, xy_spline)]
    cs = [np.asarray(a, bool) for a in (con_run, con_tab, con_spline)]
    same_xy = bool(all(a.shape == xs[0].shape for a in xs) and np.array_equal(xs[0], xs[1]) and np.array_equal(xs[0], xs[2]))
    same_con = bool(all(a.shape == cs[0].shape for a in cs) and np.array_equal(cs[0], cs[1]) and np.array_equal(cs[0], cs[2]))
    dmax = float(max(np.abs(xs[0] - xs[1]).max(), np.abs(xs[0] - xs[2]).max())) if all(a.shape == xs[0].shape for a in xs) else None
    ok = same_xy and same_con
    why = [] if same_xy else [f"interface coordinates differ (max {dmax})"]
    why += [] if same_con else ["constrained flags differ"]
    return {"check": "RB4-points", "ok": ok, "xy_max_abs_diff_m": dmax, "constrained_equal": same_con,
            "reason": "; ".join(why)}


def operator_compatibility(ops_run: dict, ops_ref: dict, tol: float = RB_OPERATOR_TOL) -> dict:
    """RB4 (operators): the run coupling's spline operators (H_j, H_xj, H_l, each (n_panels, 3 n_pts)) equal those X
    was built with."""
    rel = {}
    for k in sorted(ops_ref):
        a, b = np.asarray(ops_run[k], float), np.asarray(ops_ref[k], float)
        rel[k] = float(np.abs(a - b).max() / np.abs(b).max()) if a.shape == b.shape else float("inf")
    ok = bool(all(v <= tol for v in rel.values()))
    bad = [k for k, v in rel.items() if v > tol]
    return {"check": "RB4-operators", "ok": ok, "rel": rel, "tol": tol,
            "reason": "" if ok else f"spline operators {bad} differ by more than {tol:.0e}"}


def work_identity(q_inf: float, area_nz: np.ndarray, h_modes: np.ndarray, D: np.ndarray, xi: np.ndarray,
                  tol: float = RB_WORK_IDENTITY_TOL) -> dict:
    """RB7 (identity): generalised work pi q Im(xi^H Q xi) with Q = (H_l Phi)^T diag(A n_z) D equals the sum of the panel
    work pi q A n_z Im(conj(h) Delta c_p) [J]; relative to sum |W_p|."""
    H = np.asarray(h_modes, float)
    an = np.asarray(area_nz, float)
    D = np.asarray(D, complex)
    xi = np.asarray(xi, complex)
    Q = H.T @ (an[:, None] * D)
    Wg = generalised_work(q_inf, Q, xi)
    Wp = panel_work(q_inf, an, H @ xi, D @ xi)
    sab = float(np.abs(Wp).sum())
    rel = abs(Wg - float(Wp.sum())) / sab if sab > 0 else float("inf")
    ok = bool(rel <= tol)
    return {"check": "RB7-identity", "ok": ok, "W_generalised_J": Wg, "sum_W_panel_J": float(Wp.sum()),
            "sum_abs_W_panel_J": sab, "rel": rel, "tol": tol,
            "reason": "" if ok else f"generalised work differs from the panel sum by {rel:.3e} > {tol:.0e}"}


__all__ = ["RB_IDENTITY_TOL", "RB_OPERATOR_TOL", "RB_WORK_IDENTITY_TOL", "RULE_M86_NEGLIGIBLE_REL", "derive",
           "operator_identity", "recomputation", "joint_compatibility", "operator_compatibility", "negligible_columns",
           "work_identity"]
