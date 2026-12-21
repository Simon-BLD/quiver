"""OI-70 basis-equivalence gate G2-E (pre-registration docs/m12_oi70_preregistration.md, CP-011, SR-007).

Applies only after the original gate G2 (pressure.basis_sign_map, unchanged) has failed. Two real modal bases of the
same structure, Phi_run (result) and Phi_tab (Delta c_p table), are accepted as equivalent under a sign map
S = diag(+-1) (Phi_run ~ Phi_tab S, xi_tab = S xi_run, D -> D S, Q -> S Q S) only if the transformed basis preserves the
physical quantities:

  E1  transformation identification: full least-squares T = argmin ||Phi_run - Phi_tab T||_F (not assumed diagonal),
      S = diag(sign diag T), max|T - S| <= 1e-6 and the same S on every row block (w, dw/dx, dw/dy)
  E2  w rows: max|Phi_run,w - Phi_tab,w S| / max|Phi_tab,w| <= 1e-9 per mode (the G2 value)
  E4  normalwash  W = -(H_x + i k / b_ref H) Phi xi  (formulation Eq. 3.2, e^{+i omega t}; k = omega b_ref / V)
  E5  Delta c_p:  D S xi  vs  X Phi_run xi  (X: frozen structural-DOF -> panel Delta c_p operator at k_f, basis-free)
  E6  GAF Q = (H_l Phi_run)^T diag(A n_z) (.) [m], generalised work W = pi q Im(xi^H Q xi) [J], panel work W_p [J]
E3 (slope-residual attribution) and E7 (energy identity) are composed by tools/m12/oi70_equivalence.py from existing
functions. Units: Phi rows w [m per m of modal coordinate], slopes [1/m]; D, X Phi [1/m]; xi [m]; q [Pa].
"""
from __future__ import annotations

import numpy as np

from .work import generalised_work, panel_work

E1_TRANSFORM_TOL = 1e-6        # max |T - S|
E2_W_ROWS_TOL = 1e-9           # w-row residual per mode (= G2_BASIS_TOL_REL)
E3_SLOPE_TOL = 1e-9            # slope reproduction, relative
E_PHYS_TOL = 1e-6              # E4, E5, E6


def _rel(a: np.ndarray, ref: np.ndarray) -> float:
    """max |a - ref| / max |ref| (0 for identical arrays; inf for a nonzero difference against a zero reference)."""
    a, ref = np.asarray(a), np.asarray(ref)
    d = float(np.abs(a - ref).max()) if a.size else 0.0
    s = float(np.abs(ref).max()) if ref.size else 0.0
    return d / s if s > 0 else (0.0 if d == 0 else float("inf"))


def _signs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    s = np.sign(np.einsum("ri,ri->i", a, b))
    s[s == 0] = 1.0
    return s


def identify_transformation(phi_run: np.ndarray, phi_tab: np.ndarray, n_w: int, expected_signs=None,
                            tol: float = E1_TRANSFORM_TOL) -> dict:
    """E1. phi_*: (3 n_w, n) real, rows [w; dw/dx; dw/dy]. expected_signs: the documented sign map (optional)."""
    a, b = np.asarray(phi_run, float), np.asarray(phi_tab, float)
    if a.shape != b.shape or a.shape[0] != 3 * n_w:
        return {"check": "E1", "ok": False, "reason": f"basis shapes {a.shape} / {b.shape} vs 3 x {n_w} rows"}
    T = np.linalg.lstsq(b, a, rcond=None)[0]
    S = np.sign(np.diag(T))
    S[S == 0] = 1.0
    dev = float(np.abs(T - np.diag(S)).max())
    blocks = {nm: _signs(a[k * n_w:(k + 1) * n_w], b[k * n_w:(k + 1) * n_w]) for k, nm in enumerate(("w", "dw_dx", "dw_dy"))}
    same = all(np.array_equal(v, S) for v in blocks.values())
    exp_ok = True if expected_signs is None else bool(np.array_equal(np.asarray(expected_signs, float), S))
    ok = bool(dev <= tol and same and exp_ok)
    why = [] if ok else ([f"max|T - S| = {dev:.3e} > {tol:.0e}"] * (dev > tol) + ["row blocks give different sign maps"] * (not same)
                         + ["sign map differs from the documented one"] * (not exp_ok))
    return {"check": "E1", "ok": ok, "T_dev_max": dev, "tol": tol, "signs": S.astype(int).tolist(),
            "block_signs": {k: v.astype(int).tolist() for k, v in blocks.items()}, "expected_signs_match": exp_ok,
            "reason": "; ".join(why)}


def w_rows_identity(phi_run: np.ndarray, phi_tab: np.ndarray, signs, n_w: int, tol: float = E2_W_ROWS_TOL) -> dict:
    """E2: the w rows are the same up to S (residual per mode relative to max |Phi_tab,w|)."""
    a, b = np.asarray(phi_run, float)[:n_w], np.asarray(phi_tab, float)[:n_w] * np.asarray(signs, float)[None, :]
    sc = np.abs(b).max(axis=0)
    sc[sc == 0] = 1.0
    res = np.abs(a - b).max(axis=0) / sc
    ok = bool(np.all(res <= tol))
    return {"check": "E2", "ok": ok, "residual_rel": res.tolist(), "tol": tol,
            "reason": "" if ok else f"w rows differ by up to {res.max():.3e} > {tol:.0e}"}


def normalwash_equivalence(Hx: np.ndarray, H: np.ndarray, k: float, b_ref: float, phi_run: np.ndarray, phi_tab: np.ndarray,
                           signs, xi: np.ndarray, keep, tol: float = E_PHYS_TOL) -> dict:
    """E4: W = -(H_x + i k / b_ref H) Phi xi at the downwash points, Phi_run vs Phi_tab S, for xi and per kept mode.
    k dimensionless (b_ref [m]); H_x [1/m], H [-] act on the structural DOF vector."""
    A = -(np.asarray(Hx, float) + 1j * (float(k) / float(b_ref)) * np.asarray(H, float))
    Wr = A @ np.asarray(phi_run, float)
    Wt = A @ (np.asarray(phi_tab, float) * np.asarray(signs, float)[None, :])
    xi = np.asarray(xi, complex)
    r_xi = _rel(Wt @ xi, Wr @ xi)
    r_modes = [_rel(Wt[:, i], Wr[:, i]) for i in keep]
    ok = bool(r_xi <= tol and max(r_modes, default=0.0) <= tol)
    return {"check": "E4", "ok": ok, "rel_motion": r_xi, "rel_modes": r_modes, "tol": tol,
            "reason": "" if ok else f"normalwash differs by {max([r_xi, *r_modes]):.3e} > {tol:.0e}"}


def dcp_reconstruction(D: np.ndarray, X: np.ndarray, phi_run: np.ndarray, signs, xi: np.ndarray, keep,
                       tol: float = E_PHYS_TOL) -> dict:
    """E5: D S xi (table, sign map) vs X Phi_run xi (frozen operator, result basis, no S), and per kept mode."""
    DT = np.asarray(D, complex) * np.asarray(signs, float)[None, :]
    DX = np.asarray(X, complex) @ np.asarray(phi_run, float)
    xi = np.asarray(xi, complex)
    r_xi = _rel(DT @ xi, DX @ xi)
    r_modes = [_rel(DT[:, i], DX[:, i]) for i in keep]
    ok = bool(r_xi <= tol and max(r_modes, default=0.0) <= tol)
    return {"check": "E5", "ok": ok, "rel_motion": r_xi, "rel_modes": r_modes, "tol": tol,
            "reason": "" if ok else f"Delta c_p differs by {max([r_xi, *r_modes]):.3e} > {tol:.0e}"}


def work_equivalence(q_inf: float, area_nz: np.ndarray, h_modes: np.ndarray, D: np.ndarray, X: np.ndarray,
                     phi_run: np.ndarray, signs, xi: np.ndarray, keep, tol: float = E_PHYS_TOL) -> dict:
    """E6: GAF Q_T = (H_l Phi_run)^T diag(A n_z) D S vs Q_X = (H_l Phi_run)^T diag(A n_z) X Phi_run [m] (kept modes,
    Frobenius); generalised work |W_T - W_X| / sum|W_p,X| and panel work max|W_p,T - W_p,X| / max|W_p,X| [J]."""
    an = np.asarray(area_nz, float)
    Hm = np.asarray(h_modes, float)
    DT = np.asarray(D, complex) * np.asarray(signs, float)[None, :]
    DX = np.asarray(X, complex) @ np.asarray(phi_run, float)
    QT, QX = Hm.T @ (an[:, None] * DT), Hm.T @ (an[:, None] * DX)
    kk = np.ix_(list(keep), list(keep))
    r_gaf = float(np.linalg.norm(QT[kk] - QX[kk]) / np.linalg.norm(QX[kk]))
    xi = np.asarray(xi, complex)
    h = Hm @ xi
    WpT, WpX = panel_work(q_inf, an, h, DT @ xi), panel_work(q_inf, an, h, DX @ xi)
    WT, WX = generalised_work(q_inf, QT, xi), generalised_work(q_inf, QX, xi)
    sabs = float(np.abs(WpX).sum())
    r_W = abs(WT - WX) / sabs
    r_Wp = _rel(WpT, WpX)
    ok = bool(r_gaf <= tol and r_W <= tol and r_Wp <= tol)
    return {"check": "E6", "ok": ok, "rel_gaf": r_gaf, "rel_generalised_work": r_W, "rel_panel_work": r_Wp, "tol": tol,
            "W_T_J": WT, "W_X_J": WX, "sum_Wp_T_J": float(WpT.sum()), "sum_Wp_X_J": float(WpX.sum()),
            "sum_abs_Wp_T_J": float(np.abs(WpT).sum()), "sum_abs_Wp_X_J": sabs,
            "reason": "" if ok else f"work / GAF differ by {max(r_gaf, r_W, r_Wp):.3e} > {tol:.0e}"}


__all__ = ["E1_TRANSFORM_TOL", "E2_W_ROWS_TOL", "E3_SLOPE_TOL", "E_PHYS_TOL", "identify_transformation",
           "w_rows_identity", "normalwash_equivalence", "dcp_reconstruction", "work_equivalence"]
