"""P3 lifting pressure of an aeroelastic mode from the stored modal Delta c_p table (pre-registration sections 2-4).

Delta c_p = D S xi_hat, D = stored table (n_panels x n_modes, per unit modal coordinate [1/m], at the stored k_f),
S = diag(s_i) the sign map from the result's modal basis to the table basis (Phi_run = Phi_table S), xi_hat in m
(N1-normalised: then Delta c_p is per m of peak interface displacement). Delta c_p = c_p,lower - c_p,upper (+z).

The table exists only at k_f; nothing here interpolates or extrapolates in k (P7 deferred). Gates G1 (mesh identity),
G2 (basis identity) and G3 (k agreement) decide whether the field is offered at all.
"""
from __future__ import annotations

import numpy as np

G1_MESH_TOL_M = 1e-12          # max |corner difference| [m]
G2_BASIS_TOL_REL = 1e-9        # max |Phi_run - s Phi_table| / max |Phi_table| per mode
G3_K_TOL_REL = 1e-5            # |k_crit - k_f| / k_f


def mesh_identity(corners_run: np.ndarray, corners_table: np.ndarray, tol: float = G1_MESH_TOL_M) -> dict:
    """Gate G1: the panels of the result and of the table are the same panels in the same order.

    corners_*: (n_panels, 4, 2) planform corners x, y [m]."""
    a, b = np.asarray(corners_run, float), np.asarray(corners_table, float)
    if a.shape != b.shape:
        return {"gate": "G1", "ok": False, "reason": f"panel arrays differ in shape {a.shape} vs {b.shape}",
                "max_diff_m": None, "tol_m": tol}
    d = float(np.abs(a - b).max()) if a.size else 0.0
    return {"gate": "G1", "ok": bool(d <= tol), "max_diff_m": d, "tol_m": tol,
            "reason": "" if d <= tol else f"panel corners differ by {d:.3e} m > {tol:.0e} m"}


def basis_sign_map(phi_run: np.ndarray, phi_table: np.ndarray, tol_rel: float = G2_BASIS_TOL_REL) -> dict:
    """Gate G2: Phi_run[:, i] = s_i Phi_table[:, i] with s_i = +-1 for every mode.

    phi_*: (n_rows, n_modes) real (rows: w, dw/dx, dw/dy at the same interface points, same order).
    s_i = sign(Phi_run_i . Phi_table_i) (+1 for a zero product); residual_i = max|Phi_run_i - s_i Phi_table_i| / max|Phi_table_i|."""
    a, b = np.asarray(phi_run, float), np.asarray(phi_table, float)
    if a.shape != b.shape:
        return {"gate": "G2", "ok": False, "signs": None, "residual_rel": None, "tol_rel": tol_rel,
                "reason": f"modal bases differ in shape {a.shape} vs {b.shape}"}
    s = np.sign(np.einsum("ri,ri->i", a, b))
    s[s == 0] = 1.0
    scale = np.abs(b).max(axis=0)
    scale[scale == 0] = 1.0
    res = np.abs(a - b * s).max(axis=0) / scale
    ok = bool(np.all(res <= tol_rel))
    bad = [int(i) for i in np.flatnonzero(res > tol_rel)]
    return {"gate": "G2", "ok": ok, "signs": s.astype(int).tolist(), "residual_rel": res.tolist(), "tol_rel": tol_rel,
            "reason": "" if ok else f"modes (0-based) {bad} are not the table modes up to sign"}


def k_agreement(k_crit: float, k_f: float, tol_rel: float = G3_K_TOL_REL) -> dict:
    """Gate G3: the eigenvector's reduced frequency k_crit and the table's k_f agree (k = omega b_ref / V, dimensionless)."""
    r = abs(float(k_crit) - float(k_f)) / abs(float(k_f))
    return {"gate": "G3", "ok": bool(r <= tol_rel), "k_crit": float(k_crit), "k_f": float(k_f), "rel_diff": r,
            "tol_rel": tol_rel, "reason": "" if r <= tol_rel else f"|k_crit - k_f| / k_f = {r:.3e} > {tol_rel:.0e}"}


def dcp(D: np.ndarray, signs, xi: np.ndarray) -> np.ndarray:
    """Delta c_p = D S xi (complex, per panel). D: (n_panels, n_modes) [1/m]; signs: (n_modes,) +-1; xi: (n_modes,) [m].
    Dimensionless (or per m of peak displacement when xi is N1-normalised)."""
    D = np.asarray(D, complex)
    s = np.asarray(signs, float)
    xi = np.asarray(xi, complex)
    if D.shape[1] != s.shape[0] or s.shape[0] != xi.shape[0]:
        raise ValueError(f"shapes D {D.shape}, signs {s.shape}, xi {xi.shape} are inconsistent")
    return D @ (s * xi)
