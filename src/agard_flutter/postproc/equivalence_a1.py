"""OI-70 amendment A1 to gate G2-E (docs/m12_oi70_amendment1.md; CP-011 section 5; SR-008). POST-OBSERVATION criterion.

The pre-registered E1 (equivalence.identify_transformation, SR-007) is unchanged and still fails for Model A. A1 replaces
the ill-posed full identification by three checks:
  E1a  identification on the active subspace A (modes that are not inactive by BOTH pre-existing rules: table column
       negligible, R-M8.6, max|D_col| < 1e-6 max|D|; in-plane, R-M9.4, ||w|| / ||(u, v, w)|| < 1e-2 on both sources),
       full |A| x |A| least squares, max|T_A - S_A| <= 1e-6, column-scaled condition number kappa_A <= 1e3
  E1b  each inactive mode on its own scale and in physical units: sign, displacement / slopes, normalwash, Delta c_p, GAF
  E1c  full physical equivalence with S_rev over ALL modes (no exclusion): Delta c_p field, 6 x 6 GAF and its coupling
       blocks, panel / generalised / every modal work
No mode is removed from any dataset. Units: Phi rows w [m/m], slopes [1/m]; D, X Phi [1/m]; Q [m]; xi [m]; W [J].
Normalwash W = -(H_x + i k / b_ref H) Phi xi (formulation Eq. 3.2, e^{+i omega t}).
"""
from __future__ import annotations

import numpy as np

from .equivalence import E1_TRANSFORM_TOL, E2_W_ROWS_TOL, E_PHYS_TOL, _rel, _signs
from .work import generalised_work, modal_work, panel_work

A1_KAPPA_MAX = 1e3             # 1e-9 data tolerance x 1e3 = 1e-6 identification tolerance
A1_FREQ_TOL = 1e-5             # .frd prints 6 significant digits
RULE_M86_NEGLIGIBLE_REL = 1e-6  # tools/m8_6 (2026-12-04): max|D_col| < 1e-6 max|D|
RULE_M94_INPLANE_FRAC = 1e-2    # tools/aerocase/coupling.py (2026-12-05): ||w|| / ||u|| < 1e-2
BLOCKS = ("w", "dw_dx", "dw_dy")


def out_of_plane_fraction(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """||w|| / ||(u, v, w)|| per mode over the interface points (R-M9.4 definition). u, v, w: (n_pts, n_modes)."""
    u, v, w = (np.asarray(a, float) for a in (u, v, w))
    tot = np.sqrt((u ** 2 + v ** 2 + w ** 2).sum(axis=0))
    return np.linalg.norm(w, axis=0) / np.maximum(tot, 1e-300)


def negligible_columns(D: np.ndarray) -> np.ndarray:
    """R-M8.6: max|D_col| < 1e-6 max|D| (boolean per column)."""
    s = np.abs(np.asarray(D)).max(axis=0)
    return s < RULE_M86_NEGLIGIBLE_REL * s.max()


def select_active(table_negligible, frac_run, frac_tab) -> dict:
    """Section 1: a mode is inactive only if R-M8.6 and R-M9.4 (on both sources) agree; any disagreement fails."""
    r1 = np.asarray(table_negligible, bool)
    r2r = np.asarray(frac_run, float) < RULE_M94_INPLANE_FRAC
    r2t = np.asarray(frac_tab, float) < RULE_M94_INPLANE_FRAC
    agree = (r1 == r2r) & (r1 == r2t)
    ok = bool(agree.all())
    return {"check": "E1-select", "ok": ok, "active": [int(i) for i in np.flatnonzero(~r1 & agree)],
            "inactive": [int(i) for i in np.flatnonzero(r1 & agree)], "rule_M8_6": r1.tolist(), "rule_M9_4_run": r2r.tolist(),
            "rule_M9_4_tab": r2t.tolist(), "frac_run": np.asarray(frac_run, float).tolist(),
            "frac_tab": np.asarray(frac_tab, float).tolist(),
            "reason": "" if ok else f"the two rules disagree for modes (0-based) {np.flatnonzero(~agree).tolist()}"}


def identify_active(phi_run: np.ndarray, phi_tab: np.ndarray, n_w: int, active, expected_signs=None,
                    tol: float = E1_TRANSFORM_TOL, kappa_max: float = A1_KAPPA_MAX) -> dict:
    """E1a (a1-a4) on the active columns. expected_signs: documented signs of ALL modes (indexed by mode position)."""
    a, b = np.asarray(phi_run, float), np.asarray(phi_tab, float)
    act = list(active)
    A, B = a[:, act], b[:, act]
    T = np.linalg.lstsq(B, A, rcond=None)[0]
    S = np.sign(np.diag(T))
    S[S == 0] = 1.0
    dev = float(np.abs(T - np.diag(S)).max())
    sc = np.abs(B).max(axis=0)
    sc[sc == 0] = 1.0
    kappa = float(np.linalg.cond(B / sc))
    blocks = {nm: _signs(A[k * n_w:(k + 1) * n_w], B[k * n_w:(k + 1) * n_w]) for k, nm in enumerate(BLOCKS)}
    same = all(np.array_equal(v, S) for v in blocks.values())
    exp_ok = True if expected_signs is None else bool(np.array_equal(np.asarray(expected_signs, float)[act], S))
    R = A - B @ T
    res_blocks = {nm: float(np.abs(R[k * n_w:(k + 1) * n_w]).max() / max(np.abs(B[k * n_w:(k + 1) * n_w]).max(), 1e-300))
                  for k, nm in enumerate(BLOCKS)}
    inact = [j for j in range(b.shape[1]) if j not in act]
    proj = {int(j): (b[:, j] @ A / max(b[:, j] @ b[:, j], 1e-300)).tolist() for j in inact}
    ok = bool(dev <= tol and kappa <= kappa_max and same and exp_ok)
    why = [] if ok else ([f"max|T_A - S_A| = {dev:.3e} > {tol:.0e}"] * (dev > tol) +
                         [f"kappa_A = {kappa:.3e} > {kappa_max:.0e}"] * (kappa > kappa_max) +
                         ["row blocks give different sign maps"] * (not same) + ["sign map differs from the documented one"] * (not exp_ok))
    return {"check": "E1a", "ok": ok, "active": act, "T_dev_max": dev, "tol": tol, "kappa_A": kappa, "kappa_max": kappa_max,
            "signs_active": S.astype(int).tolist(), "block_signs": {k: v.astype(int).tolist() for k, v in blocks.items()},
            "expected_signs_match": exp_ok,
            "diagnostics": {"singular_values_tab": np.linalg.svd(b, compute_uv=False).tolist(),
                            "singular_values_tab_colscaled": np.linalg.svd(b / np.maximum(np.abs(b).max(axis=0), 1e-300),
                                                                           compute_uv=False).tolist(),
                            "fit_residual_rel_per_block": res_blocks,
                            "a_posteriori_bound": kappa * float(np.linalg.norm(R) / np.linalg.norm(B)),
                            "projection_on_inactive_table_columns": proj},
            "reason": "; ".join(why)}


def inactive_structural(phi_run: np.ndarray, phi_tab: np.ndarray, n_w: int, m: int, active, expected_sign=None,
                        tol: float = E2_W_ROWS_TOL) -> dict:
    """E1b b2 / b3 / b3' for inactive mode position m: sign per block; residual per block on the mode's own scale
    (w <= 1e-9; slopes reported, attributed by E3) and in physical units relative to the active modes' block scale."""
    a, b = np.asarray(phi_run, float)[:, m], np.asarray(phi_tab, float)[:, m]
    bs = {nm: (np.sign(a[k * n_w:(k + 1) * n_w] @ b[k * n_w:(k + 1) * n_w]) or 1.0) for k, nm in enumerate(BLOCKS)}
    s = bs["w"]
    same = len(set(bs.values())) == 1
    exp_ok = True if expected_sign is None else bool(float(expected_sign) == s)
    own, absr = {}, {}
    act = list(active)
    for k, nm in enumerate(BLOCKS):
        r = np.abs(a[k * n_w:(k + 1) * n_w] - s * b[k * n_w:(k + 1) * n_w]).max()
        own[nm] = float(r / max(np.abs(b[k * n_w:(k + 1) * n_w]).max(), 1e-300))
        scale = np.abs(np.asarray(phi_tab, float)[k * n_w:(k + 1) * n_w][:, act]).max()
        absr[nm] = {"abs": float(r), "limit": float(tol * scale), "ok": bool(r <= tol * scale)}
    ok = bool(same and exp_ok and own["w"] <= tol and all(v["ok"] for v in absr.values()))
    return {"check": "E1b-structural", "ok": ok, "mode_pos": int(m), "sign": int(s), "block_signs": {k: int(v) for k, v in bs.items()},
            "expected_sign_match": exp_ok, "own_scale_rel": own, "w_tol": tol, "abs_vs_active_scale": absr,
            "magnitude_rel_to_active": {nm: float(np.abs(b[k * n_w:(k + 1) * n_w]).max() /
                                              np.abs(np.asarray(phi_tab, float)[k * n_w:(k + 1) * n_w][:, act]).max())
                                        for k, nm in enumerate(BLOCKS)},
            "reason": "" if ok else "inactive-mode sign / displacement / slope check failed"}


def inactive_normalwash(Hx, H, k: float, b_ref: float, phi_run, phi_tab, m: int, sign: float, xi, tol: float = E_PHYS_TOL) -> dict:
    """E1b b4: normalwash of inactive mode m on its own scale, and its contribution relative to the full normalwash."""
    Aop = -(np.asarray(Hx, float) + 1j * (float(k) / float(b_ref)) * np.asarray(H, float))
    Wr_all = Aop @ np.asarray(phi_run, float)
    Wr = Wr_all[:, m]
    Wt = Aop @ (float(sign) * np.asarray(phi_tab, float)[:, m])
    xi = np.asarray(xi, complex)
    own = _rel(Wt, Wr)
    contrib = float(abs(xi[m]) * np.abs(Wt - Wr).max() / np.abs(Wr_all @ xi).max())
    ok = bool(own <= tol and contrib <= tol)
    return {"check": "E1b-normalwash", "ok": ok, "own_scale_rel": own, "contribution_rel": contrib, "tol": tol,
            "magnitude_rel": float(abs(xi[m]) * np.abs(Wr).max() / np.abs(Wr_all @ xi).max()),
            "reason": "" if ok else f"normalwash of mode position {m}: own {own:.3e}, contribution {contrib:.3e} > {tol:.0e}"}


def inactive_aero(q_inf: float, area_nz, h_modes, D, X, phi_run, S_rev, m: int, xi, tol: float = E_PHYS_TOL) -> dict:
    """E1b b5 / b6 / b7: Delta c_p column m (own scale, contribution) and GAF row / column m (own scale, vs ||Q_X||)."""
    S = np.asarray(S_rev, float)
    DT = np.asarray(D, complex) * S[None, :]
    DX = np.asarray(X, complex) @ np.asarray(phi_run, float)
    xi = np.asarray(xi, complex)
    own = _rel(DT[:, m], DX[:, m])
    contrib = float(abs(xi[m]) * np.abs(DT[:, m] - DX[:, m]).max() / np.abs(DX @ xi).max())
    an, Hm = np.asarray(area_nz, float), np.asarray(h_modes, float)
    QT, QX = Hm.T @ (an[:, None] * DT), Hm.T @ (an[:, None] * DX)
    fro = float(np.linalg.norm(QX))
    row = float(np.linalg.norm(QT[m] - QX[m]) / max(np.linalg.norm(QX[m]), 1e-300))
    col = float(np.linalg.norm(QT[:, m] - QX[:, m]) / max(np.linalg.norm(QX[:, m]), 1e-300))
    absq = float(max(np.linalg.norm(QT[m] - QX[m]), np.linalg.norm(QT[:, m] - QX[:, m])) / fro)
    Wi = modal_work(q_inf, QX, xi)
    ok = bool(own <= tol and contrib <= tol and row <= tol and col <= tol and absq <= tol)
    return {"check": "E1b-aero", "ok": ok, "dcp_own_rel": own, "dcp_contribution_rel": contrib, "gaf_row_rel": row,
            "gaf_col_rel": col, "gaf_abs_rel": absq, "tol": tol,
            "magnitudes": {"dcp_col_rel_to_max": float(np.abs(DX[:, m]).max() / np.abs(DX).max()),
                           "gaf_row_rel": float(np.linalg.norm(QX[m]) / fro), "gaf_col_rel": float(np.linalg.norm(QX[:, m]) / fro),
                           "xi_rel": float(abs(xi[m]) / np.linalg.norm(xi)), "modal_work_J": float(Wi[m]),
                           "modal_work_rel_to_sum_abs": float(abs(Wi[m]) / np.abs(Wi).sum())},
            "reason": "" if ok else f"aerodynamic contribution of mode position {m} differs (own {own:.3e}, GAF row {row:.3e}, col {col:.3e})"}


def full_equivalence(q_inf: float, area_nz, h_modes, D, X, phi_run, S_rev, xi, active, inactive, Q_stored=None,
                     tol: float = E_PHYS_TOL, tol_stored: float = 1e-3) -> dict:
    """E1c c1-c3 over ALL modes with S_rev (no exclusion)."""
    S = np.asarray(S_rev, float)
    an, Hm = np.asarray(area_nz, float), np.asarray(h_modes, float)
    DT = np.asarray(D, complex) * S[None, :]
    DX = np.asarray(X, complex) @ np.asarray(phi_run, float)
    xi = np.asarray(xi, complex)
    n = DT.shape[1]
    c1_motion = _rel(DT @ xi, DX @ xi)
    c1_cols = [_rel(DT[:, i], DX[:, i]) for i in range(n)]
    QT, QX = Hm.T @ (an[:, None] * DT), Hm.T @ (an[:, None] * DX)
    c2_full = float(np.linalg.norm(QT - QX) / np.linalg.norm(QX))
    ia, ii = list(active), list(inactive)
    blk = {}
    if ii:
        for nm, (r, c) in {"Q_IA": (ii, ia), "Q_AI": (ia, ii), "Q_II": (ii, ii)}.items():
            x = QX[np.ix_(r, c)]
            blk[nm] = float(np.linalg.norm(QT[np.ix_(r, c)] - x) / max(np.linalg.norm(x), 1e-300))
    c2_stored = None if Q_stored is None else float(np.linalg.norm(QT - np.asarray(Q_stored)) / np.linalg.norm(np.asarray(Q_stored)))
    h = Hm @ xi
    WpT, WpX = panel_work(q_inf, an, h, DT @ xi), panel_work(q_inf, an, h, DX @ xi)
    sabs = float(np.abs(WpX).sum())
    c3_panel = _rel(WpT, WpX)
    c3_gen = abs(generalised_work(q_inf, QT, xi) - generalised_work(q_inf, QX, xi)) / sabs
    WiT, WiX = modal_work(q_inf, QT, xi), modal_work(q_inf, QX, xi)
    c3_modal = (np.abs(WiT - WiX) / sabs).tolist()
    ok = bool(c1_motion <= tol and max(c1_cols) <= tol and c2_full <= tol and all(v <= tol for v in blk.values())
              and (c2_stored is None or c2_stored <= tol_stored) and c3_panel <= tol and c3_gen <= tol and max(c3_modal) <= tol)
    return {"check": "E1c", "ok": ok, "c1_dcp_motion_rel": c1_motion, "c1_dcp_columns_rel": c1_cols, "c2_gaf_full_rel": c2_full,
            "c2_coupling_blocks_rel": blk, "c2_vs_stored_gaf_rel": c2_stored, "c2_stored_tol": tol_stored,
            "c3_panel_work_rel": c3_panel, "c3_generalised_work_rel": c3_gen, "c3_modal_work_rel": c3_modal, "tol": tol,
            "W_T_J": generalised_work(q_inf, QT, xi), "W_X_J": generalised_work(q_inf, QX, xi),
            "sum_Wp_T_J": float(WpT.sum()), "sum_abs_Wp_T_J": float(np.abs(WpT).sum()),
            "reason": "" if ok else "full physical equivalence (Delta c_p / GAF / work) failed"}


__all__ = ["A1_KAPPA_MAX", "A1_FREQ_TOL", "RULE_M86_NEGLIGIBLE_REL", "RULE_M94_INPLANE_FRAC", "out_of_plane_fraction",
           "negligible_columns", "select_active", "identify_active", "inactive_structural", "inactive_normalwash",
           "inactive_aero", "full_equivalence"]
