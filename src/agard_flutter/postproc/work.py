"""P4 aerodynamic work per cycle (pre-registration section 2, P4; gates G4 / G5; oracles O4.x).

For harmonic motion h = Re(H e^{i omega t}) and force f = Re(F e^{i omega t}) the work done BY THE AIR ON THE STRUCTURE
per cycle is W = closed-integral f dh = pi Im(conj(H) F) [J]; W > 0 feeds energy into the structure (destabilising).

  panel work         W_p = pi q_inf A_p n_z,p Im(conj(h_p) Delta c_p,p)        [Pa m^2 m = J]
  generalised work   W   = pi q_inf Im(xi^H Q xi)                               [Pa m m^2 = J]
  modal contribution W_i = pi q_inf Im(conj(xi_i) (Q xi)_i),  sum_i W_i = W
  table GAF          Q_D = (H_l Phi_s)^T diag(A n_z) D S                        [m]

h_p = (H_l Phi_s xi)_p are the load-point displacements [m] (the operator through which loads return, CLAUDE.md
section 5), A_p the panel area [m^2], n_z,p the z-component of the panel normal, q_inf [Pa], xi [m].

Exact p-k energy identity (formulation Eq. 4.1 with M = I, p = omega (gamma + i), g = 2 gamma, multiplied by xi^H,
imaginary part):
    q_inf Im(xi^H Q xi) = omega^2 g ||xi||^2 + omega xi^H B xi - (q_inf g / 2) Im(xi^H Q^I xi)
At g = 0 and B = 0 this is the energy balance Im(xi^H Q xi) = 0. Away from g = 0, W is the work of harmonic motion at
the root's k (p-k approximation; physical only near g = 0, OI-27).
"""
from __future__ import annotations

import numpy as np

G4_GAF_TOL_REL = 1e-3          # ||Q_D - Q_run(k_f)||_F / ||Q_run(k_f)||_F
G5_BALANCE_TOL = 1e-3          # |sum W_p| / sum |W_p| at the critical point


def panel_work(q_inf: float, area_nz: np.ndarray, h_load: np.ndarray, dcp: np.ndarray) -> np.ndarray:
    """W_p = pi q_inf A_p n_z,p Im(conj(h_p) Delta c_p,p) [J] (per m^2 of peak displacement when xi is N1-normalised).

    area_nz: (n_panels,) A_p n_z,p [m^2]; h_load: (n_panels,) complex load-point displacement [m]; dcp: (n_panels,) complex."""
    return np.pi * float(q_inf) * np.asarray(area_nz, float) * np.imag(np.conj(np.asarray(h_load, complex)) * np.asarray(dcp, complex))


def table_gaf(h_modes: np.ndarray, area_nz: np.ndarray, D: np.ndarray, signs) -> np.ndarray:
    """Q_D = (H_l Phi_s)^T diag(A n_z) D S [m] in the result's modal basis.

    h_modes: (n_panels, n_modes) load-point displacement per unit modal coordinate (result basis, dimensionless);
    D: (n_panels, n_modes) table [1/m] (table basis); signs: S with Phi_run = Phi_table S."""
    H = np.asarray(h_modes, float)
    return H.T @ (np.asarray(area_nz, float)[:, None] * (np.asarray(D, complex) * np.asarray(signs, float)[None, :]))


def generalised_work(q_inf: float, Q: np.ndarray, xi: np.ndarray) -> float:
    """W = pi q_inf Im(xi^H Q xi) [J]. Q: (n, n) [m]; xi: (n,) [m]."""
    xi = np.asarray(xi, complex)
    return float(np.pi * float(q_inf) * np.imag(np.conj(xi) @ (np.asarray(Q, complex) @ xi)))


def modal_work(q_inf: float, Q: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """W_i = pi q_inf Im(conj(xi_i) (Q xi)_i) [J]; sum_i W_i = generalised_work."""
    xi = np.asarray(xi, complex)
    return np.pi * float(q_inf) * np.imag(np.conj(xi) * (np.asarray(Q, complex) @ xi))


def pk_energy_identity(p: complex, xi: np.ndarray, q_inf: float, Q: np.ndarray, B: np.ndarray | None = None) -> dict:
    """Residual of the exact p-k energy identity (module docstring) at one p-k point.

    p = omega (gamma + i) [1/s] (oscillatory: Im p > 0); xi [m]; Q = Q(M, k) at the point's k [m]; B modal damping [kg/s]
    (None = 0). Returns lhs = q Im(xi^H Q xi), rhs, residual = lhs - rhs, and scale = q ||Q||_2 ||xi||^2 (all N m = J/pi)."""
    xi = np.asarray(xi, complex)
    Q = np.asarray(Q, complex)
    omega = float(np.imag(p))
    if not omega > 0:
        raise ValueError("energy identity needs an oscillatory root (Im p > 0)")
    g = 2.0 * float(np.real(p)) / omega
    n2 = float(np.vdot(xi, xi).real)
    lhs = float(q_inf) * float(np.imag(np.conj(xi) @ (Q @ xi)))
    b = 0.0 if B is None else float(np.real(np.conj(xi) @ (np.asarray(B, float) @ xi)))
    qi = float(np.imag(np.conj(xi) @ (Q.imag @ xi)))
    rhs = omega ** 2 * g * n2 + omega * b - 0.5 * float(q_inf) * g * qi
    return {"lhs": lhs, "rhs": rhs, "residual": lhs - rhs, "g": g, "omega": omega,
            "scale": float(q_inf) * float(np.linalg.norm(Q, 2)) * n2}


def gaf_consistency(Q_D: np.ndarray, Q_run: np.ndarray, keep=None, tol_rel: float = G4_GAF_TOL_REL) -> dict:
    """Gate G4: ||Q_D - Q_run||_F / ||Q_run||_F over the kept modes (indices; None = all)."""
    A, B = np.asarray(Q_D, complex), np.asarray(Q_run, complex)
    if keep is not None:
        ix = np.ix_(list(keep), list(keep))
        A, B = A[ix], B[ix]
    r = float(np.linalg.norm(A - B) / np.linalg.norm(B))
    return {"gate": "G4", "ok": bool(r <= tol_rel), "rel_frobenius": r, "tol_rel": tol_rel,
            "reason": "" if r <= tol_rel else f"table GAF differs from the result's GAF by {r:.3e} > {tol_rel:.0e}"}


def energy_balance(W_p: np.ndarray, tol: float = G5_BALANCE_TOL) -> dict:
    """Gate G5: |sum W_p| <= tol * sum |W_p| (energy balance at a neutral-stability point with B = 0)."""
    W = np.asarray(W_p, float)
    tot, ab = float(W.sum()), float(np.abs(W).sum())
    r = abs(tot) / ab if ab > 0 else float("inf")
    return {"gate": "G5", "ok": bool(r <= tol), "sum_W": tot, "sum_abs_W": ab, "ratio": r, "tol": tol,
            "reason": "" if r <= tol else f"|sum W_p| / sum |W_p| = {r:.3e} > {tol:.0e}"}
