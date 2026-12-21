"""Work-conserving load transfer (M9.4; docs/coupling_generic.md §4; preregistration §3.3, L1-L4, R3).

DLM idealisation (formulation §3.5): the force of panel p, F_p = q A_p Delta c_p n_p (+z for the planar scope), acts on
the 1/4-chord doublet line; its resultant point is the line midpoint point_l. The downwash is imposed at the 3/4-chord
collocation point point_j. The two points are DIFFERENT: loads are therefore returned through the displacement map
evaluated AT THE LOAD POINTS,

    F_s = H(P_load)^T  f_load,      f_load = weight * Delta c_p[panel]       (per q_inf, m^2)

so that  delta u_s^T F_s = (H(P_load) delta u_s)^T f_load  (virtual work) for ANY delta u_s. The transpose of the
3/4-chord map H_j^T would put the force at the collocation point (lever-arm error (x_j - x_l) F_p = c_p/2 F_p per
panel) and is never used (negative control L3).

Load models (all work-conjugate by construction; they differ in the assumed force distribution):
  quarter_chord_point  (BASELINE = M5): one point per panel at point_l, weight A_p n_z
  quarter_chord_line   3-point Gauss-Legendre along P1-P3 (same chordwise lever arm, spanwise distributed);
                       weights (5, 8, 5)/18 A_p n_z
  panel_area           2 x 2 Gauss over the bilinear panel (uniform Delta c_p over the panel; resultant at the
                       centroid, NOT at 1/4 chord): DIAGNOSTIC only (lever-arm sensitivity), inconsistent with the DLM
Resultants (planar, +z forces): F_z = sum f, M_x = sum (y - y0) f, M_y = -sum (x - x0) f  (right-hand rule about
+x, +y through (x0, y0)); structurally they are the work of F_s on the rigid generalised vectors of the spline.
"""
from __future__ import annotations

import numpy as np

MODELS = ("quarter_chord_point", "quarter_chord_line", "panel_area")
_G3 = (0.5 - 0.5 * np.sqrt(3 / 5), 0.5, 0.5 + 0.5 * np.sqrt(3 / 5))
_W3 = (5 / 18, 8 / 18, 5 / 18)
_G2 = (0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3))


def load_points(am, model: str = "quarter_chord_point"):
    """(P (n_lp, 3), panel index (n_lp,), weight (n_lp,) [m^2]) for an AeroMesh-like object (corners, P1, P3, point_l,
    area, normal)."""
    n = len(am.area)
    nz = am.normal[:, 2]
    if model == "quarter_chord_point":
        return np.asarray(am.point_l, float), np.arange(n), am.area * nz
    if model == "quarter_chord_line":
        P = np.concatenate([am.P1 + t * (am.P3 - am.P1) for t in _G3])
        idx = np.tile(np.arange(n), 3)
        w = np.concatenate([wt * am.area * nz for wt in _W3])
        return P, idx, w
    if model == "panel_area":
        c = am.corners
        P, idx, w = [], [], []
        for xi in _G2:
            for eta in _G2:
                X = (1 - xi) * (1 - eta) * c[:, 0] + xi * (1 - eta) * c[:, 1] + xi * eta * c[:, 2] + (1 - xi) * eta * c[:, 3]
                dxi = (1 - eta) * (c[:, 1] - c[:, 0]) + eta * (c[:, 2] - c[:, 3])
                deta = (1 - xi) * (c[:, 3] - c[:, 0]) + xi * (c[:, 2] - c[:, 1])
                J = np.linalg.norm(np.cross(dxi, deta), axis=1)
                P.append(X)
                idx.append(np.arange(n))
                w.append(0.25 * J * nz)
        return np.concatenate(P), np.concatenate(idx), np.concatenate(w)
    raise ValueError(f"unknown load model {model!r} ({MODELS})")


def pressure_field_forces(am, pfun, order: int = 3):
    """Point forces of a KNOWN pressure field Delta c_p(x, y) (callable), integrated over each bilinear panel with an
    order x order Gauss-Legendre rule (order 3: exact for the force AND first moments of quadratic fields on trapezoidal
    panels, integrand degree <= 4 per parameter). Returns (P, panel index, f) for F_s = H(P)^T f (L4)."""
    g, gw = np.polynomial.legendre.leggauss(order)
    g, gw = 0.5 * (g + 1), 0.5 * gw
    c = am.corners
    n = len(am.area)
    P, idx, f = [], [], []
    for xi, wx in zip(g, gw):
        for eta, we in zip(g, gw):
            X = (1 - xi) * (1 - eta) * c[:, 0] + xi * (1 - eta) * c[:, 1] + xi * eta * c[:, 2] + (1 - xi) * eta * c[:, 3]
            dxi = (1 - eta) * (c[:, 1] - c[:, 0]) + eta * (c[:, 2] - c[:, 3])
            deta = (1 - xi) * (c[:, 3] - c[:, 0]) + xi * (c[:, 2] - c[:, 1])
            J = np.linalg.norm(np.cross(dxi, deta), axis=1)
            P.append(X)
            idx.append(np.arange(n))
            f.append(wx * we * J * am.normal[:, 2] * pfun(X[:, 0], X[:, 1]))
    return np.concatenate(P), np.concatenate(idx), np.concatenate(f)


def point_forces(dcp: np.ndarray, idx: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """f_load (n_lp, m) per q_inf from panel Delta c_p (n_panels, m)."""
    d = np.asarray(dcp)
    return weight[:, None] * d[idx] if d.ndim == 2 else weight * d[idx]


def resultants(P: np.ndarray, f: np.ndarray, x0: float = 0.0, y0: float = 0.0) -> np.ndarray:
    """(F_z, M_x, M_y) of +z point forces f (n,) or (n, m) at points P."""
    f2 = f if f.ndim == 2 else f[:, None]
    out = np.array([f2.sum(0), ((P[:, 1] - y0)[:, None] * f2).sum(0), (-(P[:, 0] - x0)[:, None] * f2).sum(0)])
    return out if f.ndim == 2 else out[:, 0]


def structural_resultants(spline, F_s: np.ndarray, x0: float = 0.0, y0: float = 0.0) -> np.ndarray:
    """(F_z, M_x, M_y) as the work of the generalised structural forces F_s on the rigid vectors (L2)."""
    rv = spline.rigid_vectors(x0, y0)
    return np.array([rv["Tz"] @ F_s, rv["Rx"] @ F_s, rv["Ry"] @ F_s])


def virtual_work_error(H_load: np.ndarray, f: np.ndarray, du_s: np.ndarray) -> float:
    """|du_s^T (H^T f) - (H du_s)^T f| / (|du_s| |H^T f|) (L1)."""
    F_s = H_load.T @ f
    a = du_s @ F_s
    b = (H_load @ du_s) @ f
    return float(abs(a - b) / max(np.linalg.norm(du_s) * np.linalg.norm(F_s), 1e-300))
