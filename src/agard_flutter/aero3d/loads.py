"""Downwash from surface motion, pressure-to-load recovery, GAF-ready interface (formulation §3.4-3.5).

Motion of the lifting surface (positive along the panel normal +n; for a horizontal wing +z):
    w_s(x, y, t) = Re{ h(x, y) e^{i omega t} }.
Linearised flow tangency at the 3/4-chord point j (relative normal velocity zero):
    w_ind / V = dh/dx + i (omega / V) h = theta_j + i (k / b_ref) h_j
and the DOWNWASH used with Q_jj (aic.py convention) is its negative:
    w_j = -( theta_j + i (k / b_ref) h_j )                                     (formulation Eq. 3.2, corrected)
with theta_j = dh/dx at j (streamwise surface slope, dimensionless) and h_j the normal
displacement at j [m]. A nose-up rigid pitch alpha about x_p has h = -(x - x_p) alpha, theta = -alpha,
so w_j = +alpha (positive downwash) and the resulting lift is positive (test V3-T4).

Loads (formulation Eq. 3.4): panel normal force F_j = q_inf A_j Delta c_p,j  (+n), applied at the
1/4-chord point l of the panel (where the doublet / bound vortex lies). Moments about a reference
point x_ref are M = sum (r_l - x_ref) x F.

Interface for the later GAF stage (M5): ``PanelMotion`` carries h_j and theta_j for one or several
motion shapes (columns); ``solve_motion`` returns Delta c_p,j (complex, per shape) and the
dimensionless panel force A_j Delta c_p,j n_j (force / q_inf) at the l points. The generalized
force for virtual displacement field psi is then  q_inf * sum_j psi(l_j) . n_j A_j Delta c_p,j
(to be combined with the spline transpose in M5).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .aic import AICResult
from .mesh import AeroMesh


@dataclass(frozen=True)
class PanelMotion:
    """Normal displacement h_j [m] and streamwise slope theta_j = dh/dx [-] at the 3/4-chord points.
    Arrays of shape (n,) or (n, n_shapes)."""

    h: NDArray
    theta: NDArray


def downwash(motion: PanelMotion, k_red: float, b_ref: float) -> NDArray[np.complex128]:
    """w_j = -(theta_j + i k/b_ref h_j)  (dimensionless; see module doc)."""
    return -(np.asarray(motion.theta, dtype=complex) + 1j * (k_red / b_ref) * np.asarray(motion.h, dtype=complex))


def rigid_motion(mesh: AeroMesh, plunge: complex = 0.0, pitch: complex = 0.0, x_axis: float = 0.0,
                 points: NDArray | None = None) -> PanelMotion:
    """Rigid plunge (h, +z, m) and nose-up pitch (rad) about the spanwise line x = x_axis, for a
    horizontal surface: h(x) = plunge - (x - x_axis) pitch, theta = -pitch."""
    P = mesh.point_j if points is None else points
    h = plunge - (P[:, 0] - x_axis) * pitch
    return PanelMotion(h=np.asarray(h, dtype=complex), theta=-pitch * np.ones(mesh.n, dtype=complex))


def solve_motion(aic: AICResult, motion: PanelMotion, mesh: AeroMesh) -> dict:
    """Delta c_p and dimensionless panel forces (F/q_inf, m^2) for the given motion shapes."""
    w = downwash(motion, aic.k_red, aic.b_ref)
    dcp = aic.pressures(w)
    Fn = mesh.area[:, None] * (dcp if dcp.ndim == 2 else dcp[:, None])
    return {"w": w, "dcp": dcp, "force_over_q": Fn[..., None] * mesh.normal[:, None, :]}


def integrated(mesh: AeroMesh, dcp: NDArray, s_ref: float, c_ref: float, x_ref: float = 0.0,
               factor: float = 1.0) -> dict:
    """Lift (+z), pitching moment (nose-up, about the spanwise axis x = x_ref) and rolling moment
    coefficients from Delta c_p (one shape). ``factor`` = 2 for a symmetric half model when the
    coefficients refer to the full wing area 2 s_ref (pass s_ref of the half wing and factor 2)."""
    Fz = mesh.area * dcp * mesh.normal[:, 2]
    xl = mesh.point_l[:, 0]
    CL = factor * Fz.sum() / (factor * s_ref)
    Cm = factor * np.sum(-(xl - x_ref) * Fz) / (factor * s_ref * c_ref)
    return {"CL": CL, "Cm": Cm, "Fz_over_q": Fz}


def strip_loads(mesh: AeroMesh, dcp: NDArray, x_axis_of_strip=None) -> dict:
    """Per-strip lift per unit span L'/q [m] and moment per span about x_axis (nose-up) [m^2]."""
    strips = np.unique(mesh.strip)
    width = mesh.span_width
    out_L, out_M, y = [], [], []
    for s in strips:
        sel = mesh.strip == s
        w = width[sel][0]
        Fz = mesh.area[sel] * dcp[sel] * mesh.normal[sel, 2]
        out_L.append(Fz.sum() / w)
        xa = 0.0 if x_axis_of_strip is None else x_axis_of_strip(s)
        out_M.append(np.sum(-(mesh.point_l[sel, 0] - xa) * Fz) / w)
        y.append(mesh.point_l[sel, 1].mean())
    return {"y": np.array(y), "L_over_q": np.array(out_L), "M_over_q": np.array(out_M), "strips": strips}
