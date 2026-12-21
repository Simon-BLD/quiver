"""Coupling operators H between structural joints and aerodynamic panels (formulation §3.8).

For one aerodynamic mesh and one interpolation method (IPS or grid spline):
    h_j     = H_j  w_s      normal displacement at the 3/4-chord collocation points  [m/m]
    theta_j = H_xj w_s      streamwise slope dh/dx at the 3/4-chord points           [1/m]
    h_l     = H_l  w_s      normal displacement at the 1/4-chord load points          [m/m]
and, for loads, the VIRTUAL-WORK-CONSISTENT transpose of the SAME displacement map at the load
points:
    F_s = H_l^T F_l         (structural joint forces from panel forces at the l points)
so that  delta w_s^T F_s = (H_l delta w_s)^T F_l  identically (no separately fitted load spline).
The slope is the analytic x-derivative of the same interpolant (not a finite difference).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..aero3d.loads import PanelMotion
from ..aero3d.mesh import AeroMesh


@dataclass(frozen=True)
class CouplingOperators:
    H_j: NDArray[np.float64]
    H_xj: NDArray[np.float64]
    H_l: NDArray[np.float64]
    method: str
    mesh_label: str
    spline_condition: float

    @property
    def extended(self) -> bool:
        """True if the operators act on [w; dw/dx; dw/dy] (slope-augmented IPS)."""
        return self.method.startswith("ips_rot")

    def structural_vector(self, modal_set) -> NDArray:
        """Mode shapes in the structural DOF set expected by the operators."""
        if self.extended:
            return np.vstack([modal_set.w, modal_set.dwdx, modal_set.dwdy])
        return modal_set.w

    def motion(self, w_s: NDArray) -> PanelMotion:
        """Panel motion (h, theta) at the j points for structural deflections w_s (n_s,) or (n_s, n_modes)."""
        return PanelMotion(h=self.H_j @ w_s, theta=self.H_xj @ w_s)

    def structural_forces(self, F_l: NDArray) -> NDArray:
        """Joint forces F_s = H_l^T F_l (virtual-work consistent)."""
        return self.H_l.T @ F_l


def edge_augmentation(x_s: NDArray, y_s: NDArray, constrained: NDArray, planform: dict, delta_frac: float = 0.25):
    """Virtual points for the slope-augmented IPS ('ips_rot').

    For every non-constrained joint on a free edge, a virtual point is placed just outside the edge
    and its deflection is the first-order Taylor extrapolation with the FE rotation data:
        leading edge  (f = 0): (x - d, y),  w - d dw/dx       trailing edge (f = 1): (x + d, y), w + d dw/dx
        tip (eta = 1):         (x, y + e),  w + e dw/dy
    with d = delta_frac * 0.1 c(eta) and e = delta_frac * 0.1 s (0.1 = joint spacing fraction).
    Returns the points (n_v, 2) and the extended data map R (n_s + n_v, 3 n_s) acting on the
    extended structural vector [w; dw/dx; dw/dy]. Exact for linear fields."""
    n = len(x_s)
    s, cr, ct, xt = planform["semispan_m"], planform["root_chord_m"], planform["tip_chord_m"], planform["tip_le_x_m"]
    eta = y_s / s
    c = cr + eta * (ct - cr)
    f = (x_s - eta * xt) / c
    pts, rows = [], []
    for i in range(n):
        if constrained[i]:
            continue
        d = delta_frac * 0.1 * c[i]
        for on, sgn in ((f[i] < 1e-4, -1.0), (f[i] > 1 - 1e-4, 1.0)):
            if on:
                pts.append((x_s[i] + sgn * d, y_s[i]))
                r = np.zeros(3 * n)
                r[i], r[n + i] = 1.0, sgn * d
                rows.append(r)
        if eta[i] > 1 - 1e-9:
            e = delta_frac * 0.1 * s
            pts.append((x_s[i], y_s[i] + e))
            r = np.zeros(3 * n)
            r[i], r[2 * n + i] = 1.0, e
            rows.append(r)
    R = np.vstack([np.hstack([np.eye(n), np.zeros((n, 2 * n))]), np.array(rows)])
    return np.array(pts), R


def build_operators(mesh: AeroMesh, x_s: NDArray, y_s: NDArray, method: str = "ips", planform: dict | None = None,
                    exclude: NDArray | None = None, constrained: NDArray | None = None,
                    delta_frac: float = 0.25) -> CouplingOperators:
    """Operators for structural points (x_s, y_s) [m].

    method:
      'ips'     plain IPS on the joint deflections w (operator acts on w, n_s columns);
      'ips_rot' slope-augmented IPS (M5 BASELINE): IPS through the joints plus edge virtual points
                carrying the FE rotations (see edge_augmentation); acts on the EXTENDED structural
                vector [w; dw/dx; dw/dy] (3 n_s columns). Needs ``planform`` and ``constrained``;
      'grid'    two-stage cubic on the structured joint grid (acts on w). Needs ``planform``.
    exclude: optional boolean mask of joints NOT used as spline points (columns zero) -- root-BC
    sensitivity ('ips' only)."""
    if method == "ips_rot":
        from .ips import InfinitePlateSpline
        pv, R = edge_augmentation(x_s, y_s, constrained, planform, delta_frac)
        P = np.vstack([np.column_stack([x_s, y_s]), pv])
        sp = InfinitePlateSpline(P)
        return CouplingOperators(H_j=sp.operator(mesh.point_j) @ R, H_xj=sp.operator_dx(mesh.point_j) @ R,
                                 H_l=sp.operator(mesh.point_l) @ R, method=f"ips_rot(delta={delta_frac})",
                                 mesh_label=mesh.label, spline_condition=sp.condition_number)
    xs = np.column_stack([x_s, y_s])
    use = np.ones(len(x_s), bool) if exclude is None else ~np.asarray(exclude, bool)
    n = len(x_s)
    if method == "ips":
        from .ips import InfinitePlateSpline
        sp = InfinitePlateSpline(xs[use])
        ops, cond = (sp.operator, sp.operator_dx), sp.condition_number
    elif method == "grid":
        from .grid_spline import GridSpline
        if exclude is not None:
            raise ValueError("grid spline needs the complete joint grid")
        sp = GridSpline(x_s, y_s, planform)
        ops, cond = (sp.operator, sp.operator_dx), float("nan")
    else:
        raise ValueError(f"unknown interpolation {method!r}")

    def full(A):
        out = np.zeros((A.shape[0], n))
        out[:, use] = A
        return out
    return CouplingOperators(H_j=full(ops[0](mesh.point_j)), H_xj=full(ops[1](mesh.point_j)),
                             H_l=full(ops[0](mesh.point_l)), method=method + ("" if exclude is None else " (excl.)"),
                             mesh_label=mesh.label, spline_condition=cond)
