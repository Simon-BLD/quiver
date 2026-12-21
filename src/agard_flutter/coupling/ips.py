"""Infinite plate spline (Harder & Desmarais 1972) -- structural-to-aerodynamic interpolation.

Out-of-plane displacement interpolated through n structural points (x_i, y_i) with values w_i:

    w(x, y) = a0 + a1 x + a2 y + sum_i F_i r_i^2 ln r_i^2,   r_i^2 = (x - x_i)^2 + (y - y_i)^2,
    sum F_i = sum F_i x_i = sum F_i y_i = 0,   w(x_j, y_j) = w_j  (interpolation)

(the deflection of an infinite plate loaded by point forces F_i plus a rigid-body plane).
Properties used in verification:
* exact reproduction of every linear field a0 + a1 x + a2 y (rigid translation, pitch, roll);
* slopes are obtained by ANALYTIC differentiation: d/dx [r^2 ln r^2] = 2 (x - x_i)(ln r^2 + 1);
* the kernel's coordinate scaling only adds a polynomial term (invariance); coordinates are
  shifted/scaled by the point-cloud centre and size for conditioning (reported).
The interpolation is linear in the data: w(P) = G(P) w_s, with operator G built once.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _phi(r2: NDArray) -> NDArray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(r2 > 0, r2 * np.log(r2), 0.0)


def _dphi_dx(dx: NDArray, r2: NDArray) -> NDArray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(r2 > 0, 2.0 * dx * (np.log(r2) + 1.0), 0.0)


class InfinitePlateSpline:
    """IPS through structural points ``xs`` (n, 2) [m]."""

    def __init__(self, xs: NDArray, scale: bool = True):
        xs = np.asarray(xs, dtype=float)
        self.n = xs.shape[0]
        self.center = xs.mean(axis=0) if scale else np.zeros(2)
        self.L = float(np.max(np.ptp(xs, axis=0))) if scale else 1.0
        self.xs = (xs - self.center) / self.L
        dx = self.xs[:, None, 0] - self.xs[None, :, 0]
        dy = self.xs[:, None, 1] - self.xs[None, :, 1]
        K = _phi(dx * dx + dy * dy)
        P = np.column_stack([np.ones(self.n), self.xs])
        self.A = np.block([[K, P], [P.T, np.zeros((3, 3))]])
        self.condition_number = float(np.linalg.cond(self.A))
        # inverse of the saddle-point system (n+3 small): coefficients = Ainv[:, :n] @ w_s
        self._Ainv_w = np.linalg.solve(self.A, np.vstack([np.eye(self.n), np.zeros((3, self.n))]))

    def _basis(self, P: NDArray):
        p = (np.asarray(P, dtype=float)[:, :2] - self.center) / self.L
        dx = p[:, None, 0] - self.xs[None, :, 0]
        dy = p[:, None, 1] - self.xs[None, :, 1]
        r2 = dx * dx + dy * dy
        return p, dx, dy, r2

    def operator(self, P: NDArray) -> NDArray[np.float64]:
        """G (m x n): w(P) = G w_s."""
        p, dx, dy, r2 = self._basis(P)
        B = np.hstack([_phi(r2), np.ones((p.shape[0], 1)), p])
        return B @ self._Ainv_w

    def operator_dx(self, P: NDArray) -> NDArray[np.float64]:
        """G_x (m x n): dw/dx(P) = G_x w_s  [1/m]."""
        p, dx, dy, r2 = self._basis(P)
        B = np.hstack([_dphi_dx(dx, r2), np.zeros((p.shape[0], 1)), np.ones((p.shape[0], 1)), np.zeros((p.shape[0], 1))])
        return B @ self._Ainv_w / self.L

    def operator_dy(self, P: NDArray) -> NDArray[np.float64]:
        """G_y (m x n): dw/dy(P) = G_y w_s  [1/m]."""
        p, dx, dy, r2 = self._basis(P)
        B = np.hstack([_dphi_dx(dy, r2), np.zeros((p.shape[0], 2)), np.ones((p.shape[0], 1))])
        return B @ self._Ainv_w / self.L
