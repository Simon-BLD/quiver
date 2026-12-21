"""Two-stage cubic interpolation on the structured TM-100492 joint grid (ALTERNATIVE to the IPS).

The 121 joints form 11 span stations x 11 chordwise points (row-wise chord fractions f, the 6th
point of each row at f = 0.49-0.53). For a target point (x, y):
  1. eta = y / s, f = (x - x_le(eta)) / c(eta) (trapezoidal planform; joints satisfy this to 6e-6);
  2. on each station i: not-a-knot cubic spline in f through its 11 values, evaluated at f;
  3. across stations: not-a-knot cubic spline in eta through the 11 station values, at eta.
Because both stages are linear, the operator factorises into cardinal-basis weights:
    G[p, (i, j)] = W_eta[p, i] * W_f,i[p, j],
with W_eta the cardinal cubic splines in eta and W_f,i those in f on station i.
dw/dx at fixed y = (dw/df) / c(eta). Exact for fields cubic in f and cubic in eta separately
(rigid translation, pitch about any line, roll, (y/s)^2 bending). A different mathematical
construction from the IPS, used to quantify interpolation sensitivity.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline


class GridSpline:
    def __init__(self, x: NDArray, y: NDArray, planform: dict):
        self.s, self.cr, self.ct, self.xt = (planform["semispan_m"], planform["root_chord_m"],
                                             planform["tip_chord_m"], planform["tip_le_x_m"])
        stations = np.unique(np.round(y, 9))
        self.eta_st = stations / self.s
        self.rows, self.f_rows = [], []
        for st in stations:
            idx = np.where(np.isclose(y, st))[0]
            idx = idx[np.argsort(x[idx])]
            self.rows.append(idx)
            self.f_rows.append(self._fc(x[idx], y[idx])[0])
        self.n = len(x)
        self._eta_basis = CubicSpline(self.eta_st, np.eye(len(stations)), bc_type="not-a-knot")
        self._f_basis = [CubicSpline(f, np.eye(len(f)), bc_type="not-a-knot") for f in self.f_rows]

    def _fc(self, x, y):
        eta = y / self.s
        c = self.cr + eta * (self.ct - self.cr)
        return (x - eta * self.xt) / c, c

    def _op(self, P: NDArray, nu: int) -> NDArray[np.float64]:
        P = np.asarray(P, dtype=float)
        f_t, c_t = self._fc(P[:, 0], P[:, 1])
        We = self._eta_basis(P[:, 1] / self.s)                       # (m, n_st)
        G = np.zeros((P.shape[0], self.n))
        for i, (idx, fb) in enumerate(zip(self.rows, self._f_basis)):
            G[:, idx] += We[:, i:i + 1] * fb(f_t, nu)                  # (m, 11)
        if nu == 1:
            G /= c_t[:, None]
        return G

    def operator(self, P: NDArray) -> NDArray[np.float64]:
        """G (m x n): w(P) = G w_s."""
        return self._op(P, 0)

    def operator_dx(self, P: NDArray) -> NDArray[np.float64]:
        """G_x (m x n): dw/dx(P) at fixed y = G_x w_s  [1/m]."""
        return self._op(P, 1)
