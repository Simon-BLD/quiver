"""Theodorsen aerodynamics of the 3-DOF typical section (plunge h, pitch alpha, aileron beta).

Source: NACA 496 Eqs. (XVIII), (XIX), (XX) (pp. 8-9), constants T1-T14 (p. 5), verified on the
page images (TP-2015-218765 App. A). NACA 741 uses the same equations (TP-20230010473 App. B).

DOF order q = [h, alpha, beta] (Theodorsen convention: h positive DOWN, alpha nose-up, beta
aileron rotation about the hinge c, positive in the sense of NACA 741 Fig. 41). Generalized
forces f = [P, M_alpha, M_beta] (P in +h direction, moments in +alpha / +beta direction).

The loads are written in SPLIT form, which serves both the frequency domain and the time domain:

    f = A q_dd + B(V) q_d + K(V) q  +  d(V) * C * w,      w = w0(V) . q + w1 . q_d

* A    : non-circulatory acceleration coefficients (apparent mass)            [[kg/m, kg, kg], ...]
* B(V) : non-circulatory velocity coefficients, proportional to V
* K(V) : non-circulatory displacement coefficients, proportional to V^2 (aileron only)
* w    : 3/4-chord downwash [m/s]  w = V alpha + h_d + b(1/2 - a) alpha_d + T10 V beta/pi + b T11 beta_d/(2 pi)
* d(V) : circulatory force distribution  [-2 pi rho V b, 2 pi rho V b^2 (a + 1/2), -rho V b^2 T12]
* C    : Theodorsen operator: C(k) in the frequency domain, a rational approximation in time.

Harmonic form (e^{i omega t}, omega = k V / b): f = q_inf Q(k) q with
    Q(k) = [-omega^2 A + i omega B + K + C(k) d (w0 + i omega w1)^T] / q_inf,   q_inf = rho V^2 / 2,
which depends on k only. Units of Q: rows/columns (m, rad, rad) as in aero_2d.
For the (h, alpha) subset this reproduces aero_2d.theodorsen_q_matrix exactly (tested).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .t_functions import t_constants
from .theodorsen import theodorsen_C


@dataclass(frozen=True)
class Theodorsen3DOF:
    """Theodorsen aerodynamic operator for semichord b [m], EA a and hinge c [semichords], density rho."""

    b: float
    a: float
    c: float
    rho: float

    @property
    def T(self) -> dict[str, float]:
        return t_constants(self.c, self.a)

    # ------------------------------------------------------------- non-circulatory terms
    def A(self) -> NDArray[np.float64]:
        """Acceleration coefficients (f = A q_dd + ...), Theodorsen convention."""
        b, a, c, T = self.b, self.a, self.c, self.T
        r = -self.rho * b**2
        return r * np.array([
            [np.pi, -np.pi * b * a, -T["T1"] * b],                                       # P   (XVIII)
            [-a * np.pi * b, np.pi * b**2 * (1 / 8 + a * a), -(T["T7"] + (c - a) * T["T1"]) * b**2],  # M_a (XX)
            [-T["T1"] * b, 2 * T["T13"] * b**2, -T["T3"] * b**2 / np.pi],                # M_b (XIX)
        ])

    def B(self, V: float) -> NDArray[np.float64]:
        """Velocity coefficients (proportional to V)."""
        b, a, c, T = self.b, self.a, self.c, self.T
        r = -self.rho * b**2 * V
        return r * np.array([
            [0.0, np.pi, -T["T4"]],
            [0.0, np.pi * (0.5 - a) * b, (T["T1"] - T["T8"] - (c - a) * T["T4"] + 0.5 * T["T11"]) * b],
            [0.0, (-2 * T["T9"] - T["T1"] + T["T4"] * (a - 0.5)) * b, -T["T4"] * T["T11"] * b / (2 * np.pi)],
        ])

    def K(self, V: float) -> NDArray[np.float64]:
        """Displacement coefficients (proportional to V^2): aileron-angle terms only."""
        T = self.T
        r = -self.rho * self.b**2 * V**2
        return r * np.array([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, T["T4"] + T["T10"]],
            [0.0, 0.0, (T["T5"] - T["T4"] * T["T10"]) / np.pi],
        ])

    # ------------------------------------------------------------- circulatory terms
    def d(self, V: float) -> NDArray[np.float64]:
        """Circulatory force distribution per unit (C * downwash) [kg/m per s ...]."""
        b, a, T = self.b, self.a, self.T
        return self.rho * V * np.array([-2 * np.pi * b, 2 * np.pi * b**2 * (a + 0.5), -b**2 * T["T12"]])

    def w0(self, V: float) -> NDArray[np.float64]:
        """Downwash per unit displacement [m/s per (m, rad, rad)]."""
        return np.array([0.0, V, self.T["T10"] * V / np.pi])

    def w1(self) -> NDArray[np.float64]:
        """Downwash per unit velocity [m/s per (m/s, rad/s, rad/s)]."""
        b, a = self.b, self.a
        return np.array([1.0, b * (0.5 - a), b * self.T["T11"] / (2 * np.pi)])

    # ------------------------------------------------------------- harmonic matrix
    def q_matrix(self, k: float, V: float = 1.0, C: complex | None = None) -> NDArray[np.complex128]:
        """Q(k) (Theodorsen convention) with f = q_inf Q q. V only scales intermediate terms;
        the result is independent of V (tested). ``C`` overrides C(k) (e.g. a rational approximation)."""
        if not (np.isfinite(k) and k >= 0):
            raise ValueError("k must be finite and >= 0")
        w = k * V / self.b
        cc = theodorsen_C(k) if C is None else complex(C)
        F = (-w * w * self.A() + 1j * w * self.B(V) + self.K(V)
             + cc * np.outer(self.d(V), self.w0(V) + 1j * w * self.w1()))
        return F / (0.5 * self.rho * V * V)
