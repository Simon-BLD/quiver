"""Theodorsen unsteady aerodynamics of the typical section as a matrix Q(k).

Formulation doc Eqs. (2.2)-(2.3); NACA 496 Eqs. (XVIII), (XX) (pp. 8-9) and Eqs. (A), (C)
(p. 10), verified against the page images in M2; Gennaretti Eqs. 2.12-2.17.

Loads (Theodorsen convention: h positive down, alpha nose-up, harmonic e^{i omega t}):

    L    = pi rho b^2 (h_dd + V alpha_d - b a alpha_dd)
           + 2 pi rho V b C(k) [h_d + V alpha + b(1/2 - a) alpha_d]                  (2.2)
    M_EA = pi rho b^2 [b a h_dd - V b (1/2 - a) alpha_d - b^2 (1/8 + a^2) alpha_dd]
           + 2 pi rho V b^2 (a + 1/2) C(k) [h_d + V alpha + b(1/2 - a) alpha_d]       (2.3)

L is lift per span, positive UP [N/m]; M_EA the moment about the EA per span, positive
nose-up [N m/m]. NACA 496's force P (Eq. XVIII) acts in the +h direction: P = -L.

Harmonic substitution (h_d = i omega h, h_dd = -omega^2 h, omega = k V / b) and division by
q_inf = rho V^2 / 2 gives f = q_inf Q(k) q, with q = [h, alpha] and f = [P, M_EA]:

    L    / q_inf = Lh h + La alpha,   M_EA / q_inf = Mh h + Ma alpha
    Lh = 2 pi [ -k^2 + 2 i k C ]                                            [-]
    La = 2 pi b [ i k + a k^2 + 2 C (1 + i k (1/2 - a)) ]                   [m]
    Mh = 2 pi b [ -a k^2 + 2 i k (a + 1/2) C ]                              [m]
    Ma = 2 pi b^2 [ k^2 (1/8 + a^2) - i k (1/2 - a)
                    + 2 (a + 1/2) C (1 + i k (1/2 - a)) ]                   [m^2]
    Q_theodorsen(k) = [[-Lh, -La], [Mh, Ma]]

Terms without C are non-circulatory (apparent mass, gyroscopic-type); terms with C are
circulatory. Project convention: Q_project = T Q_theodorsen T, T = diag(-1, 1).

Units: Q = [[-, m], [m, m^2]] so that f = q_inf Q q has units [N/m, N m/m] for q = [m, rad].
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .theodorsen import theodorsen_C
from .typical_section import Convention, convention_transform


def _check(k: float, b: float) -> None:
    if not (np.isfinite(k) and k >= 0.0):
        raise ValueError("k must be finite and >= 0 (k = omega b / V)")
    if not b > 0:
        raise ValueError("semichord b must be positive [m]")


def q_noncirculatory(k: float, b: float, a: float, convention: Convention = "project") -> NDArray[np.complex128]:
    """Non-circulatory part of Q(k) (no C(k) terms). Units [[-, m], [m, m^2]]."""
    _check(k, b)
    Lh = 2 * np.pi * (-k**2)
    La = 2 * np.pi * b * (1j * k + a * k**2)
    Mh = 2 * np.pi * b * (-a * k**2)
    Ma = 2 * np.pi * b**2 * (k**2 * (0.125 + a**2) - 1j * k * (0.5 - a))
    Qt = np.array([[-Lh, -La], [Mh, Ma]], dtype=np.complex128)
    T = convention_transform(convention)
    return T @ Qt @ T


def q_circulatory(k: float, b: float, a: float, convention: Convention = "project",
                  C: complex | None = None) -> NDArray[np.complex128]:
    """Circulatory part of Q(k) (terms proportional to C(k)). Units [[-, m], [m, m^2]].

    ``C`` may be supplied to override theodorsen_C(k) (used in tests, e.g. quasi-steady C = 1).
    """
    _check(k, b)
    c = theodorsen_C(k) if C is None else complex(C)
    w34 = 1 + 1j * k * (0.5 - a)  # 3/4-chord downwash factor for alpha
    Lh = 2 * np.pi * (2j * k * c)
    La = 2 * np.pi * b * (2 * c * w34)
    Mh = 2 * np.pi * b * (2j * k * (a + 0.5) * c)
    Ma = 2 * np.pi * b**2 * (2 * (a + 0.5) * c * w34)
    Qt = np.array([[-Lh, -La], [Mh, Ma]], dtype=np.complex128)
    T = convention_transform(convention)
    return T @ Qt @ T


def theodorsen_q_matrix(k: float, b: float, a: float, convention: Convention = "project") -> NDArray[np.complex128]:
    """Aerodynamic matrix Q(k) with generalized aerodynamic force f = q_inf Q(k) q.

    Parameters
    ----------
    k : reduced frequency omega b / V [-], k >= 0 (b = semichord)
    b : semichord [m]
    a : EA position aft of midchord [semichords]
    convention : "project" (h up) or "theodorsen" (h down)

    Returns Q [[-, m], [m, m^2]] (complex128).
    """
    return q_noncirculatory(k, b, a, convention) + q_circulatory(k, b, a, convention)


def apparent_mass_matrix(rho: float, b: float, a: float, convention: Convention = "project") -> NDArray[np.float64]:
    """Non-circulatory apparent-mass matrix M_nc [[kg/m, kg], [kg, kg m]] (Theodorsen):

        M_nc,T = pi rho b^2 [[1, -a b], [-a b, b^2 (1/8 + a^2)]]

    Defined by: the k^2 part of q_inf Q_nc equals +omega^2 M_nc (i.e. -M_nc q_dd in the time domain).
    """
    Mt = np.pi * rho * b**2 * np.array([[1.0, -a * b], [-a * b, b**2 * (0.125 + a**2)]])
    T = convention_transform(convention)
    return T @ Mt @ T


def divergence_dynamic_pressure(K_alpha: float, b: float, a: float) -> float:
    """Closed-form torsional divergence dynamic pressure per unit span [Pa].

    Steady lift L = q 2b 2pi alpha acts at the 1/4 chord, a distance b(1/2 + a) ahead of the EA:
        q_D = K_alpha / (4 pi b^2 (1/2 + a)),   valid for a > -1/2.
    (Corrects formulation doc §2.3 issue 1, which had 2 pi instead of 4 pi; M2 erratum.)
    """
    if a <= -0.5:
        raise ValueError("no torsional divergence for EA at or ahead of the quarter chord (a <= -1/2)")
    return K_alpha / (4 * np.pi * b**2 * (0.5 + a))
