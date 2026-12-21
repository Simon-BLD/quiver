"""Theodorsen circulation (lift-deficiency) function C(k).

Formulation doc Eq. (2.4); Gennaretti Eq. 2.17; NACA 496 Table II formulas (p. 16):

    C(k) = F(k) + i G(k) = H1(2)(k) / ( H1(2)(k) + i H0(2)(k) ),   k = omega b / V  [-]

with H_n(2) = J_n - i Y_n (Hankel functions of the second kind). This form belongs to the
harmonic convention x(t) = Re{x_hat e^{+i omega t}} used throughout the project
(formulation §0). Under that convention G(k) < 0 for k > 0 (phase lag of the
circulatory lift).

Limits (verified in tests/unit/test_theodorsen.py):
    k -> 0 : C -> 1,  C ~ 1 - (pi/2) k + i k (ln(k/2) + gamma_E)        (small-k series)
    k -> oo: C -> 1/2, C ~ 1/2 - i/(8k)                                   (large-k asymptote)

Equivalent real form used by NACA 496 / TP-2015-218765 (App. B):
    F = [J1 (J1 + Y0) + Y1 (Y1 - J0)] / D,   G = -(Y1 Y0 + J1 J0) / D,
    D = (J1 + Y0)^2 + (Y1 - J0)^2.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import hankel2

EULER_GAMMA: float = 0.57721566490153286061

#: Below this reduced frequency the two-term small-k series is used. Its truncation
#: error O(k^2 ln^2 k) is < 1e-20 here, far below double precision of C ~ 1.
K_SERIES_MAX: float = 1.0e-10


def theodorsen_C(k: ArrayLike) -> NDArray[np.complex128] | complex:
    """Theodorsen's function C(k) for real reduced frequency k >= 0 (k = omega b / V, [-]).

    Parameters
    ----------
    k : float or array_like
        Reduced frequency based on the semichord b, dimensionless, k >= 0. k = 0 returns
        exactly 1 (steady limit). ``inf`` returns exactly 0.5.

    Returns
    -------
    complex or ndarray of complex128
        C = F + iG. Scalar in, scalar out.

    Raises
    ------
    ValueError
        For negative or NaN k. (C(-k) = conj C(k) holds for real signals, but negative k is
        never meaningful in this project and is rejected to catch convention errors.)
    """
    k_arr = np.asarray(k, dtype=float)
    if np.any(np.isnan(k_arr)) or np.any(k_arr < 0.0):
        raise ValueError("theodorsen_C requires real k >= 0 (k = omega*b/V, dimensionless)")
    out = np.empty(k_arr.shape, dtype=np.complex128)

    zero = k_arr == 0.0
    big = np.isinf(k_arr)
    small = (~zero) & (k_arr < K_SERIES_MAX)
    regular = ~(zero | big | small)

    out[zero] = 1.0 + 0.0j
    out[big] = 0.5 + 0.0j
    if np.any(small):
        ks = k_arr[small]
        out[small] = 1.0 - 0.5 * np.pi * ks + 1j * ks * (np.log(0.5 * ks) + EULER_GAMMA)
    if np.any(regular):
        kr = k_arr[regular]
        h1 = hankel2(1, kr)
        h0 = hankel2(0, kr)
        out[regular] = h1 / (h1 + 1j * h0)

    if out.ndim == 0:
        return complex(out)
    return out


def theodorsen_FG(k: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Real and imaginary parts (F, G) of C(k). Same argument rules as :func:`theodorsen_C`."""
    c = np.asarray(theodorsen_C(k))
    return c.real, c.imag
