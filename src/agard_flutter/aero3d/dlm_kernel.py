"""Subsonic oscillatory kernel of the Doublet Lattice Method (Landahl; Rodden et al. 1971/1998).

Equations from DLR-IB-AE-GO-2020-137 Sect. 2.3.3-2.3.4 (Eqs. 2.53-2.66 and the Laschka /
Desmarais approximations of Sect. 2.3.4), which document Rodden et al. 1971 Eqs. 4-16, 27b, 36b,
A.1-A.9 and Rodden et al. 1998.

Frequency parameter: these functions use the DIMENSIONAL k_d = omega / V  [1/m] (DLR Eq. 2.1,
"k = omega/V"; NOT the Nastran definition omega c/(2V)). The project's reduced frequency
k = omega b_ref / V is converted ONCE in aic.py: k_d = k / b_ref.
Harmonic convention: e^{+i omega t} (project formulation §0); the kernel phase factors
exp(-i k_d x) represent the convective delay of a downstream receiving point.

Landahl's integrals (Rodden 1971 Eqs. 13-14), for u1 >= 0:

    I1(u1, k1) = integral_{u1}^{inf} exp(-i k1 u) / (1 + u^2)^{3/2} du
    I2(u1, k1) = integral_{u1}^{inf} exp(-i k1 u) / (1 + u^2)^{5/2} du

For u1 < 0 (receiving point upstream of the sending line, M < 1): Rodden 1971 Eqs. A.5/A.9,
    I(u1) = 2 Re I(0) - Re I(-u1) + i Im I(-u1).
In closed-form-friendly form (Rodden A.1/A.6) with I0 = int exp(-i k1 u) u/sqrt(1+u^2) ... the
exponential-series fit of u/sqrt(1+u^2) (Laschka 11 terms, c = 0.372; Desmarais 12 terms) gives

    I1 = [1 - u1/sqrt(1+u1^2) - i k1 I0] exp(-i k1 u1)
    3 I2 = [(2 + i k1 u1)(1 - u1/sqrt(1+u1^2)) - u1/(1+u1^2)^{3/2} - i k1 I0 + k1^2 J0] exp(-i k1 u1)

NOTE (verified by test against quadrature): the bracket in the second line equals 3*I2. Like the
DLR implementation we carry I2_tilde := 3 I2 / 3 = I2 and use K2 = 3 I2 + ... (DLR Eq. 2.62).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad

# Laschka (Rodden 1971 App. A; values also in Blair 1992 p. 89), DLR report Sect. 2.3.4
LASCHKA_A = (0.24186198, -2.7918027, 24.991079, -111.59196, 271.43549, -305.75288,
             -41.183630, 545.98537, -644.78155, 328.72755, -64.279511)
LASCHKA_C = 0.372
# Desmarais (Rodden 1998), DLR report Sect. 2.3.4
DESMARAIS_A = (0.000319759140, -0.000055461471, 0.002726074362, 0.005749551566, 0.031455895072,
               0.106031126212, 0.406838011567, 0.798112357155, -0.417749229098, 0.077480713894,
               -0.012677284771, 0.001787032960)
DESMARAIS_B = 0.009054814793


def _series(u1: NDArray, k1: NDArray, method: str):
    """I0, J0 for u1 >= 0 from the exponential fit sum a_n exp(-b_n u) of 1 - u/sqrt(1+u^2)."""
    if method == "laschka":
        coef = [(a, n * LASCHKA_C) for n, a in enumerate(LASCHKA_A, start=1)]
    elif method == "desmarais":
        coef = [(a, (2.0 ** n) * DESMARAIS_B) for n, a in enumerate(DESMARAIS_A, start=1)]
    else:
        raise ValueError(f"unknown integral approximation {method!r}")
    I0 = np.zeros(np.broadcast(u1, k1).shape, dtype=complex)
    J0 = np.zeros_like(I0)
    for a, bn in coef:
        den = bn * bn + k1 * k1
        ex = np.exp(-bn * u1)
        I0 += a * ex / den * (bn - 1j * k1)
        J0 += a * ex / den**2 * (bn * bn - k1 * k1 + bn * u1 * den - 1j * k1 * (2 * bn + u1 * den))
    return I0, J0


def _integrals_nonneg(u1, k1, method):
    I0, J0 = _series(u1, k1, method)
    e = np.exp(-1j * k1 * u1)
    s = 1.0 - u1 / np.sqrt(1.0 + u1 * u1)
    I1 = (s - 1j * k1 * I0) * e
    I2 = ((2.0 + 1j * k1 * u1) * s - u1 / (1.0 + u1 * u1) ** 1.5 - 1j * k1 * I0 + k1 * k1 * J0) * e / 3.0
    return I1, I2


def integrals_I1_I2(u1: NDArray, k1: NDArray, method: str = "laschka"):
    """Approximate Landahl integrals I1, I2 for any real u1 (Rodden 1971 A.1-A.9). k1 = k_d r1 >= 0."""
    u1 = np.asarray(u1, dtype=float)
    k1 = np.broadcast_to(np.asarray(k1, dtype=float), u1.shape)
    I1 = np.empty(u1.shape, dtype=complex)
    I2 = np.empty(u1.shape, dtype=complex)
    pos = u1 >= 0
    I1[pos], I2[pos] = _integrals_nonneg(u1[pos], k1[pos], method)
    neg = ~pos
    if np.any(neg):
        a1, a2 = _integrals_nonneg(np.zeros(neg.sum()), k1[neg], method)
        b1, b2 = _integrals_nonneg(-u1[neg], k1[neg], method)
        I1[neg] = 2 * a1.real - b1.real + 1j * b1.imag
        I2[neg] = 2 * a2.real - b2.real + 1j * b2.imag
    return I1, I2


def integrals_quadrature(u1: float, k1: float) -> tuple[complex, complex]:
    """Reference values of I1, I2 by adaptive quadrature of their DEFINITIONS (independent check).
    Valid for any real u1 (the integral from u1 to infinity is evaluated directly)."""
    def f(p):
        def re(u):
            return np.cos(k1 * u) / (1 + u * u) ** (p / 2)

        def im(u):
            return -np.sin(k1 * u) / (1 + u * u) ** (p / 2)
        tail = max(u1, 0.0) + 2000.0
        R = quad(re, u1, tail, limit=2000, epsabs=1e-13, epsrel=1e-12)[0] + quad(re, tail, np.inf, limit=200)[0]
        Im = quad(im, u1, tail, limit=2000, epsabs=1e-13, epsrel=1e-12)[0] + quad(im, tail, np.inf, limit=200)[0]
        return complex(R, Im)
    return f(3), f(5)


def kernel_K1_K2(xbar, ybar, zbar, ebar, tan_lambda, k_d, mach, method="laschka"):
    """Landahl kernel numerators K1, K2 and their steady values K10, K20 (DLR Eqs. 2.53-2.64).

    Inputs are receiving-point coordinates relative to the sending 1/4-chord point in the sending
    panel's local frame (xbar streamwise, ybar along the doublet line, zbar normal) [m], the
    position ebar along the doublet line [m], tan of the doublet-line sweep, k_d = omega/V [1/m].
    Returns (K1, K2, K10, K20, xi) with xi = xbar - ebar tan_lambda (streamwise separation)."""
    beta2 = 1.0 - mach * mach
    r1 = np.sqrt((ybar - ebar) ** 2 + zbar ** 2)                              # Eq. 2.53
    xi = xbar - ebar * tan_lambda
    R = np.sqrt(xi * xi + beta2 * r1 * r1)                                     # Eq. 2.55
    with np.errstate(divide="ignore", invalid="ignore"):
        u1 = (mach * R - xi) / (beta2 * r1)                                    # Eq. 2.56
        k1 = k_d * r1                                                          # Eq. 2.57
        I1, I2 = integrals_I1_I2(np.nan_to_num(u1, nan=0.0, posinf=1e300, neginf=-1e300), k1, method)
        ejku = np.exp(-1j * k1 * u1)                                           # Eq. 2.58
        sq = np.sqrt(1.0 + u1 * u1)
        K1 = -I1 - ejku * mach * r1 / (R * sq)                                 # Eq. 2.61
        K2 = (3.0 * I2 + 1j * k1 * ejku * mach**2 * r1**2 / (R**2 * sq)        # Eq. 2.62
              + ejku * mach * r1 / (R * sq**3) * ((1.0 + u1 * u1) * beta2 * r1**2 / R**2 + 2.0 + mach * r1 * u1 / R))
        K10 = -1.0 - xi / R                                                    # Eq. 2.63
        K20 = 2.0 + xi * (2.0 + beta2 * r1**2 / R**2) / R                      # Eq. 2.64
    # r1 = 0 (receiving point on the doublet line's extension): DLR text after Eq. 2.64
    on = r1 == 0
    pos, neg = on & (xbar >= 0), on & (xbar < 0)
    K1 = np.where(pos, -2.0, np.where(neg, 0.0, K1))
    K2 = np.where(pos, 4.0, np.where(neg, 0.0, K2))
    K10 = np.where(pos, -2.0, np.where(neg, 0.0, K10))
    K20 = np.where(pos, 4.0, np.where(neg, 0.0, K20))
    return K1, K2, K10, K20, xi


def kernel_P1_P2(xbar, ybar, zbar, gamma_sr, ebar, tan_lambda, k_d, mach, method="laschka",
                 subtract_steady=True):
    """Planar and non-planar kernel parts P1, P2 at doublet-line station ebar (DLR Eqs. 2.59-2.66).

    P1 = -(K1 exp(-i k_d xi) - K10) T1,  P2 = -(K2 exp(-i k_d xi) - K20) T2,
    T1 = cos(gamma_sr), T2 = zbar (zbar cos gamma_sr + (ybar - ebar) sin gamma_sr).
    With subtract_steady=False the steady parts K10, K20 are retained (full DLM kernel, used to
    verify the k -> 0 equivalence with the VLM)."""
    K1, K2, K10, K20, xi = kernel_K1_K2(xbar, ybar, zbar, ebar, tan_lambda, k_d, mach, method)
    T1 = np.cos(gamma_sr)
    T2 = zbar * (zbar * np.cos(gamma_sr) + (ybar - ebar) * np.sin(gamma_sr))
    ph = np.exp(-1j * k_d * xi)
    s1, s2 = (K10, K20) if subtract_steady else (0.0, 0.0)
    return -(K1 * ph - s1) * T1, -(K2 * ph - s2) * T2
