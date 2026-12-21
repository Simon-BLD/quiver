"""Doublet-lattice spanwise integration: unsteady normalwash factors D_rs (Rodden et al.).

DLR-IB-AE-GO-2020-137 Sects. 2.3, 2.3.1 (parabolic, Rodden 1971/1972) and 2.3.2 (quartic,
Rodden 1998); geometry Eqs. 2.14-2.24.

For receiving point r (3/4-chord point of panel r) and sending panel s (doublet line on its
1/4-chord between P1 and P3, semi-width e, streamwise chord dx_s):

    D_rs = dx_s/(8 pi) * int_{-e}^{e} [ P1(eta) / r1^2  +  P2(eta) / r1^4 ] d eta,
    r1^2 = (ybar - eta)^2 + zbar^2,

with the kernel parts P1, P2 of dlm_kernel (planar / non-planar). The numerators are
approximated along the line by a parabola (3 points: -e, 0, +e) or a quartic (5 points) and the
integrals are evaluated analytically; for a receiving point on the sending strip in the plane
(zbar = 0, |ybar| < e) the planar integral is the Hadamard finite part (Mangler), which the
closed-form F terms represent.

D_rs is dimensionless: normalwash/V at r per unit Delta c_p on s, in the SAME convention as
vlm.vlm_influence. With the steady kernel parts subtracted (default) it is the UNSTEADY
INCREMENT that is added to the VLM matrix (DLR Sect. 2.1: "the steady part of the DLM is
subtracted ... and replaced by the VLM solution").
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .dlm_kernel import kernel_P1_P2
from .mesh import AeroMesh

PLANAR_TOL = 0.001          # |zbar|/e <= 0.001 -> planar (DLR Eq. 2.21, from Nastran)


def _pair_geometry(recv: NDArray, send: AeroMesh):
    """Relative geometry of receiving points (m,3) to sending panels (n): DLR Eqs. 2.14-2.20."""
    P1, P3, Ps = send.P1, send.P3, send.point_l
    d = P3 - P1
    e = 0.5 * np.hypot(d[:, 1], d[:, 2])                                       # Eq. 2.14
    sin_g = d[:, 2] / (2 * e)                                                  # Eq. 2.16
    cos_g = d[:, 1] / (2 * e)                                                  # Eq. 2.17
    tan_l = d[:, 0] / (2 * e)                                                  # Eq. 2.18
    rel = recv[:, None, :] - Ps[None, :, :]                                    # Eq. 2.15
    x, y, z = rel[..., 0], rel[..., 1], rel[..., 2]
    ybar = y * cos_g + z * sin_g                                               # Eq. 2.19
    zbar = z * cos_g - y * sin_g                                               # Eq. 2.20
    return x, ybar, zbar, e[None, :] * np.ones_like(x), np.arcsin(sin_g), tan_l[None, :] * np.ones_like(x)


def dlm_increment(recv_mesh: AeroMesh, send_mesh: AeroMesh, mach: float, k_d: float,
                  method: str = "parabolic", subtract_steady: bool = True, chunk: int = 256,
                  recv_points: NDArray | None = None, integral_approx: str | None = None) -> NDArray[np.complex128]:
    """D (n_recv x n_send) complex; k_d = omega/V [1/m]; method 'parabolic' | 'quartic'.

    The kernel-integral approximation defaults to the published pairing (parabolic -> Laschka,
    Rodden 1971; quartic -> Desmarais, Rodden 1998); ``integral_approx`` overrides it (used in
    verification to separate integration error from kernel-approximation error).
    Relative dihedral gamma_sr = gamma_s - gamma_r uses the receiving panel's dihedral."""
    iapprox = integral_approx or ("laschka" if method == "parabolic" else "desmarais")
    if not 0.0 <= mach < 1.0:
        raise ValueError("subsonic DLM requires 0 <= M < 1")
    if k_d < 0:
        raise ValueError("k_d = omega/V must be >= 0")
    P = recv_mesh.point_j if recv_points is None else recv_points
    d_r = recv_mesh.P3 - recv_mesh.P1
    gam_r = np.arcsin(d_r[:, 2] / np.hypot(d_r[:, 1], d_r[:, 2]))
    out = np.empty((P.shape[0], send_mesh.n), dtype=complex)
    for i0 in range(0, P.shape[0], chunk):
        sl = slice(i0, min(i0 + chunk, P.shape[0]))
        x, yb, zb, e, gam_s, tl = _pair_geometry(P[sl], send_mesh)
        gsr = gam_s[None, :] - gam_r[sl, None]
        dx = np.broadcast_to(send_mesh.chord[None, :], x.shape)
        with np.errstate(all="ignore"):
            out[sl] = _integrate(x, yb, zb, e, gsr, tl, dx, mach, k_d, method, subtract_steady, iapprox)
    return out


def _integrate(x, yb, zb, e, gsr, tl, dx, M, kd, method, sub, iapprox):
    e2, e3, e4 = e * e, e**3, e**4
    yb2, yb4, zb2, zb4 = yb * yb, yb**4, zb * zb, zb**4
    den = yb2 + zb2 - e2
    ratio = 2 * e * np.abs(zb) / den                                            # Eq. 2.22
    L = np.log(((yb - e) ** 2 + zb2) / ((yb + e) ** 2 + zb2))
    i0 = np.abs(zb) / e <= PLANAR_TOL                                           # Eq. 2.21
    ia = (np.abs(ratio) <= 0.3) & ~i0                                           # Eq. 2.23
    ir = (np.abs(ratio) > 0.3) & ~i0                                            # Eq. 2.24
    alpha = np.zeros_like(x)
    ser = sum((-1.0) ** n / (2 * n - 1) * np.where(ia, ratio, 0.0) ** (2 * n - 4) for n in range(2, 8))
    alpha = np.where(ia, 4 * e4 / den**2 * ser, 0.0)                            # Eq. 2.27

    def P(eta):
        return kernel_P1_P2(x, yb, zb, gsr, eta, tl, kd, M, iapprox, sub)

    D2 = np.zeros(x.shape, dtype=complex)
    ib = (np.abs(1.0 / ratio) <= 0.1) & ~i0
    ic = (np.abs(1.0 / ratio) > 0.1) & ~i0
    if method == "parabolic":
        F = np.where(i0, 2 * e / (yb2 - e2), 0.0)                               # Eq. 2.25
        F = np.where(ia, 2 * e / den * (1 - alpha * zb2 / e2), F)               # Eq. 2.26
        F = np.where(ir, np.arctan2(2 * e * np.abs(zb), den) / np.abs(zb), F)   # Eq. 2.28
        (P1m, P2m), (P1s, P2s), (P1p, P2p) = P(-e), P(0.0), P(e)
        A1, B1, C1 = (P1m - 2 * P1s + P1p) / (2 * e2), (P1p - P1m) / (2 * e), P1s          # Eqs. 2.29-2.31
        A2, B2, C2 = (P2m - 2 * P2s + P2p) / (2 * e2), (P2p - P2m) / (2 * e), P2s          # Eqs. 2.32-2.34
        D1 = dx / (8 * np.pi) * (((yb2 - zb2) * A1 + yb * B1 + C1) * F                    # Eq. 2.35
                                 + (0.5 * B1 + yb * A1) * L + 2 * e * A1)
        if np.any(ib):
            D2b = dx / (16 * np.pi * zb2) * (((yb2 + zb2) * A2 + yb * B2 + C2) * F          # Eq. 2.36
                                             + 1 / ((yb + e) ** 2 + zb2) * (((yb2 + zb2) * yb + (yb2 - zb2) * e) * A2
                                                                           + (yb2 + zb2 + yb * e) * B2 + (yb + e) * C2)
                                             - 1 / ((yb - e) ** 2 + zb2) * (((yb2 + zb2) * yb - (yb2 - zb2) * e) * A2
                                                                           + (yb2 + zb2 - yb * e) * B2 + (yb - e) * C2))
            D2 = np.where(ib, D2b, D2)
        if np.any(ic):
            al = np.where(i0, (2 * e2 / (yb2 - e2)) ** 2, alpha)                # alpha from Eq. 2.26 form
            al = np.where(ir, (1 - F * den / (2 * e)) / zb2 * e2, al)
            D2c = dx * e / (8 * np.pi * den) * ((2 * (yb2 + zb2 + e2) * (e2 * A2 + C2) + 4 * yb * e2 * B2)  # Eq. 2.37
                                                / (((yb + e) ** 2 + zb2) * ((yb - e) ** 2 + zb2))
                                                - al / e2 * ((yb2 + zb2) * A2 + yb * B2 + C2))
            D2 = np.where(ic, D2c, D2)
        return D1 + D2
    if method == "quartic":
        d1 = np.where(den >= 0, 1.0, 1.0)
        d1 = np.where(den == 0, 0.0, d1)
        d2 = np.where(den > 0, 0.0, np.where(den == 0, 0.5, 1.0))
        eps = np.where(i0, 2 * e / (yb2 - e2), 0.0)
        eps = np.where(ia, alpha, eps)
        with np.errstate(all="ignore"):
            eps = np.where(ir, e2 / zb2 * (1 - np.arctan(ratio) / ratio), eps)
        F = np.where(i0, d1 * 2 * e / (yb2 - e2), 0.0)
        F = np.where(~i0, d1 * 2 * e / den * (1 - eps * zb2 / e2) + d2 * np.pi / np.abs(zb), F)
        (P1m, P2m), (P1mh, P2mh), (P1s, P2s), (P1ph, P2ph), (P1p, P2p) = P(-e), P(-e / 2), P(0.0), P(e / 2), P(e)

        def coeffs(m, mh, s, ph, p):
            return (-1 / (6 * e2) * (m - 16 * mh + 30 * s - 16 * ph + p), 1 / (6 * e) * (m - 8 * mh + 8 * ph - p), s,
                    -2 / (3 * e3) * (m - 2 * mh + 2 * ph - p), 2 / (3 * e4) * (m - 4 * mh + 6 * s - 4 * ph + p))
        A1, B1, C1, Dq1, E1 = coeffs(P1m, P1mh, P1s, P1ph, P1p)
        A2, B2, C2, Dq2, E2 = coeffs(P2m, P2mh, P2s, P2ph, P2p)
        D1 = dx / (8 * np.pi) * ((((yb2 - zb2) * A1 + yb * B1 + C1 + yb * (yb2 - 3 * zb2) * Dq1
                                   + (yb4 - 6 * yb2 * zb2 + zb4) * E1) * F)
                                 + (0.5 * B1 + yb * A1 + 0.5 * (3 * yb2 - zb2) * Dq1 + 2 * yb * (yb2 - zb2) * E1) * L
                                 + 2 * e * (A1 + 2 * yb * Dq1 + (3 * yb2 - zb2 + e2 / 3) * E1))
        poly = (yb2 + zb2) * A2 + yb * B2 + C2 + yb * (yb2 + 3 * zb2) * Dq2 + (yb4 + 6 * yb2 * zb2 - 3 * zb4) * E2
        if np.any(ib):
            D2b = dx / (16 * np.pi * zb2) * (
                F * poly
                + 1 / ((yb + e) ** 2 + zb2) * (((yb2 + zb2) * yb + (yb2 - zb2) * e) * A2 + (yb2 + zb2 + yb * e) * B2
                                               + (yb + e) * C2 + (yb4 - zb4 + (yb2 - 3 * zb2) * yb * e) * Dq2
                                               + ((yb4 - 2 * yb2 * zb2 - 3 * zb4) * yb + (yb4 - 6 * yb2 * zb2 + zb4) * e) * E2)
                - 1 / ((yb - e) ** 2 + zb2) * (((yb2 + zb2) * yb - (yb2 - zb2) * e) * A2 + (yb2 + zb2 - yb * e) * B2
                                               + (yb - e) * C2 + (yb4 - zb4 - (yb2 - 3 * zb2) * yb * e) * Dq2
                                               + ((yb4 - 2 * yb2 * zb2 - 3 * zb4) * yb - (yb4 - 6 * yb2 * zb2 + zb4) * e) * E2)
                + zb2 * L * Dq2 + 4 * zb2 * (e + yb * L) * E2)
            D2 = np.where(ib, D2b, D2)
        if np.any(ic):
            D2c = (dx * e / (8 * np.pi * den) * (
                1 / (((yb + e) ** 2 + zb2) * ((yb - e) ** 2 + zb2))
                * (2 * (yb2 + zb2 + e2) * (e2 * A2 + C2) + 4 * yb * e2 * B2
                   + 2 * yb * (yb4 - 2 * e2 * yb2 + 2 * yb2 * zb2 + 3 * e4 + 2 * e2 * zb2 + zb4) * Dq2
                   + 2 * (3 * yb**6 - 7 * e2 * yb4 + 5 * yb4 * zb2 + 6 * e4 * yb2 + 6 * e2 * yb2 * zb2
                          - 3 * e2 * zb4 - zb**6 + yb2 * zb4 - 2 * e4 * zb2) * E2)
                - (d1 * eps + e2 / zb2 * (1 - d1 - d2 * np.pi / ratio)) / e2 * poly)
                + dx / (8 * np.pi) * (Dq2 / 2 * L + 2 * (e + yb * L) * E2))
            D2 = np.where(ic, D2c, D2)
        return D1 + D2
    raise ValueError(f"unknown integration method {method!r}")
