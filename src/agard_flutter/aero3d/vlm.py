"""Steady vortex-lattice influence (horseshoe vortices), subsonic via Prandtl-Glauert.

Formulation (DLR report Sect. 2.2, Eqs. 2.4-2.13; Katz & Plotkin Sect. 10.4) written here in
vector form (independent of the component formulas of PanelAero):

* Each panel carries a horseshoe vortex of strength Gamma: a semi-infinite trailing leg arriving
  from x = +inf to P1, the bound segment P1 -> P3 along the 1/4-chord line, and a semi-infinite
  trailing leg from P3 to x = +inf (both legs parallel to +x).
* Induced velocity of a straight segment A -> B at point P (Biot-Savart, Gamma = 1):
      v = (1/4pi) (r1 x r2)/|r1 x r2|^2 * (r0 . (r1/|r1| - r2/|r2|)),  r0 = B - A, r1 = P - A, r2 = P - B
* Semi-infinite segment from A in direction s (unit), circulation sense A -> inf:
      v = (1/4pi) (s x r)/|s x r|^2 * (1 + s . r/|r|),  r = P - A
  (the leg inf -> P1 is the negative of the leg P1 -> inf).
* Compressibility (Prandtl-Glauert / Goethert): x -> x/beta, beta = sqrt(1 - M^2), applied to the
  influence geometry only. Lift per span = rho V Gamma holds in linear compressible flow, so the
  mapping Gamma -> Delta c_p uses the PHYSICAL panel chord (see formulation §3.6).
* Kutta-Joukowski on a panel: Delta p = rho V Gamma / c  =>  Delta c_p = 2 Gamma / (V c), i.e.
  Gamma / V = Delta c_p * A / (2 b) with A the panel area and b = A/c its span width (DLR Eq. 2.12).

Output A_vlm[j, s] (dimensionless): induced NORMAL velocity at the 3/4-chord point j, divided by
V, per unit lifting-pressure coefficient Delta c_p on panel s (normal component = projection on
the receiving panel normal, positive along +n). Self-induced singular configurations (point on
the vortex line, |r1 x r2| ~ 0) contribute zero (DLR: "the induced velocity is set to 0").
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .mesh import AeroMesh

_EPS = 1e-10


def _segment(P: NDArray, A: NDArray, B: NDArray) -> NDArray:
    """Velocity at points P (m,3) induced by unit-strength segments A->B (n,3): returns (m, n, 3)."""
    r1 = P[:, None, :] - A[None, :, :]
    r2 = P[:, None, :] - B[None, :, :]
    r0 = (B - A)[None, :, :]
    cr = np.cross(r1, r2)
    cr2 = np.sum(cr * cr, axis=-1)
    n1 = np.linalg.norm(r1, axis=-1)
    n2 = np.linalg.norm(r2, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        fac = np.sum(r0 * (r1 / n1[..., None] - r2 / n2[..., None]), axis=-1) / (4 * np.pi * cr2)
    scale = np.maximum(np.linalg.norm(r0, axis=-1), 1e-300)
    bad = (n1 < _EPS * scale) | (n2 < _EPS * scale) | (cr2 < (_EPS * scale) ** 2 * scale ** 2)
    fac = np.where(bad, 0.0, fac)
    return cr * fac[..., None]


def _semi_infinite(P: NDArray, A: NDArray, s: NDArray, ref: NDArray) -> NDArray:
    """Velocity at P (m,3) of unit semi-infinite lines starting at A (n,3) along unit s (3,), sense A -> inf."""
    r = P[:, None, :] - A[None, :, :]
    sx = np.cross(np.broadcast_to(s, r.shape), r)
    sx2 = np.sum(sx * sx, axis=-1)
    nr = np.linalg.norm(r, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        fac = (1.0 + (r @ s) / nr) / (4 * np.pi * sx2)
    bad = (nr < _EPS * ref[None, :]) | (sx2 < (_EPS * ref[None, :]) ** 2)
    fac = np.where(bad, 0.0, fac)
    return sx * fac[..., None]


def horseshoe_velocities(recv: NDArray, P1: NDArray, P3: NDArray, beta: float = 1.0,
                         bound: bool = True, trailing: bool = True) -> NDArray:
    """Induced velocities (m, n, 3) at points ``recv`` from unit horseshoes (P1, P3), geometry
    stretched x -> x/beta. The velocity is returned in stretched coordinates; for a planar
    (z-normal) wing the z-component is unaffected by the stretch."""
    S = np.array([1.0 / beta, 1.0, 1.0])
    R, A, B = recv * S, P1 * S, P3 * S
    ref = np.linalg.norm(B - A, axis=1)
    v = np.zeros((R.shape[0], A.shape[0], 3))
    ex = np.array([1.0, 0.0, 0.0])
    if bound:
        v += _segment(R, A, B)
    if trailing:
        v += _semi_infinite(R, B, ex, ref)          # P3 -> +inf
        v -= _semi_infinite(R, A, ex, ref)          # +inf -> P1  (= -(P1 -> inf))
    return v


def vlm_influence(recv_mesh: AeroMesh, send_mesh: AeroMesh, mach: float, recv_points: NDArray | None = None,
                  normals: NDArray | None = None) -> NDArray[np.float64]:
    """A_vlm (n_recv x n_send): normal induced velocity / V at receiving 3/4-chord points per unit
    Delta c_p of the sending panels (see module doc). mach in [0, 1)."""
    if not 0.0 <= mach < 1.0:
        raise ValueError("VLM requires subsonic Mach number 0 <= M < 1")
    beta = np.sqrt(1.0 - mach * mach)
    P = recv_mesh.point_j if recv_points is None else recv_points
    n_hat = recv_mesh.normal if normals is None else normals
    v = horseshoe_velocities(P, send_mesh.P1, send_mesh.P3, beta)
    vn = np.einsum("mnk,mk->mn", v, n_hat)
    gamma_per_cp = send_mesh.area / (2.0 * send_mesh.span_width)          # Gamma/V per unit Delta c_p
    return vn * gamma_per_cp[None, :]
