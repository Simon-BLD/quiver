"""P2 displacement fields from modes and an eigenvector (pre-registration section 2, P2).

u = sum_i Phi_i xi_i (complex amplitude, e^{+i omega t}). Phi rows are whatever representation the caller supplies
(interface w / dw/dx / dw/dy rows of Phi_s, spline values at aero nodes, FE translations); units follow Phi (m per m of
modal coordinate, or 1 per m for slopes) times xi (m), i.e. m (slopes: dimensionless).

Deformation magnification is NOT part of this module: every value here is physical (or N1-normalised); a display scale
is applied to geometry only by the renderer.
"""
from __future__ import annotations

import numpy as np

PHASE_MASK_REL = 1e-9          # phase undefined where |z| <= PHASE_MASK_REL * max|z| (pre-registration section 2, P2)
REPRESENTATIONS = ("re", "im", "abs", "phase_deg", "inst")


def assemble(phi: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """Complex field u = Phi xi.

    phi: (..., n_modes) real or complex mode values (rows = points / dofs); xi: (n_modes,) complex modal coordinates [m].
    Returns (...) complex, units of phi times m."""
    phi = np.asarray(phi)
    xi = np.asarray(xi, complex)
    if phi.shape[-1] != xi.shape[0]:
        raise ValueError(f"phi has {phi.shape[-1]} modes, xi has {xi.shape[0]}")
    return phi @ xi


def n1_factor(w_interface: np.ndarray) -> float:
    """Normalisation N1: factor 1 / max_r |w_r| [1/m] over the interface-point displacement amplitudes w_r [m].

    Raises ValueError for an all-zero field (no normalisation exists)."""
    m = float(np.max(np.abs(np.asarray(w_interface))))
    if not np.isfinite(m) or m <= 0.0:
        raise ValueError("N1 normalisation undefined: interface displacement is zero or not finite")
    return 1.0 / m


def phase_deg(z: np.ndarray, mask_rel: float = PHASE_MASK_REL) -> np.ndarray:
    """Phase arg z [deg] in (-180, 180] (positive = lead, e^{+i omega t}); NaN where |z| <= mask_rel * max|z|."""
    z = np.asarray(z, complex)
    ph = np.degrees(np.angle(z))
    ph = np.where(ph <= -180.0, ph + 360.0, ph)                 # (-180, 180]
    a = np.abs(z)
    amax = float(a.max()) if a.size else 0.0
    return np.where(a > mask_rel * amax, ph, np.nan) if amax > 0 else np.full(z.shape, np.nan)


def instantaneous(z: np.ndarray, theta: float) -> np.ndarray:
    """Instantaneous value Re[z e^{i theta}] = Re z cos theta - Im z sin theta (theta = omega t [rad])."""
    z = np.asarray(z, complex)
    return z.real * np.cos(theta) - z.imag * np.sin(theta)


def representation(z: np.ndarray, rep: str, theta: float | None = None) -> np.ndarray:
    """One scalar representation of a complex field: 're', 'im', 'abs', 'phase_deg' or 'inst' (needs theta)."""
    z = np.asarray(z, complex)
    if rep == "re":
        return z.real.copy()
    if rep == "im":
        return z.imag.copy()
    if rep == "abs":
        return np.abs(z)
    if rep == "phase_deg":
        return phase_deg(z)
    if rep == "inst":
        if theta is None:
            raise ValueError("representation 'inst' needs the phase theta")
        return instantaneous(z, theta)
    raise ValueError(f"unknown representation {rep!r}; expected one of {REPRESENTATIONS}")


def vector_peak(u: np.ndarray) -> np.ndarray:
    """Peak over the cycle of |Re(u e^{i theta})| for complex vectors u = a + i b (rows (n, d)): the semi-major axis of
    the motion ellipse, sqrt((|a|^2 + |b|^2)/2 + sqrt(((|a|^2 - |b|^2)/2)^2 + (a.b)^2)). Units of u."""
    u = np.asarray(u, complex)
    a, b = u.real, u.imag
    aa, bb, ab = (a * a).sum(-1), (b * b).sum(-1), (a * b).sum(-1)
    return np.sqrt(0.5 * (aa + bb) + np.sqrt((0.5 * (aa - bb)) ** 2 + ab ** 2))


def vector_rms(u: np.ndarray) -> np.ndarray:
    """Cycle RMS of |Re(u e^{i theta})|: sqrt((|a|^2 + |b|^2) / 2). Units of u."""
    u = np.asarray(u, complex)
    return np.sqrt(0.5 * (np.abs(u) ** 2).sum(-1))


def vector_instantaneous(u: np.ndarray, theta: float) -> np.ndarray:
    """Instantaneous vector magnitude |Re(u e^{i theta})| = |a cos theta - b sin theta|. Units of u."""
    u = np.asarray(u, complex)
    return np.linalg.norm(u.real * np.cos(theta) - u.imag * np.sin(theta), axis=-1)
