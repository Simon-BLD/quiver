"""M9.5 analytic test systems for the driver's execution core (docs/m9_5_preregistration.md §4 T0-T9).

The typical section (formulation §2.1-2.3; project convention h up) is converted to UNIT-MODAL-MASS modal form:
    K phi = omega^2 M phi,  Phi^T M Phi = I,  Q_modal(k) = Phi^T Q_phys(k) Phi
so that D(omega, V) = -omega^2 I + diag(omega_i^2) - q_inf Q_modal(k) is the congruence Phi^T D_phys Phi of the physical
flutter matrix (same roots; formulation Eq. 2.5). Q_phys is the Theodorsen matrix (aero_2d.theodorsen_q_matrix),
tabulated on a k grid starting at 0 and interpolated by the verified GAFInterpolator (no extrapolation).
Nothing here is a benchmark number: the TP-2015 data come from data/ through reference_cases.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

from agard_flutter import aero_2d
from agard_flutter import typical_section as ts
from agard_flutter.coupling.gaf import GAFTable

#: dense tabulation k = 0 ... 2 (step 0.005) for the analytic GAF (cubic interpolation error << published precision)
K_DENSE = np.round(np.arange(0, 401) * 0.005, 12)


def section_modal(sec: ts.TypicalSection, k_nodes=K_DENSE, mode_ids=(1, 2)):
    """-> (GAFTable, freq_hz (2,), Phi (2, 2)). Modes in ascending frequency, unit modal mass, Q [per unit span]."""
    M, K = ts.mass_matrix(sec, "project"), ts.stiffness_matrix(sec, "project")
    w2, Phi = eigh(K, M)                                     # Phi^T M Phi = I, ascending
    Q = np.array([Phi.T @ aero_2d.theodorsen_q_matrix(float(k), sec.b, sec.a, "project") @ Phi for k in k_nodes])
    tab = GAFTable(mach=0.0, k=np.asarray(k_nodes, float), Q=Q, b_ref=sec.b, mode_ids=tuple(mode_ids),
                   meta={"source": "Theodorsen typical section, unit-modal-mass modal form (tools/m9_5/analytic.py)"})
    return tab, np.sqrt(w2) / (2 * np.pi), Phi


def block_diag_tables(t1: GAFTable, t2: GAFTable, mode_ids=(1, 2, 3, 4)) -> GAFTable:
    """Two decoupled modal systems in one table (same k nodes, same b_ref)."""
    assert np.array_equal(t1.k, t2.k) and t1.b_ref == t2.b_ref
    n1, n2 = t1.Q.shape[1], t2.Q.shape[1]
    Q = np.zeros((len(t1.k), n1 + n2, n1 + n2), complex)
    Q[:, :n1, :n1], Q[:, n1:, n1:] = t1.Q, t2.Q
    return GAFTable(mach=t1.mach, k=t1.k, Q=Q, b_ref=t1.b_ref, mode_ids=tuple(mode_ids), meta={"source": "block diagonal"})


def transformed(tab: GAFTable, freq_hz, *, perm=None, signs=None, modal_mass=None):
    """Permutation P (new position i <- old perm[i]), signs S and modal rescaling Phi -> Phi diag(s), s = sqrt(m):
    Q' = (S P)^T-congruence; returns (table, freq_hz, modal_mass)."""
    n = len(freq_hz)
    perm = np.arange(n) if perm is None else np.asarray(perm)
    sg = np.ones(n) if signs is None else np.asarray(signs, float)
    m = np.ones(n) if modal_mass is None else np.asarray(modal_mass, float)
    s = sg * np.sqrt(m)
    Q = tab.Q[:, perm][:, :, perm] * s[None, :, None] * s[None, None, :]
    t = GAFTable(mach=tab.mach, k=tab.k, Q=Q, b_ref=tab.b_ref, mode_ids=tuple(int(tab.mode_ids[i]) for i in perm), meta=tab.meta)
    return t, np.asarray(freq_hz)[perm], (None if modal_mass is None else m)


def scaled_section(sec: ts.TypicalSection, lam: float) -> ts.TypicalSection:
    """The same physical section in a length unit 1/lam of the original (lam = 1000: m -> mm): b' = lam b, mass per
    span m' = m / lam (kg per new length unit); dimensionless a, x_alpha, r_alpha^2 and frequencies unchanged.
    Density scales as rho' = rho / lam^3 and speeds as V' = lam V (caller)."""
    return ts.TypicalSection(b=sec.b * lam, a=sec.a, x_alpha=sec.x_alpha, r_alpha_sq=sec.r_alpha_sq, omega_h=sec.omega_h,
                             omega_alpha=sec.omega_alpha, m=sec.m / lam, g_h=sec.g_h, g_alpha=sec.g_alpha)


def qep_det(table_Q, freq_hz, rho, g, b_ref, V, omega, modal_mass=None):
    """Independent evaluation of det(-omega^2 M + i omega B + K - q Q(k)) / det(K) at p = i omega (p-k form with the
    viscous equivalent B = g m omega_i, Eq. 1.4); table_Q: callable k -> Q."""
    w = 2 * np.pi * np.asarray(freq_hz, float)
    m = np.ones(len(w)) if modal_mass is None else np.asarray(modal_mass, float)
    D = np.diag(-omega**2 * m + 1j * omega * g * m * w + m * w**2) - 0.5 * rho * V * V * table_Q(omega * b_ref / V)
    return np.linalg.det(D) / np.prod(m * w**2)
