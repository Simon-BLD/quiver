"""P5 flutter-mode diagnostics from stored p-k data (pre-registration section 2, P5; oracles O5.x).

Three DIFFERENT pairwise quantities are computed and labelled separately; none implies a flutter mechanism:
  frequency proximity  df    = |f_a - f_b| / ((f_a + f_b) / 2)                   (f = Im p / 2 pi)
  eigenvalue distance  delta = |p_a - p_b| / ((|p_a| + |p_b|) / 2)
  mode similarity      MAC   = |xi_a^H xi_b|^2 / (||xi_a||^2 ||xi_b||^2)            (unit modal mass: Euclidean)
Labels: 'eigenvalue coalescence' only for delta <= DELTA_COALESCENCE; 'frequency proximity' for df <= DF_PROXIMITY and
delta > DELTA_COALESCENCE; 'mode similarity' for MAC >= MAC_SIMILAR.
"""
from __future__ import annotations

import numpy as np

DELTA_COALESCENCE = 1e-3
DF_PROXIMITY = 0.05
MAC_SIMILAR = 0.9


def participation(x: np.ndarray) -> np.ndarray:
    """pi_i = |x_i|^2 / ||x||^2 along the last axis (unit modal mass); NaN where ||x|| = 0."""
    a = np.abs(np.asarray(x, complex)) ** 2
    s = a.sum(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s > 0, a / np.where(s > 0, s, 1.0), np.nan)


def root_locus(p: np.ndarray, oscillatory: np.ndarray, valid: np.ndarray) -> dict:
    """Root-locus arrays per branch from the stored eigenvalues p (n_branches, n_V) [1/s].

    'osc' = (Re p, Im p) at valid oscillatory points (NaN elsewhere, so lines break); 'real' = (Re p, 0) at valid
    non-oscillatory points (markers only, never joined to the oscillatory line). Invalid points are absent."""
    p = np.asarray(p, complex)
    osc = np.asarray(oscillatory, bool) & np.asarray(valid, bool)
    rea = ~np.asarray(oscillatory, bool) & np.asarray(valid, bool)
    return {"osc_re": np.where(osc, p.real, np.nan), "osc_im": np.where(osc, p.imag, np.nan),
            "real_re": np.where(rea, p.real, np.nan), "real_im": np.where(rea, 0.0, np.nan)}


def pair_metrics(p_a: np.ndarray, p_b: np.ndarray, x_a: np.ndarray, x_b: np.ndarray) -> dict:
    """Pairwise df, delta and MAC along V. p_*: (n_V,) [1/s]; x_*: (n_V, n_modes)."""
    p_a, p_b = np.asarray(p_a, complex), np.asarray(p_b, complex)
    x_a, x_b = np.asarray(x_a, complex), np.asarray(x_b, complex)
    fa, fb = p_a.imag / (2 * np.pi), p_b.imag / (2 * np.pi)
    with np.errstate(invalid="ignore", divide="ignore"):
        df = np.abs(fa - fb) / (0.5 * (fa + fb))
        delta = np.abs(p_a - p_b) / (0.5 * (np.abs(p_a) + np.abs(p_b)))
        num = np.abs(np.einsum("vi,vi->v", np.conj(x_a), x_b)) ** 2
        den = (np.abs(x_a) ** 2).sum(-1) * (np.abs(x_b) ** 2).sum(-1)
        mac = num / den
    return {"df": df, "delta": delta, "mac": mac}


def pair_labels(df: np.ndarray, delta: np.ndarray, mac: np.ndarray) -> dict:
    """Boolean label arrays (never merged): coalescence, frequency_proximity, mode_similarity."""
    df, delta, mac = (np.asarray(v, float) for v in (df, delta, mac))
    co = delta <= DELTA_COALESCENCE
    return {"eigenvalue_coalescence": co,
            "frequency_proximity": (df <= DF_PROXIMITY) & ~co,
            "mode_similarity": mac >= MAC_SIMILAR,
            "thresholds": {"delta_coalescence": DELTA_COALESCENCE, "df_proximity": DF_PROXIMITY, "mac_similar": MAC_SIMILAR}}
