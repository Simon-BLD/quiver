"""Prandtl lifting-line theory (Glauert's Fourier method) -- INDEPENDENT reference for the VLM.

Unswept, untwisted wing of span B, chord c(y), incidence alpha, section lift slope a0 = 2 pi
(thin airfoil). Circulation Gamma(theta) = 2 B V sum_{n odd} A_n sin(n theta), y = -B/2 cos theta.
Collocation at N interior stations (theta_i = i pi /(2N), symmetric loading, odd n only):

    sum_n A_n sin(n theta_i) [ mu_i n + sin(theta_i) ] = mu_i alpha sin(theta_i),
    mu_i = a0 c(theta_i) / (4 B)

C_L = pi AR A_1. Valid for large aspect ratio (no chordwise loading, no sweep): used only for
unswept wings with AR >= ~6 and compared as AR -> large. (Anderson, Fundamentals of Aerodynamics,
Sect. 5.3; Glauert 1926 -- textbook theory, implemented independently of the VLM code.)
"""
from __future__ import annotations

import numpy as np


def lifting_line_CLalpha(span: float, chord_fn, n_terms: int = 60, a0: float = 2 * np.pi, beta: float = 1.0) -> dict:
    """C_L/alpha [1/rad] for a symmetric unswept wing. chord_fn(y) gives the chord [m] at |y|.
    Compressibility: Prandtl-Glauert on the section lift slope (a0/beta) and stretched geometry is
    NOT applied (lifting-line with a0/beta, the classical first-order correction)."""
    N = n_terms
    th = np.arange(1, N + 1) * np.pi / (2 * N)                 # (0, pi/2]
    y = 0.5 * span * np.cos(th)
    c = chord_fn(np.abs(y))
    mu = (a0 / beta) * c / (4 * span)
    n = 2 * np.arange(N) + 1
    S = np.sin(np.outer(th, n))
    M = S * (mu[:, None] * n[None, :] + np.sin(th)[:, None])
    rhs = mu * np.sin(th)
    A = np.linalg.solve(M, rhs)
    area = 2 * np.trapezoid(chord_fn(np.linspace(0, span / 2, 4001)), np.linspace(0, span / 2, 4001))
    AR = span**2 / area
    delta = np.sum(n[1:] * (A[1:] / A[0]) ** 2)
    return {"CLalpha": np.pi * AR * A[0], "AR": AR, "e_span": 1 / (1 + delta), "A": A}
