"""Theodorsen's aileron constants T1 ... T14 (NACA 496 p. 5, "Constants").

c : aileron hinge position aft of midchord [semichords], -1 <= c <= 1
a : elastic-axis position aft of midchord [semichords] (only T9, T13, T14 depend on a)

Transcribed from the NACA 496 page image (TP-2015-218765 App. A, PDF p. 36). T1-T8, T10-T12 agree
with the published Matlab code of TP-2015-218765 App. B (PDF p. 59); T9, T13, T14 are taken
from the page (they are eliminated in Perry's nondimensional form, see NACA 496 p. 10).
"""
from __future__ import annotations

import numpy as np


def t_constants(c: float, a: float) -> dict[str, float]:
    """Return {'T1': ..., ..., 'T14': ..., 'p': ...} for hinge c and elastic axis a."""
    if not -1.0 <= c <= 1.0:
        raise ValueError("hinge position c must lie in [-1, 1] semichords")
    s = np.sqrt(1.0 - c * c)          # sqrt(1 - c^2)
    ac = np.arccos(c)                 # cos^-1 c
    T = {}
    T["T1"] = -s * (2 + c * c) / 3 + c * ac
    T["T2"] = c * (1 - c * c) - s * (1 + c * c) * ac + c * ac**2
    T["T3"] = -(1 / 8 + c * c) * ac**2 + 0.25 * c * s * ac * (7 + 2 * c * c) - (1 - c * c) * (5 * c * c + 4) / 8
    T["T4"] = -ac + c * s
    T["T5"] = -(1 - c * c) - ac**2 + 2 * c * s * ac
    T["T6"] = T["T2"]
    T["T7"] = -(1 / 8 + c * c) * ac + c * s * (7 + 2 * c * c) / 8
    T["T8"] = -s * (2 * c * c + 1) / 3 + c * ac
    p = -(s**3) / 3
    T["p"] = p
    T["T9"] = 0.5 * (-p + a * T["T4"])
    T["T10"] = s + ac
    T["T11"] = ac * (1 - 2 * c) + s * (2 - c)
    T["T12"] = s * (2 + c) - ac * (2 * c + 1)
    T["T13"] = 0.5 * (-T["T7"] - (c - a) * T["T1"])
    T["T14"] = 1 / 16 + 0.5 * a * c
    return {k: float(v) for k, v in T.items()}
