"""Effective moduli of the weakened 2.5-ft model from its MEASURED static stiffness (Model B, M3).

Data: TN D-1616 Fig. 8 (EI) and Fig. 9 (GJ), 9 stations each, digitised in M1 (DIG, register P08/P09).
Section model (same as M1 §9, tools/m1/stiffness_plausibility.py): solid NACA 65A004 section normal to the elastic
axis (sweep Lambda_ea = 43.15 deg, G17), streamwise chord c(y) at y = eta s, normal chord c_n = c cos(Lambda_ea),
thickness unchanged:

    EI_sec(E) = E int t^3/12 dx_n,   GJ_sec(G) = G (1/3) int t^3 dx_n      (thin solid section, St Venant)

Effective E (resp. G) = median over stations of EI_meas / EI_sec(1) (resp. GJ). Spread: inter-quartile range and
full range of the station values. Classification: DER from EXP/DIG -- independent of the NASA FE calibration and of
any modal or flutter data. Indicative: thin-section beam idealisation of a perforated, swept plate (OI-06).
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from .geometry import Airfoil, Planform

ROOT = Path(__file__).resolve().parents[3]


def _read(fname):
    with open(ROOT / "data" / "digitized" / fname, encoding="utf-8") as fh:
        rows = [r for r in csv.reader(fh) if r and not r[0].startswith("#")]
    hdr = rows[0]
    return [dict(zip(hdr, r)) for r in rows[1:]]


def section_integral_t3(y: float, pf: Planform, lam_ea_deg: float, n: int = 4001) -> float:
    """int t^3 dx_n [m^4] over the section normal to the elastic axis at span station y [m]."""
    af = Airfoil()
    xi = np.linspace(0, 1, n)
    c = float(pf.chord(y))
    t = 2 * af.half_thickness(xi) * c
    return float(np.trapezoid(t**3, xi) * c * math.cos(math.radians(lam_ea_deg)))


def effective_moduli(lam_ea_deg: float | None = None) -> dict:
    from .materials import register_value
    lam = register_value("G17") if lam_ea_deg is None else lam_ea_deg
    pf = Planform()
    out = {}
    for key, fname, fac in (("E", "tnd1616_fig8_EI_weakened_2p5ft.csv", 1 / 12), ("G", "tnd1616_fig9_GJ_weakened_2p5ft.csv", 1 / 3)):
        st = []
        for r in _read(fname):
            eta = float(r["eta"])
            meas = float(r["value_SI_N_m2"])
            st.append((eta, meas / (fac * section_integral_t3(eta * pf.s, pf, lam))))
        v = np.array([s[1] for s in st])
        out[key] = {"median": float(np.median(v)), "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75)),
                    "min": float(v.min()), "max": float(v.max()), "stations": st}
    out["lambda_ea_deg"] = lam
    return out
