"""Loaders for verification cases stored in data/ (no benchmark numbers in code, CLAUDE.md §5)."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .typical_section import TypicalSection

ROOT = Path(__file__).resolve().parents[2]
TP2015_CASE = ROOT / "data" / "processed" / "typical_section" / "tp2015_standard_case_si.json"
NACA496_TABLE2 = ROOT / "data" / "raw" / "naca496_table2_theodorsen.csv"


@dataclass(frozen=True)
class TypicalSectionCase:
    case_id: str
    section: TypicalSection
    rho: float
    kappa: float
    reference: dict
    raw: dict


def load_tp2015_standard_case(path: Path = TP2015_CASE, rho: float | None = None) -> TypicalSectionCase:
    """NACA 496 standard case, subcase 1 (TP-2015-218765 App. C), in SI.

    ``rho`` [kg/m^3] overrides the stored ASM density; the mass per span is then recomputed
    from kappa so that the nondimensional problem is unchanged.
    """
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    s = d["section"]
    rho_ = s["rho_kg_m3"] if rho is None else float(rho)
    sec = TypicalSection.from_kappa(b=s["b_m"], a=s["a"], x_alpha=s["x_alpha"], r_alpha_sq=s["r_alpha_sq"],
                                    omega_h=s["omega_h_rad_s"], omega_alpha=s["omega_alpha_rad_s"],
                                    kappa=s["kappa"], rho=rho_, g_h=s["g_h"], g_alpha=s["g_alpha"])
    return TypicalSectionCase(case_id=d["case_id"], section=sec, rho=rho_, kappa=s["kappa"],
                              reference=d["reference_results"], raw=d)


def load_naca496_table2(path: Path = NACA496_TABLE2) -> dict[str, np.ndarray]:
    """NACA 496 Table II (Bessel functions and F, -G) as float arrays; blanks -> NaN.

    Columns: k, inv_k, J0, J1, Y0, Y1, F, minus_G; plus 'flag' (str array, 'SA-02' marks
    documented source errors).
    """
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out: dict[str, np.ndarray] = {}
    for col in ("k", "inv_k", "J0", "J1", "Y0", "Y1", "F", "minus_G"):
        out[col] = np.array([float(r[col]) if r[col] not in ("",) else np.nan for r in rows])
    out["flag"] = np.array([r["flag"] for r in rows])
    return out


# ---------------------------------------------------------------- M2b: 3-DOF cases
TP2015_3DOF = ROOT / "data" / "processed" / "typical_section" / "tp2015_3dof_cases_si.json"
NACA741_FIG3 = ROOT / "data" / "processed" / "typical_section" / "naca741_fig3_case.json"
NACA741_FIG3_DIG = ROOT / "data" / "digitized" / "tp20230010473_fig3_recomputed.csv"


def load_tp2015_3dof_case(name: str, path: Path = TP2015_3DOF, rho: float | None = None):
    """(TypicalSection3, dofs, reference list) for 'standard_3dof', 'subcase2_aileron_flexure'
    or 'subcase3_torsion_aileron' (TP-2015-218765 App. D)."""
    from .typical_section_3dof import TypicalSection3
    with open(path, encoding="utf-8") as fh:
        c = json.load(fh)["cases"][name]
    rho_ = c["rho_kg_m3"] if rho is None else float(rho)
    sec = TypicalSection3.from_kappa(kappa=c["kappa"], rho=rho_, b=c["b_m"], a=c["a"], c=c["c"],
                                     x_alpha=c["x_alpha"], r_alpha_sq=c["r_alpha_sq"], x_beta=c["x_beta"],
                                     r_beta_sq=c["r_beta_sq"], omega_h=c["omega_h"],
                                     omega_alpha=c["omega_alpha"], omega_beta=c["omega_beta"])
    return sec, tuple(c["dofs"]), c["reference"], rho_


def load_naca741_fig3_case(g_alpha: float = 0.0, g_beta: float = 0.0, g_h: float = 0.0,
                           omega_alpha: float | None = None, b: float | None = None, path: Path = NACA741_FIG3):
    """(TypicalSection3, rho) for NACA 741 Fig. 3 with the given structural damping.
    omega_alpha and b are free scales (ASM); v/(b w_alpha) does not depend on them."""
    from .typical_section_3dof import TypicalSection3
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    n, f = d["nondimensional"], d["free_scales_ASM"]
    wa = f["omega_alpha_rad_s"] if omega_alpha is None else omega_alpha
    bb = f["b_m"] if b is None else b
    sec = TypicalSection3.from_kappa(kappa=n["kappa"], rho=f["rho_kg_m3"], b=bb, a=n["a"], c=n["c"],
                                     x_alpha=n["x_alpha"], r_alpha_sq=n["r_alpha_sq"], x_beta=n["x_beta"],
                                     r_beta_sq=n["r_beta_sq"], omega_alpha=wa,
                                     omega_beta=n["omega_beta_over_alpha"] * wa,
                                     omega_h=n["omega_h_over_alpha"] * wa, g_alpha=g_alpha, g_beta=g_beta,
                                     g_h=g_h, xi=n["xi"])
    return sec, f["rho_kg_m3"]


def load_naca741_fig3_digitised(path: Path = NACA741_FIG3_DIG, accepted_only: bool = True) -> list[dict]:
    """Digitised recomputed symbols (DIG): dicts with curve, g (float), v_bw (float), passes A/B."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(line for line in fh if not line.startswith("#")))
    out = []
    for r in rows:
        if accepted_only and r["accepted"] != "True":
            continue
        out.append({"curve": r["curve"], "g": float(r["g_nominal"]), "v_bw": float(r["v_bw"]),
                    "v_bw_A": float(r["v_bw_passA"]), "v_bw_B": float(r["v_bw_passB"])})
    return out
