"""Orthotropic material definitions for the M3 structural models (formulation §1; structural_fem_methodology §4).

Engineering constants in the material axes (1, 2, 3) with CalculiX's convention (*ELASTIC, TYPE=ENGINEERING CONSTANTS):
E1, E2, E3 [Pa]; nu12, nu13, nu23 = MAJOR ratios, nu_ij = -eps_j / eps_i under uniaxial sigma_i; G12, G13, G23 [Pa].
Reciprocity nu_ji = nu_ij E_j / E_i.

Compliance (Voigt order 11, 22, 33, 23, 13, 12; engineering shear strains):

    S = [[ 1/E1, -nu21/E2, -nu31/E3, 0, 0, 0], [-nu12/E1, 1/E2, -nu32/E3, ...], ..., diag(1/G23, 1/G13, 1/G12)]

A constitutive matrix is admissible iff S (equivalently C = S^-1) is symmetric positive definite: all moduli > 0 and
the 3x3 normal block positive definite (|nu_ij| < sqrt(E_i/E_j), 1 - nu12 nu21 - nu23 nu32 - nu13 nu31 - 2 nu21 nu32 nu13 > 0).

Wood notation (ANC-18 Table 2-5, Jenkin): L (grain), R (radial), T (tangential); mu_LR = -eps_R/eps_L under sigma_L,
i.e. the MAJOR ratio nu_LR. The M3 material axes are 1 = L (grain), 2 = in-plane transverse, 3 = plate normal; whether R or T
lies in the plane of the plate is unknown for the laminated models (ASM, varied in the sensitivity study).
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
REGISTER = ROOT / "data" / "benchmark_register.csv"


@dataclass(frozen=True)
class Orthotropic:
    E1: float
    E2: float
    E3: float
    nu12: float
    nu13: float
    nu23: float
    G12: float
    G13: float
    G23: float
    label: str = ""

    def compliance(self) -> np.ndarray:
        E1, E2, E3 = self.E1, self.E2, self.E3
        S = np.zeros((6, 6))
        S[0, 0], S[1, 1], S[2, 2] = 1 / E1, 1 / E2, 1 / E3
        S[0, 1] = S[1, 0] = -self.nu12 / E1
        S[0, 2] = S[2, 0] = -self.nu13 / E1
        S[1, 2] = S[2, 1] = -self.nu23 / E2
        S[3, 3], S[4, 4], S[5, 5] = 1 / self.G23, 1 / self.G13, 1 / self.G12
        return S

    def stiffness(self) -> np.ndarray:
        return np.linalg.inv(self.compliance())

    def min_eigenvalue_ratio(self) -> float:
        """Smallest eigenvalue of the stiffness matrix divided by the largest (> 0 iff admissible)."""
        w = np.linalg.eigvalsh(self.stiffness())
        return float(w.min() / w.max())

    def is_admissible(self) -> bool:
        if min(self.E1, self.E2, self.E3, self.G12, self.G13, self.G23) <= 0:
            return False
        return bool(np.all(np.linalg.eigvalsh(self.compliance()) > 0))

    def minor(self) -> dict:
        """Reciprocal (minor) Poisson ratios nu21, nu31, nu32."""
        return {"nu21": self.nu12 * self.E2 / self.E1, "nu31": self.nu13 * self.E3 / self.E1,
                "nu32": self.nu23 * self.E3 / self.E2}

    def scaled(self, **f) -> "Orthotropic":
        return replace(self, **{k: getattr(self, k) * v for k, v in f.items()})

    def as_dict(self) -> dict:
        return asdict(self)


def plane_stress_Q(m: Orthotropic) -> np.ndarray:
    """Reduced (plane-stress) stiffness in material axes, order (11, 22, 12) [Pa]."""
    nu21 = m.nu12 * m.E2 / m.E1
    d = 1 - m.nu12 * nu21
    return np.array([[m.E1 / d, m.nu12 * m.E2 / d, 0], [m.nu12 * m.E2 / d, m.E2 / d, 0], [0, 0, m.G12]])


def register_value(entry_id: str) -> float:
    with open(REGISTER, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["id"] == entry_id:
                return float(r["value_SI"] or r["value"])
    raise KeyError(entry_id)


def jenkin_mahogany() -> dict:
    """ANC-18 Table 2-5 mahogany ratios (Jenkin; register M13a-M13m, REF)."""
    keys = ("specific_gravity", "moisture_content", "E_T_over_E_L", "E_R_over_E_L", "G_LR_over_E_L", "G_LT_over_E_L",
            "G_RT_over_E_L", "mu_LR", "mu_LT", "mu_RT", "mu_TR", "mu_RL", "mu_TL")
    return {k: register_value(f"M13{'abcdefghijklm'[i]}") for i, k in enumerate(keys)}


def nasa_weakened3() -> dict:
    """TM-100492 effective constants of weakened model 3 (CAL): E along grain, G, nu (register M01-M03)."""
    return {"E": register_value("M01"), "G": register_value("M02"), "nu": register_value("M03")}


def wood_orthotropic(E_L: float, in_plane: str = "R", G_inplane: float | None = None, label: str = "") -> Orthotropic:
    """3-D orthotropic mahogany with axes 1 = L, 2 = in-plane transverse (R or T), 3 = normal (the other one).

    All ratios from Jenkin (M13). ``G_inplane`` overrides G12 (= G_L,in-plane), e.g. by an identified effective value.
    Major Poisson ratios in the (1, 2, 3) ordering are taken from the Jenkin table directly (mu_L2, mu_L3, mu_23)."""
    j = jenkin_mahogany()
    out = "T" if in_plane == "R" else "R"
    E = {"L": E_L, "R": j["E_R_over_E_L"] * E_L, "T": j["E_T_over_E_L"] * E_L}
    G = {"LR": j["G_LR_over_E_L"] * E_L, "LT": j["G_LT_over_E_L"] * E_L, "RT": j["G_RT_over_E_L"] * E_L}
    mu = {("L", "R"): j["mu_LR"], ("L", "T"): j["mu_LT"], ("R", "T"): j["mu_RT"], ("T", "R"): j["mu_TR"]}
    g12 = G["L" + in_plane] if G_inplane is None else G_inplane
    return Orthotropic(E1=E["L"], E2=E[in_plane], E3=E[out], nu12=mu[("L", in_plane)], nu13=mu[("L", out)],
                       nu23=mu[(in_plane, out)], G12=g12, G13=G["L" + out], G23=G["RT"],
                       label=label or f"mahogany (Jenkin ratios), 2 = {in_plane}")
