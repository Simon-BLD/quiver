"""Flight / wind-tunnel conditions and similarity parameters for AGARD 445.6 (M6, OI-13; formulation §4.3, §5).

Relations (SI):   V = M a,   q = rho V^2 / 2,   a = sqrt(gamma R T)  (not needed: a is implied by V/M),
                  k = omega b_ref / V,   mu_bar = m_bar / (rho v),   FSI = V / (b_s omega_alpha sqrt(mu_bar)).

Three flutter-solution conventions are distinguished (OI-13):

* ``fixed_M_rho``: Mach number AND density fixed at the test values, V swept; Q(M, k) at the test M.
  The solution V_f implies a speed of sound a_f = V_f / M which in general differs from the tunnel's;
  the point is "matched" in (M, rho) only. PRIMARY convention (adopted in benchmark_definition §5).
* ``fixed_M_V`` (matched V): Mach number and V = M a_test fixed, density swept (this is how the TDT
  reaches flutter: constant Mach, increasing stagnation pressure). Output rho_f, q_f; matched in (M, V).
* ``fixed_rho_sweep``: density fixed, V swept, Q at ONE Mach number for all V -- a plain velocity sweep
  at fixed aerodynamics (identical to fixed_M_rho in the computation; listed so that V-g diagrams are
  never mistaken for a physical M(V) sweep).

In none of the conventions are tabulated M, V, rho and q combined independently: q is always
rho V^2 / 2 of the quantities actually used (OI-01: tabulated q differs from rho V^2/2 by up to 3.7 %).

Benchmark numbers come from data/benchmark_register.csv (b_s G29, v G28, m_bar P01, gamma T03) and
from the processed TN D-1616 test-point file (M, rho, omega_alpha). ``load_test_conditions`` reads
only the CONDITION columns (M, rho), never the flutter results (blind protocol, M6 §10).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REGISTER = ROOT / "data" / "benchmark_register.csv"
TEST_POINTS = ROOT / "data" / "processed" / "tnd1616_flutter_points_air_weakened_model3.csv"
CONDITION_COLUMNS = ("point", "model", "M", "rho_kg_m3", "omega_alpha_rad_s", "regime", "source")
RESULT_COLUMNS = ("V_m_s", "f_f_Hz", "omega_f_rad_s", "q_Pa", "q_half_rho_V2_Pa", "flutter_speed_index",
                  "omega_ratio", "k_root_semichord")


def _register_si(entry_id: str) -> float:
    with open(REGISTER, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["id"] == entry_id:
                return float(r["value_SI"])
    raise KeyError(entry_id)


@dataclass(frozen=True)
class AGARDSimilarity:
    """Constants of the TN D-1616 similarity parameters (weakened model 3)."""

    b_s: float            # [m] root semichord used in the index and in k (G29)
    v_frustum: float      # [m^3] frustum volume in mu_bar (G28)
    m_bar: float          # [kg] panel mass (P01, EXP)
    omega_alpha: float    # [rad/s] measured torsion frequency (TN D-1616, EXP)
    gamma_air: float      # [-] (T03)

    def mass_ratio(self, rho: float) -> float:
        """mu_bar = m_bar / (rho v) [-]."""
        return self.m_bar / (rho * self.v_frustum)

    def flutter_speed_index(self, V: float, rho: float) -> float:
        """FSI = V / (b_s omega_alpha sqrt(mu_bar)) [-] (formulation §5)."""
        return V / (self.b_s * self.omega_alpha * np.sqrt(self.mass_ratio(rho)))

    def frequency_ratio(self, omega: float) -> float:
        return omega / self.omega_alpha


def dynamic_pressure(rho: float, V: float) -> float:
    """q = rho V^2 / 2 [Pa]; rho [kg/m^3], V [m/s]."""
    return 0.5 * rho * V * V


def implied_speed_of_sound(V: float, M: float) -> float:
    """a = V / M [m/s]."""
    return V / M


@dataclass(frozen=True)
class TestCondition:
    point: int
    mach: float
    rho: float              # [kg/m^3] EXP
    regime: str
    source: str


def load_similarity() -> AGARDSimilarity:
    with open(TEST_POINTS, encoding="utf-8") as fh:
        wa = {float(r["omega_alpha_rad_s"]) for r in csv.DictReader(fh) if r["model"] == "3"}
    if len(wa) != 1:
        raise ValueError(f"ambiguous omega_alpha for model 3: {wa}")
    return AGARDSimilarity(b_s=_register_si("G29"), v_frustum=_register_si("G28"), m_bar=_register_si("P01"),
                           omega_alpha=wa.pop(), gamma_air=_register_si("T03"))


def load_test_conditions(points: tuple[int, ...] = (3, 2)) -> list[TestCondition]:
    """Test CONDITIONS (M, rho) of TN D-1616 Table II points (model 3, air). Flutter results are not read."""
    out = []
    with open(TEST_POINTS, encoding="utf-8") as fh:
        rows = {int(r["point"]): {c: r[c] for c in CONDITION_COLUMNS} for r in csv.DictReader(fh)}
    for p in points:
        r = rows[p]
        out.append(TestCondition(point=p, mach=float(r["M"]), rho=float(r["rho_kg_m3"]), regime=r["regime"],
                                 source=r["source"]))
    return out


def load_test_results(points: tuple[int, ...] = (3, 2)) -> list[dict]:
    """Measured flutter RESULTS (EXP/DER columns). Only for the post-freeze comparison (M6 §11)."""
    with open(TEST_POINTS, encoding="utf-8") as fh:
        rows = {int(r["point"]): r for r in csv.DictReader(fh)}
    return [{"point": p, "M": float(rows[p]["M"]), "rho": float(rows[p]["rho_kg_m3"]),
             **{c: float(rows[p][c]) for c in RESULT_COLUMNS}} for p in points]
