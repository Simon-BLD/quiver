"""Solver-agnostic linear aeroelastic system.

Equation of motion (formulation Eqs. 1.3, 2.5, 4.1):

    M q_dd + B q_d + K q = q_inf Q(k) q,    q_inf = rho V^2 / 2,   k = omega b_ref / V

* M, B, K : real n x n structural mass, viscous damping, stiffness (any consistent SI units)
* K_hyst  : complex stiffness K (1 + i g) used by the k-method (formulation §1.4)
* Q(k)    : complex n x n aerodynamic matrix at real reduced frequency k >= 0
* b_ref   : reference length of k [m] (semichord for the typical section; b_s for AGARD)
* rho     : air density [kg/m^3]
* W       : real symmetric positive-definite weighting for eigenvector correlation (default M),
            which makes the correlation independent of DOF units.

The k-method and p-k solvers only use this interface, so the same code is later applied to
modal GAFs Q_hh(M, k) of the 3-D wing (roadmap V7).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from . import aero_2d, typical_section as ts


@dataclass(frozen=True)
class AeroelasticSystem:
    M: NDArray[np.float64]
    B: NDArray[np.float64]
    K: NDArray[np.float64]
    K_hyst: NDArray[np.complex128]
    Q: Callable[[float], NDArray[np.complex128]]
    b_ref: float
    rho: float
    dof_names: tuple[str, ...] = ()
    dof_units: tuple[str, ...] = ()
    W: NDArray[np.float64] | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.M.shape[0]

    @property
    def weight(self) -> NDArray[np.float64]:
        return self.M if self.W is None else self.W

    def q_inf(self, V: float) -> float:
        """Dynamic pressure rho V^2 / 2 [Pa]."""
        return 0.5 * self.rho * V * V

    def flutter_matrix(self, omega: float, V: float, g: float = 0.0) -> NDArray[np.complex128]:
        """Harmonic flutter matrix D = -omega^2 M + (1 + i g) K_hyst - q_inf Q(k) (Eq. 2.5)."""
        k = omega * self.b_ref / V
        return -omega**2 * self.M + (1 + 1j * g) * self.K_hyst - self.q_inf(V) * self.Q(k)


def typical_section_system(sec: ts.TypicalSection, rho: float,
                           convention: ts.Convention = "project") -> AeroelasticSystem:
    """Assemble the 2-DOF typical-section system (Eqs. 2.1-2.3) with Theodorsen Q(k)."""
    def Q(k: float) -> NDArray[np.complex128]:
        return aero_2d.theodorsen_q_matrix(k, sec.b, sec.a, convention)

    hname = "h_up" if convention == "project" else "h_down"
    return AeroelasticSystem(
        M=ts.mass_matrix(sec, convention),
        B=ts.viscous_damping_matrix(sec, convention),
        K=ts.stiffness_matrix(sec, convention),
        K_hyst=ts.hysteretic_stiffness(sec, convention),
        Q=Q,
        b_ref=sec.b,
        rho=rho,
        dof_names=(hname, "alpha"),
        dof_units=("m", "rad"),
        metadata={"model": "typical_section_2dof", "convention": convention, "section": sec.__dict__.copy(),
                  "rho": rho},
    )
