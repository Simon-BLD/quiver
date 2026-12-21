"""Structural model of the 2-DOF (plunge-pitch) typical section, per unit span.

Formulation doc §2.1-2.2, Eq. (2.1). Notation of NACA 496 (pp. 9-10).

Geometry and sign conventions
-----------------------------
* Chord 2b; x measured aft from midchord in semichords. Elastic axis (EA, reference axis
  of the DOFs) at x = a; c.g. at x = a + x_alpha (x_alpha > 0: c.g. aft of EA).
* alpha: pitch about the EA, positive nose-up (LE up)       [rad]
* h    : plunge of the EA
    - Theodorsen convention ("theodorsen"): h positive DOWN  [m]   (NACA 496 Fig. 2)
    - project convention    ("project")   : h_up = -h, positive UP (+z)  [m]
  The two are related by q_project = T q_theodorsen, T = diag(-1, 1). This transformation
  is implemented ONCE, in :func:`convention_transform` (CLAUDE.md §3).

Energy derivation (Theodorsen convention)
-----------------------------------------
A point at distance x_p (m) aft of the EA moves DOWN by w_d = h + x_p alpha (nose-up
rotation moves aft points down). With mass per span m, static moment S_alpha = m x_alpha b
and inertia about the EA I_alpha = m r_alpha^2 b^2:

    T = 1/2 * int (h_dot + x_p alpha_dot)^2 dm
      = 1/2 m h_dot^2 + S_alpha h_dot alpha_dot + 1/2 I_alpha alpha_dot^2
    U = 1/2 K_h h^2 + 1/2 K_alpha alpha^2,   K_h = m omega_h^2,  K_alpha = I_alpha omega_alpha^2

so  M_s = [[m, S_alpha], [S_alpha, I_alpha]],  K_s = diag(K_h, K_alpha).  (Eq. 2.1)
Bending-torsion coupling is inertial (through x_alpha); the springs act at the EA, so there
is no elastic coupling. omega_h, omega_alpha are the UNCOUPLED frequencies (NACA 496 p. 10).

Units: M_s = [[kg/m, kg], [kg, kg m]]; K_s = [[N/m^2, -], [-, N m/m/rad]] (per unit span),
i.e. generalized forces [N/m, N m/m] for q = [m, rad].
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Convention = Literal["project", "theodorsen"]


@dataclass(frozen=True)
class TypicalSection:
    """Physical data of the 2-DOF section (per unit span), SI units.

    Attributes
    ----------
    b : semichord [m]
    a : EA position aft of midchord [semichords]
    x_alpha : c.g. aft of EA [semichords]
    r_alpha_sq : squared radius of gyration about EA [semichords^2]
    omega_h : uncoupled plunge frequency sqrt(K_h/m) [rad/s]
    omega_alpha : uncoupled pitch frequency sqrt(K_alpha/I_alpha) [rad/s]
    m : mass per unit span [kg/m]
    g_h, g_alpha : structural (hysteretic) damping coefficients [-] (formulation §1.4)
    """

    b: float
    a: float
    x_alpha: float
    r_alpha_sq: float
    omega_h: float
    omega_alpha: float
    m: float
    g_h: float = 0.0
    g_alpha: float = 0.0

    def __post_init__(self) -> None:
        if not (self.b > 0 and self.m > 0 and self.r_alpha_sq > 0):
            raise ValueError("b, m and r_alpha_sq must be positive")
        if not (self.omega_h > 0 and self.omega_alpha > 0):
            raise ValueError("uncoupled frequencies must be positive")
        if self.r_alpha_sq <= self.x_alpha**2:
            # I_alpha = I_cg + m (x_alpha b)^2 requires r_alpha^2 > x_alpha^2 (I_cg > 0)
            raise ValueError("r_alpha^2 must exceed x_alpha^2 (positive inertia about the c.g.)")

    # ---------------------------------------------------------------- derived quantities
    @property
    def S_alpha(self) -> float:
        """Static moment about the EA, m x_alpha b [kg] (per unit span: kg m / m)."""
        return self.m * self.x_alpha * self.b

    @property
    def I_alpha(self) -> float:
        """Mass moment of inertia about the EA, m r_alpha^2 b^2 [kg m]."""
        return self.m * self.r_alpha_sq * self.b**2

    @property
    def K_h(self) -> float:
        """Plunge spring stiffness per span, m omega_h^2 [N/m^2]."""
        return self.m * self.omega_h**2

    @property
    def K_alpha(self) -> float:
        """Pitch spring stiffness per span, I_alpha omega_alpha^2 [N m/(m rad)]."""
        return self.I_alpha * self.omega_alpha**2

    def mass_ratio_kappa(self, rho: float) -> float:
        """NACA 496 kappa = pi rho b^2 / m [-] (inverse of mu)."""
        return np.pi * rho * self.b**2 / self.m

    @classmethod
    def from_kappa(cls, *, b: float, a: float, x_alpha: float, r_alpha_sq: float, omega_h: float,
                   omega_alpha: float, kappa: float, rho: float, g_h: float = 0.0,
                   g_alpha: float = 0.0) -> "TypicalSection":
        """Build from the NACA 496 mass ratio kappa = pi rho b^2/m and a density rho [kg/m^3]."""
        if not (kappa > 0 and rho > 0):
            raise ValueError("kappa and rho must be positive")
        m = np.pi * rho * b**2 / kappa
        return cls(b=b, a=a, x_alpha=x_alpha, r_alpha_sq=r_alpha_sq, omega_h=omega_h,
                   omega_alpha=omega_alpha, m=m, g_h=g_h, g_alpha=g_alpha)


def convention_transform(convention: Convention) -> NDArray[np.float64]:
    """Matrix T with q_convention = T q_theodorsen. The ONLY place where h-sign conversion occurs.

    * "theodorsen": T = I (h positive down)
    * "project"   : T = diag(-1, 1) (h_up = -h, positive +z)

    A matrix A_T acting on Theodorsen coordinates maps to T A_T T (T = T^-1 = T^T).
    """
    if convention == "theodorsen":
        return np.eye(2)
    if convention == "project":
        return np.diag([-1.0, 1.0])
    raise ValueError(f"unknown convention {convention!r}")


def _to(conv: Convention, A: NDArray) -> NDArray:
    T = convention_transform(conv)
    return T @ A @ T


def mass_matrix(sec: TypicalSection, convention: Convention = "project") -> NDArray[np.float64]:
    """Structural mass matrix M_s (Eq. 2.1). Units [[kg/m, kg], [kg, kg m]] per unit span."""
    Mt = np.array([[sec.m, sec.S_alpha], [sec.S_alpha, sec.I_alpha]], dtype=float)
    return _to(convention, Mt)


def stiffness_matrix(sec: TypicalSection, convention: Convention = "project") -> NDArray[np.float64]:
    """Structural stiffness K_s = diag(K_h, K_alpha) (Eq. 2.1); invariant under the h sign flip."""
    Kt = np.diag([sec.K_h, sec.K_alpha]).astype(float)
    return _to(convention, Kt)


def hysteretic_stiffness(sec: TypicalSection, convention: Convention = "project") -> NDArray[np.complex128]:
    """Complex stiffness K_s (1 + i g) per DOF, for the k-method (formulation §1.4)."""
    Kt = np.diag([sec.K_h * (1 + 1j * sec.g_h), sec.K_alpha * (1 + 1j * sec.g_alpha)])
    return _to(convention, Kt).astype(np.complex128)


def viscous_damping_matrix(sec: TypicalSection, convention: Convention = "project") -> NDArray[np.float64]:
    """Equivalent viscous damping for the p-k method, Eq. (1.4) applied per uncoupled DOF:

    B_s = diag(g_h m omega_h, g_alpha I_alpha omega_alpha)  [[kg/(m s), -], [-, kg m/s]].
    Equals the hysteretic dissipation per cycle at the uncoupled frequency (zeta = g/2).
    """
    Bt = np.diag([sec.g_h * sec.m * sec.omega_h, sec.g_alpha * sec.I_alpha * sec.omega_alpha]).astype(float)
    return _to(convention, Bt)


def in_vacuo_frequencies(sec: TypicalSection) -> NDArray[np.float64]:
    """Closed-form coupled in-vacuo natural frequencies [rad/s], ascending.

    det(K_s - omega^2 M_s) = 0 with M_s, K_s of Eq. (2.1):
        (m I_alpha - S_alpha^2) omega^4 - (m K_alpha + I_alpha K_h) omega^2 + K_h K_alpha = 0
    """
    A = sec.m * sec.I_alpha - sec.S_alpha**2
    B = -(sec.m * sec.K_alpha + sec.I_alpha * sec.K_h)
    C = sec.K_h * sec.K_alpha
    disc = B * B - 4 * A * C
    # numerically stable quadratic roots (both positive)
    qroot = -0.5 * (B - np.sqrt(disc))  # B < 0 -> q > 0
    w2 = np.sort(np.array([qroot / A, C / qroot]))
    return np.sqrt(w2)
