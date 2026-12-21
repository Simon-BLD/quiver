"""Three-DOF typical section: plunge h, pitch alpha, aileron beta (NACA 496 / NACA 741).

Equations of motion (NACA 496 p. 9, page image verified), Theodorsen convention (h down):

    alpha: I_a a_dd + (I_b + b(c-a) S_b) b_dd + S_a h_dd + C_a alpha        = M_alpha
    beta : (I_b + b(c-a) S_b) a_dd + I_b b_dd + S_b h_dd + C_b beta          = M_beta
    h    : S_a a_dd + S_b b_dd + M h_dd + C_h h                              = P

with S_a = M x_a b, I_a = M r_a^2 b^2, S_b = M x_b b, I_b = M r_b^2 b^2 (x_b, r_b referred to the
hinge c, "reduced" by the TOTAL wing mass M; NACA 741 App. A notation), C_a = I_a w_a^2,
C_b = I_b w_b^2, C_h = M w_h^2. In q = [h, alpha, beta]:

    M_s = [[M, S_a, S_b], [S_a, I_a, I_b + b(c-a)S_b], [S_b, I_b + b(c-a)S_b, I_b]],  K_s = diag(C_h, C_a, C_b)

Kinetic-energy origin: an aileron point at distance x_p aft of the hinge moves down by
h + (b(c-a) + x_p) alpha + x_p beta, which yields exactly this M_s (tested).

NACA 741 additions (TP-20230010473 App. B, Eqs. B6-B7):
* structural damping: stiffness terms multiplied by (1 + i g_h), (1 + i g_alpha), (1 + i g_beta);
* partial-span aileron coefficient xi: multiplies the WHOLE (alpha, beta) and (h, beta) entries
  of the flutter matrix (structural inertia and aerodynamics), i.e. the torsion moment and the
  vertical force due to aileron motion. xi = 1 is the plain NACA 496 system.

The h-sign conversion re-uses typical_section.convention_transform (single place, CLAUDE.md §3).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import block_diag

from .aero_3dof import Theodorsen3DOF
from .aeroelastic_system import AeroelasticSystem
from .typical_section import Convention, convention_transform

DOF_NAMES = ("h", "alpha", "beta")


@dataclass(frozen=True)
class TypicalSection3:
    b: float              # semichord [m]
    a: float              # EA aft of midchord [semichords]
    c: float              # hinge aft of midchord [semichords]
    x_alpha: float        # wing-aileron c.g. aft of EA [semichords]
    r_alpha_sq: float     # I_alpha/(M b^2)
    x_beta: float         # S_beta/(M b), aileron c.g. aft of hinge, reduced by total mass
    r_beta_sq: float      # I_beta/(M b^2)
    omega_h: float        # [rad/s]
    omega_alpha: float    # [rad/s]
    omega_beta: float     # [rad/s]
    m: float              # total mass per span M [kg/m]
    g_h: float = 0.0
    g_alpha: float = 0.0
    g_beta: float = 0.0
    xi: float = 1.0       # partial-span aileron coefficient (NACA 741)

    def __post_init__(self) -> None:
        if not (self.b > 0 and self.m > 0 and self.r_alpha_sq > 0 and self.r_beta_sq > 0):
            raise ValueError("b, m, r_alpha^2, r_beta^2 must be positive")
        if not (self.omega_h > 0 and self.omega_alpha > 0 and self.omega_beta > 0):
            raise ValueError("uncoupled frequencies must be positive")
        if not self.a < self.c <= 1.0:
            raise ValueError("hinge c must lie aft of the elastic axis a and within the chord")

    @classmethod
    def from_kappa(cls, *, kappa: float, rho: float, **kw) -> "TypicalSection3":
        """Build from the NACA mass ratio kappa = pi rho b^2 / M."""
        m = np.pi * rho * kw["b"] ** 2 / kappa
        return cls(m=m, **kw)

    @property
    def S_alpha(self) -> float:
        return self.m * self.x_alpha * self.b

    @property
    def I_alpha(self) -> float:
        return self.m * self.r_alpha_sq * self.b**2

    @property
    def S_beta(self) -> float:
        return self.m * self.x_beta * self.b

    @property
    def I_beta(self) -> float:
        return self.m * self.r_beta_sq * self.b**2

    @property
    def coupling_alpha_beta(self) -> float:
        """I_beta + b (c - a) S_beta [kg m]."""
        return self.I_beta + self.b * (self.c - self.a) * self.S_beta


def _T3(convention: Convention) -> NDArray[np.float64]:
    return block_diag(convention_transform(convention), 1.0)


def mass_matrix(sec: TypicalSection3, convention: Convention = "project") -> NDArray[np.float64]:
    """Symmetric structural mass matrix (xi NOT applied; see flutter system)."""
    Mt = np.array([[sec.m, sec.S_alpha, sec.S_beta],
                   [sec.S_alpha, sec.I_alpha, sec.coupling_alpha_beta],
                   [sec.S_beta, sec.coupling_alpha_beta, sec.I_beta]])
    T = _T3(convention)
    return T @ Mt @ T


def stiffness_matrix(sec: TypicalSection3, convention: Convention = "project") -> NDArray[np.float64]:
    Kt = np.diag([sec.m * sec.omega_h**2, sec.I_alpha * sec.omega_alpha**2, sec.I_beta * sec.omega_beta**2])
    T = _T3(convention)
    return T @ Kt @ T


def damping_factors(sec: TypicalSection3) -> NDArray[np.float64]:
    return np.array([sec.g_h, sec.g_alpha, sec.g_beta])


def xi_mask(sec: TypicalSection3) -> NDArray[np.float64]:
    """Element-wise factor applied to M and Q: xi on (alpha, beta) and (h, beta), 1 elsewhere."""
    S = np.ones((3, 3))
    S[1, 2] = sec.xi
    S[0, 2] = sec.xi
    return S


def in_vacuo_frequencies(sec: TypicalSection3, dofs: Sequence[str] = DOF_NAMES) -> NDArray[np.float64]:
    from scipy.linalg import eigh
    idx = [DOF_NAMES.index(d) for d in dofs]
    M = mass_matrix(sec)[np.ix_(idx, idx)]
    K = stiffness_matrix(sec)[np.ix_(idx, idx)]
    return np.sqrt(eigh(K, M, eigvals_only=True))


def system_3dof(sec: TypicalSection3, rho: float, convention: Convention = "project",
                dofs: Sequence[str] = DOF_NAMES, c_func: Callable[[float], complex] | None = None) -> AeroelasticSystem:
    """AeroelasticSystem for the selected DOFs (others locked), usable by k_method / pk_solver.

    * K_hyst = K_s diag(1 + i g)  (NACA 741 B6); B = equivalent viscous diag(g w M_ii) (formulation §1.4)
    * xi multiplies M_s and Q in the (alpha, beta), (h, beta) entries (NACA 741 B7). For xi != 1 the
      mass matrix is non-symmetric; the symmetric M_s is used as tracking weight W.
    * c_func(k) optionally replaces Theodorsen's C(k) (e.g. a rational approximation C_hat(ik)).
    """
    idx = [DOF_NAMES.index(d) for d in dofs]
    ix = np.ix_(idx, idx)
    T = _T3(convention)
    S = xi_mask(sec)
    aero = Theodorsen3DOF(sec.b, sec.a, sec.c, rho)
    Ms = mass_matrix(sec, convention)
    Ks = stiffness_matrix(sec, convention)
    g = damping_factors(sec)
    w_unc = np.array([sec.omega_h, sec.omega_alpha, sec.omega_beta])
    B = np.diag(g * w_unc * np.diag(Ms))
    K_hyst = Ks * (1 + 1j * g)[None, :]           # diagonal K: column scaling == diag(1+ig)

    def Q(k: float) -> NDArray[np.complex128]:
        cc = None if c_func is None else c_func(k)
        return ((T @ aero.q_matrix(k, C=cc) @ T) * S)[ix]

    names = {"h": "h_up" if convention == "project" else "h_down", "alpha": "alpha", "beta": "beta"}
    return AeroelasticSystem(M=(Ms * S)[ix], B=B[ix], K=Ks[ix], K_hyst=K_hyst[ix].astype(np.complex128), Q=Q,
                             b_ref=sec.b, rho=rho, dof_names=tuple(names[d] for d in dofs),
                             dof_units=tuple("m" if d == "h" else "rad" for d in dofs), W=Ms[ix],
                             metadata={"model": "typical_section_3dof", "dofs": tuple(dofs),
                                       "convention": convention, "section": sec.__dict__.copy(), "rho": rho})
