"""Time-domain (finite-state) typical-section model with a rational approximation of C(k).

Purpose: an independent check of the frequency-domain p-k and k-method results (roadmap V1
item 6). The circulatory loads are represented through the 3/4-chord downwash w and a rational
approximation of Theodorsen's function in the dimensionless Laplace variable s_ = p b / V
(Gennaretti Sects. 2.9-2.10, Eqs. 2.42-2.46):

    C_hat(s_) = c0 + sum_j r_j / (s_ + beta_j)          (pole-residue form, c0 = C_hat(inf))

* Jones (Wagner) form   C = 1 - A1 s_/(s_+b1) - A2 s_/(s_+b2):  c0 = 1 - A1 - A2, r_j = A_j b_j
* zero-pole form        C = 1/2 prod(s_+z_i)/prod(s_+p_j):      c0 = 1/2, partial fractions

Lag states y_j = r_j/(s_ + beta_j) w obey  (b/V) dy_j/dt = r_j w - beta_j y_j, and the circulatory
force is d (c0 w + sum_j y_j). With the split aerodynamic operator of aero_3dof

    f = A q_dd + B(V) q_d + K(V) q + d(V) C[w],   w = w0(V).q + w1.q_d

the first-order system z = [q, q_d, y] is

    (M_s - A) q_dd = -(K_s - K - c0 d w0^T) q - (B_s - B - c0 d w1^T) q_d + d sum_j y_j
    dy_j/dt        = (V/b) (r_j (w0.q + w1.q_d) - beta_j y_j)

Its eigenvalues are the exact roots of the rational-approximation model (no p-k assumption).
On the imaginary axis (s_ = ik) the model reproduces the frequency-domain flutter matrix with
C replaced by C_hat(ik) exactly (tested), so:
  * V_f(time domain) - V_f(p-k with C_hat)    = 0 (consistency),
  * V_f(p-k with C_hat) - V_f(p-k with exact C) = approximation error of C_hat,
  * damping differences away from g = 0 between the time-domain model and p-k (both with C_hat)
    measure the p-k (real-k aerodynamics) approximation itself.
Structural damping is viscous (B_s); the partial-span coefficient xi must be 1.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import block_diag, eig

from .aero_3dof import Theodorsen3DOF
from .typical_section import Convention, convention_transform
from .typical_section_3dof import DOF_NAMES, TypicalSection3, mass_matrix, stiffness_matrix

ROOT = Path(__file__).resolve().parents[2]
APPROX_FILE = ROOT / "data" / "raw" / "rational_theodorsen_approximations.csv"


@dataclass(frozen=True)
class RationalC:
    """C_hat(s_) = c0 + sum r_j/(s_ + beta_j), s_ = p b/V (dimensionless Laplace variable)."""

    name: str
    c0: float
    r: tuple[float, ...]
    beta: tuple[float, ...]

    def __call__(self, s_bar: complex | NDArray) -> complex | NDArray:
        s = np.asarray(s_bar, dtype=complex)
        out = self.c0 + sum(rj / (s + bj) for rj, bj in zip(self.r, self.beta))
        return complex(out) if out.ndim == 0 else out

    def at_k(self, k: float | NDArray) -> complex | NDArray:
        """C_hat(ik) for comparison with Theodorsen's C(k)."""
        return self(1j * np.asarray(k, dtype=float))

    @property
    def n_lag(self) -> int:
        return len(self.r)


def load_rational_approximation(ident: str, path: Path = APPROX_FILE) -> RationalC:
    """Load approximation ``ident`` (RA1 = Jones/Wagner, RA2 = Gennaretti Eq. 2.46) from data/."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = {r["id"]: r for r in csv.DictReader(fh)}
    r = rows[ident]
    c1, c2, c3, c4 = (float(r[f"c{i}"]) for i in range(1, 5))
    if r["form"] == "jones":
        A, b = (c1, c3), (c2, c4)
        return RationalC(r["name"], 1.0 - sum(A), tuple(Aj * bj for Aj, bj in zip(A, b)), b)
    if r["form"] == "zeros_poles":
        z, p = (c1, c2), (c3, c4)
        res = []
        for j, pj in enumerate(p):
            other = p[1 - j]
            res.append(0.5 * (-pj + z[0]) * (-pj + z[1]) / (-pj + other))
        return RationalC(r["name"], 0.5, tuple(res), p)
    raise ValueError(f"unknown form {r['form']!r}")


@dataclass(frozen=True)
class StateSpaceModel:
    A: NDArray[np.float64]        # state matrix, z_dot = A z
    n_dof: int
    n_lag: int
    V: float

    def eigenvalues(self) -> NDArray[np.complex128]:
        return eig(self.A, right=False)

    def eigenpairs(self):
        lam, Z = eig(self.A)
        return lam, Z


def state_space(sec: TypicalSection3, rho: float, V: float, approx: RationalC,
                convention: Convention = "project", dofs: Sequence[str] = DOF_NAMES) -> StateSpaceModel:
    """First-order state matrix of the finite-state model at airspeed V [m/s] (see module doc)."""
    if sec.xi != 1.0:
        raise ValueError("time-domain model implemented for xi = 1 only")
    if not V > 0:
        raise ValueError("V must be > 0")
    idx = [DOF_NAMES.index(d) for d in dofs]
    ix = np.ix_(idx, idx)
    T = block_diag(convention_transform(convention), 1.0)
    aero = Theodorsen3DOF(sec.b, sec.a, sec.c, rho)
    Ms = mass_matrix(sec, convention)[ix]
    Ks = stiffness_matrix(sec, convention)[ix]
    g = np.array([sec.g_h, sec.g_alpha, sec.g_beta])
    w_unc = np.array([sec.omega_h, sec.omega_alpha, sec.omega_beta])
    Bs = np.diag(g * w_unc * np.diag(mass_matrix(sec, convention)))[ix]
    A = (T @ aero.A() @ T)[ix]
    Bv = (T @ aero.B(V) @ T)[ix]
    Kv = (T @ aero.K(V) @ T)[ix]
    d = (T @ aero.d(V))[idx]
    w0 = (T @ aero.w0(V))[idx]
    w1 = (T @ aero.w1())[idx]

    n, nl = len(idx), approx.n_lag
    Mt = Ms - A
    Ke = Ks - Kv - approx.c0 * np.outer(d, w0)
    Be = Bs - Bv - approx.c0 * np.outer(d, w1)
    Minv = np.linalg.inv(Mt)
    S = np.zeros((2 * n + nl, 2 * n + nl))
    S[:n, n:2 * n] = np.eye(n)
    S[n:2 * n, :n] = -Minv @ Ke
    S[n:2 * n, n:2 * n] = -Minv @ Be
    S[n:2 * n, 2 * n:] = (Minv @ d)[:, None] * np.ones((1, nl))
    for j, (rj, bj) in enumerate(zip(approx.r, approx.beta)):
        row = 2 * n + j
        S[row, :n] = (V / sec.b) * rj * w0
        S[row, n:2 * n] = (V / sec.b) * rj * w1
        S[row, row] = -(V / sec.b) * bj
    return StateSpaceModel(A=S, n_dof=n, n_lag=nl, V=float(V))


def laplace_flutter_matrix(sec: TypicalSection3, rho: float, V: float, s: complex, approx: RationalC | None,
                           convention: Convention = "project", dofs: Sequence[str] = DOF_NAMES):
    """D(s) = M_s s^2 + B_s s + K_s - F_aero(s), with C replaced by approx(s b/V) (or exact C(k)
    for s = i omega if approx is None). Used to verify the state-space model."""
    from .theodorsen import theodorsen_C
    idx = [DOF_NAMES.index(d) for d in dofs]
    ix = np.ix_(idx, idx)
    T = block_diag(convention_transform(convention), 1.0)
    aero = Theodorsen3DOF(sec.b, sec.a, sec.c, rho)
    Ms = mass_matrix(sec, convention)[ix]
    Ks = stiffness_matrix(sec, convention)[ix]
    g = np.array([sec.g_h, sec.g_alpha, sec.g_beta])
    w_unc = np.array([sec.omega_h, sec.omega_alpha, sec.omega_beta])
    Bs = np.diag(g * w_unc * np.diag(mass_matrix(sec, convention)))[ix]
    s_bar = s * sec.b / V
    cc = approx(s_bar) if approx is not None else theodorsen_C(abs(s_bar.imag))
    F = (s * s * T @ aero.A() @ T + s * T @ aero.B(V) @ T + T @ aero.K(V) @ T
         + cc * np.outer(T @ aero.d(V), T @ aero.w0(V) + s * T @ aero.w1()))[ix]
    return Ms * s * s + Bs * s + Ks - F
