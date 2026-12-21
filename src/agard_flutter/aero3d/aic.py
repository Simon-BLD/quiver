"""AIC assembly, conventions and solution (formulation §3.3, corrected in M4; DLR Eqs. 2.1-2.3, 2.12-2.13).

Conventions (fixed by derivation and tests, M4):

* Reduced frequency of the PROJECT: k = omega b_ref / V (dimensionless), b_ref given explicitly
  (AGARD: 0.279349 m). The DLM kernel uses k_d = omega / V [1/m]. The ONLY conversion is
  ``k_dimensional(k, b_ref) = k / b_ref`` in this module. (Nastran: k_N = omega c_ref / (2V).)
* A_jj (dimensionless, real for k = 0, complex otherwise): induced normal velocity / V at the
  3/4-chord points (positive along the panel normal +n) per unit LIFTING PRESSURE COEFFICIENT
  Delta c_p = c_p,lower - c_p,upper (positive along +n) of each panel:
        w_ind / V = A_jj Delta c_p.
* Downwash w_j (dimensionless, positive when the flow relative to the surface is directed along
  -n, i.e. +alpha for a nose-up plate):  w_j = -w_ind,j / V  required by the boundary condition.
  Hence  Delta c_p = Q_jj w_j  with  Q_jj = -A_jj^{-1}  (DLR Eq. 2.13; PanelAero convention).
* Unsteady AIC: A_jj(M, k) = A_VLM(M) + D_DLM(M, k)  with the DLM steady kernel parts removed
  (DLR Sect. 2.1). Option steady='kernel' instead keeps the DLM steady kernel and omits the VLM
  (pure Albano-Rodden DLM) -- used only to verify the k -> 0 relationship.
* Symmetry plane y = 0 (semispan models, AGARD wall mount): image panels obtained with
  AeroMesh.mirror_xz carry Delta c_p_image = +Delta c_p (symmetric motion) or -Delta c_p
  (antisymmetric). A_sym = A(recv, send) + s * A(recv, image), s = +1 / -1.
Numerically Q is never formed by explicit inversion inside solvers: pressures are obtained by an
LU solve (scipy.linalg.lu_factor/lu_solve); ``q_matrix`` forms Q explicitly only on request.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import lu_factor, lu_solve

from .dlm import dlm_increment
from .mesh import AeroMesh
from .vlm import vlm_influence

Symmetry = Literal["none", "symmetric", "antisymmetric"]


def k_dimensional(k_red: float, b_ref: float) -> float:
    """omega/V [1/m] from the project reduced frequency k = omega b_ref / V and b_ref [m]."""
    if not b_ref > 0:
        raise ValueError("b_ref must be positive [m]")
    if not k_red >= 0:
        raise ValueError("reduced frequency must be >= 0")
    return k_red / b_ref


def k_from_nastran(k_nastran: float, c_ref: float, b_ref: float) -> float:
    """Project k from the Nastran reduced frequency k_N = omega c_ref/(2V) (DLR Eq. 2.2)."""
    return k_nastran * 2.0 * b_ref / c_ref


@dataclass(frozen=True)
class AICResult:
    A: NDArray                    # n x n, maps Delta c_p -> induced normalwash (w_ind/V)
    mach: float
    k_red: float
    b_ref: float
    method: str
    steady: str
    symmetry: str

    @property
    def Q(self) -> NDArray:
        """Explicit Q_jj = -A^{-1} (Delta c_p = Q w)."""
        return -np.linalg.inv(self.A)

    @property
    def condition_number(self) -> float:
        return float(np.linalg.cond(self.A))

    def lu(self):
        return lu_factor(self.A)

    def pressures(self, w: NDArray) -> NDArray:
        """Delta c_p for downwash w (n,) or (n, m) via LU solve: A dcp = -w."""
        return lu_solve(lu_factor(self.A), -np.asarray(w, dtype=self.A.dtype if np.iscomplexobj(self.A) else complex))


def _block(recv: AeroMesh, send: AeroMesh, mach: float, kd: float, method: str, steady: str) -> NDArray:
    if steady == "vlm":
        A = vlm_influence(recv, send, mach).astype(complex)
        if kd > 0:
            A = A + dlm_increment(recv, send, mach, kd, method, subtract_steady=True)
        return A
    if steady == "kernel":
        return dlm_increment(recv, send, mach, kd, method, subtract_steady=False)
    raise ValueError("steady must be 'vlm' or 'kernel'")


def assemble_aic(mesh: AeroMesh, mach: float, k_red: float, b_ref: float, method: str = "parabolic",
                 steady: str = "vlm", symmetry: Symmetry = "none") -> AICResult:
    """A_jj(M, k) for the mesh (optionally with its mirror image in y = 0).

    Parameters
    ----------
    mach : free-stream Mach number, 0 <= M < 1
    k_red : project reduced frequency omega b_ref / V [-]
    b_ref : reference semichord of k_red [m]
    method : 'parabolic' (Rodden 1971, Laschka) | 'quartic' (Rodden 1998, Desmarais)
    steady : 'vlm' (default) | 'kernel'
    symmetry : 'none' | 'symmetric' | 'antisymmetric' (image wing in y = 0)
    """
    kd = k_dimensional(k_red, b_ref)
    A = _block(mesh, mesh, mach, kd, method, steady)
    if symmetry != "none":
        if np.min(mesh.corners[:, :, 1]) < -1e-12:
            raise ValueError("symmetry requires a half model with y >= 0")
        s = {"symmetric": 1.0, "antisymmetric": -1.0}[symmetry]
        A = A + s * _block(mesh, mesh.mirror_xz(), mach, kd, method, steady)
    if kd == 0 and steady == "vlm":
        A = A.real
    return AICResult(A=A, mach=float(mach), k_red=float(k_red), b_ref=float(b_ref), method=method,
                     steady=steady, symmetry=symmetry)
