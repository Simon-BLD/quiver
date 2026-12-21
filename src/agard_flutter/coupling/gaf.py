"""Modal normalwash, DLM solution, load projection and generalized aerodynamic forces (formulation §3.9).

For structural modes Phi_s (n_s x n_m; normal displacement w at the joints, unit modal mass):

  1. panel motion       h_j = H_j Phi_s,  theta_j = H_xj Phi_s
  2. normalwash         W_j = -(theta_j + i (k / b_ref) h_j)               (formulation Eq. 3.2)
  3. pressures          A(M, k) DCP = -W  ->  DCP = Q_jj W                  (LU solve, all modes at once)
  4. panel forces / q   F_l = diag(A_p) DCP  (normal, +z, at the 1/4-chord points)
  5. projection         Q_hh = (H_l Phi_s)^T F_l  =  Phi_s^T (H_l^T F_l)    (virtual work)

Q_hh(M, k) [m] is DIMENSIONAL: with modal coordinates xi [m] (unit modal mass 1 kg),
the generalized aerodynamic force is f = q_inf Q_hh xi [N] and the aeroelastic equation is

    I xi_dd + diag(omega^2) xi = q_inf Q_hh(M, k) xi        (k = omega b_ref / V, e^{+i omega t})

Row i = receiving (virtual) mode, column j = excitation mode: Q_ij = work of the loads of mode j
on the displacements of mode i, per unit q_inf and per unit xi_j. Sign: positive Q_ii (real)
destabilises (acts as negative stiffness); Im Q_ii < 0 is positive aerodynamic damping.
Symmetry-plane half model (wall-mounted semispan): loads integrate over the physical half wing.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import lu_factor, lu_solve

from ..aero3d.aic import assemble_aic
from ..aero3d.mesh import AeroMesh
from .operators import CouplingOperators


@dataclass
class GAFTable:
    mach: float
    k: NDArray[np.float64]               # project reduced frequencies omega b_ref / V
    Q: NDArray[np.complex128]            # (n_k, n_m, n_m) [m]
    b_ref: float
    mode_ids: tuple[int, ...]
    meta: dict = field(default_factory=dict)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mach=self.mach, k=self.k, Q=self.Q, b_ref=self.b_ref, mode_ids=np.array(self.mode_ids),
                 meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path: Path) -> "GAFTable":
        d = np.load(path, allow_pickle=False)
        return cls(mach=float(d["mach"]), k=d["k"], Q=d["Q"], b_ref=float(d["b_ref"]),
                   mode_ids=tuple(int(i) for i in d["mode_ids"]), meta=json.loads(str(d["meta"])))


class AICCache:
    """LU factors of A(M, k) per (mesh label, n, M, k, method, symmetry); avoids recomputation when
    several mode sets or interpolations use the same aerodynamic case."""

    def __init__(self):
        self._c: dict = {}
        self.timing: dict = {}

    def lu(self, mesh: AeroMesh, mach: float, k: float, b_ref: float, method: str, symmetry: str):
        key = (mesh.label, mesh.n, round(mach, 12), round(k, 12), round(b_ref, 12), method, symmetry)
        if key not in self._c:
            t = time.perf_counter()
            r = assemble_aic(mesh, mach, k, b_ref, method, symmetry=symmetry)
            A = r.A.astype(complex)
            self._c[key] = (lu_factor(A), r.condition_number)
            self.timing[key] = time.perf_counter() - t
        return self._c[key]


def modal_normalwash(ops: CouplingOperators, Phi_s: NDArray, k: float, b_ref: float) -> NDArray[np.complex128]:
    """W_j (n_j x n_m) = -(theta_j + i k/b_ref h_j) for the modes (formulation Eq. 3.2)."""
    mot = ops.motion(Phi_s)
    return -(mot.theta + 1j * (k / b_ref) * mot.h)


def gaf_at(mesh: AeroMesh, ops: CouplingOperators, Phi_s: NDArray, mach: float, k: float, b_ref: float,
           method: str = "quartic", symmetry: str = "symmetric", cache: AICCache | None = None,
           details: bool = False):
    """Q_hh(M, k) [m] for structural mode shapes Phi_s (n_s x n_m)."""
    cache = cache or AICCache()
    (lu, piv), cond = cache.lu(mesh, mach, k, b_ref, method, symmetry)
    W = modal_normalwash(ops, Phi_s, k, b_ref)
    DCP = lu_solve((lu, piv), -W)
    F_l = mesh.area[:, None] * DCP * mesh.normal[:, 2][:, None]        # normal force / q (+z)
    Q = (ops.H_l @ Phi_s).T @ F_l
    if details:
        return Q, {"W": W, "DCP": DCP, "F_l": F_l, "cond": cond}
    return Q


def gaf_table(mesh: AeroMesh, ops: CouplingOperators, Phi_s: NDArray, mach: float, k_list, b_ref: float,
              mode_ids: tuple[int, ...], method: str = "quartic", symmetry: str = "symmetric",
              cache: AICCache | None = None, meta: dict | None = None) -> GAFTable:
    cache = cache or AICCache()
    Qs = np.array([gaf_at(mesh, ops, Phi_s, mach, k, b_ref, method, symmetry, cache) for k in k_list])
    m = {"mesh": mesh.label, "n_panels": mesh.n, "interpolation": ops.method, "dlm_method": method,
         "symmetry": symmetry, "units": "Q [m]; f = q_inf Q xi [N]; xi [m], unit modal mass 1 kg",
         "k_definition": "k = omega b_ref / V", "time_convention": "e^{+i omega t}",
         "row_col": "Q[i, j]: work of loads of mode j on displacements of mode i"}
    m.update(meta or {})
    return GAFTable(mach=float(mach), k=np.asarray(k_list, float), Q=Qs, b_ref=float(b_ref), mode_ids=tuple(mode_ids),
                    meta=m)
