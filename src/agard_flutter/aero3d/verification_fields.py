"""Smooth analytic motion fields for AGARD GAF-like verification (no structural spline in M4).

* bending:  h = (y/s)^2                                   [m per unit q]
* torsion:  h = -(x - x_ea(y)) (y/s),  x_ea = x_ea0 + y tan(Lambda_ea)   (nose-up about the EA)

with s = semispan, Lambda_ea = 43.15 deg (register G17) and x_ea0 = 0.46 c_root (an assumed
representative root EA position, ASM, used for these test fields only). theta = dh/dx exactly.
GAF-like matrix (dimensionless pressures, units m^2):  Q_ij = sum_p psi_i(l_p) A_p Delta c_p,p[j],
i.e. the generalized force of shape j on virtual shape i per unit q_inf (formulation Eq. 3.6 with
Phi given analytically at the load points l).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .loads import PanelMotion

X_EA0_FRAC = 0.46          # ASM, test fields only
LAMBDA_EA_DEG = 43.15      # register G17


def agard_fields(points: NDArray, semispan: float, root_chord: float) -> tuple[NDArray, NDArray]:
    x, y = points[:, 0], points[:, 1]
    eta = y / semispan
    xe = X_EA0_FRAC * root_chord + y * np.tan(np.radians(LAMBDA_EA_DEG))
    h = np.column_stack([eta**2, -(x - xe) * eta])
    theta = np.column_stack([np.zeros_like(eta), -eta])
    return h, theta


def gaf_like(mesh, aic, semispan: float, root_chord: float) -> NDArray[np.complex128]:
    from .loads import solve_motion
    h, th = agard_fields(mesh.point_j, semispan, root_chord)
    dcp = solve_motion(aic, PanelMotion(h=h, theta=th), mesh)["dcp"]
    hl, _ = agard_fields(mesh.point_l, semispan, root_chord)
    return hl.T @ (mesh.area[:, None] * dcp)
