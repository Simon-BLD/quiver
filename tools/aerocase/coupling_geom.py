"""Coupling geometry (M9.4; docs/coupling_generic.md §2, preregistration §3.2, §3.4, G1-G4).

Inputs: an M9.2 interface field (its own target frame), an M9.3 panel mesh (aerodynamic frame) and an EXPLICIT proper
transform  p_a = R p_i + t  from the interface frame to the aerodynamic frame. Nothing is projected silently.

Frame transform (preregistration §3.4). R must be proper (det +1) and map the interface surface normal onto the
aerodynamic normal: R e_z = s e_z, s = +-1 (otherwise SURFACE_NORMAL_NOT_ALIGNED). Then, exactly,
    w_a = s w_i,     (dw/dx, dw/dy)_a = s R2 (dw/dx, dw/dy)_i      (R2 = in-plane 2 x 2 block of R)
since w_a(p_a) = s w_i(R^T (p_a - t))  =>  grad_a w_a = s R grad_i w_i. A reflection is never accepted as a rotation.

Planform outline (single planar surface). The leading- and trailing-edge polylines x_le(y), x_te(y) and the root / tip
spans are read from the node rows of the panel mesh (streamwise side edges: every node of a row has the same y), so
kinks of multisegment planforms are represented exactly; c(y) = x_te - x_le, chord fraction f = (x - x_le(y)) / c(y).

Coverage (spline-specific, in addition to the M9.3 geometric diagnostics ``coverage.diagnostics``):
    h_med     median nearest-neighbour spacing of the real interface points
    extrap    distance of each evaluation point (3/4- and 1/4-chord points) outside the convex hull of the real interface
              points (0 inside);  reject > 0.5 h_med, warn > 1e-9 L          (G2)
    gap       nearest-interface-point distance of each evaluation point / h_med;  reject > 4, warn > 2   (G3)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, QhullError, cKDTree

from .aeromesh import PanelMesh

ORTHO_TOL = 1e-12
EXTRAP_REJECT, GAP_WARN, GAP_REJECT = 0.5, 2.0, 4.0
PLANAR_TOL_REL = 1e-9
NORMAL_TOL = 1e-12


class CouplingError(ValueError):
    """Rejection with coded problems [{"code", "where", "message"}]."""

    def __init__(self, problems: list):
        self.problems = problems
        super().__init__("; ".join(f"{p['code']}: {p['message']}" for p in problems))

    @property
    def codes(self) -> list:
        return [p["code"] for p in self.problems]


def problem(code: str, where: str, message: str) -> dict:
    return {"code": code, "where": where, "message": message}


# ------------------------------------------------------------------------------------------------------------ frames
def check_transform(R, t) -> tuple[np.ndarray, np.ndarray, int]:
    """Validate p_a = R p_i + t. Returns (R, t, s) with s = +-1 the normal sign. Raises CouplingError."""
    R = np.asarray(R, float)
    t = np.asarray(t, float)
    if R.shape != (3, 3) or t.shape != (3,) or not np.all(np.isfinite(R)) or not np.all(np.isfinite(t)):
        raise CouplingError([problem("IMPROPER_ROTATION", "transform", "rotation must be 3 x 3 and translation (3,), finite")])
    if np.abs(R.T @ R - np.eye(3)).max() > ORTHO_TOL:
        raise CouplingError([problem("IMPROPER_ROTATION", "transform", "rotation is not orthonormal (|R^T R - I| > 1e-12)")])
    if np.linalg.det(R) < 0:
        raise CouplingError([problem("IMPROPER_ROTATION", "transform", "det R = -1: a reflection is not a rotation")])
    s = 1 if R[2, 2] > 0 else -1
    if np.abs(R[:, 2] - s * np.eye(3)[2]).max() > ORTHO_TOL or np.abs(R[2, :] - s * np.eye(3)[2]).max() > ORTHO_TOL:
        raise CouplingError([problem("SURFACE_NORMAL_NOT_ALIGNED", "transform",
                                     "R does not map the interface surface normal e_z onto +-e_z of the aerodynamic frame; "
                                     "the planar coupling needs the structural surface parallel to the aerodynamic plane")])
    return R, t, s


@dataclass
class AeroFrameField:
    """Interface field expressed in the aerodynamic frame (only the quantities the planar coupling uses)."""
    xyz: np.ndarray                 # (n, 3) m
    w: np.ndarray                   # (n, m) normal displacement per unit modal coordinate (+z of the aero frame)
    slopes: np.ndarray | None       # (n, 2, m) dw/dx, dw/dy [1/m] in the aero frame, or None
    constrained: np.ndarray         # (n,) bool
    point_id: np.ndarray
    mode_id: np.ndarray
    s: int                          # normal sign of the transform
    record: dict


def transform_field(F, R, t) -> AeroFrameField:
    """Interface field (its target frame) -> aerodynamic frame with the explicit transform (preregistration §3.4)."""
    R, t, s = check_transform(R, t)
    xyz = F.xyz @ R.T + t
    w = s * F.translation[:, 2, :]
    S = None
    if F.slopes is not None:
        S = s * np.einsum("ab,nbm->nam", R[:2, :2], F.slopes)
    cons = np.zeros(len(F.point_id), bool) if F.constrained is None else np.asarray(F.constrained, bool)
    rec = {"rotation": R.tolist(), "translation_m": t.tolist(), "normal_sign": s, "det": float(np.linalg.det(R)),
           "rule": "p_a = R p_i + t; w_a = s w_i; grad_a w = s R2 grad_i w (R e_z = s e_z)",
           "interface_target_frame": F.meta.get("target_frame"), "constrained_flags": F.constrained is not None}
    return AeroFrameField(xyz=xyz, w=w, slopes=S, constrained=cons, point_id=np.asarray(F.point_id),
                          mode_id=np.asarray(F.mode_id), s=s, record=rec)


# ---------------------------------------------------------------------------------------------------------- planform
@dataclass
class Planform:
    y_rows: np.ndarray       # (J+1,) increasing
    x_le: np.ndarray
    x_te: np.ndarray
    z0: float

    @property
    def y_root(self) -> float:
        return float(self.y_rows[0])

    @property
    def y_tip(self) -> float:
        return float(self.y_rows[-1])

    @property
    def span(self) -> float:
        return self.y_tip - self.y_root

    def le(self, y):
        return np.interp(y, self.y_rows, self.x_le)

    def chord(self, y):
        return np.interp(y, self.y_rows, self.x_te) - np.interp(y, self.y_rows, self.x_le)

    def chord_fraction(self, x, y):
        return (np.asarray(x) - self.le(y)) / self.chord(y)

    def outline(self) -> np.ndarray:
        """Closed polygon (x, y): LE root -> tip, TE tip -> root."""
        return np.vstack([np.column_stack([self.x_le, self.y_rows]), np.column_stack([self.x_te, self.y_rows])[::-1]])


def planform_of(pm: PanelMesh) -> Planform:
    """Single planar horizontal surface without control regions, else a capability error (G1)."""
    P = []
    if len(pm.surface_ids) != 1:
        P.append(problem("MULTI_SURFACE", "aero_mesh", f"{len(pm.surface_ids)} lifting surfaces; generic coupling is "
                         "implemented for one planar surface (multi-surface aerodynamics unverified, OI-54)"))
    if len(pm.control_keys) or (pm.region >= 0).any():
        P.append(problem("CONTROL_SURFACE", "aero_mesh", f"control-surface regions {list(pm.control_keys)}: hinge DOFs and "
                         "control-surface coupling are not implemented (OI-54)"))
    if P:
        raise CouplingError(P)
    am = pm.to_aeromesh()
    L = float(np.linalg.norm(np.ptp(pm.nodes, axis=0))) or 1.0
    if np.ptp(pm.nodes[:, 2]) > PLANAR_TOL_REL * L or np.abs(np.abs(am.normal[:, 2]) - 1).max() > NORMAL_TOL:
        raise CouplingError([problem("NONPLANAR", "aero_mesh", "panels are not coplanar with normal +-z of the aerodynamic "
                                     "frame (dihedral / nonplanar DLM unverified, OI-54)")])
    if (am.normal[:, 2] < 0).any():
        raise CouplingError([problem("NONPLANAR", "aero_mesh", "panel normals point to -z (orientation)")])
    J, I = int(pm.node_j.max()), int(pm.node_i.max())
    y, xl, xt = [], [], []
    for j in range(J + 1):
        row = pm.node_j == j
        yy = pm.nodes[row, 1]
        if np.ptp(yy) > PLANAR_TOL_REL * L:
            raise CouplingError([problem("NONPLANAR", "aero_mesh", f"node row {j} is not streamwise (y spread {np.ptp(yy):.3g} m)")])
        y.append(pm.nodes[row & (pm.node_i == 0), 1][0])
        xl.append(pm.nodes[row & (pm.node_i == 0), 0][0])
        xt.append(pm.nodes[row & (pm.node_i == I), 0][0])
    y = np.array(y)
    if np.any(np.array(xt) - np.array(xl) <= 0):
        raise CouplingError([problem("NONPLANAR", "aero_mesh", "chordwise node index does not run LE -> TE (x_te <= x_le in "
                                     "some node row); edge classification would be undefined")])
    if np.any(np.diff(y) <= 0):
        raise CouplingError([problem("NONPLANAR", "aero_mesh", "node rows are not ordered root -> tip with increasing y")])
    return Planform(y_rows=y, x_le=np.array(xl), x_te=np.array(xt), z0=float(pm.nodes[0, 2]))


# ---------------------------------------------------------------------------------------------------------- coverage
def point_set_checks(xy: np.ndarray) -> dict:
    """Degenerate point sets (G1): too few, duplicate, collinear."""
    n = len(xy)
    L = float(np.linalg.norm(np.ptp(xy, axis=0))) if n else 0.0
    if n < 3:
        raise CouplingError([problem("TOO_FEW_POINTS", "interface", f"{n} points; the IPS needs >= 3 non-collinear points")])
    d, _ = cKDTree(xy).query(xy, k=2)
    nn = d[:, 1]
    if nn.min() <= 1e-9 * L:
        i = int(np.argmin(nn))
        raise CouplingError([problem("DUPLICATE_POINTS", "interface", f"two interface points coincide in (x, y) within "
                                     f"{1e-9 * L:.3g} m (point index {i}); the IPS system is singular")])
    sv = np.linalg.svd(xy - xy.mean(axis=0), compute_uv=False)
    if sv[1] <= 1e-9 * sv[0]:
        raise CouplingError([problem("COLLINEAR_POINTS", "interface", "interface points are collinear in (x, y); the linear "
                                     "polynomial of the IPS is undetermined")])
    return {"n": n, "L_m": L, "nn_min_m": float(nn.min()), "nn_median_m": float(np.median(nn)), "nn_max_m": float(nn.max()),
            "nn": nn}


def _dist_to_segments(P: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    AB = B - A
    t = np.clip(np.einsum("pkd,kd->pk", P[:, None, :] - A[None], AB) / np.maximum(np.sum(AB * AB, 1), 1e-300), 0, 1)
    Q = A[None] + t[..., None] * AB[None]
    return np.min(np.linalg.norm(P[:, None, :] - Q, axis=2), axis=1)


def spline_coverage(xy_real: np.ndarray, eval_xy: np.ndarray, h_med: float, L: float) -> dict:
    """Extrapolation (outside the convex hull of the real interface points) and gap ratios (G2, G3)."""
    try:
        hull = ConvexHull(xy_real)
        tri = Delaunay(xy_real[hull.vertices])
    except QhullError:
        raise CouplingError([problem("COLLINEAR_POINTS", "interface", "convex hull of the interface points is degenerate")]) from None
    out = tri.find_simplex(eval_xy) < 0
    V = xy_real[hull.vertices]
    d_out = np.zeros(len(eval_xy))
    if out.any():
        d_out[out] = _dist_to_segments(eval_xy[out], V, np.roll(V, -1, axis=0))
    nn, _ = cKDTree(xy_real).query(eval_xy)
    gap = nn / h_med
    status, warn, rej = "ok", [], []
    if d_out.max() > EXTRAP_REJECT * h_med:
        rej.append(problem("EXTRAPOLATION", "coverage", f"evaluation points up to {d_out.max():.3g} m outside the convex hull "
                           f"of the interface points (> {EXTRAP_REJECT} h_med = {EXTRAP_REJECT * h_med:.3g} m)"))
    elif d_out.max() > 1e-9 * L:
        warn.append(f"{out.mean():.1%} of the evaluation points lie outside the interface hull (max {d_out.max():.3g} m, "
                    f"{d_out.max() / h_med:.3g} h_med): spline extrapolation")
    if gap.max() > GAP_REJECT:
        rej.append(problem("COVERAGE_GAP", "coverage", f"an evaluation point is {gap.max():.3g} h_med from the nearest "
                           f"interface point (> {GAP_REJECT})"))
    elif gap.max() > GAP_WARN:
        warn.append(f"coverage gap: an evaluation point is {gap.max():.3g} h_med from the nearest interface point (> {GAP_WARN})")
    if rej:
        status = "reject"
    elif warn:
        status = "warn"
    return {"status": status, "problems": rej, "warnings": warn, "h_med_m": float(h_med),
            "n_eval": int(len(eval_xy)), "fraction_outside_hull": float(out.mean()), "max_outside_hull_m": float(d_out.max()),
            "max_outside_hull_rel_h": float(d_out.max() / h_med), "max_gap_rel_h": float(gap.max()),
            "rms_gap_rel_h": float(np.sqrt(np.mean(gap ** 2))),
            "thresholds": {"extrapolation_reject_rel_h": EXTRAP_REJECT, "extrapolation_warn_rel_L": 1e-9,
                           "gap_warn_rel_h": GAP_WARN, "gap_reject_rel_h": GAP_REJECT}}
