"""Generic IPS / IPS-R spline (M9.4; docs/coupling_generic.md §3; preregistration §3.1-§3.2, S1-S4, R1, R2, R4).

Kernel: the FROZEN ``agard_flutter.coupling.ips.InfinitePlateSpline`` (Harder-Desmarais, analytic slopes, centred and
scaled coordinates) is reused unchanged; this module only decides WHICH points and data enter it.

Methods
  "ips"    spline points = real interface points; data = w; operator columns = interface points (n).
  "ips_r"  spline points = real points + virtual edge points; data = R u with the extended structural vector
           u = [w; dw/dx; dw/dy] (3n), R = [I 0 0; augmentation rows]. Each augmentation row is the first-order Taylor
           value at the virtual point:
             leading edge   (x - d, y):  w - d dw/dx       trailing edge (x + d, y):  w + d dw/dx
             tip            (x, y + e):  w + e dw/dy       root          (x, y - e):  w - e dw/dy
           d = offset_chord_frac c(y), e = offset_span_frac b_s (b_s = surface span); offsets STREAMWISE (LE/TE) and
           SPANWISE (tip/root), as in M5. Exact for linear fields.
Edge classification from the panel-mesh outline (coupling_geom.Planform): LE |f| <= tol_chord_frac, TE |f - 1| <= tol,
tip / root |y - y_tip/root| <= tol_span_frac b_s. M5-equivalent configuration (AGARD): le, te, tip on, root off,
offsets 0.025 / 0.025 (= 0.25 x 0.1), constrained points skipped, tolerances 1e-4 / 1e-9.

Every augmentation key is REQUIRED (no defaults): a missing key is AUGMENTATION_CONFIG_MISSING.

Diagnostics
  condition number kappa_2 of the saddle-point matrix (S1: reject > 1e12, warn > 1e8)
  leave-one-out residuals (Rippa 1999; with the polynomial block: e_i = c_i / (A^-1)_ii), real points only (S4)
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .coupling_geom import CouplingError, Planform, problem

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from agard_flutter.coupling.ips import InfinitePlateSpline  # noqa: E402

COND_WARN, COND_REJECT = 1e8, 1e12
AUG_KEYS = ("edges", "offset_chord_frac", "offset_span_frac", "augment_constrained", "tol_chord_frac", "tol_span_frac")
EDGE_KEYS = ("leading_edge", "trailing_edge", "tip", "root")
M5_EQUIVALENT = {"edges": {"leading_edge": True, "trailing_edge": True, "tip": True, "root": False},
                 "offset_chord_frac": 0.025, "offset_span_frac": 0.025, "augment_constrained": False,
                 "tol_chord_frac": 1e-4, "tol_span_frac": 1e-9}


def parse_augmentation(cfg) -> dict:
    if not isinstance(cfg, dict):
        raise CouplingError([problem("AUGMENTATION_CONFIG_MISSING", "augmentation", "ips_r needs an explicit augmentation "
                                     f"configuration with keys {list(AUG_KEYS)} (no defaults)")])
    miss = [k for k in AUG_KEYS if k not in cfg] + [f"edges.{k}" for k in EDGE_KEYS if k not in cfg.get("edges", {})]
    if miss:
        raise CouplingError([problem("AUGMENTATION_CONFIG_MISSING", "augmentation", f"missing keys {miss} (no defaults)")])
    bad = [k for k in ("offset_chord_frac", "offset_span_frac", "tol_chord_frac", "tol_span_frac")
           if not (isinstance(cfg[k], (int, float)) and np.isfinite(cfg[k]) and cfg[k] > 0)]
    if bad:
        raise CouplingError([problem("AUGMENTATION_CONFIG_INVALID", "augmentation", f"{bad} must be finite and > 0")])
    return {"edges": {k: bool(cfg["edges"][k]) for k in EDGE_KEYS}, **{k: cfg[k] for k in AUG_KEYS if k != "edges"}}


def classify(xy: np.ndarray, pf: Planform, tol_f: float, tol_y: float) -> dict:
    """Edge membership of each point (boolean arrays) and its chord fraction / outside-planform flag."""
    x, y = xy[:, 0], xy[:, 1]
    b = pf.span
    ty = tol_y * b
    inside_y = (y >= pf.y_root - ty) & (y <= pf.y_tip + ty)
    yc = np.clip(y, pf.y_root, pf.y_tip)
    f = pf.chord_fraction(x, yc)
    return {"f": f, "leading_edge": inside_y & (np.abs(f) <= tol_f), "trailing_edge": inside_y & (np.abs(f - 1) <= tol_f),
            "tip": (np.abs(y - pf.y_tip) <= ty) & (f >= -tol_f) & (f <= 1 + tol_f),
            "root": (np.abs(y - pf.y_root) <= ty) & (f >= -tol_f) & (f <= 1 + tol_f),
            "outside": ~inside_y | (f < -tol_f) | (f > 1 + tol_f)}


def augment(xy: np.ndarray, constrained: np.ndarray, pf: Planform, cfg: dict, slopes_ok: np.ndarray):
    """Virtual points (n_v, 2), augmentation rows (n_v, 3n), per-point record. Raises CouplingError (R1, R4)."""
    n = len(xy)
    cl = classify(xy, pf, cfg["tol_chord_frac"], cfg["tol_span_frac"])
    free = ~constrained if not cfg["augment_constrained"] else np.ones(n, bool)
    P = []
    amb = free & cl["outside"]
    if amb.any():
        P.append(problem("EDGE_AMBIGUOUS", "augmentation", f"{int(amb.sum())} non-constrained interface points lie outside "
                         "the aerodynamic planform; the edge and offset direction of their augmentation are undefined"))
    both = cl["leading_edge"] & cl["trailing_edge"]
    if both.any():
        P.append(problem("EDGE_AMBIGUOUS", "augmentation", f"{int(both.sum())} points are both LE and TE (chord <= 2 tol)"))
    if P:
        raise CouplingError(P)
    b = pf.span
    c = pf.chord(np.clip(xy[:, 1], pf.y_root, pf.y_tip))
    E = cfg["edges"]
    pts, rows, src, kind = [], [], [], []
    for i in range(n):
        if not free[i]:
            continue
        d = cfg["offset_chord_frac"] * c[i]
        e = cfg["offset_span_frac"] * b
        for name, on, dxy, col, coef in (("leading_edge", cl["leading_edge"][i], (-d, 0.0), 1, -d),
                                         ("trailing_edge", cl["trailing_edge"][i], (d, 0.0), 1, d),
                                         ("tip", cl["tip"][i], (0.0, e), 2, e),
                                         ("root", cl["root"][i], (0.0, -e), 2, -e)):
            if not (on and E[name]):
                continue
            if not slopes_ok[i]:
                raise CouplingError([problem("NO_SLOPES", "augmentation", f"interface point index {i} on the {name} has no finite "
                                             "slope data; IPS-R needs genuinely provided slopes (never invented)")])
            pts.append((xy[i, 0] + dxy[0], xy[i, 1] + dxy[1]))
            r = np.zeros(3 * n)
            r[i], r[col * n + i] = 1.0, coef
            rows.append(r)
            src.append(i)
            kind.append(name)
    if not pts:
        raise CouplingError([problem("NO_EDGE_POINTS", "augmentation", "no non-constrained interface point lies on an enabled "
                                     "edge: the augmentation would have no effect (use method 'ips')")])
    pv = np.array(pts)
    off = np.array([abs(r[n + s]) + abs(r[2 * n + s]) for r, s in zip(rows, src)])
    allp = np.vstack([xy, pv])
    for a in range(len(pv)):
        dd = np.linalg.norm(allp - pv[a], axis=1)
        dd[n + a] = np.inf
        if dd.min() < 0.5 * off[a]:
            raise CouplingError([problem("VIRTUAL_POINT_COLLISION", "augmentation", f"virtual point {a} ({kind[a]} of point "
                                         f"{src[a]}) is {dd.min():.3g} m from another spline point (< 0.5 x offset "
                                         f"{off[a]:.3g} m)")])
    cv = classify(pv, pf, cfg["tol_chord_frac"], cfg["tol_span_frac"])
    if (~cv["outside"]).any():
        raise CouplingError([problem("VIRTUAL_POINT_INSIDE", "augmentation", f"{int((~cv['outside']).sum())} virtual points "
                                     "lie inside the planform (offset towards the interior)")])
    rec = {"n_virtual": len(pv), "per_edge": {k: kind.count(k) for k in EDGE_KEYS},
           "edge_points": {k: np.flatnonzero(cl[k] & free).tolist() for k in EDGE_KEYS},
           "n_outside_planform_constrained": int((cl["outside"] & ~free).sum()), "config": cfg}
    return pv, np.array(rows), np.array(src), kind, rec


@dataclass
class GenericSpline:
    method: str                    # "ips" | "ips_r"
    xy: np.ndarray                 # (n, 2) real interface points, aero frame [m]
    virtual: np.ndarray            # (n_v, 2)
    R: np.ndarray                  # (n + n_v, n_dof) data map
    sp: InfinitePlateSpline
    virtual_source: np.ndarray
    virtual_kind: list
    augmentation: dict | None

    @property
    def n(self) -> int:
        return len(self.xy)

    @property
    def n_dof(self) -> int:
        return self.R.shape[1]

    @property
    def dof_labels(self) -> list:
        if self.method == "ips":
            return ["w"]
        return ["w", "dwdx", "dwdy"]

    @property
    def condition_number(self) -> float:
        return self.sp.condition_number

    def H(self, P) -> np.ndarray:
        return self.sp.operator(P) @ self.R

    def Hx(self, P) -> np.ndarray:
        return self.sp.operator_dx(P) @ self.R

    def Hy(self, P) -> np.ndarray:
        return self.sp.operator_dy(P) @ self.R

    def structural_vector(self, w: np.ndarray, slopes: np.ndarray | None) -> np.ndarray:
        """Phi_s in the operator DOF set: w (n, m) for ips; [w; dw/dx; dw/dy] (3n, m) for ips_r."""
        if self.method == "ips":
            return np.asarray(w, float)
        return np.vstack([w, slopes[:, 0, :], slopes[:, 1, :]])

    def rigid_vectors(self, x0: float = 0.0, y0: float = 0.0) -> dict:
        """Generalised vectors of unit translation w = 1, rotation theta_x (w = y - y0), theta_y (w = -(x - x0))."""
        x, y = self.xy[:, 0], self.xy[:, 1]
        one, zero = np.ones(self.n), np.zeros(self.n)
        v = {"Tz": (one, zero, zero), "Rx": (y - y0, zero, one), "Ry": (-(x - x0), -one, zero)}
        if self.method == "ips":
            return {k: a[0] for k, a in v.items()}
        return {k: np.concatenate(a) for k, a in v.items()}

    def loo_residuals(self, U: np.ndarray) -> np.ndarray:
        """Leave-one-out residuals (Rippa) at the REAL points for structural vectors U (n_dof, m)."""
        d = self.R @ U
        coef = self.sp._Ainv_w @ d
        diag = np.diag(self.sp._Ainv_w[: self.sp.n, : self.sp.n])
        return (coef[: self.sp.n] / diag[:, None])[: self.n]


def build_spline(method: str, xy: np.ndarray, constrained: np.ndarray, pf: Planform | None, aug_cfg,
                 slopes: np.ndarray | None) -> tuple[GenericSpline, dict]:
    """Construct the generic spline (raises CouplingError). Returns the spline and a conditioning record (S1)."""
    n = len(xy)
    if method == "ips":
        sp = InfinitePlateSpline(xy)
        gs = GenericSpline("ips", xy, np.zeros((0, 2)), np.eye(n), sp, np.zeros(0, int), [], None)
    elif method == "ips_r":
        cfg = parse_augmentation(aug_cfg)
        if slopes is None:
            raise CouplingError([problem("NO_SLOPES", "interface", "the interface field has no slopes; IPS-R needs slopes "
                                         "(rotation_vector or mesh_surface_gradient). Use method 'ips'.")])
        ok = np.all(np.isfinite(slopes), axis=(1, 2))
        if not ok.all():
            # every slope enters phi_s = [w; dw/dx; dw/dy], also at points without augmentation (review r2 F1)
            raise CouplingError([problem("NO_SLOPES", "interface", f"{int((~ok).sum())} interface points have non-finite slopes "
                                         "in the selected modes; IPS-R needs finite slopes at every point (never invented). "
                                         "Use method 'ips'.")])
        pv, rows, src, kind, rec = augment(xy, constrained, pf, cfg, ok)
        R = np.vstack([np.hstack([np.eye(n), np.zeros((n, 2 * n))]), rows])
        sp = InfinitePlateSpline(np.vstack([xy, pv]))
        gs = GenericSpline("ips_r", xy, pv, R, sp, src, kind, rec)
    else:
        raise CouplingError([problem("METHOD", "method", f"unknown method {method!r} (ips | ips_r)")])
    k = gs.condition_number
    st = "reject" if not np.isfinite(k) or k > COND_REJECT else ("warn" if k > COND_WARN else "ok")
    if st == "reject":
        raise CouplingError([problem("ILL_CONDITIONED", "spline", f"condition number {k:.3g} > {COND_REJECT:g}")])
    return gs, {"condition_number": k, "status": st, "warn_above": COND_WARN, "reject_above": COND_REJECT,
                "n_spline_points": int(gs.sp.n)}
