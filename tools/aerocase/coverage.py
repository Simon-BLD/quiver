"""Structural-aerodynamic GEOMETRIC compatibility diagnostics (M9.3; preregistration criteria V1-V5).

Input: interface points already transformed to the aerodynamic frame [m] (M9.2 interface field + case frames) and a
panel mesh. Output: numbers and a verdict. Nothing is projected, no slope is inferred, no spline or load is built:
displacement coupling is a separate later step (M9.4). The inputs are not modified.

Per point: closest panel, distance to the surface split into normal and in-plane-outside parts, and surface parameters
(u = x, v = spanwise arc length of the leading-edge polyline in the y-z plane).
Per surface: root / tip / LE / TE edge coverage (max distance of edge nodes to the nearest structural point, divided by
the mean chord), fraction of collocation points outside the convex hull of the structural points in (u, v)
(extrapolation region of a future spline), frame alignment (best-fit plane of the points vs the area-weighted surface
normal) and the out-of-plane spread.

Verdict:  incompatible               a point is off the surface (normal or in-plane distance > tol), or a surface with
                                     points has fewer than 3 non-collinear points
          compatible_with_warnings   extrapolation regions, edge coverage > 0.1 mean chord, a surface without points
          compatible                 otherwise
tol = 1e-5 L (the M9.1 TOL_GEOMETRY; L = surface size). A verdict is geometric only: it does not verify coupling.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay, QhullError

from .aeromesh import PanelMesh
from .geomutil import point_quad_distance

TOL_REL = 1e-5
EDGE_WARN = 0.1


def _surface_v(pm: PanelMesh, k: int):
    """Arc-length coordinate v of every node row of surface k (LE polyline in the y-z plane)."""
    m = pm.node_surface == k
    J = int(pm.node_j[m].max())
    le = np.array([pm.nodes[m & (pm.node_j == j) & (pm.node_i == 0)][0] for j in range(J + 1)])
    v = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(le[:, 1]), np.diff(le[:, 2])))])
    return v, le


def diagnostics(pm: PanelMesh, points: np.ndarray, point_ids=None, tol_rel: float = TOL_REL) -> dict:
    P = np.asarray(points, float)
    ids = np.arange(len(P)) if point_ids is None else np.asarray(point_ids)
    C = pm.corners
    am = pm.to_aeromesh()
    nrm, area = am.normal, am.area
    dist, pidx, Q = point_quad_distance(P, C)
    d = P - Q
    dn = np.abs(np.sum(d * nrm[pidx], axis=1))
    dip = np.linalg.norm(d - np.sum(d * nrm[pidx], axis=1)[:, None] * nrm[pidx], axis=1)
    surf_of_point = pm.surface_index[pidx]
    out = {"schema": "aerocase-coverage/1", "n_points": int(len(P)), "tol_rel_L": tol_rel, "surfaces": {},
           "note": "geometric diagnostics only; no projection, slope inference, spline or load transfer"}
    verdict, reasons, warnings = "compatible", [], []
    per_point_ok = np.ones(len(P), bool)
    for k, sid in enumerate(pm.surface_ids):
        ms = pm.surface_index == k
        X = pm.nodes[pm.node_surface == k]
        L = float(np.linalg.norm(np.ptp(X, axis=0))) or 1.0
        tol = tol_rel * L
        sel = surf_of_point == k
        v_rows, le = _surface_v(pm, k)
        span_arc = float(v_rows[-1])
        mean_chord = float(area[ms].sum() / span_arc) if span_arc > 0 else float("nan")
        s = {"L_m": L, "tol_m": tol, "n_points": int(sel.sum()), "mean_chord_m": mean_chord}
        if not sel.any():
            s["status"] = "no structural points"
            warnings.append(f"surface {sid!r}: no structural points (no coupling possible for this surface)")
            out["surfaces"][sid] = s
            continue
        bad_n = sel & (dn > tol)
        bad_ip = sel & (dip > tol)
        per_point_ok &= ~(bad_n | bad_ip)
        s.update({"max_normal_distance_m": float(dn[sel].max()), "max_normal_distance_rel_L": float(dn[sel].max() / L),
                  "max_inplane_outside_m": float(dip[sel].max()), "max_inplane_outside_rel_L": float(dip[sel].max() / L),
                  "n_off_surface_normal": int(bad_n.sum()), "n_outside_planform": int(bad_ip.sum()),
                  "off_surface_point_ids": ids[bad_n | bad_ip][:20].tolist()})
        if bad_n.any():
            reasons.append(f"surface {sid!r}: {int(bad_n.sum())} points farther than {tol:.3g} m from the surface (normal)")
        if bad_ip.any():
            reasons.append(f"surface {sid!r}: {int(bad_ip.sum())} points outside the planform by more than {tol:.3g} m")
        # parameters (u, v) of the closest surface points
        Ps = Q[sel]
        pp = pidx[sel]
        st = pm.strip[pp]
        yi = 0.5 * (C[pp, 0, 1] + C[pp, 1, 1])
        yo = 0.5 * (C[pp, 3, 1] + C[pp, 2, 1])
        t = np.clip((Ps[:, 1] - yi) / np.where(yo > yi, yo - yi, 1.0), 0.0, 1.0)
        uv_pts = np.column_stack([Ps[:, 0], v_rows[st] + t * (v_rows[st + 1] - v_rows[st])])
        pj = am.point_j[ms]
        uv_col = np.column_stack([pj[:, 0], 0.5 * (v_rows[pm.strip[ms]] + v_rows[pm.strip[ms] + 1])])
        Xc = P[sel] - P[sel].mean(axis=0)
        sv = np.linalg.svd(Xc, compute_uv=False) if len(Xc) >= 3 else np.zeros(3)
        rank2 = len(Xc) >= 3 and sv[1] > 1e-9 * max(sv[0], 1e-300)
        if not rank2:
            reasons.append(f"surface {sid!r}: fewer than 3 non-collinear structural points")
            s["hull"] = None
        else:
            try:
                tri = Delaunay(uv_pts)
                outside = tri.find_simplex(uv_col) < 0
                s["collocation_outside_hull_fraction"] = float(outside.mean())
                s["collocation_outside_hull_area_fraction"] = float(area[ms][outside].sum() / area[ms].sum())
                if outside.any():
                    warnings.append(f"surface {sid!r}: {outside.mean():.1%} of the collocation points lie outside the convex "
                                    "hull of the structural points (spline extrapolation region)")
            except QhullError:
                reasons.append(f"surface {sid!r}: structural points degenerate in the surface parameters")
            _u, _s, Vt = np.linalg.svd(Xc, full_matrices=False)
            nfit = Vt[-1]
            nsurf = np.sum(nrm[ms] * area[ms][:, None], axis=0)
            nsurf /= np.linalg.norm(nsurf)
            ang = float(np.degrees(np.arccos(min(1.0, abs(float(nfit @ nsurf))))))
            planar_pts = sv[2] <= 1e-9 * sv[0]
            s["frame_alignment_deg"] = ang if planar_pts else None
            s["point_cloud_out_of_plane_rel"] = float(sv[2] / sv[0])
            if not planar_pts:
                warnings.append(f"surface {sid!r}: structural points are not coplanar (σ3/σ1 = {sv[2] / sv[0]:.3g}); "
                                "nonplanar structure vs planar aerodynamic surface")
        # edge coverage
        m_nodes = pm.node_surface == k
        J, I = int(pm.node_j[m_nodes].max()), int(pm.node_i[m_nodes].max())
        edges = {"root": m_nodes & (pm.node_j == 0), "tip": m_nodes & (pm.node_j == J),
                 "leading_edge": m_nodes & (pm.node_i == 0), "trailing_edge": m_nodes & (pm.node_i == I)}
        cov = {}
        for name, em in edges.items():
            E = pm.nodes[em]
            dd = np.min(np.linalg.norm(E[:, None, :] - P[sel][None, :, :], axis=2), axis=1)
            cov[name] = float(dd.max() / mean_chord)
            if cov[name] > EDGE_WARN:
                warnings.append(f"surface {sid!r}: {name} coverage gap {cov[name]:.3g} mean chords (> {EDGE_WARN})")
        s["edge_coverage_rel_mean_chord"] = cov
        out["surfaces"][sid] = s
    if reasons:
        verdict = "incompatible"
    elif warnings:
        verdict = "compatible_with_warnings"
    out.update({"verdict": verdict, "reasons": reasons, "warnings": warnings,
                "suitable_for_future_coupling": verdict != "incompatible"})
    out["_point_ok"] = per_point_ok
    out["_closest_panel"] = pidx
    return out
