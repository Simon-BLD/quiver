"""Panel-mesh quality report (M9.3; thresholds pre-registered in docs/m9_3_preregistration.md §3 "Q").

The checks act on the CORNER array and the adjacency table (not on the node grid), so they also detect defects in meshes
loaded from files or built elsewhere. Fatal findings make the mesh invalid; warnings do not. Mesh validity is kept
separate from planar-DLM suitability (capability level 5) and from control-surface topology checks. A valid mesh is
never labelled "converged": aerodynamic convergence needs a refinement study, which is outside geometry.

All tolerances are dimensionless: L = bounding-box diagonal of the surface, d_p = panel diagonal.
"""
from __future__ import annotations

import numpy as np

from .aeromesh import ADJ_ORDER, PanelMesh
from .geomutil import point_quad_distance

T_AREA = 1e-12          # x L^2
T_EDGE = 1e-9           # x L
T_GAP = 1e-12           # x L
T_WARP = 1e-9           # x d_p
T_OVERLAP = 1e-6        # x L
T_NORMAL_WARN, T_NORMAL_FATAL = 30.0, 90.0     # deg between neighbours
T_ASPECT = 4.0
T_SKEW = 60.0           # deg
T_HINGE_POINT = 1e-6    # x L
T_HINGE_STRAIGHT = 1e-9  # x L
T_HINGE_EDGE = 1e-12    # x L
COARSE_NCHORD, COARSE_NSPAN, COARSE_DX_LAMBDA = 4, 2, 0.08
CONVERGENCE = "not_assessed (requires an aerodynamic refinement study; geometry only)"


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return v / n


def _angle_deg(a, b):
    return np.degrees(np.arccos(np.clip(np.sum(_unit(a) * _unit(b), axis=-1), -1.0, 1.0)))


def check(pm: PanelMesh, b_ref_m: float | None = None, k_max: float | None = None, symmetry: str = "none") -> dict:
    C = pm.corners
    n = len(C)
    find: list[dict] = []
    fatal_mask = np.zeros(n, bool)
    warn_mask = np.zeros(n, bool)

    def add(level, code, mask_or_msg, message, panels=None):
        idx = np.flatnonzero(panels) if panels is not None else np.array([], int)
        if panels is not None:
            (fatal_mask if level == "fatal" else warn_mask)[idx] = True
        find.append({"level": level, "code": code, "message": message, "count": int(len(idx)) if panels is not None else 1,
                     "panels": [str(k) for k in pm.panel_key[idx[:10]]]})

    Ls = np.ones(n)
    surf_L = {}
    for k, sid in enumerate(pm.surface_ids):
        X = pm.nodes[pm.node_surface == k]
        L = float(np.linalg.norm(np.ptp(X, axis=0))) if len(X) else 1.0
        surf_L[sid] = L or 1.0
        Ls[pm.surface_index == k] = surf_L[sid]

    finite = np.isfinite(C).all(axis=(1, 2))
    if not finite.all():
        add("fatal", "NONFINITE_COORDINATES", None, "non-finite corner coordinates", ~finite)
    C = np.where(np.isfinite(C), C, 0.0)
    c1, c2, c3, c4 = C[:, 0], C[:, 1], C[:, 2], C[:, 3]
    nraw = np.cross(c3 - c1, c4 - c2)
    area = 0.5 * np.linalg.norm(nraw, axis=1)
    nhat = _unit(nraw)
    d_p = np.maximum(np.linalg.norm(c3 - c1, axis=1), np.linalg.norm(c4 - c2, axis=1))
    edges = np.stack([c2 - c1, c3 - c2, c4 - c3, c1 - c4], axis=1)
    elen = np.linalg.norm(edges, axis=2)
    chord_x = 0.5 * ((c2 - c1) + (c3 - c4))[:, 0]

    deg = elen.min(axis=1) < T_EDGE * Ls
    if deg.any():
        add("fatal", "DEGENERATE_CORNERS", None, f"repeated / coincident corners (edge < {T_EDGE:g} L)", deg)
    zero = area <= T_AREA * Ls**2
    if zero.any():
        add("fatal", "ZERO_AREA", None, f"panel area <= {T_AREA:g} L^2", zero)
    inv = (~zero) & ((nhat[:, 2] <= 0) | (chord_x <= 0))
    if inv.any():
        add("fatal", "INVERTED_PANEL", None, "normal not upward (n_z <= 0) or chord not downstream: panels must be defined "
            "left to right with corners 1-2 along the free stream; a reflection is not a rotation", inv)
    tri = np.stack([np.cross(c2 - c1, c4 - c1), np.cross(c3 - c2, c1 - c2), np.cross(c4 - c3, c2 - c3), np.cross(c1 - c4, c3 - c4)], 1)
    fold = ~deg & ~(np.einsum("nkd,nd->nk", tri, nraw) > 0).all(axis=1)          # incl. symmetric bow-ties (zero area)
    if fold.any():
        add("fatal", "FOLDED_PANEL", None, "self-intersecting or non-convex (bow-tie / dart) quadrilateral", fold)
    sub = 0.5 * (np.linalg.norm(np.cross(c2 - c1, c3 - c1), axis=1) + np.linalg.norm(np.cross(c3 - c1, c4 - c1), axis=1))
    warp = (np.abs(np.sum((c2 - c1) * nhat, 1)) + np.abs(np.sum((c4 - c1) * nhat, 1))) / np.where(d_p > 0, d_p, 1.0)
    nonpl = warp > T_WARP
    if nonpl.any():
        add("warning", "NONPLANAR_PANEL", None, f"warped panels (warp / d_p > {T_WARP:g}); unsupported by the planar DLM", nonpl)

    # aspect ratio and skew (on valid panels)
    ok = ~(zero | deg)
    p1, p3 = c1 + 0.25 * (c2 - c1), c4 + 0.25 * (c3 - c4)
    sw = np.hypot((p3 - p1)[:, 1], (p3 - p1)[:, 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        ar = np.where(ok & (chord_x > 0), sw / chord_x, np.nan)
        arx = np.fmax(ar, 1.0 / ar)
    high_ar = arx > T_ASPECT
    if high_ar.any():
        add("warning", "ASPECT_RATIO", None, f"panel aspect ratio max(AR, 1/AR) > {T_ASPECT:g}", high_ar)
    ang = np.stack([_angle_deg(edges[:, k], -edges[:, k - 1]) for k in range(4)], 1)
    skew = np.where(ok[:, None], np.abs(ang - 90.0), np.nan)
    sk = np.max(np.where(np.isnan(skew), -np.inf, skew), axis=1) > T_SKEW
    if sk.any():
        add("warning", "SKEW", None, f"corner angle deviates more than {T_SKEW:g} deg from 90 deg", sk)

    # adjacency, gaps, normal consistency
    A = pm.adjacency
    bad_adj = np.zeros(n, bool)
    gap = 0.0
    nang = np.zeros(n)
    rev = {0: 1, 1: 0, 2: 3, 3: 2}
    shared = {1: ((1, 2), (0, 3)), 3: ((3, 2), (0, 1))}      # downstream: p(2,3)=q(1,4); outboard: p(4,3)=q(1,2)
    for k in range(4):
        q = A[:, k]
        has = q >= 0
        outr = has & ((q >= n) | (q < -1))
        bad_adj |= outr
        has &= ~outr
        p_idx = np.flatnonzero(has)
        qq = q[has]
        back = A[qq, rev[k]] != p_idx
        diff_surf = pm.surface_index[qq] != pm.surface_index[p_idx]
        bad_adj[p_idx[back | diff_surf]] = True
        if k in shared:
            (a, b), (c, d) = shared[k]
            gp = np.maximum(np.linalg.norm(C[p_idx, a] - C[qq, c], axis=1), np.linalg.norm(C[p_idx, b] - C[qq, d], axis=1))
            g_rel = gp / Ls[p_idx]
            gap = max(gap, float(g_rel.max()) if len(g_rel) else 0.0)
            gmask = np.zeros(n, bool)
            gmask[p_idx[g_rel > T_GAP]] = True
            if gmask.any():
                add("fatal", "GAP_AT_SHARED_EDGE", None, f"neighbouring panels do not share their edge (> {T_GAP:g} L): gap or "
                    "overlap at a segment boundary / non-matching boundary", gmask)
            an = _angle_deg(nraw[p_idx], nraw[qq])
            nang[p_idx] = np.maximum(nang[p_idx], np.nan_to_num(an))
    if bad_adj.any():
        add("fatal", "INVALID_ADJACENCY", None, "adjacency is not symmetric, out of range or crosses surfaces", bad_adj)
    nf = nang > T_NORMAL_FATAL
    if nf.any():
        add("fatal", "INCONSISTENT_NORMALS", None, f"normal flips between neighbours (> {T_NORMAL_FATAL:g} deg)", nf)
    nw = (nang > T_NORMAL_WARN) & ~nf
    if nw.any():
        add("warning", "NORMAL_CREASE", None, f"normals of neighbours differ by more than {T_NORMAL_WARN:g} deg", nw)

    # topology per surface (V - E + F = 1, boundary edges)
    topo = {}
    for k, sid in enumerate(pm.surface_ids):
        P = pm.panel_nodes[pm.surface_index == k]
        e = np.sort(np.stack([P[:, [0, 1]], P[:, [1, 2]], P[:, [2, 3]], P[:, [3, 0]]], 1).reshape(-1, 2), axis=1)
        ue, cnt = np.unique(e, axis=0, return_counts=True)
        V = len(np.unique(P))
        topo[sid] = {"V": int(V), "E": int(len(ue)), "F": int(len(P)), "euler": int(V - len(ue) + len(P)),
                     "boundary_edges": int((cnt == 1).sum()), "nonmanifold_edges": int((cnt > 2).sum())}
        if topo[sid]["euler"] != 1 or topo[sid]["nonmanifold_edges"]:
            add("fatal", "TOPOLOGY", f"surface {sid!r}: V - E + F = {topo[sid]['euler']} (expected 1, a disk)",
                f"surface {sid!r} is not a single conforming sheet")

    # ids
    for name, lst in (("panel key", pm.panel_key.tolist()), ("surface id", pm.surface_ids), ("segment key", pm.segment_keys),
                      ("control key", pm.control_keys)):
        if len(set(lst)) != len(lst):
            add("fatal", "DUPLICATE_ID", None, f"duplicate {name}s")

    # overlap between surfaces (collocation points of one surface on panels of another)
    if len(pm.surface_ids) > 1:
        pj = 0.5 * (c1 + c4) + 0.75 * 0.5 * ((c2 - c1) + (c3 - c4))
        for a in range(len(pm.surface_ids)):
            for b in range(len(pm.surface_ids)):
                if a == b:
                    continue
                ma, mb = pm.surface_index == a, pm.surface_index == b
                d, _q, _io = point_quad_distance(pj[ma], C[mb])
                hit = d <= T_OVERLAP * max(surf_L[pm.surface_ids[a]], surf_L[pm.surface_ids[b]])
                if hit.any():
                    m = np.zeros(n, bool)
                    m[np.flatnonzero(ma)[hit]] = True
                    add("fatal", "SURFACE_OVERLAP", None, f"surface {pm.surface_ids[a]!r} overlaps surface {pm.surface_ids[b]!r}", m)

    # control surfaces (topology level only)
    ctl = _control_checks(pm, surf_L, add)

    # discretisation (coarse warnings)
    disc = []
    for s in pm.surfaces:
        if s.n_chord < COARSE_NCHORD:
            disc.append(f"surface {s.id!r}: n_chord = {s.n_chord} < {COARSE_NCHORD}")
        for g in s.segments:
            if g.n_span < COARSE_NSPAN:
                disc.append(f"segment {s.id}/{g.id}: n_span = {g.n_span} < {COARSE_NSPAN}")
    dx_ratio = None
    if b_ref_m and k_max:
        lam = 2 * np.pi * b_ref_m / k_max
        dx_ratio = float(np.nanmax(np.where(ok, chord_x, np.nan)) / lam)
        if dx_ratio > COARSE_DX_LAMBDA:
            disc.append(f"max panel chord / wavelength at k_max = {dx_ratio:.3g} > {COARSE_DX_LAMBDA}")
    for m in disc:
        add("warning", "COARSE_DISCRETISATION", None, m)

    metrics = {}
    for k, sid in enumerate(pm.surface_ids):
        m = pm.surface_index == k
        L = surf_L[sid]
        okm = m & ok
        metrics[sid] = {
            "L_m": L, "n_panels": int(m.sum()), "area_total_m2": float(area[m].sum()),
            "area_min_rel_L2": float(area[m].min() / L**2) if m.any() else None,
            "edge_min_rel_L": float(elen[m].min() / L) if m.any() else None,
            "aspect_max": float(np.nanmax(arx[okm])) if okm.any() else None,
            "skew_max_deg": float(np.nanmax(skew[okm])) if okm.any() else None,
            "warp_max_rel": float(warp[m].max()) if m.any() else None,
            "subtriangle_area_mismatch_rel": float(np.max(np.abs(sub[m] - area[m]) / np.where(d_p[m] > 0, d_p[m], 1) ** 2)) if m.any() else None,
            "normal_max_neighbour_angle_deg": float(nang[m].max()) if m.any() else None,
            "unit_normal_error_max": float(np.max(np.abs(np.linalg.norm(nhat[m], axis=1) - 1))) if m.any() else None,
            "topology": topo[sid],
        }
    rep = {
        "schema": "aerocase-mesh-quality/1",
        "valid": not any(f["level"] == "fatal" for f in find),
        "convergence": CONVERGENCE,
        "thresholds": {"area_rel_L2": T_AREA, "edge_rel_L": T_EDGE, "gap_rel_L": T_GAP, "warp_rel_dp": T_WARP,
                       "overlap_rel_L": T_OVERLAP, "normal_warn_deg": T_NORMAL_WARN, "normal_fatal_deg": T_NORMAL_FATAL,
                       "aspect": T_ASPECT, "skew_deg": T_SKEW, "hinge_point_rel_L": T_HINGE_POINT,
                       "hinge_straight_rel_L": T_HINGE_STRAIGHT, "coarse_n_chord": COARSE_NCHORD,
                       "coarse_n_span": COARSE_NSPAN, "coarse_dx_over_lambda": COARSE_DX_LAMBDA},
        "findings": find,
        "n_fatal": sum(f["level"] == "fatal" for f in find),
        "n_warning": sum(f["level"] == "warning" for f in find),
        "max_shared_edge_gap_rel_L": gap,
        "dx_over_lambda_at_kmax": dx_ratio,
        "metrics": metrics,
        "control_surfaces": ctl,
    }
    rep["_fatal_mask"], rep["_warning_mask"] = fatal_mask, warn_mask      # stripped before serialisation
    return rep


def _control_checks(pm: PanelMesh, surf_L: dict, add) -> dict:
    out = {}
    for a, b, p in pm.control_overlaps:
        m = np.zeros(pm.n, bool)
        m[p] = True
        add("fatal", "CONTROL_OVERLAP", None, f"control surfaces {a!r} and {b!r} share panels", m)
    for key, h in pm.hinges.items():
        c = h["control"]
        L = surf_L[h["surface"]]
        H = pm.nodes[h["nodes"]]
        axis = H[-1] - H[0]
        u = axis / np.linalg.norm(axis)
        rel = H - H[0]
        dev = np.linalg.norm(rel - np.outer(rel @ u, u), axis=1)
        straight = float(dev.max() / L)
        mask = pm.control_mask(key)
        info = {"type": c.type, "parent_surface": h["surface"], "n_panels": int(mask.sum()),
                "panel_keys": [str(k) for k in pm.panel_key[mask]],
                "hinge_axis_m": [H[0].tolist(), H[-1].tolist()], "hinge_unit_vector": u.tolist(),
                "spanwise_extent_m": [float(H[0][1]), float(H[-1][1])],
                "positive_rotation": "right-hand rule about the hinge axis directed inboard -> outboard hinge point "
                                     "(trailing edge down for a left-to-right surface, x aft, z up)",
                "hinge_straightness_rel_L": straight}
        if straight > T_HINGE_STRAIGHT:
            add("fatal", "HINGE_NOT_STRAIGHT", None, f"control surface {key!r}: hinge nodes deviate {straight:.3g} L from a "
                "straight axis (break fractions inconsistent across the segment kink)", mask)
        if c.hinge_axis_declared is not None:
            e = max(float(np.linalg.norm(c.hinge_axis_declared[0] - H[0])), float(np.linalg.norm(c.hinge_axis_declared[1] - H[-1]))) / L
            info["declared_hinge_axis_deviation_rel_L"] = e
            if e > T_HINGE_POINT:
                add("fatal", "HINGE_MISMATCH", None, f"control surface {key!r}: declared hinge axis is {e:.3g} L from the "
                    "mesh hinge line", mask)
        # first aft row: LE edge (c1-c4) on the hinge line
        first = mask & (pm.row == h["row"])
        Cf = pm.corners[first]
        e1 = np.concatenate([Cf[:, 0], Cf[:, 3]]) - H[0]
        on = float(np.max(np.linalg.norm(e1 - np.outer(e1 @ u, u), axis=1)) / L) if len(Cf) else 0.0
        info["hinge_edge_on_axis_rel_L"] = on
        if on > T_HINGE_EDGE and straight <= T_HINGE_STRAIGHT:
            add("fatal", "HINGE_EDGE_MISMATCH", None, f"control surface {key!r}: movable panel edges not on the hinge line", first)
        out[key] = info
    return out


def dlm_planar_suitability(pm: PanelMesh, geo_diags: list, quality: dict, symmetry: str = "none") -> dict:
    """Capability level 5 (preregistration §4). Returns {"suitable": bool, "reasons": [...], "aeromesh_check": ...}."""
    reasons = []
    if not quality["valid"]:
        reasons.append("mesh has fatal quality findings")
    for d in geo_diags:
        if d["level"] == "unsupported":
            reasons.append(f"{d['code']}: {d['message']}")
    if any(f["code"] == "NONPLANAR_PANEL" for f in quality["findings"]):
        reasons.append("warped panels")
    for k, sid in enumerate(pm.surface_ids):
        z = pm.nodes[pm.node_surface == k][:, 2]
        if np.ptp(z) > 1e-12 * quality["metrics"][sid]["L_m"]:
            reasons.append(f"surface {sid!r} is not horizontal-planar (z range {np.ptp(z):.3g} m)")
    if symmetry != "none" and len(pm.nodes) and pm.nodes[:, 1].min() < -1e-12:
        reasons.append("symmetry plane y = 0 requires y >= 0 for every corner")
    chk = None
    if quality["valid"]:
        try:
            chk = pm.to_aeromesh().check()
        except ValueError as e:
            reasons.append(f"aero3d.mesh.AeroMesh.check: {e}")
    return {"suitable": not reasons, "reasons": sorted(set(reasons)), "aeromesh_check": chk}


def public(rep: dict) -> dict:
    return {k: v for k, v in rep.items() if not k.startswith("_")}


__all__ = ["check", "dlm_planar_suitability", "public", "ADJ_ORDER", "CONVERGENCE"]
