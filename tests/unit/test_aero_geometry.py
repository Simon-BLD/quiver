"""M9.3 unit tests: segmented lifting-surface geometry, conforming panel mesh, quality report, control-surface topology,
FEM-guided reference points, invariance, export format and structural-aerodynamic geometric diagnostics.
Criteria IDs refer to docs/m9_3_preregistration.md. Geometry only: no VLM/DLM evaluation."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
from aerocase import aerogeom, aeromesh, ccx_fixtures, coverage, meshio, meshquality  # noqa: E402
from aerocase.schema import Validator  # noqa: E402
from agard_flutter.aero3d.mesh import trapezoidal_wing  # noqa: E402

D4_MEASURED_RATIO = 1.9628522961855004     # deviation D4 (tapered trapezoid 4x6 -> 8x12)
FRAME = [{"id": "w", "origin": {"value": [0.0, 0.0, 0.0], "unit": "m"}, "x_axis": [1.0, 0.0, 0.0], "y_axis": [0.0, 1.0, 0.0]}]


def P(x, unit="m", frame=None):
    d = {"coordinates": {"value": [float(v) for v in x], "unit": unit}}
    if frame:
        d["frame"] = frame
    return d


def Lq(v, unit="m"):
    return {"value": float(v), "unit": unit}


def surface(stations, segments, bands=((4, "uniform"),), breaks=None, sid="wing", **kw):
    s = {"id": sid, "kind": "segmented", "chordwise": {"bands": [{"n": n, "spacing": sp} for n, sp in bands]},
         "stations": stations, "segments": segments}
    if breaks is not None:
        s["chordwise"]["chord_breaks"] = breaks
    s.update(kw)
    return s


def resolve(surfs, frames=FRAME, base=ROOT, sources=None, aero_frame="w"):
    aero = {"frame": aero_frame, "surfaces": surfs if isinstance(surfs, list) else [surfs]}
    if sources:
        aero["geometry_sources"] = sources
    return aerogeom.resolve(aero, frames, base)


def mesh_of(surfs, **kw):
    g = resolve(surfs, **kw)
    assert not g.fatal, g.diagnostics
    return g, aeromesh.build(g)


def trap(n_c=4, n_s=6, cs="uniform", ss="uniform"):
    st = [{"id": "root", "le": P([0, 0, 0]), "chord": Lq(1.0)}, {"id": "tip", "le": P([0.6, 2.0, 0]), "chord": Lq(0.4)}]
    return surface(st, [{"id": "s1", "stations": ["root", "tip"], "n_span": n_s, "span_spacing": ss}], bands=((n_c, cs),))


def three_seg(bands=((6, "uniform"), (2, "uniform")), breaks=(0.72,), controls=None):
    st = [{"id": "root", "le": P([0, 0, 0]), "chord": Lq(2.0)},
          {"id": "k1", "le": P([0.3, 1.5, 0]), "chord": Lq(1.6)},
          {"id": "k2", "le": P([0.8, 3.5, 0]), "chord": Lq(1.2)},
          {"id": "tip", "le": P([1.6, 5.5, 0]), "chord": Lq(0.6)}]
    sg = [{"id": "a", "stations": ["root", "k1"], "n_span": 3, "span_spacing": "uniform"},
          {"id": "b", "stations": ["k1", "k2"], "n_span": 4, "span_spacing": "uniform"},
          {"id": "c", "stations": ["k2", "tip"], "n_span": 5, "span_spacing": "cosine"}]
    s = surface(st, sg, bands=bands, breaks=list(breaks))
    if controls:
        s["control_surfaces"] = controls
    return s


# ------------------------------------------------------------------------------------------- analytic geometry (A, N)
def test_rectangular_area_normals_and_order():
    st = [{"id": "r", "le": P([0, 0, 0]), "chord": Lq(6.0, "ft")}, {"id": "t", "le": P([0, 20, 0], "ft"), "chord": Lq(6.0, "ft")}]
    g, m = mesh_of(surface(st, [{"id": "s", "stations": ["r", "t"], "n_span": 20, "span_spacing": "uniform"}], bands=((10, "uniform"),)))
    am = m.to_aeromesh()
    assert am.area.sum() == pytest.approx(120 * 0.3048**2, rel=1e-12)                        # A2
    assert np.abs(np.linalg.norm(am.normal, axis=1) - 1).max() <= 1e-14                      # N1
    assert np.abs(am.normal - [0, 0, 1]).max() <= 1e-14                                       # N2
    assert np.array_equal(m.strip, np.repeat(np.arange(20), 10)) and np.array_equal(m.row, np.tile(np.arange(10), 20))
    assert m.panel_key[0] == "wing/s/j0/i0" and m.panel_key[-1] == "wing/s/j19/i9"


@pytest.mark.parametrize("cs,ss", [("uniform", "uniform"), ("cosine", "cosine"), ("uniform", "cosine")])
def test_single_segment_equals_trapezoidal_wing_arithmetic(cs, ss):
    _g, m = mesh_of(trap(5, 7, cs, ss))
    ref = trapezoidal_wing(root_le=(0, 0, 0), root_chord=1.0, tip_le=(0.6, 2.0, 0), tip_chord=0.4, n_chord=5, n_span=7,
                           chord_spacing=cs, span_spacing=ss)
    assert np.array_equal(m.corners, ref.corners)                                             # same arithmetic, bitwise
    assert m.to_aeromesh().area.sum() == pytest.approx(0.5 * 1.4 * 2.0, rel=1e-12)            # A2 trapezoid
    f = aerogeom.spacing(5, cs)
    G = m.nodes.reshape(8, 6, 3)
    assert np.abs((G[0, :, 0] - 0) / 1.0 - f).max() <= 1e-15                                  # D2


def test_multisegment_area_shared_boundaries_and_topology():
    _g, m = mesh_of(three_seg())
    am = m.to_aeromesh()
    exact = 0.5 * (2.0 + 1.6) * 1.5 + 0.5 * (1.6 + 1.2) * 2.0 + 0.5 * (1.2 + 0.6) * 2.0
    assert am.area.sum() == pytest.approx(exact, rel=1e-12)                                   # A2
    assert m.n == 8 * (3 + 4 + 5)                                                             # D1
    q = meshquality.check(m)
    assert q["valid"] and q["max_shared_edge_gap_rel_L"] == 0.0                               # C1 bitwise
    assert q["metrics"]["wing"]["subtriangle_area_mismatch_rel"] <= 1e-12                     # A3
    assert q["metrics"]["wing"]["area_min_rel_L2"] > 1e-12                                    # A1
    t = q["metrics"]["wing"]["topology"]
    assert t["euler"] == 1 and t["boundary_edges"] == 2 * (8 + 12) and t["nonmanifold_edges"] == 0   # C2
    A = m.adjacency                                                                           # C3
    for k, r in ((0, 1), (2, 3)):
        has = A[:, k] >= 0
        assert np.array_equal(A[A[has, k], r], np.flatnonzero(has))
    assert len(set(m.panel_key.tolist())) == m.n                                              # C4
    # segment boundaries: station rows identical in both adjacent segments
    rows = m.station_rows["wing"]
    G = m.nodes.reshape(-1, 9, 3)
    for j, st in zip(rows, m.surfaces[0].stations):
        assert np.array_equal(G[j, 0], st.le)


def test_dihedral_segment_normal_is_analytic():
    st = [{"id": "r", "le": P([0, 0, 0]), "chord": Lq(1.0)}, {"id": "t", "le": P([0.5, 3.0, 0.4]), "chord": Lq(0.5)}]
    g, m = mesh_of(surface(st, [{"id": "s", "stations": ["r", "t"], "n_span": 4, "span_spacing": "uniform"}]))
    assert "NONPLANAR_SURFACE" in g.codes("unsupported")
    n_exact = np.cross([1, 0, 0], [0.5, 3.0, 0.4])
    n_exact /= np.linalg.norm(n_exact)
    assert np.abs(m.to_aeromesh().normal - n_exact).max() <= 1e-12                            # N3
    assert (m.to_aeromesh().normal[:, 2] > 0).all()
    dlm = meshquality.dlm_planar_suitability(m, g.diagnostics, meshquality.check(m))
    assert not dlm["suitable"]


# ------------------------------------------------------------------------------------------- refinement (D3, D4)
def test_uniform_refinement_nests_nodes_and_halves_diagonals():
    _g, c = mesh_of(trap(4, 6))
    _g, f = mesh_of(trap(8, 12))
    L = np.linalg.norm(np.ptp(c.nodes, axis=0))
    d = np.min(np.linalg.norm(c.nodes[:, None, :] - f.nodes[None, :, :], axis=2), axis=1)
    assert d.max() <= 1e-14 * L                                                               # D3
    assert c.to_aeromesh().area.sum() == pytest.approx(f.to_aeromesh().area.sum(), rel=1e-12)

    def dmax(m):
        C = m.corners
        return max(np.linalg.norm(C[:, 2] - C[:, 0], axis=1).max(), np.linalg.norm(C[:, 3] - C[:, 1], axis=1).max())
    # D4 as pre-registered ("ratio 2 +- 1e-9 on a trapezoid") is NOT met on the tapered trapezoid: the station map
    # le(s) + f c(s) is bilinear (f s term) when the chord varies, so refined panels are not similar to the coarse ones.
    # Deviation D4 (verification_logs/M9_3_verification_report.md): the measured ratio is recorded, the criterion unchanged.
    ratio = dmax(c) / dmax(f)
    assert abs(ratio - 2.0) > 1e-9 and ratio == pytest.approx(D4_MEASURED_RATIO, abs=1e-12)
    # supplementary (affine map, untapered planform): exact halving
    s = trap(4, 6)
    s["stations"][1]["chord"] = Lq(1.0)
    s2 = copy.deepcopy(s)
    s2["chordwise"]["bands"][0]["n"], s2["segments"][0]["n_span"] = 8, 12
    assert dmax(mesh_of(s)[1]) / dmax(mesh_of(s2)[1]) == pytest.approx(2.0, abs=1e-9)


def test_valid_mesh_is_never_labelled_converged():
    _g, m = mesh_of(trap())
    q = meshquality.check(m)
    assert q["convergence"].startswith("not_assessed") and "converged" not in json.dumps(meshquality.public(q)).replace("not_assessed", "")


# ------------------------------------------------------------------------------------------- invariance (I1-I4)
def _rot(seed):
    rng = np.random.default_rng(seed)
    Q, R = np.linalg.qr(rng.normal(size=(3, 3)))
    Q = Q * np.sign(np.diag(R))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


@pytest.mark.parametrize("seed", range(5))
def test_frame_invariance_translation_rotation(seed):
    s0 = three_seg()
    _g, m0 = mesh_of(s0)
    L = np.linalg.norm(np.ptp(m0.nodes, axis=0))
    R = _rot(seed)
    t = np.random.default_rng(100 + seed).uniform(-10 * L, 10 * L, 3)
    # the aerodynamic frame "w" is posed in global by (R, t); the input coordinates are given in global
    frames = [{"id": "w", "origin": {"value": t.tolist(), "unit": "m"}, "x_axis": R[:, 0].tolist(), "y_axis": R[:, 1].tolist()}]
    s1 = copy.deepcopy(s0)
    for st in s1["stations"]:
        x = np.array(st["le"]["coordinates"]["value"])
        st["le"] = P(R @ x + t, frame="global")
    _g, m1 = mesh_of(s1, frames=frames)
    assert np.abs(m1.nodes - m0.nodes).max() <= 1e-12 * L                                     # I1
    assert np.array_equal(m1.panel_nodes, m0.panel_nodes) and np.array_equal(m1.panel_key, m0.panel_key)
    a0, a1 = m0.to_aeromesh(), m1.to_aeromesh()
    assert np.abs(a1.area / a0.area - 1).max() <= 1e-12
    # I2: geometry expressed in global = R (canonical); normals rotate with R; handedness preserved
    mg = aeromesh.transformed(m0, R, t)
    ag = mg.to_aeromesh()
    assert np.abs(ag.normal - a0.normal @ R.T).max() <= 1e-12
    # handedness: (P3 - P1) x chord . n. The pre-registered expression "> 0" has a sign error (y x x = -z with an upward
    # normal): it is NEGATIVE for every valid panel. Deviation I2 (M9.3 report); the invariant tested is the sign, which
    # must be negative for all panels before and after the rotation (a reflection would flip it).
    hand0 = np.einsum("ij,ij->i", np.cross(a0.P3 - a0.P1, a0.mean_chord_vector), a0.normal)
    hand = np.einsum("ij,ij->i", np.cross(ag.P3 - ag.P1, ag.mean_chord_vector), ag.normal)
    assert (hand0 < 0).all() and (hand < 0).all()


def test_reflection_is_refused_and_detected_as_inversion():
    _g, m = mesh_of(trap())
    with pytest.raises(ValueError, match="IMPROPER_ROTATION"):
        aeromesh.transformed(m, np.diag([1.0, -1.0, 1.0]), np.zeros(3))                       # N4
    import dataclasses
    mirrored = dataclasses.replace(m, nodes=m.nodes * [1.0, -1.0, 1.0])                        # reflection without re-ordering
    q = meshquality.check(mirrored)
    assert not q["valid"] and "INVERTED_PANEL" in [f["code"] for f in q["findings"]]


@pytest.mark.parametrize("unit,f", [("in", 0.0254), ("ft", 0.3048), ("mm", 1e-3)])
def test_unit_invariance(unit, f):
    s = three_seg()
    _g, m0 = mesh_of(s)
    s1 = copy.deepcopy(s)
    for st in s1["stations"]:
        st["le"] = P(np.array(st["le"]["coordinates"]["value"]) / f, unit)
        st["chord"] = Lq(st["chord"]["value"] / f, unit)
    _g, m1 = mesh_of(s1)
    L = np.linalg.norm(np.ptp(m0.nodes, axis=0))
    assert np.abs(m1.nodes - m0.nodes).max() <= 1e-12 * L                                     # I3


def test_station_and_segment_order_permutations_are_bitwise_invariant():
    s = three_seg(controls=[{"id": "fl", "type": "flap", "stations": ["root", "k1"], "hinge_break": 0}])
    _g, m0 = mesh_of(s)
    p = copy.deepcopy(s)
    p["stations"] = p["stations"][::-1]
    p["segments"] = [p["segments"][2], p["segments"][0], p["segments"][1]]
    for g in p["segments"]:
        g["stations"] = g["stations"][::-1]                                                   # declared tip -> root
    p["control_surfaces"][0]["stations"] = ["k1", "root"]
    _g, m1 = mesh_of(p)
    assert np.array_equal(m0.nodes, m1.nodes) and np.array_equal(m0.panel_nodes, m1.panel_nodes)          # I4
    assert np.array_equal(m0.panel_key, m1.panel_key)
    assert set(m0.panel_key[m0.control_mask("wing/fl")]) == set(m1.panel_key[m1.control_mask("wing/fl")])  # H4
    assert all(g.declared_reversed for g in m1.surfaces[0].segments)


# ------------------------------------------------------------------------------------------- control surfaces (H)
def test_flap_and_aileron_panel_sets_hinges_and_convention():
    ctl = [{"id": "flap", "type": "flap", "stations": ["root", "k1"], "hinge_break": 0},
           {"id": "ail", "type": "aileron", "stations": ["k2", "tip"], "hinge_break": 0}]
    s = three_seg(controls=ctl)
    s["stations"][2]["chord_breaks"] = [0.75]
    s["stations"][3]["chord_breaks"] = [0.75]
    _g, m = mesh_of(s)
    q = meshquality.check(m)
    assert q["valid"], q["findings"]
    fl, ai = m.control_mask("wing/flap"), m.control_mask("wing/ail")
    assert fl.sum() == 2 * 3 and ai.sum() == 2 * 5                                            # H3 counts
    assert set(m.row[fl]) == {6, 7} and not (fl & ai).any()
    for key in ("wing/flap", "wing/ail"):
        info = q["control_surfaces"][key]
        assert info["hinge_straightness_rel_L"] <= 1e-9 and info["hinge_edge_on_axis_rel_L"] <= 1e-12
    # hinge lies at the break fraction of each station
    h = m.hinges["wing/ail"]
    H = m.nodes[h["nodes"]]
    st = m.surfaces[0].stations
    assert np.abs(H[0] - (st[2].le + 0.75 * st[2].chord_vec)).max() <= 1e-15
    # H6: positive rotation about inboard->outboard axis moves the TE down
    u = (H[-1] - H[0]) / np.linalg.norm(H[-1] - H[0])
    te = m.nodes[[n for n in range(len(m.nodes)) if m.node_i[n] == 8 and h["nodes"][0] // 9 <= n // 9 <= h["nodes"][-1] // 9]]
    d = np.radians(5.0)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    Rr = np.eye(3) + np.sin(d) * K + (1 - np.cos(d)) * K @ K
    moved = (te - H[0]) @ Rr.T + H[0]
    assert (moved[:, 2] - te[:, 2] < 0).all()


def test_hinge_across_kink_straight_vs_not_straight():
    # straight hinge across the k1 kink: choose break at k1 on the straight line root-hinge -> k2-hinge
    st = [{"id": "root", "le": P([0, 0, 0]), "chord": Lq(2.0), "chord_breaks": [0.7]},
          {"id": "k1", "le": P([0.3, 1.5, 0]), "chord": Lq(1.6)},
          {"id": "k2", "le": P([0.8, 3.5, 0]), "chord": Lq(1.2), "chord_breaks": [0.75]}]
    h0, h2 = np.array([1.4, 0, 0]), np.array([0.8 + 0.9, 3.5, 0])
    hk = h0 + (1.5 / 3.5) * (h2 - h0)
    st[1]["chord_breaks"] = [{"coordinates": {"value": hk.tolist(), "unit": "m"}}]            # break by reference point (H1)
    sg = [{"id": "a", "stations": ["root", "k1"], "n_span": 3, "span_spacing": "uniform"},
          {"id": "b", "stations": ["k1", "k2"], "n_span": 4, "span_spacing": "uniform"}]
    ctl = [{"id": "f", "type": "flap", "stations": ["root", "k2"], "hinge_break": 0}]
    _g, m = mesh_of(surface(st, sg, bands=((4, "uniform"), (2, "uniform")), control_surfaces=ctl))
    q = meshquality.check(m)
    assert q["valid"] and q["control_surfaces"]["wing/f"]["hinge_straightness_rel_L"] <= 1e-9          # H2 pass
    st2 = copy.deepcopy(st)
    st2[1]["chord_breaks"] = [0.7]
    _g, m2 = mesh_of(surface(st2, sg, bands=((4, "uniform"), (2, "uniform")), control_surfaces=ctl))
    assert "HINGE_NOT_STRAIGHT" in [f["code"] for f in meshquality.check(m2)["findings"]]                # H2 fail


def test_hinge_break_point_off_chord_and_invalid_controls():
    st = [{"id": "root", "le": P([0, 0, 0]), "chord": Lq(1.0), "chord_breaks": [{"coordinates": {"value": [0.7, 0, 0.01], "unit": "m"}}]},
          {"id": "tip", "le": P([0.5, 3, 0]), "chord": Lq(0.5)}]
    sg = [{"id": "s", "stations": ["root", "tip"], "n_span": 3, "span_spacing": "uniform"}]
    g = resolve(surface(st, sg, bands=((3, "uniform"), (1, "uniform")), breaks=[0.75]))
    assert "HINGE_OFF_CHORD" in g.codes("fatal")                                              # H1
    st[0]["chord_breaks"] = [1.2]
    assert "BREAKS_INVALID" in resolve(surface(st, sg, bands=((3, "uniform"), (1, "uniform")))).codes("fatal")      # H5
    st[0]["chord_breaks"] = [0.75]
    bad = surface(st, sg, bands=((3, "uniform"), (1, "uniform")), breaks=[0.75],
                  control_surfaces=[{"id": "c", "type": "flap", "stations": ["root", "nope"], "hinge_break": 0}])
    assert "CONTROL_EXTENT_INVALID" in resolve(bad).codes("fatal")
    bad["control_surfaces"] = [{"id": "c", "type": "flap", "stations": ["root", "tip"], "hinge_break": 3}]
    assert "HINGE_BREAK_INVALID" in resolve(bad).codes("fatal")


def test_panel_keys_stable_when_another_surface_is_added():
    w = three_seg(controls=[{"id": "fl", "type": "flap", "stations": ["root", "k1"], "hinge_break": 0}])
    _g, m0 = mesh_of(w)
    tail = surface([{"id": "r", "le": P([6, 0, 0.5]), "chord": Lq(1.0)}, {"id": "t", "le": P([6.5, 2, 0.5]), "chord": Lq(0.5)}],
                   [{"id": "s", "stations": ["r", "t"], "n_span": 3, "span_spacing": "uniform"}], sid="htail")
    g, m1 = mesh_of([tail, w])
    assert "MULTIPLE_SURFACES" in g.codes("unsupported")
    assert set(m0.panel_key[m0.control_mask("wing/fl")]) == set(m1.panel_key[m1.control_mask("wing/fl")])   # H4
    assert meshquality.check(m1)["valid"]


# ------------------------------------------------------------------------------------------- section diagnostics / Q
@pytest.mark.parametrize("tip,code,level", [
    ({"id": "tip", "le": P([0.5, 3, 0]), "chord": Lq(0.0)}, "DEGENERATE_CHORD", "fatal"),
    ({"id": "tip", "le": P([1.0, 3, 0]), "te": P([0.5, 3, 0])}, "INVERTED_SECTION", "fatal"),
    ({"id": "tip", "le": P([0.5, 3, 0]), "te": P([1.0, 3, -0.05])}, "TWISTED_SECTION", "unsupported"),
    ({"id": "tip", "le": P([0.5, 3, 0]), "te": P([1.0, 3.1, 0])}, "NON_STREAMWISE_CHORD", "unsupported"),
    ({"id": "tip", "le": P([0.0, 0.0, 0]), "chord": Lq(0.5)}, "DEGENERATE_SEGMENT", "fatal"),
    ({"id": "tip", "le": P([0.5, 0, 2]), "chord": Lq(0.5)}, "UNSUPPORTED_ORIENTATION", "fatal"),
])
def test_section_diagnostics(tip, code, level):
    st = [{"id": "root", "le": P([0, 0, 0]), "chord": Lq(1.0)}, tip]
    g = resolve(surface(st, [{"id": "s", "stations": ["root", "tip"], "n_span": 3, "span_spacing": "uniform"}]))
    assert code in g.codes(level), g.diagnostics


def test_twisted_mesh_is_represented_and_flagged_nonplanar():
    st = [{"id": "root", "le": P([0, 0, 0]), "chord": Lq(1.0)}, {"id": "tip", "le": P([0.5, 3, 0]), "te": P([1.0, 3, -0.05])}]
    g, m = mesh_of(surface(st, [{"id": "s", "stations": ["root", "tip"], "n_span": 3, "span_spacing": "uniform"}]))
    q = meshquality.check(m)
    assert q["valid"] and "NONPLANAR_PANEL" in [f["code"] for f in q["findings"] if f["level"] == "warning"]
    assert m.nodes[-1, 2] == pytest.approx(-0.05, abs=1e-15)                                 # not flattened
    assert not meshquality.dlm_planar_suitability(m, g.diagnostics, q)["suitable"]


def test_rounding_level_angle_is_regularised_and_logged():
    st = [{"id": "root", "le": P([0, 0, 0]), "te": P([1.0, 1e-13, 0])}, {"id": "tip", "le": P([0.5, 3, 0]), "chord": Lq(0.5)}]
    g, m = mesh_of(surface(st, [{"id": "s", "stations": ["root", "tip"], "n_span": 3, "span_spacing": "uniform"}]))
    reg = m.surfaces[0].stations[0].provenance["regularised"]
    assert 0 < reg["residual_angle_rad"] <= 1e-9 and m.surfaces[0].stations[0].chord_vec[1] == 0.0


def test_folded_and_degenerate_panels_from_corner_arrays():
    import dataclasses
    _g, m = mesh_of(trap(2, 2))
    n = m.nodes.copy()
    pn = m.panel_nodes.copy()
    pn[0] = pn[0][[0, 2, 1, 3]]                                                               # bow-tie
    q = meshquality.check(dataclasses.replace(m, panel_nodes=pn))
    assert "FOLDED_PANEL" in [f["code"] for f in q["findings"]]
    n[pn[1][1]] = n[pn[1][0]]                                                                 # repeated corner
    q = meshquality.check(dataclasses.replace(m, nodes=n))
    assert {"DEGENERATE_CORNERS"} <= {f["code"] for f in q["findings"]}
    n2 = m.nodes.copy()
    n2[m.panel_nodes[0][2]] += [0.0, 0.0, 1e-3]                                              # gap / warp at a shared node
    q = meshquality.check(dataclasses.replace(m, nodes=n2))
    assert "NONPLANAR_PANEL" in [f["code"] for f in q["findings"]]


def test_gap_detected_from_corner_mismatch_and_duplicate_ids():
    import dataclasses
    _g, m = mesh_of(trap(2, 2))
    # give panel 0 its own copy of the shared node -> corners disagree with the neighbour
    nodes = np.vstack([m.nodes, m.nodes[m.panel_nodes[0][2]] + [1e-4, 0, 0]])
    pn = m.panel_nodes.copy()
    pn[0][2] = len(nodes) - 1
    extra = dict(node_surface=np.append(m.node_surface, 0), node_i=np.append(m.node_i, -1), node_j=np.append(m.node_j, -1))
    q = meshquality.check(dataclasses.replace(m, nodes=nodes, panel_nodes=pn, **extra))
    assert "GAP_AT_SHARED_EDGE" in [f["code"] for f in q["findings"]]
    keys = m.panel_key.copy()
    keys[1] = keys[0]
    assert "DUPLICATE_ID" in [f["code"] for f in meshquality.check(dataclasses.replace(m, panel_key=keys))["findings"]]
    adj = m.adjacency.copy()
    adj[0, 1] = 3
    assert "INVALID_ADJACENCY" in [f["code"] for f in meshquality.check(dataclasses.replace(m, adjacency=adj))["findings"]]


def test_coarse_and_aspect_warnings():
    _g, m = mesh_of(trap(2, 1))
    q = meshquality.check(m, b_ref_m=0.35, k_max=40.0)
    codes = [f["code"] for f in q["findings"] if f["level"] == "warning"]
    assert codes.count("COARSE_DISCRETISATION") == 3 and "ASPECT_RATIO" in codes          # AR 5.7 > 4
    _g, m = mesh_of(trap(6, 10))
    assert {f["code"] for f in meshquality.check(m)["findings"]} == set()


def test_chain_errors():
    st = [{"id": "a", "le": P([0, 0, 0]), "chord": Lq(1)}, {"id": "b", "le": P([0, 1, 0]), "chord": Lq(1)},
          {"id": "c", "le": P([0, 2, 0]), "chord": Lq(1)}, {"id": "d", "le": P([0, 3, 0]), "chord": Lq(1)}]
    g = resolve(surface(st, [{"id": "s1", "stations": ["a", "b"], "n_span": 1, "span_spacing": "uniform"},
                             {"id": "s2", "stations": ["b", "c"], "n_span": 1, "span_spacing": "uniform"},
                             {"id": "s3", "stations": ["b", "d"], "n_span": 1, "span_spacing": "uniform"}]))
    assert "BRANCHED_SEGMENTS" in g.codes("fatal")
    g = resolve(surface(st[:3], [{"id": "s1", "stations": ["a", "b"], "n_span": 1, "span_spacing": "uniform"}]))
    assert "DISCONNECTED_SEGMENTS" in g.codes("fatal")
    g = resolve(surface(st[:2], [{"id": "s1", "stations": ["a", "x"], "n_span": 1, "span_spacing": "uniform"}]))
    assert "STATION_UNKNOWN" in g.codes("fatal")


def test_overlapping_surfaces_detected():
    a = trap()
    b = copy.deepcopy(trap())
    b["id"] = "w2"
    b["stations"][0]["le"] = P([0.2, 0.5, 0])
    b["stations"][1]["le"] = P([0.5, 1.5, 0])
    _g, m = mesh_of([a, b])
    assert "SURFACE_OVERLAP" in [f["code"] for f in meshquality.check(m)["findings"]]


def test_freestream_not_x_is_unsupported():
    s = trap()
    s["freestream_direction"] = [0.0, 1.0, 0.0]
    g = resolve(s)
    assert "FREESTREAM_NOT_X" in g.codes("unsupported")


# ------------------------------------------------------------------------------------------- FEM-guided points (F3-F5)
@pytest.fixture()
def rotated_deck(tmp_path):
    """Synthetic S8 plate written in a rotated, translated CAD frame in mm (F4)."""
    ids, X, eids, conn = ccx_fixtures.quad8_grid(0.0, 400.0, 250.0, 900.0, 200.0, 4, 6)
    R = _rot(7)
    o = np.array([-120.0, 340.0, 55.0])
    Xc = (X - o) @ R                                                     # coordinates in the CAD frame
    p = tmp_path / "deck.inp"
    ccx_fixtures.write_inp(p, ids, Xc, "quad8", eids, conn, 2.7e-9, thickness=2.0)
    import hashlib
    frames = FRAME + [{"id": "cad", "parent": "w", "origin": {"value": o.tolist(), "unit": "mm"},
                       "x_axis": R[:, 0].tolist(), "y_axis": R[:, 1].tolist()}]
    src = {"id": "deck", "format": "calculix-inp", "path": "deck.inp", "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
           "frame": "cad", "length_unit": "mm"}
    return tmp_path, frames, src, ids, X


def _nearest(ids, X, x):
    return int(ids[np.argmin(np.linalg.norm(X - x, axis=1))])


def test_fem_guided_stations_through_rotated_frame(rotated_deck):
    base, frames, src, ids, X = rotated_deck
    st = [{"id": "root", "le": {"node": _nearest(ids, X, [0, 0, 0]), "source": "deck"},
           "te": {"node": _nearest(ids, X, [400, 0, 0]), "source": "deck"}},
          {"id": "tip", "le": {"node": _nearest(ids, X, [200, 900, 0]), "source": "deck"},
           "te": {"node": _nearest(ids, X, [450, 900, 0]), "source": "deck"}}]
    sg = [{"id": "s", "stations": ["root", "tip"], "n_span": 4, "span_spacing": "uniform"}]
    g, m = mesh_of(surface(st, sg), frames=frames, base=base, sources=[src])
    ref = [{"id": "root", "le": P([0, 0, 0], "mm"), "chord": Lq(400, "mm")}, {"id": "tip", "le": P([200, 900, 0], "mm"), "chord": Lq(250, "mm")}]
    _g, m0 = mesh_of(surface(ref, sg))
    assert np.abs(m.nodes - m0.nodes).max() <= 1e-12 * np.linalg.norm(np.ptp(m0.nodes, axis=0))   # F4
    assert g.surfaces[0].stations[0].provenance["le"]["method"] == "node"
    # F3: free coordinates equal to the (transformed) node position give the same mesh bitwise
    st2 = copy.deepcopy(st)
    st2[0]["le"] = {"coordinates": {"value": g.surfaces[0].stations[0].le.tolist(), "unit": "m"}}
    _g, m2 = mesh_of(surface(st2, sg), frames=frames, base=base, sources=[src])
    assert np.array_equal(m2.nodes, m.nodes)


def test_fem_guided_errors(rotated_deck):
    base, frames, src, ids, X = rotated_deck
    sg = [{"id": "s", "stations": ["root", "tip"], "n_span": 2, "span_spacing": "uniform"}]
    tip = {"id": "tip", "le": P([200, 900, 0], "mm"), "chord": Lq(250, "mm")}
    for le, code in (({"node": 999999, "source": "deck"}, "NODE_UNKNOWN"),
                     ({"node_group": [], "source": "deck", "reduction": "centroid"}, "EMPTY_NODE_GROUP"),
                     ({"node_set": "NOPE", "source": "deck", "reduction": "centroid"}, "NODE_SET_UNKNOWN"),
                     ({"node": 1, "source": "other"}, "SOURCE_UNKNOWN")):
        g = resolve(surface([{"id": "root", "le": le, "chord": Lq(0.4)}, tip], sg), frames=frames, base=base, sources=[src])
        assert code in g.codes("fatal"), (code, g.diagnostics)
    bad = dict(src, sha256="0" * 64)
    g = resolve(surface([{"id": "root", "le": {"node": 1, "source": "deck"}, "chord": Lq(0.4)}, tip], sg), frames=frames,
                base=base, sources=[bad])
    assert "SOURCE_CHECKSUM" in g.codes("fatal")


def test_solid_single_node_warns_physical_surface(tmp_path):
    ids, X, eids, conn = ccx_fixtures.hex20_block(1.0, 2.0, 0.1, 2, 2, 1)
    p = tmp_path / "solid.inp"
    ccx_fixtures.write_inp(p, ids, X, "hex20", eids, conn, 2700.0)
    import hashlib
    src = {"id": "s", "format": "calculix-inp", "path": "solid.inp", "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
           "frame": "w", "length_unit": "m"}
    top = int(ids[np.argmin(np.linalg.norm(X - [0, 0, 0.05], axis=1))])
    col = [int(i) for i in ids[(np.abs(X[:, 0]) < 1e-12) & (np.abs(X[:, 1]) < 1e-12)]]
    st = [{"id": "root", "le": {"node": top, "source": "s"}, "chord": Lq(1.0)}, {"id": "tip", "le": P([0, 2, 0]), "chord": Lq(1.0)}]
    sg = [{"id": "g", "stations": ["root", "tip"], "n_span": 2, "span_spacing": "uniform"}]
    g = resolve(surface(st, sg), base=tmp_path, sources=[src])
    assert "REFERENCE_ON_PHYSICAL_SURFACE" in g.codes("warning")
    st[0]["le"] = {"node_group": col, "source": "s", "reduction": "centroid"}
    g = resolve(surface(st, sg), base=tmp_path, sources=[src])
    assert not g.codes("warning") and abs(g.surfaces[0].stations[0].le[2]) <= 1e-15
    assert g.surfaces[0].stations[0].provenance["le"]["spread_m"][2] == pytest.approx(0.1)


# ------------------------------------------------------------------------------------------- export (S1-S4)
def test_export_round_trip_checksums_and_schema(tmp_path):
    ctl = [{"id": "flap", "type": "flap", "stations": ["root", "k1"], "hinge_break": 0}]
    g, m = mesh_of(three_seg(controls=ctl))
    q = meshquality.check(m)
    meta = {"schema": meshio.SCHEMA, "generator": "test", "source": {"id": "t", "path": "x", "sha256": "0" * 64, "schema_version": "x"},
            "aero_frame": {"id": "w", "rotation_to_global": np.eye(3).tolist(), "origin_global_m": [0, 0, 0]},
            "units": {"length": "m", "area": "m^2"}, "conventions": {}, "reference": {},
            "surfaces": [{"id": "wing", "stations": [], "segments": [], "bands": []}], "segment_keys": m.segment_keys,
            "control_keys": m.control_keys, "counts": {"panels": m.n, "nodes": len(m.nodes)}, "geometry_diagnostics": [],
            "quality": meshquality.public(q), "dlm_planar": {"suitable": True, "reasons": []},
            "capability": [{}] * 7}
    b = meshio.to_bytes(meshio.arrays_of(m), meta)
    assert b == meshio.to_bytes(meshio.arrays_of(m), meta)                                    # S2 determinism
    p = tmp_path / "m.aeromesh.npz"
    p.write_bytes(b)
    a, meta2 = meshio.read(p)
    ref = meshio.arrays_of(m)
    assert set(a) == set(ref) and all(np.array_equal(a[k], ref[k]) for k in ref)              # S1
    assert Validator(json.loads((ROOT / "schemas/aerocase-aero-mesh-1.0.schema.json").read_text(encoding="utf-8"))).errors(meta2) == []   # S4
    m2 = meshio.to_panelmesh(a, meta2)
    assert meshquality.check(m2)["valid"]
    a["area"] = a["area"].copy()
    a["area"][0] *= 1.0 + 1e-15
    bad = dict(a)
    bad["meta_json"] = np.array(json.dumps(meta2))
    from aerocase.modaldata import _npz_bytes
    p.write_bytes(_npz_bytes(bad))
    with pytest.raises(meshio.MeshFormatError, match="checksum"):                            # S3
        meshio.read(p)


# ------------------------------------------------------------------------------------------- coverage (V)
def test_coverage_verdicts():
    _g, m = mesh_of(trap(8, 8))
    u, v = np.meshgrid(np.linspace(0, 1, 21), np.linspace(0, 1, 21))
    le = np.column_stack([0.6 * v.ravel(), 2.0 * v.ravel(), 0 * v.ravel()])
    pts = le + np.column_stack([u.ravel() * (1.0 - 0.6 * v.ravel()), 0 * u.ravel(), 0 * u.ravel()])
    c = coverage.diagnostics(m, pts)
    assert c["verdict"] == "compatible" and c["surfaces"]["wing"]["collocation_outside_hull_fraction"] == 0.0   # V2
    L = np.linalg.norm(np.ptp(m.nodes, axis=0))
    assert coverage.diagnostics(m, pts + [0, 0, 0.1 * L])["verdict"] == "incompatible"                         # V3 shift
    assert coverage.diagnostics(m, pts * 1000.0)["verdict"] == "incompatible"                                  # mm read as m
    assert coverage.diagnostics(m, pts * [1, -1, 1])["verdict"] == "incompatible"                              # mirrored
    inner = pts[(u.ravel() > 0.15) & (u.ravel() < 0.85)]
    c = coverage.diagnostics(m, inner)
    assert c["verdict"] == "compatible_with_warnings" and c["surfaces"]["wing"]["collocation_outside_hull_fraction"] > 0
    assert c["surfaces"]["wing"]["edge_coverage_rel_mean_chord"]["leading_edge"] > 0.1                         # V4


def test_coverage_does_not_modify_inputs():
    _g, m = mesh_of(trap())
    pts = np.array([[0.1, 0.1, 0.0], [0.5, 1.0, 0.0], [0.9, 1.9, 0.0], [0.3, 1.5, 0.0]])
    before, nodes = pts.copy(), m.nodes.copy()
    coverage.diagnostics(m, pts)
    assert np.array_equal(before, pts) and np.array_equal(nodes, m.nodes)                    # V5
