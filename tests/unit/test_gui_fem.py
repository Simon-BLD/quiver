"""M10.1 full FE mesh display model (tools/gui/fem.py): topology, identity, modes, clipping, invalid input.

Synthetic hex20 blocks check the external-face rule independently (brute force); the AGARD decks A0 (S8R) and B0
(C3D20R) check the real models: every displayed id is a deck id, coordinates are the deck coordinates, the modal
translations are the M9.2 import at the same node ids.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))

from aerocase import calculix_io, importers  # noqa: E402
from gui import fem as FEM  # noqa: E402

A0 = "cases/agard445_6/modal_import/A0.calculix.json"
B0 = "cases/agard445_6/modal_import/B0.calculix.json"
PLATE = "cases/synthetic_plate/plate.calculix.json"


def _have(spec):
    return any(s["path"] == spec and s["deck_available"] and s["modes_available"] for s in FEM.import_specs())


need_a0 = pytest.mark.skipif(not _have(A0), reason="A0 deck / .frd not available (Git-excluded FE output)")
need_b0 = pytest.mark.skipif(not _have(B0), reason="B0 deck / .frd not available (Git-excluded FE output)")


# ------------------------------------------------------------------------------------------------ synthetic hex20
def hex20_block(nx, ny, nz):
    """Structured hex20 block on a unit grid; CalculiX node order (corners 0-7, midsides 8-19)."""
    key = {}

    def nid(p):
        if p not in key:
            key[p] = len(key)
        return key[p]
    corners = [(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2)]
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    conn = []
    for i, j, k in itertools.product(range(nx), range(ny), range(nz)):
        o = (2 * i, 2 * j, 2 * k)
        c = [tuple(o[d] + v[d] for d in range(3)) for v in corners]
        m = [tuple((c[a][d] + c[b][d]) // 2 for d in range(3)) for a, b in edges]
        conn.append([nid(p) for p in c + m])
    xyz = np.zeros((len(key), 3))
    for p, n in key.items():
        xyz[n] = np.array(p) / 2.0
    return np.array(conn), xyz


def brute_external(conn):
    F = np.array(FEM._hex20_faces())
    cnt = {}
    for e in conn:
        for f in F:
            k = tuple(sorted(e[f[:4]]))
            cnt[k] = cnt.get(k, 0) + 1
    return {k for k, v in cnt.items() if v == 1}


@pytest.mark.parametrize("dims", [(1, 1, 1), (2, 1, 1), (3, 2, 2)])
def test_hex20_external_faces_match_brute_force_and_contain_no_internal_face(dims):
    conn, xyz = hex20_block(*dims)
    rings, elem, loc, dg = FEM.hex20_faces(conn, xyz)
    assert dg == []
    got = {tuple(sorted(r[[0, 2, 4, 6]])) for r in rings}
    assert got == brute_external(conn)
    nx, ny, nz = dims
    assert len(rings) == 2 * (nx * ny + ny * nz + nx * nz)
    # every ring: corners at even positions, midside nodes at odd positions, each midside node the midpoint of its corners
    kind, _ = FEM.node_kinds(len(xyz), {"hex20": {"conn": conn}})
    assert np.all(kind[rings[:, ::2]] == 0) and np.all(kind[rings[:, 1::2]] == 1)
    P = xyz[rings]
    assert np.allclose(P[:, 1::2], 0.5 * (P[:, ::2] + np.roll(P[:, ::2], -1, axis=1)))
    # outward normals: (P4 - P0) x (P6 - P2) points away from the block centre
    n = np.cross(P[:, 4] - P[:, 0], P[:, 6] - P[:, 2])
    d = P[:, ::2].mean(axis=1) - xyz.mean(axis=0)
    assert np.all(np.einsum("ij,ij->i", n, d) > 0)


def test_hex20_nonconforming_shared_face_is_reported():
    conn, xyz = hex20_block(2, 1, 1)
    F = np.array(FEM._hex20_faces())
    loc1 = next(k for k, f in enumerate(F) if set(conn[1][f[:4]]) <= set(conn[0]))     # element 1's face shared with element 0
    conn = conn.copy()
    mid = conn[1, F[loc1][4]]
    xyz = np.vstack([xyz, xyz[mid]])                     # a coincident but DIFFERENT midside node for element 1 only
    conn[1, F[loc1][4]] = len(xyz) - 1
    _r, _e, _l, dg = FEM.hex20_faces(conn, xyz)
    assert [d["code"] for d in dg] == ["NONCONFORMING_FACE"]


def test_hex20_face_shared_by_three_elements_is_reported():
    conn, xyz = hex20_block(2, 1, 1)
    conn = np.vstack([conn, conn[1:2]])                 # a third element on element 1's nodes: non-manifold faces
    _r, _e, _l, dg = FEM.hex20_faces(conn, xyz)
    assert "FACE_SHARED_BY_MORE_THAN_TWO" in [d["code"] for d in dg]


def test_hex20_edges_are_the_twelve_c3d20_edges_without_duplicates():
    conn, xyz = hex20_block(2, 2, 1)
    E = FEM.edges_of("hex20", conn)
    # independent reference: each geometric edge of the unit grid between two corner nodes at distance 1, through
    # the midside node at its midpoint
    corner = set(conn[:, :8].ravel().tolist())
    ref = set()
    for e in conn:
        for a, b in itertools.combinations(e[:8], 2):
            if np.isclose(np.linalg.norm(xyz[a] - xyz[b]), 1.0):
                ref.add(tuple(sorted((int(a), int(b)))))
    assert {tuple(sorted((int(t[0]), int(t[2])))) for t in E} == ref and len(E) == len(ref)
    for a, m, b in E:
        assert a in corner and b in corner and m not in corner
        assert np.allclose(xyz[m], 0.5 * (xyz[a] + xyz[b]))


def test_viewer_topology_constants_equal_the_python_constants():
    """gui/web/js/scene3d.js draws element edges with its own copies of the edge constants. M13: the face rings are
    no longer rebuilt in the viewer (it uses the server's faces.ring, built with FEM.QUAD8_RING / ring_of), so no ring
    constant may exist there; the edge constants must equal the Python ones."""
    import json as _json
    import re
    js = (ROOT / "gui/web/js/scene3d.js").read_text(encoding="utf-8")
    assert "QUAD8_RING" not in js                                       # single source of the ring order: tools/gui/fem.py
    edges = re.search(r"const HEX20_EDGES = (\[[^;]*\]);", js, re.S).group(1)
    q_edges = re.search(r"const QUAD8_EDGES = (\[[^;]*\]);", js, re.S).group(1)
    assert _json.loads(re.sub(r"\s+", "", edges)) == [list(e) for e in FEM.HEX20_EDGES]
    assert _json.loads(re.sub(r"\s+", "", q_edges)) == [list(e) for e in FEM.QUAD8_EDGES]


def test_spec_cache_key_follows_the_files_named_in_the_specification():
    import shutil
    d = ROOT / "work" / "gui" / "test_cache_key"
    d.mkdir(parents=True, exist_ok=True)
    try:
        (d / "m.frd").write_text("a", encoding="utf-8")
        sp = d / "x.calculix.json"
        sp.write_text('{"files": {"frd": {"path": "m.frd"}}}', encoding="utf-8")
        k1 = FEM._spec_key(sp)
        (d / "m.frd").write_text("ab", encoding="utf-8")        # re-solved .frd, specification untouched
        assert FEM._spec_key(sp) != k1
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_quad8_ring_and_edges():
    conn = np.arange(8)[None, :]
    assert FEM.shell_faces(conn).tolist() == [[0, 4, 1, 5, 2, 6, 3, 7]]
    assert FEM.edges_of("quad8", conn).tolist() == [[0, 4, 1], [1, 5, 2], [2, 6, 3], [3, 7, 0]]


# ------------------------------------------------------------------------------------------------ AGARD decks
@need_a0
def test_a0_shell_topology_ids_and_coordinates():
    m = FEM.load({"spec": A0})
    inp = calculix_io.read_inp(ROOT / m.source["files"]["inp"]["path"])
    assert m.node_ids.tolist() == sorted(int(n) for n in inp.node_ids)
    L = m.transform["length_factor"]
    k = np.argsort(inp.node_ids)
    assert np.array_equal(m.xyz_native, np.asarray(inp.coords, float)[k])
    R, o = np.asarray(m.transform["rotation"]), np.asarray(m.transform["origin_m"])
    assert np.allclose(m.xyz, (L * m.xyz_native) @ R.T + o, rtol=0, atol=1e-15)
    q = m.families["quad8"]
    assert m.unsupported == {} and q["types"] == ["S8R"]
    assert len(m.faces["ring"]) == len(q["ids"])                         # one face per shell element
    assert np.array_equal(m.node_ids[q["conn"]], np.asarray(inp.elements["quad8"]["conn"]))
    assert np.array_equal(m.faces["ring"], q["conn"][:, list(FEM.QUAD8_RING)])
    # unique quadratic edges: independent count from the connectivity
    E = {tuple(sorted((c[a], c[b]))) for c in q["conn"] for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))}
    assert len(m.edges) == len(E)
    assert np.all(m.node_kind[m.edges[:, 1]] == 1) and np.all(m.node_kind[m.edges[:, [0, 2]]] == 0)
    p = FEM.payload(m)
    assert p["summary"]["complete_display"] and p["summary"]["representation"].startswith("shell")
    assert set(p["elements"]["id"]) == set(int(v) for v in inp.elements["quad8"]["ids"])


@need_a0
def test_a0_modes_are_the_m92_import_at_the_same_node_ids():
    m = FEM.load({"spec": A0})
    spec, base = importers.load_spec(ROOT / A0)
    ds = importers.import_calculix(spec, base)
    pos = {int(n): k for k, n in enumerate(ds.point_id)}
    k = np.array([pos[int(n)] for n in m.node_ids])
    for j, mid in enumerate(ds.mode_id[:3]):
        mp = FEM.mode_payload(m, int(mid))
        assert np.array_equal(np.asarray(mp["translation"]), ds.translation[k, :, j])
        assert mp["freq_hz"] == float(ds.freq_hz[j])
    with pytest.raises(FEM.FemError, match="UNKNOWN_MODE"):
        FEM.mode_payload(m, 999)


@need_b0
def test_b0_solid_external_faces_midside_nodes_and_orientation():
    m = FEM.load({"spec": B0})
    h = m.families["hex20"]
    assert h["types"] == ["C3D20R"] and m.unsupported == {}
    rings = m.faces["ring"]
    assert {tuple(sorted(r[[0, 2, 4, 6]])) for r in rings} == brute_external(h["conn"])
    assert np.all(m.node_kind[rings[:, ::2]] == 0) and np.all(m.node_kind[rings[:, 1::2]] == 1)
    assert not any(d["level"] == "error" for d in m.diagnostics)
    # no face is drawn as an 8-node brick face: every face ring passes through 4 distinct midside nodes
    assert all(len(set(r[1::2])) == 4 for r in rings)
    # the large faces (top / bottom skin) point outward: +z on the upper, -z on the lower surface
    P = m.xyz[rings]
    n = np.cross(P[:, 4] - P[:, 0], P[:, 6] - P[:, 2])
    n /= np.linalg.norm(n, axis=1)[:, None]
    zc = P[:, :, 2].mean(axis=1)
    skin = np.abs(n[:, 2]) > 0.9
    assert skin.sum() > 0.8 * len(rings)
    assert np.all(np.sign(n[skin, 2]) == np.sign(zc[skin]))
    s = FEM.summary(m)
    assert s["midside_nodes"] + s["corner_nodes"] == s["nodes"] and s["representation"].startswith("solid")


@need_b0
def test_b0_through_thickness_column_equals_the_m93_node_group():
    import json
    g = json.loads((ROOT / "cases/aero_geometry/agard445_6_B0_fem_guided.geometry.json").read_text(encoding="utf-8"))
    st = g["aerodynamics"]["surfaces"][0]["stations"]
    m = FEM.load({"spec": B0})
    for s in st:
        for e in ("le", "te"):
            grp = s[e]["node_group"]
            for n in (grp[0], grp[-1]):                                  # from the bottom or the top skin node
                c = FEM.through_thickness_group(m, n)
                assert sorted(c["node_ids"]) == sorted(grp)
                assert np.allclose(c["centroid_m"], m.xyz[m.index(grp)].mean(axis=0))


@need_b0
def test_clipping_keeps_elements_by_centroid_and_exposes_cut_faces():
    m = FEM.load({"spec": B0})
    h = m.families["hex20"]
    cen = m.xyz[h["conn"][:, :8]].mean(axis=1)
    c = FEM.clipped_faces(m, "y", "le", 0.3)
    keep = cen[:, 1] <= 0.3
    assert c["elements_kept"] == int(keep.sum()) and c["elements_removed"] == np.asarray(h["ids"])[~keep].tolist()
    assert {tuple(sorted(np.asarray(r)[[0, 2, 4, 6]])) for r in c["faces"]["ring"]} == brute_external(h["conn"][keep])
    with pytest.raises(FEM.FemError, match="BAD_CLIP"):
        FEM.clipped_faces(m, "w", "le", 0)
    with pytest.raises(FEM.FemError, match="BAD_CLIP"):
        FEM.clipped_faces(m, "x", "le", "nan")


def test_plate_node_and_element_info_use_deck_ids():
    m = FEM.load({"spec": PLATE})
    inp = calculix_io.read_inp(ROOT / m.source["files"]["inp"]["path"])
    eid = int(inp.elements["quad8"]["ids"][3])
    e = FEM.element_info(m, eid)
    assert e["nodes"] == [int(v) for v in inp.elements["quad8"]["conn"][3]]
    assert e["corner_nodes"] == e["nodes"][:4] and e["midside_nodes"] == e["nodes"][4:]
    n = FEM.node_info(m, e["nodes"][0])
    k = list(inp.node_ids).index(e["nodes"][0])
    assert n["native"] == [float(v) for v in inp.coords[k]] and n["kind"] == "corner"
    assert any(x["id"] == eid for x in n["elements"])
    with pytest.raises(FEM.FemError, match="UNKNOWN_NODE"):
        FEM.node_info(m, 10 ** 9)
    with pytest.raises(FEM.FemError, match="UNKNOWN_ELEMENT"):
        FEM.element_info(m, 10 ** 9)


def test_unsupported_element_families_are_reported_not_dropped(tmp_path):
    d = ROOT / "work" / "gui" / "test_decks"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "mixed_s8r_b31.inp"
    p.write_text("*NODE\n1,0,0,0\n2,1,0,0\n3,1,1,0\n4,0,1,0\n5,0.5,0,0\n6,1,0.5,0\n7,0.5,1,0\n8,0,0.5,0\n9,2,0,0\n"
                 "*ELEMENT,TYPE=S8R,ELSET=SHELL\n1,1,2,3,4,5,6,7,8\n*ELEMENT,TYPE=B31,ELSET=BEAM\n2,2,9\n", encoding="utf-8")
    m = FEM.load({"inp": "work/gui/test_decks/mixed_s8r_b31.inp", "length_unit": "m"})
    assert m.unsupported == {"beam2": {"count": 1, "types": ["B31"]}}
    assert any(x["code"] == "ELEMENT_FAMILY_NOT_DISPLAYED" for x in m.diagnostics)
    s = FEM.summary(m)
    assert not s["complete_display"] and s["unused_nodes"] == 1          # node 9 belongs to the beam only
    assert m.modes is None and "no modal data" in m.modes_note


@pytest.mark.parametrize("src, code", [({"spec": "../outside.calculix.json"}, "BAD_PATH"), ({"spec": "README.md"}, "BAD_PATH"),
                                       ({"spec": "cases/none.calculix.json"}, "FILE_MISSING"), ({"inp": ""}, "BAD_PATH"),
                                       ({"other": 1}, "SOURCE")])
def test_invalid_sources_are_rejected_with_a_code(src, code):
    with pytest.raises(FEM.FemError) as e:
        FEM.load(src)
    assert e.value.code == code


@pytest.mark.parametrize("R", [[[1, 0, 0], [0, 1, 0], [0, 0, -1]],          # reflection (det = -1)
                               [[1, 0, 0], [0, 2, 0], [0, 0, 1]]])          # not orthonormal
def test_reflected_or_distorted_deck_frame_is_rejected(R):
    fr = {"rotation": R, "origin": {"value": [0, 0, 0], "unit": "m"}}
    with pytest.raises(FEM.FemError) as e:
        FEM.load({"inp": "cases/synthetic_plate/plate.inp", "length_unit": "m", "frame": fr})
    assert e.value.code == "FRAME"


def test_deck_frame_rotation_is_applied_to_the_display_coordinates():
    c, s = np.cos(0.3), np.sin(0.3)
    fr = {"rotation": [[c, -s, 0], [s, c, 0], [0, 0, 1]], "origin": {"value": [0.1, -0.2, 0.05], "unit": "m"}}
    m0 = FEM.load({"inp": "cases/synthetic_plate/plate.inp", "length_unit": "m"})
    m1 = FEM.load({"inp": "cases/synthetic_plate/plate.inp", "length_unit": "m", "frame": fr})
    R = np.asarray(fr["rotation"])
    assert np.allclose(m1.xyz, m0.xyz @ R.T + [0.1, -0.2, 0.05], atol=1e-14)
    assert m1.node_ids.tolist() == m0.node_ids.tolist()
