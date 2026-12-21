"""M13 GUI usability in a real browser (headless Firefox via the M8.4 Marionette client; skipped without Firefox).

Criteria of docs/m13_preregistration.md exercised in the page:
  S1-S6  picking on a SYNTHETIC two-element C3D20R block (non-sequential deck ids 1000 + 7 k, element ids 501 / 777):
         deck ids (never indices), front-most face only in the opaque surface style, midside nodes, hidden / clipped
         geometry not pickable, perspective and orthographic, deformed display, DLM panels and interface points;
  S7     typed selection (find bar) incl. error messages;  S8 selection never changes the model;  S9 no stale entity
         after a run change;
  F1-F3  node / panel / point probes against independent Python evaluations (FE modal translations, fe_export.fe_field,
         post.pressure, post.field); the display magnification never enters a probe value; unavailable values are
         stated, never shown as zero;
  P2-P3  pressure and deformation use the same theta; the deformation is frozen where the sync rule does not hold;
  C1/C3/C4  29 palettes, sequential / diverging / cyclic defaults, out-of-range and missing colours match the rule;
  plus: navigation controls (views, perspective, orbit, fit / reset), visibility (isolate / restore), the examples
  dialog (contents, Open), and no page errors.
"""
from __future__ import annotations

import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "viewer"))

from marionette import Firefox, find_firefox  # noqa: E402

from gui import fem as FEM  # noqa: E402

A0 = "cases/agard445_6/modal_import/A0.calculix.json"
B0 = "cases/agard445_6/modal_import/B0.calculix.json"
HAVE = {s["path"] for s in FEM.import_specs() if s.get("deck_available") and s.get("modes_available")}
pytestmark = pytest.mark.skipif(find_firefox() is None, reason="Firefox not installed")
need_fe = pytest.mark.skipif(not {A0, B0} <= HAVE, reason="A0 / B0 FE files not available")
SWEEP = "sweep_tp3_M0p499"
H = 0.2                                            # block thickness [m]


# ------------------------------------------------------------------------------------------------ synthetic fixture
def block() -> dict:
    """Two C3D20R elements side by side (x in [0, 1] and [1, 2], y in [0, 1], z in [0, H]); CalculiX node order."""
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, H), (1, 0, H), (1, 1, H), (0, 1, H)]
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    pts: dict = {}
    conn = []
    for ex in (0, 1):
        c = [(x + ex, y, z) for x, y, z in corners]
        m = [tuple((a + b) / 2 for a, b in zip(c[i], c[j])) for i, j in edges]
        conn.append([pts.setdefault(tuple(round(v, 9) for v in p), len(pts)) for p in c + m])
    xyz = np.array(list(pts.keys()), float)
    conn = np.array(conn, int)
    rings, e_of, loc, dg = FEM.hex20_faces(conn, xyz)
    assert not dg and len(rings) == 10                                  # 2 x 6 faces minus the shared one
    kind, _ = FEM.node_kinds(len(xyz), {"hex20": {"conn": conn}})
    ids = (1000 + 7 * np.arange(len(xyz))).tolist()
    return {"ids": ids, "xyz": xyz.tolist(), "kind": kind.tolist(), "constrained": [False] * len(ids),
            "faces": {"ring": rings.tolist(), "elem": e_of.tolist(), "local": loc.tolist(), "family": [0] * len(rings)},
            "edges": FEM.edges_of("hex20", conn).tolist(), "families": ["hex20"],
            "elements": {"id": [501, 777], "family": [0, 0], "conn": {"hex20": conn.tolist()}}, "_conn": conn.tolist()}


SYN = """
const F = arguments[0];
let c = document.getElementById('syn');
if (!c) { c = document.createElement('canvas'); c.id = 'syn'; document.body.appendChild(c); }
c.style.cssText = 'position:fixed;left:0;top:0;width:800px;height:600px;z-index:99999;background:#fff';
const sc = new GUI.Scene(c); sc.setFem(F); sc.layers.axes = false;
sc.setAero({nodes: [[0,0,0.5],[1,0,0.5],[2,0,0.5],[0,1,0.5],[1,1,0.5],[2,1,0.5]], panels: [[0,1,4,3],[1,2,5,4]],
            collocation: [[0.75,0.5,0.5],[1.75,0.5,0.5]], load_points: [[0.25,0.5,0.5],[1.25,0.5,0.5]],
            normals: [[0,0,1],[0,0,1]], panel_key: ['S0-0','S0-1']});
sc.setIface({xyz: [[0.5,0.5,0.2],[1.5,0.5,0.2]], ids: ['P1','P2'], constrained: [false,false], w: null});
window.__syn = sc;
window.__scr = (id) => { const i = sc.fem.idIndex.get(id); return sc.project(sc.displayedNode(i)); };
window.__at = (p) => sc.project(p);
window.__pick = (tool, x, y) => { sc.tool = tool; sc.draw(); const r = sc.pickAt(x, y); return [r[0], r[1], r[2]]; };
window.__top = () => { sc.cam.yaw = 0; sc.cam.pitch = Math.PI / 2; sc.cam.persp = false; sc.fit(); };
return true;
"""


@pytest.fixture(scope="module")
def page():
    from gui import server as srv
    httpd, jobs = srv.open_server(0)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    with Firefox(width=1600, height=950) as ff:
        ff.navigate(f"http://127.0.0.1:{port}/")
        ff.script("localStorage.clear()")
        ff.navigate(f"http://127.0.0.1:{port}/")
        _wait(ff, "return !!(window.__gui && window.__gui.S.res && window.GUI.cmap.list().length)")
        ff.port = port
        yield ff
    httpd.shutdown()
    srv.close_server(httpd, jobs)


@pytest.fixture(params=["canvas2d", "webgl2"])
def syn(page, request):
    """M14: the same criteria for both renderers (WebGL2 skipped where the browser has none)."""
    b = block()
    page.script(SYN, {k: v for k, v in b.items() if not k.startswith("_")})
    if request.param == "webgl2":
        page.script("GUI.render.setPreference('webgl2'); GUI.render.attach(__syn, GUI.glScene.SceneGL)")
        d = page.script("return GUI.render.describe(__syn)")
        if d["active"] != "webgl2":
            pytest.skip("WebGL2 not available: " + d["reason"])
    yield page, b
    page.script("GUI.render.detach(__syn); GUI.render.setPreference('auto'); const c = document.getElementById('syn'); if (c) c.remove(); window.__syn = null;")


def _wait(ff, js, t=120):
    t0 = time.time()
    while time.time() - t0 < t:
        v = ff.script(js)
        if v:
            return v
        time.sleep(0.2)
    raise AssertionError("timeout: " + js)


def _select(ff, run):
    ff.script(f"__gui.setView('geom'); return __gui.selectProject('{run}')")
    _wait(ff, f"return !!__gui.FE.model && __gui.FE.info.run === '{run}' && !!__gui.fe.fem")
    time.sleep(0.3)


def _ids_where(b, pred):
    return {i for i, p in zip(b["ids"], b["xyz"]) if pred(p)}


# ------------------------------------------------------------------------------------------------ S1-S6 synthetic
def test_s1_s2_top_view_returns_deck_ids_front_face_and_element_ids(syn):
    ff, b = syn
    ff.script("__top()")
    top = _ids_where(b, lambda p: abs(p[2] - H) < 1e-12)
    assert len(top) == 13                                               # 6 corners + 7 midsides on the top skin
    for nid in sorted(top):                                             # every visible node picks itself (deck id)
        x, y, _ = ff.script("return __scr(arguments[0])", *[nid])
        cx, cy, _ = ff.script("return __at([1, 0.5, arguments[0]])", *[H])
        # 3 px towards the block centre: inside the top face, so the front-most face decides
        d = math.hypot(cx - x, cy - y) or 1.0
        x2, y2 = x + 3 * (cx - x) / d, y + 3 * (cy - y) / d
        kind, ids, _ = ff.script("return __pick('node', arguments[0], arguments[1])", *[x2, y2])
        assert kind == "nodes" and ids[0] == nid, (nid, ids)
    # the bottom nodes lie exactly under the top nodes: an opaque surface never returns them
    bottom = _ids_where(b, lambda p: p[2] < 1e-12)
    for nid in sorted(bottom):
        x, y, _ = ff.script("return __scr(arguments[0])", *[nid])
        cx, cy, _ = ff.script("return __at([1, 0.5, arguments[0]])", *[H])
        d = math.hypot(cx - x, cy - y) or 1.0
        kind, ids, _ = ff.script("return __pick('node', arguments[0], arguments[1])", *[x + 3 * (cx - x) / d, y + 3 * (cy - y) / d])
        assert kind == "nodes" and ids[0] in top
    # element picking: the deck element id, the local face (top = local face 2 of HEX20_FACES) and the ring in deck ids
    for xc, eid in ((0.5, 501), (1.5, 777)):
        x, y, _ = ff.script("return __at([arguments[0], 0.5, arguments[1]])", *[xc, H])
        kind, ids, info = ff.script("return __pick('element', arguments[0], arguments[1])", *[x, y])
        assert kind == "elements" and ids == [eid] and info["id"] == eid and info["family"] == "hex20" and info["local"] == 1
        conn = b["_conn"][[501, 777].index(eid)]
        top_face = [b["ids"][conn[k]] for k in (4, 12, 5, 13, 6, 14, 7, 15)]
        assert sorted(info["ring"]) == sorted(top_face)
    # box: the opaque surface selects only the visible skin; wireframe selects through
    box = "const s = __syn; s.draw(); return s.boxNodes({x0: 0, y0: 0, x1: 800, y1: 600})"
    assert set(ff.script(box)) == top
    ff.script("__syn.style = 'wireframe'")
    assert set(ff.script(box)) == set(b["ids"])
    ff.script("__syn.style = 'surface'; __syn.opacity = 0.5")
    assert set(ff.script(box)) == set(b["ids"])                         # transparent: no occlusion
    ff.script("__syn.opacity = 1")


def test_s3_hidden_and_clipped_geometry_is_not_pickable(syn):
    ff, b = syn
    ff.script("__top(); __syn.layers.aero = false; __syn.hiddenElems = new Set([501])")
    x, y, _ = ff.script("return __at([0.5, 0.5, arguments[0]])", *[H])
    assert ff.script("return __pick('element', arguments[0], arguments[1])", *[x, y])[0] == "none"
    x, y, _ = ff.script("return __at([0, 0, arguments[0]])", *[H])
    assert ff.script("return __pick('node', arguments[0], arguments[1])", *[x, y])[0] == "none"
    n777 = {b["ids"][k] for k in b["_conn"][1]}
    got = set(ff.script("const s = __syn; s.style = 'wireframe'; s.draw(); return s.boxNodes({x0: 0, y0: 0, x1: 800, y1: 600})"))
    assert got and got <= n777
    ff.script("__syn.style = 'surface'; __syn.hiddenElems = new Set()")
    # clipping: only the faces of element 777 remain
    ff.script("""const s = __syn, F = s.fem, keep = [];
      for (let f = 0; f < F.nf; f++) if (F.faceElem[f] === 777) keep.push(f);
      const o = F.faces; window.__allFaces = o;
      s.setFaces({ring: keep.map(f => o.ring[f]), elem: keep.map(f => o.elem[f]), local: keep.map(f => o.local[f]), family: keep.map(f => o.family[f])});""")
    x, y, _ = ff.script("return __at([0.5, 0.5, arguments[0]])", *[H])
    assert ff.script("return __pick('element', arguments[0], arguments[1])", *[x, y])[0] == "none"
    x, y, _ = ff.script("return __at([1.5, 0.5, arguments[0]])", *[H])
    assert ff.script("return __pick('element', arguments[0], arguments[1])", *[x, y])[1] == [777]
    ff.script("__syn.setFaces(window.__allFaces); __syn.layers.aero = true")


def test_s9_no_pick_from_the_previous_mesh_frame(syn):
    """Review fix: after setFem / setFaces no pick may use the screen arrays or face indices of the previous frame."""
    ff, b = syn
    ff.script("__top()")
    x, y, _ = ff.script("return __at([0.5, 0.5, arguments[0]])", H)
    assert ff.script("__syn.tool = 'element'; return __syn.pickAt(arguments[0], arguments[1])[1]", x, y) == [501]
    r = ff.script("""const s = __syn, F = arguments[0]; s.setFem(F); s.tool = 'element';
      return [s.pickAt(arguments[1], arguments[2])[0], s.pickNode(arguments[1], arguments[2], 8), s.boxNodes({x0: 0, y0: 0, x1: 800, y1: 600}).length]""",
                  {k: v for k, v in b.items() if not k.startswith("_")}, x, y)
    assert r == ["none", None, 0]
    ff.script("__syn.draw()")
    assert ff.script("return __syn.pickAt(arguments[0], arguments[1])[1]", x, y) == [501]
    ff.script("const s = __syn, o = s.fem.faces; s.setFaces(o); s._hit = null")
    assert ff.script("return __syn.pickAt(arguments[0], arguments[1])[0]", x, y) == "none"
    ff.script("__syn.tool = 'node'; __syn.draw()")


def test_s4_midside_nodes_pickable_unless_the_layer_hides_them(syn):
    ff, b = syn
    ff.script("__top()")
    mid = [i for i, p, k in zip(b["ids"], b["xyz"], b["kind"]) if k == 1 and abs(p[2] - H) < 1e-12 and abs(p[0] - 0.5) < 1e-12 and p[1] == 0]
    assert len(mid) == 1
    x, y, _ = ff.script("return __scr(arguments[0])", *[mid[0]])
    y2 = y - 3                                                          # inside the top face (screen y grows downwards)
    assert ff.script("return __pick('node', arguments[0], arguments[1])", *[x, y2])[1] == mid
    ff.script("__syn.layers.femNodes = true; __syn.layers.midside = false")
    r = ff.script("return __pick('node', arguments[0], arguments[1])", *[x, y2])
    assert r[0] == "none" or r[1] != mid
    ff.script("__syn.layers.femNodes = false; __syn.layers.midside = true")


@pytest.mark.parametrize("persp", [False, True])
def test_s5_s6_iso_perspective_and_deformed_display(syn, persp):
    ff, b = syn
    ff.script("const s = __syn; s.cam.persp = arguments[0]; s.preset('iso')", *[persp])
    top = sorted(_ids_where(b, lambda p: abs(p[2] - H) < 1e-12))
    for nid in top:
        x, y, _ = ff.script("return __scr(arguments[0])", *[nid])
        assert ff.script("return __pick('node', arguments[0], arguments[1])", *[x, y])[1] == [nid]
    # deformation: u_z = 0.3 x (display factor from Scale); picking uses the DISPLAYED positions
    ff.script("const s = __syn; s.setDisp(s.fem.ids.map((id, i) => [0, 0, 0.3 * s.fem.xyz[3 * i]])); s.scale = 1; s.theta = 0; s.draw()")
    tip = [i for i, p in zip(b["ids"], b["xyz"]) if p[0] == 2 and p[1] == 0 and abs(p[2] - H) < 1e-12][0]
    und = ff.script("const s = __syn, i = s.fem.idIndex.get(arguments[0]); const j = 3 * i; return s.project([s.fem.xyz[j], s.fem.xyz[j+1], s.fem.xyz[j+2]])", *[tip])
    dis = ff.script("return __scr(arguments[0])", *[tip])
    assert math.hypot(dis[0] - und[0], dis[1] - und[1]) > 10
    for nid in top:
        x, y, _ = ff.script("return __scr(arguments[0])", *[nid])
        assert ff.script("return __pick('node', arguments[0], arguments[1])", *[x, y])[1] == [nid]
    ff.script("__syn.setDisp(null); __syn.cam.persp = false")


def test_s5_panels_and_interface_points(syn):
    ff, b = syn
    ff.script("__top()")
    for xc, i in ((0.5, 0), (1.5, 1)):
        x, y, _ = ff.script("return __at([arguments[0], 0.5, 0.5])", *[xc])
        assert ff.script("return __pick('panel', arguments[0], arguments[1])", *[x, y])[:2] == ["panel", [i]]
    x, y, _ = ff.script("return __at([0.5, 0.5, 0.5])")
    ff.script("__syn.hiddenPanels = new Set([0])")
    assert ff.script("return __pick('panel', arguments[0], arguments[1])", *[x, y])[0] == "none"
    ff.script("__syn.hiddenPanels = new Set(); __syn.layers.aero = false")
    assert ff.script("return __pick('panel', arguments[0], arguments[1])", *[x, y])[0] == "none"
    ff.script("__syn.layers.aero = true")
    x, y, _ = ff.script("return __at([1.5, 0.5, arguments[0]])", *[H])
    assert ff.script("return __pick('point', arguments[0], arguments[1])", *[x, y])[0] == "none"   # layer off
    ff.script("__syn.layers.ifacePts = true")
    assert ff.script("return __pick('point', arguments[0], arguments[1])", *[x, y])[:2] == ["point", [1]]
    ff.script("__syn.layers.ifacePts = false")


def test_navigation_views_perspective_orbit_fit_reset(syn):
    ff, _b = syn
    r = ff.script("""const s = __syn, V = GUI.Scene.VIEWS, out = {};
      for (const v of ['top', 'bottom', 'front', 'back', 'left', 'right', 'iso']) { s.preset(v); out[v] = [s.cam.yaw, s.cam.pitch]; }
      // fit: the projected bounding box is centred and inside the canvas
      s.preset('iso'); const b = s.bounds(); let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
      for (const x of [b.lo[0], b.hi[0]]) for (const y of [b.lo[1], b.hi[1]]) for (const z of [b.lo[2], b.hi[2]]) {
        const q = s.project([x, y, z]); x0 = Math.min(x0, q[0]); x1 = Math.max(x1, q[0]); y0 = Math.min(y0, q[1]); y1 = Math.max(y1, q[1]); }
      out.fit = [x0, x1, y0, y1];
      // orbit about a point: no jump of that point on the screen
      const p = [1.5, 0.5, 0.2], a = s.project(p); s.orbitAbout(p); const c = s.project(p); out.orbit = [a[0] - c[0], a[1] - c[1]];
      s.setPerspective(true); out.persp = s.cam.persp; s.reset(); out.reset = [s.cam.persp, s.cam.yaw, s.cam.pitch];
      return out""")
    assert r["top"][1] > 1.5 and r["bottom"][1] < -1.5 and r["front"] != r["back"] and r["left"] != r["right"]
    x0, x1, y0, y1 = r["fit"]
    assert 0 <= x0 < x1 <= 800 and 0 <= y0 < y1 <= 600 and abs(0.5 * (x0 + x1) - 400) < 1 and abs(0.5 * (y0 + y1) - 300) < 1
    assert max(abs(v) for v in r["orbit"]) < 1e-9
    assert r["persp"] is True and r["reset"][0] is False and r["reset"][1:] == r["iso"]


# ------------------------------------------------------------------------------------------------ AGARD A / B
def _model_digest(ff):
    return ff.script("""const F = __gui.FE.model, f = __gui.fe.fem; let s = 0;
      for (let i = 0; i < f.xyz.length; i++) s += f.xyz[i] * ((i % 97) + 1);
      return [s, F.nodes.xyz.length, F.faces.ring.length, JSON.stringify(F.elements.id).length]""")


@need_fe
def test_s7_s8_s9_typed_selection_no_model_change_and_no_stale_entity(page):
    ff = page
    _select(ff, "agard445_6_A")
    before = _model_digest(ff)
    nid = ff.script("return __gui.FE.info.modal_basis.matched_node_ids[10]")
    ff.script("const f = document.getElementById('find'); f.value = arguments[0]; document.getElementById('find-go').click()", *[f"node {nid}"])
    assert ff.script("return __gui.S.selEnt") == {"kind": "node", "id": nid}
    _wait(ff, f"return document.getElementById('insp').textContent.includes('FE node {nid} (deck id)')")
    eid = ff.script("return __gui.fe.fem.faceElem[3]")
    ff.script("const f = document.getElementById('find'); f.value = arguments[0]; document.getElementById('find-go').click()", *[f"elem {int(eid)}"])
    assert ff.script("return __gui.S.selEnt.kind") == "element"
    _wait(ff, f"return document.getElementById('insp').textContent.includes('FE element {int(eid)}')")
    key = ff.script("return __gui.S.geom.aero.panel_key[7]")
    ff.script("const f = document.getElementById('find'); f.value = arguments[0]; document.getElementById('find-go').click()", *[f"panel {key}"])
    assert ff.script("return __gui.S.selEnt") == {"kind": "panel", "i": 7}
    for bad, msg in (("node 99999999", "not in the FE model"), ("elem 99999999", "not a displayed element"),
                     ("panel nope", "not found"), ("hello world", "syntax")):
        ff.script("const f = document.getElementById('find'); f.value = arguments[0]; document.getElementById('find-go').click()", *[bad])
        assert msg in ff.script("return document.getElementById('find-msg').textContent"), bad
    # picks in the viewport (all tools) never change the model
    ff.script("""const fe = __gui.fe; fe.preset('top'); const c = fe.c, W = c.clientWidth, H = c.clientHeight;
      for (const t of ['node', 'element', 'panel', 'point']) { fe.tool = t; for (let k = 0; k < 20; k++) {
        const r = fe.pickAt(W * (0.2 + 0.03 * k), H * (0.3 + 0.02 * k)); if (fe.onPick) fe.onPick(r[0], r[1], 'replace', r[2]); } }
      fe.tool = 'node';""")
    assert _model_digest(ff) == before
    ff.script("document.getElementById('sel-clear').click()")
    assert ff.script("return __gui.S.selEnt") is None
    # S9: an entity of model A never survives a change to model B
    ff.script(f"__gui.feSelect({{kind: 'node', id: {nid}}})")
    _select(ff, "agard445_6_B")
    assert ff.script("return __gui.S.selEnt") is None
    assert "nothing selected" in ff.script("return document.getElementById('insp').textContent")
    assert ff.script("return __gui.fe.selNodes.size + __gui.fe.selPanels.size + (__gui.fe.selFace ? 1 : 0)") == 0


@need_fe
@pytest.mark.parametrize("run,spec", [("agard445_6_A", A0), ("agard445_6_B", B0)])
def test_f1_node_probe_structural_mode_equals_fe_translations_and_ignores_scale(page, run, spec):
    ff = page
    _select(ff, run)
    m = FEM.load({"spec": spec})
    mode = int(m.modes["mode_id"][1])
    ff.script("__gui.S.modeIdx = 1; __gui.setView('smode')")
    _wait(ff, f"return __gui.FE.modes.has({mode}) && __gui.fe.disp === __gui.FE.modes.get({mode}).d")
    nid = int(m.node_ids[len(m.node_ids) // 3])
    vals = []
    for scale in (1.0, 7.5):
        ff.script(f"__gui.S.scale = {scale}; __gui.S.theta = 0.7; __gui.S.lastProbe = null; __gui.feSelect({{kind: 'node', id: {nid}}})")
        vals.append(_wait(ff, f"const p = __gui.S.lastProbe; return p && p.id === {nid} && p"))
    k = m.modes["mode_id"].index(mode)
    u = m.modes["translation"][m.index([nid])[0], :, k]
    for p in vals:
        assert np.allclose(p["re"], u, rtol=0, atol=1e-12 * np.abs(m.modes["translation"][:, :, k]).max())
        assert p["im"] == [0, 0, 0] and p["theta"] == 0.7
        assert abs(p["inst"] - np.linalg.norm(u) * abs(math.cos(0.7))) <= 1e-12 * max(1e-30, np.linalg.norm(u))
    assert vals[0] == vals[1]                                           # Scale never enters a value
    t = ff.script("return document.getElementById('insp').textContent")
    assert "per unit modal coordinate" in t and "not a physical vibration amplitude" in t
    ff.script("__gui.S.scale = 1; __gui.setView('geom')")
    _wait(ff, "return document.getElementById('insp').textContent.includes('unavailable')")   # geometry: no field, never 0


@need_fe
@pytest.mark.parametrize("run", ["agard445_6_A", "agard445_6_B"])
def test_f1_node_probe_aeroelastic_equals_fe_export_field(page, run):
    from gui import fe_export as FX
    ff = page
    _select(ff, run)
    ff.script("const r = __gui.S.res; __gui.S.sel = {kind: 'cand', i: r.candidates.findIndex(c => c.relevance.startsWith('critical'))}; __gui.setView('aemode')")
    _wait(ff, "return !__gui.FE.loading && !!__gui.FE.sup", 120)
    fd = FX.fe_field(run, SWEEP, "crit")
    m = fd["m"]
    nid = int(m.node_ids[len(m.node_ids) // 2])
    ff.script(f"__gui.S.theta = 1.1; __gui.S.lastProbe = null; __gui.feSelect({{kind: 'node', id: {nid}}})")
    p = _wait(ff, f"const p = __gui.S.lastProbe; return p && p.id === {nid} && p")
    u = fd["u"][m.index([nid])[0]]
    tol = 1e-9 * np.abs(fd["u"]).max()
    assert np.allclose(p["re"], u.real, rtol=0, atol=tol) and np.allclose(p["im"], u.imag, rtol=0, atol=tol)
    inst = np.linalg.norm((u * np.exp(1j * 1.1)).real)
    assert abs(p["inst"] - inst) <= tol
    t = ff.script("return document.getElementById('insp').textContent")
    assert "N1" in t and "not a physical amplitude" in t and "branch B" in t


@need_fe
def test_f2_panel_probe_equals_gated_pressure_and_f3_point_probe_equals_field(page):
    from gui import post as P
    ff = page
    run = "agard445_6_A"
    _select(ff, run)
    ff.script("const r = __gui.S.res; __gui.S.sel = {kind: 'cand', i: r.candidates.findIndex(c => c.relevance.startsWith('critical'))}; __gui.setView('aemode')")
    _wait(ff, "return !__gui.FE.loading && !!__gui.FE.sup", 120)
    pr = P.pressure(run, SWEEP)
    assert pr["available"]
    i = 11
    ff.script(f"__gui.S.theta = 0; __gui.feSelect({{kind: 'panel', i: {i}}})")
    t = _wait(ff, "const t = document.getElementById('insp').textContent; return !t.includes('loading values') && t.includes('stored k') && t")
    re6 = ff.script(f"return ({pr['re'][i]}).toPrecision(6)")
    im6 = ff.script(f"return ({pr['im'][i]}).toPrecision(6)")
    assert re6 in t and im6 in t
    assert "P7 deferred" in t and "not experimental validation" in t and "Route" in t
    # interface point: w, dw/dx, dw/dy of the stored field (N1)
    fd = P.field(run, SWEEP, "crit")
    j = 4
    ff.script(f"__gui.feSelect({{kind: 'point', i: {j}}})")
    t = _wait(ff, "const t = document.getElementById('insp').textContent; return !t.includes('loading values') && t.includes('Interface point') && t")
    for c in ("w", "dw_dx", "dw_dy"):
        v = ff.script(f"return ({fd['components'][c]['re'][j]}).toPrecision(6)")
        assert v in t, c
    ff.script("__gui.feSelect(null); __gui.setView('geom')")


@need_fe
def test_p2_p3_pressure_and_deformation_share_theta_or_are_frozen(page):
    from gui import post as P
    ff = page
    run = "agard445_6_B"
    _select(ff, run)
    sy = P.sync(run, SWEEP)
    assert sy["enabled"] and sy["c_re"] > 0 and abs(sy["c_im"]) <= 1e-12 * sy["c_re"] and sy["residual_rel"] <= 1e-12
    ff.script("const r = __gui.S.res, S = __gui.S; S.playing = false; S.sel = {kind: 'cand', i: r.candidates.findIndex(c => c.relevance.startsWith('critical'))};"
              "__gui.setView('aemode'); const P = GUI.post.state; P.field = 'dcp'; P.rep = 'inst'; S.theta = 0.9; __gui.applyField();")
    _wait(ff, "const L = GUI.post.state.last; return !!(L && L.key === 'dcp:inst' && GUI.post.state.data && GUI.post.state.sync)")
    ff.script("__gui.applyField()")
    r = ff.script("""const S = __gui.S, L = GUI.post.state.last, si = GUI.post.syncInfo();
      // the drawn FE displacement is Re[u e^{i theta}] of the same superposition (evaluated into the buffer, fe.theta = 0)
      const U = __gui.FE.sup, D = __gui.fe.disp; let err = 0, mx = 0;
      for (let j = 0; j < D.length; j++) { const v = U.re[j] * Math.cos(S.theta) - U.im[j] * Math.sin(S.theta); err = Math.max(err, Math.abs(D[j] - v)); mx = Math.max(mx, Math.abs(v)); }
      return {ok: si.ok, text: si.text, theta_spec: L.spec.theta, theta_page: S.theta * 180 / Math.PI, fe_theta: __gui.fe.theta,
              err, mx, eff: __gui.effScale(), label: document.getElementById('viewlabel').textContent}""")
    assert r["ok"] and "harmonic modal representation" in r["text"] and "not a time-domain simulation" in r["text"]
    assert abs(r["theta_spec"] - r["theta_page"]) < 1e-9 and r["fe_theta"] == 0 and r["eff"] > 0
    assert r["mx"] > 0 and r["err"] <= 1e-12 * r["mx"]
    # E5: the 3-D PNG caption keeps quantity, units, classification, the stored-k_f limitation and the route
    cap = " | ".join(ff.script("return GUI.post.captionLines(GUI.post.state.last.spec)"))
    assert "agard445_6_B" in cap and "STORED flutter reduced frequency k_f" in cap and "G2-RB" in cap
    assert "not a physical vibration amplitude" in cap and "theta" in cap
    h0, h1 = ff.script("const v = document.getElementById(__gui.reprEff() === 'fe' ? 'view-fe' : 'view'); "
                       "return [v.height, GUI.post.captioned(v, GUI.post.state.last.spec).height]")
    assert h1 > h0
    # in-page Delta c_p at theta equals Re[dcp e^{i theta}] of the server field
    pr = P.pressure(run, SWEEP)
    vals = ff.script("const v = (__gui.reprEff() === 'fe' ? __gui.fe.paint : __gui.vp.paint).values; return Array.from(v.panel.slice(0, 40))")
    z = np.asarray(pr["re"][:40]) + 1j * np.asarray(pr["im"][:40])
    assert np.allclose(vals, (z * np.exp(0.9j)).real, rtol=0, atol=1e-12 * np.abs(pr["abs"]).max())
    # P3: structural view with the flutter-mode Delta c_p -> deformation frozen, stated
    ff.script("__gui.S.modeIdx = 0; __gui.setView('smode'); __gui.applyField()")
    r = ff.script("const si = GUI.post.syncInfo(); return {ok: si.ok, text: si.text, eff: __gui.effScale()}")
    assert not r["ok"] and "frozen" in r["text"] and r["eff"] == 0
    ff.script("GUI.post.state.field = 'legacy'; __gui.setView('geom'); __gui.applyField()")


@need_fe
@pytest.mark.parametrize("run", ["agard445_6_A", "agard445_6_B"])
def test_panel_field_is_visible_on_the_fe_mesh(page, run):
    """M13.2: the solid mesh of B encloses the DLM panels and hid their colours while the legend was shown."""
    ff = page
    _select(ff, run)
    ff.script("const r = __gui.S.res, S = __gui.S; S.playing = false; S.sel = {kind: 'cand', i: r.candidates.findIndex(c => c.relevance.startsWith('critical'))};"
              "__gui.setView('aemode'); const P = GUI.post.state; P.field = 'dcp'; P.rep = 'inst'; S.theta = 0.9; __gui.applyField();")
    _wait(ff, "const L = GUI.post.state.last; return __gui.reprEff() === 'fe' && !!(L && L.key === 'dcp:inst' && GUI.post.state.data)")
    ff.script("__gui.applyField()")
    r = ff.script("""const fe = __gui.fe, keep = [fe.layers.ifacePts, fe.style, fe.cam.zoom]; fe.layers.ifacePts = false; fe.style = 'surface'; fe.cam.zoom *= 5; fe.draw();
      const c = fe.c, x = fe.snapshot().getContext('2d'), dpr = devicePixelRatio || 1, L = GUI.post.state.last.spec.layout, AN = fe._hit.AN, q = document.createElement('canvas').getContext('2d');
      let n = 0, same = 0;
      fe.aero.panels.forEach((p, i) => {
        let X = 0, Y = 0; for (const j of p) { X += AN[3 * j] / 4; Y += AN[3 * j + 1] / 4; }
        if (X < 80 || Y < 60 || X > L.left - 10 || Y > c.clientHeight - 90) return;
        q.globalAlpha = 1; q.fillStyle = '#000'; q.fillRect(0, 0, 1, 1); q.fillStyle = fe.paint.panel(i); q.fillRect(0, 0, 1, 1);
        const a = q.getImageData(0, 0, 1, 1).data, b = x.getImageData(Math.round(X * dpr), Math.round(Y * dpr), 1, 1).data;
        n++; if (Math.max(Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1]), Math.abs(a[2] - b[2])) <= 16) same++; });
      const st = fe.status; [fe.layers.ifacePts, fe.style, fe.cam.zoom] = keep; fe.draw();
      return [n, same, st];""")
    assert r[0] >= 20 and r[1] >= 0.95 * r[0], r
    assert "DLM panels drawn over the FE mesh" in r[2]
    ff.script("GUI.post.state.field = 'legacy'; __gui.setView('geom'); __gui.applyField()")


# ------------------------------------------------------------------------------------------------ colour
def test_c1_c3_c4_palettes_defaults_out_of_range_and_missing(page):
    ff = page
    r = ff.script("""const CM = GUI.cmap, L = CM.list();
      const d = {s: CM.defaultState('signed'), m: CM.defaultState('magnitude'), p: CM.defaultState('phase')};
      const cls = (id) => (L.find(p => p.id === id) || {}).class;
      const rng = {lo: -1, hi: 1};
      const st = Object.assign(CM.defaultState('signed'), {oor: true, missingColor: '#123456'});
      const map = CM.mapper(st, rng, '#999999');
      const st2 = CM.defaultState('signed'), map2 = CM.mapper(st2, rng, '#999999');
      return {n: L.length, d: [d.s.palette, d.m.palette, d.p.palette], cls: [cls(d.s.palette), cls(d.m.palette), cls(d.p.palette)],
              rainbow: L.filter(p => p.class === 'rainbow').map(p => p.id),
              k: [CM.classify(2, rng), CM.classify(-2, rng), CM.classify(NaN, rng), CM.classify(null, rng), CM.classify(0.3, rng)],
              c: [map(2), map(-2), map(NaN), map(1), map(-1)], c2: [map2(2), map2(1), map2(NaN)]}""")
    assert r["n"] == 29
    assert r["cls"] == ["diverging", "sequential", "cyclic"], r
    assert not set(r["d"]) & set(r["rainbow"])                          # rainbow selectable, never a default
    assert r["k"] == ["over", "under", "missing", "missing", "in"]
    assert r["c"][0] == "#ff00ff" and r["c"][1] == "#00c8c8" and r["c"][2] == "#123456"
    assert r["c"][3] not in ("#ff00ff", "#00c8c8") and r["c"][4] not in ("#ff00ff", "#00c8c8")   # the end values are in range
    assert r["c2"][0] == r["c2"][1] and r["c2"][2] == "#999999"          # without the option: clamped (M12), missing colour


def test_examples_dialog_shows_contents_and_opens_only_catalogue_runs(page):
    ff = page
    _wait(ff, "return !!(window.__gui.S.examples && document.querySelector('#examples .node[data-ex]'))")
    i = ff.script("return __gui.S.examples.examples.findIndex(e => e.id === 'agard445_6')")
    ff.script(f"document.querySelectorAll('#examples .node[data-ex]')[{i}].click()")
    t = ff.script("return document.getElementById('modal-body').textContent")
    assert "contents:" in t and "stored results for every sweep" in t and "stored result (in the application tree)" in t
    opens = ff.script("return Array.from(document.querySelectorAll('#modal-body button[data-exopen]')).map(b => b.dataset.exopen)")
    assert set(opens) == {"agard445_6_R", "agard445_6_A", "agard445_6_B"}
    jobs0 = ff.script("return __gui.S.jobs ? Object.keys(__gui.S.jobs).length : 0")
    ff.script("document.querySelector('#modal-body button[data-exopen=\"agard445_6_A\"]').click()")
    _wait(ff, "return __gui.S.runId === 'agard445_6_A' && document.getElementById('modal').hidden")
    assert ff.script("return __gui.S.jobs ? Object.keys(__gui.S.jobs).length : 0") == jobs0   # nothing computed
    i = ff.script("return __gui.S.examples.examples.findIndex(e => e.id === 'parametric/cantilever_beam')")
    ff.script(f"document.querySelectorAll('#examples .node[data-ex]')[{i}].click()")
    assert "structural / parametric example only" in ff.script("return document.getElementById('modal-body').textContent")
    i = ff.script("return __gui.S.examples.examples.findIndex(e => e.id === 'pazy')")
    ff.script(f"document.querySelectorAll('#examples .node[data-ex]')[{i}].click()")
    t = ff.script("return document.getElementById('modal-body').textContent")
    assert "local only" in t and "never distributed" in t and not ff.script("return document.getElementById('ex-copy')")
    ff.script("document.getElementById('modal').hidden = true")


@need_fe
def test_visibility_isolate_restore_and_view_controls(page):
    ff = page
    _select(ff, "agard445_6_A")
    eid = int(ff.script("return __gui.fe.fem.faceElem[100]"))
    ff.script(f"__gui.feSelect({{kind: 'element', id: {eid}}}); __gui.isolate()")
    r = ff.script("const fe = __gui.fe; return [fe.hiddenElems.size, fe.fem.elemIndex.size, fe.hiddenElems.has(arguments[0])]", *[eid])
    assert r[0] == r[1] - 1 and r[2] is False
    ff.script("__gui.restoreAll()")
    assert ff.script("return __gui.fe.hiddenElems.size + __gui.fe.hiddenPanels.size") == 0
    # the View popover buttons act (never do-nothing controls)
    for c, check in (("top", "return __gui.fe.cam.pitch > 1.5"), ("front", "return Math.abs(__gui.fe.cam.yaw - Math.PI / 2) < 1e-9"),
                     ("persp", "return __gui.fe.cam.persp === true"), ("persp", "return __gui.fe.cam.persp === false"),
                     ("reset", "return __gui.fe.cam.persp === false && Math.abs(__gui.fe.cam.yaw + 0.55) < 1e-9")):
        ff.script(f"document.querySelector('#view-pop [data-c=\"{c}\"]').click()")
        assert ff.script(check), c


def test_no_page_errors(page):
    assert page.script("return window.__guiErrors") == []
