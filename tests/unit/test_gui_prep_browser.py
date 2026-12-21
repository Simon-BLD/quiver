"""M10.1 FEM & preprocessor workspace in a real browser (headless Firefox via Marionette; skipped without Firefox or
without the Git-excluded A0 / B0 FE files).

Picking is exercised with pointer events at the projected node positions (the code path of a mouse click): node and
element identity, occlusion on the solid (the visible skin node is picked, never a node behind it), box selection,
then the complete A0 workflow through the panels, compared with the M9.3 mesh and the M9.4 aero-node displacement.
Writes only drafts under work/gui/drafts/ (Git-ignored); nothing is saved to cases/.
"""
from __future__ import annotations

import json
import shutil
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "viewer"))
sys.path.insert(0, str(ROOT / "src"))

from marionette import Firefox, find_firefox  # noqa: E402

from gui import fem as FEM  # noqa: E402

A0 = "cases/agard445_6/modal_import/A0.calculix.json"
B0 = "cases/agard445_6/modal_import/B0.calculix.json"
HAVE = {s["path"] for s in FEM.import_specs() if s["deck_available"] and s["modes_available"]}
pytestmark = [pytest.mark.skipif(find_firefox() is None, reason="Firefox not installed"),
              pytest.mark.skipif(not {A0, B0} <= HAVE, reason="A0 / B0 FE files not available")]

HELP = """
window.__clickNode = function (id, kind) {
  const P = __prep, i = P.sc.fem.idIndex.get(id), x = P.sc.fem.xyz; P.sc.draw();
  const q = P.sc.project([x[3 * i], x[3 * i + 1], x[3 * i + 2]]); return __clickAt(q[0], q[1], kind);
};
window.__clickAt = function (px, py, kind, mods) {
  const c = document.getElementById('pview'), r = c.getBoundingClientRect();
  const o = Object.assign({clientX: r.left + px, clientY: r.top + py, button: 0, pointerId: 1, bubbles: true}, mods || {});
  c.dispatchEvent(new PointerEvent('pointerdown', o)); c.dispatchEvent(new PointerEvent('pointerup', o));
  return kind === 'elements' ? Array.from(__prep.S.sel.elems) : Array.from(__prep.S.sel.nodes);
};
window.__setK = function (k, v) { const el = document.querySelector(`#ws-prep [data-k='${k}']`); el.value = v; el.dispatchEvent(new Event('change')); };
"""


@pytest.fixture(scope="module")
def page():
    from http.server import ThreadingHTTPServer

    from gui import server as srv
    from gui.jobs import JobManager
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    httpd = ThreadingHTTPServer(("127.0.0.1", port), srv.make_handler(JobManager(), port))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    with Firefox(width=1600, height=950) as ff:
        ff.navigate(f"http://127.0.0.1:{port}/")
        _wait(ff, "return !!(window.__gui && window.__gui.S.res)")
        ff.script("__prep.workspace('prep')")
        _wait(ff, "return !!__prep.S.sources")
        ff.script(HELP)
        yield ff
    httpd.shutdown()
    httpd.server_close()


def _wait(ff, js, t=120):
    t0 = time.time()
    while time.time() - t0 < t:
        if ff.script(js):
            return True
        time.sleep(0.2)
    raise AssertionError("timeout: " + js)


def _load(ff, spec):
    ff.script(f"__prep.loadSource({{spec: '{spec}'}})")
    _wait(ff, f"return __prep.S.fem && __prep.S.fem.key === 'spec:{spec}' && !__prep.S.busy")


def test_workspace_switch_and_full_fe_layer(page):
    _load(page, A0)
    assert page.script("return window.__guiErrors") == []
    assert page.script("return document.getElementById('ws-results').hidden && !document.getElementById('ws-prep').hidden")
    s = page.script("return __prep.S.fem.summary")
    assert s["faces_drawn"] == 6400 and s["nodes"] == 19521 and s["complete_display"]
    assert page.script("return __prep.sc.fem.n") == 19521 and page.script("return __prep.sc.fem.faces.ring.length") == 6400
    assert "complete FE display" in page.script("return document.getElementById('p-classbar').innerText")


def test_node_element_and_box_picking_use_deck_ids(page):
    _load(page, A0)
    page.script("__prep.sc.preset('top')")
    for nid in (1, 161, 19361, 9761):
        assert page.script(f"return __clickNode({nid})") == [nid]
    assert page.script("return __clickNode(161, 'nodes', null) && __clickAt(-50, -50)") == []              # empty click clears
    page.script("__clickNode(1); const P = __prep, i = P.sc.fem.idIndex.get(161), x = P.sc.fem.xyz;"
                "const q = P.sc.project([x[3*i], x[3*i+1], x[3*i+2]]); __clickAt(q[0], q[1], 'nodes', {shiftKey: true});")
    assert sorted(page.script("return Array.from(__prep.S.sel.nodes)")) == [1, 161]                     # Shift extends
    # element tool: click inside the element that owns node 1 (its corner centroid)
    page.script("document.querySelector('#p-tool [data-v=element]').click()")
    e = page.script("""const P = __prep, F = P.sc.fem, ix = F.elemIndex.get(F.famIds[0][0]), c = F.conn[ix[0]][ix[1]];
        let x = 0, y = 0, z = 0; for (let k = 0; k < 4; k++) { x += F.xyz[3*c[k]]; y += F.xyz[3*c[k]+1]; z += F.xyz[3*c[k]+2]; }
        const q = P.sc.project([x/4, y/4, z/4]); return [F.famIds[0][0], __clickAt(q[0], q[1], 'elements')];""")
    assert e[1] == [e[0]]
    _wait(page, "return document.getElementById('p-selection').innerText.includes('Element " + str(e[0]) + "')")
    # box tool: the whole canvas selects every node of the shell
    page.script("document.querySelector('#p-tool [data-v=box]').click()")
    n = page.script("""const c = document.getElementById('pview'), r = c.getBoundingClientRect(), P = __prep;
        const ev = (t, x, y) => c.dispatchEvent(new PointerEvent(t, {clientX: r.left + x, clientY: r.top + y, button: 0, pointerId: 1, bubbles: true}));
        ev('pointerdown', 1, 1); ev('pointermove', c.clientWidth - 1, c.clientHeight - 1); ev('pointerup', c.clientWidth - 1, c.clientHeight - 1);
        return P.S.sel.nodes.size;""")
    assert n == 19521
    page.script("document.querySelector('#p-tool [data-v=node]').click(); document.getElementById('p-clear').click()")
    assert page.script("return __prep.S.sel.nodes.size + __prep.S.sel.elems.size") == 0
    assert page.script("return window.__guiErrors") == []


def test_solid_picking_respects_occlusion_and_midside_nodes(page):
    _load(page, B0)
    page.script("__prep.sc.preset('top')")
    # node 2441 lies on the LOWER skin; seen from the top the visible node at that position is 15725 (same column)
    assert page.script("return __clickNode(2441)") == [15725]
    page.script("__prep.sc.preset('bottom')")
    assert page.script("return __clickNode(2441)") == [2441]
    # an interior node (in no external face; the mid-thickness node of a column away from all edges) is never picked:
    # a click at its screen position picks the top-skin node of its column
    from gui import fem
    m = fem.load({"spec": B0})
    on_face = np.zeros(m.n_nodes, bool)
    on_face[m.faces["ring"].ravel()] = True
    col = fem.through_thickness_group(m, int(m.node_ids[np.flatnonzero(~on_face)[len(np.flatnonzero(~on_face)) // 2]]))["node_ids"]
    inner = [n for n in col if not on_face[m.index([n])[0]]]
    assert len(col) == 5 and len(inner) == 3                                  # 2 skin nodes + 3 interior nodes
    page.script("__prep.sc.preset('top')")
    assert page.script(f"return __prep.sc.fem.surf[__prep.sc.fem.idIndex.get({inner[1]})]") == 0
    assert page.script(f"return __clickNode({inner[1]})") == [col[-1]]                # top of the column (sorted along +z)
    page.script("__prep.sc.layers.interior = true")
    assert page.script(f"return __clickNode({inner[1]})")[0] in col                    # interior layer on: nodes of the column
    page.script("__prep.sc.layers.interior = false")
    kinds = page.script(f"const F = __prep.sc.fem; return [F.kind[F.idIndex.get({col[-1]})], F.kind[F.idIndex.get({col[1]})]]")
    assert kinds == [0, 1]                                    # skin corner node, midside node through the thickness
    # box selection follows the same visibility rule: surface style -> only the visible skin; transparent -> through
    P = m.xyz[m.faces["ring"]]
    nz = np.cross(P[:, 4] - P[:, 0], P[:, 6] - P[:, 2])[:, 2]
    nn = nz / np.linalg.norm(np.cross(P[:, 4] - P[:, 0], P[:, 6] - P[:, 2]), axis=1)
    top = set(m.node_ids[np.unique(m.faces["ring"][nn > 0.9])].tolist())
    side = set(m.node_ids[np.unique(m.faces["ring"][np.abs(nn) <= 0.9])].tolist())   # edge-on slivers in the top view
    bottom_only = set(m.node_ids[np.unique(m.faces["ring"][nn < -0.9])].tolist()) - top - side
    box = """const c = document.getElementById('pview'), r = c.getBoundingClientRect(), P = __prep;
        document.getElementById('p-clear').click(); document.querySelector('#p-tool [data-v=box]').click();
        const ev = (t, x, y) => c.dispatchEvent(new PointerEvent(t, {clientX: r.left + x, clientY: r.top + y, button: 0, pointerId: 1, bubbles: true}));
        ev('pointerdown', 1, 1); ev('pointermove', c.clientWidth - 1, c.clientHeight - 1); ev('pointerup', c.clientWidth - 1, c.clientHeight - 1);
        document.querySelector('#p-tool [data-v=node]').click(); return Array.from(P.S.sel.nodes);"""
    page.script("__prep.sc.preset('top')")
    got = set(page.script(box))
    assert top <= got and got <= top | side and not (got & bottom_only) and len(bottom_only) > 4000
    page.script("__prep.sc.style = 'transparent'; __prep.sc.draw()")
    got = set(page.script(box))
    assert bottom_only <= got and len(got) == len(np.unique(m.faces["ring"]))
    page.script("__prep.sc.style = 'surface'; document.getElementById('p-clear').click(); __prep.sc.draw()")
    page.script("__prep.sc.layers.femNodes = true; __prep.sc.layers.nodeLabels = true; __prep.sc.style = 'wireframe'; __prep.sc.draw();"
                "__prep.sc.style = 'transparent'; __prep.sc.draw(); __prep.sc.style = 'surface'; __prep.sc.layers.nodeLabels = false; __prep.sc.draw()")
    assert page.script("return window.__guiErrors") == []


def test_mode_display_is_the_imported_translation_without_interpolation(page):
    _load(page, B0)
    page.script("document.getElementById('p-mode').value = '1'; document.getElementById('p-mode').dispatchEvent(new Event('change'))")
    _wait(page, "return !!__prep.S.mode && __prep.S.mode.mode === 1 && !__prep.S.busy")
    d = page.script("const s = __prep.sc, i = s.fem.idIndex.get(18245); return [Array.from(s.disp.slice(3*i, 3*i+3)), __prep.S.mode.translation[i], s.dispMax]")
    from gui import fem
    m = fem.load({"spec": B0})
    T = m.modes["translation"][:, :, m.modes["mode_id"].index(1)]
    k = int(m.index([18245])[0])
    assert np.allclose(d[0], T[k], rtol=0, atol=0) and np.allclose(d[1], T[k], rtol=0, atol=0)
    assert np.isclose(d[2], np.linalg.norm(T, axis=1).max())
    page.script("document.getElementById('p-mode').value = ''; document.getElementById('p-mode').dispatchEvent(new Event('change'))")


def test_a0_workflow_through_the_panels_reproduces_m93_and_m94(page):
    from aerocase import interface, meshio
    ref_mesh = meshio.read(ROOT / "data/processed/aero_mesh/agard445_6_A0_fem_guided.aeromesh.npz")[1]["array_sha256"]
    joints = [int(v) for v in interface.load_field(ROOT / "data/processed/modal_generic/agard445_6_A0_S8R_r8.interface.npz").source_point_id]
    _load(page, A0)
    page.script("__prep.sc.preset('top'); __prep.addStation(); __prep.addStation();")
    for row, e, nid in ((0, "le", 1), (0, "te", 161), (1, "le", 19361)):
        assert page.script(f"return __clickNode({nid})") == [nid]
        page.script(f"document.querySelector('[data-set=\"{row}:{e}\"]').click()")
        _wait(page, f"return !!__prep.S.recipe.aerodynamics.stations[{row}].{e}")
        assert page.script(f"return __prep.S.recipe.aerodynamics.stations[{row}].{e}") == {"node": nid}       # shell: the node itself
    g = json.loads((ROOT / "cases/aero_geometry/agard445_6_A0_fem_guided.geometry.json").read_text(encoding="utf-8"))
    tip_te = g["aerodynamics"]["surfaces"][0]["stations"][1]["te"]["coordinates"]["value"]
    page.script(f"__prep.setRef(1, 'te', {{coordinates: {{value: {json.dumps(tip_te)}, unit: 'm'}}, frame: 'aero'}});"
                "const sg = __prep.S.recipe.aerodynamics.segments[0]; sg.id = 's1'; sg.n_span = 32; __prep.renderStations();"
                "__setK('aerodynamics.chordwise.n', '16'); __setK('aerodynamics.b_ref_m', '0.279349');")
    page.script(f"const el = document.getElementById('p-ids'); el.value = {json.dumps(', '.join(map(str, joints)))};"
                "el.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter'})); document.getElementById('p-if-use').click();")
    assert page.script("return __prep.S.recipe.interface.selection.point_ids.length") == 121
    page.script("document.getElementById('p-build-cpl').click()")
    _wait(page, "return !__prep.S.busy && __prep.S.build && !!__prep.S.build.stages.coupling", 300)
    st = page.script("return __prep.S.build.stages")
    assert st["geometry"]["array_sha256"] == ref_mesh
    assert st["coupling"]["ready_for_gaf"]
    assert "NOT validated" in page.script("return document.getElementById('p-coupling').innerText")
    # aero-node displacement shown for a mode = the M9.4 spline field w = H phi of that mode
    page.script("document.getElementById('p-mode').value = '2'; document.getElementById('p-mode').dispatchEvent(new Event('change'))")
    _wait(page, "return !!__prep.S.mode && __prep.S.mode.mode === 2 && !__prep.S.busy")
    w = page.script("return [Array.from(__prep.sc.aeroW), __prep.S.build.stages.coupling.w_aero_nodes[__prep.S.build.stages.coupling.mode_id.indexOf(2)]]")
    assert w[0] == w[1] and len(w[0]) == len(st["geometry"]["mesh"]["nodes"])
    for layer in ("loads", "colloc", "normals", "panelIds", "refPlane", "virtual"):
        page.script(f"__prep.sc.layers.{layer} = true; __prep.sc.draw();")
    page.script("__prep.sc.preset('iso')")
    assert page.script("return window.__guiErrors") == []


def test_save_shows_the_saved_build_in_the_view(page, monkeypatch):
    # after the A0 workflow: edit the recipe (chordwise 16 -> 8) WITHOUT rebuilding, then save: the view must show the
    # saved build (Vibe r7 F5), not the previous one. Projects go to work/gui/ only.
    from gui import prep as PREP
    proj = ROOT / "work" / "gui" / "test_projects_browser"
    shutil.rmtree(proj, ignore_errors=True)
    monkeypatch.setattr(PREP, "PROJECTS_DIR", proj)
    try:
        assert page.script("return __prep.sc.aero.panels.length") == 512
        page.script("__setK('aerodynamics.chordwise.n', '8'); document.getElementById('p-saveas').click();"
                    "document.getElementById('ask-input').value = 'browser_save_test'; document.querySelector('#ask [data-a=ok]').click()")
        _wait(page, "return !__prep.S.busy && !!__prep.S.savedPath && __prep.S.savedPath.includes('browser_save_test')", 300)
        assert page.script("return [__prep.sc.aero.panels.length, __prep.S.build.stages.geometry.mesh.n_panels]") == [256, 256]
        assert page.script("return window.__guiErrors") == []
    finally:
        shutil.rmtree(proj, ignore_errors=True)


def test_results_viewer_links_a_and_b_to_the_fe_model(page):
    page.script("__prep.workspace('results'); __gui.selectProject('agard445_6_A')")
    _wait(page, "return __gui.S.runId === 'agard445_6_A' && !!document.getElementById('btn-open-fe')", 60)
    assert page.script("return document.getElementById('btn-open-fe').dataset.spec") == A0
    page.script("__gui.selectProject('agard445_6_R')")
    _wait(page, "return __gui.S.runId === 'agard445_6_R'", 60)
    assert "interface-point geometry only" in page.script("return document.getElementById('model-props').textContent")       # M14.1: inspector
    page.script("__gui.selectProject('agard445_6_B')")
    _wait(page, "return !!document.getElementById('btn-open-fe')", 60)
    page.script("document.getElementById('btn-open-fe').click()")
    _wait(page, f"return !document.getElementById('ws-prep').hidden && __prep.S.fem && __prep.S.fem.key === 'spec:{B0}' && !__prep.S.busy")
    assert page.script("return window.__guiErrors") == []


# ------------------------------------------------------------------------------------------------ M10.2
FIX = "cases/gui_projects/agard445_6_a0_s8r_r8_gui_2/agard445_6_a0_s8r_r8_gui_2.project.json"


def test_m10_2_sidebar_help_and_execution_dialog_never_start_without_authorisation(page, monkeypatch):
    """Analysis controls stay inside the step panel, help markers exist, the panel is resizable; the execution dialog shows
    the plan of the saved fixture and refuses to start without the acknowledgement AND the compute authorisation. A start
    is made impossible here (start_custom raises), so no process can be launched by this test."""
    from gui import jobs as Jm
    if not (ROOT / FIX).is_file():
        pytest.skip("fixture project not present")

    def no_start(*a, **k):
        raise AssertionError("a job start was attempted in a browser test")
    monkeypatch.setattr(Jm.JobManager, "start_custom", no_start)
    page.script("__prep.workspace('prep')")
    page.script(f"__prep.openProject('{FIX}')")
    _wait(page, f"return !__prep.S.busy && __prep.S.savedPath === '{FIX}' && !!__prep.S.recipe.analysis", 300)
    # every analysis control lies inside the step panel (no overflow), the help markers carry the documented texts
    out = page.script("""const sb = document.querySelector('#ws-prep .sidebar').getBoundingClientRect();
      return Array.from(document.querySelectorAll('#p-analysis input, #p-analysis select')).filter(e => e.offsetParent)
        .map(e => e.getBoundingClientRect()).filter(r => r.right > sb.right + 0.5 || r.left < sb.left - 0.5).length""")
    assert out == 0
    helps = page.script("return Array.from(document.querySelectorAll('#ws-prep [data-help]')).map(e => [e.dataset.help, !!e.querySelector(':scope > .help'), e.title.length])")
    keys = {h[0] for h in helps}
    assert {"bref", "cls", "aug", "noff", "iface", "slopesurf", "refmode", "cache", "ack", "budget"} <= keys
    assert all(h[1] and h[2] > 20 for h in helps)
    # resizable step panel (pointer drag on the separator)
    w = page.script("""const hd = document.getElementById('p-side-resize'), sb = document.querySelector('#ws-prep .sidebar');
      const w0 = sb.getBoundingClientRect().width, r = hd.getBoundingClientRect(), x = r.left + 2, y = r.top + 50;
      hd.dispatchEvent(new PointerEvent('pointerdown', {clientX: x, clientY: y, pointerId: 1, bubbles: true}));
      window.dispatchEvent(new PointerEvent('pointermove', {clientX: x + 120, clientY: y, pointerId: 1}));
      window.dispatchEvent(new PointerEvent('pointerup', {clientX: x + 120, clientY: y, pointerId: 1}));
      const w1 = sb.getBoundingClientRect().width;
      document.getElementById('ws-prep').style.removeProperty('--prep-side'); localStorage.removeItem('agard-gui-prep-side');
      return [w0, w1]""")
    assert w[1] == pytest.approx(min(720, w[0] + 120), abs=2)
    # execution dialog of the saved fixture
    page.script("document.getElementById('p-ex-plan').click()")
    _wait(page, "return !__prep.S.busy && !!__prep.S.exec", 120)
    ep = page.script("return __prep.S.exec")
    assert ep["admissible"] and ep["project"] == FIX
    txt = page.script("return document.getElementById('p-exec').innerText")
    assert "NOT validated" in txt and "OI-59" in txt
    if ep["confirmation"]["needs_compute_authorization"]:
        assert page.script("return [document.getElementById('p-ex-ack').checked, document.getElementById('p-ex-auth').checked]") == [False, False]
        for ticks in ("", "document.getElementById('p-ex-ack').checked = true;"):
            page.script(ticks + "document.getElementById('p-ex-start').click()")
            time.sleep(0.5)
            assert page.script("return __prep.S.job || null") is None
        # the server refuses a request without the compute authorisation as well (independent of the page)
        r = page.script("""return fetch('/api/exec/start', {method: 'POST', headers: {'X-AGARD-GUI': '1', 'Content-Type': 'application/json'},
            body: JSON.stringify({project: __prep.S.exec.project, plan_hash: __prep.S.exec.plan_hash, budget_s: __prep.S.exec.budget_s,
            acknowledge_unverified: true, authorize_compute: false})}).then(r => r.json())""")
        assert r["error"] == "COMPUTE_NOT_AUTHORIZED"
    # a recipe edit discards the displayed plan (stale authorisation in the page)
    page.script("__setK('aerodynamics.chordwise.n', '10')")        # M14.2: a real change (the project has 8; writing 8 again changes nothing)
    assert page.script("return __prep.S.exec") is None
    assert page.script("return document.getElementById('p-ex-side').textContent") == ""
    assert page.script("return window.__guiErrors") == []


def test_m10_2_a_mismatching_server_shows_the_banner_and_loads_no_results(page, monkeypatch):
    """Last test of the module (it reloads the page): a server answering with another API generation (e.g. a stale one
    left on the port) is reported and not used for results."""
    from gui import server as srv
    monkeypatch.setattr(srv, "API_VERSION", "m10.1-stale-test")
    url = page.script("return location.href")
    page.navigate(url)
    _wait(page, "return !!document.getElementById('server-banner') && !document.getElementById('server-banner').hidden", 60)
    time.sleep(1.0)
    assert "mismatch" in page.script("return document.getElementById('server-banner').textContent")
    assert page.script("return window.__serverOk") is False
    assert page.script("return window.__gui && window.__gui.S.catalog ? 1 : 0") == 0
    monkeypatch.undo()
    page.navigate(url)
    _wait(page, "return !!(window.__gui && window.__gui.S.res)", 120)
    assert page.script("return [window.__serverOk, document.getElementById('server-banner').hidden]") == [True, True]
    assert page.script("return window.__gui.S.catalog.projects.length") >= 5      # the same probe is not vacuous
