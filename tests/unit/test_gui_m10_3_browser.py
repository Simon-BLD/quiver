"""M10.3 CAE shell in a real browser (headless Firefox via Marionette; skipped without Firefox or without the Git-excluded
A0 / B0 FE files). Cached / stored data only: no FEM or DLM computation.

Covers: full FE representation in Results (A0 S8R shell, B0 C3D20R solid with midside nodes, R fallback, switching back
to the interface view, aeroelastic superposition on the FE nodes equal to the interface superposition at the interface
nodes), selection mapped to real deck / panel identifiers, context properties, layer popover + persistence, keyboard
shortcuts and form-focus protection, theme, panel collapse / resize, console filter, the preprocessor workflow
breadcrumb with the execution controls, and no page errors.
"""
from __future__ import annotations

import math
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "viewer"))
sys.path.insert(0, str(ROOT / "src"))

from marionette import Firefox, find_firefox  # noqa: E402

from gui import fem as FEM  # noqa: E402

A0 = "cases/agard445_6/modal_import/A0.calculix.json"
B0 = "cases/agard445_6/modal_import/B0.calculix.json"
HAVE = {s["path"] for s in FEM.import_specs() if s.get("deck_available") and s.get("modes_available")}
pytestmark = [pytest.mark.skipif(find_firefox() is None, reason="Firefox not installed"),
              pytest.mark.skipif(not {A0, B0} <= HAVE, reason="A0 / B0 FE files not available")]

HELP = """
window.__key = function (key, opts, target) {
  const t = target || document.body;
  const ev = new KeyboardEvent('keydown', Object.assign({key: key, bubbles: true, cancelable: true}, opts || {}));
  t.dispatchEvent(ev); return ev.defaultPrevented;
};
window.__feClickNode = function (id) {
  const fe = __gui.fe, i = fe.fem.idIndex.get(id), x = fe.fem.xyz; fe.draw();
  const q = fe.project([x[3 * i], x[3 * i + 1], x[3 * i + 2]]), c = document.getElementById('view-fe'), r = c.getBoundingClientRect();
  const o = {clientX: r.left + q[0], clientY: r.top + q[1], button: 0, pointerId: 1, bubbles: true};
  c.dispatchEvent(new PointerEvent('pointerdown', o)); c.dispatchEvent(new PointerEvent('pointerup', o));
};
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
        _wait(ff, "return !!(window.__gui && window.__gui.S.res)")
        ff.script(HELP)
        ff.port = port
        yield ff
    httpd.shutdown()
    srv.close_server(httpd, jobs)


def _wait(ff, js, t=120):
    t0 = time.time()
    while time.time() - t0 < t:
        v = ff.script(js)
        if v:
            return v
        time.sleep(0.2)
    raise AssertionError("timeout: " + js)


def _select(ff, run, fe=True):
    ff.script(f"__gui.setView('geom'); return __gui.selectProject('{run}')")
    if fe:
        _wait(ff, "return !!__gui.FE.model && __gui.FE.info.run === arguments[0]".replace("arguments[0]", f"'{run}'"))
    else:
        _wait(ff, f"return !!__gui.FE.info && __gui.FE.info.run === '{run}'")
    time.sleep(0.3)


# ------------------------------------------------------------------------------------------------ full FE representation
def test_results_show_the_actual_fe_topology_for_a0_and_b0(page):
    ff = page
    _select(ff, "agard445_6_A")
    a = ff.script("""const F = __gui.FE, s = F.model.summary;
      return {eff: __gui.reprEff(), fams: F.model.families, faces: F.model.faces.ring.length, drawn: __gui.fe.fem.faces.ring.length,
              nodes: s.nodes, mid: s.midside_nodes, feVisible: !document.getElementById('view-fe').hidden,
              ifVisible: !document.getElementById('view').hidden, tag: document.getElementById('reprtag').textContent,
              solid: __gui.fe.fem.solid, ring8: F.model.faces.ring.every(r => r.length === 8)}""")
    assert a["eff"] == "fe" and a["fams"] == ["quad8"] and a["feVisible"] and not a["ifVisible"]
    assert a["faces"] == a["drawn"] == 6400 and a["ring8"] and a["mid"] > 0 and not a["solid"]
    assert "FULL FE MESH" in a["tag"] and "shell" in a["tag"] and "S8R" in a["tag"]
    _select(ff, "agard445_6_B")
    b = ff.script("""const F = __gui.FE, s = F.model.summary;
      return {eff: __gui.reprEff(), fams: F.model.families, solid: __gui.fe.fem.solid, mid: s.midside_nodes, nodes: s.nodes,
              faces: F.model.faces.ring.length, tag: document.getElementById('reprtag').textContent,
              midOnFaces: F.model.faces.ring.every(r => r.every((k, q) => F.model.nodes.kind[k] === (q % 2 ? 1 : 0)))}""")
    assert b["eff"] == "fe" and b["fams"] == ["hex20"] and b["solid"] and b["mid"] > 0
    assert b["midOnFaces"]                                             # face rings pass through the real midside nodes
    m = FEM.load({"spec": B0})
    assert b["faces"] == len(m.faces["ring"]) and b["nodes"] == m.n_nodes
    assert "solid" in b["tag"] and "C3D20R" in b["tag"]
    # clipping (section view) of the solid through the existing clip API
    ff.script("document.getElementById('fe-clip-axis').value = 'y'; document.getElementById('fe-clip-op').value = 'le'; "
              "document.getElementById('fe-clip-val').value = '0.3'; document.getElementById('fe-clip-apply').click()")
    _wait(ff, f"return __gui.fe.fem.faces.ring.length !== {b['faces']}")
    ff.script("document.getElementById('fe-clip-axis').value = 'none'; document.getElementById('fe-clip-apply').click()")
    assert ff.script("return __gui.fe.fem.faces.ring.length") == b["faces"]


def test_model_r_falls_back_to_the_labelled_interface_view_and_switching_back_works(page):
    ff = page
    # no stale state: on a run change the previous run's FE mesh / modes are dropped at once (before any request returns)
    st = ff.script("__gui.selectProject('agard445_6_A'); return [__gui.FE.model, __gui.FE.info, __gui.FE.modes.size, "
                   "document.getElementById('view-fe').hidden, __gui.reprEff()]")
    assert st == [None, None, 0, True, "iface"]
    _wait(ff, "return !!__gui.FE.model && __gui.FE.info.run === 'agard445_6_A'")
    _select(ff, "agard445_6_R", fe=False)
    r = ff.script("""return {eff: __gui.reprEff(), tag: document.getElementById('reprtag').textContent,
      dis: document.querySelector('#repr-sel option[value=fe]').disabled, view: !document.getElementById('view').hidden,
      feGroup: getComputedStyle(document.querySelector('#layers .lg.fe-only')).display}""")
    assert r["eff"] == "iface" and r["dis"] and r["view"] and "INTERFACE POINTS" in r["tag"] and "not the FE mesh" in r["tag"]
    assert r["feGroup"] == "none"
    _select(ff, "agard445_6_A")
    ff.script("const s = document.getElementById('repr-sel'); s.value = 'iface'; s.dispatchEvent(new Event('change'))")
    r = ff.script("return [__gui.reprEff(), document.getElementById('reprtag').textContent, !document.getElementById('view').hidden]")
    assert r[0] == "iface" and "selected" in r[1] and r[2]
    ff.script("const s = document.getElementById('repr-sel'); s.value = 'fe'; s.dispatchEvent(new Event('change'))")
    assert ff.script("return __gui.reprEff()") == "fe"


def test_modes_on_the_fe_mesh_use_the_fe_translations_and_the_verified_basis(page):
    ff = page
    _select(ff, "agard445_6_A")
    ff.script("__gui.S.modeIdx = 1; __gui.setView('smode')")
    _wait(ff, "return __gui.FE.modes.has(2) && __gui.fe.disp === __gui.FE.modes.get(2).d")
    assert ff.script("return __gui.fe.dispMax === __gui.FE.modes.get(2).max")
    # aeroelastic: complex superposition at every FE node; at the interface nodes it equals the interface superposition
    ff.script("const r = __gui.S.res; __gui.S.sel = {kind: 'cand', i: r.candidates.findIndex(c => c.relevance.startsWith('critical'))}; __gui.setView('aemode')")
    _wait(ff, "return !__gui.FE.loading && !!__gui.FE.sup", 120)
    d = ff.script("""const S = __gui.S, g = S.geom, r = S.res, F = __gui.FE, fe = __gui.fe, i = S.sel.i;
      const xr = r.crit_x.re[i], xi = r.crit_x.im[i], gi = r.mode_id.map(m => g.modes.mode_id.indexOf(m));
      const ids = F.info.modal_basis.matched_node_ids; let err = 0, mx = 0;
      ids.forEach((nid, j) => { const k = fe.fem.idIndex.get(nid); let wr = 0, wi = 0;
        gi.forEach((gk, m) => { wr += xr[m] * g.modes.w_interface[gk][j]; wi += xi[m] * g.modes.w_interface[gk][j]; });
        err = Math.max(err, Math.hypot(F.sup.re[3 * k + 2] - wr, F.sup.im[3 * k + 2] - wi)); mx = Math.max(mx, Math.hypot(wr, wi)); });
      return {err, mx, eff: __gui.reprEff(), n: ids.length, label: document.getElementById('viewlabel').textContent}""")
    assert d["eff"] == "fe" and d["n"] == 121 and d["mx"] > 0 and d["err"] <= 1e-9 * d["mx"]
    assert "full FE mesh" in d["label"] and "basis verified identical" in d["label"]
    ff.script("__gui.setView('geom')")


def test_unverified_basis_never_animates_the_fe_mesh_and_a_pending_load_does_not_block_the_next_run(page):
    """Vibe r9 F1 / F3 / F4: structural modes too need the verified basis; a run change drops a pending mode load."""
    ff = page
    _select(ff, "agard445_6_A")
    # F1 / F4: the same run with the check marked failed (client-side copy; the server record is untouched)
    r = ff.script("""const F = __gui.FE; F.info = Object.assign({}, F.info, {aeroelastic_full_field: false,
        modal_basis: Object.assign({}, F.info.modal_basis, {compatible: false, points_coincide: false})});
      const out = {geom: __gui.reprEff()}; __gui.S.modeIdx = 0; __gui.setView('smode'); out.smode = __gui.reprEff();
      out.tag = document.getElementById('reprtag').textContent; out.feHidden = document.getElementById('view-fe').hidden;
      __gui.setView('geom'); return out""")
    assert r["geom"] == "fe" and r["smode"] == "iface" and r["feHidden"] and "modal-basis check did not pass" in r["tag"]
    nid = ff.script("return __gui.FE.info.modal_basis.matched_node_ids[0]")
    ff.script(f"__gui.fe.onPick('nodes', [{nid}])")
    txt = _wait(ff, f"const t = document.getElementById('selection').textContent; return t.includes('FE node {nid}') && t")
    assert "NOT coincident" in txt and "verified" not in txt
    # F3: a never-ending mode load of the previous run must not strand the next run
    ff.script("__gui.FE.loading = new Promise(() => {}); return __gui.selectProject('agard445_6_B')")
    assert ff.script("return __gui.FE.loading") is None
    _wait(ff, "return !!__gui.FE.model && __gui.FE.info.run === 'agard445_6_B'")
    ff.script("__gui.S.modeIdx = 0; __gui.setView('smode')")
    _wait(ff, "const m = __gui.S.geom.modes.mode_id[0]; return __gui.FE.modes.has(m) && __gui.fe.disp === __gui.FE.modes.get(m).d")
    ff.script("__gui.setView('geom')")


# ------------------------------------------------------------------------------------------------ selection / properties
def test_selection_maps_to_real_identifiers(page):
    ff = page
    _select(ff, "agard445_6_A")
    ff.script("__gui.fe.preset('top')")
    nid = ff.script("const ids = __gui.FE.info.modal_basis.matched_node_ids; return ids[60]")
    ff.script(f"__feClickNode({nid})")
    _wait(ff, f"return document.getElementById('selection').textContent.includes('FE node {nid} (deck id)')")
    t = ff.script("return document.getElementById('selection').textContent")
    assert "interface point" in t and "real structural point" in t and "elements" in t
    ff.script("document.querySelector('#fe-pick button[data-v=element]').click()")
    ff.script(f"__feClickNode({nid})")
    _wait(ff, "return document.getElementById('selection').textContent.includes('FE element')")
    t = ff.script("return document.getElementById('selection').textContent")
    eid = int(t.split("FE element ")[1].split(" ")[0])
    m = FEM.load({"spec": A0})
    info = FEM.element_info(m, eid)
    assert nid in info["nodes"] and ", ".join(map(str, info["corner_nodes"])) in t
    ff.script("document.querySelector('#fe-pick button[data-v=node]').click()")
    # DLM panel and interface point properties (interface representation)
    ff.script("__gui.vp.onSelect({kind: 'panel', i: 5})")
    t = ff.script("return document.getElementById('selection').textContent")
    key, area = ff.script("const a = __gui.S.geom.aero; return [a.panel_key[5], a.area[5]]")
    assert f"DLM panel {key}" in t and "area" in t and "normal" in t and f"{area:.6g}"[:5] in t
    ff.script("__gui.vp.onSelect({kind: 'point', i: 3})")
    t = ff.script("return document.getElementById('selection').textContent")
    assert "real structural interface point" in t and "FE node" in t
    # flutter candidate
    ff.script("document.querySelector('#cand tr.click.crit').click()")
    t = ff.script("return document.getElementById('selection').textContent")
    assert "Flutter candidate" in t and "verification" in t and "classification" in t
    ff.script("__gui.setView('geom')")


# ------------------------------------------------------------------------------------------------ shell behaviour
def test_layer_popover_groups_and_persistence(page):
    ff = page
    _select(ff, "agard445_6_A")
    ff.script("document.querySelector('#ws-results [data-pop=\"layers-pop\"]').click()")
    assert ff.script("return !document.getElementById('layers-pop').hidden")
    groups = ff.script("return Array.from(document.querySelectorAll('#layers-pop .lg h4')).filter(h => h.offsetParent).map(h => h.textContent)")
    assert any("FEM" in g for g in groups) and any("DLM" in g for g in groups)
    ff.script("const i = document.querySelector('#layers input[data-l=aero]'); i.click()")
    assert ff.script("return [__gui.vp.layers.aero, __gui.fe.layers.aero, localStorage.getItem('aw.layer.layers-pop.aero')]") == [False, False, "0"]
    assert ff.script("return __key('Escape')") is True and ff.script("return document.getElementById('layers-pop').hidden")
    ff.navigate(f"http://127.0.0.1:{ff.port}/")
    _wait(ff, "return !!(window.__gui && window.__gui.S.res)")
    ff.script(HELP)
    assert ff.script("return [document.querySelector('#layers input[data-l=aero]').checked, __gui.vp.layers.aero]") == [False, False]
    ff.script("document.querySelector('#layers input[data-l=aero]').click()")
    assert ff.script("return __gui.vp.layers.aero") is True


def test_shortcuts_act_and_never_fire_while_typing(page):
    ff = page
    ff.script("document.querySelector('#start-close').click()")                      # M14.1: no view shortcuts behind the start page
    _select(ff, "agard445_6_A")
    assert ff.script("return __key('2')") is True
    assert abs(ff.script("return __gui.fe.cam.pitch") - (math.pi / 2 - 1e-3)) < 1e-9
    assert ff.script("return GUI.ui.lastShortcut.action") == "top"
    assert ff.script("return __key('1')") is True and abs(ff.script("return __gui.fe.cam.pitch") - 0.5) < 1e-12
    # typing: the same key in a text / number field, a select or with Ctrl/Alt is never taken
    r = ff.script("""const inp = document.getElementById('fe-clip-val'), sel = document.getElementById('sweep-sel');
      const p0 = __gui.fe.cam.pitch, a = __key('2', {}, inp), b = __key('3', {}, sel), c = __key('2', {ctrlKey: true}), d = __key('w', {ctrlKey: true});
      return [a, b, c, d, __gui.fe.cam.pitch === p0]""")
    assert r == [False, False, False, False, True]
    assert ff.script("return [__key(' '), __gui.S.playing]") == [True, True]
    assert ff.script("return [__key(' '), __gui.S.playing]") == [True, False]
    assert ff.script("return __key('s', {ctrlKey: true})") is True          # browser 'save page' suppressed
    assert ff.script("return __key('?')") is True
    assert ff.script("return [document.getElementById('modal').hidden, document.getElementById('modal-title').textContent]") == [False, "Keyboard shortcuts"]
    assert ff.script("return __key('Escape')") is True and ff.script("return document.getElementById('modal').hidden")
    # hide / restore selected FE elements (display only)
    ff.script("__gui.fe.selElems = new Set([1, 2, 3]); __gui.fe.draw()")
    n0 = ff.script("return __gui.fe._hit.faces.length")
    ff.script("__key('h')")
    assert ff.script("return [__gui.fe.hiddenElems.size, __gui.fe._hit.faces.length]") == [3, n0 - 3]
    ff.script("__key('H', {shiftKey: true})")
    assert ff.script("return [__gui.fe.hiddenElems.size, __gui.fe._hit.faces.length]") == [0, n0]


def test_theme_panels_console(page):
    ff = page
    t0 = ff.script("return document.documentElement.dataset.theme")
    ff.script("document.getElementById('btn-theme').click()")
    t1 = ff.script("return [document.documentElement.dataset.theme, localStorage.getItem('aw.theme'), getComputedStyle(document.documentElement).getPropertyValue('--page').trim()]")
    assert t1[0] != t0 and t1[1] == t1[0] and t1[2] == ("#f9f9f9" if t1[0] == "light" else "#0b0b0b")
    ff.script("document.getElementById('btn-theme').click()")
    # collapse the model tree: the viewport gets wider; restore
    w0 = ff.script("return document.getElementById('view-fe').clientWidth || document.getElementById('view').clientWidth")
    ff.script("document.querySelector('#ws-results [data-panel=left]').click()")
    time.sleep(0.3)
    r = ff.script("""return [document.getElementById('ws-results').classList.contains('noleft'),
      getComputedStyle(document.querySelector('#ws-results .sidebar')).display,
      document.getElementById('view-fe').clientWidth || document.getElementById('view').clientWidth]""")
    assert r[0] and r[1] == "none" and r[2] > w0 + 150
    ff.script("document.querySelector('#ws-results [data-panel=left]').click()")
    # drag the right panel edge
    w = ff.script("""const h = document.querySelector('#ws-results .right-resize'), b = h.getBoundingClientRect(), x = b.left + 3, y = b.top + 50;
      const r0 = document.querySelector('#ws-results .right').getBoundingClientRect().width;
      h.dispatchEvent(new PointerEvent('pointerdown', {clientX: x, clientY: y, bubbles: true, pointerId: 1}));
      window.dispatchEvent(new PointerEvent('pointermove', {clientX: x - 80, clientY: y, bubbles: true, pointerId: 1}));
      window.dispatchEvent(new PointerEvent('pointerup', {clientX: x - 80, clientY: y, bubbles: true, pointerId: 1}));
      return [r0, document.querySelector('#ws-results .right').getBoundingClientRect().width]""")
    assert abs(w[1] - (w[0] + 80)) <= 2
    ff.script("document.getElementById('ws-results').style.removeProperty('--right'); localStorage.removeItem('aw.w--right')")
    # console: filter and collapse
    ff.script("GUI.ui.messages(true)")                                  # M14.1: closed by default
    r = ff.script("""const con = document.querySelector('#ws-results .console'); con.querySelector('[data-lvl=warn]').click();
      const info = document.querySelector('#console .ln.info'), warn = document.querySelector('#console .ln.warn');
      const res = [document.getElementById('console').dataset.filter, getComputedStyle(info).display, warn ? getComputedStyle(warn).display : 'block'];
      con.querySelector('[data-lvl=all]').click(); con.querySelector('[data-collapse]').click();
      res.push(document.getElementById('ws-results').classList.contains('console-min'), getComputedStyle(document.getElementById('console')).display);
      con.querySelector('[data-collapse]').click(); return res""")
    assert r == ["warn", "none", "block", True, "none"]


def test_preprocessor_workflow_breadcrumb_and_execution_controls(page):
    ff = page
    ff.script("__prep.workspace('prep')")
    _wait(ff, "return !!__prep.S.sources")
    ff.script("document.querySelector('#p-crumbs button[data-step=mesh]').click()")
    r = ff.script("""return [Array.from(document.querySelectorAll('#ws-prep .steps > details')).filter(d => d.open).map(d => d.dataset.step),
      document.querySelector('#p-crumbs button.on').dataset.step, document.querySelector('#p-tabs button.on').dataset.t]""")
    assert r == [["mesh"], "mesh", "mesh"]
    assert ff.script("return [typeof GUI.ui.step, GUI.ui.currentStep]") == ["function", "mesh"]   # step() stays callable
    ff.script("GUI.shell.run('s-exec')")
    _wait(ff, "return document.querySelector('#p-tabs button.on').dataset.t === 'exec'")      # M14.1: menu Analysis (before: toolbar icon)
    r = ff.script("""const b = document.getElementById('p-ex-plan'); return [b.offsetParent !== null, document.querySelector('#p-tabs button.on').dataset.t,
      document.getElementById('p-ex-budget').value]""")
    assert r == [True, "exec", "300"]
    # progressive disclosure: the advanced kernel / symmetry settings are collapsed by default
    ff.script("document.querySelector('#p-crumbs button[data-step=mesh]').click()")
    assert ff.script("return document.querySelector('[data-k=\"aerodynamics.kernel\"]').closest('details').open") is False
    # prep shortcuts on a loaded model: H hides selected elements, Shift+H restores
    ff.script(f"__prep.openSpec('{A0}')")
    _wait(ff, "return !!__prep.S.fem && !!__prep.sc.fem", 180)
    ff.script("__prep.selectElems([10, 11])")
    ff.script("__key('h')")
    assert ff.script("return [__prep.sc.hiddenElems.size, __prep.S.sel.elems.size]") == [2, 0]
    ff.script("__key('H', {shiftKey: true})")
    assert ff.script("return __prep.sc.hiddenElems.size") == 0
    ff.script("__prep.workspace('results')")


def test_no_page_errors(page):
    assert page.script("return window.__guiErrors") == []
