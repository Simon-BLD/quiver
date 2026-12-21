"""M12 GUI postprocessing in a real browser (headless Firefox via the M8.4 Marionette client; skipped without Firefox).

Oracles of docs/m12_preregistration.md exercised in the page:
  O1.2  the JavaScript colour mapping (continuous, discrete, reversed, clamped, missing) equals an independent Python
        evaluation of the pre-registered formulas;
  O2.3  colours do not change when the display magnification (Scale) changes;
  O2.4  the existing M10 shape oracle still holds with an M12 field selected (test_gui_browser covers it unchanged);
  O3.x  the Delta c_p drawn on the DLM panels is the server's gated field (Re / Im / |z| / instantaneous at theta);
  plus: legends carry quantity, units and normalisation; unavailable fields state their reason; the Fields and
  Diagnostics tabs render; exports from the UI write metadata-bearing files into the export folder.
"""
from __future__ import annotations

import json
import math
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

from marionette import Firefox, find_firefox  # noqa: E402

pytestmark = pytest.mark.skipif(find_firefox() is None, reason="Firefox not installed")
RUN, SWEEP = "agard445_6_R", "sweep_tp3_M0p499"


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
        _wait(ff, "return !!(window.__gui && window.__gui.S.res && window.GUI.cmap.list().length)")
        yield ff
    httpd.shutdown()
    httpd.server_close()


def _wait(ff, js, t=60):
    t0 = time.time()
    while time.time() - t0 < t:
        if ff.script(js):
            return True
        time.sleep(0.25)
    return False


def _select(ff, field, rep, sel="{kind: 'cand', i: 0}", view="aemode", theta=0.0, scale=1.0):
    ff.script(f"const S = __gui.S; S.playing = false; S.theta = {theta}; S.scale = {scale}; S.sel = {sel}; __gui.setView('{view}');"
              f"const P = GUI.post.state; P.field = '{field}'; P.rep = '{rep}'; __gui.applyField();")
    assert _wait(ff, f"const L = GUI.post.state.last; return !!(L && L.key === '{field}:{rep}' && GUI.post.state.data)")
    ff.script("__gui.applyField();")


# ---------------------------------------------------------------------------------------------------- O1.2
def _py_index(v, lo, hi, reversed_=False, discrete=False, bands=10):
    """Independent evaluation of the pre-registered mapping (section 2, P1)."""
    if v is None or not math.isfinite(v):
        return -1
    t = min(1.0, max(0.0, (v - lo) / (hi - lo)))
    if reversed_:
        t = 1.0 - t
    if discrete:
        n = max(2, min(32, bands))
        t = (min(math.floor(t * n), n - 1) + 0.5) / n
    return int(math.floor(t * 255 + 0.5))   # Math.round for t >= 0


def test_page_loads_with_palettes_and_no_errors(page):
    assert page.script("return window.__guiErrors") == []
    assert page.script("return GUI.cmap.list().length") == 29
    opts = page.script("return Array.from(document.querySelectorAll('#pf-field option')).map(o => o.value)")
    assert "legacy" in opts and "off" in opts


def test_o1_2_colour_index_matches_python(page):
    rng = np.random.default_rng(12)
    vals = [None, float("nan"), -3.0, -1.0, 0.0, 1e-12, 0.5, 1.0, 2.5] + list(rng.uniform(-1.5, 1.5, 200))
    for st in ({}, {"reversed": True}, {"discrete": True, "bands": 7}, {"discrete": True, "bands": 7, "reversed": True},
               {"discrete": True, "bands": 2}):
        js = json.dumps([None if v is None or not math.isfinite(v) else v for v in vals])
        got = page.script(f"const st = Object.assign({{reversed: false, discrete: false, bands: 10}}, {json.dumps(st)});"
                          f"return {js}.map(v => GUI.cmap.mapIndex(v, st, {{lo: -1, hi: 2}}).i)")
        exp = [_py_index(None if v is None or not math.isfinite(v) else v, -1, 2, st.get("reversed", False),
                         st.get("discrete", False), st.get("bands", 10)) for v in vals]
        assert got == exp, st


# ---------------------------------------------------------------------------------------------------- O3 / O2.3
def test_dcp_on_panels_is_the_gated_server_field(page):
    from gui import post as P
    pr = P.pressure(RUN, SWEEP, "crit")
    assert pr["available"]
    z = np.array(pr["re"]) + 1j * np.array(pr["im"])
    for rep, th, exp in (("re", 0.0, z.real), ("im", 0.0, z.imag), ("abs", 0.0, np.abs(z)),
                         ("inst", 1.1, (z * np.exp(1.1j)).real)):
        _select(page, "dcp", rep, theta=th)
        got = np.array(page.script("return Array.from(GUI.post.state.last.ev.panel)"))
        assert np.allclose(got, exp, rtol=1e-12, atol=1e-12 * np.abs(z).max()), rep
    # phase: masked where |z| is negligible, else (-180, 180]
    _select(page, "dcp", "phase")
    got = np.array(page.script("return Array.from(GUI.post.state.last.ev.panel).map(v => isFinite(v) ? v : null)"), dtype=float)
    ref = np.angle(z, deg=True)
    ok = np.isfinite(got)
    assert ok.mean() > 0.99 and np.allclose(got[ok], ref[ok], atol=1e-9)
    spec = page.script("const s = GUI.post.state.last.spec; return {t: s.title, u: s.units, n: s.norm, k: s.kind, w: s.warn}")
    assert "k_f" in spec["t"] and spec["u"].startswith("1/m") and spec["k"] == "phase"
    assert any("critical point only" in w for w in spec["w"])


def test_o2_3_colours_do_not_depend_on_scale(page):
    for field in ("dcp", "w"):
        cols = []
        for sc in (0.3, 1.0, 2.7):
            _select(page, field, "inst", theta=0.7, scale=sc)
            cols.append(page.script("const p = __gui.vp.paint, n = __gui.S.geom.aero.panels.length;"
                                    "return Array.from({length: n}, (_, i) => p.panel ? p.panel(i) : null)"))
        assert cols[0] == cols[1] == cols[2], field
        assert len(set(cols[0])) > 10


def test_w_field_is_n1_normalised_and_shape_oracle_unchanged(page):
    from gui import data as D
    _select(page, "w", "abs", theta=0.0, scale=1.0)
    d = page.script("return GUI.post.state.data")
    assert max(d["components"]["w"]["abs"]) == pytest.approx(1.0, abs=1e-12)
    # O2.4: the M10 geometric shape (vp.field) is still the stored eigenvector on the stored modes
    pts = np.array(page.script("return Array.from(__gui.vp.field.pts)"))
    span = page.script("return __gui.vp.span")
    r, g = D.results(RUN, SWEEP), D.geometry(RUN)
    x = np.array(r["crit_x"]["re"][0]) + 1j * np.array(r["crit_x"]["im"][0])
    idx = [g["modes"]["mode_id"].index(m) for m in r["mode_id"]]
    zp = np.array(g["modes"]["w_interface"])[idx].T @ x
    zn = np.array(g["modes"]["w_aero_nodes"])[idx].T @ x
    a = 0.18 * span / max(np.abs(zp).max(), np.abs(zn).max())
    assert np.allclose(pts, a * zp.real, rtol=1e-12, atol=1e-15)
    assert "m/m" in page.script("return GUI.post.state.last.spec.units")


def test_unavailable_fields_state_their_reason(page):
    page.script("const S = __gui.S; S.sel = {kind: 'pt', b: 0, i: 5}; __gui.setView('aemode'); __gui.applyField();")
    opt = page.script("const o = document.querySelector('#pf-field option[value=dcp]'); return {d: o.disabled, t: o.title}")
    assert opt["d"] and "P7" in opt["t"]
    page.script("__gui.setView('geom'); __gui.applyField();")
    assert "critical" in page.script("return document.querySelector('#pf-field option[value=work]').title")


def test_fields_and_diagnostics_tabs_render(page):
    page.script("const S = __gui.S; S.sel = {kind: 'cand', i: 0}; __gui.setView('aemode'); __gui.tab('fields');")
    assert _wait(page, "return /G5/.test(document.getElementById('post-fields').innerText)")
    txt = page.script("return document.getElementById('post-fields').innerText")
    assert "not experimental validation" in txt.lower() or "not validation" in txt.lower() or "validation" in txt
    page.script("__gui.tab('rl');")                                       # M14.1: own tab
    assert _wait(page, "return document.querySelectorAll('#post-rl svg.plot').length === 1")
    page.script("__gui.tab('diag');")
    assert _wait(page, "return document.querySelectorAll('#post-diag svg.plot').length >= 3")
    t = page.script("return document.getElementById('dg-pair-txt').innerText")
    assert "eigenvalue coalescence" in t and "frequency proximity" in t
    assert page.script("return window.__guiErrors") == []


def test_exports_from_the_ui_carry_metadata(page, tmp_path, monkeypatch):
    from gui import post_export as PX
    monkeypatch.setattr(PX, "export_dir", lambda: tmp_path)
    _select(page, "dcp", "re")
    page.script("__gui.tab('fields');")
    assert _wait(page, "return !!document.querySelector('#post-fields [data-x=csv]')")
    for x in ("csv", "vtp", "png3d"):
        page.script(f"document.querySelector('#post-fields [data-x={x}]').click()")
        assert _wait(page, "return /written|refused/.test(document.getElementById('post-xout').innerText)", 30)
        assert "written" in page.script("return document.getElementById('post-xout').innerText"), x
        page.script("document.getElementById('post-xout').textContent = ''")
    files = sorted(p.suffix for p in tmp_path.iterdir())
    assert files == [".csv", ".png", ".vtp"]
    png = next(tmp_path.glob("*.png")).read_bytes()
    md = json.loads(PX.png_text(png)["Quiver-metadata"])
    assert md["run"] == RUN and md["colour_map"]["palette"] and md["validation_status"]["class"]
    page.script("__gui.tab('rl');")
    assert _wait(page, "return !!document.querySelector('#dg-rl svg') && !!document.querySelector('[data-p=rl] [data-fig=dg-rl]')")
    page.script("document.querySelector('[data-p=rl] [data-fig=dg-rl]').click()")
    assert _wait(page, "return /written|refused/.test(document.querySelector('[data-p=rl] .xout').innerText)", 30)
    assert "written" in page.script("return document.querySelector('[data-p=rl] .xout').innerText")
    svg = next(tmp_path.glob("*root_locus.svg")).read_text(encoding="utf-8")
    assert "quiver-metadata" in svg and "var(--" not in svg


def test_model_A_fields_tab_shows_G2_G2E_failed_and_the_A1_route(page):
    """OI-70: for Model A the Fields tab lists G2 (FAIL, unchanged), the pre-registered G2-E (FAIL on E1) and the
    POST-OBSERVATION amendment G2-E/A1 (pass), with the basis label; Delta c_p is offered at k_f with the A1 legend note.
    Runs last in this module (it switches the run)."""
    page.script("__gui.selectProject('agard445_6_A', 'sweep_tp3_M0p499')")
    assert _wait(page, "const S = __gui.S; return S.runId === 'agard445_6_A' && !!S.res", 120)
    page.script("const S = __gui.S; S.sel = {kind: 'cand', i: 0}; __gui.setView('aemode'); __gui.tab('fields');")
    assert _wait(page, "return /G2-E\\/A1/.test(document.getElementById('post-fields').innerText)", 60)
    txt = page.script("return document.getElementById('post-fields').innerText")
    assert "OI-70 equivalence" in txt and "evidence failed: E1" in txt and "POST-OBSERVATION amendment A1" in txt
    assert "post-observation amendment A1" in txt and "pre-registered G2 and G2-E failed" in txt
    _select(page, "dcp", "re")
    assert page.script("return GUI.post.state.last.spec.warn.some(w => /amendment A1/.test(w))")
    opt = page.script("const o = document.querySelector('#pf-field option[value=work]'); return {d: o.disabled, l: o.textContent}")
    assert not opt["d"] and "unavailable" not in opt["l"]
    assert page.script("return window.__guiErrors") == []


def test_model_B_fields_tab_shows_G2_failed_and_the_G2RB_route(page):
    """M12.1 / OI-70 B: the Fields tab lists G2 (FAIL, unchanged) and the POST-OBSERVATION route G2-RB (pass) with the
    basis label; Delta c_p is offered at k_f with the G2-RB legend note (run-basis table, stored B table not used).
    Runs after the Model A test (it switches the run)."""
    page.script("__gui.selectProject('agard445_6_B', 'sweep_tp2_M0p678')")
    assert _wait(page, "const S = __gui.S; return S.runId === 'agard445_6_B' && !!S.res", 120)
    page.script("const S = __gui.S; S.sel = {kind: 'cand', i: 0}; __gui.setView('aemode'); __gui.tab('fields');")
    assert _wait(page, "return /G2-RB/.test(document.getElementById('post-fields').innerText)", 60)
    txt = page.script("return document.getElementById('post-fields').innerText")
    assert "POST-OBSERVATION route G2-RB" in txt and "stored B table" in txt and "fails G2 and is not used" in txt
    assert "OI-70 equivalence" not in txt and "amendment A1" not in txt
    _select(page, "dcp", "re")
    assert page.script("return GUI.post.state.last.spec.warn.some(w => /G2-RB/.test(w))")
    assert page.script("return window.__guiErrors") == []
