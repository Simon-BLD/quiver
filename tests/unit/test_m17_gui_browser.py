"""M17 GUI corrections in a real browser (headless Firefox via the M8.4 Marionette client; skipped without Firefox).

OI-89  a deferred automatic camera fit must not override a deliberate user camera move: the FE-mesh request of a run is
       held back DETERMINISTICALLY (window.fetch wrapper waiting on a promise the test resolves), the user zooms the view
       while it is pending, then the request is released. Expected: the view is not switched to the fitted FE mesh, the
       user's camera is unchanged, the switch is offered in the console. Control: without a camera move the FE mesh is
       shown as before (behaviour unchanged).
OI-88  an action refused because another request is running is named at the busy indicator (not only in the console).
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "viewer"))

from marionette import Firefox, find_firefox  # noqa: E402

from gui import fem as FEM  # noqa: E402

A0 = "cases/agard445_6/modal_import/A0.calculix.json"
HAVE = {s["path"] for s in FEM.import_specs() if s.get("deck_available") and s.get("modes_available")}
pytestmark = pytest.mark.skipif(find_firefox() is None, reason="Firefox not installed")
need_fe = pytest.mark.skipif(A0 not in HAVE, reason="A0 FE files not available")
RUN_FE, SWEEP = "agard445_6_A", "sweep_tp3_M0p499"

HOLD = """
if (!window.__feHold) {
  const orig = window.fetch.bind(window);
  window.__feHold = { pending: 0, release: null };
  window.fetch = (url, o) => {
    if (String(url).includes('/api/fullfem/') && window.__feHold.armed) {
      window.__feHold.pending++;
      return new Promise(res => { window.__feHold.release = () => res(orig(url, o)); });
    }
    return orig(url, o);
  };
}
window.__feHold.armed = true; window.__feHold.release = null;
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
        yield ff
    httpd.shutdown()
    srv.close_server(httpd, jobs)


def _wait(ff, js, t=120):
    t0 = time.time()
    while time.time() - t0 < t:
        v = ff.script(js)
        if v:
            return v
        time.sleep(0.1)
    raise AssertionError(f"timeout waiting for: {js}")


def _other_run(ff):
    return ff.script(f"return __gui.S.catalog.projects.find(p => p.id !== '{RUN_FE}' && p.sweeps.some(s => s.available)).id")


def _open_held(ff):
    """Open RUN_FE with its FE request held back; returns once the geometry is shown and the FE request is pending."""
    ff.script(f"__gui.selectProject('{_other_run(ff)}')")
    _wait(ff, f"return __gui.S.runId !== '{RUN_FE}' && !__gui.S.loading")
    ff.script(HOLD + f"__gui.setView('aemode'); __gui.selectProject('{RUN_FE}', '{SWEEP}')")
    _wait(ff, "return !!__gui.S.geom && !!window.__feHold.release && !__gui.FE.model")


@need_fe
def test_oi89_user_zoom_during_fe_load_is_kept(page):
    ff = page
    _open_held(ff)
    assert ff.script("return __gui.reprEff()") == "iface"
    # a deliberate user zoom on the visible view (real wheel event on the canvas)
    ff.script("const c = document.querySelector('#view'); const r = c.getBoundingClientRect();"
              "c.dispatchEvent(new WheelEvent('wheel', {deltaY: -400, clientX: r.left + r.width / 2, clientY: r.top + r.height / 2, bubbles: true, cancelable: true}));")
    cam = ff.script("return Object.assign({}, __gui.vp.cam)")
    assert cam["zoom"] > 1.5                                    # the zoom happened
    ff.script("window.__feHold.armed = false; window.__feHold.release();")
    _wait(ff, f"return !!__gui.fe.fem && __gui.FE.info && __gui.FE.info.run === '{RUN_FE}'")
    time.sleep(0.5)                                             # any deferred (requestAnimationFrame) fit would have run
    assert ff.script("return __gui.reprEff()") == "iface"       # not switched under the user
    assert ff.script("return Object.assign({}, __gui.vp.cam)") == cam
    assert ff.script("return __gui.S.reprDeferred") is True
    assert ff.script("return [...document.querySelectorAll('#console .ln')].some(e => /NOT switched/.test(e.textContent))")
    # the user can still switch deliberately; the FE view is then fitted
    ff.script("const s = document.querySelector('#repr-sel'); s.value = 'fe'; s.dispatchEvent(new Event('change'));")
    _wait(ff, "return __gui.reprEff() === 'fe'")
    assert ff.script("return __gui.S.reprDeferred") is False


@need_fe
def test_oi89_control_without_camera_move_switches_to_fe(page):
    ff = page                                                    # runs after the held test: the FE answer is cached
    ff.script(f"__gui.selectProject('{_other_run(ff)}')")
    _wait(ff, f"return __gui.S.runId !== '{RUN_FE}' && !__gui.S.loading")
    ff.script(f"if (window.__feHold) window.__feHold.armed = false; __gui.setView('aemode'); __gui.selectProject('{RUN_FE}', '{SWEEP}')")
    _wait(ff, f"return !!__gui.fe.fem && __gui.FE.info && __gui.FE.info.run === '{RUN_FE}'")
    _wait(ff, "return __gui.reprEff() === 'fe'", 30)
    assert ff.script("return __gui.S.reprDeferred") in (False, None)


def test_oi88_refused_action_is_named_at_the_busy_indicator(page):
    ff = page
    ff.script("window.__hold88 = null; __prep.busy('long request', () => new Promise(r => { window.__hold88 = r; }));")
    _wait(ff, "return !!window.__hold88")
    r = ff.script("return __prep.busy('show execution plan', async () => 1)")
    assert r is None                                            # not started
    txt = ff.script("return document.querySelector('#p-busy').textContent")
    assert "show execution plan" in txt and "long request" in txt and "not started" in txt
    assert ff.script("return document.querySelector('#p-busy').classList.contains('refused')")
    ff.script("window.__hold88()")
    _wait(ff, "return document.querySelector('#p-busy').textContent === ''")
    assert not ff.script("return document.querySelector('#p-busy').classList.contains('refused')")
