"""M10 GUI preview in a real browser (headless Firefox via the M8.4 Marionette client; skipped without Firefox).

Checks the page end to end on Windows: it loads without script errors, labels synthetic / extended results, and the
3-D aeroelastic shape it draws is the stored eigenvector superposed on the stored structural modes (compared with an
independent NumPy evaluation), and an invalid p-k point shows no shape.
"""
from __future__ import annotations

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
        t0 = time.time()
        while time.time() - t0 < 60 and not ff.script("return !!(window.__gui && window.__gui.S.res)"):
            time.sleep(0.25)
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


def test_page_loads_without_errors_and_shows_the_verification_status(page):
    assert page.script("return window.__guiErrors") == []
    top = page.script("return document.getElementById('baseline').innerText")
    tip = page.script("return Array.from(document.querySelectorAll('#baseline [title], #btn-status')).map(e => e.title).join(' ')")
    assert "PROVISIONALLY COMPLETE" in tip and "NOT FULLY VERIFIED" in top and "DEV-1" in top and "DEV-5b" in top
    cls = page.script("return document.getElementById('classbar').innerText")
    assert "validation condition" in cls and "regression vs frozen prediction: pass" in cls


def test_aeroelastic_shape_is_the_stored_eigenvector_on_the_stored_modes(page):
    from gui import data as D
    page.script("const S = __gui.S; S.theta = 0; S.scale = 1; S.sel = {kind: 'cand', i: 0}; __gui.setView('aemode');")
    pts = np.array(page.script("return Array.from(__gui.vp.field.pts)"))
    nodes = np.array(page.script("return Array.from(__gui.vp.field.nodes)"))
    span = page.script("return __gui.vp.span")
    r, g = D.results("agard445_6_R", "sweep_tp3_M0p499"), D.geometry("agard445_6_R")
    x = np.array(r["crit_x"]["re"][0]) + 1j * np.array(r["crit_x"]["im"][0])
    idx = [g["modes"]["mode_id"].index(m) for m in r["mode_id"]]
    zp = np.array(g["modes"]["w_interface"])[idx].T @ x
    zn = np.array(g["modes"]["w_aero_nodes"])[idx].T @ x
    a = 0.18 * span / max(np.abs(zp).max(), np.abs(zn).max())
    assert np.allclose(pts, a * zp.real, rtol=1e-12, atol=1e-15)
    assert np.allclose(nodes, a * zn.real, rtol=1e-12, atol=1e-15)
    assert "AEROELASTIC MODE" in page.script("return document.getElementById('modetag').innerText")


def test_invalid_point_has_no_shape_and_synthetic_case_is_labelled(page):
    from gui import data as D
    r = D.results("agard445_6_R", "sweep_tp3_M0p499")
    b, i = next((k, int(np.flatnonzero(np.array(br["status"]) == 2)[0])) for k, br in enumerate(r["branches"])
                if 2 in br["status"])
    page.script(f"__gui.S.sel = {{kind: 'pt', b: {b}, i: {i}}}; __gui.setView('aemode');")
    assert page.script("return __gui.vp.field.pts") is None
    assert "NO SHAPE" in page.script("return document.getElementById('modetag').innerText")
    page.script("__gui.selectProject('synthetic_plate')")
    assert _wait(page, "return __gui.S.runId === 'synthetic_plate' && !!__gui.S.res && __gui.S.res.run === 'synthetic_plate'")
    cls = page.script("return document.getElementById('classbar').innerText")
    assert "SYNTHETIC" in cls and "NOT VALIDATED" in cls
    assert page.script("return window.__guiErrors") == []
