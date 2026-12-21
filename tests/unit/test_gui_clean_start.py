"""GUI clean start without the Git-excluded FE modal files (OI-62 clean-clone situation), headless Firefox.

The absence is SIMULATED in this server process: gui.fem.load raises FemError as it does when a CalculiX .frd named by
an import specification is not present. Nothing on disk is moved or changed. Required: on a fresh profile (no stored
theme or layers) the page starts with no page error; a run whose FE model cannot be loaded keeps its stored results,
falls back to the interface representation, disables the full-FE option and says why; no FE model is invented.
No FEM or DLM computation.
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
from gui import fullfem as FF  # noqa: E402
from gui import server as srv  # noqa: E402

pytestmark = pytest.mark.skipif(find_firefox() is None, reason="Firefox not installed")
RUN = "agard445_6_A"                     # its case links the A0 CalculiX import specification


def _wait(ff, js, t=120):
    t0 = time.time()
    while time.time() - t0 < t:
        v = ff.script(js)
        if v:
            return v
        time.sleep(0.15)
    raise AssertionError("timeout: " + js)


def test_clean_start_without_fe_modal_files(monkeypatch):
    calls = []

    def absent(source):
        calls.append(source)
        raise FEM.FemError("FILE_MISSING", "modal results file (.frd) not present: Git-excluded external asset (simulated)")
    monkeypatch.setattr(FEM, "load", absent)
    FF._info_cached.cache_clear()
    httpd, jobs = srv.open_server(0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    try:
        with Firefox(width=1400, height=900) as ff:
            ff.navigate(url)
            ff.script("localStorage.clear()")
            ff.navigate(url)                                                # fresh profile: defaults only
            _wait(ff, "return !!(window.__gui && window.__gui.S.res)")
            assert ff.script("return document.documentElement.dataset.theme") == "dark"
            ff.script(f"__gui.selectProject('{RUN}')")
            _wait(ff, f"return __gui.S.runId === '{RUN}' && !!__gui.S.res && !!__gui.FE.info && __gui.FE.info.run === '{RUN}'")
            st = ff.script("const sel = document.querySelector('#repr-sel'); sel.value = 'fe'; sel.dispatchEvent(new Event('change'));"
                           "return {info: __gui.FE.info, model: __gui.FE.model, eff: __gui.reprEff(), res: !!__gui.S.res,"
                           " feDisabled: sel.querySelector('option[value=\"fe\"]').disabled, feHidden: document.querySelector('#view-fe').hidden,"
                           " collector: Array.isArray(window.__guiErrors), errors: window.__guiErrors}")
    finally:
        httpd.shutdown()
        srv.close_server(httpd, jobs)
        FF._info_cached.cache_clear()
    assert calls, "the simulated absence was never reached (gui.fem.load not called)"
    assert st["info"]["available"] is False and "FILE_MISSING" in st["info"]["reason"]
    assert st["model"] is None and st["eff"] == "iface" and st["feDisabled"] and st["feHidden"]
    assert st["res"] and st["collector"] and st["errors"] == []                                 # stored results still shown
