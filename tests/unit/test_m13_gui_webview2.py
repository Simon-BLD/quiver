"""M13 interaction in the real embedded WebView2 window (pywebview, hidden; skipped without the optional desktop packages).

In the Edge engine the user ships with: open model A (full FE mesh), pick an FE node with real pointer events on the
canvas -> the inspector names the deck node id; typed selection; keyboard shortcuts 2 (top), P (perspective), R
(reset); the View popover buttons; no page errors.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from gui import desktop as DT  # noqa: E402
from gui import fem as FEM  # noqa: E402

A0 = "cases/agard445_6/modal_import/A0.calculix.json"
HAVE = {s["path"] for s in FEM.import_specs() if s.get("deck_available") and s.get("modes_available")}

STEPS = r"""
(function () {
  const out = window.__m13 = window.__m13 || {step: 0};
  const G = window.__gui; if (!(G && G.S.res)) return JSON.stringify({wait: 'boot'});
  const key = (k) => document.body.dispatchEvent(new KeyboardEvent('keydown', {key: k, bubbles: true, cancelable: true}));
  if (out.step === 0) { document.getElementById('start-close').click(); G.setView('geom'); G.selectProject('agard445_6_A'); out.step = 1; return JSON.stringify({wait: 'select'}); }
  if (out.step === 1) { if (!(G.FE.model && G.FE.info.run === 'agard445_6_A' && G.fe.fem)) return JSON.stringify({wait: 'fe'});
    key('2'); out.top = G.fe.cam.pitch > 1.5;
    const fe = G.fe, nid = G.FE.info.modal_basis.matched_node_ids[60], i = fe.fem.idIndex.get(nid); fe.draw();
    const q = fe.project(fe.displayedNode(i)), c = document.getElementById('view-fe'), r = c.getBoundingClientRect();
    const o = {clientX: r.left + q[0], clientY: r.top + q[1], button: 0, pointerId: 1, bubbles: true};
    c.dispatchEvent(new PointerEvent('pointerdown', o)); c.dispatchEvent(new PointerEvent('pointerup', o));
    out.nid = nid; out.step = 2; return JSON.stringify({wait: 'pick'}); }
  if (out.step === 2) { const t = document.getElementById('insp').textContent;
    if (!t.includes('FE node ' + out.nid + ' (deck id)')) return JSON.stringify({wait: 'insp'});
    out.picked = G.S.selEnt && G.S.selEnt.id === out.nid;
    key('P'); out.persp = G.fe.cam.persp === true; key('R'); out.reset = G.fe.cam.persp === false;
    document.querySelector('#view-pop [data-c="front"]').click(); out.front = Math.abs(G.fe.cam.yaw - Math.PI / 2) < 1e-9;
    const f = document.getElementById('find'); f.value = 'node 999999999'; document.getElementById('find-go').click();
    out.findErr = document.getElementById('find-msg').textContent;
    out.errors = window.__guiErrors; out.ua = navigator.userAgent; out.done = true;
    return JSON.stringify(out); }
  return JSON.stringify(out);
})()
"""


@pytest.mark.skipif(not DT.webview_available(), reason="optional pywebview (requirements-desktop.lock.txt) not installed")
@pytest.mark.skipif(A0 not in HAVE, reason="A0 FE files not available")
def test_webview2_pick_inspect_shortcuts_and_view_controls():
    seen, logs = {}, []

    def hook(win):
        t0 = time.time()
        while time.time() - t0 < 180:
            v = win.evaluate_js(STEPS)
            if v:
                d = json.loads(v)
                if d.get("done"):
                    seen.update(d)
                    break
            time.sleep(0.3)
        win.destroy()

    rc = DT.run(0, "webview", log=logs.append, webview_hook=hook, webview_hidden=True)
    assert rc == 0 and seen.get("done"), (seen, logs[-5:])
    assert "Edg/" in seen["ua"] and seen["errors"] == []
    assert seen["top"] and seen["picked"] and seen["persp"] and seen["reset"] and seen["front"]
    assert "not in the FE model" in seen["findErr"]
