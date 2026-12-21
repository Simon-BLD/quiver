"""M10.3a: results API facts the GUI relies on, and the WebView2 desktop window (no browser automation here).

* the stored damping convention, checked on every stored oscillatory p-k point of every registered sweep:
  Im p > 0 and g = 2 Re p / Im p, so zeta = -Re p / |p| = -g / sqrt(4 + g^2) exactly (gui/web/js/damping.js) and
  zeta = 0 <=> g = 0; non-oscillatory roots carry no g (they are never drawn as a damping curve);
* eigenvectors: stored for every valid / uncertain point (status 0 / 1), absent (NaN -> null) at every invalid point
  (status 2); nothing is interpolated;
* case dependence: per Mach the flight condition, curves, candidates, eigenvectors and GAF differ, the run's structural
  modes (mode ids, frequencies) are identical;
* desktop: optional packages pinned with hashes, outside the core lock; the embedded WebView2 window (pywebview, hidden)
  loads the GUI from the loopback server and, when closed, stops the server and frees the port.
"""
from __future__ import annotations

import json
import math
import re
import socket
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))

from gui import data as D  # noqa: E402
from gui import desktop as DT  # noqa: E402

SWEEPS = [(p["id"], s["id"]) for p in D.catalog()["projects"] for s in p["sweeps"] if s["available"]]


def _zeta(re_p, im_p):
    return -re_p / math.hypot(re_p, im_p)


@pytest.mark.parametrize("run,sweep", SWEEPS)
def test_stored_damping_convention_and_exact_damping_ratio(run, sweep):
    a, _meta = D._read(D.results_path(run, sweep))
    osc = a["pk_oscillatory"]
    p, g = a["pk_p"][osc], a["pk_g"][osc]
    assert np.all(p.imag > 0)
    assert np.array_equal(g, 2 * p.real / p.imag)                      # bit-exact: the stored definition
    z = -p.real / np.abs(p)
    assert np.allclose(z, -g / np.sqrt(4 + g * g), rtol=1e-12, atol=1e-15)
    assert np.all(np.sign(z) == -np.sign(g)) and np.all(np.abs(z) < 1)
    r = D.results(run, sweep)                                           # the API never gives a real root a damping
    for k, b in enumerate(r["branches"]):
        assert all((gv is None) == (not o) for gv, o in zip(b["g"], b["oscillatory"]))


def test_g_equals_minus_two_zeta_is_only_a_small_damping_approximation():
    for g in (0.0, 1e-3, 0.1, 1.0, 10.0, 65.6):
        z = -g / math.sqrt(4 + g * g)
        exact = _zeta(g / 2, 1.0) if g else 0.0                         # p = omega (gamma + i), omega = 1, gamma = g / 2
        assert abs(z - exact) < 1e-15
        assert abs(-2 * z / math.sqrt(1 - z * z) - g) < 1e-12 * max(1, g)
    assert abs(-0.1 / math.sqrt(4.01) - (-0.05)) < 1e-4 and abs(-65.6 / math.sqrt(4 + 65.6 ** 2) - (-32.8)) > 30


@pytest.mark.parametrize("run,sweep", SWEEPS)
def test_eigenvectors_are_stored_exactly_where_the_point_is_valid(run, sweep):
    r = D.results(run, sweep)
    for b in r["branches"]:
        for i, st in enumerate(b["status"]):
            re_, im_ = b["x"]["re"][i], b["x"]["im"][i]
            if st == 2:
                assert all(v is None for v in re_) and all(v is None for v in im_)
            else:
                assert all(v is not None and math.isfinite(v) for v in re_ + im_)
                assert len(re_) == len(r["mode_id"])


def test_results_are_case_dependent_and_structural_modes_are_not():
    runs = {}
    for run, sweep in SWEEPS:
        runs.setdefault(run, []).append(sweep)
    for run, sweeps in runs.items():
        if len(sweeps) < 2:
            continue
        rs = [D.results(run, s) for s in sweeps]
        assert len({r["flight_condition"]["mach"] for r in rs}) == len(rs)
        assert all(r["run"] == run and r["sweep"] == s for r, s in zip(rs, sweeps))
        for r in rs[1:]:
            assert r["mode_id"] == rs[0]["mode_id"] and r["freq_hz"] == rs[0]["freq_hz"]     # Mach-independent
            assert r["gaf"]["abs"] != rs[0]["gaf"]["abs"]                                     # case-dependent
            assert [b["g"] for b in r["branches"]] != [b["g"] for b in rs[0]["branches"]]
        g = D.geometry(run)
        assert [int(m) for m in g["modes"]["mode_id"]] == [int(m) for m in rs[0]["mode_id"]][: len(g["modes"]["mode_id"])] or \
            set(int(m) for m in rs[0]["mode_id"]) <= set(int(m) for m in g["modes"]["mode_id"])


# ------------------------------------------------------------------------------------------------ desktop
def test_desktop_packages_are_optional_pinned_and_listed():
    txt = (ROOT / "requirements-desktop.lock.txt").read_text(encoding="utf-8")
    pins = re.findall(r"^([A-Za-z0-9_.-]+)==(\S+) --hash=sha256:([0-9a-f]{64})$", txt, re.M)
    names = {n.lower() for n, _v, _h in pins}
    assert names == {"pywebview", "pythonnet", "clr_loader", "cffi", "pycparser", "bottle", "proxy_tools", "typing_extensions"}
    for n in names:
        assert re.search(rf"^# {re.escape(n)}\s+\S+", txt, re.M | re.I), f"licence / purpose of {n} not listed"
    core = (ROOT / "requirements.lock.txt").read_text(encoding="utf-8").lower()
    assert not any(re.search(rf"^{re.escape(n)}==", core, re.M) for n in names)           # core environment unchanged


@pytest.mark.skipif(not DT.webview_available(), reason="optional pywebview (requirements-desktop.lock.txt) not installed")
def test_webview2_window_loads_the_gui_and_its_close_stops_the_server():
    assert DT.find_engine("auto")[0] == "webview"
    seen, logs = {}, []

    def hook(win):
        t0 = time.time()
        while time.time() - t0 < 90:
            v = win.evaluate_js("JSON.stringify({ok: !!(window.__gui && window.__gui.S.res), run: window.__gui && window.__gui.S.runId,"
                                " errors: window.__guiErrors, ua: navigator.userAgent, x: !!window.pywebview})")
            if v and json.loads(v)["ok"]:
                seen.update(json.loads(v))
                break
            time.sleep(0.3)
        seen["url"] = win.get_current_url()
        win.destroy()                                                   # = the user closes the window

    rc = DT.run(0, "webview", log=logs.append, webview_hook=hook, webview_hidden=True)
    assert rc == 0 and seen.get("ok") and seen["errors"] == [] and "Edg/" in seen["ua"]
    m = re.match(r"http://127\.0\.0\.1:(\d+)/$", seen["url"])
    assert m, seen["url"]                                               # loopback server URL, nothing else
    with pytest.raises(OSError):
        urllib.request.urlopen(f"http://127.0.0.1:{m.group(1)}/api/version", timeout=3)
    with socket.socket() as s:                                          # the port is free again
        s.bind(("127.0.0.1", int(m.group(1))))
    assert any("embedded WebView2" in x for x in logs) and any("server stopped" in x for x in logs)
