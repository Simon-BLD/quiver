"""M10.3 GUI shell, full-FE representation and desktop prototype: server-side and static checks (no browser).

* full FE representation of a run (tools/gui/fullfem.py): the FE model is linked by record (file checksums), never by
  name; the aeroelastic full-mesh superposition is allowed only when the result's modal basis IS the FE import's basis
  (a sign-flipped or shifted basis is refused, never "corrected");
* DLM panel properties come from the stored M9.3 mesh (identity, area, normal);
* server: /api/fullfem, Origin check on POST, open_server / close_server lifecycle;
* desktop prototype (tools/gui/desktop.py): the window owns the server (closing it stops the server, frees the port);
* page structure: every element id the scripts use exists, every icon reference resolves, no external assets.
Needs the Git-excluded A0 / B0 FE files for the FE tests (skipped otherwise). No FEM / DLM computation.
"""
from __future__ import annotations

import json
import re
import socket
import sys
import threading
import types
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))

from gui import data as D  # noqa: E402
from gui import desktop as DT  # noqa: E402
from gui import fem as FEM  # noqa: E402
from gui import fullfem as FF  # noqa: E402
from gui import server as srv  # noqa: E402

A0 = "cases/agard445_6/modal_import/A0.calculix.json"
B0 = "cases/agard445_6/modal_import/B0.calculix.json"
HAVE = {s["path"] for s in FEM.import_specs() if s.get("deck_available") and s.get("modes_available")}
need_fe = pytest.mark.skipif(not {A0, B0} <= HAVE, reason="A0 / B0 FE files not available")
WEB = ROOT / "gui" / "web"


# ------------------------------------------------------------------------------------------------ full FE representation
@need_fe
@pytest.mark.parametrize("run,spec,family,rep", [("agard445_6_A", A0, "quad8", "shell"), ("agard445_6_B", B0, "hex20", "solid")])
def test_full_fe_is_linked_by_record_and_the_modal_basis_is_identical(run, spec, family, rep):
    i = FF.info(run)
    assert i["available"] and i["source"] == {"spec": spec}
    assert "sha256" in i["link"] and "inp" in i["link"] and "frd" in i["link"]      # by file checksums, not by name
    assert i["families"] == [family] and i["representation"].startswith(rep)
    s = i["summary"]
    assert s["complete_display"] and s["midside_nodes"] > 0 and s["unsupported"] == {}
    mb = i["modal_basis"]
    assert mb["compatible"] and i["aeroelastic_full_field"] and mb["problems"] == []
    c, _ = D.coupling_of(run)
    assert [m["mode"] for m in mb["modes"]] == [int(v) for v in c.mode_id]
    for m in mb["modes"]:
        assert m["ok"] and m["freq_rel_diff"] <= FF.FREQ_RTOL and m["w_rel_residual"] <= FF.W_RTOL
    assert mb["interface_points"] == len(c.field.point_id) and mb["max_point_node_distance_m"] <= 1e-9
    m = FEM.load({"spec": spec})                                      # the matched nodes are real deck node ids
    assert set(mb["matched_node_ids"]) <= set(m.node_ids.tolist())


def test_model_r_has_no_fe_representation():
    i = FF.info("agard445_6_R")
    assert i["available"] is False and "no FE model is linked" in i["reason"]
    assert FF.candidates("agard445_6_R") == []


@need_fe
def test_a_sign_flipped_or_foreign_basis_is_refused_not_corrected():
    c, _ = D.coupling_of("agard445_6_A")
    m = FEM.load({"spec": A0})
    W = np.array(c.field.w, float)
    k = [int(v) for v in c.field.mode_id].index(int(c.mode_id[1]))
    W[:, k] *= -1.0                                                   # mode 2 with the opposite sign
    flipped = types.SimpleNamespace(field=types.SimpleNamespace(xyz=c.field.xyz, point_id=c.field.point_id, w=W, mode_id=c.field.mode_id),
                                    mode_id=c.mode_id, freq_hz=c.freq_hz)
    r = FF._basis_check(flipped, m)
    assert r["compatible"] is False and any("opposite sign" in p for p in r["problems"])
    shifted = types.SimpleNamespace(field=types.SimpleNamespace(xyz=np.asarray(c.field.xyz) + [0.0, 0.0, 1e-3], point_id=c.field.point_id,
                                                                 w=c.field.w, mode_id=c.field.mode_id),
                                    mode_id=c.mode_id, freq_hz=c.freq_hz)
    r = FF._basis_check(shifted, m)
    assert r["compatible"] is False and any("do not coincide" in p for p in r["problems"])
    other = types.SimpleNamespace(field=c.field, mode_id=c.mode_id, freq_hz=np.asarray(c.freq_hz) * (1 + 1e-6))
    r = FF._basis_check(other, m)
    assert r["compatible"] is False and any("frequency" in p for p in r["problems"])


@need_fe
def test_point_coincidence_is_reported_as_the_criterion_not_as_nearest_ids():
    """Vibe r9 F4: the nearest node ids exist even when the coincidence criterion fails; the verdict is explicit."""
    c, _ = D.coupling_of("agard445_6_A")
    m = FEM.load({"spec": A0})
    assert FF._basis_check(c, m)["points_coincide"] is True
    shifted = types.SimpleNamespace(field=types.SimpleNamespace(xyz=np.asarray(c.field.xyz) + [0.0, 0.0, 1e-3], point_id=c.field.point_id,
                                                                 w=c.field.w, mode_id=c.field.mode_id),
                                    mode_id=c.mode_id, freq_hz=c.freq_hz)
    r = FF._basis_check(shifted, m)
    assert r["points_coincide"] is False and len(r["matched_node_ids"]) == r["interface_points"]


@need_fe
def test_info_cache_follows_the_linked_fe_files(monkeypatch):
    """Vibe r9 F2: a re-solved .frd / replaced deck of the linked specification invalidates the cached basis check."""
    FF.info("agard445_6_A")
    before = FF._info_cached.cache_info()
    FF.info("agard445_6_A")
    assert FF._info_cached.cache_info().hits == before.hits + 1
    real = FF.FEM._spec_key
    monkeypatch.setattr(FF.FEM, "_spec_key", lambda p: real(p) + (("re-solved", 1),))
    FF.info("agard445_6_A")
    assert FF._info_cached.cache_info().misses == before.misses + 1


@need_fe
def test_with_several_linked_specifications_the_verified_one_is_shown(monkeypatch):
    """Vibe r9 F6: not the first match by iteration order - the one whose modal basis passes; all are listed."""
    monkeypatch.setattr(FF, "candidates", lambda run: [{"spec": B0, "link": "test: foreign"}, {"spec": A0, "link": "test: own"}])
    i = FF.info("agard445_6_A")
    assert i["source"] == {"spec": A0} and i["aeroelastic_full_field"] is True
    assert [(q["spec"], q["modal_basis_compatible"]) for q in i["candidates"]] == [(B0, False), (A0, True)]
    monkeypatch.setattr(FF, "candidates", lambda run: [{"spec": B0, "link": "test: foreign only"}])
    i = FF.info("agard445_6_A")
    assert i["source"] == {"spec": B0} and i["aeroelastic_full_field"] is False and i["modal_basis"]["compatible"] is False


def test_dlm_panel_properties_come_from_the_stored_mesh():
    g = D.geometry("agard445_6_R")
    a = g["aero"]
    n = a["n_panels"]
    assert len(a["panel_key"]) == n and len(set(a["panel_key"])) == n          # M9.3 identity, unique
    assert len(a["area"]) == n and min(a["area"]) > 0
    nrm = np.asarray(a["normal"], float)
    assert nrm.shape == (n, 3) and np.allclose(np.linalg.norm(nrm, axis=1), 1.0, atol=1e-12)
    c, _ = D.coupling_of("agard445_6_R")
    assert np.array_equal(np.asarray(a["area"]), np.asarray(c.aeromesh.area, float))


# ------------------------------------------------------------------------------------------------ server
def _serve():
    httpd, jobs = srv.open_server(0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, jobs, httpd.server_address[1]


def test_open_server_on_a_free_port_answers_and_checks_host_and_origin():
    httpd, jobs, port = _serve()
    try:
        v = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/version", timeout=10).read())
        assert v["api_version"] == srv.API_VERSION == "m13"
        r = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/fullfem/agard445_6_R", timeout=60).read())
        assert r["available"] is False
        body = json.dumps({"source": {"spec": A0}}).encode()
        for origin, code in [("http://evil.example", 403), ("http://127.0.0.1:1", 403)]:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/api/fem/node", data=body, method="POST",
                                         headers={"X-AGARD-GUI": "1", "Origin": origin, "Content-Type": "application/json"})
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(req, timeout=10)
            assert e.value.code == code and json.loads(e.value.read())["error"] == "FORBIDDEN_ORIGIN"
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/validate/agard445_6_R", data=b"{}", method="POST",
                                     headers={"X-AGARD-GUI": "1", "Origin": f"http://127.0.0.1:{port}"})
        assert urllib.request.urlopen(req, timeout=120).status == 200           # same origin accepted
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/version", headers={"Host": f"example.com:{port}"})
        with pytest.raises(urllib.error.HTTPError) as e:                          # DNS rebinding guard (unchanged)
            urllib.request.urlopen(req, timeout=10)
        assert e.value.code == 403
    finally:
        httpd.shutdown()
        srv.close_server(httpd, jobs)


def test_close_server_cancels_running_jobs_and_keeps_their_records():
    calls = []

    class Jobs:
        def list(self):
            return [{"id": "j1", "state": "running"}, {"id": "j2", "state": "completed"}]

        def cancel(self, i):
            calls.append(("cancel", i))

        def wait(self, i, t):
            calls.append(("wait", i))

    class Httpd:
        closed = False

        def server_close(self):
            Httpd.closed = True

    assert srv.close_server(Httpd(), Jobs()) == ["j1"]
    assert calls == [("cancel", "j1"), ("wait", "j1")] and Httpd.closed


# ------------------------------------------------------------------------------------------------ desktop prototype
def test_desktop_window_owns_the_server_lifecycle(tmp_path):
    probe = tmp_path / "probe.json"
    stub = [sys.executable, "-c",
            "import sys, json, urllib.request; v = json.loads(urllib.request.urlopen(sys.argv[1] + 'api/version', timeout=20).read()); "
            "h = urllib.request.urlopen(sys.argv[1], timeout=20).read().decode(); "
            "open(sys.argv[2], 'w').write(json.dumps({'v': v['api_version'], 'page': '<title>Quiver' in h, 'url': sys.argv[1]}))",
            "{url}", str(probe)]
    msgs = []
    assert DT.run(0, window_argv=stub, log=msgs.append) == 0
    got = json.loads(probe.read_text())
    assert got["v"] == srv.API_VERSION and got["page"]
    port = int(got["url"].rstrip("/").rsplit(":", 1)[1])
    with socket.socket() as s, pytest.raises(OSError):                 # window closed -> no server left behind
        s.settimeout(3)
        s.connect(("127.0.0.1", port))
    assert any("server stopped" in m for m in msgs)


def test_desktop_engine_arguments(tmp_path):
    ff = DT.engine_argv("firefox", Path("firefox.exe"), "http://127.0.0.1:1/", tmp_path / "ff")
    assert "-wait-for-browser" in ff and "-no-remote" in ff and ff[-1] == "http://127.0.0.1:1/"
    assert "legacyUserProfileCustomizations" in (tmp_path / "ff" / "user.js").read_text()
    assert "#nav-bar" in (tmp_path / "ff" / "chrome" / "userChrome.css").read_text()
    ch = DT.engine_argv("edge", Path("msedge.exe"), "http://127.0.0.1:1/", tmp_path / "ch")
    assert "--app=http://127.0.0.1:1/" in ch and f"--user-data-dir={tmp_path / 'ch'}" in ch
    assert DT.DEFAULT_PORT != 8765                                      # browser launch and desktop window can coexist
    assert (ROOT / "launch_desktop.cmd").read_bytes().count(b"\r\n") >= 5


# ------------------------------------------------------------------------------------------------ page structure
def test_every_element_id_used_by_the_scripts_exists_and_icons_resolve():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    ids = set(re.findall(r'\bid="([^"]+)"', html))
    dynamic = {"btn-cancel", "btn-exec", "btn-open-fe", "btn-plan", "btn-validate", "timeout", "p-ex-ack", "p-ex-auth",
               "p-ex-start", "p-job-cancel", "p-job-open", "p-sel-copy", "p-sel-iface",
                   "ex-copy", "ex-msg", "ex-open"}       # created by the scripts (M11: example dialog)
    for js in ("app.js", "prep.js", "ui.js"):
        src = (WEB / "js" / js).read_text(encoding="utf-8")
        used = set(re.findall(r'\$\("#([A-Za-z0-9_-]+)', src)) | set(re.findall(r'getElementById\("([A-Za-z0-9_-]+)"\)', src))
        missing = used - ids - dynamic
        assert not missing, f"{js}: ids not in index.html: {sorted(missing)}"
    symbols = set(re.findall(r'<symbol id="(i-[a-z]+)"', html))
    refs = set(re.findall(r'href="#(i-[a-z]+)"', html))
    for js in ("app.js", "prep.js", "ui.js"):
        refs |= {"i-" + n for n in re.findall(r'icon\("([a-z]+)"', (WEB / "js" / js).read_text(encoding="utf-8"))}
        refs |= {"i-" + n for n in re.findall(r'icon\(S\.playing \? "([a-z]+)" : "([a-z]+)"\)', (WEB / "js" / js).read_text(encoding="utf-8")) for n in n}
    assert refs and refs <= symbols, sorted(refs - symbols)
    assert not re.search(r'(src|href)="(https?:)?//', html)          # no external assets (licensing, offline use)
    for f in [WEB / "app.css"] + sorted((WEB / "js").glob("*.js")):
        assert not re.search(r'url\((["\']?)https?:', f.read_text(encoding="utf-8")), f.name


def test_shortcuts_are_documented_and_never_taken_from_form_fields():
    ui = (WEB / "js" / "ui.js").read_text(encoding="utf-8")
    keys = re.findall(r'\["([^"]+)", "[^"]+", "(?:fit|iso|top|front|side|play|clear|hide|unhide|layers|save|help)"\]', ui)
    assert set(keys) == {"F", "1", "2", "3", "4", "Space", "Esc", "H", "Shift+H", "L", "Ctrl+S", "?"}
    guide = (ROOT / "docs" / "gui" / "user_guide.md").read_text(encoding="utf-8")
    sec = guide[guide.index("## 10."):]
    for k in keys:
        assert f"`{k}`" in sec, k
    assert 'if (typing(e.target) && k !== "Ctrl+S") return;' in ui and '"TEXTAREA"' in ui and '"SELECT"' in ui
