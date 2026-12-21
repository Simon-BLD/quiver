"""M13.2 (OI-71): display settings in the workspace, independent of the port; start of the local server; instance isolation."""
from __future__ import annotations

import http.client
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "viewer"))

from gui import desktop as DT  # noqa: E402
from gui import server as srv  # noqa: E402
from gui import settings as ST  # noqa: E402
from gui import workspace as WS  # noqa: E402
from marionette import Firefox, find_firefox  # noqa: E402


# ------------------------------------------------------------------------------------------------ the file
def test_round_trip_is_atomic_and_keeps_the_previous_state(tmp_path):
    p = tmp_path / "work" / "gui" / "settings.json"
    s = ST.SettingsStore(p)
    assert s.status == "new" and not p.exists()                       # a start alone writes nothing
    assert s.update({"set": {"aw.theme": "light"}})["saved"]
    s.update({"set": {"aw.w--right": "333"}, "remove": ["aw.theme"]})
    assert ST.SettingsStore(p).page()["values"] == {"aw.w--right": "333"}
    assert json.loads((tmp_path / "work/gui/settings.json.bak").read_text("utf-8"))["values"] == {"aw.theme": "light"}
    assert sorted(x.name for x in p.parent.iterdir()) == ["settings.json", "settings.json.bak"]     # no temporary file left
    rev = s.doc["revision"]
    s.update({"set": {"aw.w--right": "333"}})
    assert s.doc["revision"] == rev                                    # unchanged value: no write


@pytest.mark.parametrize("damage", [b"", b"{\"schema\": \"quiver-gui-set", b"\xff\xfe\x00", b"[]", b"[" * 100000,
                                    b'{"schema": "quiver-gui-settings/1", "revision": 1, "values": {"aw.theme": 5}}'])
def test_damaged_file_is_kept_and_the_previous_state_is_used(tmp_path, damage):
    p = tmp_path / "settings.json"
    s = ST.SettingsStore(p)
    s.update({"set": {"aw.theme": "light"}})
    s.update({"set": {"aw.damp": "zeta"}})
    p.write_bytes(damage)
    t = ST.SettingsStore(p)
    assert t.status == "recovered" and t.page()["values"] == {"aw.theme": "light"} and "damaged" in t.message
    assert [x.read_bytes() for x in tmp_path.glob("settings.corrupt-*.json")] == [damage]
    t.update({"set": {"aw.damp": "g"}})
    assert ST.SettingsStore(p).page()["values"] == {"aw.theme": "light", "aw.damp": "g"}


def test_damaged_without_a_previous_state_gives_defaults_and_a_message(tmp_path):
    p = tmp_path / "settings.json"
    p.write_text("x", encoding="utf-8")
    s = ST.SettingsStore(p)
    assert s.status == "reset" and s.page()["values"] == {} and s.writable and "defaults" in s.message


def test_another_format_is_neither_read_nor_overwritten(tmp_path):
    p = tmp_path / "settings.json"
    doc = '{"schema": "quiver-gui-settings/2", "values": {"aw.theme": "light"}}'
    p.write_text(doc, encoding="utf-8")
    s = ST.SettingsStore(p)
    assert s.status == "other_schema" and s.page()["values"] == {}
    assert s.update({"set": {"aw.theme": "dark"}})["saved"] is False and s.page()["values"] == {"aw.theme": "dark"}
    assert p.read_text(encoding="utf-8") == doc and [x.name for x in tmp_path.iterdir()] == ["settings.json"]


def test_take_over_fills_gaps_and_records_conflicts(tmp_path):
    s = ST.SettingsStore(tmp_path / "settings.json")
    s.update({"set": {"aw.theme": "dark", "aw.damp": "g"}})
    r = s.update({"legacy": {"aw.theme": "light", "aw.damp": "g", "aw.w--right": "345"}})
    assert r["adopted"] == ["aw.w--right"] and r["conflicts"] == ["aw.theme"]
    d = json.loads((tmp_path / "settings.json").read_text("utf-8"))
    assert d["values"] == {"aw.theme": "dark", "aw.damp": "g", "aw.w--right": "345"}
    assert d["legacy_conflicts"] == {"aw.theme": "light"} and d["taken_over"]["origin"] == "http://127.0.0.1:8766"


@pytest.mark.parametrize("body", [{"set": {"x": "1"}}, {"set": {"aw.a": 1}}, {"set": ["aw.a"]}, {"remove": "aw.a"}, {"set": {"aw.a/../b": "1"}},
                                  {"set": {"aw.a": "x" * 65537}}, {"legacy": {"other.key": "1"}}])
def test_refused_bodies_change_nothing(tmp_path, body):
    s = ST.SettingsStore(tmp_path / "settings.json")
    s.update({"set": {"aw.theme": "dark"}})
    before = (tmp_path / "settings.json").read_bytes()
    with pytest.raises(ST.SettingsError):
        s.update(body)
    assert (tmp_path / "settings.json").read_bytes() == before


def test_failed_write_is_reported_and_the_old_file_survives(tmp_path, monkeypatch):
    s = ST.SettingsStore(tmp_path / "settings.json")
    s.update({"set": {"aw.theme": "dark"}})
    before = (tmp_path / "settings.json").read_bytes()
    monkeypatch.setattr(ST.os, "replace", lambda *a: (_ for _ in ()).throw(OSError(28, "No space left on device")))
    with pytest.raises(ST.SettingsNotSaved):
        s.update({"set": {"aw.theme": "light"}})
    assert (tmp_path / "settings.json").read_bytes() == before and s.page()["values"] == {"aw.theme": "dark"}
    assert not list(tmp_path.glob("*.tmp"))


# ------------------------------------------------------------------------------------------------ the server
@pytest.fixture()
def serve():
    open_ = []

    def start(store=None, port=0):
        httpd, jobs = srv.open_server(port, settings=store)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        open_.append((httpd, jobs))
        return httpd.server_address[1]
    yield start
    for httpd, jobs in open_:
        httpd.shutdown()
        srv.close_server(httpd, jobs)


def req(port, method, path, body=None, **headers):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request(method, path, body=None if body is None else json.dumps(body), headers={k.replace("_", "-"): v for k, v in headers.items()})
    r = c.getresponse()
    return r.status, r.read(), r.headers


def test_page_carries_version_and_settings_as_inert_json(tmp_path, serve):
    s = ST.SettingsStore(tmp_path / "settings.json")
    evil = "</script><script>alert(1)</script>&"
    s.update({"set": {"aw.cmap.presets": evil}})
    _st, html, h = req(serve(s), "GET", "/")
    raw = html.split(b'<script id="quiver-boot" type="application/json">')[1].split(b"</script>")[0]
    assert json.loads(raw)["settings"]["values"] == {"aw.cmap.presets": evil} and b"<" not in raw
    assert json.loads(raw)["api_version"] == srv.API_VERSION and h["X-Frame-Options"] == "DENY"


def test_settings_route_exists_only_with_a_store_and_obeys_the_post_rules(tmp_path, serve):
    s = ST.SettingsStore(tmp_path / "settings.json")
    a, b = serve(s), serve(None)
    body, ok = {"set": {"aw.theme": "light"}}, {"X_AGARD_GUI": "1"}
    assert req(b, "POST", "/api/settings", body, **ok)[0] == 404                         # browser launch: no settings file
    assert req(a, "POST", "/api/settings", body)[0] == 403                                # no GUI header
    assert req(a, "POST", "/api/settings", body, Origin=f"http://127.0.0.1:{b}", **ok)[0] == 403         # page of another instance
    assert req(a, "POST", "/api/settings", body, Sec_Fetch_Site="same-site", **ok)[0] == 403
    assert req(a, "GET", "/api/settings")[0] == 404 and s.page()["values"] == {}
    assert req(a, "POST", "/api/settings", {"set": {"bad": "1"}}, **ok)[0] == 400
    assert req(a, "POST", "/api/settings", body, Origin=f"http://127.0.0.1:{a}", Sec_Fetch_Site="same-origin", **ok)[0] == 200
    assert s.page()["values"] == {"aw.theme": "light"}


def test_api_reads_from_another_local_page_are_refused(serve):
    p = serve()
    for site, st in (("same-site", 403), ("cross-site", 403), ("same-origin", 200), ("none", 200)):
        assert req(p, "GET", "/api/version", Sec_Fetch_Site=site)[0] == st, site
    assert req(p, "GET", "/api/version")[0] == 200                                        # not a browser
    assert req(p, "GET", "/api/version", Host=f"evil.example:{p}")[0] == 403


def _listener(reply: bytes | None):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen()
    hits = []

    def run():
        while True:
            try:
                c, _ = s.accept()
            except OSError:
                return
            hits.append(c.recv(4096))
            if reply is not None:
                c.sendall(reply)
            c.close()
    threading.Thread(target=run, daemon=True).start()
    return s, s.getsockname()[1], hits


def test_the_launcher_accepts_only_its_own_server(serve):
    DT.wait_ready(serve(), 10)
    js = json.dumps({"app": "aeroelastic-workbench", "product": "Quiver", "instance": "0" * 32}).encode()
    for reply in (b"HTTP/1.0 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (len(js), js), b"HTTP/1.0 200 OK\r\n\r\nhello", b"", b"HTTP/1.0 200 OK\r\n\r\n[]"):
        s, port, hits = _listener(reply)
        with pytest.raises(DT.ServerNotReady):
            DT.wait_ready(port, 0.6)
        assert hits
        s.close()


def test_occupied_port_start_uses_the_same_settings_and_never_calls_the_other_program(tmp_path, monkeypatch):
    monkeypatch.setattr(DT, "SETTINGS_FILE", tmp_path / "settings.json")
    ST.SettingsStore(tmp_path / "settings.json").update({"set": {"aw.theme": "light"}})
    s, port, hits = _listener(b"HTTP/1.0 200 OK\r\n\r\nother")
    logs = []
    httpd, jobs, url, _th = DT._start_server(port, logs.append)
    try:
        assert url != f"http://127.0.0.1:{port}/" and any("free port" in x for x in logs)
        html = req(httpd.server_address[1], "GET", "/")[1]
        assert b'"aw.theme": "light"' in html and hits == []
    finally:
        httpd.shutdown()
        srv.close_server(httpd, jobs)
        s.close()


def test_a_server_that_does_not_identify_itself_stops_the_start(tmp_path, monkeypatch):
    monkeypatch.setattr(DT, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(DT, "LOCK_FILE", tmp_path / "desktop.lock")
    seen, real = [], srv.open_server

    def opened(*a, **k):
        r = real(*a, **k)
        seen.append(r[0].server_address[1])
        return r
    monkeypatch.setattr(srv, "open_server", opened)
    monkeypatch.setattr(DT, "wait_ready", lambda p: (_ for _ in ()).throw(DT.ServerNotReady("x")))
    logs = []
    assert DT.run(0, window_argv=[sys.executable, "-c", "raise SystemExit('a window was opened')"], log=logs.append) == 2
    assert any("could not start" in x for x in logs)
    with socket.socket() as s:
        assert s.connect_ex(("127.0.0.1", seen[0])) != 0                                  # nothing keeps listening
    lock = DT.InstanceLock(tmp_path / "desktop.lock")
    assert lock.acquire()                                                                # and the workspace is free again
    lock.release()


def test_lock_file_of_a_dead_process_does_not_block(tmp_path):
    (tmp_path / "desktop.lock").write_text("999999\n", encoding="utf-8")
    lock = DT.InstanceLock(tmp_path / "desktop.lock")
    assert lock.acquire()
    other = DT.InstanceLock(tmp_path / "desktop.lock")
    assert not other.acquire()
    lock.release()


def test_workspace_of_another_layout_is_refused_unchanged(tmp_path):
    app, ws = tmp_path / "app", tmp_path / "ws"
    (app / "fem").mkdir(parents=True)
    ws.mkdir()
    m = ws / WS.MARKER
    m.write_text('{"schema": "quiver-workspace/2"}', encoding="utf-8")
    with pytest.raises(WS.WorkspaceError):
        WS.ensure(ws, app)
    assert [p.name for p in ws.iterdir()] == [WS.MARKER] and "workspace/2" in m.read_text("utf-8")
    m.write_text("damaged", encoding="utf-8")                                             # holds no user data: rewritten
    WS.ensure(ws, app)
    assert json.loads(m.read_text("utf-8"))["schema"] == WS.SCHEMA


# ------------------------------------------------------------------------------------------------ the page
def _wait(ff, js, t=90):
    t0 = time.time()
    while not ff.script(js):
        assert time.time() - t0 < t, js
        time.sleep(0.1)


READY = "return !!(window.__gui && window.__gui.S.res && GUI.settings.idle())"


@pytest.mark.skipif(find_firefox() is None, reason="Firefox not installed")
def test_settings_survive_a_changed_port_and_old_storage_is_taken_over_once(tmp_path, serve, monkeypatch):
    p = tmp_path / "settings.json"
    s1 = ST.SettingsStore(p)
    a = serve(s1)
    with Firefox() as ff:
        ff.navigate(f"http://127.0.0.1:{a}/")
        _wait(ff, READY)
        assert not p.exists()                                                             # defaults are not choices
        ff.script("document.getElementById('btn-theme').click(); GUI.cmap.savePreset('mine', GUI.cmap.defaultState('signed'));"
                  "document.querySelector('#ws-results [data-lvl=\"error\"]').click()")
        _wait(ff, READY)
        theme = ff.script("return document.documentElement.dataset.theme")
        assert ff.script("return localStorage.length") == 0
        b = serve(ST.SettingsStore(p))                                                    # a new start on another port
        assert a != b
        ff.navigate(f"http://127.0.0.1:{b}/")
        _wait(ff, READY)
        got = ff.script("return [document.documentElement.dataset.theme, 'mine' in GUI.cmap.presets(), document.querySelector('#console').dataset.filter, window.__guiErrors]")
        assert got == [theme, True, "error", []]
        # browser launch on a third port: its own storage, not the file
        c = serve(None)
        ff.navigate(f"http://127.0.0.1:{c}/")
        _wait(ff, READY)
        assert ff.script("return ['mine' in GUI.cmap.presets(), GUI.settings.inFile]") == [False, False]
        # an earlier build's storage at its usual address (here: the address of server c)
        ff.script("localStorage.setItem('aw.theme', arguments[0]); localStorage.setItem('aw.w--right', '345'); localStorage.setItem('aw.prep.step', 'mesh');"
                  "localStorage.setItem('foreign', 'x')".replace("arguments[0]", json.dumps("light" if theme == "dark" else "dark")))
        monkeypatch.setattr(ST, "LEGACY_ORIGIN", f"http://127.0.0.1:{c}")
        srv_c, jobs_c = _restart_on(c, ST.SettingsStore(p), serve)
        ff.navigate(f"http://127.0.0.1:{c}/")
        _wait(ff, READY)
        d = json.loads(p.read_text("utf-8"))
        assert d["values"]["aw.theme"] == theme and d["values"]["aw.w--right"] == "345" and d["values"]["aw.prep.step"] == "mesh"
        assert "foreign" not in d["values"] and list(d["legacy_conflicts"]) == ["aw.theme"]
        assert ff.script("return document.getElementById('console').textContent").count("taken over") == 1
        ff.script("GUI.settings.remove('aw.w--right')")
        _wait(ff, READY)
        ff.navigate(f"http://127.0.0.1:{c}/")
        _wait(ff, READY)
        assert "aw.w--right" not in json.loads(p.read_text("utf-8"))["values"]            # taken over once, never again
        assert ff.script("return window.__guiErrors") == []
        srv_c.shutdown()
        srv.close_server(srv_c, jobs_c)


def _restart_on(port, store, serve):
    cell = next(f for f in serve.__closure__ if isinstance(f.cell_contents, list)).cell_contents
    i = next(i for i, (h, _j) in enumerate(cell) if h.server_address[1] == port)
    httpd, jobs = cell.pop(i)
    httpd.shutdown()
    srv.close_server(httpd, jobs)
    httpd, jobs = srv.open_server(port, settings=store)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, jobs


@pytest.mark.desktop_paths
def test_development_settings_path_is_git_ignored():
    assert DT.SETTINGS_FILE == WS.WORKSPACE / "work" / "gui" / "settings.json" and os.path.isabs(DT.SETTINGS_FILE)
