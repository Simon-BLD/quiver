"""M10.4 workspace separation (tools/gui/workspace.py): the GUI writes only to the workspace, never to the application tree.

Development mode (WORKSPACE = repository) is covered by every other GUI test, unchanged. Here a SEPARATE workspace is
used, as in a packaged build, at a path with spaces, an ampersand and non-ASCII characters. It runs in a subprocess,
because the workspace is fixed when the GUI modules are imported. Flow: create the workspace (links to the application
tree, bundled example projects copied once); open and re-save a saved M10.2 project (compatibility); plan and run it
with the deterministic MOCK worker (tests/unit/gui_mock_worker.py: no DLM, GAF or p-k); the result registers and is
listed; the HTTP server serves it; the application tree is unchanged. No numerical computation.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from gui import workspace as WS  # noqa: E402

FIX_ID = "agard445_6_a0_s8r_r8_gui_2"
TEMPLATE = ROOT / "results/m9_5/agard445_6/agard445_6_A__sweep_tp3_M0p499.flutter.npz"
A0_DECK = ROOT / "fem/calculix/reference_plate_model/agard4456_w3_A0_S8R_r8.inp"
A0_FRD = ROOT / "fem/visualization/AGARD4456_W3_ModelA0_S8R_80x80_modes.frd"     # Git-excluded FE output

SCENARIO = r'''
import hashlib, json, sys, urllib.request, threading
from pathlib import Path
ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT / "tools"))
from gui import workspace as WS
rep = WS.ensure()
from gui import data as D, prep as PREP, execution as EX, jobs as J, server as srv
FIX_ID, WORKER, TEMPLATE = sys.argv[2], sys.argv[3], sys.argv[4]
out = {"workspace": str(D.WORKSPACE), "root": str(D.ROOT), "ensure": rep, "separate": WS.separate()}
rel = f"cases/gui_projects/{FIX_ID}/{FIX_ID}.project.json"
out["project_file"] = str(D.path_of(rel))
recipe = PREP.open_project(rel)["recipe"]
saved = PREP.save(recipe, confirm_overwrite=True)   # re-save the workspace copy (user confirmed)
out["saved_path"] = saved["path"]; out["case_status"] = saved["status"]["case_status"]
jm = J.JobManager()
jm.project_argv_for = lambda rf, o: [sys.executable, WORKER, "success", str(rf), str(o), TEMPLATE]
ep = EX.execution_plan(saved["path"], 60)
j = EX.start(jm, saved["path"], ep["plan_hash"], 60, authorize_compute=True, acknowledge_unverified=True)
j = jm.wait(j["id"], 90)
out["job"] = {k: j.get(k) for k in ("state", "registered", "out_dir", "run", "run_file")}
out["out_dir_abs"] = str(D.path_of(j["out_dir"]))
cat = D.catalog()
out["listed"] = any(p["id"] == j["run"] and p["family"] == "gui_project" for p in cat["projects"])
httpd, jobs = srv.open_server(0); threading.Thread(target=httpd.serve_forever, daemon=True).start()
u = f"http://127.0.0.1:{httpd.server_address[1]}/"
out["http_catalog_lists"] = j["run"] in urllib.request.urlopen(u + "api/catalog", timeout=30).read().decode()
out["http_page"] = b"<title>Quiver" in urllib.request.urlopen(u, timeout=30).read()
httpd.shutdown(); srv.close_server(httpd, jobs)
print("RESULT " + json.dumps(out, default=str))
'''


def _tree(p: Path) -> dict:
    return {f.relative_to(p).as_posix(): f.stat().st_size for f in p.rglob("*") if f.is_file()} if p.is_dir() else {}


def test_path_rule_and_inverse_in_development_mode():
    assert WS.WORKSPACE == WS.ROOT and not WS.separate()                     # development: one tree, as before
    assert WS.is_writable_rel("work/gui/jobs/x") and WS.is_writable_rel("cases/gui_projects/p/p.project.json")
    assert not WS.is_writable_rel("cases/agard445_6/x.json") and not WS.is_writable_rel("workshop/x")
    assert WS.path_of("results/m9_5") == ROOT / "results/m9_5"
    assert WS.rel_of(ROOT / "cases" / "gui_projects") == "cases/gui_projects"


def test_ensure_never_replaces_a_real_folder(tmp_path):
    root = tmp_path / "app"
    (root / "fem").mkdir(parents=True)
    (root / "cases" / "gui_projects" / "ex").mkdir(parents=True)
    (root / "cases" / "gui_projects" / "ex" / "ex.project.json").write_text("{}", encoding="utf-8")
    ws = tmp_path / "ws"
    (ws / "fem").mkdir(parents=True)                                        # a real folder where a link would go
    (ws / "fem" / "mine.txt").write_text("user data", encoding="utf-8")
    rep = WS.ensure(ws, root)
    assert rep["conflicts"] == ["fem"] and (ws / "fem" / "mine.txt").read_text(encoding="utf-8") == "user data"
    assert rep["examples_copied"] == ["ex"]
    (ws / "cases" / "gui_projects" / "ex" / "ex.project.json").write_text('{"edited": 1}', encoding="utf-8")
    rep2 = WS.ensure(ws, root)                                               # a second start never overwrites
    assert rep2["examples_copied"] == [] and "edited" in (ws / "cases/gui_projects/ex/ex.project.json").read_text("utf-8")


def test_links_are_repointed_after_the_application_moved(tmp_path):
    a1, a2, ws = tmp_path / "app1", tmp_path / "app2", tmp_path / "ws"
    for a in (a1, a2):
        (a / "results").mkdir(parents=True)
        (a / "results" / "which.txt").write_text(a.name, encoding="utf-8")
    WS.ensure(ws, a1)
    assert (ws / "results" / "which.txt").read_text(encoding="utf-8") == "app1"
    rep = WS.ensure(ws, a2)
    assert rep["relinked"] == ["results"] and (ws / "results" / "which.txt").read_text(encoding="utf-8") == "app2"
    assert (a1 / "results" / "which.txt").is_file()                          # the old target is untouched


@pytest.mark.skipif(not (A0_DECK.is_file() and A0_FRD.is_file() and TEMPLATE.is_file()
                         and (ROOT / f"cases/gui_projects/{FIX_ID}/{FIX_ID}.project.json").is_file()),
                    reason="fixture project, A0 deck, A0 .frd (Git-excluded; the re-save rebuilds the interface field "
                           "from it) or M9.5 template result not present")
def test_separate_workspace_end_to_end_writes_nothing_into_the_application_tree(tmp_path):
    ws = tmp_path / "Quiver ws & Tést ü"                                     # spaces, ampersand, non-ASCII
    before = {d: _tree(ROOT / d) for d in ("cases/gui_projects", "work/gui_runs", "work/gui/jobs")}
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
    env.update({WS.ENV: str(ws), "PYTHONIOENCODING": "utf-8"})
    r = subprocess.run([sys.executable, "-c", SCENARIO, str(ROOT), FIX_ID, str(ROOT / "tests/unit/gui_mock_worker.py"),
                        str(TEMPLATE)], cwd=str(tmp_path), env=env, capture_output=True, text=True, encoding="utf-8",
                       timeout=600)
    line = next((x for x in r.stdout.splitlines() if x.startswith("RESULT ")), None)
    assert line, r.stdout[-2000:] + r.stderr[-4000:]
    out = json.loads(line[7:])
    assert out["separate"] and Path(out["workspace"]) == ws and out["ensure"]["mode"] == "separate"
    assert FIX_ID in out["ensure"]["examples_copied"] and "fem" in out["ensure"]["linked"]
    assert Path(out["project_file"]).is_relative_to(ws)                    # opened from the workspace copy
    assert out["case_status"] == "valid_unsupported"
    assert out["job"]["state"] == "completed" and out["job"]["registered"], out
    assert Path(out["out_dir_abs"]).is_relative_to(ws) and (Path(out["out_dir_abs"]) / "registered.json").is_file()
    assert out["listed"] and out["http_catalog_lists"] and out["http_page"]
    after = {d: _tree(ROOT / d) for d in before}
    assert after == before                                                  # nothing written into the application tree


def test_a_second_desktop_window_for_the_same_workspace_is_refused(tmp_path):
    from gui import desktop as DT
    first = DT.InstanceLock(tmp_path / "desktop.lock")
    assert first.acquire()
    logs = []
    try:
        mp = pytest.MonkeyPatch()
        mp.setattr(DT, "LOCK_FILE", tmp_path / "desktop.lock")
        rc = DT.run(0, window_argv=[sys.executable, "-c", "pass"], log=logs.append)
        mp.undo()
    finally:
        first.release()
    assert rc == DT.ALREADY_RUNNING and any("already running" in x for x in logs)
    second = DT.InstanceLock(tmp_path / "desktop.lock")
    assert second.acquire()                                             # released: a later start works again
    second.release()


def test_the_lock_of_a_crashed_process_does_not_block_a_restart(tmp_path):
    from gui import desktop as DT
    lock = tmp_path / "desktop.lock"
    code = ("import sys; sys.path.insert(0, sys.argv[2]); from gui import desktop as DT; "
            "l = DT.InstanceLock(sys.argv[1]); assert l.acquire(); import os; os._exit(9)")   # dies holding the lock
    r = subprocess.run([sys.executable, "-c", code, str(lock), str(ROOT / "tools")], timeout=120)
    assert r.returncode == 9 and lock.exists()
    again = DT.InstanceLock(lock)
    assert again.acquire()
    again.release()


def test_browser_paths_cannot_escape_in_a_separate_workspace(tmp_path, monkeypatch):
    """B2 (M10.4): with a separate workspace the containment of browser-supplied paths still holds, including through the
    writable prefixes and through a directory link a user may create in the workspace."""
    from gui import fem as FEM
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.inp").write_text("*NODE", encoding="utf-8")
    monkeypatch.setattr(WS, "WORKSPACE", ws)
    WS.ensure(ws, ROOT)
    WS._make_link(outside, ws / "work" / "escape")                           # a link the user planted
    for bad in ("work/../../outside/secret.inp", "cases/gui_projects/../../../outside/secret.inp",
                "work/escape/secret.inp", "../outside/secret.inp", str(outside / "secret.inp"),
                'work\\..\\..\\outside\\secret.inp', 'WORK/../../outside/secret.inp',
                'work/ESCAPE/secret.inp', 'C:secret.inp', '\\\\localhost\\c$\\secret.inp'):
        with pytest.raises(FEM.FemError) as e:
            FEM.check_project_path(bad, (".inp",))
        assert e.value.code in ("BAD_PATH", "FILE_MISSING"), bad
    ok = ws / "work" / "gui" / "drafts" / "d" / "m.inp"                       # a real workspace file is accepted
    ok.parent.mkdir(parents=True)
    ok.write_text("*NODE", encoding="utf-8")
    assert FEM.check_project_path("work/gui/drafts/d/m.inp", (".inp",)) == ok.resolve()
    # the default data stream '::$DATA' of an allowed file resolves to that same file (no escape, nothing else read)
    assert FEM.check_project_path("work/gui/drafts/d/m.inp::$DATA", (".inp",)) == ok.resolve()
    with pytest.raises(FEM.FemError) as e:                                    # NUL injection on a REAL file
        FEM.check_project_path("work/gui/drafts/d/m.inp" + chr(0) + ".inp", (".inp",))
    assert e.value.code == "BAD_PATH"
    deck = "fem/calculix/reference_plate_model/agard4456_w3_A0_S8R_r8.inp"    # an application file through the rule
    if (ROOT / deck).is_file():
        assert FEM.check_project_path(deck, (".inp",)) == (ROOT / deck).resolve()


def test_engine_that_hands_its_window_away_never_leaves_a_hidden_server(monkeypatch):
    """Review A F2 (M10.4): an app-window engine that returns at once (window handed to another instance) must not keep
    a hidden server when nobody can press Ctrl+C (windowed packaged build): the server stops, exit ENGINE_LOST."""
    import socket
    from gui import desktop as DT
    monkeypatch.setattr(DT, "find_engine", lambda prefer: ("edge", sys.executable))
    monkeypatch.setattr(DT, "engine_argv", lambda name, exe, url, profile: [sys.executable, "-c", "pass"])
    monkeypatch.setattr(sys, "stdin", None)                     # no console, as in the windowed build
    lines = []
    port_seen = []

    def log(m):
        lines.append(m)
        if " on http://127.0.0.1:" in m:
            port_seen.append(int(m.split("127.0.0.1:")[1].split("/")[0]))
    code = DT._run_unlocked(0, "edge", None, log, None, False)
    assert code == DT.ENGINE_LOST == 5
    assert any("there is no console: server stopped" in m for m in lines) and any("server stopped" in m for m in lines)
    with socket.socket() as s:
        assert s.connect_ex(("127.0.0.1", port_seen[0])) != 0          # the port is free again


def test_tampered_or_escaping_registration_is_not_listed(tmp_path, monkeypatch):
    """Review B F1/F2 (M10.4): a registered GUI run is listed only while its staged inputs keep the SHA-256 recorded at
    registration and its run file is a bare name in its own folder."""
    import hashlib
    from gui import data as D
    runs = tmp_path / "gui_runs"
    monkeypatch.setattr(D, "GUI_RUNS_DIR", runs)

    def make(name, run_file="p.run.json", body=b'{"id": "r1"}'):
        d = runs / name
        d.mkdir(parents=True)
        (d / "p.run.json").write_bytes(body)
        reg = {"schema": D.REGISTRATION_SCHEMA, "run_id": "r1", "run_file": run_file,
               "staged_files": {"p.run.json": hashlib.sha256(body).hexdigest()}}
        (d / "registered.json").write_text(json.dumps(reg), encoding="utf-8")
        return d

    d = make("ok")
    assert list(D.gui_run_registrations()) == ["r1"]
    (d / "p.run.json").write_bytes(b'{"id": "r1", "sweeps": "edited"}')          # staged run changed afterwards
    assert D.gui_run_registrations() == {}
    for i, bad in enumerate(("../p.run.json", "sub/p.run.json", str(tmp_path / "p.run.json"), ".."), 1):
        make(f"esc{i}", run_file=bad)
    assert D.gui_run_registrations() == {}
