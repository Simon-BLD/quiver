"""M10.2 controlled execution of a saved GUI project (tools/gui/execution.py, jobs.py, server.py).

Level A (fast): plan of the saved regression fixture project agard445_6_a0_s8r_r8_gui_2, the three separate conditions
(acknowledgement, admissibility, compute authorisation bound to the plan hash), budget and stale-authorisation refusals,
artefact integrity, incompatible cache entry, server identity / exclusive port.
Level B (integration, deterministic MOCK workers - tests/unit/gui_mock_worker.py; no DLM, GAF or p-k computation):
success + atomic registration + catalogue class, failure, timeout, cancellation with process-tree termination, double
start, partial output, provenance mismatch, log-size limit, staging depth, restart recovery with the PID-reuse guard.
Level C (numerical smoke test FROM CACHE, no DLM matrix built): a GUI project on the R planform with A0 modes 1-6 runs
through the real M9.5 driver and reproduces the stored M9.5 A result bitwise.

The sandbox project, store and run folders are under work/ (Git-ignored) at the depth of cases/gui_projects/<id>/ and are
removed afterwards. The sandbox store is EMPTY, so the copied fixture always plans one missing matrix set; every job that
could be started with such a plan uses a mock worker (the real driver is never started on a plan with missing matrices).
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))

from aerocase import aeromatrix as am  # noqa: E402
from aerocase import flutterio, meshio  # noqa: E402
from gui import data as D  # noqa: E402
from gui import execution as EX  # noqa: E402
from gui import fem as FEM  # noqa: E402
from gui import jobs as J  # noqa: E402
from gui import prep as PREP  # noqa: E402

FIX_ID = "agard445_6_a0_s8r_r8_gui_2"
FIX = f"cases/gui_projects/{FIX_ID}/{FIX_ID}.project.json"
A0 = "cases/agard445_6/modal_import/A0.calculix.json"
WORKER = ROOT / "tests" / "unit" / "gui_mock_worker.py"
TEMPLATE = ROOT / "results/m9_5/agard445_6/agard445_6_A__sweep_tp3_M0p499.flutter.npz"
SANDBOX = {"projects": ROOT / "work" / "gui_test_projects", "store": ROOT / "work" / "gui_test_store",
           "runs": ROOT / "work" / "gui_test_runs", "jobs": ROOT / "work" / "gui_test_jobs"}

HAVE_A0 = any(s["path"] == A0 and s["deck_available"] and s["modes_available"] for s in FEM.import_specs())
need_fixture = pytest.mark.skipif(not (HAVE_A0 and (ROOT / FIX).is_file()), reason="fixture project or A0 FE files missing")
need_template = pytest.mark.skipif(not TEMPLATE.is_file(), reason="M9.5 results not present")


def _bounded():
    return J._bounded()


def _tree_sha(folder: Path) -> dict:
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(folder.iterdir()) if f.is_file()}


# ------------------------------------------------------------------------------------------------ Level A: fixture
@need_fixture
def test_fixture_project_reopens_identically_and_plans_as_recorded_manually():
    folder = ROOT / f"cases/gui_projects/{FIX_ID}"
    before = _tree_sha(folder)
    o = PREP.open_project(FIX)
    assert o["reproducibility"]["all_identical"], o["reproducibility"]
    ep = EX.execution_plan(FIX, 300)
    assert _tree_sha(folder) == before                                   # planning writes nothing into the project
    assert ep["admissible"] and ep["problems"] == [] and len(ep["plan_hash"]) == 64
    c = ep["confirmation"]
    assert c["case"]["case_status"] == "valid_unsupported"               # the user's manual M10.1 record
    assert c["verification"]["flutter_executable"]["status"] == "available_unverified"
    assert c["verification"]["validated"] is False and "NOT validated" in c["verification"]["statement"]
    assert {o["id"] for o in c["open_limitations"]} >= {"OI-57", "OI-58", "OI-59", "GUI-TIMEOUT"}
    recipe = json.loads((ROOT / FIX).read_text(encoding="utf-8"))["recipe"]
    if not c["missing_matrices"]:                                        # the user may meanwhile have authorised the run
        pytest.skip("the fixture's matrices are already in the store: no missing-matrix plan to check")
    # inputs of the estimate read independently: panel count from the saved mesh, k count from the saved recipe
    n_pan = meshio.read(folder / f"{FIX_ID}.aeromesh.npz")[0]["corners"].shape[0]
    n_k = len(recipe["aerodynamics"]["k_values"])
    assert (n_pan, n_k) == (8 * 16, 9) and c["missing_matrices"] == [0.5]
    est = am.estimate(n_pan, n_k)
    assert c["estimate"]["wall_s"] == pytest.approx(est["wall_s"]) and 5 < est["wall_s"] < 30
    assert c["needs_compute_authorization"] and not c["over_budget"]
    assert [e["store"] for e in c["new_cache_entries"]] == ["work/m9_5/aero_matrices"]
    assert ep["plan"]["compute"]["allowed"] is False                     # the saved run itself never computes


def test_plan_refuses_anything_but_a_saved_gui_project():
    for bad in ("cases/agard445_6/agard445_6_A.case.json", "../x.project.json", "cases/flutter_runs/agard445_6_A.run.json"):
        with pytest.raises(EX.ExecError) as e:
            EX.execution_plan(bad, 300)
        assert e.value.code == "NOT_A_SAVED_PROJECT"
    with pytest.raises(J.JobError) as e:                                 # the budget is a bounded wall-clock limit
        EX.execution_plan(FIX, float("nan"))
    assert e.value.code == "TIMEOUT_OUT_OF_RANGE"


# ------------------------------------------------------------------------------------------------ sandbox
@pytest.fixture(scope="module")
def sandbox():
    if not (HAVE_A0 and (ROOT / FIX).is_file()):
        pytest.skip("fixture project or A0 FE files missing")
    recipe = PREP.open_project(FIX)["recipe"]                           # absolute (repository-relative) structure path
    for d in SANDBOX.values():
        shutil.rmtree(d, ignore_errors=True)
    mp = pytest.MonkeyPatch()
    mp.setattr(PREP, "PROJECTS_DIR", SANDBOX["projects"])
    mp.setattr(PREP, "AERO_STORE", SANDBOX["store"])                     # EMPTY store: the plan always misses M 0.5
    mp.setattr(D, "GUI_RUNS_DIR", SANDBOX["runs"])
    try:
        r = PREP.save(recipe)
        assert r["status"]["case_status"] == "valid_unsupported"
        yield r["path"]
    finally:
        mp.undo()
        for d in SANDBOX.values():
            shutil.rmtree(d, ignore_errors=True)


def _jm(mode, runs=None):
    jm = J.JobManager(jobs_dir=SANDBOX["jobs"], runs_dir=runs or SANDBOX["runs"])
    jm.project_argv_for = lambda rf, out: [sys.executable, str(WORKER), mode, str(rf), str(out), str(TEMPLATE)]
    return jm


def _start(jm, rel, budget=60, **kw):
    ep = EX.execution_plan(rel, budget)
    kw = {"authorize_compute": True, "acknowledge_unverified": True, **kw}
    return ep, EX.start(jm, rel, ep["plan_hash"], budget, **kw)


# ------------------------------------------------------------------------------------------------ Level A: authorisation
def test_the_three_conditions_are_separate_and_bound_to_the_plan(sandbox):
    jm = _jm("hang")
    ep = EX.execution_plan(sandbox, 60)
    assert ep["confirmation"]["missing_matrices"] == [0.5] and ep["confirmation"]["needs_compute_authorization"]
    assert ep["confirmation"]["new_cache_entries"][0]["store"] == "work/gui_test_store"
    h = ep["plan_hash"]
    cases = [({"acknowledge_unverified": False, "authorize_compute": True}, h, 60, "UNVERIFIED_NOT_ACKNOWLEDGED"),
             ({"acknowledge_unverified": True, "authorize_compute": False}, h, 60, "COMPUTE_NOT_AUTHORIZED"),
             ({"acknowledge_unverified": True, "authorize_compute": True}, "0" * 64, 60, "STALE_AUTHORIZATION"),
             ({"acknowledge_unverified": True, "authorize_compute": True}, None, 60, "STALE_AUTHORIZATION"),
             ({"acknowledge_unverified": True, "authorize_compute": True}, h, 61, "STALE_AUTHORIZATION")]   # other budget
    for kw, hh, budget, code in cases:
        with pytest.raises(EX.ExecError) as e:
            EX.start(jm, sandbox, hh, budget, **kw)
        assert e.value.code == code
    # truthy non-booleans are not consent
    with pytest.raises(EX.ExecError) as e:
        EX.start(jm, sandbox, h, 60, authorize_compute=True, acknowledge_unverified="yes")
    assert e.value.code == "UNVERIFIED_NOT_ACKNOWLEDGED"
    assert jm.list() == [] and not SANDBOX["runs"].exists()             # nothing started, nothing staged
    # the plan hash depends on the budget and is reproducible
    assert EX.execution_plan(sandbox, 60)["plan_hash"] == h != EX.execution_plan(sandbox, 61)["plan_hash"]


def test_over_budget_is_refused_even_with_authorisation(sandbox, monkeypatch):
    monkeypatch.setattr(J, "MIN_TIMEOUT_S", 1.0)
    ep = EX.execution_plan(sandbox, 2)
    assert ep["confirmation"]["over_budget"]
    with pytest.raises(EX.ExecError) as e:
        EX.start(_jm("hang"), sandbox, ep["plan_hash"], 2, authorize_compute=True, acknowledge_unverified=True)
    assert e.value.code == "OVER_BUDGET"


def test_a_modified_project_file_is_not_admissible_and_invalidates_the_plan(sandbox):
    folder = (ROOT / sandbox).parent
    f = folder / f"{FIX_ID}.coupling.json"
    h0 = EX.execution_plan(sandbox, 60)["plan_hash"]
    orig = f.read_bytes()
    try:
        f.write_bytes(orig + b" ")
        ep = EX.execution_plan(sandbox, 60)
        assert not ep["admissible"] and ep["plan_hash"] is None
        assert [p["code"] for p in ep["problems"]] == ["ARTEFACT_CHANGED"]
        with pytest.raises(EX.ExecError) as e:
            EX.start(_jm("hang"), sandbox, h0, 60, authorize_compute=True, acknowledge_unverified=True)
        assert e.value.code == "NOT_ADMISSIBLE"
    finally:
        f.write_bytes(orig)
    assert EX.execution_plan(sandbox, 60)["plan_hash"] == h0


def test_an_incompatible_cache_entry_is_rejected_not_reused(sandbox):
    ep = EX.execution_plan(sandbox, 60)
    mid = ep["confirmation"]["new_cache_entries"][0]["identifier"]
    other = next(iter(sorted((ROOT / "work/m9_5/aero_matrices").glob("*.npz"))), None)
    if other is None:
        pytest.skip("no store entry available to plant")
    SANDBOX["store"].mkdir(parents=True, exist_ok=True)
    planted = SANDBOX["store"] / f"{mid}.npz"
    shutil.copyfile(other, planted)                                      # a real Q_ss file of OTHER inputs, under this name
    try:
        bad = EX.execution_plan(sandbox, 60)
        assert not bad["admissible"] and any(p["code"] == "AERO_MATRIX_PROVENANCE" for p in bad["problems"])
        with pytest.raises(EX.ExecError) as e:
            EX.start(_jm("hang"), sandbox, ep["plan_hash"], 60, authorize_compute=True, acknowledge_unverified=True)
        assert e.value.code == "NOT_ADMISSIBLE"
    finally:
        planted.unlink()


# ------------------------------------------------------------------------------------------------ Level B: mock workers
@need_template
def test_success_registers_atomically_and_appears_as_unvalidated_gui_project(sandbox):
    jm = _jm("success")
    ep, j = _start(jm, sandbox)
    assert j["state"] == "running" and j["kind"] == "project_run" and j["authorization"]["plan_hash"] == ep["plan_hash"]
    j = jm.wait(j["id"], 60)
    assert j["state"] == "completed" and j["registered"], j
    out = ROOT / j["out_dir"]
    reg = json.loads((out / "registered.json").read_text(encoding="utf-8"))
    assert reg["validated"] is False and reg["run_id"] == j["run"] and reg["authorization"]["authorize_compute"] is True
    staged = json.loads((out / j["run_file"].split("/")[-1]).read_text(encoding="utf-8"))
    assert staged["aero_matrices"]["compute"] == {"allowed": True, "max_estimated_wall_s": 60.0}
    auth = json.loads((out / "authorization.json").read_text(encoding="utf-8"))
    assert auth["staged_run_sha256"] == hashlib.sha256((out / Path(j["run_file"]).name).read_bytes()).hexdigest()
    for name, sha in ep["files"].items():                                 # the staged inputs are the authorised ones
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == sha
    assert not list(out.glob("*.tmp"))
    # catalogue: family gui_project, class gui_project_unverified, no AGARD reference attached
    cat = D.catalog()
    p = next(q for q in cat["projects"] if q["id"] == j["run"])
    assert p["family"] == "gui_project"
    s = p["sweeps"][0]
    assert s["classification"]["class"] == "gui_project_unverified" and "NOT VALIDATED" in s["classification"]["label"]
    assert s["classification"]["verification"] is None
    assert s["references"]["experiment"] is None and s["references"]["frozen_prediction"] is None


def _run_mock(sandbox, mode, wait=60):
    jm = _jm(mode)
    _, j = _start(jm, sandbox)
    return jm, jm.wait(j["id"], wait)


@need_template
def test_m17_inconclusive_result_is_registered_for_inspection_but_never_conclusive(sandbox):
    """M17 (OI-86): a completed analysis with unresolved evidence is registered so that it can be inspected, labelled
    NOT CONCLUSIVE in the registration, the job record and the catalogue; never 'no onset'."""
    jm, j = _run_mock(sandbox, "inconclusive")
    assert j["state"] == "completed" and j["registered"] and j["conclusive"] is False, j
    assert "NOT a conclusive stability result" in j["registration_note"]
    reg = json.loads((ROOT / j["out_dir"] / "registered.json").read_text(encoding="utf-8"))
    assert reg["conclusive"] is False and all(r["outcome"] == "inconclusive" for r in reg["results"].values())
    assert all(sw["outcome"]["outcome"] == "inconclusive" and sw["status_text"].startswith("INCONCLUSIVE")
               for sw in j["sweeps"])
    cat = D.catalog()
    p = next(q for q in cat["projects"] if q["id"] == j["run"])
    assert all(sw["outcome"]["outcome"] == "inconclusive" and not sw["outcome"]["conclusive"] for sw in p["sweeps"])


def test_the_real_launch_command_is_the_m95_cli_without_the_over_budget_switch():
    rf, out = ROOT / "work" / "x.run.json", ROOT / "work" / "x"
    argv = J.JobManager(jobs_dir=SANDBOX["jobs"]).project_argv_for(rf, out)
    assert argv == [sys.executable, str(ROOT / "tools" / "aerocase" / "run_flutter.py"), "run", str(rf), "--out", str(out)]


@need_template
def test_failure_partial_output_and_provenance_mismatch_are_never_registered(sandbox):
    for mode, state, sweep_status in (("fail", "failed", "failed"), ("partial", "completed", "missing"),
                                      ("badprov", "completed", "unreadable"), ("aborted", "completed", "aborted_error")):
        _, j = _run_mock(sandbox, mode)
        assert j["state"] == state and j["registered"] is False, (mode, j)
        assert [s["status"] for s in j["sweeps"]] == [sweep_status], mode
        assert not (ROOT / j["out_dir"] / "registered.json").exists()
        assert j["run"] not in D.gui_run_registrations()
        if mode == "badprov":
            assert "PROVENANCE" in j["sweeps"][0]["status_text"]
        if mode == "aborted":                                            # exit 0, verified file, inconclusive status
            assert "aborted_error" in j["registration_note"] and "not a stability result" in j["sweeps"][0]["status_text"]


def test_timeout_terminates_and_is_inconclusive(sandbox, monkeypatch):
    monkeypatch.setattr(J, "MIN_TIMEOUT_S", 1.0)
    wall = EX.execution_plan(sandbox, 60)["confirmation"]["estimate"]["wall_s"]
    budget = float(math.ceil(wall) + 1)                                  # the smallest budget that is not over the estimate
    jm = _jm("hang")
    _, j = _start(jm, sandbox, budget)
    j = jm.wait(j["id"], budget + 30)
    assert j["state"] == "aborted_timeout" and j["registered"] is False
    assert j["tree"]["survivors"] == [] and not _bounded().alive(j["pid"], j["pid_created_filetime"])
    assert "not a stability result" in j["sweeps"][0]["status_text"]


def test_cancel_kills_the_whole_tree_and_a_second_start_is_refused(sandbox):
    jm = _jm("tree")
    _, j = _start(jm, sandbox)
    out = ROOT / j["out_dir"]
    t0 = time.time()
    while not (out / "child.pid").exists() and time.time() - t0 < 30:
        time.sleep(0.1)
    child = int((out / "child.pid").read_text(encoding="utf-8"))
    b = _bounded()
    child_ct = b.creation_time(child)
    assert b.alive(child, child_ct)
    with pytest.raises(J.JobError) as e:                                 # one active job
        _start(jm, sandbox)
    assert e.value.code == "JOB_ACTIVE"
    assert len(list(SANDBOX["runs"].iterdir())) >= 1 and sum(1 for x in jm.list() if x["state"] == "running") == 1
    jm.cancel(j["id"])
    j = jm.wait(j["id"], 40)
    assert j["state"] == "cancelled" and j["registered"] is False
    assert child in j["tree"]["killed"] and j["tree"]["survivors"] == []
    assert not b.alive(child, child_ct) and not b.alive(j["pid"], j["pid_created_filetime"])


def test_a_watcher_error_ends_the_job_as_failed_and_terminates_the_tree(sandbox, monkeypatch):
    monkeypatch.setattr(J, "LOG_LIMIT_BYTES", None)                    # the watcher's log check raises TypeError
    _, j = _run_mock(sandbox, "hang", 40)
    assert j["state"] == "failed" and "TypeError" in j["watcher_error"] and j["registered"] is False
    assert j["tree"]["survivors"] == [] and not _bounded().alive(j["pid"], j["pid_created_filetime"])


def test_an_unwritable_job_record_terminates_the_launched_process(sandbox, monkeypatch):
    procs = []
    real_popen = J.subprocess.Popen

    def spy(*a, **k):
        p = real_popen(*a, **k)
        procs.append(p)
        return p

    def broken_save(self, job):
        raise OSError("disk full (simulated)")
    monkeypatch.setattr(J.subprocess, "Popen", spy)
    monkeypatch.setattr(J.JobManager, "_save", broken_save)
    jm = _jm("hang")
    with pytest.raises(J.JobError) as e:
        _start(jm, sandbox)
    assert e.value.code == "START_FAILED" and jm.list() == []
    assert len(procs) == 1 and procs[0].wait(15) is not None             # the launched tree was terminated
    assert not any(d.is_dir() for d in SANDBOX["runs"].glob("*") if not (d / "registered.json").exists()
                   and (d / "run.log").exists() and not (d / "job.json").exists())


def test_log_size_limit_terminates_the_job(sandbox, monkeypatch):
    monkeypatch.setattr(J, "LOG_LIMIT_BYTES", 200_000)
    _, j = _run_mock(sandbox, "flood", 60)
    assert j["state"] == "failed" and "run log exceeded" in j["failure"] and j["registered"] is False
    assert j["tree"]["survivors"] == []


def test_staging_at_another_depth_is_refused_and_leaves_nothing(sandbox):
    deep = SANDBOX["runs"] / "deeper"
    jm = _jm("hang", runs=deep)
    with pytest.raises(J.JobError) as e:
        _start(jm, sandbox)
    assert e.value.code == "STAGING_DEPTH" and not deep.exists() and jm.list() == []


def test_restart_recovers_running_jobs_and_respects_the_pid_reuse_guard(sandbox):
    b = _bounded()
    procs = []
    try:
        for k, guard_ok in enumerate((True, False, True)):
            nb = b.now_filetime()
            p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
            procs.append(p)
            created = b.creation_time(p.pid)
            d = SANDBOX["runs"] / f"20000101-00000{k}-recover"
            d.mkdir(parents=True)
            job = {"id": d.name, "kind": "project_run", "state": "running", "out_dir": D.rel(d), "pid": p.pid,
                   "pid_created_filetime": created if guard_ok else created - 10_000_000,   # 1 s off: "another process"
                   "tree_not_before_filetime": nb, "sweeps_requested": ["s1"], "run": "g_x"}
            if k == 2:                         # owned by a LIVE server (this test process, e.g. a GUI on another port)
                job.update({"server_pid": __import__("os").getpid(),
                            "server_created_filetime": b.creation_time(__import__("os").getpid())})
            (d / "job.json").write_text(json.dumps(job), encoding="utf-8")
        rec = {r["id"]: r for r in J.JobManager(jobs_dir=SANDBOX["jobs"], runs_dir=SANDBOX["runs"]).recover()}
        assert {r["state"] for r in rec.values()} == {"interrupted"}
        assert "20000101-000002-recover" not in rec and procs[2].poll() is None     # live server's job untouched
        assert json.loads((SANDBOX["runs"] / "20000101-000002-recover" / "job.json").read_text(encoding="utf-8"))["state"] == "running"
        r_ok, r_reuse = rec["20000101-000000-recover"], rec["20000101-000001-recover"]
        assert r_ok["tree"]["survivors"] == [] and procs[0].wait(10) is not None
        assert r_reuse["tree"] is None and procs[1].poll() is None       # NOT killed: creation time differs (PID reuse)
        for r in rec.values():
            saved = json.loads((ROOT / r["out_dir"] / "job.json").read_text(encoding="utf-8"))
            assert saved["state"] == "interrupted" and saved["sweeps"][0]["status"] == "interrupted"
            assert not (ROOT / r["out_dir"] / "registered.json").exists()
        assert "not a stability result" in D.status_text("interrupted")
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait(10)
        for d in SANDBOX["runs"].glob("20000101-*-recover"):
            shutil.rmtree(d, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ Level C: from cache
@pytest.mark.skipif(not (HAVE_A0 and TEMPLATE.is_file()), reason="A0 FE files or M9.5 results missing")
def test_level_c_gui_project_from_cache_reproduces_the_stored_m95_result_bitwise(monkeypatch):
    from gui import make_examples as EXM
    for d in SANDBOX.values():
        shutil.rmtree(d, ignore_errors=True)
    monkeypatch.setattr(PREP, "PROJECTS_DIR", SANDBOX["projects"])
    monkeypatch.setattr(D, "GUI_RUNS_DIR", SANDBOX["runs"])
    try:
        case = json.loads((ROOT / "cases/agard445_6/agard445_6_R.case.json").read_text(encoding="utf-8"))
        srf = case["aerodynamics"]["surfaces"][0]
        p = EXM.recipe("A0")
        p["id"] = "levelc_a0_r_planform"
        a = p["aerodynamics"]
        xyz = lambda q: {"coordinates": {"value": [float(v) for v in q], "unit": "m"}, "frame": "aero"}  # noqa: E731
        a["stations"] = [{"id": sid, "le": xyz(le), "te": xyz(np.asarray(le, float) + ch * np.array([1.0, 0, 0]))}
                         for sid, le, ch in (("root", srf["root_le"]["value"], srf["root_chord"]["value"]),
                                             ("tip", srf["tip_le"]["value"], srf["tip_chord"]["value"]))]
        dz = srf["discretization"]
        a["segments"] = [{"id": "s1", "n_span": dz["n_span"], "span_spacing": dz["span_spacing"]}]
        a["chordwise"] = {"n": dz["n_chord"], "spacing": dz["chord_spacing"]}
        a["reference_surface"] = {"definition": "planform", "note": ""}
        p["analysis"]["modes_retained"] = [1, 2, 3, 4, 5, 6]
        p["analysis"]["reuse_legacy_agard_cache"] = True
        rel = PREP.save(p)["path"]
        ep = EX.execution_plan(rel, 300)
        assert ep["admissible"], ep["problems"]
        if ep["confirmation"]["missing_matrices"]:
            pytest.skip("legacy Q_ss cache not available: Level C needs NO DLM computation and is skipped")
        assert not ep["confirmation"]["needs_compute_authorization"]
        assert [r["provider"] for r in ep["confirmation"]["reused_matrices"]] == ["legacy_cache_operator_equivalent"]
        jm = J.JobManager(jobs_dir=SANDBOX["jobs"], runs_dir=SANDBOX["runs"])            # the REAL M9.5 driver
        j = EX.start(jm, rel, ep["plan_hash"], 300, authorize_compute=False, acknowledge_unverified=True)
        j = jm.wait(j["id"], 330)
        assert j["state"] == "completed" and j["registered"], j
        new, mn = flutterio.read(ROOT / j["sweeps"][0]["file"])
        ref, mr = flutterio.read(TEMPLATE)
        assert set(new) == set(ref)
        for k in ref:
            assert np.array_equal(new[k], ref[k], equal_nan=ref[k].dtype.kind in "fc"), k
        assert mn["flutter"]["critical"] == mr["flutter"]["critical"]
        assert mn["run"]["id"] == j["run"] != mr["run"]["id"]
        s = next(q for q in D.catalog()["projects"] if q["id"] == j["run"])["sweeps"][0]
        assert s["classification"]["class"] == "gui_project_unverified"
    finally:
        for d in SANDBOX.values():
            shutil.rmtree(d, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ server
def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_server_refuses_a_second_bind_and_reports_its_identity(capsys):
    from gui import server as srv
    port = _free_port()
    httpd = srv.ExclusiveServer(("127.0.0.1", port), srv.make_handler(J.JobManager(jobs_dir=SANDBOX["jobs"]), port))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        with pytest.raises(OSError):                                     # a stale server can no longer share the port
            srv.ExclusiveServer(("127.0.0.1", port), srv.make_handler(None, port))
        assert srv.serve(port, open_browser=False) == 3
        assert "/api/version" in capsys.readouterr().err
        v = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/version", timeout=10).read())
        assert v["api_version"] == srv.API_VERSION and v["app"] == "aeroelastic-workbench"
        assert v["server_file_sha256"] == hashlib.sha256((ROOT / "tools/gui/server.py").read_bytes()).hexdigest()
        js = (ROOT / "gui/web/js/app.js").read_text(encoding="utf-8")
        assert f'API_EXPECTED = "{srv.API_VERSION}"' in js                # page and server agree on the API generation
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/fem/nonexistent_route", timeout=10)
        body = json.loads(e.value.read())
        assert e.value.code == 404 and "stale server" in body["message"]
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/exec/start", data=json.dumps(
            {"project": FIX, "plan_hash": "0" * 64, "budget_s": 60}).encode(), headers={"X-AGARD-GUI": "1"}, method="POST")
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=60)
        assert e.value.code == 400 and json.loads(e.value.read())["error"] == "UNVERIFIED_NOT_ACKNOWLEDGED"
    finally:
        httpd.shutdown()
        httpd.server_close()
