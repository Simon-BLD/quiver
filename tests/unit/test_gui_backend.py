"""M10 GUI preview: data layer, classification, provenance, transformations, server safety and bounded execution.

The GUI reads existing records only; these tests check that what it serves is the stored data (or an exact linear
transformation of it), that synthetic / extended / deviating results are labelled as such, that refusals are explicit
and that an aborted or cancelled execution is never reported as a stability result.
"""
from __future__ import annotations

import json
import shutil
import socket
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

from aerocase import flutterio  # noqa: E402
from gui import data as D  # noqa: E402
from gui import jobs as J  # noqa: E402

AGARD = ["agard445_6_A", "agard445_6_B", "agard445_6_R"]
SYNTH = ["synthetic_plate", "synthetic_plate_r2"]
needs_results = pytest.mark.skipif(not (ROOT / "results/m9_5/agard445_6").is_dir(), reason="M9.5 results not present")


@pytest.fixture(scope="module")
def cat():
    return D.catalog()


# ----------------------------------------------------------------------------------------------- catalogue / classes
@needs_results
def test_catalogue_lists_every_run_file_and_its_results(cat):
    ids = {p["id"] for p in cat["projects"]}
    assert ids == set(D.run_files()) == set(AGARD + SYNTH)
    for p in cat["projects"]:
        run = json.loads((ROOT / p["run_file"]).read_text(encoding="utf-8"))
        assert [s["id"] for s in p["sweeps"]] == run["sweeps"]
        assert all(s["available"] for s in p["sweeps"])
        assert p["family"] == ("agard" if p["id"] in AGARD else "synthetic")


@needs_results
def test_classification_never_presents_synthetic_or_extended_results_as_validated(cat):
    by = {(p["id"], s["id"]): s for p in cat["projects"] for s in p["sweeps"]}
    for (rid, sid), s in by.items():
        c = s["classification"]
        if rid in SYNTH:
            assert c["class"] == "synthetic_demo" and "NOT VALIDATED" in c["label"] and c["verification"] is None
        elif s["mach"] == 0.901:
            assert c["class"] == "benchmark_extended" and "NOT validated" in c["label"]
        else:
            assert s["mach"] in (0.499, 0.678) and c["class"] == "benchmark_validation"
    # DEV-1 (A3 curve criterion) is attached to exactly A and B at M 0.499, and the regression shows it as failed
    dev1 = {k for k, s in by.items() if any(d["id"] == "DEV-1" for d in s["classification"]["deviations"])}
    assert dev1 == {("agard445_6_A", "sweep_tp3_M0p499"), ("agard445_6_B", "sweep_tp3_M0p499")}
    for k in dev1:
        v = by[k]["classification"]["verification"]
        assert v["pass"] is False and v["failed_criteria"] == ["A3"]
    assert by[("agard445_6_R", "sweep_tp3_M0p499")]["classification"]["verification"]["pass"] is True


def test_status_text_never_reads_aborted_as_stable():
    for st in ("aborted_error", "aborted_k_range", "rejected_k_range", "aborted_timeout", "cancelled", "something_new"):
        t = D.status_text(st)
        assert "not a stability result" in t and "stable" not in t.replace("not a stability", "")
    assert "NOT a stability statement" in D.status_text("no_onset_in_sweep")


def test_open_issues_are_read_live_and_the_solver_issues_stay_open():
    """Read live from docs/open_issues.md. M11.2: OI-57 / OI-58 CLOSED by SR-002 (evidence M11.2 section 3). M11.3: OI-59
    and OI-66 CLOSED by SR-003 (evidence M11.3 report); OI-67 opened. M11.4: OI-67 CLOSED by SR-004; OI-68 opened. M11.5: OI-68 CLOSED (audit); OI-69 opened."""
    rows = {r["id"]: r for r in D.status()["open_issues"]}
    for oi in ("OI-69", "OI-27", "OI-36", "OI-44"):
        assert rows[oi]["state"] == "OPEN", oi
    for oi in ("OI-57", "OI-58", "OI-59", "OI-66", "OI-67", "OI-68"):
        assert rows[oi]["state"] == "CLOSED", oi
    assert rows["OI-59"]["priority"] == "P3" and "tracking" in rows["OI-59"]["title"]


def test_dev5_split_is_shown_as_dev5b_only():
    """Owner decision 2026-12-18 (after M11.5): DEV-5 split. The GUI lists unmet preregistered criteria, so only DEV-5b
    (T8 demonstration, NOT DEMONSTRATED) is a deviation; DEV-5a (detection capability, SATISFIED) is stated in its detail."""
    devs = {d["id"]: d for d in D.status()["deviations"]}
    assert "DEV-5" not in devs and "DEV-5a" not in devs and "DEV-5b" in devs
    d = devs["DEV-5b"]
    assert "NOT DEMONSTRATED" in d["detail"] and "DEV-5a" in d["detail"] and "SATISFIED" in d["detail"]
    assert "not experimental validation" in d["detail"] and "Not a solver defect" in d["detail"]


# ----------------------------------------------------------------------------------------------- results payload
@needs_results
@pytest.mark.parametrize("run,sweep", [("agard445_6_R", "sweep_tp3_M0p499"), ("agard445_6_B", "sweep_tp1_M0p901"),
                                       ("synthetic_plate", "vg_M0p5")])
def test_results_payload_is_the_stored_data(run, sweep):
    r = D.results(run, sweep)
    json.dumps(r, allow_nan=False)                                   # strict JSON (NaN -> null)
    a, meta = flutterio.read(D.results_path(run, sweep))
    assert r["V"] == a["pk_V"].tolist()
    for k, b in enumerate(r["branches"]):
        osc = a["pk_oscillatory"][k]
        g = np.array([np.nan if v is None else v for v in b["g"]])
        assert np.array_equal(g[osc], a["pk_g"][k][osc]) and np.all(np.isnan(g[~osc]))   # gaps where non-oscillatory
        st = np.array(b["status"])
        x_re = b["x"]["re"]
        for i in np.flatnonzero(st == 2):
            assert all(v is None for v in x_re[i])                                        # never a shape when invalid
        xd = a["pk_phase_ref_factor"][k][:, None] * a["pk_x_raw"][k]
        for i in np.flatnonzero(st != 2):
            assert np.allclose(np.array(x_re[i]) + 1j * np.array(b["x"]["im"][i]), xd[i], rtol=0, atol=0)
            assert abs(sum(b["participation"][i]) - 1.0) < 1e-12
    assert r["critical"] == meta["flutter"]["critical"]
    # M17 (Codex review C F1): the DISPLAYED relevance follows aerocase.outcome.candidate_relevance (legacy files: suffix
    # "[legacy file, NOT ASSESSED]"); every stored field is otherwise unchanged and the stored label is kept
    from aerocase import outcome as O
    role = O.critical_role(meta)
    assert len(r["candidates"]) == len(meta["flutter"]["candidates"])
    for shown, stored in zip(r["candidates"], meta["flutter"]["candidates"]):
        assert shown["relevance"] == O.candidate_relevance(stored["relevance"], role)
        assert {k: v for k, v in shown.items() if k not in ("relevance", "stored_relevance")} == \
               {k: v for k, v in stored.items() if k != "relevance"}
        assert shown.get("stored_relevance", shown["relevance"]) == stored["relevance"]
    Q = a["gaf_Q"]
    assert np.array_equal(np.array(r["gaf"]["abs"]), np.abs(Q))
    ph = np.radians(np.array(r["gaf"]["phase_deg"]))
    assert np.allclose(np.exp(1j * ph), np.exp(1j * np.angle(Q)), atol=1e-12)          # same angle modulo 2 pi
    assert np.all(np.abs(np.diff(ph, axis=0)) <= np.pi)                                # unwrapped along k
    assert r["provenance"]["checks"]["run_file_sha256_matches"] and r["provenance"]["checks"]["case_file_sha256_matches"]


@needs_results
def test_references_and_signed_errors_against_experiment():
    r = D.results("agard445_6_R", "sweep_tp2_M0p678")
    ex = r["references"]["experiment"]
    assert ex["class"] == "EXP" and "TN D-1616 Table II" in ex["source"] and ex["M"] == 0.678
    reg = {e["M"]: e for e in json.loads((ROOT / "viewer/data/explorer_dataset_v2.json").read_text(encoding="utf-8"))["experiment"]}
    assert ex == reg[0.678]
    c = r["critical"]
    assert r["references"]["errors_vs_exp"]["V"] == pytest.approx((c["V"] - ex["V"]) / ex["V"], rel=0, abs=0)
    fz = r["references"]["frozen_prediction"]
    assert abs(fz["V"] / c["V"] - 1) < 1e-10 and fz["branch"] == c["branch"]          # M9.5 R reproduces the frozen point
    p = D.results("synthetic_plate", "vg_M0p5")["references"]
    assert p["experiment"] is None and p["frozen_prediction"] is None


@needs_results
def test_tampered_results_file_is_refused(tmp_path, monkeypatch):
    src = D.results_path("synthetic_plate", "vg_M0p5")
    a, meta = flutterio.read(src)
    a["pk_g"] = a["pk_g"].copy()
    a["pk_g"][0, 0] += 1e-9                                                             # silent change of one value
    meta["array_sha256"]["pk_g"] = meta["array_sha256"]["pk_g"]                         # checksum NOT updated
    bad = tmp_path / src.name
    import io
    buf = io.BytesIO()
    np.savez(buf, **a, meta_json=np.array(json.dumps(meta)))
    bad.write_bytes(buf.getvalue())
    monkeypatch.setattr(D, "results_path", lambda run, sweep: bad)
    with pytest.raises(D.GuiDataError) as e:
        D.results("synthetic_plate", "vg_M0p5")
    assert e.value.code == "RESULTS_INVALID"


def test_unknown_identifiers_are_refused():
    with pytest.raises(D.GuiDataError) as e:
        D.results("../../etc", "x")
    assert e.value.code == "UNKNOWN_RUN"
    with pytest.raises(D.GuiDataError) as e:
        D.results("agard445_6_R", "sweep_does_not_exist")
    assert e.value.code == "UNKNOWN_SWEEP"


# ----------------------------------------------------------------------------------------------- geometry
@pytest.mark.parametrize("run", ["agard445_6_R", "synthetic_plate"])
def test_geometry_is_the_coupling_data_and_the_spline_reproduces_it(run):
    g = D.geometry(run)
    json.dumps(g, allow_nan=False)
    c, _ = D.coupling_of(run)
    F = c.field
    assert np.array_equal(np.array(g["interface"]["xyz"]), F.xyz)
    ids = [int(m) for m in F.mode_id]
    W = np.array(g["modes"]["w_interface"]).T
    assert np.array_equal(W, F.w[:, [ids.index(m) for m in g["modes"]["mode_id"]]])
    # the display shape on the aero nodes is the coupling interpolant: evaluated AT the interface points it returns the
    # structural data (IPS / IPS-R interpolate the free points; constrained points are excluded from the spline)
    Hp = c.spline.H(F.xyz[:, :2]) @ c.phi_s
    free = ~np.asarray(F.constrained, bool)
    assert np.max(np.abs(Hp[free] - W[free])) <= 1e-8 * np.abs(W).max()
    assert np.array(g["modes"]["w_aero_nodes"]).shape == (len(g["modes"]["mode_id"]), len(g["aero"]["nodes"]))
    tri = np.array(g["interface"]["triangles"])
    assert tri.min() >= 0 and tri.max() < len(F.xyz) and len(tri) > len(F.xyz)
    assert "NOT the finite-element mesh" in g["interface"]["triangles_note"]


def test_display_triangles_are_clipped_to_the_planform():
    xy = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [2, 2]], float)        # (2, 2) lies outside the unit-square planform
    quads = np.array([[[0, 0], [1, 0], [1, 1], [0, 1]]], float)
    tri = D.display_triangles(xy, quads)
    assert len(tri) == 2 and 4 not in tri


# ----------------------------------------------------------------------------------------------- validation / plan
def test_validation_and_plan_do_no_numerical_work():
    v = D.validate_case("agard445_6_R")
    assert v["status"] in ("valid", "valid_unsupported") and v["errors"] == []
    p = D.plan("synthetic_plate")
    assert p["accepted"] and "aero_matrices" in p["plan"] and isinstance(p["executable"], bool)
    assert p["executable"] == (not p["missing_matrices"])


# ----------------------------------------------------------------------------------------------- server
@pytest.fixture(scope="module")
def server():
    from http.server import ThreadingHTTPServer

    from gui import server as srv
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    jm = J.JobManager()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), srv.make_handler(jm, port))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{port}", port
    httpd.shutdown()
    httpd.server_close()


def _req(url, method="GET", headers=None, body=None):
    r = urllib.request.Request(url, method=method, headers=headers or {}, data=body)
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_server_serves_the_app_and_refuses_unsafe_requests(server):
    base, port = server
    st, body = _req(base + "/")
    assert st == 200 and b"<title>Quiver" in body
    assert _req(base + "/api/catalog")[0] == 200
    assert _req(base + "/../tools/gui/data.py")[0] == 404                         # no path traversal
    assert _req(base + "/%2e%2e/README.md")[0] == 404
    assert _req(base + "/api/catalog", headers={"Host": f"evil.example:{port}"})[0] == 403   # DNS rebinding
    assert _req(base + "/api/plan/agard445_6_R", method="POST")[0] == 403            # no X-AGARD-GUI header
    st, body = _req(base + "/api/results/agard445_6_R/nope")
    assert st == 400 and json.loads(body)["error"] == "UNKNOWN_SWEEP"
    st, body = _req(base + "/api/jobs", method="POST", headers={"X-AGARD-GUI": "1", "Content-Type": "application/json"},
                    body=json.dumps({"run": "agard445_6_R", "timeout_s": 5}).encode())
    assert st == 400 and json.loads(body)["error"] == "TIMEOUT_OUT_OF_RANGE"


# ----------------------------------------------------------------------------------------------- bounded execution
SPIN = "import subprocess, sys, time\nif len(sys.argv) == 2:\n    subprocess.Popen([sys.executable, sys.argv[0], sys.argv[1], 'child'])\n" \
       "print('spinning', flush=True)\nwhile True:\n    time.sleep(0.5)\n"


@pytest.fixture
def spinner_jobs(tmp_path, monkeypatch):
    sp = tmp_path / "spin.py"
    sp.write_text(SPIN, encoding="utf-8")
    monkeypatch.setattr(J, "MIN_TIMEOUT_S", 1.0)
    return J.JobManager(jobs_dir=tmp_path / "jobs", argv_for=lambda rf, out: [sys.executable, str(sp), "x"])


@pytest.mark.skipif(sys.platform != "win32", reason="process-tree control is Windows-specific")
def test_timeout_terminates_the_whole_tree_and_is_never_stable(spinner_jobs):
    j = spinner_jobs.start("agard445_6_R", timeout_s=3, check_plan=False)
    j = spinner_jobs.wait(j["id"], 60)
    assert j["state"] == "aborted_timeout"
    assert len(j["tree"]["killed"]) >= 2 and j["tree"]["survivors"] == []
    assert {s["status"] for s in j["sweeps"]} == {"aborted_timeout"}
    assert all("not a stability result" in s["status_text"] for s in j["sweeps"])


@pytest.mark.skipif(sys.platform != "win32", reason="process-tree control is Windows-specific")
def test_cancel_terminates_the_whole_tree_and_one_job_at_a_time(spinner_jobs):
    j = spinner_jobs.start("agard445_6_R", timeout_s=60, check_plan=False)
    with pytest.raises(J.JobError) as e:
        spinner_jobs.start("agard445_6_B", timeout_s=60, check_plan=False)
    assert e.value.code == "JOB_ACTIVE"
    time.sleep(1.5)
    spinner_jobs.cancel(j["id"])
    j = spinner_jobs.wait(j["id"], 60)
    assert j["state"] == "cancelled" and j["tree"]["survivors"] == []
    assert {s["status"] for s in j["sweeps"]} == {"cancelled"}


def test_execution_is_refused_when_the_plan_needs_a_dlm_computation(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "plan", lambda run: {"accepted": True, "executable": False, "reason": "aerodynamic matrices missing"})
    jm = J.JobManager(jobs_dir=tmp_path)
    with pytest.raises(J.JobError) as e:
        jm.start("synthetic_plate", timeout_s=60)
    assert e.value.code == "NOT_EXECUTABLE" and not any(tmp_path.iterdir())
    with pytest.raises(J.JobError) as e:
        jm.start("not_a_run", timeout_s=60)
    assert e.value.code == "UNKNOWN_RUN"


@needs_results
def test_failed_or_aborted_job_with_partial_output_reports_each_sweep_honestly(tmp_path):
    out = tmp_path / "job"
    out.mkdir()
    shutil.copy(D.results_path("agard445_6_R", "sweep_tp3_M0p499"), out)          # first sweep finished, then aborted
    job = {"run": "agard445_6_R", "sweeps_requested": ["sweep_tp3_M0p499", "sweep_tp2_M0p678", "sweep_tp1_M0p901"]}
    sw = J.JobManager._collect(job, out, "aborted_timeout")
    assert sw[0]["status"] == "flutter_onset_found" and sw[0]["compared_with_stored"]["identical_arrays"] is True
    assert [s["status"] for s in sw[1:]] == ["aborted_timeout", "aborted_timeout"]


# ----------------------------------------------------------------------------------------------- Vibe r6 findings
@pytest.mark.skipif(sys.platform != "win32", reason="process-tree control is Windows-specific")
def test_concurrent_starts_never_run_two_solver_trees(spinner_jobs):
    """J1: two simultaneous start requests: exactly one job runs, the other is refused with JOB_ACTIVE."""
    inner = spinner_jobs.argv_for
    spinner_jobs.argv_for = lambda rf, out: (time.sleep(0.5), inner(rf, out))[1]   # widen the start window
    res, barrier = [], threading.Barrier(2)

    def go(run):
        barrier.wait()
        try:
            res.append(("ok", spinner_jobs.start(run, timeout_s=60, check_plan=False)))
        except J.JobError as e:
            res.append(("err", e.code))
    th = [threading.Thread(target=go, args=(r,)) for r in ("agard445_6_R", "agard445_6_B")]
    for t in th:
        t.start()
    for t in th:
        t.join()
    ok = [r[1] for r in res if r[0] == "ok"]
    assert len(ok) == 1 and [r[1] for r in res if r[0] == "err"] == ["JOB_ACTIVE"]
    assert len(spinner_jobs.list()) == 1
    spinner_jobs.cancel(ok[0]["id"])
    j = spinner_jobs.wait(ok[0]["id"], 60)
    assert j["state"] == "cancelled" and j["tree"]["survivors"] == []


def test_failed_process_start_leaves_no_job_and_no_folder(tmp_path):
    """J3: if the process cannot be created there is no job record and no orphan job folder."""
    jm = J.JobManager(jobs_dir=tmp_path, argv_for=lambda rf, out: [str(tmp_path / "does_not_exist.exe")])
    with pytest.raises(J.JobError) as e:
        jm.start("agard445_6_R", timeout_s=60, check_plan=False)
    assert e.value.code == "START_FAILED" and jm.list() == [] and not any(tmp_path.iterdir())


@pytest.mark.parametrize("bad", ["abc", None, [1], float("nan")])
def test_non_numeric_wall_clock_limit_is_refused(tmp_path, bad):
    jm = J.JobManager(jobs_dir=tmp_path)
    if bad is None:
        bad = {"x": 1}
    with pytest.raises(J.JobError) as e:
        jm.start("agard445_6_R", timeout_s=bad, check_plan=False)
    assert e.value.code == "TIMEOUT_OUT_OF_RANGE" and not any(tmp_path.iterdir())


def test_malformed_requests_get_a_json_error(server):
    """S2: a bad Content-Length, a non-object body and a non-numeric limit give 400 with a JSON error code."""
    base, port = server
    h = {"X-AGARD-GUI": "1", "Host": f"127.0.0.1:{port}"}
    with socket.create_connection(("127.0.0.1", port), timeout=30) as s:
        s.sendall(b"POST /api/jobs HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nX-AGARD-GUI: 1\r\nContent-Length: abc\r\n\r\n" % port)
        raw = b""
        while chunk := s.recv(65536):                  # HTTP/1.0 response: read until the server closes
            raw += chunk
    assert raw.startswith(b"HTTP/1.0 400") and b"BAD_LENGTH" in raw
    st, body = _req(base + "/api/jobs", method="POST", headers=h, body=b"[1, 2]")
    assert st == 400 and json.loads(body)["error"] == "BAD_JSON"
    st, body = _req(base + "/api/jobs", method="POST", headers=h, body=json.dumps({"run": "agard445_6_R", "timeout_s": "abc"}).encode())
    assert st == 400 and json.loads(body)["error"] == "TIMEOUT_OUT_OF_RANGE"


@needs_results
def test_critical_point_is_shown_only_with_an_onset_status():
    """D4: a stored critical point under a non-onset status is refused, never displayed as flutter."""
    a, meta = D._read(D.results_path("agard445_6_R", "sweep_tp3_M0p499"))
    m = json.loads(json.dumps(meta))
    assert D.critical_of(m)["V"] == meta["flutter"]["critical"]["V"]
    m["flutter"]["status"] = "no_onset_in_sweep"
    with pytest.raises(D.GuiDataError) as e:
        D.critical_of(m)
    assert e.value.code == "RESULTS_INCONSISTENT"
    m["flutter"]["critical"] = None
    assert D.critical_of(m) is None


@needs_results
def test_reference_tables_are_reread_and_ambiguous_references_refused(tmp_path, monkeypatch):
    """D2 / D3: the explorer dataset is re-read when it changes; two EXP points at one Mach are refused."""
    meta = D._read(D.results_path("agard445_6_R", "sweep_tp3_M0p499"))[1]
    ex = json.loads(D.EXPLORER_V2.read_text(encoding="utf-8"))
    p = tmp_path / "explorer.json"
    p.write_text(json.dumps(ex), encoding="utf-8")
    monkeypatch.setattr(D, "EXPLORER_V2", p)
    V0 = D.references("agard445_6_R", meta)["experiment"]["V"]
    e = next(e for e in ex["experiment"] if abs(e["M"] - 0.499) < 1e-9)
    e["V"] = 2 * V0
    p.write_text(json.dumps(ex), encoding="utf-8")
    import os
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert D.references("agard445_6_R", meta)["experiment"]["V"] == 2 * V0
    ex["experiment"].append(dict(e, V=3 * V0))
    p.write_text(json.dumps(ex), encoding="utf-8")
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 2 * 10**9))
    with pytest.raises(D.GuiDataError) as err:
        D.references("agard445_6_R", meta)
    assert err.value.code == "REFERENCE_AMBIGUOUS"
