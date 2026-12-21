"""M10 GUI execution control: bounded, cancellable M9.5 runs in a separate process tree.

Policy (the p-k solver can run without end on some systems, OI-59, unresolved):
  * only run files of the catalogue (cases/flutter_runs/*.run.json) whose M9.5 plan is accepted and needs NO aerodynamic
    matrix computation (no DLM is started from the GUI);
  * one job at a time; output only to work/gui/jobs/<job id>/ (Git-ignored), never to results/;
  * a hard wall-clock limit (default 300 s, 30-1800 s) and a cancel request terminate the WHOLE process tree (the venv
    launcher and the interpreter it starts) with the creation-time-guarded kill of tools/m9_5/bounded.py, and the
    termination is verified (survivors are reported);
  * job states: running, completed, failed, aborted_timeout, cancelled, interrupted (the server stopped while the job
    ran; found at the next start, its surviving process tree is terminated). A sweep without a written result in an
    aborted or failed job is reported with that job state; nothing is ever reported as 'stable'.

M10.2 adds start_custom(): the same process control for an AUTHORISED GUI-project run prepared by tools/gui/execution.py
(staged in work/gui_runs/<job id>/; the authorisation, staging and result registration live there). Every job records
pid, process creation time and the FILETIME lower bound of its tree, so a later server process can recover it safely
(PID-reuse protection), plus the pid and creation time of the SERVER that owns it: recover() touches only jobs whose
server process no longer exists (a second GUI server on another port never terminates a live server's job; Vibe r8 F1).
The run log is bounded (LOG_LIMIT_BYTES; a job exceeding it is terminated and failed). job.json is written atomically;
a launch whose record cannot be written is terminated (no unrecorded process tree); a watcher error ends the job as
'failed' after terminating its tree (Vibe r8 F4, F5).
"""
from __future__ import annotations

import json
import math
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import data as D

ROOT = D.ROOT
JOBS_DIR = D.WORKSPACE / "work" / "gui" / "jobs"
RUN_FLUTTER = ROOT / "tools" / "aerocase" / "run_flutter.py"
GUI_RUNS_DIR = D.WORKSPACE / "work" / "gui_runs"
DEFAULT_TIMEOUT_S, MIN_TIMEOUT_S, MAX_TIMEOUT_S = 300.0, 30.0, 1800.0
ACTIVE_STATES = ("running",)
LOG_LIMIT_BYTES = 16 * 2**20


class JobError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def _bounded():
    sys.path.insert(0, str(ROOT / "tools" / "m9_5"))
    import bounded                              # Windows process-tree control (Toolhelp32, creation-time guard)
    return bounded


class JobManager:
    def __init__(self, jobs_dir: Path = JOBS_DIR, argv_for=None, runs_dir: Path = GUI_RUNS_DIR):
        self.jobs_dir = Path(jobs_dir)
        self.runs_dir = Path(runs_dir)
        self.jobs: dict[str, dict] = {}
        self._procs: dict[str, subprocess.Popen] = {}
        self._cancel: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._start_lock = threading.Lock()           # serialises start() from the check to the registration
        # argv_for(run_file, out_dir) -> argv; replaceable in tests (e.g. a deliberately non-terminating child)
        self.argv_for = argv_for or (lambda run_file, out: [sys.executable, str(RUN_FLUTTER), "run", str(run_file),
                                                             "--out", str(out)])
        # authorised GUI-project runs (M10.2): the M9.5 CLI WITHOUT --authorize-dlm (the run file's budget decides);
        # replaceable in tests by deterministic mock workers
        self.project_argv_for = lambda run_file, out: [sys.executable, str(RUN_FLUTTER), "run", str(run_file), "--out", str(out)]

    # ----------------------------------------------------------------------------------------------- public
    @staticmethod
    def check_timeout(timeout_s) -> float:
        try:
            timeout_s = DEFAULT_TIMEOUT_S if timeout_s is None else float(timeout_s)
        except (TypeError, ValueError):
            timeout_s = math.nan
        if not MIN_TIMEOUT_S <= timeout_s <= MAX_TIMEOUT_S:        # NaN fails this test too
            raise JobError("TIMEOUT_OUT_OF_RANGE", f"wall-clock limit must be {MIN_TIMEOUT_S:g}-{MAX_TIMEOUT_S:g} s")
        return timeout_s

    def start_custom(self, prepare, timeout_s) -> dict:
        """Start a job whose folder, argv and completion handling are made by ``prepare(job_id)`` (called under the start
        lock, after the JOB_ACTIVE check). ``prepare`` returns {"out", "argv", "job", "finish"} or raises JobError (and
        then leaves nothing behind). finish(job, out, state) -> (sweeps, extra job fields) runs after the process ended."""
        timeout_s = self.check_timeout(timeout_s)
        if not self._start_lock.acquire(blocking=False):
            raise JobError("JOB_ACTIVE", "another job is being started; wait")
        try:
            with self._lock:
                if any(j["state"] in ACTIVE_STATES for j in self.jobs.values()):
                    raise JobError("JOB_ACTIVE", "another job is running; cancel it or wait")
            jid = self._new_id()
            spec = prepare(jid)
            job = {"id": jid, "timeout_s": timeout_s, "state": "running", "started_unix": time.time(), "elapsed_s": 0.0,
                   "out_dir": D.rel(spec["out"]), "returncode": None, "tree": None, "sweeps": [], "log_tail": "",
                   "policy": "separate process tree, hard wall-clock limit, verified termination; aborted / cancelled runs "
                             "are never reported as stable", **spec["job"]}
            return self._launch(job, spec["argv"], Path(spec["out"]), spec["finish"])
        finally:
            self._start_lock.release()

    def start(self, run_id: str, timeout_s: float | None = None, check_plan: bool = True) -> dict:
        timeout_s = self.check_timeout(timeout_s)
        files = D.run_files()
        if run_id not in files:
            raise JobError("UNKNOWN_RUN", f"{run_id!r} is not in the catalogue")
        # The start lock is held from the JOB_ACTIVE check until the job is registered, so two concurrent requests
        # can never both start a solver tree (Vibe r6 J1). A second request does not wait: it is refused.
        if not self._start_lock.acquire(blocking=False):
            raise JobError("JOB_ACTIVE", "another job is being started; wait")
        try:
            return self._start_locked(run_id, files, timeout_s, check_plan)
        finally:
            self._start_lock.release()

    def _start_locked(self, run_id, files, timeout_s, check_plan) -> dict:
        with self._lock:
            if any(j["state"] in ACTIVE_STATES for j in self.jobs.values()):
                raise JobError("JOB_ACTIVE", "another job is running; cancel it or wait")
        if check_plan:
            pl = D.plan(run_id)
            if not pl["accepted"] or not pl["executable"]:
                raise JobError("NOT_EXECUTABLE", pl["reason"])
        run = json.loads(files[run_id].read_text(encoding="utf-8"))
        jid = self._new_id()
        out = self.jobs_dir / jid
        out.mkdir(parents=True, exist_ok=False)
        job = {"id": jid, "kind": "catalogue_run", "run": run_id, "run_file": D.rel(files[run_id]), "sweeps_requested": run["sweeps"],
               "timeout_s": timeout_s, "state": "running", "started_unix": time.time(), "elapsed_s": 0.0, "out_dir": D.rel(out),
               "returncode": None, "tree": None, "sweeps": [], "log_tail": "",
               "policy": "separate process tree, hard wall-clock limit, verified termination; aborted / cancelled runs are "
                         "never reported as stable"}
        return self._launch(job, self.argv_for(files[run_id], out), out, lambda j, o, st: (self._collect(j, o, st), {}))

    @staticmethod
    def _new_id() -> str:
        return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)

    def _launch(self, job: dict, argv: list, out: Path, finish) -> dict:
        b = _bounded()
        not_before = b.now_filetime()
        log = None
        try:
            log = open(out / "run.log", "wb")
            proc = subprocess.Popen(argv, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception as e:                         # no process exists: remove the job folder (Vibe r6 J3, r8 F4)
            if log is not None:
                log.close()
            shutil.rmtree(out, ignore_errors=True)
            raise JobError("START_FAILED", f"{type(e).__name__}: {e}") from None
        job.update({"pid": proc.pid, "pid_created_filetime": b.creation_time(proc.pid), "tree_not_before_filetime": not_before,
                    "server_pid": os.getpid(), "server_created_filetime": b.creation_time(os.getpid())})
        try:
            self._save(job)                            # the record must exist before the job is accepted (Vibe r8 F4)
        except Exception as e:
            b.kill_tree(proc, not_before)
            log.close()
            shutil.rmtree(out, ignore_errors=True)
            raise JobError("START_FAILED", f"job record not written ({type(e).__name__}: {e}); process tree terminated") from None
        jid = job["id"]
        with self._lock:
            self.jobs[jid] = job
            self._procs[jid] = proc
            self._cancel[jid] = threading.Event()
        threading.Thread(target=self._watch, args=(jid, proc, log, not_before, out, finish), daemon=True).start()
        return dict(job)

    def cancel(self, jid: str) -> dict:
        j = self.get(jid)
        if j["state"] in ACTIVE_STATES:
            self._cancel[jid].set()
        return j

    def get(self, jid: str) -> dict:
        with self._lock:
            if jid not in self.jobs:
                raise JobError("UNKNOWN_JOB", f"{jid!r}")
            j = dict(self.jobs[jid])
        if j["state"] in ACTIVE_STATES:
            j["elapsed_s"] = time.time() - j["started_unix"]
        j["log_tail"] = self._tail(D.path_of(j["out_dir"]) / "run.log")
        return j

    def list(self) -> list[dict]:
        with self._lock:
            ids = list(self.jobs)
        return [self.get(i) for i in ids]

    def wait(self, jid: str, timeout: float) -> dict:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.get(jid)["state"] not in ACTIVE_STATES:
                break
            time.sleep(0.1)
        return self.get(jid)

    # ----------------------------------------------------------------------------------------------- internals
    def _watch(self, jid, proc, log, not_before, out, finish):
        t0 = time.monotonic()
        try:
            self._watch_body(jid, proc, log, not_before, out, finish, t0)
        except Exception as e:                         # noqa: BLE001 - never leave a job 'running' forever (Vibe r8 F5)
            tree = None
            try:
                tree = _bounded().kill_tree(proc, not_before)
            except Exception as e2:                    # noqa: BLE001
                tree = {"error": f"{type(e2).__name__}: {e2}"}
            try:
                log.close()
            except Exception:                          # noqa: BLE001
                pass
            job = self.jobs[jid]
            with self._lock:
                job.update({"state": "failed", "returncode": proc.poll(), "elapsed_s": time.monotonic() - t0, "tree": tree,
                            "finished_unix": time.time(), "watcher_error": f"{type(e).__name__}: {e}", "registered": False,
                            "sweeps": [{"id": s, "status": "failed", "status_text": D.status_text("failed")}
                                       for s in job.get("sweeps_requested", [])]})
            try:
                self._save(job)
            except Exception:                          # noqa: BLE001
                pass

    def _watch_body(self, jid, proc, log, not_before, out, finish, t0):
        b = _bounded()
        job = self.jobs[jid]
        state, extra = None, {}
        while proc.poll() is None:
            if self._cancel[jid].is_set():
                state = "cancelled"
            elif time.monotonic() - t0 > job["timeout_s"]:
                state = "aborted_timeout"
            else:
                try:
                    if (out / "run.log").stat().st_size > LOG_LIMIT_BYTES:
                        state, extra = "failed", {"failure": f"run log exceeded {LOG_LIMIT_BYTES} bytes: terminated"}
                except OSError:
                    pass
            if state:
                job["tree"] = b.kill_tree(proc, not_before)
                break
            time.sleep(0.2)
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            pass
        log.close()
        if state is None:
            state = "completed" if proc.returncode == 0 else "failed"
        try:
            sweeps, more = finish(job, out, state)
        except Exception as e:                      # noqa: BLE001 - a failing completion step is reported, never hidden
            sweeps, more = [], {"finish_error": f"{type(e).__name__}: {e}"}
            if state == "completed":
                state = "failed"
        with self._lock:
            job.update({"state": state, "returncode": proc.returncode, "elapsed_s": time.monotonic() - t0, "sweeps": sweeps,
                        "finished_unix": time.time(), **extra, **more})
        self._save(job)

    @staticmethod
    def _collect(job: dict, out: Path, state: str) -> list[dict]:
        """Per-sweep outcome: the written result's own status, or the job state when no result was written."""
        from aerocase import flutterio
        res = []
        for sw in job["sweeps_requested"]:
            p = out / f"{job['run']}__{sw}.flutter.npz"
            d = {"id": sw, "file": D.rel(p) if p.exists() else None}
            if p.exists():
                try:
                    arr, meta = flutterio.read(p)
                    st = meta["flutter"]["status"]
                    c = D.critical_shown(meta)          # M17: only under 'onset_found' / legacy (never beside V0 instability)
                    d.update({"status": st, "status_text": D.status_text(st, meta), "outcome": D.outcome_of(meta),   # M17 OI-86
                              "critical": None if c is None else {k: c[k] for k in ("V", "f_hz", "k", "branch")}})
                    d["compared_with_stored"] = _compare_stored(job["run"], sw, arr)
                    d = D.partial_of_ended_job(d, state)   # M17 (review C F5): an ended job's outcome takes precedence
                except (flutterio.ResultsFormatError, ValueError, OSError) as e:
                    d.update({"status": "unreadable", "status_text": f"result file unreadable: {e}"})
            else:
                st = state if state != "completed" else "missing"
                d.update({"status": st, "outcome": D.job_outcome(st if st != "missing" else "failed"),     # M17 OI-86
                          "status_text": D.status_text(st) if st != "missing" else
                          "no result written although the process exited normally (investigate)"})
            res.append(d)
        return res

    def recover(self) -> list[dict]:
        """Jobs recorded as 'running' by an earlier server process (the server stopped or crashed): the recorded process
        tree is terminated if it still exists (same PID AND same creation time), the job becomes 'interrupted' (not a
        stability result, never registered). Returns the recovered jobs."""
        b = _bounded()
        out = []
        for d in (self.jobs_dir, self.runs_dir):
            for f in sorted(d.glob("*/job.json")) if d.is_dir() else []:
                try:
                    job = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if job.get("state") not in ACTIVE_STATES or job.get("id") in self.jobs:
                    continue
                spid, screated = job.get("server_pid"), job.get("server_created_filetime")
                if spid and screated and b.alive(int(spid), int(screated)):
                    continue                           # its server is alive (e.g. another port): not ours (Vibe r8 F1)
                pid, created, nb = job.get("pid"), job.get("pid_created_filetime"), job.get("tree_not_before_filetime")
                tree = None
                if pid and created and b.alive(int(pid), int(created)):
                    tree = _kill_pid_tree(int(pid), int(created), int(nb or created))
                job.update({"state": "interrupted", "recovered_unix": time.time(), "tree": tree,
                            "sweeps": [{"id": s, "status": "interrupted", "status_text": D.status_text("interrupted")}
                                       for s in job.get("sweeps_requested", [])]})
                with self._lock:
                    self.jobs[job["id"]] = job
                    self._cancel[job["id"]] = threading.Event()
                self._save(job)
                out.append(dict(job))
        return out

    def _save(self, job):
        p = D.path_of(job["out_dir"]) / "job.json"
        tmp = p.with_name(".job.json.tmp")
        tmp.write_text(json.dumps({k: v for k, v in job.items() if k != "log_tail"}, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, p)                             # atomic (Vibe r8 F4)

    @staticmethod
    def _tail(p: Path, n: int = 4000) -> str:
        try:
            with open(p, "rb") as f:                   # the end only, never the whole (bounded) log (Vibe r8 F9)
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - n))
                b = f.read(n)
        except OSError:
            return ""
        return b.decode("utf-8", "replace")


def _kill_pid_tree(pid: int, created: int, not_before: int) -> dict:
    """kill_tree for a process of an EARLIER server (no Popen object): the same creation-time guard against PID reuse."""
    b = _bounded()
    pids = b.descendants(pid, not_before) + [pid]
    ct = {p: b.creation_time(p) for p in pids}
    ct[pid] = created
    for p in pids:
        b._terminate(p, ct[p])
    for _ in range(5):                                 # late descendants, as in bounded.kill_tree (Vibe r8 F3)
        late = [c for p in list(pids) for c in b.descendants(p, not_before) if c not in pids]
        if not late:
            break
        ct.update({c: b.creation_time(c) for c in late})
        for c in late:
            b._terminate(c, ct[c])
        pids = late + pids
    t0 = time.monotonic()
    while any(b.alive(p, ct[p]) for p in pids) and time.monotonic() - t0 < 10:
        time.sleep(0.2)
    return {"killed": pids, "survivors": [p for p in pids if b.alive(p, ct[p])]}


def _compare_stored(run_id: str, sweep_id: str, arrays: dict) -> dict:
    """Bitwise array comparison of a GUI-produced result with the stored M9.5 result (NaN = NaN)."""
    import numpy as np
    try:
        a, _ = D._read(D.results_path(run_id, sweep_id))
    except D.GuiDataError as e:
        return {"stored": None, "identical_arrays": None, "note": str(e)}
    same = set(a) == set(arrays) and all(np.array_equal(a[k], arrays[k], equal_nan=a[k].dtype.kind in "fc") for k in a)
    return {"stored": D.rel(D.results_path(run_id, sweep_id)), "identical_arrays": bool(same),
            "note": "all result arrays bitwise identical to the stored result file" if same else
                    "arrays differ from the stored result file (investigate before using)"}
