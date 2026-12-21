"""M10.2 controlled execution of a saved GUI project (orchestration only; the numerics are the unchanged M9.5 driver).

Three separate conditions must ALL hold before a project run starts:
  1. admissibility   - the saved project files are unchanged (artefact checksums) and the M9.5 gates accept the run
                       (flutterrun.prepare: case validation, coupling level 7, cache identity checks, acknowledgement
                       gates such as DLM_GEOMETRY_UNVERIFIED);
  2. acknowledgement - the user states at start time that the physical predictions are NOT verified
                       (``acknowledge_unverified``); the case-level acknowledgement of the M9.5 gate is not reused for
                       this, and neither is ever read as permission to compute;
  3. authorisation   - when aerodynamic matrices are missing, an explicit ``authorize_compute`` for EXACTLY the
                       displayed plan: the request carries the plan hash, and the server recomputes it at start. Any
                       change of a project file, the plan (e.g. a matrix appearing in / vanishing from the store), the
                       budget or the numerical code (src/ and tools/aerocase/ tree hashes) makes the authorisation
                       stale (STALE_AUTHORIZATION).

Execution: the project files are copied byte-identically into work/gui_runs/<job id>/ (the same folder depth as
cases/gui_projects/<id>/, so every relative path and checksum stays valid), an authorised run file is written there
(compute allowed only if matrices are missing, max_estimated_wall_s = the authorised wall-clock budget; the driver's
--authorize-dlm over-budget switch is NEVER used), the staged plan is re-derived and must equal the authorised one, and
`tools/aerocase/run_flutter.py run` is started under the bounded JobManager (tools/gui/jobs.py). Missing Q_ss are
computed by the M9.5 driver into its write-once store; GAF and p-k are the M9.5 driver's.

Registration: only a COMPLETED job whose every requested sweep has a readable, checksum-verified results file that
names the staged authorised run file (id and the sha256 recorded at staging) AND a completed analysis (M17, OI-86: the
explicit outcome of tools/aerocase/outcome.py is one of REGISTRABLE, i.e. conclusive, inconclusive or not converged; a
numerical failure or an unsupported configuration is never registered) is registered (registered.json written
atomically, with the outcome of every sweep and an overall ``conclusive`` flag; an inconclusive or not-converged result is
registered so that it can be inspected, and is labelled as such everywhere, never as "no onset"); the results then appear in
the Results workspace as family 'gui_project' - NOT validated. The M9.5 CLI exits 0 also when a sweep ends
aborted_error / aborted_k_range / rejected_k_range, so the sweep status is checked here (Vibe r8 F2). Aborted / failed /
cancelled / interrupted jobs are never registered and never read as stable. A GUI timeout is containment of OI-59, not a
numerical correction.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path, PurePosixPath

from . import data as D
from . import prep as PREP
from .jobs import JobError

ROOT = D.ROOT
PLAN_SCHEMA = "aerocase-gui-execution-plan/1"
OPEN_LIMITATIONS = ("OI-57", "OI-58", "OI-59", "OI-60")
CONCLUSIVE = ("flutter_onset_found", "no_onset_in_sweep")      # legacy statuses of a COMPLETED analysis (not a conclusion)
#: M17 (OI-86): outcomes whose result files may be registered (the analysis completed; conclusive or explicitly not)
#: M17 (Codex review C F7): reasons that mean the file contradicts itself: such a result is never registered
INTEGRITY_REASONS = ("STORED_OUTCOME_MISMATCH", "STORED_OUTCOME_MALFORMED", "ASSESSMENT_MALFORMED", "ASSESSMENT_CONTRADICTORY")
REGISTRABLE = ("onset_found", "no_onset_in_resolved_sweep", "unstable_at_sweep_start", "inconclusive", "not_converged")


class ExecError(ValueError):
    def __init__(self, code: str, message: str, problems: list | None = None):
        self.code = code
        self.problems = problems or []
        super().__init__(f"{code}: {message}")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _canon(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


# ------------------------------------------------------------------------------------------------ project
def load_project(rel: str) -> tuple[dict, Path, Path]:
    """(project document, project folder, project file) of a SAVED GUI project (cases/gui_projects/<id>/)."""
    p = D.path_of(str(rel)).resolve()
    proj = PREP.PROJECTS_DIR.resolve()
    if proj not in p.parents or p.parent.parent != proj or not p.name.endswith(".project.json") or not p.is_file():
        raise ExecError("NOT_A_SAVED_PROJECT", f"{rel!r} is not cases/gui_projects/<id>/<id>.project.json (save the project first)")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("schema") != PREP.SCHEMA:
        raise ExecError("NOT_A_SAVED_PROJECT", f"{rel!r} is not a GUI project file")
    pid = doc["recipe"]["id"]
    if p.name != f"{pid}.project.json" or p.parent.name != pid:
        raise ExecError("NOT_A_SAVED_PROJECT", "project id, folder and file name disagree")
    return doc, p.parent, p


def project_files(doc: dict, folder: Path) -> tuple[dict, list]:
    """{file name: sha256} of every project document (the project file itself excluded) and the integrity problems:
    a recorded artefact that is missing or changed since the save."""
    files, problems = {}, []
    for f in sorted(folder.iterdir()):
        if f.is_file() and not f.name.endswith(".project.json"):
            files[f.name] = _sha(f)
    for name, sha in sorted((doc.get("artefacts") or {}).items()):
        if name not in files:
            problems.append({"code": "ARTEFACT_MISSING", "where": name, "message": "saved artefact missing"})
        elif files[name] != sha:
            problems.append({"code": "ARTEFACT_CHANGED", "where": name, "message": "file differs from the saved checksum"})
    return files, problems


def _numerics_identity() -> dict:
    """Code identity bound into the plan hash: the source trees and the numerical environment (Vibe r8 F12)."""
    import platform

    import numpy
    import scipy
    from aerocase.flutterrun import src_tree_sha256, tools_sha256
    return {"src_tree_sha256": src_tree_sha256(), "tools_aerocase_sha256": tools_sha256(),
            "python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__}


def _comparable_plan(plan: dict) -> dict:
    """The plan without the fields that legitimately differ between the saved run file and the authorised copy."""
    p = json.loads(json.dumps(plan, default=str))
    p.pop("run", None)
    p.pop("case", None)
    p.pop("compute", None)
    p.pop("stages", None)
    p["coupling"] = {k: v for k, v in p.get("coupling", {}).items() if k != "source"}
    return p


# ------------------------------------------------------------------------------------------------ plan
def execution_plan(rel: str, budget_s) -> dict:
    """Stages 1-2 of the M9.5 driver for a saved project plus everything the authorisation dialog shows. No numerical
    work, no file written. Returns {"admissible", "plan_hash", "confirmation", ...}."""
    from aerocase.flutterrun import RunError, plan_text, prepare
    from .jobs import JobManager
    budget_s = JobManager.check_timeout(budget_s)
    doc, folder, pfile = load_project(rel)
    pid = doc["recipe"]["id"]
    files, problems = project_files(doc, folder)
    run_file = folder / f"{pid}.run.json"
    base = {"schema": PLAN_SCHEMA, "project": D.rel(pfile), "project_id": pid, "budget_s": budget_s, "files": files,
            "project_file_sha256": _sha(pfile), "numerics": _numerics_identity()}
    if run_file.name not in files:
        problems.append({"code": "NO_RUN_FILE", "where": run_file.name, "message": "the project has no analysis (run file); "
                         "enable Analysis, then Save"})
    if problems:
        return dict(base, admissible=False, problems=problems, plan_hash=None,
                    reason="the saved project is incomplete or was modified after saving: save it again")
    try:
        prep = prepare(run_file)
    except RunError as e:
        return dict(base, admissible=False, problems=json.loads(json.dumps(e.problems, default=str)), plan_hash=None,
                    reason="rejected by the checks before execution (validation, coupling, acknowledgement or cache identity)")
    plan = json.loads(json.dumps(prep.plan, default=str))
    cp = plan["compute"]
    missing = cp["missing"]
    est = [m["estimate"] for m in plan["aero_matrices"] if m["provider"] == "missing"]
    reuse = [m for m in plan["aero_matrices"] if m["provider"] != "missing"]
    wall = float(sum(e["wall_s"] for e in est))
    conf = {
        "case": {"id": pid, "title": doc["recipe"].get("title"), "project_file": D.rel(pfile), "saved_utc": doc.get("saved_utc"),
                 "saved_commit": doc.get("commit"), "case_file": plan["case"], "case_status": plan["case_status"]},
        "solver_steps": ([f"DLM: {e['n_cases']} AIC assemblies + solutions of n = {e['n_panels']} panels for M {m}"
                          for m, e in zip(missing, est)] +
                         [f"GAF: Q_hh = Phi^T Q_ss Phi for M {sorted({s['mach'] for s in plan['sweeps']})} (saved coupling "
                          f"{plan['coupling']['method']}, level 7 {plan['coupling']['level7']})",
                          f"p-k: {len(plan['sweeps'])} sweep(s) with the flutter driver (tracking settings of the case)"]),
        "missing_matrices": missing,
        "reused_matrices": [{"mach": m["mach"], "provider": m["provider"], "path": m.get("path")} for m in reuse],
        "estimate": {"wall_s": wall, "aic_bytes_max": max((e["aic_bytes"] for e in est), default=0),
                     "peak_bytes_estimate_max": max((e["peak_bytes_estimate"] for e in est), default=0),
                     "basis": "cost model (aeromatrix.estimate): an estimate, not a guaranteed runtime"},
        "new_cache_entries": ([{"store": D.rel((folder / cp["store"]).resolve()) if cp["store"] else None,
                                "identifier": m["identifier"], "mach": m["mach"]}
                               for m in plan["aero_matrices"] if m["provider"] == "missing"]),
        "verification": {"flutter_executable": plan["flutter_executable"], "validated": False,
                         "statement": "NOT validated: a computed flutter result of this project is a numerical prediction "
                                      "of an unverified case, not a validated value"},
        "open_limitations": D.open_issue_rows(list(OPEN_LIMITATIONS)) + [
            {"id": "GUI-TIMEOUT", "title": "a wall-clock limit contains OI-59 (p-k root-tracking collapse); it is not a "
                                           "numerical correction - an aborted sweep is inconclusive"}],
        "output": f"work/gui_runs/<job id>/ (Git-ignored; registered in the Results workspace only after a completed, verified run)",
        "budget_s": budget_s,
        "over_budget": bool(missing) and wall > budget_s,
        "needs_compute_authorization": bool(missing),
    }
    out = dict(base, admissible=True, plan=plan, plan_text=plan_text(prep), confirmation=conf, problems=[])
    out["plan_hash"] = hashlib.sha256(_canon({k: out[k] for k in ("schema", "project", "project_id", "budget_s", "files",
                                                                   "project_file_sha256", "numerics", "plan")})).hexdigest()
    return out


# ------------------------------------------------------------------------------------------------ start
def start(jm, rel: str, plan_hash: str, budget_s, authorize_compute: bool = False, acknowledge_unverified: bool = False) -> dict:
    """Start an authorised project run (see the module docstring for the three conditions)."""
    if acknowledge_unverified is not True:
        raise ExecError("UNVERIFIED_NOT_ACKNOWLEDGED", "confirm that the results of this run are NOT validated predictions")
    ep = execution_plan(rel, budget_s)
    if not ep["admissible"]:
        raise ExecError("NOT_ADMISSIBLE", ep.get("reason", "rejected"), ep["problems"])
    if not isinstance(plan_hash, str) or plan_hash != ep["plan_hash"]:
        raise ExecError("STALE_AUTHORIZATION", "the plan, a project file, the budget or the numerical code changed since the "
                        "plan was shown: review the new plan and authorise again")
    conf = ep["confirmation"]
    if conf["needs_compute_authorization"] and authorize_compute is not True:
        raise ExecError("COMPUTE_NOT_AUTHORIZED", f"aerodynamic matrices missing for M {conf['missing_matrices']}: the DLM "
                        "computation needs your explicit authorisation")
    if conf["over_budget"]:
        raise ExecError("OVER_BUDGET", f"estimated {conf['estimate']['wall_s']:.0f} s exceeds the authorised budget "
                        f"{ep['budget_s']:.0f} s")
    doc, folder, pfile = load_project(rel)
    pid = doc["recipe"]["id"]
    authorization = {"plan_hash": ep["plan_hash"], "budget_s": ep["budget_s"], "authorize_compute": bool(authorize_compute),
                     "acknowledge_unverified": True, "missing_matrices": conf["missing_matrices"],
                     "estimated_wall_s": conf["estimate"]["wall_s"], "authorized_unix": time.time(),
                     "scope": "this plan hash only; any change of project files, plan, budget or numerical code invalidates it"}

    def prepare_job(jid: str) -> dict:
        out = jm.runs_dir / jid
        if len(PurePosixPath(D.rel(out)).parts) != len(PurePosixPath(D.rel(folder)).parts):   # both in the workspace
            raise JobError("STAGING_DEPTH", "the staging folder must have the project folder's depth (relative paths)")
        out.mkdir(parents=True, exist_ok=False)
        try:
            return _stage(jm, ep, folder, pid, jid, out, authorization)
        except BaseException:
            shutil.rmtree(out, ignore_errors=True)
            raise

    return jm.start_custom(prepare_job, ep["budget_s"])


def _stage(jm, ep: dict, folder: Path, pid: str, jid: str, out: Path, authorization: dict) -> dict:
    from aerocase.flutterrun import RunError, prepare
    for name, sha in ep["files"].items():                       # byte-identical copies, verified
        shutil.copyfile(folder / name, out / name)
        if _sha(out / name) != sha:
            raise JobError("STAGING_COPY", f"{name}: copy differs from the authorised file")
    run = json.loads((folder / f"{pid}.run.json").read_text(encoding="utf-8"))
    run_id = "g_" + pid.replace("-", "_") + "__" + jid.replace("-", "_")
    missing = ep["confirmation"]["missing_matrices"]
    run["id"] = run_id
    run["description"] = (f"AUTHORISED GUI execution of project {pid} (job {jid}, plan {ep['plan_hash'][:16]}). "
                          "NOT validated.")
    run["aero_matrices"]["compute"] = {"allowed": bool(missing), "max_estimated_wall_s": float(ep["budget_s"])}
    run["output"]["dir"] = "."
    rf = out / f"{run_id}.run.json"
    rf.write_text(json.dumps(run, indent=1), encoding="utf-8")
    staged_sha = _sha(rf)
    try:
        prep = prepare(rf)
    except RunError as e:
        raise JobError("STAGING_REJECTED", "; ".join(f"{p['code']}: {p['message']}" for p in e.problems)) from None
    if _comparable_plan(prep.plan) != _comparable_plan(ep["plan"]):
        raise JobError("STAGING_MISMATCH", "the staged run plans differently from the authorised plan: not started")
    if _sha(rf) != staged_sha:
        raise JobError("STAGING_COPY", "the staged run file changed during staging")
    (out / "authorization.json").write_text(json.dumps(dict(authorization, job_id=jid, run_id=run_id,
                                                            staged_run_sha256=staged_sha), indent=1), encoding="utf-8")
    argv = jm.project_argv_for(rf, out)
    job = {"kind": "project_run", "project": ep["project"], "project_id": pid, "run": run_id, "run_file": D.rel(rf),
           "staged_run_sha256": staged_sha, "sweeps_requested": run["sweeps"], "authorization": authorization}
    return {"out": out, "argv": argv, "job": job, "finish": finish}


# ------------------------------------------------------------------------------------------------ completion
def finish(job: dict, out: Path, state: str) -> tuple[list, dict]:
    """Per-sweep outcome and, for a completed job with every result present and verified, the atomic registration."""
    from aerocase import flutterio
    sweeps, ok = [], state == "completed"
    results = {}
    for sw in job["sweeps_requested"]:
        p = out / f"{job['run']}__{sw}.flutter.npz"
        d = {"id": sw, "file": D.rel(p) if p.exists() else None}
        if p.exists():
            try:
                _arr, meta = flutterio.read(p)                  # array checksums verified
                run_sha = job["staged_run_sha256"]              # recorded at staging (Vibe r8 F10)
                if _sha(D.path_of(job["run_file"])) != run_sha:
                    raise D.GuiDataError("PROVENANCE", "the staged run file changed after staging")
                if meta["run"].get("id") != job["run"] or meta["run"].get("sha256") != run_sha:
                    raise D.GuiDataError("PROVENANCE", f"result names run {meta['run'].get('id')!r} / sha256 "
                                         f"{str(meta['run'].get('sha256'))[:12]}..., not the staged authorised run file")
                st = meta["flutter"]["status"]
                oc = D.outcome_of(meta)                         # M17 (OI-86): the explicit outcome, never the bare status
                c = D.critical_shown(meta, oc) if st == "flutter_onset_found" else None   # M17: not beside V0 instability
                d.update({"status": st, "status_text": D.status_text(st, meta), "critical": c, "outcome": oc,
                          "aero_matrix": {k: meta["aerodynamics"]["aero_matrix"].get(k) for k in ("provider", "identifier")}})
                results[sw] = {"file": p.name, "sha256": _sha(p), "status": st, "outcome": oc["outcome"],
                               "conclusive": oc.get("conclusive") is True, "headline": oc.get("headline"),
                               "reasons": list(oc.get("reasons") or []),
                               "aero_matrix_provider": d["aero_matrix"]["provider"]}
                integrity = [r for r in oc.get("reasons") or [] if r in INTEGRITY_REASONS]
                if integrity:                                   # review C F7: an integrity flag is never registered
                    d["status_text"] = f"NOT REGISTERED: result file integrity ({', '.join(integrity)}) | {d['status_text']}"
                if st not in CONCLUSIVE or oc["outcome"] not in REGISTRABLE or integrity:   # Vibe r8 F2; M17
                    ok = False
                d = D.partial_of_ended_job(d, state)            # review C F5: an ended job's outcome takes precedence
            except (flutterio.ResultsFormatError, D.GuiDataError, ValueError, OSError, KeyError) as e:
                d.update({"status": "unreadable", "status_text": f"result file unreadable / inconsistent: {e}"})
                ok = False
        else:
            st = state if state != "completed" else "missing"
            d.update({"status": st, "outcome": D.job_outcome(st if st != "missing" else "failed"),
                      "status_text": D.status_text(st) if st != "missing" else
                      "no result written although the process exited normally (not registered; investigate)"})
            ok = False
        sweeps.append(d)
    if not ok:
        bad = [f"{d['id']}: {d['status']}" + (f" ({', '.join((d.get('outcome') or {}).get('reasons') or [])})"
                                               if (d.get("outcome") or {}).get("reasons") else "")
               for d in sweeps if d.get("status") not in CONCLUSIVE
               or (d.get("outcome") or {}).get("outcome") not in REGISTRABLE
               or set((d.get("outcome") or {}).get("reasons") or []) & set(INTEGRITY_REASONS)]
        why = (f"job {state}: never registered (inconclusive, not a stability result)" if state != "completed" else
               f"not registered: sweep(s) without a conclusive, verified result ({'; '.join(bad)})")
        return sweeps, {"registered": False, "registration_note": why}
    reg = {"schema": D.REGISTRATION_SCHEMA, "run_id": job["run"], "run_file": Path(job["run_file"]).name,
           "job_id": job["id"], "project": job["project"], "project_id": job["project_id"],
           "authorization": job["authorization"], "results": results,
           "staged_files": {f.name: _sha(f) for f in sorted(out.iterdir())
                            if f.is_file() and f.suffix in (".json", ".npz") and not f.name.endswith(".flutter.npz")
                            and f.name not in ("job.json", "registered.json")},
           "registered_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "validated": False,
           "conclusive": all(r["conclusive"] for r in results.values()),
           "label": "GUI project result - NOT VALIDATED"}
    if not reg["conclusive"]:
        reg["label"] += " - NOT CONCLUSIVE (" + "; ".join(f"{k}: {v['headline']}" for k, v in results.items()) + ")"
    tmp = out / ".registered.json.tmp"
    tmp.write_text(json.dumps(reg, indent=1), encoding="utf-8")
    os.replace(tmp, out / "registered.json")                   # atomic: the catalogue sees all of it or nothing
    if not reg["conclusive"]:
        return sweeps, {"registered": True, "conclusive": False, "registration_note":
                        f"registered as {job['run']} for inspection: NOT a conclusive stability result ("
                        + "; ".join(f"{k}: {v['headline']}" for k, v in results.items()) + ")"}
    return sweeps, {"registered": True, "conclusive": True, "registration_note": f"registered as {job['run']} (Results workspace)"}
