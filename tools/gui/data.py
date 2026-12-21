"""M10 GUI data layer: read-only views of the existing project records for the local GUI (no numerical solver runs).

Sources (all existing, verified records; nothing is generated or interpolated in time or velocity):
  cases/flutter_runs/*.run.json              M9.5 run files (the catalogue of executable cases)
  cases/**/*.case.json                       M9.1/M9.2 case files (provenance, scope notes)
  M9.4 coupling specs -> aerocase.coupling   interface field (points, w per mode), IPS / IPS-R spline, DLM panel mesh,
                                             quality checks and capability ladder (rebuilt in memory, < 1 s, no DLM)
  results/m9_5/**/*.flutter.npz              M9.5 results (aerocase-flutter-results/1; array checksums verified on read)
  results/m9_5/regression/m9_5_agard_regression.json   generic chain vs frozen predictions (pass / failed criteria)
  viewer/data/explorer_dataset_v2.json       TN D-1616 Table II experimental flutter points (EXP) and the frozen
                                             M3b / M7 flutter predictions (CAL-chain results), as built in M8.5
  docs/open_issues.md                        open-issue summary rows (read live)
  gui/status.json                            project status / deviations shown in the GUI (with record pointers)

Displayed derived quantities are exact linear post-processing of stored values:
  * structural interface shape of an aeroelastic eigenvector: w(points) = W[:, modes] x   (W = interface field w)
  * aerodynamic-mesh shape: w(nodes) = H_nodes Phi_s x, H_nodes = the coupling spline evaluated at the panel nodes
    (the same IPS / IPS-R interpolant the coupling uses for H_j, H_l; display only, never fed back to a solver)
  * participation |x_i|^2 / sum |x|^2 (unit modal mass), GAF magnitude |Q_ij| and phase atan2(Im, Re) [deg]
  * display triangulation of the interface points (Delaunay in the aerodynamic plane, triangles whose centroid lies
    outside the aerodynamic planform removed); labelled as a display aid, not the FE mesh.
Conventions (CLAUDE.md §3): SI, x aft, y outboard, z up; e^{+i omega t}; p = omega (gamma + i), g = 2 gamma;
f = Im p / 2 pi; k = omega b_ref / V. Animation: u(theta) = Re[z e^{i theta}].
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "tools", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from gui import workspace as WS  # noqa: E402  (M10.4: read-only application tree vs writable workspace)
from gui import examples as XL  # noqa: E402  (M11: workspace copies of library examples)

WORKSPACE = WS.WORKSPACE
RUNS_DIR = ROOT / "cases" / "flutter_runs"
GUI_RUNS_DIR = WORKSPACE / "work" / "gui_runs"            # M10.2: authorised GUI-project runs (registered ones are listed)
REGISTRATION_SCHEMA = "aerocase-gui-run-registration/1"
STATUS = ROOT / "gui" / "status.json"
EXPLORER_V2 = ROOT / "viewer" / "data" / "explorer_dataset_v2.json"
REGRESSION = ROOT / "results" / "m9_5" / "regression" / "m9_5_agard_regression.json"
OPEN_ISSUES = ROOT / "docs" / "open_issues.md"
AGARD_RUN = re.compile(r"^agard445_6_([RAB])$")


class GuiDataError(ValueError):
    """A request the data layer refuses (unknown identifier, missing file, failed integrity check)."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


# ------------------------------------------------------------------------------------------------ JSON helpers
def jnum(v):
    """Finite float or None (JSON has no NaN / inf)."""
    v = float(v)
    return v if math.isfinite(v) else None


def jarr(a) -> list:
    """Real array -> nested lists with NaN / inf -> None."""
    a = np.asarray(a)
    if a.dtype.kind == "b":
        return a.tolist()
    if a.dtype.kind in "iu":
        return a.astype(int).tolist()
    if a.dtype.kind in "US":
        return a.astype(str).tolist()
    f = a.astype(float)
    out = f.astype(object)
    out[~np.isfinite(f)] = None
    return out.tolist()


def jcomplex(a) -> dict:
    """Complex array -> {"re": ..., "im": ...} (NaN -> None)."""
    a = np.asarray(a, complex)
    return {"re": jarr(a.real), "im": jarr(a.imag)}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p: Path) -> str:
    """Repository-relative identifier of an application or workspace file (workspace.rel_of)."""
    return WS.rel_of(p)


def path_of(r: str) -> Path:
    """Inverse of rel: work/ and cases/gui_projects/ name workspace files, everything else application files."""
    return WS.path_of(r)


def _mtime_key(*paths) -> tuple:
    return tuple((str(p), Path(p).stat().st_mtime_ns) for p in paths if Path(p).exists())


# ------------------------------------------------------------------------------------------------ catalogue
def _file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def gui_run_registrations() -> dict[str, dict]:
    """Registered GUI-project runs (M10.2): {run id: registration record + "_run_path"}. A run folder is listed only
    after its registration marker was written atomically by tools/gui/execution.py (completed, verified results), its
    run file is a bare name in that folder and every staged input still has the SHA-256 recorded at registration (a
    changed or tampered workspace file removes the run from the catalogue; M10.4 review B F1/F2)."""
    out = {}
    for f in sorted(GUI_RUNS_DIR.glob("*/registered.json")) if GUI_RUNS_DIR.is_dir() else []:
        try:
            reg = json.loads(f.read_text(encoding="utf-8"))
            if reg.get("schema") != REGISTRATION_SCHEMA:
                continue
            name = reg["run_file"]
            if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
                continue                                        # a bare file name in its own folder only (M10.4 B F2)
            rp = f.parent / name
            staged = reg.get("staged_files")
            if not isinstance(staged, dict) or name not in staged or any(
                    Path(n).name != n or _file_sha256(f.parent / n) != h for n, h in staged.items()):
                continue                                        # staged inputs changed since registration (B F1)
            run = json.loads(rp.read_text(encoding="utf-8"))
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if run.get("id") == reg.get("run_id") and isinstance(reg.get("run_id"), str):
            out[reg["run_id"]] = dict(reg, _run_path=rp)
    return out


def run_files() -> dict[str, Path]:
    out = dict(XL.copied_runs())                       # M11: example copies in the workspace (lowest precedence)
    out.update({rid: reg["_run_path"] for rid, reg in gui_run_registrations().items()})
    for p in sorted(RUNS_DIR.glob("*.run.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if d.get("schema") == "aerocase-flutter-run/1" and isinstance(d.get("id"), str):
            out[d["id"]] = p
    return out


def _run(run_id: str) -> tuple[dict, Path]:
    files = run_files()
    if run_id not in files:
        raise GuiDataError("UNKNOWN_RUN", f"{run_id!r} is not a run file in {rel(RUNS_DIR)}")
    from aerocase.flutterrun import load_run
    run, _ = load_run(files[run_id])
    return run, files[run_id]


def _resolve(run_path: Path, p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else (run_path.parent / q).resolve()


def results_path(run_id: str, sweep_id: str) -> Path:
    run, rp = _run(run_id)
    if sweep_id not in run["sweeps"]:
        raise GuiDataError("UNKNOWN_SWEEP", f"{sweep_id!r} is not a sweep of run {run_id!r}")
    return _resolve(rp, run["output"]["dir"]) / f"{run_id}__{sweep_id}.flutter.npz"


def family(run_id: str, case_kind: str | None) -> str:
    """'agard' for the AGARD 445.6 benchmark runs, 'gui_project' for registered GUI-project runs (M10.2), 'example' for
    runs of workspace copies of library examples (M11), 'synthetic' for everything else (never presented as a benchmark)."""
    if run_id in gui_run_registrations():
        return "gui_project"
    ex = XL.copied_runs()
    if run_id in ex and run_files().get(run_id) == ex[run_id]:   # not shadowed by a repository / GUI-project run
        return "example"                                 # M11: copy of a library example (never a benchmark result)
    return "agard" if AGARD_RUN.match(run_id) and case_kind == "benchmark" else "synthetic"


def catalog() -> dict:
    items = []
    for rid, rp in run_files().items():
        run = json.loads(rp.read_text(encoding="utf-8"))
        cp = _resolve(rp, run["case"])
        try:
            case = json.loads(cp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            case = {}
        kind = case.get("case", {}).get("kind")
        sweeps = []
        for sw in run["sweeps"]:
            p = _resolve(rp, run["output"]["dir"]) / f"{rid}__{sw}.flutter.npz"
            entry = {"id": sw, "results": rel(p), "available": p.exists()}
            if p.exists():
                try:
                    meta = _read(p)[1]
                    c = critical_shown(meta)
                    entry.update({"mach": meta["flight_condition"]["mach"], "rho": meta["flight_condition"].get("rho_kg_m3"),
                                  "status": meta["flutter"]["status"],
                                  "status_text": status_text(meta["flutter"]["status"], meta),
                                  "outcome": outcome_of(meta),
                                  "classification": classify(rid, sw, meta),
                                  "critical": c,
                                  "references": references(rid, meta)})
                except GuiDataError as e:
                    entry.update({"available": False, "error": str(e)})
            sweeps.append(entry)
        m = AGARD_RUN.match(rid)
        items.append({"id": rid, "run_file": rel(rp), "description": run.get("description", ""),
                      "case": rel(cp), "case_id": case.get("case", {}).get("id"), "case_title": case.get("case", {}).get("title"),
                      "case_kind": kind, "family": family(rid, kind), "model": m.group(1) if m else None, "sweeps": sweeps})
    order = {"agard": 0, "example": 1, "synthetic": 2, "gui_project": 3}
    items.sort(key=lambda d: (order[d["family"]], d["id"]))
    return {"projects": items, "status": status()}


# ------------------------------------------------------------------------------------------------ status / issues
def open_issue_rows(ids: list[str]) -> list[dict]:
    """Summary-table rows of docs/open_issues.md for the given identifiers (first definition wins).

    M18.0: a tree without the register (the public source repository) lists no rows when none are asked for; an
    identifier that IS asked for is never dropped silently: it is shown with the state UNKNOWN."""
    if not ids:
        return []
    if not OPEN_ISSUES.exists():
        return [{"id": i, "priority": "-", "area": "-", "title": "open-issue register not present in this tree",
                 "status": "UNKNOWN (docs/open_issues.md absent)", "state": "UNKNOWN"} for i in ids]
    rows, seen = [], set()
    for line in OPEN_ISSUES.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\| (OI-\d+) \| (P\d) \| ([^|]+) \| (.+?) \| (.+) \|\s*$", line)
        if m and m.group(1) in ids and m.group(1) not in seen:
            seen.add(m.group(1))
            st = re.sub(r"\*\*", "", m.group(5)).strip()
            rows.append({"id": m.group(1), "priority": m.group(2), "area": m.group(3).strip(),
                         "title": re.sub(r"`", "", m.group(4)).strip(), "status": st,
                         "state": "CLOSED" if st.startswith("CLOSED") else "BOUNDED" if st.startswith("BOUNDED") else "OPEN"})
    rows.sort(key=lambda r: ids.index(r["id"]))
    return rows


def status() -> dict:
    s = json.loads(STATUS.read_text(encoding="utf-8"))
    s["open_issues"] = open_issue_rows(s["open_issues_shown"])
    return s


# ------------------------------------------------------------------------------------------------ results
@functools.lru_cache(maxsize=32)
def _read_cached(path: str, key: tuple):
    from aerocase import flutterio
    try:
        return flutterio.read(path)
    except (flutterio.ResultsFormatError, ValueError, OSError) as e:
        raise GuiDataError("RESULTS_INVALID", f"{rel(Path(path))}: {e}") from None


def _read(p: Path):
    if not Path(p).exists():
        raise GuiDataError("RESULTS_MISSING", f"{rel(p)} does not exist")
    return _read_cached(str(p), _mtime_key(p))


@functools.lru_cache(maxsize=4)
def _json_cached(path: str, key: tuple):
    return json.loads(Path(path).read_text(encoding="utf-8")) if key else {}


def _regression():
    """M9.5 regression record (re-read when the file changes; Vibe r6 D2)."""
    return _json_cached(str(REGRESSION), _mtime_key(REGRESSION))


def _explorer():
    """Explorer dataset v2 (EXP points, frozen predictions; re-read when the file changes)."""
    return _json_cached(str(EXPLORER_V2), _mtime_key(EXPLORER_V2))


def critical_of(meta: dict) -> dict | None:
    """The critical flutter point, only for status flutter_onset_found (Vibe r6 D4).

    A stored critical point under any other status is an inconsistent file: it is refused, never displayed as flutter.
    """
    c, st = meta["flutter"].get("critical"), meta["flutter"]["status"]
    if c is None:
        return None
    if st != "flutter_onset_found":
        raise GuiDataError("RESULTS_INCONSISTENT", f"critical point stored with status {st!r}")
    return {"V": jnum(c["V"]), "f_hz": jnum(c["f_hz"]), "k": jnum(c["k"]), "branch": c["branch"]}


def critical_shown(meta: dict, oc: dict | None = None) -> dict | None:
    """M17: the critical point as presented (job panel, results and comparison tables, EXP error, plots).

    The stored point is the legacy first g = 0 crossing of a tracked root. It is presented as the critical point only
    when it IS the assessed onset (aerocase.outcome.critical_role "assessed_onset": conclusive onset_found of kind
    flutter, refined, at this speed), or for a legacy file (labelled NOT ASSESSED, unchanged display). Otherwise it is
    a tracked crossing only: its candidate is relabelled (``candidate_relevance``) and keeps its numbers and mode.
    Found in the M17 installed acceptance (rho 1: crossing at 311.8 m/s beside ALREADY UNSTABLE AT V0); Codex review C
    F1-F4.
    """
    from aerocase import outcome as O
    c = critical_of(meta)
    if c is None:
        return None
    return c if O.critical_role(meta, oc if oc is not None else outcome_of(meta)) in ("assessed_onset", "legacy") else None


#: the project's neutrality rule (formulation section 4.5; flutter3d / flutterrun G_NOISE): |g| <= 1e-9 is neutral
G_NOISE = 1e-9


def _unstable_v_neutral(a) -> list:
    """M17: velocities whose stability record is unstable under the rule the outcome uses (flutterrun.assess_instability
    rec_unstable): an oscillatory root with g > G_NOISE, or the exact static count > 0. The stored ``stab_unstable``
    (stability.py, strict sign) also flags numerically neutral roots (0 < g <= 1e-9, e.g. the inert in-plane mode)."""
    V, osc, g, st = a["stab_V"], a["pk_oscillatory"], a["pk_g"], a["stab_static_unstable"]
    if osc.shape[-1] != V.shape[0]:
        return []
    with np.errstate(invalid="ignore"):
        flutter = np.any(osc & (np.nan_to_num(g, nan=-np.inf) > G_NOISE), axis=0)
    return [float(v) for v, u in zip(V, flutter | (st > 0)) if u]


def _crit_role(meta: dict) -> str | None:
    from aerocase import outcome as O
    return O.critical_role(meta, outcome_of(meta))


def shown_candidates(meta: dict) -> list:
    """The stored g = 0 crossings with their DISPLAYED relevance (aerocase.outcome.candidate_relevance): a crossing that
    is not the assessed onset is never labelled 'critical'; the stored label is kept as ``stored_relevance``."""
    from aerocase import outcome as O
    role = _crit_role(meta)
    out = []
    for c in meta["flutter"].get("candidates") or []:
        rel = O.candidate_relevance(str(c.get("relevance", "")), role)
        out.append(dict(c, relevance=rel, stored_relevance=c.get("relevance")) if rel != c.get("relevance") else c)
    return out


def classify(run_id: str, sweep_id: str, meta: dict) -> dict:
    """Result class shown next to every result. Synthetic / unverified-dependency runs are never 'benchmark'.

    Returns {"class", "label", "verification", "deviations"}; class in
    benchmark_validation | benchmark_extended | benchmark_other | synthetic_demo.
    """
    kind = meta.get("case", {}).get("kind")
    scope = meta.get("scope", {}).get("state_scope")
    lvl8 = next((l.get("status") for l in meta.get("capability", []) if l.get("level") == 8), None)
    fam = family(run_id, kind)
    if fam == "gui_project":
        cls, label = "gui_project_unverified", ("GUI project result - NOT VALIDATED (user-defined case; no reference flutter "
                                                 "speed; agreement with AGARD values would not be a validation)")
    elif fam != "agard" or lvl8 == "available_unverified":
        cls, label = "synthetic_demo", "Synthetic integration demonstration - NOT VALIDATED (no reference flutter speed exists)"
    elif scope == "validation":
        cls, label = "benchmark_validation", ("AGARD 445.6 validation condition - linear DLM / p-k prediction; "
                                              "compared with TN D-1616 Table II (EXP) separately")
    elif scope == "extended":
        cls, label = "benchmark_extended", "AGARD 445.6 extended comparison (M 0.901) - NOT validated"
    else:
        cls, label = "benchmark_other", f"AGARD 445.6, flight-state scope {scope!r}"
    ver, devs = None, []
    m = AGARD_RUN.match(run_id)
    if m and fam == "agard":
        key = f"{m.group(1)}|{meta['flight_condition']['mach']}"
        reg = _regression()
        c = reg.get("cases", {}).get(key)
        failed = reg.get("failed_preregistered_criteria", {}).get(key, [])
        if c is not None:
            ver = {"key": key, "pass": not failed, "failed_criteria": failed,
                   "statement": ("the generic flutter chain reproduces the frozen prediction (all preregistered criteria pass)"
                                 if not failed else f"regression vs the frozen prediction: preregistered criteria {failed} fail (recorded deviation)"),
                   "record": rel(REGRESSION)}
    st = json.loads(STATUS.read_text(encoding="utf-8"))
    for d in st["deviations"]:
        if f"{run_id}|{sweep_id}" in d["applies_to"]:
            devs.append({"id": d["id"], "title": d["title"], "detail": d["detail"], "record": d["record"]})
    return {"class": cls, "label": label, "verification": ver, "deviations": devs, "flutter_executable": lvl8}


STATUS_TEXT = {
    "flutter_onset_found": "Flutter onset found in the sweep (first g = 0 crossing from - to + of a converged oscillatory root)",
    "no_onset_in_sweep": ("No flutter onset inside the analysed velocity range. This is NOT a stability statement outside the "
                          "range, and real-root (divergence) instability is reported separately"),
    "aborted_error": "ABORTED (solver error) - not a stability result",
    "aborted_k_range": "ABORTED (reduced frequency outside the tabulated GAF range) - not a stability result",
    "rejected_k_range": "REJECTED before execution (k range) - not a stability result",
    "aborted_timeout": "ABORTED (wall-clock limit) - not a stability result",
    "cancelled": "CANCELLED by the user - not a stability result",
    "interrupted": "INTERRUPTED (the GUI server stopped while the job ran) - not a stability result",
}


NOTE_CHARS = 600            # M17 (OI-86): a status sentence is a message, not a data dump (an M16 note had 306 493 chars)


def outcome_of(meta: dict) -> dict:
    """M17 (OI-86): the explicit sweep outcome (tools/aerocase/outcome.py) with its one-line headline."""
    from aerocase import outcome as O
    oc = O.of_meta(meta)
    return dict(oc, headline=O.headline(oc))


def partial_of_ended_job(d: dict, state: str) -> dict:
    """M17 (Codex review C F5): a sweep result file written before the job ended without completing (cancelled,
    timeout, interrupted, failed) is NOT a conclusion of the job. The job outcome takes precedence; the file's own
    outcome is kept as ``partial_result_outcome`` (unregistered partial evidence) and no critical point is presented."""
    if state == "completed" or "outcome" not in d:
        return d
    own = d["outcome"]
    jo = job_outcome(state)
    jo["statement"] = (f"job {state}: this sweep's result file was written before the job ended; it is unregistered "
                       f"partial evidence, not a conclusion (file outcome: {own.get('headline')})")
    return dict(d, outcome=jo, partial_result_outcome=own, critical=None,
                status_text=f"{jo['headline']} | partial result of the {state.replace('_', ' ')} job, NOT registered and "
                            f"not a conclusion: {d.get('status_text', '')}")


def job_outcome(state: str) -> dict:
    """M17 (OI-86): outcome of a job that left no readable result (cancelled / incomplete), with its headline."""
    from aerocase import outcome as O
    oc = O.job_outcome(state)
    return dict(oc, headline=O.headline(oc))


def status_text(st: str, meta: dict | None = None) -> str:
    """Status sentence. With the result metadata the OUTCOME comes first (M17, OI-86: the same headline as the driver CLI,
    the summary and the job panel); then the legacy status sentence; then, as before (M11.1 correctness display), the
    driver assessment note or the derived notes: divergence below the flutter onset is named as the FIRST instability;
    divergence inside a 'no onset' sweep is named as an instability; unresolved root tracking (OI-59 class warnings) is
    named as a label-reliability limit. Long notes are cut at NOTE_CHARS (the full note stays in the result file)."""
    t = STATUS_TEXT.get(st, f"{st} - not a stability result")
    if not meta:
        return t
    oc = outcome_of(meta)
    t = f"{oc['headline']} | legacy status: {t}"
    fl, notes = meta.get("flutter", {}), []
    asm = fl.get("assessment")
    if isinstance(asm, dict) and asm.get("classification"):      # M11.2 driver assessment (results written since M11.2)
        head = {"inconclusive": "INCONCLUSIVE", "aborted": "ABORTED", "divergence": "FIRST INSTABILITY: divergence",
                "flutter": "FIRST INSTABILITY: flutter", "no_instability_in_sweep": "no instability inside the sweep"}
        note = str(asm.get("note", ""))
        if len(note) > NOTE_CHARS:
            note = note[:NOTE_CHARS] + f" ... [{len(note) - NOTE_CHARS} more characters in the result file]"
        return t + f" | driver assessment {head.get(asm['classification'], asm['classification'])}: {note}"
    div = sorted(float(v) for v in fl.get("divergence_V") or [])
    crit = critical_of(meta) if st == "flutter_onset_found" else None
    if div and crit is not None and div[0] < float(crit["V"]):
        notes.append(f"FIRST INSTABILITY: static divergence (real root) at {div[0]:.6g} m/s, below this flutter onset "
                     f"({float(crit['V']):.6g} m/s)")
    elif div and st == "no_onset_in_sweep":
        notes.append(f"static divergence (real root) at {div[0]:.6g} m/s inside the sweep: NOT stable beyond it")
    warns = [w for w in (meta.get("convergence", {}).get("warnings") or []) + (meta.get("warnings") or [])
             if isinstance(w, str) and ("unresolved after" in w or "same eigenvalue" in w)]
    if warns:
        notes.append(f"root tracking unresolved at {len(warns)} step(s): branch labels there are not reliable (OI-59); "
                     "see the warnings")
    return t + "".join(f" | {n}" for n in notes)


def references(run_id: str, meta: dict) -> dict:
    """EXP point (TN D-1616 Table II) and the frozen prediction for AGARD runs; signed errors of this result."""
    m = AGARD_RUN.match(run_id)
    if not m or family(run_id, meta.get("case", {}).get("kind")) != "agard":
        return {"experiment": None, "frozen_prediction": None, "note": "no reference flutter point exists for this case"}
    M = meta["flight_condition"]["mach"]
    ex = _explorer()
    exps = [e for e in ex.get("experiment", []) if abs(e["M"] - M) < 1e-9]
    fzs = [c for c in ex.get("cases", []) if c.get("model") == m.group(1) and abs(c.get("M", -1) - M) < 1e-9]
    if len(exps) > 1 or len(fzs) > 1:                 # ambiguous reference: refuse rather than pick one (Vibe r6 D3)
        raise GuiDataError("REFERENCE_AMBIGUOUS", f"{len(exps)} EXP points / {len(fzs)} frozen predictions at M {M}")
    exp, fz = (exps or [None])[0], (fzs or [None])[0]
    frozen = None
    if fz is not None:
        f = fz["flutter"]
        frozen = {"V": f["V"], "f_hz": f["f_hz"], "k": f["k"], "branch": f["branch"],
                  "source": "frozen M3b / M7 prediction (results/m3b/predictions.json, results/m7/m0901_predictions.json) "
                            "via viewer/data/explorer_dataset_v2.json"}
    out = {"experiment": exp, "frozen_prediction": frozen, "errors_vs_exp": None,
           "note": "EXP = measured (TN D-1616 Table II, tabulated point, weakened model 3); the prediction is a linear DLM / "
                   "p-k computation. Signed error = (prediction - EXP) / EXP."}
    crit = critical_shown(meta)                       # M17: no signed error from a crossing that is not the onset
    if exp and crit and crit["V"] is not None and crit["f_hz"] is not None:
        out["errors_vs_exp"] = {"V": (crit["V"] - exp["V"]) / exp["V"], "f_hz": (crit["f_hz"] - exp["f_hz"]) / exp["f_hz"]}
    return out


def gaf_phase_deg(Q: np.ndarray) -> np.ndarray:
    """Phase of Q[k, i, j] in degrees, unwrapped along the k nodes (display: no artificial +-180 deg jumps)."""
    return np.degrees(np.unwrap(np.angle(Q), axis=0))


def results(run_id: str, sweep_id: str) -> dict:
    """Everything the results panel and the aeroelastic-mode animation need for one sweep."""
    p = results_path(run_id, sweep_id)
    a, meta = _read(p)
    run, rp = _run(run_id)
    V = a["pk_V"]
    nR = a["pk_g"].shape[0]
    x = a["pk_phase_ref_factor"][..., None] * a["pk_x_raw"]           # display phase (pure rotation per point)
    part = np.abs(x) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        part = part / part.sum(axis=-1, keepdims=True)
    branches = []
    for r in range(nR):
        osc = a["pk_oscillatory"][r]
        branches.append({
            "index": r, "label": f"B{r + 1}", "inert": bool(a["pk_inert_branch"][r]),
            "g": jarr(np.where(osc, a["pk_g"][r], np.nan)), "f_hz": jarr(np.where(osc, a["pk_f"][r], np.nan)),
            "k": jarr(np.where(osc, a["pk_k"][r], np.nan)), "p": jcomplex(a["pk_p"][r]),
            "status": jarr(a["pk_status"][r]), "oscillatory": jarr(osc), "converged": jarr(a["pk_converged"][r]),
            "method": jarr(a["pk_method"][r]), "selection_mac": jarr(a["pk_selection_mac"][r]),
            "envelope_ok": jarr(a["pk_envelope_ok"][r]),
            "tracked_class": jarr(a["stab_tracked_class"][r]) if "stab_tracked_class" in a else None,
            "x": jcomplex(x[r]), "participation": jarr(part[r])})
    crit_x = None
    if a["pk_crit_x_raw"].size:                         # candidate eigenvectors, whatever the role (review C F4)
        cx = a["pk_crit_phase_ref_factor"][:, None] * a["pk_crit_x_raw"]
        crit_x = jcomplex(cx)
    Q = a["gaf_Q"]
    fl = meta["flutter"]
    cls = classify(run_id, sweep_id, meta)
    prov = meta["provenance"]
    case_path = path_of(meta["case"]["path"])
    checks = {"array_checksums": "verified on read (aerocase-flutter-results/1 array_sha256)",
              "run_file_sha256_matches": meta["run"]["sha256"] == sha256_file(rp),
              "case_file_sha256_matches": case_path.exists() and prov["case_sha256"] == sha256_file(case_path)}
    return {
        "run": run_id, "sweep": sweep_id, "file": rel(p), "schema": meta["schema"],
        "flight_condition": meta["flight_condition"], "classification": cls,
        "status": fl["status"], "status_text": status_text(fl["status"], meta), "error": fl.get("error"),
        "outcome": outcome_of(meta),
        "V": jarr(V), "mode_id": jarr(a["mode_id"]), "freq_hz": jarr(a["freq_hz"]), "branches": branches,
        "candidates": shown_candidates(meta), "critical": fl["critical"] if critical_shown(meta) else None, "crit_x": crit_x,
        "critical_role": _crit_role(meta),
        "divergence_V": fl["divergence_V"], "unstable_V": fl.get("unstable_V", []),
        "unstable_V_neutrality_rule": _unstable_v_neutral(a),
        "stability_inconsistent_V": fl.get("stability_inconsistent_V", []),
        "inert_branches": fl.get("inert_branches", []), "k_method_points": fl.get("k_method_points", []),
        "stability": {"V": jarr(a["stab_V"]), "unstable": jarr(a["stab_unstable"]),
                      "static_unstable": jarr(a["stab_static_unstable"]), "n_real_unstable": jarr(a["stab_n_real_unstable"])},
        "gaf": {"k": jarr(a["gaf_k"]), "abs": jarr(np.abs(Q)), "phase_deg": jarr(gaf_phase_deg(Q)),
                "units": meta["aerodynamics"].get("gaf_units"), "mode_id": jarr(a["mode_id"]),
                "provider": meta["aerodynamics"]["aero_matrix"].get("provider")},
        "convergence": meta["convergence"], "eigensolutions": meta["eigensolutions"],
        "warnings": meta["warnings"], "scope": meta["scope"], "capability": meta["capability"],
        "solver": meta["solver"], "structure": meta["structure"],
        "aerodynamics": {k: meta["aerodynamics"][k] for k in ("kernel", "symmetry", "steady", "b_ref_m", "k_max", "interpolation",
                                                               "mach", "n_panels") if k in meta["aerodynamics"]},
        "aero_matrix": meta["aerodynamics"]["aero_matrix"],
        "provenance": {"src_tree_sha256": prov["src_tree_sha256"], "tools_aerocase_sha256": prov["tools_aerocase_sha256"],
                       "case_sha256": prov["case_sha256"], "git_commit": prov.get("run_environment", {}).get("git_commit"),
                       "inputs": prov.get("inputs"), "checks": checks},
        "references": references(run_id, meta),
        "unsupported_not_modelled": meta.get("unsupported_not_modelled", []),
    }


# ------------------------------------------------------------------------------------------------ project / geometry
@functools.lru_cache(maxsize=8)
def _coupling_cached(spec_path: str, key: tuple):
    from aerocase import coupling as cpl
    spec, base = cpl.load_spec(Path(spec_path))
    return cpl.build(spec, base)


def coupling_of(run_id: str):
    run, rp = _run(run_id)
    p = _resolve(rp, run["coupling"])
    if p.suffix != ".json" or not p.exists():
        raise GuiDataError("COUPLING_UNSUPPORTED", f"{rel(p)}: only generic coupling specifications can be displayed")
    try:
        return _coupling_cached(str(p), _mtime_key(p)), p
    except Exception as e:                       # noqa: BLE001 - shown to the user as a refusal, never as a result
        raise GuiDataError("COUPLING_NOT_READY", f"{rel(p)}: {type(e).__name__}: {e}") from None


def _inside_quads(pts: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """Boolean per point: inside (or on) at least one convex quadrilateral (corners counter- or clockwise)."""
    inside = np.zeros(len(pts), bool)
    for q in quads:
        s = []
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            s.append((b[0] - a[0]) * (pts[:, 1] - a[1]) - (b[1] - a[1]) * (pts[:, 0] - a[0]))
        s = np.array(s)
        tol = 1e-12 * max(1.0, float(np.abs(q).max()))
        inside |= np.all(s >= -tol, axis=0) | np.all(s <= tol, axis=0)
    return inside


def display_triangles(xy: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """Delaunay triangles of the interface points whose centroid lies on the aerodynamic planform (display aid)."""
    from scipy.spatial import Delaunay
    tri = Delaunay(xy).simplices
    cen = xy[tri].mean(axis=1)
    return tri[_inside_quads(cen, quads)]


def geometry(run_id: str) -> dict:
    """Structural interface points, aerodynamic panel mesh and the per-mode shapes on both (structural modes)."""
    c, spec_path = coupling_of(run_id)
    F, pm, am = c.field, c.panelmesh, c.aeromesh
    nodes = np.asarray(pm.nodes, float)
    panels = np.asarray(pm.panel_nodes, int)
    quads = nodes[panels][:, :, :2]
    xy = np.asarray(F.xyz, float)[:, :2]
    H_nodes = c.spline.H(nodes[:, :2])                        # same interpolant as H_j / H_l (display only)
    w_nodes = H_nodes @ c.phi_s
    mids = [int(m) for m in c.mode_id]
    field_ids = [int(m) for m in F.mode_id]
    W = np.asarray(F.w, float)[:, [field_ids.index(m) for m in mids]]
    tri = display_triangles(xy, quads)
    return {
        "run": run_id, "coupling_spec": rel(spec_path), "method": c.spline.method,
        "units": {"length": "m", "w": "m per unit modal coordinate (unit modal mass)"},
        "interface": {"xyz": jarr(F.xyz), "point_id": [str(v) for v in F.point_id], "constrained": jarr(F.constrained),
                      "triangles": jarr(tri), "triangles_note": "display triangulation of the interface points (Delaunay, "
                      "clipped to the aerodynamic planform); NOT the finite-element mesh"},
        "aero": {"nodes": jarr(nodes), "panels": jarr(panels), "n_panels": int(len(panels)),
                 "collocation": jarr(am.point_j), "load_points": jarr(am.point_l),
                 # M10.3: M9.3 panel identity and geometry for the properties panel (stored mesh values, no recomputation)
                 "panel_key": [str(k) for k in pm.panel_key], "area": jarr(am.area), "normal": jarr(am.normal),
                 "note": "DLM panels; collocation (3/4-chord) points carry H_j / H_xj, load (1/4-chord) points H_l"},
        "modes": {"mode_id": mids, "freq_hz": jarr(c.freq_hz), "w_interface": jarr(W.T), "w_aero_nodes": jarr(w_nodes.T),
                  "note": "real in-vacuo structural modes (unit modal mass); aero-node shape = coupling spline evaluated at "
                          "the panel nodes"},
    }


def project(run_id: str) -> dict:
    run, rp = _run(run_id)
    cp = _resolve(rp, run["case"])
    case = json.loads(cp.read_text(encoding="utf-8"))
    out = {"run": run_id, "run_file": rel(rp), "run_sha256": sha256_file(rp), "description": run.get("description", ""),
           "sweeps": run["sweeps"], "acknowledgements": run.get("acknowledgements", {}),
           "aero_matrices": run["aero_matrices"], "output_dir": rel(_resolve(rp, run["output"]["dir"])),
           "case": {"path": rel(cp), "sha256": sha256_file(cp), "schema_version": case.get("schema_version"),
                    **{k: case.get("case", {}).get(k) for k in ("id", "title", "kind", "description", "scope_notes")},
                    "references": case.get("provenance", {}).get("references", []),
                    "inputs": [{k: i.get(k) for k in ("id", "path", "sha256", "role", "description")}
                               for i in case.get("provenance", {}).get("inputs", [])],
                    "software": case.get("provenance", {}).get("software")},
           "family": family(run_id, case.get("case", {}).get("kind"))}
    try:
        c, sp = coupling_of(run_id)
        q = c.quality
        out["coupling"] = {"spec": rel(sp), "id": c.spec.get("id"), "method": c.spline.method,
                           "method_label": {"ips_r": "IPS-R (slope-augmented infinite-plate spline on [w; dw/dx; dw/dy])",
                                            "ips": "IPS (infinite-plate spline on w)"}.get(c.spline.method, c.spline.method),
                           "load_model": q.get("load_model"), "checks": q.get("checks"), "tolerances": q.get("tolerances"),
                           "rigid_body_reproduction": q.get("rigid_body_reproduction"),
                           "conditioning": q.get("conditioning"), "normalisation": q.get("normalisation"),
                           "interface": q.get("interface"), "coverage_spline": q.get("coverage_spline"),
                           "out_of_plane_fraction_per_mode": q.get("out_of_plane_fraction_per_mode"),
                           "warnings": list(c.warnings), "ladder": c.ladder, "disclaimer": q.get("disclaimer"),
                           "mode_id": [int(m) for m in c.mode_id], "freq_hz": jarr(c.freq_hz),
                           "n_interface_points": int(len(c.field.xyz)), "n_constrained": int(np.sum(c.field.constrained)),
                           "n_panels": int(c.aeromesh.n)}
    except GuiDataError as e:
        out["coupling"] = {"error": str(e)}
    out["retained_modes"] = case.get("structure", {}).get("modes", {}).get("retained")
    reg = gui_run_registrations().get(run_id)
    if reg is not None:
        out["registration"] = {k: v for k, v in reg.items() if not k.startswith("_")}
    return out


# ------------------------------------------------------------------------------------------------ validation / plan
def validate_case(run_id: str) -> dict:
    """M9.1 three-level case validation (read-only, no numerical work)."""
    run, rp = _run(run_id)
    from aerocase.validate import validate_file
    cp = _resolve(rp, run["case"])
    rep = validate_file(cp)
    return {"case": rel(cp), "status": rep.status, "checksum": rep.checksum, "errors": rep.errors,
            "capabilities": rep.capabilities, "readiness": rep.readiness,
            "warnings": getattr(rep, "warnings", [])}


def plan(run_id: str) -> dict:
    """M9.5 stages 1-2 (validation + preparation): the execution plan, reused / missing aerodynamic matrices and their
    cost estimates. No numerical work (flutterrun.prepare)."""
    _, rp = _run(run_id)
    from aerocase.flutterrun import RunError, plan_text, prepare
    try:
        prep = prepare(rp)
    except RunError as e:
        return {"accepted": False, "problems": e.problems, "executable": False,
                "reason": "the run is rejected by the checks before execution (see problems)"}
    p = json.loads(json.dumps(prep.plan, default=str))
    missing = p["compute"]["missing"]
    return {"accepted": True, "plan": p, "text": plan_text(prep), "missing_matrices": missing,
            "executable": not missing,
            "reason": ("all aerodynamic matrices are available (verified cache / store); execution needs no DLM computation"
                       if not missing else f"aerodynamic matrices missing for M {missing}: DLM computation is not offered "
                                           "from the GUI")}
