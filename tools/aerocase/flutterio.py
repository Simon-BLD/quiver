"""Results format ``aerocase-flutter-results/1`` (M9.5 Task 10; docs/m9_5_preregistration.md §3.5).

One deterministic NPZ per executed sweep (ZIP_STORED, fixed timestamps, sorted members) holding full-precision arrays
and ``meta_json`` (metadata schema: schemas/aerocase-flutter-results-1.0.schema.json; SHA-256 per array), plus a
Markdown summary for engineers.

Arrays (prefix ``pk_``: M8.5 export ``pk-eigensolution-export/1`` of the tracked p-k sweep, shapes nR roots x nV
velocities x n modes; the Results Explorer reads this layout):
  pk_V [m/s], pk_p [1/s], pk_g [-], pk_f [Hz], pk_k [-], pk_x_raw (complex eigenvectors, generalised coordinates [m]),
  pk_status (0 valid, 1 uncertain, 2 invalid), pk_flags, residuals and branch-continuity checks, pk_crit_* (all g = 0
  crossings and their eigenvectors).
  ``pk_x_raw`` is NaN wherever pk_status == 2 (non-oscillatory, not converged or failed checks): a mode shape is never
  exported for such a point (Task 5).
  km_V, km_g, km_omega: k-method sweep (cross-check); stab_*: stability record per velocity (stability.py);
  gaf_k, gaf_Q: GAF table Q(M, k) [m] at the k nodes in the retained-mode order; mode_id, freq_hz.
Conventions: e^{+i omega t}; p = omega (gamma + i); g = 2 Re p / Im p; f = Im p / (2 pi); k = Im p b_ref / V;
q_inf = rho V^2 / 2; unit modal mass (f = q_inf Q xi [N]).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .couplingio import _clean
from .meshio import array_sha
from .modaldata import _npz_bytes

SCHEMA = "aerocase-flutter-results/1"
ENV_KEY = "run_environment"          # excluded from reproducibility comparisons (Git commit, dirty flag)


class ResultsFormatError(ValueError):
    pass


def to_bytes(arrays: dict, meta: dict) -> bytes:
    meta = _clean(dict(meta))
    meta["schema"] = SCHEMA
    meta["array_sha256"] = {k: array_sha(np.asarray(v)) for k, v in sorted(arrays.items())}
    a = {k: np.asarray(v) for k, v in arrays.items()}
    a["meta_json"] = np.array(json.dumps(meta, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return _npz_bytes(a)


def read(path) -> tuple[dict, dict]:
    with np.load(path, allow_pickle=False) as d:
        a = {k: d[k] for k in d.files}
    m = a.pop("meta_json", None)
    if m is None:
        raise ResultsFormatError(f"{path}: meta_json missing")
    meta = json.loads(str(m[()]))
    if meta.get("schema") != SCHEMA:
        raise ResultsFormatError(f"{path}: not an {SCHEMA} file")
    sums = meta.get("array_sha256", {})
    if set(sums) != set(a):
        raise ResultsFormatError(f"{path}: array set does not match the checksum list")
    bad = [k for k, v in a.items() if array_sha(v) != sums[k]]
    if bad:
        raise ResultsFormatError(f"{path}: checksum mismatch {bad}")
    return a, meta


def comparable(meta: dict) -> dict:
    """Metadata without the declared run-environment block (F1)."""
    m = json.loads(json.dumps(meta))
    m.get("provenance", {}).pop(ENV_KEY, None)
    return m


def _fmt(v, f="{:.6g}"):
    return "–" if v is None else f.format(v)


def _v(x) -> str:
    return "auto (not reached: the sweep did not start)" if x is None else f"{x:.6g}"


def summary_md(meta: dict) -> str:
    c, fs, st = meta["case"], meta["flight_condition"], meta["structure"]
    L = [f"# Flutter results: {c['id']} / sweep {fs['sweep_id']}", "",
         f"**Scope:** {meta['scope']['statement']}", "",
         f"* Case: `{c['path']}` (`{c['schema_version']}`, canonical sha256 `{c['canonical_sha256'][:16]}…`); run `{meta['run']['id']}`",
         f"* Flight condition: M = {fs['mach']}, rho = {fs['rho_kg_m3']:.6g} kg/m^3, V = {_v(fs['V_grid_m_s'][0])} … "
         f"{_v(fs['V_grid_m_s'][1])} m/s (dV {fs['dV_m_s']:g}); {fs['label']}",
         f"* Matched point V = M a: {_fmt(fs['matched_point_V_m_s'])} m/s ({fs['matched_point_note']})",
         f"* Modes: {st['mode_id']} at {[round(f, 4) for f in st['freq_hz']]} Hz; normalisation {st['normalisation']['status']}; "
         f"structural damping g = {st['g_struct']}",
         f"* GAF: {meta['aerodynamics']['kernel']} DLM, {meta['aerodynamics']['symmetry']}, b_ref = {meta['aerodynamics']['b_ref_m']} m, "
         f"k nodes 0 … {meta['aerodynamics']['k_max']} ({meta['aerodynamics']['interpolation']}); Q_ss provider "
         f"`{meta['aerodynamics']['aero_matrix']['provider']}`", ""]
    from .outcome import candidate_relevance, critical_role, headline, of_meta   # M17 (OI-86): one interpretation
    oc = of_meta(meta)
    role = critical_role(meta, oc)                        # review C F1: the stored crossing is presented by its role
    L += ["## Outcome", "", f"**{headline(oc)}** (conclusive: {'yes' if oc['conclusive'] else 'NO'}; basis {oc['basis']})", ""]
    if oc.get("statement"):
        L += [oc["statement"][:2000] + (" …" if len(oc["statement"]) > 2000 else ""), ""]
    cr = meta["flutter"]["critical"]
    L += ["## First tracked g = 0 crossing (NOT the assessed first instability; see the outcome)" if role == "not_onset" else
          "## Critical point (first p-k onset)" + (" (legacy file, NOT ASSESSED)" if role == "legacy" else ""), ""]
    if cr is None:
        st_ = meta["flutter"]["status"]
        if st_ == "no_onset_in_sweep":
            L.append("No converged oscillatory p-k onset crossing in the sweep (legacy status no_onset_in_sweep). This is "
                     "NOT a stability statement by itself: see the outcome above.")
        else:                                           # error statuses carry no stability verdict (review r4 F10)
            L.append(f"**NO RESULT: the sweep ended with status `{st_}`. This is an error, not a stability verdict; "
                     f"the system must not be considered stable in this sweep.** {meta['flutter'].get('error') or ''}")
    else:
        L += ["| V [m/s] | f [Hz] | k [-] | q [Pa] | branch | participation |", "|---|---|---|---|---|---|",
              f"| {cr['V']:.6f} | {cr['f_hz']:.6f} | {cr['k']:.6f} | {cr['q_Pa']:.6g} | {cr['branch']} | "
              f"{[round(p, 4) for p in cr['participation']]} |"]
    L += ["", "## All g = 0 crossings (candidates)", "", "| # | branch | direction | V [m/s] | f [Hz] | k | relevance |",
          "|---|---|---|---|---|---|---|"]
    for i, d in enumerate(meta["flutter"]["candidates"]):
        L.append(f"| {i} | {d['branch']} | {d['direction']} | {d['V']:.6f} | {d['f_hz']:.6f} | {d['k']:.6f} | "
                 f"{candidate_relevance(str(d['relevance']), role)} |")
    L += ["", "## Stability and convergence", "",
          f"* Legacy status: {meta['flutter']['status']}; all OSCILLATORY p-k points converged: "
          f"{meta['convergence']['pk_all_converged']}; non-oscillatory points (no consistent p-k root, excluded from that "
          f"count) {len(meta['convergence']['non_oscillatory'])}; continuation bisections "
          f"{meta['convergence']['continuation'].get('bisections')}",
          f"* Divergence speeds below V_end: {meta['flutter']['divergence_V']}; stability-inconsistent V: "
          f"{meta['flutter']['stability_inconsistent_V']}",
          f"* Eigensolution validity counts: {meta['eigensolutions']['counts']}", "",
          "## Warnings", ""] + [f"* {w}" for w in meta["warnings"]] + [
          "", "## Capability ladder", "", "| level | name | status |", "|---|---|---|"] + [
          f"| {l['level']} | {l['name']} | {l['status']} |" for l in meta["capability"]] + [
          "", f"*{meta['scope']['disclaimer']}*", ""]
    return "\n".join(L)


def write(out_dir: Path, stem: str, arrays: dict, meta: dict) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    b = to_bytes(arrays, meta)
    p = out_dir / f"{stem}.flutter.npz"
    p.write_bytes(b)
    _, m = read(p)
    s = out_dir / f"{stem}.summary.md"
    s.write_bytes(summary_md(m).encode("utf-8"))
    return {"results": p, "summary": s}
