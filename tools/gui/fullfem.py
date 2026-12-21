"""M10.3: full finite-element representation of a catalogued run in the Results workspace (display only).

    GET /api/fullfem/<run>   availability of the actual FE mesh for the run's structural model + modal-basis check

Which FE model belongs to a run is decided from records, never from the run name:
  1. an input of the run's case that IS an M9.2 CalculiX import specification (*.calculix.json), or
  2. an input of the case that records the CalculiX files it was produced from - an M9.2 interface dataset (.npz,
     meta provenance.source_files: deck AND .frd SHA-256) or an M3 export companion (.json, ccx_inp_sha256: deck) -
     and an import specification in cases/** whose files have exactly those SHA-256.
No candidate -> no full FE representation (e.g. model R: the TM-100492 modes exist at 121 points only; no topology).

The full-mesh animation of an aeroelastic eigenvector x is u(node) = sum_m x_m Phi_m(node) with the FE modal
translations Phi of the imported .frd. It is offered ONLY when the FE modal basis is shown to be the result's modal
basis, checked mode by mode at every interface point of the run's coupling field:
  * every result mode id exists in the FE import with the same frequency (relative difference <= FREQ_RTOL),
  * every interface point coincides with an FE node (distance <= COORD_ATOL_REL x model extent; nearest node),
  * the interface w of every mode equals the FE z-translation at that node (max |w - Phi_z| / max |w| <= W_RTOL),
    with the SAME sign (no sign flip is applied; a flipped basis is reported as incompatible).
Otherwise only the interface-based animation is correct and the page says so. Nothing is interpolated between
nodal datasets; no full-mesh aeroelastic data are stored or invented (the superposition is computed in the page from
stored eigenvectors and stored FE modes, like the existing interface superposition w = W x).
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np

from . import data as D
from . import fem as FEM

FREQ_RTOL = 1e-9
COORD_ATOL_REL = 1e-9
W_RTOL = 1e-9


def _case_inputs(run_id: str) -> tuple[Path, list[dict]]:
    run, rp = D._run(run_id)
    cp = D._resolve(rp, run["case"])
    case = json.loads(cp.read_text(encoding="utf-8"))
    return cp, case.get("provenance", {}).get("inputs", [])


def candidates(run_id: str) -> list[dict]:
    """Import specifications linked to the run's case by record (see module docstring); [] if none."""
    cp, inputs = _case_inputs(run_id)
    specs = {s["path"]: s for s in FEM.import_specs() if "error" not in s}
    out, seen = [], set()
    for inp in inputs:
        p = inp.get("path")
        if not isinstance(p, str):
            continue
        q = (cp.parent / p).resolve()
        if q.name.endswith(".calculix.json") and D.rel(q) in specs and D.rel(q) not in seen:
            seen.add(D.rel(q))
            out.append({"spec": D.rel(q), "link": f"case input {inp.get('id')!r} is the import specification"})
            continue
        need = _recorded_sources(q)
        if not need:
            continue
        for sp, s in specs.items():
            if sp in seen or any(s["files"].get(r, {}).get("sha256") != h for r, h in need.items()):
                continue
            seen.add(sp)
            out.append({"spec": sp, "link": f"case input {inp.get('id')!r} ({D.rel(q)}) records "
                        + ", ".join(f"{r} sha256 {h[:12]}..." for r, h in sorted(need.items()))
                        + f", equal to the files of {sp}"})
    return out


def _recorded_sources(q: Path) -> dict:
    """{role: sha256} of the CalculiX files a modal record was produced from: an M9.2 interface dataset (.npz with
    meta_json provenance.source_files: inp AND frd) or an M3 export companion JSON (ccx_inp_sha256: deck only)."""
    try:
        if q.suffix == ".npz" and q.is_file():
            with np.load(q, allow_pickle=False) as z:
                if "meta_json" not in z.files:
                    return {}
                meta = json.loads(str(z["meta_json"]))
            src = meta.get("provenance", {}).get("source_files", [])
            got = {f["role"]: f["sha256"] for f in src if isinstance(f, dict) and f.get("role") in ("inp", "frd")
                   and isinstance(f.get("sha256"), str)}
            return got if "inp" in got else {}
        if q.suffix == ".json" and q.is_file():
            rec = json.loads(q.read_text(encoding="utf-8"))
            sha = rec.get("ccx_inp_sha256") if isinstance(rec, dict) else None
            return {"inp": sha} if isinstance(sha, str) else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return {}


def _basis_check(c, m) -> dict:
    """Mode-by-mode comparison of the coupling field (result basis) with the FE import at the interface points."""
    from scipy.spatial import cKDTree
    F = c.field
    out = {"criteria": {"freq_rtol": FREQ_RTOL, "coord_atol_rel": COORD_ATOL_REL, "w_rtol": W_RTOL,
                        "sign": "same sign required (no flip applied)"}, "modes": [], "problems": []}
    if m.modes is None:
        out["problems"].append(f"the FE import has no modal data ({m.modes_note})")
        out["compatible"] = False
        return out
    xyz = np.asarray(F.xyz, float)
    ext = float(np.ptp(m.xyz, axis=0).max()) or 1.0
    dist, idx = cKDTree(m.xyz).query(xyz)
    out["interface_points"] = int(len(xyz))
    out["max_point_node_distance_m"] = float(dist.max())
    out["matched_node_ids"] = [int(m.node_ids[i]) for i in idx]
    out["points_coincide"] = bool(dist.max() <= COORD_ATOL_REL * ext)   # the criterion itself; nearest ids otherwise
    if dist.max() > COORD_ATOL_REL * ext:
        out["problems"].append(f"{int((dist > COORD_ATOL_REL * ext).sum())} interface points do not coincide with an FE "
                               f"node (max distance {dist.max():.3e} m)")
    fids = [int(v) for v in F.mode_id]
    W = np.asarray(F.w, float)
    for j, mid in enumerate(int(v) for v in c.mode_id):
        rec = {"mode": mid, "freq_hz_result": float(c.freq_hz[j])}
        if mid not in m.modes["mode_id"]:
            rec["ok"] = False
            out["problems"].append(f"mode {mid} is not in the FE import")
            out["modes"].append(rec)
            continue
        k = m.modes["mode_id"].index(mid)
        fr = float(m.modes["freq_hz"][k])
        w = W[:, fids.index(mid)]
        tz = m.modes["translation"][idx, 2, k]
        wmax = float(np.abs(w).max()) or 1.0
        res = float(np.abs(w - tz).max() / wmax)
        res_flip = float(np.abs(w + tz).max() / wmax)
        rf = abs(fr - rec["freq_hz_result"]) / max(abs(rec["freq_hz_result"]), 1e-30)
        rec.update({"freq_hz_fe": fr, "freq_rel_diff": rf, "w_rel_residual": res, "w_rel_residual_if_flipped": res_flip,
                    "ok": bool(rf <= FREQ_RTOL and res <= W_RTOL)})
        if rf > FREQ_RTOL:
            out["problems"].append(f"mode {mid}: frequency {fr} Hz (FE) vs {rec['freq_hz_result']} Hz (result)")
        if res > W_RTOL:
            out["problems"].append(f"mode {mid}: interface w differs from the FE z-translation (relative residual "
                                   f"{res:.2e}{'; equal with the opposite sign' if res_flip <= W_RTOL else ''})")
        out["modes"].append(rec)
    out["compatible"] = not out["problems"]
    return out


@functools.lru_cache(maxsize=8)
def _info_cached(run_id: str, key: tuple, cands: tuple) -> dict:
    """Every linked candidate is loaded and checked. The one shown is the first whose modal basis passes the check;
    if none passes, the first loadable one (then nothing is animated on it). All candidates are listed."""
    if not cands:
        return {"run": run_id, "available": False,
                "reason": "no FE model is linked to this run's case by record (no import specification among the case "
                          "inputs and no deck checksum matching an import specification): only the interface / display "
                          "representation exists"}
    errors, done = [], []
    for spec, link in cands:
        try:
            m = FEM.load({"spec": spec})
        except FEM.FemError as e:
            errors.append(f"{spec}: {e}")
            continue
        try:
            c, _ = D.coupling_of(run_id)
        except D.GuiDataError as e:
            chk = {"compatible": False, "problems": [str(e)], "modes": []}
        else:
            chk = _basis_check(c, m)
        done.append((spec, link, m, chk))
    if not done:
        return {"run": run_id, "available": False, "reason": "linked FE model not loadable: " + "; ".join(errors)}
    spec, link, m, chk = next((d for d in done if d[3].get("compatible")), done[0])
    s = FEM.summary(m)
    return {"run": run_id, "available": True, "source": {"spec": spec}, "link": link,
            "representation": s["representation"], "summary": s, "families": sorted(m.families),
            "modal_basis": chk,
            "structural_modes": m.modes is not None,
            "aeroelastic_full_field": bool(chk.get("compatible")),
            "candidates": [{"spec": d[0], "link": d[1], "modal_basis_compatible": bool(d[3].get("compatible"))}
                           for d in done] + [{"error": e} for e in errors],
            "note": ("actual FE topology of the deck (shell: 8-node faces; solid: external faces of the 20-node "
                     "elements, midside nodes included); modal translations from the imported .frd at every node")}


def info(run_id: str) -> dict:
    """Cached by the run, its case, the case inputs AND every linked import specification with all files it names
    (deck, .frd): a re-solved .frd or a replaced deck is never judged by an earlier basis check."""
    run, rp = D._run(run_id)
    cp, inputs = _case_inputs(run_id)
    cands = tuple((c["spec"], c["link"]) for c in candidates(run_id))
    key = (D._mtime_key(rp, cp, *[(cp.parent / i["path"]).resolve() for i in inputs if isinstance(i.get("path"), str)]),
           tuple(FEM._spec_key(D.path_of(s)) for s, _l in cands))
    return _info_cached(run_id, key, cands)
