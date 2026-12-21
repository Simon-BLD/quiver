"""M12 advanced aeroelastic postprocessing: GUI data layer (docs/m12_preregistration.md).

Assembles stored arrays and passes them to the change-controlled derivations in src/agard_flutter/postproc (SR-006).
Nothing is computed by a solver, nothing is interpolated in velocity, and nothing is extrapolated in k:
  * P2 fields    u = Phi xi_hat on the interface points (w, dw/dx, dw/dy) and aero nodes (coupling spline, display)
  * P3 Delta c_p = D S xi_hat from the tracked table data/processed/pressure/m7_modal_dcp_kf_v1.npz, at the stored
                 k_f of the AGARD cases only (gates G1 mesh, G2 basis, G3 k); every other point: unavailable (P7 deferred)
  * P4a panel work at k_f (gates G1-G5); P4b generalised / modal work along the sweep from the stored GAF table
                 (interpolated in k with the run's own settings by coupling.gaf_interp; no extrapolation)
  * P5 participation, root locus, pairwise frequency proximity / eigenvalue distance / MAC (separate labels)
Every answer carries the result's classification and the scope labels; a disabled field carries its reason.
"""
from __future__ import annotations

import functools
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "tools", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from gui import data as D  # noqa: E402

from agard_flutter.postproc import diagnostics as DG  # noqa: E402
from agard_flutter.postproc import equivalence as EQ  # noqa: E402
from agard_flutter.postproc import equivalence_a1 as A1  # noqa: E402
from agard_flutter.postproc import fields as FL  # noqa: E402
from agard_flutter.postproc import pressure as PR  # noqa: E402
from agard_flutter.postproc import run_basis as RBM  # noqa: E402
from agard_flutter.postproc import work as WK  # noqa: E402

DCP_TABLE = ROOT / "data" / "processed" / "pressure" / "m7_modal_dcp_kf_v1.npz"
OI70_EVIDENCE = ROOT / "results" / "m12" / "oi70_A_equivalence.json"   # G2-E evidence (docs/m12_oi70_preregistration.md)
OI70_A1_EVIDENCE = ROOT / "results" / "m12" / "oi70_A_amendment1.json"  # A1 evidence (docs/m12_oi70_amendment1.md)
A1_ROUTE = "G2-E/A1 (OI-70 post-observation amendment; the pre-registered G2 and G2-E failed)"
A1_LABEL = ("basis equivalence by the post-observation amendment A1 (OI-70, docs/m12_oi70_amendment1.md); the "
            "pre-registered G2 and G2-E failed. Stored k_f only (P7 deferred). Mode 6 is in-plane and included.")
A1_SHORT = "post-observation amendment A1 (OI-70); pre-registered G2 / G2-E failed"
OI70_B_REASON = ("model B: the stored table was built with the historical skin-average slopes (M3), the run uses the "
                 "mid-plane slopes (M9.2, deviation A9); same FE field, the difference is the gradient of the through-"
                 "thickness pinch (<= 2.4e-3 at the free joints, 1-3 % at the clamped root joints whose slopes X does not "
                 "use) - OI-70, results/m12_1/oi70_B_investigation.json. No equivalence of the stored table is possible "
                 "(G2-E / A1 not applicable)")
OI70_B_RB_ASSET = ROOT / "results" / "m12_1" / "dcp_B_run_basis_v1.npz"      # G2-RB (docs/m12_1_oi70_B_preregistration.md)
OI70_B_RB_EVIDENCE = ROOT / "results" / "m12_1" / "oi70_B_run_basis.json"
RB_ROUTE = "G2-RB (OI-70 B, post-observation route; the stored B table fails G2 and is not used)"
RB_LABEL = ("run-basis Delta c_p (OI-70 route G2-RB, post-observation, docs/m12_1_oi70_B_preregistration.md): the frozen "
            "DLM operator X of the stored table applied to the run's own modal basis (mid-plane slopes); the stored B table "
            "(historical skin-average slopes) fails G2 and is not used. Stored k_f only (P7 deferred). Mode 6 is in-plane "
            "and included.")
RB_SHORT = "run-basis \u0394c_p, route G2-RB (OI-70 B, post-observation); stored B table not used (G2 failed)"
SCHEMA = "agard-gui-postproc/1"
NOT_VALIDATION = "postprocessing of stored results - not experimental validation"
OI27 = ("OI-27: p-k damping g (and the work it implies away from g = 0) is physical only near g = 0; strongly damped "
        "and non-oscillatory roots are not physical results")
P7_REASON = "Delta c_p is stored only at the flutter reduced frequency k_f of the critical point; no interpolation or " \
            "extrapolation to other sweep points (P7 deferred, no new DLM computation authorised)"


class PostError(D.GuiDataError):
    pass


# ------------------------------------------------------------------------------------------------ stored inputs
@functools.lru_cache(maxsize=2)
def _table_cached(key: tuple) -> dict:
    z = np.load(DCP_TABLE)
    meta = json.loads(str(z["meta_json"]))
    cases = {c["case"]: c for c in meta["cases"]}
    return {"arrays": {k: z[k] for k in z.files if k != "meta_json"}, "meta": meta, "cases": cases,
            "sha256": D.sha256_file(DCP_TABLE), "path": D.rel(DCP_TABLE)}


def dcp_table() -> dict:
    return _table_cached(D._mtime_key(DCP_TABLE))


@functools.lru_cache(maxsize=2)
def _rb_cached(key: tuple) -> dict:
    z = np.load(OI70_B_RB_ASSET)
    return {"arrays": {k: z[k] for k in z.files if k != "meta_json"}, "meta": json.loads(str(z["meta_json"])),
            "sha256": D.sha256_file(OI70_B_RB_ASSET), "path": D.rel(OI70_B_RB_ASSET)}


def rb_asset() -> dict:
    """Derived run-basis Delta c_p of model B (G2-RB): D_run = X_B Phi_run (tools/m12_1/build_b_run_basis.py)."""
    return _rb_cached(D._mtime_key(OI70_B_RB_ASSET))


TABLE_BASIS = ROOT / "results" / "m12" / "dcp_table_basis_v1.npz"


@functools.lru_cache(maxsize=3)
def table_basis(model: str) -> np.ndarray:
    """Phi_s of the table basis (363 x 6: w, dw/dx, dw/dy at the 121 TM joints), as the table was built (M7
    modal_sets: R; A / B sign-aligned to R), from the derived asset results/m12/dcp_table_basis_v1.npz (written by
    tools/m12/build_table_basis.py; checked bit for bit against modal_sets() by tests/unit/test_m12_table_basis.py). The
    asset's record of the table SHA-256 must match the table in use."""
    z = np.load(TABLE_BASIS)
    meta = json.loads(str(z["meta_json"]))
    if meta["table_sha256"] != dcp_table()["sha256"]:
        raise PostError("TABLE_BASIS_MISMATCH", "the stored table basis was built for another Delta c_p table")
    return np.asarray(z[f"Phi_{model}"], float)


def mach_tag(M: float) -> str:
    return f"{M:.3f}".replace(".", "p")


def _interp_settings(meta: dict) -> tuple[str, str]:
    s = meta["aerodynamics"].get("interpolation", "")
    m = re.match(r"\s*(linear|pchip|cubic)\s*/\s*low-k\s+(none|klnk)", s)
    if not m:
        raise PostError("GAF_INTERPOLATION_UNKNOWN", f"cannot read the run's GAF interpolation settings from {s!r}")
    return m.group(1), m.group(2)


class Ctx:
    """Stored arrays of one (run, sweep) and the coupling they were computed with."""

    def __init__(self, run_id: str, sweep_id: str):
        self.run_id, self.sweep_id = run_id, sweep_id
        self.path = D.results_path(run_id, sweep_id)
        self.a, self.meta = D._read(self.path)
        run, _ = D._run(run_id)
        self.cls = D.classify(run_id, sweep_id, self.meta)
        self.mode_id = [int(m) for m in self.a["mode_id"]]
        self.c, _ = D.coupling_of(run_id)
        cids = [int(m) for m in self.c.mode_id]
        missing = [m for m in self.mode_id if m not in cids]
        if missing:
            raise PostError("MODES_NOT_IN_COUPLING", f"modes {missing} of the result are not in the coupling field")
        self.cols = [cids.index(m) for m in self.mode_id]
        self.phi_s = np.asarray(self.c.phi_s, float)[:, self.cols]                 # (3 n_pts, n) result basis
        fids = [int(m) for m in self.c.field.mode_id]
        self.w_if = np.asarray(self.c.field.w, float)[:, [fids.index(m) for m in self.mode_id]]   # (n_pts, n)
        self.n_pts = self.w_if.shape[0]
        am = self.c.aeromesh
        self.area_nz = np.asarray(am.area, float) * np.asarray(am.normal, float)[:, 2]
        self.h_modes = np.asarray(self.c.H_l, float) @ self.phi_s                  # (n_panels, n) load points
        self.rho = float(self.meta["flight_condition"]["rho_kg_m3"])
        self.mach = float(self.meta["flight_condition"]["mach"])
        self.b_ref = float(self.meta["aerodynamics"]["b_ref_m"])
        gs = self.meta["structure"].get("g_struct", 0.0)              # uniform g, or a list per retained mode (M18.1)
        self.g_struct = float(gs or 0.0) if np.ndim(gs) == 0 else np.asarray(gs, float)
        self.freq_hz = np.asarray(self.a["freq_hz"], float)
        m = D.AGARD_RUN.match(run_id)
        self.model = m.group(1) if (m and str(self.cls.get("class", "")).startswith("benchmark")) else None

    # GAF of the result (stored table, the run's own interpolation settings, no extrapolation)
    @functools.cached_property
    def Qk(self):
        from agard_flutter.coupling.gaf import GAFTable
        from agard_flutter.coupling.gaf_interp import GAFInterpolator
        method, lowk = _interp_settings(self.meta)
        tab = GAFTable(mach=self.mach, k=np.asarray(self.a["gaf_k"], float), Q=np.asarray(self.a["gaf_Q"]),
                       b_ref=self.b_ref, mode_ids=tuple(self.mode_id), meta={})
        return GAFInterpolator(tab, method, lowk, tuple(self.mode_id))

    @property
    def B(self) -> np.ndarray:
        return np.diag(self.g_struct * 2 * np.pi * self.freq_hz)                   # flutter3d: B = diag(g omega_i)

    def crit_index(self) -> int | None:
        """Index into the pk_crit_* arrays of the candidate labelled 'critical (first onset)' (the arrays hold every
        g = 0 candidate in the order of meta.flutter.candidates); None if the sweep has no critical point."""
        cand = self.meta.get("flutter", {}).get("candidates", [])
        idx = [i for i, d in enumerate(cand) if str(d.get("relevance", "")).startswith("critical")]
        if not idx or not self.a["pk_crit_x_raw"].size or idx[0] >= self.a["pk_crit_x_raw"].shape[0]:
            return None
        return idx[0]

    def point(self, point: str) -> dict:
        """'crit' or 'b<branch>:<V index>' -> eigenvector (display phase applied), p, k, V, q, validity."""
        a = self.a
        if point == "crit":
            c = self.crit_index()
            if c is None:
                raise PostError("NO_CRITICAL_POINT", "this sweep has no critical (g = 0) point")
            xi = a["pk_crit_phase_ref_factor"][c] * a["pk_crit_x_raw"][c]
            V = float(a["pk_crit_V"][c])
            p = complex(a["pk_crit_p"][c])
            from aerocase import outcome as O     # M17 (review C F1): the label follows the role of the crossing
            role = O.critical_role(self.meta)
            lab = (f"tracked crossing V = {V:.4f} m/s (NOT the assessed first instability)" if role == "not_onset"
                   else f"critical point V = {V:.4f} m/s" + (" (legacy file, NOT ASSESSED)" if role == "legacy" else ""))
            return {"point": "crit", "label": lab, "xi": xi, "p": p,
                    "k": float(a["pk_crit_k"][c]), "V": V, "q": 0.5 * self.rho * V * V, "valid": True,
                    "branch": int(self.meta["flutter"]["critical"]["branch"]) if self.meta["flutter"].get("critical") else None}
        m = re.fullmatch(r"b(\d+):(\d+)", point or "")
        if not m:
            raise PostError("BAD_POINT", f"point {point!r}: expected 'crit' or 'b<branch>:<V index>'")
        r, i = int(m.group(1)), int(m.group(2))
        if not (0 <= r < a["pk_p"].shape[0] and 0 <= i < a["pk_p"].shape[1]):
            raise PostError("BAD_POINT", f"point {point!r} outside the stored sweep")
        V = float(a["pk_V"][i])
        valid = bool(a["pk_status"][r, i] != 2 and a["pk_oscillatory"][r, i] and a["pk_converged"][r, i])
        return {"point": point, "label": f"branch B{r + 1}, V = {V:.4f} m/s", "xi": a["pk_phase_ref_factor"][r, i] * a["pk_x_raw"][r, i],
                "p": complex(a["pk_p"][r, i]), "k": float(a["pk_k"][r, i]), "V": V, "q": 0.5 * self.rho * V * V,
                "valid": valid, "branch": r}


@functools.lru_cache(maxsize=12)
def _ctx_cached(run_id: str, sweep_id: str, key: tuple) -> Ctx:
    return Ctx(run_id, sweep_id)


def ctx(run_id: str, sweep_id: str) -> Ctx:
    p = D.results_path(run_id, sweep_id)
    return _ctx_cached(run_id, sweep_id, D._mtime_key(p))


# ------------------------------------------------------------------------------------------------ labels / provenance
def labels(cx: Ctx) -> dict:
    cls = cx.cls
    return {"classification": cls.get("class"), "classification_label": cls.get("label"),
            "deviations": [{"id": d["id"], "title": d["title"]} for d in cls.get("deviations", [])],
            "project_deviations": [d["id"] for d in D.status()["deviations"]],
            "oi27": OI27, "not_validation": NOT_VALIDATION,
            "scope": cx.meta.get("scope"), "mach": cx.mach}


def provenance(cx: Ctx, table: bool = False, route: str | None = None) -> dict:
    from aerocase.flutterrun import src_tree_sha256
    import subprocess
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    srs = sorted(p.stem.split("_")[0] for p in (ROOT / "results" / "source_revisions").glob("SR-*.json"))
    out = {"results_file": D.rel(cx.path), "results_sha256": D.sha256_file(cx.path), "run": cx.run_id, "sweep": cx.sweep_id,
           "git_commit": commit, "src_tree_sha256": src_tree_sha256(), "source_revisions": ["M7a freeze", *srs],
           "results_src_tree_sha256": cx.meta["provenance"]["src_tree_sha256"]}
    if table and route == "G2-RB":
        a = rb_asset()
        out.update({"dcp_table": a["path"], "dcp_table_sha256": a["sha256"], "dcp_route": "G2-RB",
                    "dcp_derivation": a["meta"]["definition"], "dcp_stored_table_not_used": dcp_table()["path"],
                    "dcp_evidence": D.rel(OI70_B_RB_EVIDENCE)})
    elif table:
        t = dcp_table()
        out.update({"dcp_table": t["path"], "dcp_table_sha256": t["sha256"]})
    return out


# ------------------------------------------------------------------------------------------------ gates / availability
def _table_case(cx: Ctx) -> dict | None:
    if cx.model is None:
        return None
    return dcp_table()["cases"].get(f"{cx.model}_M{mach_tag(cx.mach)}")


def g2e(cx: Ctx, phi_tab: np.ndarray, key: str) -> dict:
    """OI-70 gate G2-E for model A after a failed G2 (pre-registration docs/m12_oi70_preregistration.md section 3): live
    E1 / E2 / E4 on the stored bases and the result's coupling, plus the offline evidence record (E3, E5, E6, E7) bound
    by SHA-256 to the result file, the Delta c_p table and the table-basis asset. G2 itself is unchanged."""
    out = {"gate": "G2-E", "ok": False, "preregistration": "docs/m12_oi70_preregistration.md", "signs": None}
    if not OI70_EVIDENCE.exists():
        out["reason"] = "no OI-70 evidence record (tools/m12/oi70_equivalence.py)"
        return out
    ev = json.loads(OI70_EVIDENCE.read_text(encoding="utf-8"))
    case = next((c for c in ev.get("cases", []) if c.get("table_case") == key), None)
    bind = ev.get("binding_sha256", {})
    bound = bool(case is not None and bind.get("dcp_table") == dcp_table()["sha256"]
                 and bind.get("table_basis") == D._file_sha256(TABLE_BASIS)
                 and case["inputs_sha256"]["results_file"] == D.sha256_file(cx.path))
    t = dcp_table()
    xi = cx.point("crit")["xi"]
    xi = FL.n1_factor(cx.w_if @ xi) * xi
    keep = [i for i, m in enumerate(cx.mode_id) if m not in t["cases"][key].get("negligible_modes", [])]
    e1 = EQ.identify_transformation(cx.phi_s, phi_tab, cx.n_pts, expected_signs=ev.get("documented_signs"))
    e2 = EQ.w_rows_identity(cx.phi_s, phi_tab, e1["signs"], cx.n_pts)
    e4 = EQ.normalwash_equivalence(cx.c.H_xj, cx.c.H_j, float(t["arrays"][f"k_{key}"]), cx.b_ref, cx.phi_s, phi_tab,
                                   e1["signs"], xi, keep)
    failed_ev = [] if case is None else [k for k in ("E1", "E2", "E4", "E5", "E6", "E7") if not case[k]["ok"]] + \
        ([] if case["E3"]["ok"] else ["E3"])
    why = [f"{e['check']}: {e['reason']}" for e in (e1, e2, e4) if not e["ok"]]
    if not bound:
        why.append("the evidence record does not match the result file / table / table basis on disk")
    elif not case["pass"]:
        why.append(f"evidence record: {', '.join(failed_ev)} failed")
    ok = bool(bound and case["pass"] and e1["ok"] and e2["ok"] and e4["ok"])
    out.update({"ok": ok, "signs": e1["signs"] if ok else None, "E1_T_dev_max": e1["T_dev_max"], "E1_tol": e1["tol"],
                "E2_w_residual_max": max(e2["residual_rel"]), "E4_normalwash_rel": e4["rel_motion"],
                "evidence_bound": bound, "evidence_pass": bool(case and case["pass"]), "evidence_failed": failed_ev,
                "reason": "" if ok else "; ".join(why)})
    return out


def g2e_a1(cx: Ctx, phi_tab: np.ndarray, key: str) -> dict:
    """OI-70 amendment A1 (POST-OBSERVATION criterion, docs/m12_oi70_amendment1.md section 7) for model A after G2 and
    G2-E failed: the evidence record (E1a / E1b / E1c, E2-E7 unchanged, negative controls) bound by SHA-256 to the result
    file, table, table basis and the original G2-E evidence, plus the live re-checks E1a, E2, E4, b2 / b3 / b3', b4."""
    out = {"gate": "G2-E/A1", "ok": False, "criterion": "post-observation amendment", "amendment": "docs/m12_oi70_amendment1.md",
           "signs": None}
    if not OI70_A1_EVIDENCE.exists():
        out["reason"] = "no A1 evidence record (tools/m12/oi70_amendment1.py)"
        return out
    ev = json.loads(OI70_A1_EVIDENCE.read_text(encoding="utf-8"))
    case = next((c for c in ev.get("cases", []) if c.get("table_case") == key), None)
    bind = ev.get("binding_sha256", {})
    bound = bool(case is not None and bind.get("dcp_table") == dcp_table()["sha256"]
                 and bind.get("table_basis") == D._file_sha256(TABLE_BASIS)
                 and OI70_EVIDENCE.exists() and bind.get("original_G2E_evidence") == D._file_sha256(OI70_EVIDENCE)
                 and case["inputs_sha256"]["results_file"] == D.sha256_file(cx.path))
    if not bound:
        out["reason"] = "the A1 evidence record does not match the result file / table / table basis / G2-E evidence on disk"
        return out
    t = dcp_table()
    act, ina = case["selection"]["active"], case["selection"]["inactive"]
    S_doc = np.asarray(ev["documented_signs"], float)
    D_ = t["arrays"][f"D_{key}"]
    neg_live = A1.negligible_columns(D_)
    sel_ok = bool(case["selection"]["ok"] and [int(i) for i in np.flatnonzero(neg_live)] == list(ina))
    xi = cx.point("crit")["xi"]
    xi = FL.n1_factor(cx.w_if @ xi) * xi
    k_f = float(t["arrays"][f"k_{key}"])
    e1a = A1.identify_active(cx.phi_s, phi_tab, cx.n_pts, act, expected_signs=S_doc)
    S_rev = np.ones(len(cx.mode_id))
    S_rev[act] = e1a["signs_active"]
    live_b = []
    for m in ina:
        st = A1.inactive_structural(cx.phi_s, phi_tab, cx.n_pts, m, act, expected_sign=S_doc[m])
        S_rev[m] = st["sign"]
        live_b += [st, A1.inactive_normalwash(cx.c.H_xj, cx.c.H_j, k_f, cx.b_ref, cx.phi_s, phi_tab, m, st["sign"], xi)]
    e2 = EQ.w_rows_identity(cx.phi_s, phi_tab, S_rev, cx.n_pts)
    keep = [i for i, m in enumerate(cx.mode_id) if m not in t["cases"][key].get("negligible_modes", [])]
    e4 = EQ.normalwash_equivalence(cx.c.H_xj, cx.c.H_j, k_f, cx.b_ref, cx.phi_s, phi_tab, S_rev, xi, keep)
    live = [e1a, e2, e4, *live_b]
    same_signs = S_rev.astype(int).tolist() == case["S_rev"]
    why = [f"{e['check']}: {e['reason']}" for e in live if not e["ok"]]
    if not sel_ok:
        why.append("active-subspace selection not confirmed (rule R-M8.6 on the table vs the record)")
    if not same_signs:
        why.append("live sign map differs from the record")
    if not case["pass"]:
        why.append("A1 evidence record: not passed")
    ok = bool(case["pass"] and sel_ok and same_signs and all(e["ok"] for e in live))
    out.update({"ok": ok, "signs": S_rev.astype(int).tolist() if ok else None, "active": act, "inactive": ina,
                "E1a_T_dev_max": e1a["T_dev_max"], "E1a_kappa": e1a["kappa_A"], "E1a_tol": e1a["tol"],
                "E1b_ok": bool(all(e["ok"] for e in live_b) and all(v["ok"] for v in case["E1b"].values())),
                "E1c_ok": bool(case["E1c"]["ok"]), "E2_E7_unchanged": bool(all(case["E2_E7_unchanged"].values())),
                "controls_failed_as_required": bool(all(v["failed_as_required"] for v in case["negative_controls"].values())),
                "reason": "" if ok else "; ".join(why)})
    return out


def g2rb(cx: Ctx, key: str) -> dict:
    """OI-70 route G2-RB for model B after G2 failed (POST-OBSERVATION criterion, docs/m12_1_oi70_B_preregistration.md
    section 5): the evidence record (RB1-RB7 per Mach, negative controls N1-N9) bound by SHA-256 to the derived asset,
    the stored table, the table basis, the interface field, the coupling spec and the result file (RB8), plus the live
    re-checks RB3 (original G2 of the run basis against the asset's Phi_run, all signs +1), the asset's k = table k_f and
    the R-M8.6 negligible columns. G3-G5 then run unchanged on the derived table."""
    out = {"gate": "G2-RB", "ok": False, "criterion": "post-observation route", "signs": None,
           "preregistration": "docs/m12_1_oi70_B_preregistration.md"}
    if not (OI70_B_RB_ASSET.exists() and OI70_B_RB_EVIDENCE.exists()):
        out["reason"] = "no G2-RB asset / evidence record (tools/m12_1/build_b_run_basis.py)"
        return out
    ev = json.loads(OI70_B_RB_EVIDENCE.read_text(encoding="utf-8"))
    case = next((c for c in ev.get("cases", []) if c.get("table_case") == key), None)
    bind = ev.get("binding_sha256", {})
    spec = D.coupling_of(cx.run_id)[1]
    iface = (spec.parent / json.loads(spec.read_text(encoding="utf-8"))["interface_field"]).resolve()
    a = rb_asset()
    bound = bool(case is not None and bind.get("asset") == a["sha256"] and bind.get("dcp_table") == dcp_table()["sha256"]
                 and bind.get("table_basis") == D._file_sha256(TABLE_BASIS) and bind.get("interface") == D._file_sha256(iface)
                 and bind.get("coupling_spec") == D._file_sha256(spec)
                 and case.get("results_file_sha256") == D.sha256_file(cx.path))
    if not bound:
        out["reason"] = ("the G2-RB evidence record does not match the asset / table / table basis / interface field / "
                         "coupling spec / result file on disk")
        return out
    g2 = PR.basis_sign_map(cx.phi_s, a["arrays"]["Phi_run"])
    rb3 = bool(g2["ok"] and all(s_ == 1 for s_ in g2["signs"]))
    k_ok = bool(f"k_{key}" in a["arrays"] and float(a["arrays"][f"k_{key}"]) == float(dcp_table()["arrays"][f"k_{key}"]))
    Dr = a["arrays"].get(f"D_run_{key}")
    neg = [] if Dr is None else [int(m) for m, n_ in zip(cx.mode_id, RBM.negligible_columns(Dr)) if n_]
    neg_ok = bool(Dr is not None and neg == a["meta"]["cases"][key]["negligible_modes"])
    ctl = bool(ev.get("controls_failed_as_required"))
    why = [] if rb3 else [f"RB3: the run basis is not the asset basis (G2 residual {max(g2['residual_rel'] or [0]):.3e}, "
                          f"signs {g2['signs']})"]
    why += [] if k_ok else ["the asset k differs from the table k_f"]
    why += [] if neg_ok else ["negligible columns differ from the asset record"]
    why += [] if case["pass"] else ["G2-RB evidence record: not passed"]
    why += [] if ctl else ["negative controls did not all fail"]
    ok = bool(case["pass"] and ctl and rb3 and k_ok and neg_ok)
    out.update({"ok": ok, "signs": [1] * len(cx.mode_id) if ok else None, "RB3_G2_residual_max": max(g2["residual_rel"] or [0]),
                "RB_evidence": {k: bool(case[k]["ok"]) for k in ("RB1", "RB2", "RB3", "RB4", "RB5", "RB6", "RB7")},
                "evidence_pass": bool(case["pass"]), "controls_failed_as_required": ctl, "negligible_modes": neg,
                "reason": "" if ok else "; ".join(why)})
    return out


def route_table(G: dict) -> tuple[np.ndarray, float, list]:
    """(D [1/m], k_f, negligible mode ids) of the Delta c_p source the gates accepted: the derived run-basis table for
    G2-RB, otherwise the stored table."""
    key = G["table_case"]
    if G.get("dcp_route") == "G2-RB":
        a = rb_asset()
        return a["arrays"][f"D_run_{key}"], float(a["arrays"][f"k_{key}"]), a["meta"]["cases"][key]["negligible_modes"]
    t = dcp_table()
    return t["arrays"][f"D_{key}"], float(t["arrays"][f"k_{key}"]), t["cases"][key].get("negligible_modes", [])


def gates(cx: Ctx) -> dict:
    """G1-G5 for the critical point (pre-registration section 4). Returns {'P3': bool, 'P4a': bool, 'gates': [...],
    'reason': ...}; stops at the first failed gate of a chain (later gates are not evaluated)."""
    tc = _table_case(cx)
    if tc is None:
        return {"P3": False, "P4a": False, "gates": [], "reason": "no stored Delta c_p table for this case (tables exist "
                "for the nine AGARD 445.6 cases R / A / B at M 0.499 / 0.678 / 0.901 only)"}
    if cx.crit_index() is None:
        return {"P3": False, "P4a": False, "gates": [], "reason": "this sweep has no critical (g = 0) point"}
    t = dcp_table()
    key = f"{cx.model}_M{mach_tag(cx.mach)}"
    D_ = t["arrays"][f"D_{key}"]
    pm = cx.c.panelmesh
    corners = np.asarray(pm.nodes, float)[np.asarray(pm.panel_nodes, int)][:, :, :2]
    out = []
    g1 = PR.mesh_identity(corners, t["arrays"]["corners"]); out.append(g1)
    g2 = PR.basis_sign_map(cx.phi_s, table_basis(cx.model)) if g1["ok"] else None
    g3 = ge = ga1 = grb = None
    signs = None
    D_r, k_r, neg_r = D_, float(t["arrays"][f"k_{key}"]), tc.get("negligible_modes", [])
    if g2 is not None:
        out.append(g2)
        signs = g2["signs"] if g2["ok"] else None
        if not g2["ok"] and cx.model == "B":           # OI-70 B: post-observation route G2-RB; G2 stays FAIL
            grb = g2rb(cx, key); out.append(grb)
            if grb["ok"]:
                signs = grb["signs"]
                a = rb_asset()
                D_r, k_r, neg_r = a["arrays"][f"D_run_{key}"], float(a["arrays"][f"k_{key}"]), grb["negligible_modes"]
        if not g2["ok"] and cx.model == "A":           # OI-70: G2 stays FAIL; G2-E is an additional, stricter route
            ge = g2e(cx, table_basis("A"), key); out.append(ge)
            signs = ge["signs"] if ge["ok"] else None
            if not ge["ok"]:                            # OI-70 amendment A1 (post-observation; G2 and G2-E stay FAIL)
                ga1 = g2e_a1(cx, table_basis("A"), key); out.append(ga1)
                signs = ga1["signs"] if ga1["ok"] else None
        if signs is not None:
            g3 = PR.k_agreement(float(cx.a["pk_crit_k"][cx.crit_index()]), k_r); out.append(g3)
    p3 = bool(g1["ok"] and signs is not None and g3 and g3["ok"])
    p4 = False
    if p3:
        keep = [i for i, m in enumerate(cx.mode_id) if m not in neg_r]
        QD = WK.table_gaf(cx.h_modes, cx.area_nz, D_r, signs)
        Qr = cx.Qk(k_r)
        g4 = WK.gaf_consistency(QD, Qr, keep=keep); g4["kept_modes"] = [cx.mode_id[i] for i in keep]; out.append(g4)
        if g4["ok"]:
            pt = cx.point("crit")
            f = FL.n1_factor(cx.w_if @ pt["xi"])
            xi = f * pt["xi"]
            Wp = WK.panel_work(pt["q"], cx.area_nz, cx.h_modes @ xi, PR.dcp(D_r, signs, xi))
            g5 = WK.energy_balance(Wp); out.append(g5)
            p4 = bool(g5["ok"])
    failed = [g for g in out if not g["ok"]]
    if ge is not None and ge["ok"]:
        failed = [g for g in failed if g["gate"] != "G2"]     # G2 stays FAIL in the list; G2-E replaces it as the route
    a1_ok = ga1 is not None and ga1["ok"]
    if a1_ok:                                             # G2 and G2-E stay FAIL in the list; A1 is the route
        failed = [g for g in failed if g["gate"] not in ("G2", "G2-E")]
    rb_ok = grb is not None and grb["ok"]
    if rb_ok:                                             # G2 stays FAIL in the list; G2-RB is the route (derived table)
        failed = [g for g in failed if g["gate"] != "G2"]
    reason = "" if not failed else f"gate {failed[0]['gate']} failed: {failed[0]['reason']}"
    if ge is not None and not ge["ok"] and not a1_ok:
        reason += f"; OI-70 equivalence gate G2-E failed: {ge['reason']}"
        if ga1 is not None:
            reason += f"; post-observation amendment A1 failed: {ga1['reason']}"
    if cx.model == "B" and g2 is not None and not g2["ok"] and not rb_ok:
        reason += f"; {OI70_B_REASON}"
        if grb is not None:
            reason += f"; run-basis route G2-RB failed: {grb['reason']}"
    return {"P3": p3, "P4a": p4, "gates": out, "table_case": key, "signs": signs,
            "basis_route": None if signs is None else (A1_ROUTE if a1_ok else RB_ROUTE if rb_ok else
                                                      "G2-E (OI-70 basis equivalence, not identity)" if ge and ge["ok"] else "G2"),
            "basis_label": (A1_LABEL if a1_ok else RB_LABEL if rb_ok else None) if signs is not None else None,
            "basis_short": (A1_SHORT if a1_ok else RB_SHORT if rb_ok else None) if signs is not None else None,
            "dcp_route": "G2-RB" if rb_ok else "table",
            "reason": reason}


@functools.lru_cache(maxsize=12)
def _gates_cached(run_id: str, sweep_id: str, key: tuple) -> dict:
    return gates(ctx(run_id, sweep_id))


def gates_of(run_id: str, sweep_id: str) -> dict:
    return _gates_cached(run_id, sweep_id, D._mtime_key(D.results_path(run_id, sweep_id), DCP_TABLE, OI70_EVIDENCE,
                                                        OI70_A1_EVIDENCE, OI70_B_RB_ASSET, OI70_B_RB_EVIDENCE))


def _jg(g: dict) -> dict:
    return {k: (D.jarr(np.asarray(v)) if isinstance(v, (list, np.ndarray)) and k != "kept_modes" else v) for k, v in g.items()}


def availability(run_id: str, sweep_id: str) -> dict:
    cx = ctx(run_id, sweep_id)
    G = gates_of(run_id, sweep_id)
    gaf_ok = cx.a["gaf_Q"].size > 0
    p3_reason = G["reason"] if not G["P3"] else ""
    return {"schema": SCHEMA, "run": run_id, "sweep": sweep_id, "labels": labels(cx),
            "fields": {
                "P2": {"available": True, "points": "every valid stored p-k point and the critical point; structural modes"},
                "P3": {"available": G["P3"], "points": ("critical point only" + (f"; {G['basis_label']}" if G.get("basis_label") else ""))
                       if G["P3"] else "none",
                       "reason": p3_reason, "other_points": P7_REASON},
                "P4a": {"available": G["P4a"], "points": ("critical point only" + (f"; {G['basis_label']}" if G.get("basis_label") else ""))
                        if G["P4a"] else "none",
                        "reason": G["reason"] if not G["P4a"] else "", "other_points": P7_REASON},
                "P4b": {"available": bool(gaf_ok), "reason": "" if gaf_ok else "no GAF table stored with the result",
                        "note": "work of harmonic motion at each root's k; physical only near g = 0 (OI-27)"},
                "P5": {"available": True}},
            "gates": [_jg(g) for g in G["gates"]], "table_case": G.get("table_case"),
            "basis_route": G.get("basis_route"), "basis_label": G.get("basis_label"), "basis_short": G.get("basis_short"),
            "dcp_route": G.get("dcp_route")}


# ------------------------------------------------------------------------------------------------ P2 fields
def field(run_id: str, sweep_id: str, point: str = "crit") -> dict:
    """N1-normalised complex displacement on the interface points (w, dw/dx, dw/dy) and the aero nodes (w, display),
    with amplitude and phase per component (src postproc.fields). Structural modes: point = 'mode<id>' (real, per unit
    modal coordinate, no N1)."""
    cx = ctx(run_id, sweep_id)
    n = cx.n_pts
    nodes = np.asarray(cx.c.panelmesh.nodes, float)
    Hn = cx.c.spline.H(nodes[:, :2])
    m = re.fullmatch(r"mode(\d+)", point or "")
    if m:
        mid = int(m.group(1))
        if mid not in cx.mode_id:
            raise PostError("BAD_POINT", f"mode {mid} is not a mode of this result")
        xi = np.zeros(len(cx.mode_id), complex); xi[cx.mode_id.index(mid)] = 1.0
        f, norm, lab = 1.0, "per unit modal coordinate (unit modal mass, Phi^T M Phi = I kg; xi in m)", f"structural mode {mid}"
        valid = True
    else:
        pt = cx.point(point)
        if not pt["valid"]:
            return {"schema": SCHEMA, "available": False, "reason": "invalid p-k point (non-oscillatory, unconverged or "
                    "failed checks): no stored mode shape", "labels": labels(cx)}
        f = FL.n1_factor(cx.w_if @ pt["xi"])
        xi = f * pt["xi"]
        norm = ("N1: eigenvector scaled so that max |w| over the structural interface points = 1 m (per m of peak "
                "interface displacement amplitude); display phase = stored phase reference (pure rotation)")
        lab, valid = pt["label"], True
    u = FL.assemble(cx.phi_s, xi)
    comps = {"w": u[:n], "dw_dx": u[n:2 * n], "dw_dy": u[2 * n:], "w_aero": FL.assemble(Hn @ cx.phi_s, xi)}
    units = {"w": "m", "dw_dx": "-", "dw_dy": "-", "w_aero": "m"}
    if not m:
        units = {"w": "m/m", "dw_dx": "1/m", "dw_dy": "1/m", "w_aero": "m/m"}
    out = {}
    for k, z in comps.items():
        out[k] = {"re": D.jarr(z.real), "im": D.jarr(z.imag), "abs": D.jarr(np.abs(z)), "phase_deg": D.jarr(FL.phase_deg(z)),
                  "units": units[k]}
    return {"schema": SCHEMA, "available": valid, "run": run_id, "sweep": sweep_id, "point": point, "label": lab,
            "n1_factor_per_m": f, "normalisation": norm, "components": out,
            "location": {"w": "interface points", "dw_dx": "interface points", "dw_dy": "interface points",
                         "w_aero": "DLM panel nodes (coupling spline; display only)"},
            "magnification": "display factor on geometry only; colour values are these physical values",
            "labels": labels(cx)}


# ------------------------------------------------------------------------------------------------ P3 / P4a
def pressure(run_id: str, sweep_id: str, point: str = "crit") -> dict:
    cx = ctx(run_id, sweep_id)
    if point != "crit":
        return {"schema": SCHEMA, "available": False, "reason": P7_REASON, "labels": labels(cx)}
    G = gates_of(run_id, sweep_id)
    if not G["P3"]:
        return {"schema": SCHEMA, "available": False, "reason": G["reason"], "gates": [_jg(g) for g in G["gates"]],
                "labels": labels(cx)}
    D_, _, neg = route_table(G)
    signs = G["signs"]
    pt = cx.point("crit")
    f = FL.n1_factor(cx.w_if @ pt["xi"])
    xi = f * pt["xi"]
    z = PR.dcp(D_, signs, xi)
    modal = []
    for i, mid in enumerate(cx.mode_id):
        e = np.zeros(len(cx.mode_id)); e[i] = 1.0
        zi = PR.dcp(D_, signs, e)                                   # per unit modal coordinate of the RESULT basis
        modal.append({"mode": mid, "re": D.jarr(zi.real), "im": D.jarr(zi.imag),
                      "negligible": mid in neg,
                      "note": "negligible: in-plane mode, values are FE round-off without physical meaning (OI-51)"
                              if mid in neg else ""})
    g3 = next(g for g in G["gates"] if g["gate"] == "G3")
    return {"schema": SCHEMA, "available": True, "run": run_id, "sweep": sweep_id, "point": "crit", "label": pt["label"],
            "quantity": "Delta c_p = c_p,lower - c_p,upper (positive +z)", "units": "1/m (per m of peak interface displacement)",
            "normalisation": "N1 (max |w| over the interface points = 1 m)", "k_crit": g3["k_crit"], "k_f_table": g3["k_f"],
            "k_rel_diff": g3["rel_diff"], "re": D.jarr(z.real), "im": D.jarr(z.imag), "abs": D.jarr(np.abs(z)),
            "phase_deg": D.jarr(FL.phase_deg(z)), "modal": modal, "modal_units": "1/m per unit modal coordinate",
            "gates": [_jg(g) for g in G["gates"]], "labels": labels(cx),
            "provenance": provenance(cx, table=True, route=G.get("dcp_route")),
            "basis_route": G.get("basis_route"), "basis_label": G.get("basis_label"), "basis_short": G.get("basis_short")}


# ------------------------------------------------------------------------------------------------ M13 phase synchronisation
SYNC_TOL = 1e-12
SYNC_LABEL = ("harmonic modal representation at the stored k_f (linear, time dependence e^{+i omega t}): displacement "
              "Re[u e^{i theta}] and pressure Re[Delta c_p e^{i theta}] of the SAME modal coordinate vector at the same "
              "phase theta; amplitude normalised (N1) and magnified for display only; not a time-domain simulation")


def sync(run_id: str, sweep_id: str) -> dict:
    """M13 criterion P1 (docs/m13_preregistration.md section 3): is the modal coordinate vector that the page superposes
    for the displacement of the critical point (data.results crit_x: stored phase factor x stored eigenvector) the one
    used for Delta c_p (pressure(): N1 x the same)? Enabled only if xi_p = c xi_u with c real > 0 to SYNC_TOL, the P3
    gate passed and a critical point exists. Nothing is recomputed from aerodynamics; both vectors are stored data."""
    cx = ctx(run_id, sweep_id)
    out = {"schema": SCHEMA, "run": run_id, "sweep": sweep_id, "point": "crit", "tol": SYNC_TOL, "label": SYNC_LABEL,
           "enabled": False}
    G = gates_of(run_id, sweep_id)
    if not G["P3"]:
        out["reason"] = "Delta c_p not available for this result: " + (G["reason"] or "gate failed")
        return out
    ic = cx.crit_index()
    if ic is None:
        out["reason"] = "no critical (g = 0) point"
        return out
    res = D.results(run_id, sweep_id)
    xu = np.asarray(res["crit_x"]["re"][ic], float) + 1j * np.asarray(res["crit_x"]["im"][ic], float)   # page (displacement)
    pt = cx.point("crit")
    xp = FL.n1_factor(cx.w_if @ pt["xi"]) * pt["xi"]                                                # pressure()
    if not (np.all(np.isfinite(xu)) and np.all(np.isfinite(xp)) and np.linalg.norm(xu) > 0):   # M13 review B SYNC-005
        out["reason"] = "the stored coordinate vector of the critical point is zero or not finite"
        return out
    c = complex(np.vdot(xu, xp) / np.vdot(xu, xu))
    resid = float(np.linalg.norm(xp - c * xu) / np.linalg.norm(xu))
    ok = resid <= SYNC_TOL and abs(c.imag) <= SYNC_TOL * abs(c) and c.real > 0
    out.update({"candidate_index": ic, "c_re": c.real, "c_im": c.imag, "residual_rel": resid,
                "n1_factor_per_m": FL.n1_factor(cx.w_if @ pt["xi"]), "k_f_table": next(g for g in G["gates"] if g["gate"] == "G3")["k_f"],
                "route": G.get("basis_route"), "enabled": bool(ok),
                "reason": "" if ok else f"the displacement and pressure coordinate vectors differ (c = {c:.6g}, residual {resid:.2e})"})
    return out


def work(run_id: str, sweep_id: str) -> dict:
    """P4a panel work at k_f (if gated in) and P4b generalised / modal work along the sweep."""
    cx = ctx(run_id, sweep_id)
    G = gates_of(run_id, sweep_id)
    out = {"schema": SCHEMA, "run": run_id, "sweep": sweep_id, "labels": labels(cx),
           "sign": "W > 0: energy from the air into the structure per cycle (destabilising)"}
    if G["P4a"]:
        D_, _, _ = route_table(G)
        signs = G["signs"]
        pt = cx.point("crit")
        f = FL.n1_factor(cx.w_if @ pt["xi"])
        xi = f * pt["xi"]
        Wp = WK.panel_work(pt["q"], cx.area_nz, cx.h_modes @ xi, PR.dcp(D_, signs, xi))
        QD = WK.table_gaf(cx.h_modes, cx.area_nz, D_, signs)
        area = np.asarray(cx.c.aeromesh.area, float)
        out["panel"] = {"available": True, "label": pt["label"], "W_p": D.jarr(Wp), "W_p_units": "J per m^2 of peak interface displacement",
                        "density": D.jarr(Wp / area), "density_units": "J/m^2 per m^2 of peak interface displacement",
                        "fraction": D.jarr(Wp / np.abs(Wp).sum()), "sum_W": float(Wp.sum()), "sum_abs_W": float(np.abs(Wp).sum()),
                        "generalised_W_table": WK.generalised_work(pt["q"], QD, xi),
                        "modal_W_table": D.jarr(WK.modal_work(pt["q"], QD, xi)), "mode_id": cx.mode_id,
                        "q_Pa": pt["q"], "k_crit": pt["k"], "normalisation": "N1",
                        "gates": [_jg(g) for g in G["gates"]], "provenance": provenance(cx, table=True, route=G.get("dcp_route")),
                        "basis_route": G.get("basis_route"), "basis_label": G.get("basis_label"),
                        "basis_short": G.get("basis_short")}
    else:
        out["panel"] = {"available": False, "reason": G["reason"] or "gate failed", "other_points": P7_REASON,
                        "gates": [_jg(g) for g in G["gates"]]}
    out["sweep_work"] = sweep_work(cx)
    return out


def sweep_work(cx: Ctx) -> dict:
    """P4b: W(V) and W_i(V) per branch at every valid stored p-k point with k inside the GAF table, N1-normalised, plus
    the residual of the exact p-k energy identity relative to q ||Q|| ||xi||^2 (oracle O4.4)."""
    a = cx.a
    nR, nV = a["pk_p"].shape
    W = np.full((nR, nV), np.nan); Wi = np.full((nR, nV, len(cx.mode_id)), np.nan); res = np.full((nR, nV), np.nan)
    skipped = {"invalid": 0, "k_outside_table": 0}
    for r in range(nR):
        for i in range(nV):
            if not (a["pk_status"][r, i] != 2 and a["pk_oscillatory"][r, i] and a["pk_converged"][r, i]):
                skipped["invalid"] += 1
                continue
            k = float(a["pk_k"][r, i])
            try:
                Q = cx.Qk(k)
            except ValueError:
                skipped["k_outside_table"] += 1
                continue
            xi0 = a["pk_phase_ref_factor"][r, i] * a["pk_x_raw"][r, i]
            xi = FL.n1_factor(cx.w_if @ xi0) * xi0
            V = float(a["pk_V"][i]); q = 0.5 * cx.rho * V * V
            W[r, i] = WK.generalised_work(q, Q, xi)
            Wi[r, i] = WK.modal_work(q, Q, xi)
            idn = WK.pk_energy_identity(complex(a["pk_p"][r, i]), xi, q, Q, cx.B)
            res[r, i] = abs(idn["residual"]) / idn["scale"]
    return {"V": D.jarr(a["pk_V"]), "W": D.jarr(W), "W_modal": D.jarr(Wi), "mode_id": cx.mode_id,
            "units": "J per m^2 of peak interface displacement (N1)", "identity_residual_rel": D.jarr(res),
            "identity_max_rel": float(np.nanmax(res)) if np.isfinite(res).any() else None, "skipped": skipped,
            "interpolation": "%s / low-k %s (the run's settings; no extrapolation)" % _interp_settings(cx.meta),
            "note": "work of harmonic motion at each root's k (p-k approximation); physical only near g = 0 (OI-27)"}


# ------------------------------------------------------------------------------------------------ P5
def diagnostics(run_id: str, sweep_id: str) -> dict:
    cx = ctx(run_id, sweep_id)
    a = cx.a
    valid = (a["pk_status"] != 2) & a["pk_converged"].astype(bool)
    osc = a["pk_oscillatory"].astype(bool)
    x = a["pk_phase_ref_factor"][..., None] * a["pk_x_raw"]
    part = DG.participation(x)
    part = np.where((valid & osc)[..., None], part, np.nan)
    rl = DG.root_locus(a["pk_p"], osc, valid)
    nR = a["pk_p"].shape[0]
    inert = [bool(v) for v in a["pk_inert_branch"]]
    pairs = []
    for i in range(nR):
        for j in range(i + 1, nR):
            if inert[i] or inert[j]:
                continue
            m = DG.pair_metrics(a["pk_p"][i], a["pk_p"][j], x[i], x[j])
            ok = valid[i] & valid[j] & osc[i] & osc[j]
            for k in m:
                m[k] = np.where(ok, m[k], np.nan)
            lab = DG.pair_labels(np.nan_to_num(m["df"], nan=np.inf), np.nan_to_num(m["delta"], nan=np.inf), np.nan_to_num(m["mac"], nan=0.0))
            pairs.append({"a": i, "b": j, "df": D.jarr(m["df"]), "delta": D.jarr(m["delta"]), "mac": D.jarr(m["mac"]),
                          "eigenvalue_coalescence": D.jarr(lab["eigenvalue_coalescence"] & ok),
                          "frequency_proximity": D.jarr(lab["frequency_proximity"] & ok),
                          "mode_similarity": D.jarr(lab["mode_similarity"] & ok),
                          "min_df": float(np.nanmin(m["df"])) if np.isfinite(m["df"]).any() else None,
                          "min_delta": float(np.nanmin(m["delta"])) if np.isfinite(m["delta"]).any() else None,
                          "max_mac": float(np.nanmax(m["mac"])) if np.isfinite(m["mac"]).any() else None,
                          "any_coalescence": bool((lab["eigenvalue_coalescence"] & ok).any())})
    return {"schema": SCHEMA, "run": run_id, "sweep": sweep_id, "V": D.jarr(a["pk_V"]), "mode_id": cx.mode_id,
            "participation": D.jarr(part), "root_locus": {k: D.jarr(v) for k, v in rl.items()}, "inert": inert,
            "pairs": pairs, "thresholds": DG.pair_labels(np.zeros(1), np.zeros(1), np.zeros(1))["thresholds"],
            "note": ("frequency proximity, eigenvalue distance and mode similarity are separate quantities; none of them "
                     "identifies a flutter mechanism"), "labels": labels(cx)}
