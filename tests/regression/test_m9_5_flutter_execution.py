"""M9.5 regression: case-driven GAF and p-k flutter execution (docs/m9_5_preregistration.md §4; report
verification_logs/M9_5_verification_report.md).

Records (written by the tools, checked here; recomputation with ``--check`` is part of N1):
  results/m9_5/regression/m9_5_agard_regression.json   A1-A9 (nine frozen cases)
  results/m9_5/regression/m9_5_disguise.json           D1-D8
  results/m9_5/regression/m9_5_negative_examples.json  G1 / T10
  results/m9_5/regression/m9_5_hump_search.json        T8 search record
Results files: results/m9_5/agard445_6/*, results/m9_5/synthetic_plate/* (aerocase-flutter-results/1).
The legacy Q_ss caches are Git-excluded external assets; tests that need them are skipped without them.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from aerocase import flutterio  # noqa: E402
from aerocase.schema import Validator  # noqa: E402

PY = sys.executable
REG = ROOT / "results" / "m9_5" / "regression"
RES = ROOT / "results" / "m9_5"
QSS = [ROOT / "work/m3b/qss_32x64_M0p499.npz", ROOT / "work/m3b/qss_32x64_M0p678.npz", ROOT / "work/m7/qss_32x64_M0p901.npz"]
needs_qss = pytest.mark.skipif(not all(p.exists() for p in QSS), reason="Git-excluded legacy Q_ss caches not present")
#: preregistered criteria that fail and are documented as deviations (report §5, DEV-1): strongly damped p-k roots
DEVIATIONS = {"A|0.499": ["A3"], "B|0.499": ["A3"]}


def _j(name):
    return json.loads((REG / name).read_text(encoding="utf-8"))


def _tool(*a):
    return subprocess.run([PY, *map(str, a)], capture_output=True, text=True, cwd=ROOT)


# ------------------------------------------------------------------------------------------------ builders
@pytest.mark.parametrize("tool", ["tools/m9_5/make_schemas.py", "tools/m9_5/build_runs.py",
                                  "tools/m9_5/hump_search.py"])          # DEV-5: re-derived from the tracked logs
def test_builders_reproduce_byte_exactly(tool):
    r = _tool(ROOT / tool, "--check")
    assert r.returncode == 0, r.stdout + r.stderr


# ------------------------------------------------------------------------------------------------ A (Task 6)
def test_agard_regression_passes_except_the_documented_deviations():
    rec = _j("m9_5_agard_regression.json")
    assert rec["failed_preregistered_criteria"] == DEVIATIONS
    assert set(rec["cases"]) == {f"{m}|{M}" for m in "RAB" for M in (0.499, 0.678, 0.901)}
    for k, v in rec["cases"].items():
        assert v["criteria"]["A1"] and v["criteria"]["A2"] and v["criteria"]["A4"], k
        assert v["criteria"]["A5"] and v["criteria"]["A6"] and v["criteria"]["A7"], k
        assert v["scope"] == ("extended" if k.endswith("0.901") else "validation")
    for k, v in rec["decomposition"].items():                       # A8: the frozen-chain inputs reproduce exactly
        assert v["pass"] and v["label"].startswith("diag:"), k
        assert max(v["flutter_rel"].values()) == 0.0 and v["curves"]["max_abs_dg"] == 0.0


def test_agard_regression_tolerances_are_the_preregistered_ones():
    rec = _j("m9_5_agard_regression.json")
    t = {k: v["tolerances"] for k, v in rec["cases"].items()}
    assert t["R|0.499"] == {"flutter": 1e-9, "dg": 1e-9, "df": 1e-9, "eig": 1e-9, "gaf": 1e-12, "part": 1e-9, "V": 1e-9}
    assert t["A|0.499"]["flutter"] == 2e-6 and t["A|0.499"]["dg"] == 1e-5 and t["A|0.499"]["gaf"] == 1e-6
    assert t["B|0.499"]["flutter"] == 5e-3 and t["B|0.499"]["gaf"] == 1e-2 and t["B|0.499"]["eig"] == 1e-3


def test_deviation_DEV1_is_confined_to_strongly_damped_roots():
    """A3 fails only where |g| >> 1 near a non-oscillatory coalescence (OI-27: not physical); bounded so it cannot grow."""
    rec = _j("m9_5_agard_regression.json")
    for k in DEVIATIONS:
        c = rec["cases"][k]["curves"]
        assert abs(c["worst_point"]["g_frozen"]) > 10 and c["worst_point"]["branch"] == 1
        ph = c["post_hoc_abs_g_le_1"]
        tol = rec["cases"][k]["tolerances"]
        assert ph["max_abs_dg"] <= tol["dg"] and ph["max_rel_df"] <= tol["df"]
    assert rec["cases"]["A|0.499"]["curves"]["max_abs_dg"] <= 6e-4
    assert rec["cases"]["B|0.499"]["curves"]["max_abs_dg"] <= 1.6


def test_R_reproduces_the_frozen_predictions_to_round_off():
    rec = _j("m9_5_agard_regression.json")
    for M in (0.499, 0.678, 0.901):
        v = rec["cases"][f"R|{M}"]
        assert max(x["rel"] for x in v["flutter"].values()) <= 1e-12
        assert v["eigenvector"]["critical_1_minus_mac"] <= 1e-15 and v["gaf"]["max_entry_normalised"] <= 1e-13


# ------------------------------------------------------------------------------------------------ D (Task 7)
def test_disguises_record():
    rec = _j("m9_5_disguise.json")
    c = rec["cases"]
    for n in ("D1", "D3", "D4", "D5", "D6", "D7", "D7c"):
        assert c[n]["pass"], n
    for n in ("D4", "D5"):
        assert c[n]["gaf_pass"] and all(v["gaf_rel"] <= 1e-14 for v in c[n]["sweeps"].values())
    for n in ("D2", "D8"):                                             # rejected by the M9.4 L2 round-off gate (OI-56)
        g = c[n]["gate_rejection"]
        assert not c[n]["pass"] and g["l2_gate"]["only_L2_fails"] and g["l2_gate"]["L2_tolerance"] == 1e-12
        assert max(g["l2_gate"]["L2_equilibrium_rel_err"].values()) < 1.5e-12
        assert c[n]["diag_relaxed_L2"]["label"].startswith("diag:")
    assert c["D2"]["diag_relaxed_L2"]["pass"]
    d8 = c["D8"]["diag_relaxed_L2"]
    assert d8["pass"]                                                  # preregistered D8: Q_ss and V, f, k only
    for n in ("D7c",):
        assert c[n]["sweeps"]["sweep_tp3_M0p499"]["curves_criterion_applied"] is False
    assert d8["sweeps"]["sweep_tp3_M0p499"]["curves_criterion_applied"] is False
    assert d8["qss_pass"] and max(d8["sweeps"]["sweep_tp3_M0p499"]["rel"].values()) <= 1e-8
    assert d8["sweeps"]["sweep_tp3_M0p499"]["post_hoc_max_abs_dg_abs_g_le_1"] <= 1e-8
    assert c["D7c"]["qss_rel"] <= 1e-10
    assert set(rec["not_executed"]) == {"D7_full_fresh_dlm", "D8_full_fresh_dlm", "D7c_D8_other_mach"}


# ------------------------------------------------------------------------------------------------ G1 / T10
def test_negative_examples_record_covers_every_fatal_code_without_numerical_work():
    rec = _j("m9_5_negative_examples.json")
    assert rec["all_pass"] and rec["fatal_codes_not_covered"] == []
    for k, v in rec["examples"].items():
        assert v["pass"] and v["codes"] == sorted(set(v["expected"])), k
        assert all(n == 0 for n in v["numerical_work"].values()), k


PLATE_STORE = ROOT / "work/m9_5/aero_matrices"


@pytest.mark.parametrize("eid", ["coupling_frame", "modes_coupling_subset", "flight_sweep_unknown", "store_tampered_array"])
def test_negative_examples_live_sample(tmp_path, eid):
    """Live re-run of a sample of the recorded negative examples. store_tampered_array tampers with a copy of the plate
    aero-matrix store file, a Git-excluded work/ asset (OI-62): without it that example is skipped (the recorded result of
    all examples is checked above); the other examples need no excluded asset and always run."""
    if eid == "store_tampered_array" and not (PLATE_STORE.exists() and any(PLATE_STORE.glob("*.npz"))):
        pytest.skip("plate aero-matrix store (Git-excluded work/) not present")
    sys.path.insert(0, str(ROOT / "tools" / "m9_5"))
    import negatives as ng
    ex = next(e for e in ng.EXAMPLES if e[0] == eid)
    ng.WORK = tmp_path
    r = ng.run_example(*ex)
    assert r["pass"], (eid, r["codes"], r["messages"])


# ------------------------------------------------------------------------------------------------ results format (F)
def _results():
    return sorted(RES.glob("*/*.flutter.npz"))


def test_results_files_are_the_expected_set():
    names = {p.relative_to(RES).as_posix() for p in _results()}
    exp = {f"agard445_6/agard445_6_{m}__{s}.flutter.npz" for m in "RAB"
           for s in ("sweep_tp3_M0p499", "sweep_tp2_M0p678", "sweep_tp1_M0p901")}
    exp |= {"synthetic_plate/synthetic_plate__vg_M0p5.flutter.npz", "synthetic_plate/synthetic_plate_r2__vg_M0p5.flutter.npz"}
    assert names == exp


@pytest.mark.parametrize("path", _results(), ids=lambda p: p.stem)
def test_F2_F3_results_metadata_schema_checksums_and_no_eigenvector_for_invalid_points(path):
    schema = json.loads((ROOT / "schemas/aerocase-flutter-results-1.0.schema.json").read_text(encoding="utf-8"))
    arrays, meta = flutterio.read(path)                              # verifies the array checksums
    assert Validator(schema).errors(meta) == []
    st, x = arrays["pk_status"], arrays["pk_x_raw"]
    assert np.all(np.isnan(x[st == 2])) and np.all(np.isfinite(x[st == 0]))
    assert meta["provenance"]["src_tree_sha256"] and meta["provenance"]["run_environment"]["git_commit"]
    md = path.with_name(path.name.replace(".flutter.npz", ".summary.md")).read_text(encoding="utf-8")
    assert "not physical validation" in md


def test_P4_plate_results_are_labelled_not_validated():
    for p in RES.glob("synthetic_plate/*.flutter.npz"):
        _, meta = flutterio.read(p)
        txt = json.dumps(meta["scope"]) + p.with_name(p.name.replace(".flutter.npz", ".summary.md")).read_text(encoding="utf-8")
        for s in ("INTEGRATION DEMONSTRATION", "NOT VALIDATED", "no reference flutter speed"):
            assert s in txt, (p.name, s)
        lvl = {l["level"]: l["status"] for l in meta["capability"]}
        assert lvl[8] == "available_unverified" and lvl[5] == "available_unverified"


def test_P3_plate_refinement_is_reported_as_a_difference():
    a = flutterio.read(RES / "synthetic_plate/synthetic_plate__vg_M0p5.flutter.npz")[1]["flutter"]["critical"]
    b = flutterio.read(RES / "synthetic_plate/synthetic_plate_r2__vg_M0p5.flutter.npz")[1]["flutter"]["critical"]
    assert a["branch"] == b["branch"] == 1
    assert 0.0 < (b["V"] - a["V"]) / b["V"] < 0.05                   # recorded value (report §6), not an acceptance test


def test_agard_results_are_verified_level_8():
    for p in RES.glob("agard445_6/*.flutter.npz"):
        _, meta = flutterio.read(p)
        lvl = {l["level"]: l["status"] for l in meta["capability"]}
        assert lvl[8] == "verified", p.name
        assert meta["aerodynamics"]["aero_matrix"]["provider"] == "legacy_cache_operator_equivalent"


# ------------------------------------------------------------------------------------------------ F1 reproducibility
# M11.2 (SR-002 + driver assessment): a rerun reproduces every ARRAY bitwise; the metadata may differ from the frozen
# M9.5 files only in the pre-registered fields (docs/m11_2_sr002_preapplication.md section 2). `run_flutter.py check`
# compares the complete metadata and therefore reports DIFFERS since M11.2; the rerun is written to tmp_path only.
M11_2_META_ALLOWED = ("flutter.assessment", "generator", "provenance.src_tree_sha256", "provenance.tools_aerocase_sha256")
# M17 (OI-86): the additive outcome block is accepted ONLY because it is checked below to be exactly the documented derivation
# (tools/aerocase/outcome.derive) of the same file's legacy status and assessment, and conclusive for these frozen results.
M17_META_DERIVED = ("flutter.outcome",)
# M11.2 (2/2), OI-63: the aero-matrix identity record contains software.generator_sha256 = SHA-256 of
# tools/aerocase/aeromatrix.py, so the CP-008 store change re-keys every entry. These fields are accepted ONLY when the
# change is proven to be that and nothing else (_identity_change_explained); they are never accepted unconditionally.
M11_2_IDENTITY_FIELDS = ("aerodynamics.aero_matrix.identifier", "aerodynamics.aero_matrix.path",
                         "aerodynamics.aero_matrix.record.software.generator_sha256")


def _m9_5_generator_sha256() -> str:
    """Generator hash under which the frozen M9.5 results were produced, read from the frozen plate result."""
    _, m = flutterio.read(next(RES.rglob("synthetic_plate__vg_M0p5.flutter.npz")))
    return m["aerodynamics"]["aero_matrix"]["record"]["software"]["generator_sha256"]


def _identity_change_explained(run_file, old_meta, new_meta) -> None:
    """The aero-matrix identity of the rerun differs from the frozen M9.5 file. Accepted ONLY if the change is proven to
    be a writer / identity-format change for IDENTICAL inputs and an identical operator:
    * kind /1 (M11.2): only software.generator_sha256 differs (CP-008 writer change);
    * kind /2 (CP-009, a semantic entry exists): every input field equals the frozen kind-/1 record, the frozen writer
      is a registered committed generator whose compute fingerprint equals the current operator, and the aero3d tree /
      NumPy / SciPy recorded then equal the current operator identity / numerics."""
    import hashlib
    from aerocase import aeromatrix as am, flutterrun as fr
    g_old, g_new = _m9_5_generator_sha256(), hashlib.sha256((ROOT / "tools/aerocase/aeromatrix.py").read_bytes()).hexdigest()
    prep = fr.prepare(run_file, resolve_matrices=False)
    mach = new_meta["flight_condition"]["mach"] if "flight_condition" in new_meta else None
    ao, an = old_meta["aerodynamics"]["aero_matrix"], new_meta["aerodynamics"]["aero_matrix"]
    reg = {g["generator_sha256"]: g for g in json.loads(am.LEGACY_GENERATORS.read_text(encoding="utf-8"))["generators"]}
    hits = []
    for sw in prep.sweeps:
        mid, rec = fr._identity(prep, sw.mach)
        if mid != an["identifier"]:
            continue
        if rec["kind"] == am.RECORD_KIND:
            # rebuild the kind-/1 record the frozen (registered, operator-identical) writer stored for THESE inputs
            g = reg[g_old]
            assert g["compute_fingerprint_sha256"] == rec["operator"]["compute_fingerprint_sha256"]
            prob = {k: v for k, v in rec.items() if k not in ("kind", "operator", "numerics")}
            r_old = {"kind": am.LEGACY_RECORD_KIND, **prob,
                     "software": {"aero3d_tree_sha256": rec["operator"]["aero3d_tree_sha256"], "generator_sha256": g_old,
                                  "numpy": rec["numerics"]["numpy"], "scipy": rec["numerics"]["scipy"]}}
        else:
            assert rec["software"]["generator_sha256"] == g_new
            r_old = json.loads(json.dumps(rec))
            r_old["software"]["generator_sha256"] = g_old
        assert am.identifier(r_old) == ao["identifier"], "frozen identifier not reproduced by the current inputs"
        if "record" in ao:
            assert r_old == json.loads(json.dumps(ao["record"]))
        if "record" in an:
            assert rec == json.loads(json.dumps(an["record"]))
        if ao.get("path") != an.get("path"):
            assert Path(an["path"]).name == f"{mid}.npz" and Path(ao["path"]).name == f"{ao['identifier']}.npz"
        hits.append(sw.mach)
    assert hits, ("identifier not reproduced by the current identity record", mach)


# CP-009 (M11.3): a rerun may resolve the ORIGINAL M9.5 entry through the read-only legacy lookup; its metadata then
# equals the frozen identifier / record / path and adds only the "legacy" block, accepted only via this proof.
CP009_LEGACY_PREFIX = "aerodynamics.aero_matrix.legacy"


def _legacy_resolution_explained(run_file, old_meta, new_meta) -> None:
    from aerocase import aeromatrix as am, flutterrun as fr
    ao, an = old_meta["aerodynamics"]["aero_matrix"], new_meta["aerodynamics"]["aero_matrix"]
    lg = an["legacy"]
    assert "legacy" not in ao and (an["identifier"], an["path"], an["record"]) == (ao["identifier"], ao["path"], ao["record"])
    prep = fr.prepare(run_file, resolve_matrices=False)
    sem = dict(fr._identity(prep, sw.mach) for sw in prep.sweeps)
    assert lg["semantic_identifier"] in sem and json.loads(json.dumps(sem[lg["semantic_identifier"]])) == lg["semantic_record"]
    leg = [r for g, r in am.legacy_identity_records(sem[lg["semantic_identifier"]])
           if g["generator_sha256"] == lg["generator"]["generator_sha256"]]
    assert len(leg) == 1 and am.identifier(leg[0]) == an["identifier"]


def _rerun_matches(run_file, tmp_path, n_files):
    sys.path.insert(0, str(ROOT / "tools" / "m11_2"))
    import compare_m9_5 as cmp
    r = _tool(ROOT / "tools/aerocase/run_flutter.py", "run", run_file, "--out", tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    news = sorted(tmp_path.glob("*.flutter.npz"))
    assert len(news) == n_files
    for new in news:
        old = next(RES.rglob(new.name))
        d = cmp.compare_file(old, new)
        assert not d["arrays"]["differ"] and not d["arrays"]["only_old"] and not d["arrays"]["only_new"], new.name
        _, old_meta = flutterio.read(old)
        _, new_meta = flutterio.read(new)
        ident = [k for k in d["meta_differences"] if k in M11_2_IDENTITY_FIELDS or
                 (k.startswith("aerodynamics.aero_matrix.") and "aero_matrix" in old_meta.get("aerodynamics", {})
                  and new_meta["aerodynamics"]["aero_matrix"].get("record", {}).get("kind") == "structural_dof_aero_matrix/2")]
        if ident:
            _identity_change_explained(run_file, old_meta, new_meta)
        leg = [k for k in d["meta_differences"] if k.startswith(CP009_LEGACY_PREFIX)]
        if leg:
            _legacy_resolution_explained(run_file, old_meta, new_meta)
        bad = [k for k in d["meta_differences"] if not k.startswith(M11_2_META_ALLOWED + M17_META_DERIVED)
               and k not in ident and k not in leg]
        assert not bad, (new.name, bad)
        assert d["critical_old"] == d["critical_new"]
        _, meta = flutterio.read(new)
        a = meta["flutter"]["assessment"]
        assert a["classification"] == "flutter" and a["first_instability"]["V_m_s"] == meta["flutter"]["critical"]["V"]
        from aerocase import outcome as O
        oc = meta["flutter"]["outcome"]
        assert oc == json.loads(json.dumps(O.derive(meta["flutter"]["status"], a, meta["flight_condition"]["V_grid_m_s"])))
        assert oc["outcome"] == "onset_found" and oc["conclusive"] is True


@needs_qss
def test_F1_agard_R_rerun_matches_the_written_results(tmp_path):
    _rerun_matches(ROOT / "cases/flutter_runs/agard445_6_R.run.json", tmp_path, 3)


def test_F1_plate_rerun_matches_the_written_results(tmp_path):
    store = ROOT / "work/m9_5/aero_matrices"
    if not store.exists() or not any(store.glob("*.npz")):
        pytest.skip("aero-matrix store (Git-excluded work/) not present; the check would recompute the DLM")
    _rerun_matches(ROOT / "cases/flutter_runs/synthetic_plate.run.json", tmp_path, 1)


def test_F1_computed_matrices_are_reported_through_the_verified_store():
    """A first run (matrices computed) and a rerun (matrices reused) must give the same results: computed matrices are
    written to the store and re-read through its verification, and the computation is logged only in the excluded
    run-environment block."""
    for name in ("synthetic_plate__vg_M0p5", "synthetic_plate_r2__vg_M0p5"):
        _, meta = flutterio.read(RES / f"synthetic_plate/{name}.flutter.npz")
        am_ = meta["aerodynamics"]["aero_matrix"]
        assert am_["provider"] == "store", name
        chk = am_["generation_check"]
        assert "wall_s" not in chk and chk["gaf_at_identity_rel_err"] <= chk["tolerance"] == 1e-12
        assert flutterio.ENV_KEY not in flutterio.comparable(meta).get("provenance", {})


def test_plan_of_the_m9_1_plate_case_is_rejected_with_codes():
    """The unmodified M9.1 / M9.3 plate case is not executable (solver options); the run file below points to it."""
    import tempfile
    run = json.loads((ROOT / "cases/flutter_runs/synthetic_plate.run.json").read_text(encoding="utf-8"))
    run["case"] = "../synthetic_plate/synthetic_plate_segmented.case.json"
    with tempfile.NamedTemporaryFile("w", suffix=".run.json", dir=ROOT / "cases/flutter_runs", delete=False) as fh:
        json.dump(run, fh)
    try:
        r = _tool(ROOT / "tools/aerocase/run_flutter.py", "plan", fh.name)
    finally:
        Path(fh.name).unlink()
    assert r.returncode == 1 and "REJECTED" in r.stdout
    assert r.stdout.count("UNSUPPORTED_SOLVER_OPTION") == 5


# ------------------------------------------------------------------------------------------------ fresh vs stored DLM
def test_fresh_vs_store_record_full_complex_qss_and_gaf():
    """Record of tools/m9_5/fresh_vs_store.py: full complex Q_ss(k) and GAF, freshly computed vs the verified store, for
    both plate meshes; preregistered tolerances (Q_ss 1e-10: §4 D7c/D8; GAF 1e-12: §3.3); input hashes recorded."""
    rec = _j("m9_5_fresh_vs_store.json")
    assert rec["tolerances"] == {"qss_rel": 1e-10, "gaf_rel": 1e-12} and rec["all_pass"]
    for name, run in rec["runs"].items():
        assert set(run["inputs"]) >= {"run_sha256", "case", "coupling_source", "interface_field", "aero_mesh", "operator_sha256"}
        for m in run["machs"].values():
            assert m["dtype"] == "complex128" and len(m["shape"]) == 3
            assert m["qss_rel_max_abs_diff"] <= 1e-10 and m["gaf_rel_max_abs_diff"] <= 1e-12
            assert m["results_files"] and all(m["results_gaf_equal_store_gaf_bitwise"])
            assert len(m["store"]["file_sha256"]) == 64 and m["store"]["identity_record"]["software"]


def test_fresh_vs_store_live_8x16():
    """Live: recompute the 8 x 16 plate Q_ss (about 10 s DLM) and compare with the store and the results file."""
    store = ROOT / "work/m9_5/aero_matrices"
    if not store.exists() or not any(store.glob("*.npz")):
        pytest.skip("aero-matrix store (Git-excluded work/) not present")
    sys.path.insert(0, str(ROOT / "tools" / "m9_5"))
    import fresh_vs_store as fv
    out = fv.compare("synthetic_plate")
    m = out["machs"]["0.5"]
    assert m["qss_rel_max_abs_diff"] <= fv.TOL["qss_rel"] and m["gaf_rel_max_abs_diff"] <= fv.TOL["gaf_rel"]
    assert all(m["results_gaf_equal_store_gaf_bitwise"]) and out["pass"]
    rec = _j("m9_5_fresh_vs_store.json")["runs"]["synthetic_plate"]
    assert out["inputs"] == rec["inputs"]                              # same inputs as the recorded comparison


def test_pk_flag_audit_record():
    """Review r4 F1: across every executed M9.5 sweep, T2 and the OI-58 section, the only pk_solve return flagged
    oscillatory with Im p <= osc_tol |p_ref| is the OI-58 brent-scan point; none from the main-loop convergence return."""
    rec = _j("m9_5_pk_flag_audit.json")
    assert rec["violations_outside_OI58_case"] == {} and rec["main_loop_convergence_return_violations"] == 0
    assert rec["cases"]["OI58_section"]["violations_by_method"] == {"brent-scan": 1}
    assert rec["cases"]["OI58_section"]["statuses"] == ["aborted_error"]
    for n in ("agard445_6_R", "agard445_6_A", "agard445_6_B", "synthetic_plate", "synthetic_plate_r2"):
        assert "skipped" not in rec["cases"][n] and sum(rec["cases"][n]["calls_by_method"].values()) > 0


# ------------------------------------------------------------------------------------------------ OI-59 / DEV-5
def test_OI59_tracking_collapse_record_and_live_steps():
    """OI-59: at hump-search grid point 19 the two tracked p-k roots collapse onto one eigenvalue at step 54 (V = 26.99
    m/s) after a 'brent' fallback, and stay collapsed. The record is the deterministic step trace (no refinement); the
    live part recomputes steps 0-56 with the frozen solver and must reproduce the recorded rows 48-56 exactly."""
    sys.path.insert(0, str(ROOT / "tools" / "m9_5"))
    import hump_point_trace as hpt
    rec = _j("m9_5_oi59_tracking_collapse.json")
    fb = rec["first_bad_step"]
    assert fb["step"] == 54 and fb["why"] == "two roots selected the same eigenvalue"
    assert abs(fb["V"] - 26.99004) < 1e-9 and rec["collapse_persists_to_end_of_trace"]
    assert rec["classification"]["invalid_oscillatory_flag_OI58"] is False
    rows = {r["step"]: r for r in rec["rows"]}
    assert rows[53]["why"] is None and rows[53]["mac_between_roots"] < 0.999
    p0, p1 = (complex(*rows[54]["roots"][j]["p"]) for j in (0, 1))
    assert rows[54]["roots"][0]["method"] == "brent" and abs(p0 - p1) <= 1e-9 * abs(p0)    # frozen pk_sweep criterion
    assert all(r["roots"][0]["osc"] and r["roots"][1]["osc"] and r["roots"][0]["p"][1] > 0 for r in rec["rows"])
    for i, step in (("45", 1177), ("54", 1275)):                      # the other two timed-out grid points
        o = rec["other_timed_out_points"][i]
        assert o["first_bad_step"]["step"] == step and o["first_bad_step"]["why"] == "low selection MAC"
        assert o["reasons_from_first_bad_step_to_end"] == {"low selection MAC": 1,
                                                           "two roots selected the same eigenvalue": o["n_sweep_steps"] - step - 1}
        before = o["rows"][1]["roots"][0]                                  # root 0 just before: real and unstable
        pb = complex(*before["p"])                                          # frozen non-oscillatory criterion (osc_tol 1e-9)
        assert before["osc"] is False and pb.real > 0 and pb.imag <= 1e-9 * abs(pb)
    live = hpt.trace(19, 57)
    got = json.loads(json.dumps([r for r in live["rows"] if 48 <= r["step"] <= 56], default=float))
    assert got == [r for r in rec["rows"] if r["step"] <= 56]


def test_DEV5_bounded_run_terminates_the_whole_process_tree():
    """DEV-5 (review r5 F9): the hard limit terminates the venv launcher, the interpreter it starts AND a grandchild
    spawned by the worker itself; nothing is left consuming CPU. A process created before the run is never touched."""
    sys.path.insert(0, str(ROOT / "tools" / "m9_5"))
    import bounded
    bystander = subprocess.Popen([PY, "-c", "import time; time.sleep(60)"])          # unrelated, created before
    try:
        code = ("import os, subprocess, sys\n"
                "c = subprocess.Popen([sys.executable, '-c', 'while True: pass'])\n"
                "print(os.getpid(), c.pid, flush=True)\n"
                "while True: pass\n")
        r = bounded.run_bounded([PY, "-c", code], 4.0)
        assert r["timed_out"] and r["tree"]["survivors"] == []
        worker_pid, grandchild_pid = map(int, r["stdout"].split()[:2])
        assert worker_pid in r["tree"]["killed"] and grandchild_pid in r["tree"]["killed"]
        assert not bounded.alive(worker_pid) and not bounded.alive(grandchild_pid)
        assert bystander.poll() is None and bystander.pid not in r["tree"]["killed"]
    finally:
        bystander.kill()
    ok = bounded.run_bounded([PY, "-c", "print('done')"], 60.0)
    assert not ok["timed_out"] and ok["returncode"] == 0 and ok["stdout"].strip() == "done"


def test_DEV5_hump_search_record_classification():
    """DEV-5: timed-out / aborted / collapsed points are never hits and never 'resolved'; the selection states whether
    the first observed hit is provably the first in grid order; no exhaustive negative claim with unresolved points."""
    import itertools
    sys.path.insert(0, str(ROOT / "tools" / "m9_5"))
    import hump_search as hs
    rec = _j("m9_5_hump_search.json")
    pr = rec["procedure"]
    assert pr["deviation"] == "DEV-5" and pr["wall_limit_s_per_point"] == 300.0
    assert pr["resolved_statuses"] == ["flutter_onset_found", "no_onset_in_sweep"]
    ev, sel = rec["evaluated"], rec["selection"]
    grid = [dict(zip(hs.GRID, c)) for c in itertools.product(*(hs.GRID[k] for k in hs.GRID))]
    assert len(ev) == rec["n_evaluated"] and [e["parameters"] for e in ev] == grid[:len(ev)]     # grid order kept
    assert [r_["indices"] for r_ in pr["reused"]] == [[1, 18], [19, 60], [61, 162]]          # runs 2, 3, 4 (logs)
    assert all(e["root_collision_unresolved"] is None for e in ev[:60])                      # not logged in runs 2-3
    assert all(e["root_collision_unresolved"] is not None for e in ev[60:] if e["status"] in pr["resolved_statuses"])
    for h in rec["hits"]:
        assert h["status"] in pr["resolved_statuses"] and h["hump"] and h["root_collision_unresolved"] is False
    if rec["hits"]:
        assert rec["selected"] == rec["hits"][0] and rec["selected"]["parameters"] == ev[-1]["parameters"]
    key = "unresolved_before_hit" if rec["hits"] else "unresolved"
    upto = ev[:-1] if rec["hits"] else ev
    expect = [i + 1 for i, e in enumerate(upto)
              if e["status"] not in pr["resolved_statuses"] or e["root_collision_unresolved"] is not False]
    assert [u["index"] for u in sel[key]] == expect
    assert sel["first_hit_in_grid_order_proven"] == (bool(rec["hits"]) and not expect)
    assert sel["exhaustive_negative"] == (not rec["hits"] and not expect)
    assert all(e["status"] != "aborted_timeout" or not e["crossings_per_branch"] for e in ev)
