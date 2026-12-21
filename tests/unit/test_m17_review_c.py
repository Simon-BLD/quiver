"""M17 Codex review C: presentation of the legacy crossing, ended jobs, registration integrity, mixed jobs, outcome
robustness. Templates are the installed acceptance run's own result files (verification_logs/M17_evidence/installed/build_2dbc656,
job 2: rho 0.05 no onset / rho 0.1 onset 340.175 m/s / rho 1 unstable at V0 with a tracked crossing at 311.77 m/s)."""
import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from aerocase import flutterio  # noqa: E402
from aerocase import outcome as O  # noqa: E402
from gui import data as D  # noqa: E402
from gui import execution as EX  # noqa: E402

JOB2 = ROOT / "verification_logs" / "M17_evidence" / "installed" / "build_2dbc656" / "files" / "job2"


def _read(sweep: str):
    return flutterio.read(next(JOB2.glob(f"*__{sweep}.flutter.npz")))


# ------------------------------------------------------------------------------------------------ F1 / F3 / F4
def test_role_of_the_crossing_in_the_three_installed_sweeps():
    assert O.critical_role(_read("sweep_rho0p1")[1]) == "assessed_onset"
    assert O.critical_role(_read("sweep_rho1")[1]) == "not_onset"
    assert O.critical_role(_read("sweep_rho0p05")[1]) is None


def test_results_api_relabels_the_crossing_and_keeps_its_mode(monkeypatch):
    arr, meta = _read("sweep_rho1")
    cands = D.shown_candidates(meta)
    stored = [c["relevance"] for c in meta["flutter"]["candidates"]]
    assert any(r.startswith("critical") for r in stored)                 # the file names it 'critical (first onset)'
    assert not any(c["relevance"].startswith("critical") for c in cands)  # every JS path keys on this prefix
    i = stored.index(next(r for r in stored if r.startswith("critical")))
    assert cands[i]["relevance"] == O.NOT_ONSET_RELEVANCE and cands[i]["stored_relevance"] == stored[i]
    assert cands[i]["V"] == pytest.approx(311.7706, abs=1e-3)              # numbers kept


def test_onset_candidate_is_unchanged():
    meta = _read("sweep_rho0p1")[1]
    assert D.shown_candidates(meta) == meta["flutter"]["candidates"]


def test_summary_and_cli_name_the_crossing_by_its_role():
    md = flutterio.summary_md(_read("sweep_rho1")[1])
    assert "First tracked g = 0 crossing (NOT the assessed first instability" in md
    assert "critical (first onset)" not in md
    md1 = flutterio.summary_md(_read("sweep_rho0p1")[1])
    assert "## Critical point (first p-k onset)" in md1 and "critical (first onset)" in md1


def _onset_meta(**first):
    meta = copy.deepcopy(_read("sweep_rho0p1")[1])
    a = meta["flutter"]["assessment"]
    a["first_instability"] = dict(a["first_instability"], **first)
    if "kind" in first:
        a["classification"] = first["kind"]
    meta["flutter"]["outcome"] = O.derive(meta["flutter"]["status"], a, meta["flight_condition"]["V_grid_m_s"])
    return meta


def test_divergence_first_makes_the_crossing_not_the_onset():
    meta = _onset_meta(kind="divergence", V_m_s=300.0)
    assert O.of_meta(meta)["outcome"] == "onset_found"
    assert O.critical_role(meta) == "not_onset" and D.critical_shown(meta) is None


def test_bracketed_label_free_instability_before_the_crossing_is_not_the_onset():
    meta = _onset_meta(V_m_s=331.999, upper_bound_only=True, previous_stable_record_V_m_s=321.999)
    assert O.of_meta(meta)["outcome"] == "onset_found"
    assert O.critical_role(meta) == "not_onset"


def test_contradictory_stored_block_is_not_the_onset():
    meta = copy.deepcopy(_read("sweep_rho0p1")[1])
    meta["flutter"]["outcome"]["statement"] = "edited"
    oc = O.of_meta(meta)
    assert oc["outcome"] == "onset_found" and oc["conclusive"] is False and "STORED_OUTCOME_MISMATCH" in oc["reasons"]
    assert O.critical_role(meta) == "not_onset" and D.critical_shown(meta) is None   # also no EXP error (references)


# ------------------------------------------------------------------------------------------------ F6
def test_present_null_outcome_is_malformed():
    meta = copy.deepcopy(_read("sweep_rho0p1")[1])
    meta["flutter"]["outcome"] = None
    oc = O.of_meta(meta)
    assert oc["conclusive"] is False and "STORED_OUTCOME_MALFORMED" in oc["reasons"]


def test_boolean_and_integer_are_not_equal():
    meta = copy.deepcopy(_read("sweep_rho0p1")[1])
    meta["flutter"]["outcome"]["conclusive"] = 1
    assert O.of_meta(meta)["conclusive"] is False


def test_contradictory_no_instability_assessment_is_inconclusive():
    grid = [272.0, 450.0]
    a = {"classification": "no_instability_in_sweep", "first_instability": None,
         "unresolved": [{"V_m_s": 272.0, "reason": "tracking step unresolved"}]}
    assert O.derive("no_onset_in_sweep", a, grid)["reasons"] == ["ASSESSMENT_CONTRADICTORY"]
    a = {"classification": "no_instability_in_sweep", "first_instability": {"kind": "flutter", "V_m_s": 300.0}}
    assert O.derive("no_onset_in_sweep", a, grid)["conclusive"] is False


@pytest.mark.parametrize("first", ["300", {"kind": "flutter"}, {"kind": "flutter", "V_m_s": float("nan")}, 5])
def test_malformed_assessment_is_inconclusive_never_raises(first):
    oc = O.derive("flutter_onset_found", {"classification": "flutter", "first_instability": first}, [272.0, 450.0])
    assert oc["outcome"] == "inconclusive" and oc["reasons"] == ["ASSESSMENT_MALFORMED"]


def test_upper_bound_needs_an_ordered_previous_stable_record():
    grid = [272.0, 450.0]
    f = {"kind": "flutter", "V_m_s": 300.0, "upper_bound_only": True}
    assert O.derive("no_onset_in_sweep", {"classification": "flutter", "first_instability": dict(f, previous_stable_record_V_m_s=290.0)}, grid)["outcome"] == "onset_found"
    for prev in (300.0, 310.0, 250.0, "290"):
        oc = O.derive("no_onset_in_sweep", {"classification": "flutter", "first_instability": dict(f, previous_stable_record_V_m_s=prev)}, grid)
        assert oc["conclusive"] is False, prev


# ------------------------------------------------------------------------------------------------ F5 / F7 / F8
@pytest.fixture()
def staged(tmp_path, monkeypatch):
    """A staged GUI-project job folder with result files built from the installed templates."""
    out = tmp_path / "job"
    out.mkdir()
    rf = tmp_path / "x.run.json"
    rf.write_text(json.dumps({"id": "g_test", "sweeps": ["a", "b"]}), encoding="utf-8")
    sha = hashlib.sha256(rf.read_bytes()).hexdigest()
    monkeypatch.setattr(D, "path_of", lambda r: rf if r == "RUNFILE" else Path(r))
    monkeypatch.setattr(D, "rel", lambda p: str(p))
    job = {"id": "j1", "run": "g_test", "run_file": "RUNFILE", "staged_run_sha256": sha, "sweeps_requested": ["a", "b"],
           "project": "p", "project_id": "pid", "authorization": {}}

    def write(sweep_id, template, edit=None):
        arrays, meta = _read(template)
        meta = copy.deepcopy(meta)
        meta["run"]["id"], meta["run"]["sha256"] = "g_test", sha
        if edit:
            edit(meta)
        flutterio.write(out, f"g_test__{sweep_id}", arrays, meta)
    return job, out, write


def _inconclusive(meta):
    a = meta["flutter"]["assessment"]
    a.update(classification="inconclusive", unresolved=[{"V_m_s": 272.0, "reason": "tracking step unresolved (test)"}],
             n_unresolved=1, reason_codes=["TRACKING_UNRESOLVED"])
    meta["flutter"]["outcome"] = O.derive(meta["flutter"]["status"], a, meta["flight_condition"]["V_grid_m_s"])


def test_mixed_job_is_registered_for_inspection_and_not_conclusive(staged):
    job, out, write = staged
    write("a", "sweep_rho0p1")
    write("b", "sweep_rho0p1", _inconclusive)
    sweeps, reg = EX.finish(job, out, "completed")
    assert reg["registered"] is True and reg["conclusive"] is False
    r = json.loads((out / "registered.json").read_text(encoding="utf-8"))
    assert r["conclusive"] is False and r["results"]["a"]["conclusive"] is True and r["results"]["b"]["conclusive"] is False
    assert "NOT CONCLUSIVE" in r["label"] and "INCONCLUSIVE" in r["label"] and "ONSET FOUND" in r["label"]
    assert [s["outcome"]["outcome"] for s in sweeps] == ["onset_found", "inconclusive"]


def test_stored_outcome_mismatch_is_never_registered(staged):
    job, out, write = staged
    write("a", "sweep_rho0p1")
    write("b", "sweep_rho0p05", lambda m: m["flutter"]["outcome"].update(statement="edited after writing"))
    sweeps, reg = EX.finish(job, out, "completed")
    assert reg["registered"] is False and not (out / "registered.json").exists()
    assert "STORED_OUTCOME_MISMATCH" in reg["registration_note"]
    assert sweeps[1]["status_text"].startswith("NOT REGISTERED: result file integrity")
    assert sweeps[1]["outcome"]["conclusive"] is False


def test_cancelled_job_with_a_written_conclusive_sweep_shows_the_job_outcome(staged):
    job, out, write = staged
    write("a", "sweep_rho0p1")                                   # sweep a finished, then the job was cancelled
    sweeps, reg = EX.finish(job, out, "cancelled")
    assert reg["registered"] is False
    a, b = sweeps
    assert a["outcome"]["outcome"] == "cancelled" and a["outcome"]["conclusive"] is False and a["critical"] is None
    assert a["partial_result_outcome"]["outcome"] == "onset_found"
    assert a["status_text"].startswith("CANCELLED") and "| partial result of the cancelled job, NOT registered" in a["status_text"]
    assert b["outcome"]["outcome"] == "cancelled"


# ------------------------------------------------------------------------------------------------ neutral roots
def test_stability_note_uses_the_rule_of_the_outcome():
    """Found while strengthening the acceptance (review C F12): the stored stab_unstable (strict sign) flags the inert
    in-plane mode (g ~ +1e-14) in the rho 0.05 sweep, whose outcome is NO ONSET; the GUI note used that list."""
    a, meta = _read("sweep_rho0p05")
    assert a["stab_unstable"].any() and meta["flutter"]["unstable_V"]           # strict sign: flagged
    assert D._unstable_v_neutral(a) == []                                      # neutrality rule: nothing unstable
    assert O.of_meta(meta)["outcome"] == "no_onset_in_resolved_sweep"
    a1, m1 = _read("sweep_rho0p1")
    first = D._unstable_v_neutral(a1)[0]
    assert first > O.of_meta(m1)["first_instability"]["V_m_s"] > a1["stab_V"][list(a1["stab_V"]).index(first) - 1]
