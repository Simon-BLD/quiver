"""M17 (OI-86): explicit sweep outcome (tools/aerocase/outcome.py). Pure mapping tests, no numerics."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from aerocase import outcome as O  # noqa: E402

GRID = [100.0, 200.0]


def asm(cls, first=None, unresolved=(), codes=None):
    a = {"classification": cls, "first_instability": first, "unresolved": [{"V_m_s": 100.0, "reason": r} for r in unresolved],
         "V_grid_m_s": GRID, "note": "n"}
    if codes is not None:
        a["reason_codes"] = codes
    return a


def first(V, upper=False, prev=None, kind="flutter"):
    return {"kind": kind, "V_m_s": V, "upper_bound_only": upper, "previous_stable_record_V_m_s": prev}


def test_inconclusive_assessment_is_never_conclusive_no_onset():
    """The OI-86 case: legacy status no_onset_in_sweep, driver assessment inconclusive."""
    o = O.derive("no_onset_in_sweep", asm("inconclusive", first(100.0, True), ["density continuation unresolved steps 3"]), GRID)
    assert o["outcome"] == "inconclusive" and o["conclusive"] is False
    assert o["reasons"] == ["CONTINUATION_UNRESOLVED"]
    assert "INCONCLUSIVE" in O.headline(o)


def test_non_converged_point_gives_not_converged():
    o = O.derive("no_onset_in_sweep", asm("inconclusive", None, ["oscillatory point not converged (failed)"]), GRID)
    assert o["outcome"] == "not_converged" and not o["conclusive"]


def test_work_limit_gives_not_converged():
    o = O.derive("flutter_onset_found", asm("inconclusive", first(150.0), [], codes=["CENSUS_INCOMPLETE", "WORK_LIMIT"]), GRID)
    assert o["outcome"] == "not_converged"


def test_unstable_at_first_speed():
    o = O.derive("no_onset_in_sweep", asm("flutter", first(100.0, upper=True, prev=None)), GRID)
    assert o["outcome"] == "unstable_at_sweep_start" and o["conclusive"]


def test_onset_inside_sweep_refined_and_bracketed():
    assert O.derive("flutter_onset_found", asm("flutter", first(150.0)), GRID)["outcome"] == "onset_found"
    o = O.derive("no_onset_in_sweep", asm("flutter", first(150.0, upper=True, prev=145.0)), GRID)
    assert o["outcome"] == "onset_found" and "bracket upper bound" in O.headline(o)


def test_divergence_first():
    o = O.derive("flutter_onset_found", asm("divergence", first(120.0, kind="divergence")), GRID)
    assert o["outcome"] == "onset_found" and o["kind"] == "divergence"


def test_no_instability():
    o = O.derive("no_onset_in_sweep", asm("no_instability_in_sweep"), GRID)
    assert o["outcome"] == "no_onset_in_resolved_sweep" and o["conclusive"]


@pytest.mark.parametrize("st,oc", [("aborted_error", "numerical_failure"), ("aborted_k_range", "numerical_failure"),
                                   ("rejected_k_range", "unsupported_configuration")])
def test_aborted_statuses(st, oc):
    o = O.derive(st, asm("aborted"), GRID)
    assert o["outcome"] == oc and not o["conclusive"]


def test_legacy_file_without_assessment_is_not_conclusive():
    """Amendment A-6: a legacy onset is a tracked crossing, not the earliest resolved instability."""
    for st in ("flutter_onset_found", "no_onset_in_sweep"):
        o = O.of_meta({"flutter": {"status": st}, "flight_condition": {"V_grid_m_s": GRID}})
        assert o["outcome"] == "legacy_unassessed" and o["conclusive"] is False and o["basis"] == "legacy_status"
        assert o["assessed"] is False and o["derived_on_read"] is True
        assert O.headline(o) == f"NOT ASSESSED (legacy file): legacy status {st}"


def test_unknown_status_is_inconclusive():
    o = O.derive("something_else", asm("no_instability_in_sweep"), GRID)
    assert o["outcome"] == "inconclusive" and o["reasons"] == ["UNKNOWN_STATUS"] and not o["conclusive"]


def test_stored_block_equal_to_derivation_is_used_as_is():
    blk = O.derive("no_onset_in_sweep", asm("no_instability_in_sweep"), GRID)
    meta = {"flutter": {"status": "no_onset_in_sweep", "assessment": asm("no_instability_in_sweep"), "outcome": blk},
            "flight_condition": {"V_grid_m_s": GRID}}
    assert O.of_meta(meta) is blk


def test_stored_block_that_disagrees_is_not_conclusive():
    blk = O.derive("no_onset_in_sweep", asm("no_instability_in_sweep"), GRID)
    o = O.of_meta({"flutter": {"status": "x", "outcome": blk}})          # status contradicts the stored block
    assert o["conclusive"] is False and "STORED_OUTCOME_MISMATCH" in o["reasons"]
    assert o["stored_outcome"] == "no_onset_in_resolved_sweep" and o["derived_on_read"] is True


def test_onset_not_bracketed_is_inconclusive():
    """An upper-bound record without a previous stable record, not at the first grid speed: the onset is not bracketed."""
    first = {"kind": "flutter", "V_m_s": GRID[0] + 5.0, "upper_bound_only": True, "previous_stable_record_V_m_s": None}
    o = O.derive("no_onset_in_sweep", dict(asm("flutter"), first_instability=first), GRID)
    assert o["outcome"] == "inconclusive" and o["reasons"] == ["ONSET_NOT_BRACKETED"] and not o["conclusive"]
    first = dict(first, upper_bound_only=False, V_m_s=GRID[0] - 3.0)       # an exact instability BELOW the sweep
    o = O.derive("no_onset_in_sweep", dict(asm("divergence"), first_instability=dict(first, kind="divergence")), GRID)
    assert o["outcome"] == "unstable_at_sweep_start" and o["conclusive"] and o["kind"] == "divergence"


@pytest.mark.parametrize("state,oc", [("cancelled", "cancelled"), ("aborted_timeout", "incomplete"),
                                      ("interrupted", "incomplete"), ("failed", "incomplete")])
def test_job_outcomes(state, oc):
    o = O.job_outcome(state)
    assert o["outcome"] == oc and not o["conclusive"]


def test_unknown_classification_is_not_conclusive():
    assert O.derive("no_onset_in_sweep", asm("something_new"), GRID)["conclusive"] is False


def test_every_outcome_has_a_headline():
    assert set(O.HEADLINE) == set(O.ALL)


# ------------------------------------------------------------------------------------------------ Codex review B
@pytest.mark.parametrize("st,cls,fi", [
    ("no_onset_in_sweep", "no_instability_in_sweep", None),
    ("flutter_onset_found", "flutter", {"kind": "flutter", "V_m_s": 150.0, "upper_bound_only": False}),
    ("no_onset_in_sweep", "flutter", {"kind": "flutter", "V_m_s": 100.0, "upper_bound_only": True,
                                      "previous_stable_record_V_m_s": None})])
def test_contradictory_stored_block_never_shows_a_conclusive_headline(st, cls, fi):
    """F4: for each conclusive class, a stored block that contradicts the file gives a NOT CONCLUSIVE headline."""
    a = dict(asm(cls), first_instability=fi)
    d = O.derive(st, a, GRID)
    assert d["outcome"] in O.CONCLUSIVE and d["conclusive"]
    wrong = dict(O.derive("no_onset_in_sweep", asm("inconclusive", None, ["x"]), GRID), outcome="no_onset_in_resolved_sweep",
                 conclusive=True) if d["outcome"] != "no_onset_in_resolved_sweep" else dict(d, outcome="onset_found")
    o = O.of_meta({"flutter": {"status": st, "assessment": a, "outcome": wrong}, "flight_condition": {"V_grid_m_s": GRID}})
    assert o["conclusive"] is False and "STORED_OUTCOME_MISMATCH" in o["reasons"]
    h = O.headline(o)
    assert h.startswith("NOT CONCLUSIVE [") and "STORED_OUTCOME_MISMATCH" in h


@pytest.mark.parametrize("blk", [{"schema": "other/9", "outcome": "onset_found"}, "onset_found", 3])
def test_malformed_stored_block_is_not_conclusive(blk):
    a = asm("no_instability_in_sweep")
    o = O.of_meta({"flutter": {"status": "no_onset_in_sweep", "assessment": a, "outcome": blk},
                   "flight_condition": {"V_grid_m_s": GRID}})
    assert o["conclusive"] is False and "STORED_OUTCOME_MALFORMED" in o["reasons"]
    assert O.headline(o).startswith("NOT CONCLUSIVE")


def test_unstable_at_start_headline_names_a_located_threshold():
    """F5: an exact threshold below the sweep is named as such; an upper-bound record says 'onset not located'."""
    ex = O.derive("no_onset_in_sweep", dict(asm("divergence"), first_instability={"kind": "divergence", "V_m_s": 90.0,
                                                                                    "upper_bound_only": False}), GRID)
    ub = O.derive("no_onset_in_sweep", dict(asm("flutter"), first_instability=first(100.0, True)), GRID)
    assert O.headline(ex) == "ALREADY UNSTABLE AT V0 (divergence threshold at 90 m/s, at or below the first speed)"
    assert O.headline(ub) == ("ALREADY UNSTABLE AT V0 (flutter at the first speed 100 m/s; onset not located, below "
                              "the sweep)")
