"""M11.5 regression: the versioned full T8 reassessment (results/m11_5/t8_full_reassessment/) is complete, internally
consistent and unchanged (SHA-256 manifest). Reads files only; no computation. Tolerances as stated per test."""
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "results" / "m11_5" / "t8_full_reassessment"
pytestmark = pytest.mark.skipif(not D.exists(), reason="M11.5 result set not present")


def _j(name):
    return json.loads((D / name).read_text(encoding="utf-8"))


def test_manifest_hashes():
    man = _j("MANIFEST.json")
    assert len(man["files"]) > 170
    for rel, h in man["files"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == h, rel


def test_all_162_points_completed_within_budget_at_the_sr005_tree():
    log = _j("run_log.json")
    recs = log["records"]
    assert sorted(r["point"] for r in recs) == list(range(1, 163))
    assert all(r["status"] == "completed" for r in recs)
    assert recs[-1]["cumulative_s"] <= log["sweep_cap_s"]
    sr5 = json.loads((ROOT / "results/source_revisions/SR-005_exact_preserving_spectrum_performance.json").read_text(encoding="utf-8"))
    for p in range(1, 163):
        r = _j(f"points/point{p:03d}.json")
        assert r["provenance"]["src_tree_sha256"] == sr5["result_src_tree_sha256"] and not r["provenance"]["git_dirty_src"]
        assert r["provenance"]["source_revisions"][-1].startswith("SR-005")
        assert r["status"] in ("flutter_onset_found", "no_onset_in_sweep")


def test_classification_counts():
    a = _j("classification_audit.json")
    assert a["class_counts"] == {"static divergence first": 55, "oscillatory flutter first": 86, "already unstable at V0": 21}
    assert a["flag_points"]["continuation"] == [1, 19, 45, 54]
    assert a["flag_points"]["multiple_oscillatory_crossings"] == []


def test_every_crossing_is_an_independently_confirmed_onset():
    x = _j("crossing_checks.json")["results"]
    allx = [c for v in x.values() for c in v]
    assert len(allx) == 99 and all(c["direction"] == "onset" and c["confirmed"] and c["k_clear_of_zero"] for c in allx)


def test_divergence_closed_form_all_points():
    assert _j("divergence_closed_form.json")["max_abs_rel"] < 1e-10                      # refined Brent vs exact formula


def test_exact_theodorsen_onsets_within_interpolation_bound():
    r1, r2 = _j("exact_onset_sensitivity.json")["results"], _j("exact_onset_sensitivity_rev2.json")["results"]
    rows = {}
    for p, v in r1.items():
        for x in v:
            rows[(p, x["branch"], round(x["V_driver"], 9))] = x
    for p, v in r2.items():
        for x in v:
            rows[(p, x["branch"], round(x["V_driver"], 9))] = x
    assert len(rows) == 99 and all(x.get("V_exact") is not None for x in rows.values())
    assert max(abs(x["rel_exact"]) for x in rows.values()) < 1e-6
    assert max(abs(x["rel_interp"]) for x in rows.values()) < 1e-9


def test_oi68_audit_one_spurious_96_supported():
    a = _j("classification_audit.json")["audit"]
    hist = [e for e in a if e["m95_status"] == "flutter_onset_found"]
    assert len(hist) == 96 and all(e.get("m95_rerun_counts_match_record") for e in hist)
    verdicts = [v for e in hist for v in e["verdicts"] if not v.startswith("divergence at")]
    assert sum("supported" in v for v in verdicts) == 96
    spur = [(e["point"], v) for e in hist for v in e["verdicts"] if "SPURIOUS" in v]
    assert len(spur) == 1 and spur[0][0] == 55 and spur[0][1].startswith("b0 onset 64.6658")


def test_m11_4_subset_identical():
    c = _j("classification_audit.json")["m11_4_subset_comparison"]
    assert len(c) == 20 and all(v.startswith("identical") for v in c.values())
