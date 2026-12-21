"""M11.1 GUI correctness display (tools/gui/data.status_text with result metadata): derived text only, no new field.

M17 (OI-86) amendment: with metadata the sentence now STARTS with the explicit outcome headline (tools/aerocase/outcome.py),
followed by "legacy status: <the unchanged M11.1 sentence>". Every M11.1 note below is still required unchanged."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from gui import data as D  # noqa: E402


def _meta(st, crit_V=None, div=(), warns=()):
    return {"flutter": {"status": st, "critical": None if crit_V is None else {"V": crit_V, "f_hz": 10.0, "k": 0.3, "branch": 1}, "divergence_V": list(div)},
            "convergence": {"warnings": list(warns)}, "warnings": []}


def test_plain_status_unchanged():
    assert D.status_text("flutter_onset_found") == D.STATUS_TEXT["flutter_onset_found"]
    # M17 (Amendment A-6): a legacy file without assessment is NOT conclusive and named as such; the M11.1 sentence
    # follows unchanged and without notes
    assert D.status_text("flutter_onset_found", _meta("flutter_onset_found", 86.4)) == (
        "NOT ASSESSED (legacy file): legacy status flutter_onset_found | legacy status: "
        + D.STATUS_TEXT["flutter_onset_found"])


def test_divergence_below_onset_is_named_first_instability():
    t = D.status_text("flutter_onset_found", _meta("flutter_onset_found", 37.36, [34.08]))
    assert "FIRST INSTABILITY: static divergence" in t and "34.08" in t
    assert "FIRST INSTABILITY" not in D.status_text("flutter_onset_found", _meta("flutter_onset_found", 86.4, [101.1]))


def test_divergence_in_a_no_onset_sweep_is_never_stable():
    t = D.status_text("no_onset_in_sweep", _meta("no_onset_in_sweep", None, [76.2]))
    assert "NOT stable beyond it" in t


def test_unresolved_tracking_is_named():
    t = D.status_text("no_onset_in_sweep", _meta("no_onset_in_sweep", None, (), ["V=26.99: two roots selected the same "
                                                                               "eigenvalue (unresolved after 10 bisections)"]))
    assert "root tracking unresolved at 1 step(s)" in t


def test_aborted_status_gets_no_stability_note():
    assert D.status_text("aborted_error", _meta("aborted_error", None, [34.08])) == (
        "NUMERICAL FAILURE [ABORTED_ERROR] | legacy status: " + D.STATUS_TEXT["aborted_error"])
