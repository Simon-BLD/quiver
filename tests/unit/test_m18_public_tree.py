"""M18.0: the GUI data layer works in a tree without the internal open-issue register (the public repository)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "tools", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from gui import data as D  # noqa: E402


def test_no_issue_rows_asked_none_read(monkeypatch, tmp_path):
    monkeypatch.setattr(D, "OPEN_ISSUES", tmp_path / "absent.md")
    assert D.open_issue_rows([]) == []


def test_asked_issue_is_never_dropped_when_the_register_is_absent(monkeypatch, tmp_path):
    monkeypatch.setattr(D, "OPEN_ISSUES", tmp_path / "absent.md")
    rows = D.open_issue_rows(["OI-1", "OI-2"])
    assert [r["id"] for r in rows] == ["OI-1", "OI-2"]
    assert all(r["state"] == "UNKNOWN" and "absent" in r["status"] for r in rows)


def test_status_record_is_well_formed():
    st = D.status()
    for key in ("baseline", "scope_rules", "deviations", "open_issues", "execution_note"):
        assert key in st
    assert {"commit", "milestone", "status", "record"} <= set(st["baseline"])


def test_synthetic_plate_is_labelled_synthetic_not_validated():
    """Review C F5: the public tree's only flutter results (synthetic_plate) are never shown as a benchmark."""
    assert "synthetic_plate" in D.run_files()
    res = D.results("synthetic_plate", "vg_M0p5")
    cls = res["classification"]
    assert cls["class"] == "synthetic_demo"
    assert "NOT VALIDATED" in cls["label"]
