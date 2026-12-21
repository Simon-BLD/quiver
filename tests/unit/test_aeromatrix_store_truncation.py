"""M10.4 E (OI-63): a store entry truncated by an interrupted write (cancel / timeout / power loss during the non-atomic
Store.save write) must be reported as a provenance problem (AERO_MATRIX_PROVENANCE) and must not block the identifier
for ever. Until M11.2 np.load raised zipfile.BadZipFile from both load and save (strict xfail); corrected in M11.2
(CP-008: tools/aerocase/aeromatrix.Store, tests/unit/test_aeromatrix_atomic_store.py). Synthetic arrays in a temporary
store; no DLM."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src")]
from aerocase import aeromatrix as am  # noqa: E402

REC = {"mach": 0.5, "k_nodes": [0.1, 0.2], "note": "synthetic test record"}


def _truncated(tmp_path):
    st = am.Store(tmp_path)
    mid = am.identifier(REC)
    p = st.save(mid, REC, np.ones((2, 3, 3), complex), {})
    b = p.read_bytes()
    p.write_bytes(b[: len(b) // 2])
    return st, mid


def test_intact_entry_round_trips(tmp_path):
    st = am.Store(tmp_path)
    mid = am.identifier(REC)
    st.save(mid, REC, np.ones((2, 3, 3), complex), {})
    assert np.array_equal(st.load(mid, REC), np.ones((2, 3, 3), complex))


def test_truncated_entry_is_a_provenance_problem(tmp_path):
    """OI-63 corrected in M11.2 (CP-008; was a strict xfail): a DamagedEntry, i.e. AERO_MATRIX_PROVENANCE."""
    st, mid = _truncated(tmp_path)
    with pytest.raises(am.AeroMatrixError) as e:
        st.load(mid, REC)
    assert e.value.problems[0]["code"] == "AERO_MATRIX_PROVENANCE"


def test_truncated_entry_never_yields_matrices(tmp_path):
    """The damaged entry is never read as data."""
    st, mid = _truncated(tmp_path)
    with pytest.raises(Exception):
        st.load(mid, REC)


def test_truncated_entry_does_not_block_the_identifier(tmp_path):
    """M11.2: save() quarantines the damaged entry (kept as evidence) and publishes the new one."""
    st, mid = _truncated(tmp_path)
    st.save(mid, REC, np.ones((2, 3, 3), complex), {})
    assert np.array_equal(st.load(mid, REC), np.ones((2, 3, 3), complex))
    assert any(".npz.damaged-" in f.name for f in tmp_path.iterdir())
