"""M11.1 OI-63: fault-injection tests of the PROTOTYPE atomic aero-matrix store (tools/m11_1/atomic_store.py, CP-008).
Synthetic arrays in temporary directories only; the verified cache (work/.../aero_matrices) is never opened. The frozen
strict xfail of tools/aerocase (tests/unit/test_aeromatrix_store_truncation.py) is unchanged.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "tools" / "m11_1", ROOT / "tools", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import atomic_store as A  # noqa: E402
from aerocase import aeromatrix as am  # noqa: E402

REC = {"mach": 0.5, "k_nodes": [0.1, 0.2], "note": "synthetic test record"}
Q = (np.arange(18).reshape(2, 3, 3) + 1j).astype(complex)


def _new(tmp_path):
    st = A.AtomicStore(tmp_path)
    return st, am.identifier(REC)


def _files(d: Path):
    return sorted(f.name for f in d.iterdir())


def test_format_is_unchanged_and_frozen_store_reads_prototype_entries(tmp_path):
    st, mid = _new(tmp_path)
    p = st.save(mid, REC, Q, {"x": 1})
    assert np.array_equal(am.Store(tmp_path).load(mid, REC), Q)          # frozen reader accepts the new writer
    q = tmp_path / "frozen"
    am.Store(q).save(mid, REC, Q, {"x": 1})
    # byte-identical before CP-009 (M11.3); since CP-009 the production writer adds ONLY meta["writer"] (provenance)
    import io, json
    def entry(f):
        with np.load(io.BytesIO(f.read_bytes()), allow_pickle=False) as d:
            a = {k: d[k] for k in d.files}
        return a, json.loads(str(a.pop("meta_json")[()]))
    (pa, pm), (fa, fm) = entry(p), entry(q / p.name)
    assert set(pa) == set(fa) and all(pa[k].tobytes() == fa[k].tobytes() for k in pa)
    assert set(fm) - set(pm) == {"writer"} and {k: v for k, v in fm.items() if k != "writer"} == pm
    assert np.array_equal(A.AtomicStore(q).load(mid, REC), Q)               # new reader accepts frozen entries
    assert _files(tmp_path) == sorted([p.name, "frozen"])                   # no temporary file left


def test_truncated_entry_is_a_provenance_problem_and_does_not_block_the_identifier(tmp_path):
    st, mid = _new(tmp_path)
    p = st.save(mid, REC, Q, {})
    b = p.read_bytes()
    p.write_bytes(b[: len(b) // 2])                                         # interrupted NON-atomic write (old store)
    with pytest.raises(am.AeroMatrixError) as e:
        st.load(mid, REC)
    msg = e.value.problems[0]["message"]                                    # the actual cause is named (r24 F7)
    assert e.value.problems[0]["code"] == "AERO_MATRIX_PROVENANCE" and "unreadable container" in msg
    assert any(t in msg for t in ("BadZipFile", "EOFError", "ValueError", "KeyError"))
    rec = st.recover()
    assert rec["unreadable_entries"] == [p.name]
    st.save(mid, REC, Q, {})                                                # recomputation publishes a valid entry
    assert np.array_equal(st.load(mid, REC), Q)
    dam = [f for f in _files(tmp_path) if ".damaged-" in f]
    assert len(dam) == 1 and (tmp_path / dam[0]).read_bytes() == b[: len(b) // 2]   # damaged bytes kept as evidence


@pytest.mark.parametrize("cut", [0, 1, 100, -1])
def test_every_truncation_length_is_rejected(tmp_path, cut):
    st, mid = _new(tmp_path)
    p = st.save(mid, REC, Q, {})
    b = p.read_bytes()
    p.write_bytes(b[: cut if cut >= 0 else len(b) - 1])
    with pytest.raises(am.AeroMatrixError):
        st.load(mid, REC)


def test_crash_during_the_temporary_write_never_publishes_and_never_touches_a_valid_entry(tmp_path, monkeypatch):
    st, mid = _new(tmp_path)
    other = dict(REC, note="another valid entry")
    po = st.save(am.identifier(other), other, Q, {})
    before = po.read_bytes()

    def boom(fd):
        raise OSError("power loss (simulated) before fsync completed")
    monkeypatch.setattr(A.os, "fsync", boom)
    with pytest.raises(OSError):
        st.save(mid, REC, Q, {})
    assert not st.path(mid).exists()                                        # nothing published
    assert po.read_bytes() == before                                        # the valid entry is untouched
    assert not [f for f in _files(tmp_path) if f.endswith(".tmp")]          # temporary removed on the error path


def test_damaged_temporary_file_is_never_published(tmp_path, monkeypatch):
    st, mid = _new(tmp_path)
    real = A.AtomicStore._read_verified

    def corrupt_then_read(self, p, mid_, record):
        if p.name.endswith(".tmp"):
            p.write_bytes(p.read_bytes()[:50])                              # disk returns a short file
        return real(self, p, mid_, record)
    monkeypatch.setattr(A.AtomicStore, "_read_verified", corrupt_then_read)
    with pytest.raises(am.AeroMatrixError):
        st.save(mid, REC, Q, {})
    assert not st.path(mid).exists() and _files(tmp_path) == []


def test_killed_writer_leaves_only_a_temporary_file_and_recovery_removes_only_stale_ones(tmp_path):
    st, mid = _new(tmp_path)
    good = st.save(mid, REC, Q, {})
    old_tmp = tmp_path / f".{mid}.{'de' * 16}.tmp"                          # left by a killed process
    old_tmp.write_bytes(b"partial")
    os.utime(old_tmp, (time.time() - 7200, time.time() - 7200))
    new_tmp = tmp_path / f".{mid}.{'ca' * 16}.tmp"                          # a writer that may still be running
    new_tmp.write_bytes(b"partial")
    foreign = tmp_path / ".other_tool.tmp"                                  # NOT this store's (r24 F4): never removed
    foreign.write_bytes(b"x")
    os.utime(foreign, (time.time() - 7200, time.time() - 7200))
    before = good.read_bytes()
    r = st.recover(stale_s=3600)
    assert r["removed_temporary"] == [old_tmp.name] and r["kept_recent_temporary"] == [new_tmp.name]
    assert foreign.exists()
    assert good.read_bytes() == before and np.array_equal(st.load(mid, REC), Q)


def test_different_content_for_an_existing_identifier_is_refused_and_the_entry_is_unchanged(tmp_path):
    st, mid = _new(tmp_path)
    p = st.save(mid, REC, Q, {})
    before = p.read_bytes()
    with pytest.raises(am.AeroMatrixError) as e:
        st.save(mid, REC, Q * 2, {})
    assert "refusing to overwrite" in e.value.problems[0]["message"] and p.read_bytes() == before


def test_concurrent_threads_publish_exactly_one_valid_entry(tmp_path):
    st, mid = _new(tmp_path)
    errs, out = [], []
    go = threading.Barrier(8)

    def w():
        try:
            go.wait()
            out.append(A.AtomicStore(tmp_path).save(mid, REC, Q, {}))
        except Exception as e:                                              # noqa: BLE001 - collected for the assertion
            errs.append(e)
    th = [threading.Thread(target=w) for _ in range(8)]
    [t.start() for t in th]
    [t.join() for t in th]
    assert not errs and len(set(out)) == 1
    assert _files(tmp_path) == [st.path(mid).name]
    assert np.array_equal(st.load(mid, REC), Q)


def test_lost_race_with_different_content_is_refused(tmp_path, monkeypatch):
    """Another writer publishes between this writer's existence check and its publish."""
    st, mid = _new(tmp_path)
    real = A.AtomicStore._publish

    def racer(self, tmp, p):
        am.Store(tmp_path).save(mid, REC, Q * 3, {})                         # the competitor wins first
        return real(self, tmp, p)
    monkeypatch.setattr(A.AtomicStore, "_publish", racer)
    with pytest.raises(am.AeroMatrixError):
        st.save(mid, REC, Q, {})
    assert np.array_equal(A.AtomicStore(tmp_path).load(mid, REC), Q * 3)     # the winner's valid entry is untouched
    assert not [f for f in _files(tmp_path) if f.endswith(".tmp")]


def _proc_writer(d, n):
    sys.path[:0] = [str(ROOT / "tools" / "m11_1"), str(ROOT / "tools"), str(ROOT / "src")]
    import atomic_store as A2
    from aerocase import aeromatrix as am2
    for _ in range(n):
        A2.AtomicStore(Path(d)).save(am2.identifier(REC), REC, Q, {})


def test_concurrent_processes_publish_exactly_one_valid_entry(tmp_path):
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_proc_writer, args=(str(tmp_path), 5)) for _ in range(4)]
    [p.start() for p in ps]
    [p.join(120) for p in ps]
    assert all(p.exitcode == 0 for p in ps)
    st, mid = _new(tmp_path)
    assert _files(tmp_path) == [st.path(mid).name] and np.array_equal(st.load(mid, REC), Q)


def test_request_mismatch_never_quarantines_a_valid_entry(tmp_path):
    """Review r24 F2: a valid entry asked for with a different record (or a mid that does not match the record) is a
    REQUEST problem: refused, and the valid entry stays in place byte-identical."""
    st, mid = _new(tmp_path)
    p = st.save(mid, REC, Q, {})
    before = p.read_bytes()
    other = dict(REC, note="another record")
    with pytest.raises(am.AeroMatrixError) as e:
        st.save(mid, other, Q, {})                                          # mid does not match the record
    assert "does not match the record" in e.value.problems[0]["message"]
    with pytest.raises(am.AeroMatrixError) as e:
        st.load(mid, other)
    assert not isinstance(e.value, A.DamagedEntry) and "differs from the requested" in e.value.problems[0]["message"]
    assert p.read_bytes() == before and [f.name for f in tmp_path.iterdir()] == [p.name]


def test_quarantine_race_never_displaces_a_concurrently_published_valid_entry(tmp_path, monkeypatch):
    """Review r24 F1: writer A judges the entry damaged; before A moves it aside, writer B quarantines the damaged file
    and publishes a VALID entry. A's quarantine must detect that the bytes it would move are not the damaged ones and
    put them back: the valid entry stays published, no valid file is labelled damaged."""
    st, mid = _new(tmp_path)
    p = st.save(mid, REC, Q, {})
    valid = p.read_bytes()
    p.write_bytes(valid[: len(valid) // 3])                                 # damaged entry
    with pytest.raises(A.DamagedEntry) as e:
        st._read_verified(p, mid, REC)
    damaged_sha = e.value.sha256
    B = A.AtomicStore(tmp_path)                                             # writer B: quarantine + valid publish
    B._quarantine(p, damaged_sha)
    B.save(mid, REC, Q, {})
    assert p.read_bytes() == valid
    assert st._quarantine(p, damaged_sha) is None                          # writer A, stale judgement: no-op
    assert p.read_bytes() == valid and np.array_equal(st.load(mid, REC), Q)
    names = sorted(f.name for f in tmp_path.iterdir())
    assert sum(".damaged-" in n for n in names) == 1 and not any(".displaced-" in n for n in names)
