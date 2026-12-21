"""M11.2 OI-63 (CP-008): the 15 M11.1 fault-injection tests, retargeted from the prototype
(tools/m11_1/atomic_store.AtomicStore) to the PRODUCTION store tools/aerocase/aeromatrix.Store, plus focused M11.2
tests (interrupted publish, recovery idempotence, format identity with the M9.5 writer, read-only verification of the
verified M9.5 store). Synthetic arrays in temporary directories; the verified cache is only READ (hash-checked before
and after), never written.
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

from aerocase import aeromatrix as am  # noqa: E402

REC = {"mach": 0.5, "k_nodes": [0.1, 0.2], "note": "synthetic test record"}
Q = (np.arange(18).reshape(2, 3, 3) + 1j).astype(complex)


def _new(tmp_path):
    st = am.Store(tmp_path)
    return st, am.identifier(REC)


def _entry(p: Path):
    import io
    import json
    with np.load(io.BytesIO(p.read_bytes()), allow_pickle=False) as d:
        a = {k: d[k] for k in d.files}
    return a, json.loads(str(a.pop("meta_json")[()]))


def _files(d: Path):
    return sorted(f.name for f in d.iterdir())


def test_format_is_unchanged_and_frozen_store_reads_prototype_entries(tmp_path):
    """Format identity with the PRE-M11.2 writer (the M9.5 Store.save, read from Git at the M11.1 commit ef86773)."""
    import importlib.util
    import subprocess
    st, mid = _new(tmp_path)
    p = st.save(mid, REC, Q, {"x": 1})
    old_src = subprocess.run(["git", "show", "ef86773:tools/aerocase/aeromatrix.py"], cwd=ROOT, capture_output=True,
                             text=True, encoding="utf-8", check=True).stdout
    old_path = ROOT / "tools" / "aerocase" / "_aeromatrix_pre_m11_2_test_copy.py"
    old_path.write_text(old_src, encoding="utf-8")
    try:
        name = "aerocase._aeromatrix_pre_m11_2_test_copy"
        spec = importlib.util.spec_from_file_location(name, old_path)
        old = importlib.util.module_from_spec(spec)
        sys.modules[name] = old
        spec.loader.exec_module(old)
        q = tmp_path / "frozen"
        old.Store(q).save(mid, REC, Q, {"x": 1})
        # CP-009 (M11.3): the storage format (schema aerocase-aero-matrix/1, members, array bytes, every meta key) is
        # unchanged; the ONLY difference is the added provenance key meta["writer"] (writer identity, not in the
        # identifier). Before CP-009 the entries were byte-identical (M11.2).
        old_a, old_m = _entry(q / p.name)
        new_a, new_m = _entry(p)
        assert set(old_a) == set(new_a) and all(old_a[k].tobytes() == new_a[k].tobytes() for k in old_a)
        assert set(new_m) - set(old_m) == {"writer"} and {k: v for k, v in new_m.items() if k != "writer"} == old_m
        assert new_m["writer"]["store_schema"] == old_m["schema"] == am.STORE_SCHEMA
        assert np.array_equal(old.Store(tmp_path).load(mid, REC), Q)       # old reader accepts the new writer
        assert np.array_equal(am.Store(q).load(mid, REC), Q)               # new reader accepts old entries
    finally:
        sys.modules.pop("aerocase._aeromatrix_pre_m11_2_test_copy", None)
        old_path.unlink()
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
    monkeypatch.setattr(am.os, "fsync", boom)
    with pytest.raises(OSError):
        st.save(mid, REC, Q, {})
    assert not st.path(mid).exists()                                        # nothing published
    assert po.read_bytes() == before                                        # the valid entry is untouched
    assert not [f for f in _files(tmp_path) if f.endswith(".tmp")]          # temporary removed on the error path


def test_damaged_temporary_file_is_never_published(tmp_path, monkeypatch):
    st, mid = _new(tmp_path)
    real = am.Store._read_verified

    def corrupt_then_read(self, p, mid_, record):
        if p.name.endswith(".tmp"):
            p.write_bytes(p.read_bytes()[:50])                              # disk returns a short file
        return real(self, p, mid_, record)
    monkeypatch.setattr(am.Store, "_read_verified", corrupt_then_read)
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
            out.append(am.Store(tmp_path).save(mid, REC, Q, {}))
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
    real = am.Store._publish

    busy = []

    def racer(self, tmp, p):
        if busy:                                                            # the competitor publishes normally
            return real(self, tmp, p)
        busy.append(1)
        am.Store(tmp_path).save(mid, REC, Q * 3, {})                         # the competitor wins first
        return real(self, tmp, p)
    monkeypatch.setattr(am.Store, "_publish", racer)
    with pytest.raises(am.AeroMatrixError):
        st.save(mid, REC, Q, {})
    assert np.array_equal(am.Store(tmp_path).load(mid, REC), Q * 3)     # the winner's valid entry is untouched
    assert not [f for f in _files(tmp_path) if f.endswith(".tmp")]


def _proc_writer(d, n):
    sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src")]
    from aerocase import aeromatrix as am2
    for _ in range(n):
        am2.Store(Path(d)).save(am2.identifier(REC), REC, Q, {})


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
    assert not isinstance(e.value, am.DamagedEntry) and "differs from the requested" in e.value.problems[0]["message"]
    assert p.read_bytes() == before and [f.name for f in tmp_path.iterdir()] == [p.name]


def test_quarantine_race_never_displaces_a_concurrently_published_valid_entry(tmp_path, monkeypatch):
    """Review r24 F1: writer A judges the entry damaged; before A moves it aside, writer B quarantines the damaged file
    and publishes a VALID entry. A's quarantine must detect that the bytes it would move are not the damaged ones and
    put them back: the valid entry stays published, no valid file is labelled damaged."""
    st, mid = _new(tmp_path)
    p = st.save(mid, REC, Q, {})
    valid = p.read_bytes()
    p.write_bytes(valid[: len(valid) // 3])                                 # damaged entry
    with pytest.raises(am.DamagedEntry) as e:
        st._read_verified(p, mid, REC)
    damaged_sha = e.value.sha256
    B = am.Store(tmp_path)                                             # writer B: quarantine + valid publish
    B._quarantine(p, damaged_sha)
    B.save(mid, REC, Q, {})
    assert p.read_bytes() == valid
    assert st._quarantine(p, damaged_sha) is None                          # writer A, stale judgement: no-op
    assert p.read_bytes() == valid and np.array_equal(st.load(mid, REC), Q)
    names = sorted(f.name for f in tmp_path.iterdir())
    assert sum(".damaged-" in n for n in names) == 1 and not any(".displaced-" in n for n in names)


# ----------------------------------------------------------------------------------------------- M11.2 focused tests
def test_interrupted_publish_leaves_no_entry_and_a_retry_succeeds(tmp_path, monkeypatch):
    """A crash between the verified temporary write and the publish: no final entry, the temporary file is removed by
    the writer's finally clause, and a later save publishes normally."""
    st, mid = _new(tmp_path)

    def boom(self, tmp, p):
        raise KeyboardInterrupt
    monkeypatch.setattr(am.Store, "_publish", boom)
    with pytest.raises(KeyboardInterrupt):
        st.save(mid, REC, Q, {})
    assert _files(tmp_path) == []
    monkeypatch.undo()
    st.save(mid, REC, Q, {})
    assert np.array_equal(st.load(mid, REC), Q)


def test_recovery_is_idempotent_and_never_touches_valid_entries(tmp_path):
    st, mid = _new(tmp_path)
    p = st.save(mid, REC, Q, {})
    b = p.read_bytes()
    stale = tmp_path / f".{mid}.{'0' * 32}.tmp"
    stale.write_bytes(b[:100])
    os.utime(stale, (time.time() - 7200, time.time() - 7200))
    other = tmp_path / "unrelated.tmp"
    other.write_bytes(b"x")
    r1 = st.recover()
    r2 = st.recover()
    assert r1["removed_temporary"] == [stale.name] and r2["removed_temporary"] == []
    assert p.read_bytes() == b and other.exists()


def test_identifier_record_mismatch_is_refused_before_any_write(tmp_path):
    st, mid = _new(tmp_path)
    with pytest.raises(am.AeroMatrixError):
        st.save("0" * len(mid), REC, Q, {})
    assert not tmp_path.exists() or _files(tmp_path) == []


def test_verified_m9_5_store_entries_load_unchanged_read_only():
    """Every entry of the verified M9.5 store (Git-ignored, if present) loads through the new reader with its own
    record; the bytes are hash-checked before and after (the test never writes there)."""
    import hashlib
    import json
    import io
    d = ROOT / "work" / "m9_5" / "aero_matrices"
    files = sorted(d.glob("*.npz")) if d.is_dir() else []
    if not files:
        pytest.skip("verified M9.5 store not present in this checkout")
    before = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    st = am.Store(d)
    for f in files:
        with np.load(io.BytesIO(f.read_bytes()), allow_pickle=False) as z:
            meta = json.loads(str(z["meta_json"][()]))
        Qs, _ = st.load_with_check(f.stem, meta["record"])
        assert Qs.ndim == 3
    assert before == {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    assert sorted(x.name for x in d.iterdir() if x.is_file()) == sorted(x.name for x in d.iterdir() if x.is_file())
