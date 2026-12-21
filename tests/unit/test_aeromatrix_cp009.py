"""CP-009 (M11.3): semantic aero-matrix cache identity and READ-ONLY legacy lookup.

Separation tested here (docs/cp009_semantic_cache_identity.md):
  operator identity   record["operator"]  = algorithm label, aero3d tree, fingerprint of `compute`
  numerical provenance record["numerics"] = NumPy, SciPy, dtype
  storage format      meta["schema"]      = aerocase-aero-matrix/1 (unchanged)
  writer identity     meta["writer"]      = SHA-256 of aeromatrix.py (provenance only, NOT in the identifier)
Miniature synthetic records and arrays in temporary directories; no DLM is evaluated. The real M9.5 store (Git-excluded
work/) is only READ, hash-checked before and after.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "tools", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from aerocase import aeromatrix as am  # noqa: E402

SRC = (ROOT / "tools/aerocase/aeromatrix.py").read_text(encoding="utf-8")
H = np.eye(3)
CORNERS = np.arange(24, dtype=float).reshape(2, 4, 3)
Q = (np.arange(18).reshape(2, 3, 3) * (1 + 0.5j)).astype(complex)


def _rec(**kw):
    a = dict(corners=CORNERS, H_j=H, H_xj=2 * H, H_l=3 * H, mach=0.5, k_nodes=[0.0, 0.5], b_ref=0.3, kernel="quartic",
             symmetry="symmetric", steady="vlm")
    a.update(kw)
    return am.identity_record(**a)


def _registry(tmp_path, gens, algorithm=am.OPERATOR_ALGORITHM, name="reg.json"):
    p = tmp_path / name
    p.write_text(json.dumps({"schema": "aerocase-legacy-generators/1", "operator_algorithm": algorithm,
                             "generators": gens}), encoding="utf-8")
    return p


def _gen(gsha="a" * 64, fp=None, commit="0" * 40):
    return {"generator_sha256": gsha, "commit": commit, "commit_date": "2026-01-01T00:00:00+00:00",
            "record_kind": am.LEGACY_RECORD_KIND,
            "compute_fingerprint_sha256": fp or am.operator_identity()["compute_fingerprint_sha256"]}


def _write_legacy(store_dir, rec_v2, reg, gsha, Qx=Q):
    """Write a kind-/1 entry as the registered writer `gsha` would have (via the unchanged storage format)."""
    leg = [r for g, r in am.legacy_identity_records(rec_v2, reg) if g["generator_sha256"] == gsha][0]
    mid = am.identifier(leg)
    return am.Store(store_dir).save(mid, leg, Qx, {"x": 1}), mid, leg


def _snapshot(d: Path):
    return {f.name: (f.stat().st_mtime_ns, hashlib.sha256(f.read_bytes()).hexdigest()) for f in sorted(d.iterdir())}


# ------------------------------------------------------------------------------------------------ operator identity
def test_fingerprint_ignores_docstring_comments_whitespace_and_the_rest_of_the_module():
    fp = am.operator_fingerprint(SRC)
    assert fp == am.operator_identity()["compute_fingerprint_sha256"]
    i = SRC.index("def compute(")
    j = SRC.index('"""', SRC.index('"""', i) + 3) + 3                        # end of the compute docstring
    variants = [
        SRC[:i] + SRC[i:j].replace("frozen", "FROZEN (edited docstring)") + SRC[j:],           # docstring edit
        SRC.replace("    fz = mesh.area * mesh.normal[:, 2]\n",
                    "    # a new comment line\n\n    fz = mesh.area * mesh.normal[:, 2]   # trailing comment\n"),
        SRC.replace("returned separately so that results", "returned separately (later docstring line) so that results"),
        SRC.replace("Q = np.zeros((len(k_nodes), n, n), complex)", "Q = np.zeros((len(k_nodes),  n,  n),  complex)"),
        SRC.replace("class Store:", "def _new_helper():\n    return 1\n\n\nclass Store:"),           # storage refactor
        SRC.replace("TMP_SUFFIX = \".tmp\"", "TMP_SUFFIX = \".tmp\"  # writer change"),
    ]
    for v in variants:
        assert v != SRC and am.operator_fingerprint(v) == fp


def test_fingerprint_changes_with_any_statement_of_compute():
    fp = am.operator_fingerprint(SRC)
    for a, b in (("H_xj + 1j * (float(k) / b_ref) * H_j", "H_xj - 1j * (float(k) / b_ref) * H_j"),   # sign of i k/b
                 ("Q[ik] = H_l.T @ (fz[:, None] * X)", "Q[ik] = H_l.T @ (fz[:, None] * X) * 1.0"),
                 ("steady=steady, symmetry=symmetry)", "steady=steady, symmetry=\"asymmetric\")"),
                 ("A = assemble_aic(", "A = 1 * assemble_aic(")):
        v = SRC.replace(a, b)
        assert v != SRC and am.operator_fingerprint(v) != fp, a


def test_fingerprint_rejects_absent_or_duplicate_operator_function():
    with pytest.raises(am.AeroMatrixError):
        am.operator_fingerprint("def other():\n    pass\n")
    with pytest.raises(am.AeroMatrixError):
        am.operator_fingerprint("def compute():\n    pass\n\n\ndef compute():\n    pass\n")


def test_identity_record_v2_separates_operator_numerics_and_has_no_writer():
    r = _rec()
    assert r["kind"] == am.RECORD_KIND == "structural_dof_aero_matrix/2"
    assert set(r["operator"]) == {"algorithm", "aero3d_tree_sha256", "compute_fingerprint_sha256"}
    assert set(r["numerics"]) == {"numpy", "scipy", "dtype"} and r["numerics"]["dtype"] == "complex128"
    assert "software" not in r and "generator_sha256" not in json.dumps(r)
    assert am.identifier(_rec()) == am.identifier(r)                     # deterministic
    for kw in (dict(mach=0.6), dict(k_nodes=[0.0, 0.6]), dict(b_ref=0.31), dict(kernel="parabolic"),
               dict(symmetry="none"), dict(steady="none"), dict(H_l=4 * H), dict(corners=CORNERS + 1e-12)):
        assert am.identifier(_rec(**kw)) != am.identifier(r), kw


def test_operator_change_invalidates_and_writer_change_does_not(monkeypatch):
    base = am.identifier(_rec())
    monkeypatch.setattr(am, "writer_provenance", lambda: {"aeromatrix_sha256": "f" * 64})   # writer refactor
    assert am.identifier(_rec()) == base
    changed = dict(am.operator_identity(), compute_fingerprint_sha256="0" * 64)
    monkeypatch.setattr(am, "operator_identity", lambda: changed)
    assert am.identifier(_rec()) != base                                 # operator (DLM maths) change re-keys
    monkeypatch.undo()
    monkeypatch.setattr(am, "aero3d_tree_sha256", lambda root=am.ROOT: "1" * 64)
    assert am.identifier(_rec()) != base                                 # aero3d (DLM kernel) change re-keys


def test_new_entry_stores_writer_provenance_in_meta_only(tmp_path):
    r = _rec()
    mid = am.identifier(r)
    p = am.Store(tmp_path).save(mid, r, Q, {"c": 1})
    with np.load(io.BytesIO(p.read_bytes()), allow_pickle=False) as d:
        meta = json.loads(str(d["meta_json"][()]))
    assert meta["schema"] == am.STORE_SCHEMA and meta["record"] == r
    assert meta["writer"]["aeromatrix_sha256"] == hashlib.sha256((ROOT / "tools/aerocase/aeromatrix.py").read_bytes()).hexdigest()
    assert np.array_equal(am.Store(tmp_path).load(mid, r), Q)


# ------------------------------------------------------------------------------------------------ legacy lookup
def test_legacy_entry_of_a_registered_operator_identical_writer_is_found_read_only(tmp_path):
    reg = _registry(tmp_path, [_gen()])
    sd = tmp_path / "store"
    r = _rec()
    p, mid, leg = _write_legacy(sd, r, reg, "a" * 64)
    assert leg["kind"] == am.LEGACY_RECORD_KIND and leg["software"]["generator_sha256"] == "a" * 64
    assert {k: v for k, v in leg.items() if k not in ("kind", "software")} == \
           {k: v for k, v in r.items() if k not in ("kind", "operator", "numerics")}
    before = _snapshot(sd)
    st = am.Store(sd)
    assert st.load_with_check(am.identifier(r), r) is None               # no kind-/2 entry
    Qg, chk, blk = st.load_legacy(r, reg)
    assert np.array_equal(Qg, Q) and chk == {"x": 1} and blk["identifier"] == mid and blk["record"] == leg
    assert blk["generator"]["generator_sha256"] == "a" * 64 and blk["equivalent_entries"] == []
    assert _snapshot(sd) == before                                       # nothing written, moved or touched


def test_unregistered_writer_is_never_admissible(tmp_path):
    reg = _registry(tmp_path, [_gen()])
    sd = tmp_path / "store"
    r = _rec()
    leg = dict(am.legacy_identity_records(r, reg)[0][1])
    leg["software"] = dict(leg["software"], generator_sha256="b" * 64)  # e.g. an uncommitted writer
    am.Store(sd).save(am.identifier(leg), leg, Q, {})
    assert am.Store(sd).load_legacy(r, reg) is None


def test_registered_writer_with_a_different_operator_is_not_admissible(tmp_path):
    sd = tmp_path / "store"
    r = _rec()
    reg_ok = _registry(tmp_path, [_gen()], name="ok.json")
    _write_legacy(sd, r, reg_ok, "a" * 64)
    reg_bad = _registry(tmp_path, [_gen(fp="9" * 64)], name="bad.json")  # same writer hash, other compute
    assert am.legacy_identity_records(r, reg_bad) == []
    assert am.Store(sd).load_legacy(r, reg_bad) is None
    reg_alg = _registry(tmp_path, [_gen()], algorithm="another operator/1", name="alg.json")
    assert am.Store(sd).load_legacy(r, reg_alg) is None


def test_legacy_entry_written_with_other_numerics_or_aero3d_does_not_match(tmp_path):
    reg = _registry(tmp_path, [_gen()])
    sd = tmp_path / "store"
    r = _rec()
    for field, val in (("numpy", "1.0.0"), ("scipy", "0.1"), ("aero3d_tree_sha256", "e" * 64)):
        leg = json.loads(json.dumps(am.legacy_identity_records(r, reg)[0][1]))
        leg["software"][field] = val
        am.Store(sd).save(am.identifier(leg), leg, Q, {})
    assert am.Store(sd).load_legacy(r, reg) is None
    for kw in (dict(mach=0.6), dict(H_j=5 * H)):                          # other inputs: no legacy candidate hit
        _write_legacy(sd, _rec(**kw), reg, "a" * 64)
    assert am.Store(sd).load_legacy(r, reg) is None


def test_equal_legacy_duplicates_are_accepted_and_different_ones_are_ambiguous(tmp_path):
    reg = _registry(tmp_path, [_gen("a" * 64, commit="1" * 40), _gen("c" * 64, commit="2" * 40)])
    r = _rec()
    sd = tmp_path / "eq"
    _, m1, _ = _write_legacy(sd, r, reg, "a" * 64)
    _, m2, _ = _write_legacy(sd, r, reg, "c" * 64)
    Qg, _, blk = am.Store(sd).load_legacy(r, reg)
    assert np.array_equal(Qg, Q) and blk["identifier"] == m1 and blk["equivalent_entries"] == [m2]
    sd2 = tmp_path / "amb"
    _write_legacy(sd2, r, reg, "a" * 64)
    _write_legacy(sd2, r, reg, "c" * 64, Qx=Q * (1 + 1e-15))
    before = _snapshot(sd2)
    with pytest.raises(am.AeroMatrixError) as e:
        am.Store(sd2).load_legacy(r, reg)
    assert e.value.problems[0]["code"] == "AERO_MATRIX_PROVENANCE" and "ambiguous" in str(e.value)
    assert _snapshot(sd2) == before


def test_damaged_legacy_entry_is_reported_and_left_in_place(tmp_path):
    reg = _registry(tmp_path, [_gen()])
    sd = tmp_path / "store"
    r = _rec()
    p, _, _ = _write_legacy(sd, r, reg, "a" * 64)
    b = p.read_bytes()
    p.write_bytes(b[: len(b) // 2])
    before = _snapshot(sd)
    with pytest.raises(am.DamagedEntry):
        am.Store(sd).load_legacy(r, reg)
    assert _snapshot(sd) == before                                       # never quarantined by a lookup


def test_legacy_lookup_works_on_a_read_only_store(tmp_path):
    reg = _registry(tmp_path, [_gen()])
    sd = tmp_path / "store"
    r = _rec()
    p, _, _ = _write_legacy(sd, r, reg, "a" * 64)
    os.chmod(p, stat.S_IREAD)
    try:
        before = _snapshot(sd)
        Qg, _, _ = am.Store(sd).load_legacy(r, reg)
        assert np.array_equal(Qg, Q) and _snapshot(sd) == before
    finally:
        os.chmod(p, stat.S_IREAD | stat.S_IWRITE)


def test_new_entries_are_published_atomically_beside_legacy_ones(tmp_path):
    """A kind-/2 entry for the same inputs is a NEW file (new identifier); concurrent writers publish exactly one; the
    legacy entry is untouched; a stale temporary from an interrupted write does not affect the lookup."""
    reg = _registry(tmp_path, [_gen()])
    sd = tmp_path / "store"
    r = _rec()
    p_leg, _, _ = _write_legacy(sd, r, reg, "a" * 64)
    leg_before = (p_leg.stat().st_mtime_ns, p_leg.read_bytes())
    (sd / f".{am.identifier(r)}.{'0' * 32}.tmp").write_bytes(b"interrupted")
    mid = am.identifier(r)
    errs, paths = [], []

    def w():
        try:
            paths.append(am.Store(sd).save(mid, r, Q, {}))
        except Exception as e:                                           # pragma: no cover
            errs.append(e)
    ts = [threading.Thread(target=w) for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs and len(set(paths)) == 1 and paths[0].name == f"{mid}.npz"
    assert (p_leg.stat().st_mtime_ns, p_leg.read_bytes()) == leg_before
    assert np.array_equal(am.Store(sd).load(mid, r), Q)
    names = sorted(f.name for f in sd.iterdir())
    assert names == sorted([p_leg.name, f"{mid}.npz", f".{mid}.{'0' * 32}.tmp"])


def test_flutterrun_prefers_the_semantic_entry_and_reports_a_legacy_hit(tmp_path, monkeypatch):
    from aerocase import flutterrun as fr
    reg = _registry(tmp_path, [_gen()])
    monkeypatch.setattr(am, "LEGACY_GENERATORS", reg)
    monkeypatch.setattr(am.Store.load_legacy, "__defaults__", (reg,))
    sd = tmp_path / "store"
    r = _rec()
    mid = am.identifier(r)
    _, lmid, leg = _write_legacy(sd, r, reg, "a" * 64)
    st = am.Store(sd)
    res = fr._from_store(st, 0.5, mid, r)
    assert res.provider == "store" and res.record["identifier"] == lmid and res.record["record"] == leg
    lg = res.record["legacy"]
    assert lg["semantic_identifier"] == mid and lg["semantic_record"] == r and lg["generator"]["commit"] == "0" * 40
    assert fr._from_store(st, 0.5, mid, r, legacy=False) is None
    st.save(mid, r, 2 * Q, {})                                           # a semantic entry takes precedence
    res2 = fr._from_store(st, 0.5, mid, r)
    assert res2.record["identifier"] == mid and "legacy" not in res2.record and np.array_equal(res2.Qss, 2 * Q)


# ------------------------------------------------------------------------------------------------ registry provenance
def test_registry_equals_the_git_blob_builder_output():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("git history not available")
    sys.path.insert(0, str(ROOT / "tools" / "m11_3"))
    import build_legacy_generators as b
    doc = b.build()
    assert json.loads(am.LEGACY_GENERATORS.read_text(encoding="utf-8")) == doc
    gens = {g["generator_sha256"][:12]: g for g in doc["generators"]}
    assert {"205938366962", "89161d1318e6"} <= set(gens)                 # M9.5 (21d5368) and CP-008 (db2ec18) writers
    for g in doc["generators"]:
        blob = subprocess.run(["git", "-C", str(ROOT), "show", f"{g['commit']}:tools/aerocase/aeromatrix.py"],
                              capture_output=True, check=True).stdout
        assert hashlib.sha256(blob).hexdigest() == g["generator_sha256"]
        assert am.operator_fingerprint(blob.decode("utf-8")) == g["compute_fingerprint_sha256"]
    cur = am.operator_identity()["compute_fingerprint_sha256"]
    assert gens["205938366962"]["compute_fingerprint_sha256"] == gens["89161d1318e6"]["compute_fingerprint_sha256"] == cur


def test_real_m9_5_store_plate_entries_are_recovered_read_only():
    """The verified M9.5 plate entries (writer 21d5368) resolve for the CURRENT plate runs through the legacy lookup;
    the bitwise-equal CP-008 copies are reported as equivalent; entries of the three UNCOMMITTED writers are never
    used. The store is hash-checked before and after."""
    from aerocase import flutterrun as fr
    sd = ROOT / "work/m9_5/aero_matrices"
    if not sd.exists() or not any(sd.glob("*.npz")):
        pytest.skip("aero-matrix store (Git-excluded work/) not present")
    before = _snapshot(sd)
    st = am.Store(sd)
    want = {"synthetic_plate.run.json": ("782359b425ba", ["6dfe55e4"]), "synthetic_plate_r2.run.json": ("664b2c7d9889", ["df968dd4"])}
    for name, (lid, eq) in want.items():
        prep = fr.prepare(ROOT / "cases/flutter_runs" / name, resolve_matrices=False)
        mid, rec = fr._identity(prep, 0.5)
        res = fr._from_store(st, 0.5, mid, rec)
        assert res is not None and res.record["identifier"].startswith(lid), name
        assert [e[:8] for e in res.record["legacy"]["equivalent_entries"]] == eq
        assert res.record["legacy"]["generator"]["commit"].startswith("21d5368")
    assert _snapshot(sd) == before
