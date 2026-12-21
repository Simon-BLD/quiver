"""SR-005 (M11.4) acceptance P3: the exact-preserving helpers of pk_continuation are bitwise identical to the operations
they replace (docs/change_proposals/SR-005_exact_preserving_spectrum_performance.md section 5). P1 (fingerprints of
complete results before / after) is evidence in results/m11_4/sr005_identity_*.json; P2 is test A5 of SR-004."""
import json
from pathlib import Path

import numpy as np
import pytest

from agard_flutter import pk_continuation as pc

ROOT = Path(__file__).resolve().parents[2]


def _matrices():
    rng = np.random.default_rng(20261218)
    out = [np.zeros((1, 1)), np.zeros((3, 3)), np.eye(4), np.array([[0.0, 1.0], [0.0, 0.0]])]
    for n in range(1, 9):
        for scale in (1e-200, 1e-8, 1.0, 1e8, 1e200):
            X = rng.standard_normal((n, n)) * scale
            out.append(X)
            out.append(X + 1j * rng.standard_normal((n, n)) * scale)
            if n > 1:
                R = X.copy(); R[-1] = R[0]                      # rank deficient
                out.append(R)
    return out


@pytest.mark.parametrize("X", _matrices())
def test_P3_norm2_is_bitwise_np_linalg_norm_2(X):
    a, b = pc._norm2(X), np.linalg.norm(X, 2)
    assert np.asarray(a).tobytes() == np.asarray(b).tobytes(), (a, b)


def _pencil_reference(M, B, K):
    """The pre-SR-005 _pencil (np.block assembly, np.linalg.norm), kept verbatim as the reference."""
    n = M.shape[0]
    nM, nB, nK = np.linalg.norm(M, 2), np.linalg.norm(B, 2), np.linalg.norm(K, 2)
    gam = np.sqrt(nK / nM) if nM > 0 and nK > 0 else 1.0
    dlt = 2.0 / (nK + gam * nB) if nK + gam * nB > 0 else 1.0
    real_qep = not (np.iscomplexobj(M) or np.iscomplexobj(B) or np.iscomplexobj(K))
    Z, I = np.zeros((n, n)), np.eye(n)
    A = np.block([[Z, I], [-dlt * K, -dlt * gam * B]])
    E = np.block([[I, Z], [Z, dlt * gam * gam * M]])
    if not real_qep:
        A, E = A.astype(complex), E.astype(complex)
    return A, E, gam, real_qep, (nM, nB, nK)


def _qeps():
    rng = np.random.default_rng(5)
    for n in (1, 2, 3, 6):
        for cplx in (None, "B", "K", "M", "all"):
            M = np.eye(n) + 0.1 * rng.standard_normal((n, n)); M = M @ M.T
            B = rng.standard_normal((n, n)) * 1e8                # the 1/K_FLOOR scale of the k -> 0 problem
            K = rng.standard_normal((n, n)) * 1e4
            if cplx in ("B", "all"): B = B + 1j * rng.standard_normal((n, n))
            if cplx in ("K", "all"): K = K + 1j * rng.standard_normal((n, n))
            if cplx in ("M", "all"): M = M + 1j * 0.01 * rng.standard_normal((n, n))
            yield M, B, K
    yield np.eye(2), np.zeros((2, 2)), np.zeros((2, 2))           # degenerate norms (gam = dlt = 1 branches)
    yield np.eye(2), -0.0 * np.eye(2), np.diag([-0.0, 3.0])       # signed zeros


@pytest.mark.parametrize("MBK", list(_qeps()))
def test_P3_pencil_is_bitwise_the_np_block_reference(MBK):
    got, ref = pc._pencil(*MBK), _pencil_reference(*MBK)
    for g, r in zip(got[:2], ref[:2]):
        assert g.dtype == r.dtype and g.shape == r.shape and g.tobytes() == r.tobytes()
    assert got[2] == ref[2] and got[3] == ref[3]
    assert np.asarray(got[4]).tobytes() == np.asarray(ref[4]).tobytes()


def test_P1_identity_fingerprints_recorded_and_equal():
    d = ROOT / "results" / "m11_4"
    before = json.loads((d / "sr005_identity_before.json").read_text(encoding="utf-8"))["cases"]
    repeat = json.loads((d / "sr005_identity_before_repeat.json").read_text(encoding="utf-8"))["cases"]
    after = json.loads((d / "sr005_identity_after.json").read_text(encoding="utf-8"))["cases"]
    assert set(before) == set(repeat) == set(after) and len(before) == 8
    for k in before:
        assert before[k]["sha256"] == repeat[k]["sha256"] == after[k]["sha256"], k
        for c in ("spectrum_evals", "n"):
            if c in before[k]:
                assert before[k][c] == after[k][c], k
