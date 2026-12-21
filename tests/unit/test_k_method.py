"""k-method (formulation Eq. 4.2) and direct determinant solution."""
import numpy as np
import pytest

from agard_flutter.k_method import k_flutter_points, k_point, k_sweep, solve_flutter_determinant
from agard_flutter.quadratic_eigenvalue import normalize_vector


def test_each_root_satisfies_the_harmonic_flutter_equation(system):
    for k in (0.2, 0.4355, 1.3):
        pt = k_point(system, k)
        for j in range(system.n):
            D = system.flutter_matrix(pt.omega[j], pt.V[j], g=pt.g[j])
            r = np.linalg.norm(D @ pt.X[:, j]) / np.linalg.norm(D)
            assert r < 1e-13


def test_single_onset_and_agreement_with_determinant(k_result, system):
    sw, fl = k_result
    onsets = [f for f in fl if f.direction == "onset"]
    assert len(onsets) == 1
    f = onsets[0]
    d = solve_flutter_determinant(system, f.k, f.V)
    assert d.info["success"] and d.info["sigma_ratio"] < 1e-14
    assert f.V == pytest.approx(d.V, rel=1e-12) and f.k == pytest.approx(d.k, rel=1e-12)
    assert abs(f.info["g_at_root"]) < 1e-12


def test_tracking_continuity(k_result):
    sw, _ = k_result
    assert sw.unresolved == [] and np.min(sw.min_mac) > 0.99
    # smoothness in log-log: |d ln(omega) / d ln(k)| stays bounded (a branch jump would not)
    for j in range(sw.omega.shape[1]):
        slope = np.diff(np.log(sw.omega[:, j])) / np.diff(np.log(sw.k))
        assert np.max(np.abs(slope)) < 2.0
        assert np.max(np.abs(np.diff(slope))) < 0.2


@pytest.mark.parametrize("n_k", [25, 60, 150, 600])
def test_k_grid_refinement_independence(system, k_result, n_k):
    """The refined flutter point does not depend on the k grid (Brent refinement on k)."""
    ref = [f for f in k_result[1] if f.direction == "onset"][0]
    sw = k_sweep(system, np.linspace(0.05, 3.0, n_k))
    f = [f for f in k_flutter_points(system, sw) if f.direction == "onset"][0]
    assert f.V == pytest.approx(ref.V, rel=1e-11) and f.k == pytest.approx(ref.k, rel=1e-11)


def test_flutter_mode_phase_is_normalization_independent(k_result, system):
    f = [f for f in k_result[1] if f.direction == "onset"][0]
    x1 = normalize_vector(f.x, system.weight)
    x2 = normalize_vector((0.3 - 2.0j) * f.x, system.weight, ref_index=1)
    assert x1[0] / x1[1] == pytest.approx(x2[0] / x2[1], rel=1e-12)


def test_rejects_nonpositive_k(system):
    with pytest.raises(ValueError):
        k_point(system, 0.0)
