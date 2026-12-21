"""Mode tracking: weighted complex MAC and branch assignment (formulation §4.4)."""
import numpy as np
import pytest

from agard_flutter.mode_tracking import assign, mac


def test_mac_basic_properties():
    a = np.array([1.0 + 0.5j, -0.3j])
    assert mac(a, a) == pytest.approx(1.0)
    assert mac(a, (3 - 2j) * a) == pytest.approx(1.0)               # complex scaling invariance
    assert mac(np.array([1, 0]), np.array([0, 1])) == pytest.approx(0.0)
    b = np.array([0.2, 1.0 - 1j])
    assert mac(a, b) == pytest.approx(mac(b, a))


def test_weighted_mac_is_unit_independent():
    """Changing DOF units (h from m to mm) with the weight transformed consistently leaves MAC unchanged,
    whereas the unweighted MAC changes."""
    W = np.array([[3.0, 0.4], [0.4, 0.2]])
    a, b = np.array([0.01 + 0.002j, 1.0]), np.array([0.02, 0.3 + 0.9j])
    S = np.diag([1000.0, 1.0])                     # new coords = S old
    Si = np.linalg.inv(S)
    W2 = Si.T @ W @ Si
    assert mac(S @ a, S @ b, W2) == pytest.approx(mac(a, b, W), rel=1e-12)
    assert abs(mac(S @ a, S @ b) - mac(a, b)) > 1e-3


def test_assignment_follows_shapes_through_frequency_crossing():
    """Two roots exchange frequency order; shapes are distinct. Frequency sorting would swap
    the labels, correlation-based assignment does not."""
    xa, xb = np.array([1.0, 0.1]), np.array([-0.1, 1.0])
    prev_p = np.array([1j * 10.0, 1j * 10.5])
    prev_X = np.column_stack([xa, xb])
    new_p = np.array([1j * 10.4, 1j * 10.1])          # a moved 10.0 -> 10.4, b moved 10.5 -> 10.1
    new_X = np.column_stack([xa + 0.01, xb + 0.01])
    res = assign(prev_p, prev_X, new_p, new_X)
    assert list(res.index) == [0, 1]
    assert not res.ambiguous and np.all(res.mac > 0.99)
    by_frequency = list(np.argsort(new_p.imag))           # lowest previous -> lowest new
    assert by_frequency == [1, 0] and by_frequency != list(res.index)


def test_ambiguous_flag_for_degenerate_shapes():
    x = np.array([1.0, 0.5])
    res = assign(np.array([1j, 1.01j]), np.column_stack([x, x]), np.array([1j, 1.01j]), np.column_stack([x, x]))
    assert res.ambiguous
