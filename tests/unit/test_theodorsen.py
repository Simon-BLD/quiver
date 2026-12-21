"""V1-2: Theodorsen function C(k) (formulation Eq. 2.4).

Independent references used:
* Bessel functions by direct numerical quadrature of their integral representations
  (DLMF 10.9.1 and 10.9.6/10.9.7 form), not scipy.special;
* modified-Bessel form C = K1(ik)/(K0(ik)+K1(ik)) (different SciPy routine and formula);
* analytic small-k series and large-k asymptote;
* NACA 496 Table II (published values; documented source errors SA-02).
"""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import kv

from agard_flutter.reference_cases import load_naca496_table2
from agard_flutter.theodorsen import EULER_GAMMA, K_SERIES_MAX, theodorsen_C, theodorsen_FG


def _J(n, x):
    return quad(lambda t: np.cos(n * t - x * np.sin(t)), 0, np.pi, epsabs=1e-14, epsrel=1e-13, limit=400)[0] / np.pi


def _Y(n, x):
    i1 = quad(lambda t: np.sin(x * np.sin(t) - n * t), 0, np.pi, epsabs=1e-14, epsrel=1e-13, limit=400)[0]
    # exponents combined to avoid inf*0; integrand < 1e-300 beyond t_max
    t_max = np.arcsinh(700.0 / x) + 1.0
    i2 = quad(lambda t: np.exp(n * t - x * np.sinh(t)) + (-1) ** n * np.exp(-n * t - x * np.sinh(t)), 0, t_max,
              epsabs=1e-14, epsrel=1e-13, limit=400)[0]
    return (i1 - i2) / np.pi


def _C_quadrature(k):
    """NACA 496 p.16 real form with quadrature Bessel functions."""
    J0, J1, Y0, Y1 = _J(0, k), _J(1, k), _Y(0, k), _Y(1, k)
    D = (J1 + Y0) ** 2 + (Y1 - J0) ** 2
    return complex((J1 * (J1 + Y0) + Y1 * (Y1 - J0)) / D, -(Y1 * Y0 + J1 * J0) / D)


# quad's internal error estimate is pessimistic for these oscillatory integrands; the actual
# accuracy is asserted against two other independent evaluations below.
pytestmark = pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")

K_CHECK = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4355, 0.5, 1.0, 2.0, 5.0, 10.0]


def test_exact_limits():
    assert theodorsen_C(0.0) == 1.0 + 0.0j
    assert theodorsen_C(np.inf) == 0.5 + 0.0j


@pytest.mark.parametrize("k", K_CHECK)
def test_against_quadrature_bessel(k):
    assert abs(theodorsen_C(k) - _C_quadrature(k)) < 1e-10


@pytest.mark.parametrize("k", K_CHECK)
def test_against_modified_bessel_form(k):
    z = 1j * k
    c_ref = kv(1, z) / (kv(0, z) + kv(1, z))
    assert abs(theodorsen_C(k) - c_ref) < 1e-12


def test_small_k_series_and_continuity():
    for k in np.logspace(-9, -4, 11):
        series = 1 - 0.5 * np.pi * k + 1j * k * (np.log(k / 2) + EULER_GAMMA)
        # next term is O(k^2 ln^2 k)
        assert abs(theodorsen_C(k) - series) < 5 * k**2 * np.log(k) ** 2
    # continuity across the series/Hankel switch
    lo, hi = theodorsen_C(K_SERIES_MAX * (1 - 1e-9)), theodorsen_C(K_SERIES_MAX * (1 + 1e-9))
    assert abs(lo - hi) < 1e-15
    # monotone approach to C(0) = 1
    ks = np.logspace(-14, -1, 60)
    err = np.abs(theodorsen_C(ks) - 1.0)
    assert np.all(np.diff(err) > 0) and err[0] < 1e-12


def test_large_k_asymptote():
    for k in (20.0, 100.0, 1e3, 1e4):
        c = theodorsen_C(k)
        assert abs(c - (0.5 - 1j / (8 * k))) * k**2 < 0.07   # remainder O(1/k^2)
    for k in (100.0, 1e3, 1e4):
        # leading remainder is real: F = 1/2 + 1/(16 k^2) + O(k^-4)
        assert abs(k**2 * (theodorsen_C(k).real - 0.5) - 1 / 16) < 2e-3
    assert abs(theodorsen_C(1e6) - 0.5) < 1e-6


def test_sign_and_monotonic_properties():
    k = np.logspace(-4, 3, 400)
    F, G = theodorsen_FG(k)
    C = theodorsen_C(k)
    assert np.all(G < 0)                                  # phase lag under e^{+i w t}
    assert np.all(np.diff(F) < 0)                         # F decreases from 1 to 1/2
    assert np.all(np.diff(np.abs(C)) < 0)                 # |C| < 1, decreasing
    assert np.all(np.angle(C) < 0)
    assert np.all((F > 0.5) & (F < 1.0))


def test_array_shape_and_scalar_return():
    assert isinstance(theodorsen_C(0.3), complex)
    a = theodorsen_C(np.array([[0.0, 0.1], [1.0, np.inf]]))
    assert a.shape == (2, 2) and a.dtype == np.complex128


@pytest.mark.parametrize("bad", [-1e-6, -1.0, np.nan])
def test_rejects_negative_or_nan(bad):
    with pytest.raises(ValueError):
        theodorsen_C(bad)


def test_naca496_table2_published_values():
    """Published Bessel columns agree within 3.5e-4 (hand-computed, 4 decimals), except the
    documented source error Y1(0.1) (SA-02). F, -G agree within 1 % for the unflagged rows
    (TP-2015-218765 p. 14-15 states < 1 % for 1/k <= 5); flagged rows are confirmed as source errors."""
    from scipy.special import jv, yv

    t = load_naca496_table2()
    k = t["k"]
    fin = np.isfinite(k) & (k > 0)
    bess = fin & np.isfinite(t["J0"])
    for name, fun in (("J0", lambda x: jv(0, x)), ("J1", lambda x: jv(1, x)),
                      ("Y0", lambda x: yv(0, x)), ("Y1", lambda x: yv(1, x))):
        d = np.abs(t[name][bess] - fun(k[bess]))
        if name == "Y1":
            bad = k[bess] == 0.1
            assert d[bad][0] > 0.5            # SA-02: printed -7.0317, exact -6.45895
            d = d[~bad]
        assert np.max(d) < 3.5e-4, name
    F, G = theodorsen_FG(k[fin])
    flag = t["flag"][fin] == "SA-02"
    relF = np.abs(t["F"][fin] - F) / F
    relG = np.abs(t["minus_G"][fin] + G) / (-G)
    assert np.all(relF[~flag] < 0.01) and np.all(relG[~flag] < 0.01)
    assert np.max(np.maximum(relF[flag], relG[flag])) > 0.008   # flagged rows really deviate
    # limit rows
    assert t["F"][np.isinf(k)][0] == 0.5 and t["F"][k == 0][0] == 1.0
