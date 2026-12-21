"""Regression V1-10: NASA TP-2015-218765 standard case, subcase 1 (Table CI; register TS01-TS20).

Tolerances (stated, not tuned):
* V_f: published to 0.01 ft/s  -> |V_calc - 173.26| <= 0.005 ft/s (half a unit of the last digit)
* k_f: published to 1e-4       -> |k_calc - 0.4355| <= 0.00005
* the alternate methods ASM 1/2 of Table CI (grid interpolation, 0.03 % spread) within 0.1 %
  (formulation §2.5 criterion)
* Fig. C2 zero crossings at v = 160 ft/s: reproducing the reference PROCEDURE (k grid 0.01,
  linear interpolation) must give the printed 4-decimal values to within rounding (0.5e-4);
  the exact roots must lie within 2e-4 of the printed values.
All three solution paths (k-method, p-k, direct determinant) must agree to 1e-10.
"""
import numpy as np
import pytest
from scipy.optimize import brentq

from agard_flutter.k_method import solve_flutter_determinant
from agard_flutter.units import FT


@pytest.fixture(scope="module")
def results(case, system, k_result, pk_result):
    fk = [f for f in k_result[1] if f.direction == "onset"]
    fp = [f for f in pk_result[1] if f["direction"] == "onset"]
    assert len(fk) == 1 and len(fp) == 1, "exactly one flutter onset expected (TP-2015 p.65)"
    fd = solve_flutter_determinant(system, fk[0].k, fk[0].V)
    return {"k-method": (fk[0].V, fk[0].k), "p-k": (fp[0]["V"], fp[0]["k"]), "determinant": (fd.V, fd.k)}


@pytest.mark.parametrize("method", ["k-method", "p-k", "determinant"])
def test_reproduces_table_CI(case, results, method):
    V, k = results[method]
    ref = case.reference
    assert abs(V / FT - ref["V_f_ft_s"]["NACA496"]) <= 0.005
    assert abs(k - ref["k_f"]["NACA496"]) <= 0.00005
    assert abs(V / FT - ref["V_f_ft_s"]["ASM3"]) <= 0.005
    for alt in ("ASM1", "ASM2"):
        assert abs(V / FT - ref["V_f_ft_s"][alt]) / ref["V_f_ft_s"][alt] < 1e-3
        assert abs(k - ref["k_f"][alt]) / ref["k_f"][alt] < 1e-3


def test_three_paths_agree(results):
    V0, k0 = results["determinant"]
    for m in ("k-method", "p-k"):
        assert results[m][0] == pytest.approx(V0, rel=1e-10)
        assert results[m][1] == pytest.approx(k0, rel=1e-10)


def _det(system, k, V):
    return np.linalg.det(system.flutter_matrix(k * V / system.b_ref, V))


def test_fig_C2_zero_crossings_at_160_fps(case, system):
    """Perry interpolates Z1 = Re det N and Z2 = k Im det N (TP-2015 Eqs. C8-C9; N is the NACA 496
    nondimensional matrix). det N = det D * b / ((kappa w^2)^2 m^2 b^3), a positive k-dependent
    factor: zeros are unchanged, but the linear-interpolation result is not, so the scaling is
    emulated exactly."""
    c2 = case.reference["fig_C2_v160"]
    V = c2["V_m_s"]
    sec, b = case.section, case.section.b

    def detN(k):
        w = k * V / b
        return _det(system, k, V) * b / ((case.kappa * w * w) ** 2 * sec.m**2 * b**3)

    # reference procedure: k = 0.01 ... 2.00 step 0.01, linear interpolation of the zero crossings
    kg = np.round(np.arange(1, 201) * 0.01, 10)
    d = np.array([detN(k) for k in kg])
    for part, printed, scale in ((np.real, c2["k_zero_re"], np.ones_like(kg)), (np.imag, c2["k_zero_im"], kg)):
        y = part(d) * scale
        idx = np.where(np.sign(y[:-1]) != np.sign(y[1:]))[0]
        lin = [kg[i] - y[i] * (kg[i + 1] - kg[i]) / (y[i + 1] - y[i]) for i in idx]
        exact = [brentq(lambda k: part(_det(system, k, V)), kg[i], kg[i + 1], xtol=1e-14) for i in idx]
        assert len(lin) == len(printed)
        for l_, e_, p_ in zip(lin, exact, printed):
            assert abs(l_ - p_) <= 0.5e-4 + 1e-12       # procedure reproduced to the printed digit
            assert abs(e_ - p_) <= 2e-4                  # exact root within interpolation error
