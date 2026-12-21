"""M6 unit tests: GAF interpolation in k, modal AGARD system assembly, dimensional consistency,
flight conditions, density continuation (formulation §1.3, §3.9, §4.1-4.3, §5; M6 report §3-§7)."""
from dataclasses import replace

import numpy as np
import pytest

from agard_flutter.coupling.gaf import GAFTable
from agard_flutter.coupling.gaf_interp import GAFInterpolator
from agard_flutter.coupling.modal import load_weakened3
from agard_flutter.flight_conditions import (CONDITION_COLUMNS, RESULT_COLUMNS, dynamic_pressure, load_similarity,
                                             load_test_conditions)
from agard_flutter.flutter3d import (agard_system, density_continuation, participation, solve_density_at_speed,
                                     v_start)
from agard_flutter.k_method import solve_flutter_determinant
from agard_flutter.pk_solver import in_vacuo_modes, pk_solve
from agard_flutter.reference_cases import ROOT

GAF = ROOT / "data" / "processed" / "gaf"
K_NODES = np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 1.5, 2.0])


def synthetic_table(f, n=2, k=K_NODES):
    """Table whose every entry (i, j) is (i + 1) (j + 2) f(k) (complex)."""
    w = np.outer(np.arange(1, n + 1), np.arange(2, n + 2))
    Q = np.array([w * f(kk) for kk in k])
    return GAFTable(mach=0.5, k=k, Q=Q, b_ref=0.279349, mode_ids=tuple(range(1, n + 1)))


def m5_table(M="0p499"):
    return GAFTable.load(GAF / f"agard_weakened3_gaf_M{M}_32x64.npz")


# ----------------------------------------------------------------------------------- interpolation
@pytest.mark.parametrize("method", ["linear", "pchip", "cubic"])
@pytest.mark.parametrize("lowk", ["none", "klnk"])
def test_interpolation_reproduces_nodes_and_linear_fields(method, lowk):
    t = synthetic_table(lambda k: (1.0 - 2.0 * k) + 1j * (0.3 + 0.7 * k))
    I = GAFInterpolator(t, method, lowk)
    for ik, k in enumerate(t.k):
        assert np.allclose(I(k), t.Q[ik], rtol=0, atol=1e-13)
    # linear Re: exact everywhere; Im linear: exact above k_1 (the klnk branch replaces it below k_1)
    for k in (0.07, 0.33, 1.2, 1.999):
        assert np.allclose(I(k), t.Q[0] * 0 + np.outer([1, 2], [2, 3]) * ((1 - 2 * k) + 1j * (0.3 + 0.7 * k)), atol=1e-12)


def test_cubic_not_a_knot_exact_for_cubic_polynomials():
    f = lambda k: (1 - k + 0.5 * k**2 - 0.2 * k**3) + 1j * (0.1 * k - k**2 + 0.3 * k**3)  # noqa: E731
    I = GAFInterpolator(synthetic_table(f), "cubic", "none")
    w = np.outer([1, 2], [2, 3])
    for k in np.linspace(0, 2, 37):
        assert np.allclose(I(k), w * f(k), atol=1e-12)


def test_klnk_low_frequency_branch_is_exact_for_asymptotic_form():
    a, b = -0.8, 0.35
    f = lambda k: 0.4 + 1j * (a * k + b * k * np.log(k) if k > 0 else 0.0)  # noqa: E731
    I = GAFInterpolator(synthetic_table(f), "cubic", "klnk")
    In = GAFInterpolator(synthetic_table(f), "cubic", "none")
    w = np.outer([1, 2], [2, 3])
    for k in (1e-8, 1e-4, 0.01, 0.03, 0.049):
        assert np.allclose(I(k), w * f(k), atol=1e-13)
    # without the treatment a polynomial cannot follow k ln k near 0 (documents why it exists)
    assert np.abs(In(0.01) - w * f(0.01)).max() > 1e-3
    assert np.abs(I(0.0).imag).max() == 0.0


def test_no_extrapolation_and_mode_subset():
    t = m5_table()
    I = GAFInterpolator(t, "cubic", "klnk", (1, 2, 4))
    with pytest.raises(ValueError):
        I(2.0001)
    with pytest.raises(ValueError):
        I(-1e-9)
    full = GAFInterpolator(t, "cubic", "klnk")
    idx = [0, 1, 3]
    for k in (0.0, 0.13, 0.77):
        assert np.array_equal(I(k), full(k)[np.ix_(idx, idx)])
    # Re and Im are interpolated with the same scheme: Im of the table at a node is reproduced
    assert np.allclose(I(0.15), t.Q[3][np.ix_(idx, idx)], atol=1e-14)


# ----------------------------------------------------------------------------------- system assembly
def test_system_assembly_units_and_zero_airspeed_frequencies():
    """M = I [kg], K = diag(omega^2) [N/m], B = g omega [kg/s]; rho = 0 -> eigenvalues i omega_i (V7 item 4)."""
    m = (1, 2, 3, 4, 5, 6)
    for fs in ("fe", "hybrid_measured_1to4"):
        ms = load_weakened3(m, fs)
        s = agard_system(ms, GAFInterpolator(m5_table(), "cubic", "klnk", m), rho=0.0, g_struct=0.0)
        p, _ = in_vacuo_modes(s)
        assert np.allclose(p.imag, 2 * np.pi * ms.freq_hz, rtol=1e-10)
        assert np.allclose(p.real, 0.0, atol=1e-8)
        # GAF unchanged between frequency sets (GAFs never depend on frequencies)
        assert s.metadata["frequency_set"] == ms.freq_label
    sg = agard_system(load_weakened3(m), GAFInterpolator(m5_table(), "cubic", "klnk", m), rho=0.4, g_struct=0.02)
    w = 2 * np.pi * load_weakened3(m).freq_hz
    assert np.allclose(np.diag(sg.B), 0.02 * w) and np.allclose(sg.K_hyst, np.diag(w**2 * (1 + 0.02j)))
    with pytest.raises(ValueError):
        agard_system(load_weakened3((1, 2)), GAFInterpolator(m5_table(), "cubic", "klnk", (1, 3)), 0.4)


def _flutter_V(sys_, V0, k0):
    fp = solve_flutter_determinant(sys_, k0, V0)
    assert fp.info["success"] and fp.info["sigma_ratio"] < 1e-8
    return fp


def test_dimensional_consistency_unit_system_invariance():
    """Re-express the assembled equation in millimetres. With xi [mm] (modal mass still 1 kg, phi dimensionless),
    K [kg/s^2] unchanged, Q [m] -> 1000 Q [mm], rho [kg/m^3] -> 1e-9 rho [kg/mm^3], b_ref, V in mm, mm/s:
    q Q = (1e-9 rho)(1e3 V)^2/2 (1e3 Q) = 1e-3 (rho V^2/2 Q)... per mm of xi -> identical physics.
    The flutter speed must scale by exactly 1000 and omega, k must be unchanged. A wrong unit of Q
    (e.g. m^2, scaling 1e6) breaks the invariance (checked)."""
    m = (1, 2)
    ms = load_weakened3(m)
    I = GAFInterpolator(m5_table(), "cubic", "klnk", m)
    s = agard_system(ms, I, rho=0.427764)
    f_si = _flutter_V(s, 176.0, 0.218)
    s_mm = replace(s, Q=lambda k: 1e3 * I(k), b_ref=1e3 * s.b_ref, rho=1e-9 * s.rho)
    f_mm = _flutter_V(s_mm, 176.0e3, 0.218)
    assert f_mm.V / f_si.V == pytest.approx(1e3, rel=1e-9)
    assert f_mm.omega == pytest.approx(f_si.omega, rel=1e-9) and f_mm.k == pytest.approx(f_si.k, rel=1e-9)
    # a dimensionally wrong GAF unit (m^2 -> mm^2 scaling 1e6) changes the result
    s_bad = replace(s_mm, Q=lambda k: 1e6 * I(k))
    fb = solve_flutter_determinant(s_bad, 0.218, 176.0e3)
    assert not (fb.info["success"] and abs(fb.V / f_si.V / 1e3 - 1) < 1e-3)


def test_mode_scaling_invariance_of_flutter_point():
    """Phi -> Phi S: M -> S^2, K -> S^2 diag(omega^2), Q -> S Q S. The flutter point is invariant
    (normalisation independence, formulation §1.2)."""
    m = (1, 2, 3, 4)
    ms = load_weakened3(m)
    I = GAFInterpolator(m5_table("0p678"), "cubic", "klnk", m)
    s = agard_system(ms, I, rho=0.208213)
    S = np.diag([0.3, 2.0, 5.0, 0.7])
    s2 = replace(s, M=S @ S, K=S @ s.K @ S, K_hyst=(S @ s.K_hyst @ S).astype(complex), B=S @ s.B @ S,
                 Q=lambda k: S @ I(k) @ S, W=S @ S)
    f1, f2 = _flutter_V(s, 240.0, 0.145), _flutter_V(s2, 240.0, 0.145)
    assert f2.V == pytest.approx(f1.V, rel=1e-10) and f2.omega == pytest.approx(f1.omega, rel=1e-10)


def test_structural_damping_effects():
    """Roadmap V7 item 5 expected 'g = 0.02 shifts V_f upward'. That expectation FAILED for uniform
    HYSTERETIC damping (k-method form): V_f 176.024 -> 175.939 m/s (-0.05 %). Investigation (M6 report §9.6):
    damping on the bending-dominated flutter mode alone raises V_f (+0.07 %), damping on the torsion mode
    alone LOWERS it (-0.20 %) -- the known destabilising effect of damping in the non-driving mode of
    coupled-mode flutter -- and the hysteretic form gives the 38 Hz torsion mode omega_2/omega_f ~ 1.75 times
    the damping force of the viscous equivalent at the 21.9 Hz flutter frequency. The sign is therefore not
    universal; this test checks what is physically guaranteed instead:
      * damping only in the mode dominating the flutter eigenvector (mode 1) raises V_f;
      * uniform g = 0.02 changes V_f by less than 0.5 % (magnitude, both forms are reported in M6)."""
    m = (1, 2, 3, 4)
    ms = load_weakened3(m)
    I = GAFInterpolator(m5_table(), "cubic", "klnk", m)
    s0 = agard_system(ms, I, 0.427764, 0.0)
    f0 = _flutter_V(s0, 176.0, 0.218)
    w2 = ms.omega**2
    s1 = replace(s0, K_hyst=np.diag(w2 * (1 + 1j * np.array([0.02, 0, 0, 0]))).astype(complex))
    assert _flutter_V(s1, 176.0, 0.218).V > f0.V
    s2 = agard_system(ms, I, 0.427764, 0.02)
    assert abs(_flutter_V(s2, 176.0, 0.218).V / f0.V - 1) < 5e-3


# ----------------------------------------------------------------------------------- conventions
def test_matched_V_density_solution_is_consistent_with_fixed_rho_solution():
    """Fixed-M boundary: the fixed-rho solution V_f(rho0) and the matched-V solution rho_f(V_f) coincide."""
    m = (1, 2, 3, 4)
    s = agard_system(load_weakened3(m), GAFInterpolator(m5_table(), "cubic", "klnk", m), rho=0.427764)
    f = _flutter_V(s, 176.0, 0.218)
    r = solve_density_at_speed(s, f.V, rho0=0.4, k0=0.2)
    assert r["success"] and r["rho"] == pytest.approx(0.427764, rel=1e-9) and r["k"] == pytest.approx(f.k, rel=1e-9)
    assert r["sigma_ratio"] < 1e-10


def test_flight_condition_loader_reads_conditions_only():
    tcs = load_test_conditions((3, 2))
    assert [t.mach for t in tcs] == [0.499, 0.678]
    assert all(set(vars(t)) == {"point", "mach", "rho", "regime", "source"} for t in tcs)
    assert not set(CONDITION_COLUMNS) & set(RESULT_COLUMNS)
    sim = load_similarity()
    assert sim.b_s == pytest.approx(0.279349) and sim.omega_alpha > 0
    assert sim.mass_ratio(0.427764) == pytest.approx(sim.m_bar / (0.427764 * sim.v_frustum))
    assert dynamic_pressure(2.0, 3.0) == 9.0


def test_density_continuation_tracks_roots_from_vacuum():
    m = (1, 2, 3, 4, 5, 6)
    s = agard_system(load_weakened3(m), GAFInterpolator(m5_table(), "cubic", "klnk", m), rho=0.427764)
    V0 = v_start(s, 2.0)
    assert np.sqrt(s.K.max()) * s.b_ref / V0 <= 2.0 / 1.15 + 1e-12
    refs, d = density_continuation(s, V0)
    assert len(refs) == 6 and not d["unresolved"] and d["min_mac"] > 0.99
    # final references are converged p-k solutions of the full-density system
    for k, x, p in refs:
        pt = pk_solve(s, V0, k, x, p)
        assert pt.converged and abs(pt.p - p) < 1e-8 * abs(p)


def test_participation_sums_to_one():
    x = np.array([1 + 1j, 0.5, -0.2j])
    assert participation(x).sum() == pytest.approx(1.0)
    assert np.allclose(participation(3j * x), participation(x))


# ----------------------------------------------------------------------------------- convention continuity
class _KMaxQ:
    """Wraps a callable Q(k) with the k_max attribute the 3-D driver expects (no other change)."""

    def __init__(self, f, k_max):
        self.f, self.k_max = f, k_max

    def __call__(self, k):
        return self.f(k)


def test_3d_driver_reproduces_m2_typical_section_reference():
    """Roadmap V7 item 1: the M2 Theodorsen typical section (TP-2015-218765 Table CI, V_f = 173.26 ft/s,
    k_f = 0.4355), run through the SAME driver used for AGARD (density continuation, tracked p-k,
    k-method, label-independent pairing), reproduces the M2 tolerances. No convention (e^{i omega t},
    k = omega b/V, f = q Q x, p = omega (gamma + i)) changed between M2 and M6."""
    from agard_flutter.aeroelastic_system import typical_section_system
    from agard_flutter.flutter3d import analyse
    from agard_flutter.reference_cases import load_tp2015_standard_case
    from agard_flutter.units import FT
    case = load_tp2015_standard_case()
    s = typical_section_system(case.section, case.rho)
    s = replace(s, Q=_KMaxQ(s.Q, 5.0))
    fa = analyse(s, V_end=80.0, dV=1.0, V0=5.0, k_min=0.05, n_k=300, assess=False)
    c = fa.critical
    assert abs(c["V"] / FT - case.reference["V_f_ft_s"]["NACA496"]) <= 0.005
    assert abs(c["k"] - case.reference["k_f"]["NACA496"]) <= 0.00005
    assert abs(c["kmethod"]["dV_rel"]) < 1e-9 and c["sigma_ratio"] < 1e-10
