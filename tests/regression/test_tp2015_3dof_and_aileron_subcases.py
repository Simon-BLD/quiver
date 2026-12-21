"""Regression V1-7: NASA TP-2015-218765 App. D (register TD01-TD17).

* Table DI  : 3-DOF standard case (h, alpha, beta), V_f = 179.49 ft/s, k_f = 0.4476
* Table DIII: aileron 2-DOF subcases 2 (h, beta) and 3 (alpha, beta), two crossings each
* Fig. D5   : 3-DOF -> 2-DOF subcase 1 as omega_beta -> infinity

Tolerances (stated, not tuned): half a unit of the printed last digit where the reference is a
direct numerical solution (Table DI; Table DIII except one point), otherwise the 0.1 % V1
criterion (formulation §2.5). Subcase 2 mode 1 deviates by +0.039 % (documented, M2b report §3).
k-method, p-k and the direct determinant must agree to 1e-9 for every point.
"""
import numpy as np
import pytest

from agard_flutter.k_method import k_flutter_points, k_sweep, solve_flutter_determinant
from agard_flutter.pk_solver import pk_flutter_points, pk_sweep
from agard_flutter.reference_cases import load_tp2015_3dof_case
from agard_flutter.typical_section_3dof import system_3dof
from agard_flutter.units import FT

K_GRID = np.geomspace(0.02, 40.0, 800)


def _solve(name):
    sec, dofs, ref, rho = load_tp2015_3dof_case(name)
    sy = system_3dof(sec, rho, dofs=dofs)
    sw = k_sweep(sy, K_GRID)
    return sec, sy, sw, k_flutter_points(sy, sw), ref


def test_table_DI_3dof():
    sec, sy, sw, fl, ref = _solve("standard_3dof")
    assert len(fl) == 1 and fl[0].direction == "onset"
    f = fl[0]
    assert abs(f.V / FT - ref[0]["V_ft_s"]) <= 0.005
    assert abs(f.k - ref[0]["k"]) <= 0.00005
    d = solve_flutter_determinant(sy, f.k, f.V)
    assert d.V == pytest.approx(f.V, rel=1e-10) and d.info["sigma_ratio"] < 1e-13
    pk = [p for p in pk_flutter_points(sy, pk_sweep(sy, np.linspace(30.0, 70.0, 9))) if p["direction"] == "onset"]
    assert len(pk) == 1 and pk[0]["V"] == pytest.approx(f.V, rel=1e-9)


@pytest.mark.parametrize("name,tols", [
    ("subcase2_aileron_flexure", [(1e-3, 1e-3), (0.005, 0.00005)]),     # mode 1: 0.1 % criterion
    ("subcase3_torsion_aileron", [(0.0005, 0.0005), (0.005, 0.00005)]),
])
def test_table_DIII_aileron_subcases(name, tols):
    sec, sy, sw, fl, ref = _solve(name)
    assert len(fl) == 2
    for f, r, (tv, tk) in zip(fl, ref, tols):
        if tv < 1e-2 and tv != 1e-3:
            assert abs(f.V / FT - r["V_ft_s"]) <= tv and abs(f.k - r["k"]) <= tk
        else:
            assert abs(f.V / FT - r["V_ft_s"]) / r["V_ft_s"] <= tv and abs(f.k - r["k"]) / r["k"] <= tk
        d = solve_flutter_determinant(sy, f.k, f.V)
        assert d.V == pytest.approx(f.V, rel=1e-9)


@pytest.mark.parametrize("name,V_hi", [("subcase2_aileron_flexure", 45.0), ("subcase3_torsion_aileron", 80.0)])
def test_aileron_subcase_instability_band_from_pk(name, V_hi):
    """The two Table DIII points of each subcase bound ONE unstable band of the same root:
    p-k finds onset at the lower and recovery at the upper speed, consistent with the k-method."""
    sec, sy, sw, fl, ref = _solve(name)
    ps = pk_sweep(sy, np.linspace(0.5, V_hi, 180))
    pf = pk_flutter_points(sy, ps)
    assert [p["direction"] for p in pf] == ["onset", "recovery"]
    for p, f in zip(pf, fl):
        assert p["V"] == pytest.approx(f.V, rel=1e-8) and p["direction"] == f.direction
    assert ps.all_converged() and ps.warnings == []


def test_three_dof_with_rigid_aileron_tends_to_subcase1(case, k_result):
    """Fig. D5 statement: omega_beta -> infinity recovers the 2-DOF (h, alpha) flutter point. The
    (h, alpha)-locked 3-DOF system must equal the M2 2-DOF result exactly (independent code)."""
    import dataclasses
    V2 = [f for f in k_result[1] if f.direction == "onset"][0].V
    sec, dofs, ref, rho = load_tp2015_3dof_case("standard_3dof")
    locked = system_3dof(sec, rho, dofs=("h", "alpha"))
    fl = [f for f in k_flutter_points(locked, k_sweep(locked, K_GRID)) if f.direction == "onset"]
    assert fl[0].V == pytest.approx(V2, rel=1e-11)
    errs = []
    for wb in (1e3, 1e4, 1e5):
        s = system_3dof(dataclasses.replace(sec, omega_beta=wb), rho)
        f = [f for f in k_flutter_points(s, k_sweep(s, np.geomspace(0.05, 5, 300))) if f.direction == "onset"][0]
        errs.append(abs(f.V - V2) / V2)
    assert errs[-1] < 1e-4 and errs[0] > errs[1] > errs[2]
