"""SR-009 (CP-012): postproc.run_basis, the OI-70 Model B route G2-RB (docs/m12_1_oi70_B_preregistration.md section 5).

Synthetic operators and bases only (no AGARD data). Each criterion is shown to accept the consistent case and to
reject the pre-registered kind of inconsistency.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agard_flutter.postproc import pressure as PR  # noqa: E402
from agard_flutter.postproc import run_basis as RB  # noqa: E402
from agard_flutter.postproc import work as WK  # noqa: E402


@pytest.fixture()
def sys_():
    r = np.random.default_rng(42)
    n, npan, nm = 12, 30, 4
    X = r.normal(size=(npan, 3 * n)) + 1j * r.normal(size=(npan, 3 * n))
    con = np.zeros(n, bool)
    con[3:6] = True
    for blk in (1, 2):
        X[:, blk * n:(blk + 1) * n][:, con] = 0.0              # constrained-joint slopes unused (as in X_B)
    phi_tab = r.normal(size=(3 * n, nm))
    phi_run = phi_tab.copy()
    phi_run[n:][np.r_[~con, ~con]] *= 1 + 1e-3 * r.normal(size=(2 * (~con).sum(), nm))   # a slope-method difference
    xy = r.uniform(0, 1, size=(n, 2))
    return {"X": X, "con": con, "phi_tab": phi_tab, "phi_run": phi_run, "xy": xy, "n": n, "r": r}


def test_tolerances_are_the_preregistered_values():
    assert RB.RB_IDENTITY_TOL == 1e-12 and RB.RB_OPERATOR_TOL == 1e-12 and RB.RB_WORK_IDENTITY_TOL == 1e-9
    assert RB.RULE_M86_NEGLIGIBLE_REL == 1e-6
    assert PR.G2_BASIS_TOL_REL == 1e-9 and PR.G3_K_TOL_REL == 1e-5 and WK.G4_GAF_TOL_REL == 1e-3 and WK.G5_BALANCE_TOL == 1e-3


def test_derive_is_the_operator_product_and_checks_shapes(sys_):
    D = RB.derive(sys_["X"], sys_["phi_run"])
    assert D.shape == (30, 4) and np.array_equal(D, sys_["X"] @ sys_["phi_run"])
    with pytest.raises(ValueError):
        RB.derive(sys_["X"], sys_["phi_run"][:-1])


def test_RB1_operator_identity_accepts_the_own_basis_and_rejects_another(sys_):
    D_tab = RB.derive(sys_["X"], sys_["phi_tab"])
    assert RB.operator_identity(D_tab, sys_["X"], sys_["phi_tab"])["ok"]
    bad = RB.operator_identity(D_tab, sys_["X"], sys_["phi_run"])
    assert not bad["ok"] and bad["rel"] > 1e-6
    X2 = sys_["X"] * (1 + 1e-4)                                  # another operator (e.g. another model's k_f)
    assert not RB.operator_identity(D_tab, X2, sys_["phi_tab"])["ok"]


def test_RB2_recomputation_rejects_a_corrupted_coupling_column(sys_):
    D = RB.derive(sys_["X"], sys_["phi_run"])
    assert RB.recomputation(D, sys_["X"], sys_["phi_run"])["rel"] == 0.0
    bad = D.copy()
    bad[:, 1] += 1e-3 * bad[:, 0]
    r = RB.recomputation(bad, sys_["X"], sys_["phi_run"])
    assert not r["ok"] and "max|D - X Phi|" in r["reason"]
    assert not RB.recomputation(D[:, :3], sys_["X"], sys_["phi_run"])["ok"]


def test_RB3_uses_the_original_G2_and_requires_all_signs_plus_one(sys_):
    p = sys_["phi_run"]
    g = PR.basis_sign_map(p, p.copy())
    assert g["ok"] and g["signs"] == [1] * 4
    q = p.copy(); q[:, 2] *= -1
    g = PR.basis_sign_map(p, q)
    assert g["ok"] and g["signs"][2] == -1                       # G2 alone accepts a sign: RB3 does not (all +1)
    assert not PR.basis_sign_map(p, sys_["phi_tab"])["ok"]       # historical slopes


def test_RB4_points_and_operators(sys_):
    xy, con = sys_["xy"], sys_["con"]
    assert RB.joint_compatibility(xy, xy.copy(), xy.copy(), con, con.copy(), con.copy())["ok"]
    s = xy.copy(); s[0, 0] += 1e-6
    r = RB.joint_compatibility(s, xy, xy, con, con, con)
    assert not r["ok"] and r["xy_max_abs_diff_m"] == pytest.approx(1e-6)
    c2 = con.copy(); c2[0] = True
    assert not RB.joint_compatibility(xy, xy, xy, c2, con, con)["ok"]
    assert not RB.joint_compatibility(xy[:-1], xy, xy, con, con, con)["ok"]
    H = {k: sys_["r"].normal(size=(30, 36)) for k in ("H_j", "H_xj", "H_l")}
    assert RB.operator_compatibility({k: v.copy() for k, v in H.items()}, H)["ok"]
    bad = {k: v.copy() for k, v in H.items()}
    bad["H_xj"] *= 1 + 1e-9
    r = RB.operator_compatibility(bad, H)
    assert not r["ok"] and "H_xj" in r["reason"]


def test_RB7_work_identity_holds_for_any_table_and_detects_a_broken_load_path(sys_):
    r = sys_["r"]
    H = r.normal(size=(30, 4))
    an = r.uniform(0.5, 2.0, 30)
    D = RB.derive(sys_["X"], sys_["phi_run"])
    xi = r.normal(size=4) + 1j * r.normal(size=4)
    w = RB.work_identity(812.0, an, H, D, xi)
    assert w["ok"] and w["rel"] < 1e-13
    # a GAF built with a different load operator than the panel work no longer satisfies the identity
    Q_bad = (H * 1.001).T @ (an[:, None] * D)
    Wp = WK.panel_work(812.0, an, H @ xi, D @ xi)
    assert abs(WK.generalised_work(812.0, Q_bad, xi) - Wp.sum()) / np.abs(Wp).sum() > 1e-9


def test_negligible_columns_is_the_R_M8_6_rule(sys_):
    D = RB.derive(sys_["X"], sys_["phi_run"])
    D[:, 3] *= 1e-8
    assert RB.negligible_columns(D).tolist() == [False, False, False, True]


def test_zero_slope_columns_make_the_constrained_joint_slopes_irrelevant(sys_):
    """The property that hides the 1-3 % root-joint deviation of model B from the aerodynamics."""
    n, con = sys_["n"], sys_["con"]
    p = sys_["phi_run"].copy()
    p[n:2 * n][con] += 0.03
    p[2 * n:][con] -= 0.03
    assert np.array_equal(RB.derive(sys_["X"], p), RB.derive(sys_["X"], sys_["phi_run"]))
