"""OI-70 amendment A1 (SR-008, POST-OBSERVATION criterion, docs/m12_oi70_amendment1.md): synthetic analytic tests of
E1a / E1b / E1c and of every negative-control type (wrong signs, wrong slopes, wrong coupling contributions)."""
from __future__ import annotations

import numpy as np
import pytest

from agard_flutter.postproc import equivalence as EQ
from agard_flutter.postproc import equivalence_a1 as A1

N_W, N_M, N_P, N_J = 20, 4, 30, 25
S = np.array([1.0, -1.0, 1.0, 1.0])
ACT, INA, M = [0, 1, 2], [3], 3
B_REF, K, Q = 0.279349, 0.2, 1e3


@pytest.fixture()
def s():
    r = np.random.default_rng(11)
    phi_tab = r.normal(size=(3 * N_W, N_M))
    phi_tab[:, M] *= 1e-11                                   # an in-plane mode: interface field at round-off level
    X = r.normal(size=(N_P, 3 * N_W)) + 1j * r.normal(size=(N_P, 3 * N_W))
    return {"r": r, "phi_tab": phi_tab, "X": X, "D": X @ phi_tab, "Hx": r.normal(size=(N_J, 3 * N_W)),
            "H": r.normal(size=(N_J, 3 * N_W)), "h": r.normal(size=(N_P, N_M)), "an": r.uniform(0.5, 1.5, N_P),
            "xi": r.normal(size=N_M) + 1j * r.normal(size=N_M)}


def perturb_slopes(r, phi, rel, cols):
    out = phi.copy()
    for k in (1, 2):
        sl = slice(k * N_W, (k + 1) * N_W)
        for c in cols:
            out[sl, c] += rel * np.abs(phi[sl, c]).max() * r.uniform(-1, 1, N_W)
    return out


def test_selection_needs_both_rules_on_both_sources():
    ok = A1.select_active([False, False, True], [0.9, 0.8, 1e-9], [0.9, 0.7, 1e-9])
    assert ok["ok"] and ok["active"] == [0, 1] and ok["inactive"] == [2]
    bad = A1.select_active([False, False, True], [0.9, 0.8, 0.5], [0.9, 0.7, 1e-9])      # in-plane on one source only
    assert not bad["ok"]
    assert A1.negligible_columns(np.array([[1.0, 1e-7], [2.0, 0.0]])).tolist() == [False, True]


def test_active_identification_is_stable_where_the_full_E1_is_not(s):
    phi_run = perturb_slopes(s["r"], s["phi_tab"] * S, 1e-8, range(N_M))
    assert not EQ.identify_transformation(phi_run, s["phi_tab"], N_W)["ok"]              # the original E1: ill-posed
    e = A1.identify_active(phi_run, s["phi_tab"], N_W, ACT, expected_signs=S)
    assert e["ok"] and e["T_dev_max"] < 1e-6 and e["kappa_A"] < 1e3 and e["signs_active"] == S[ACT].astype(int).tolist()
    assert max(abs(v) for c in e["diagnostics"]["projection_on_inactive_table_columns"].values() for v in c) > 1.0


def test_ill_conditioned_active_subspace_fails_E1a(s):
    phi = s["phi_tab"].copy()
    phi[:, 1] = phi[:, 0] + 1e-5 * phi[:, 1]                                                 # nearly collinear active columns
    e = A1.identify_active(phi * S, phi, N_W, ACT)
    assert not e["ok"] and e["kappa_A"] > 1e3


def test_wrong_documented_sign_or_flipped_column_fails_E1a(s):
    phi_run = s["phi_tab"] * S
    assert not A1.identify_active(phi_run, s["phi_tab"], N_W, ACT, expected_signs=-S)["ok"]
    flipped = phi_run.copy(); flipped[:, 0] *= -1
    assert not A1.identify_active(flipped, s["phi_tab"], N_W, ACT, expected_signs=S)["ok"]


def test_wrong_active_slopes_fail_E1a(s):
    e = A1.identify_active(perturb_slopes(s["r"], s["phi_tab"] * S, 1e-4, ACT), s["phi_tab"], N_W, ACT, expected_signs=S)
    assert not e["ok"] and e["T_dev_max"] > 1e-6


def test_inactive_mode_checks_pass_for_an_explained_round_off(s):
    phi_run = perturb_slopes(s["r"], s["phi_tab"] * S, 1e-8, [M])
    st = A1.inactive_structural(phi_run, s["phi_tab"], N_W, M, ACT, expected_sign=S[M])
    assert st["ok"] and st["own_scale_rel"]["w"] == 0.0 and st["magnitude_rel_to_active"]["w"] < 1e-10
    nw = A1.inactive_normalwash(s["Hx"], s["H"], K, B_REF, phi_run, s["phi_tab"], M, S[M], s["xi"])
    assert nw["ok"]
    ae = A1.inactive_aero(Q, s["an"], s["h"], s["D"], s["X"], phi_run, S, M, s["xi"])
    assert ae["ok"] and ae["magnitudes"]["dcp_col_rel_to_max"] < 1e-9


def test_wrong_inactive_sign_is_caught_on_the_own_scale_only(s):
    phi_run = s["phi_tab"] * S
    assert not A1.inactive_structural(phi_run, s["phi_tab"], N_W, M, ACT, expected_sign=-S[M])["ok"]
    Sw = S.copy(); Sw[M] *= -1
    ae = A1.inactive_aero(Q, s["an"], s["h"], s["D"], s["X"], phi_run, Sw, M, s["xi"])
    assert not ae["ok"] and ae["dcp_own_rel"] == pytest.approx(2.0)
    full = A1.full_equivalence(Q, s["an"], s["h"], s["D"], s["X"], phi_run, Sw, s["xi"], ACT, INA)
    assert full["c1_dcp_motion_rel"] < 1e-6 and not full["ok"] and full["c1_dcp_columns_rel"][M] == pytest.approx(2.0)


def test_wrong_inactive_slopes_fail_the_normalwash(s):
    phi_run = perturb_slopes(s["r"], s["phi_tab"] * S, 1e-4, [M])
    assert not A1.inactive_normalwash(s["Hx"], s["H"], K, B_REF, phi_run, s["phi_tab"], M, S[M], s["xi"])["ok"]


def test_inactive_mode_treated_as_nonexistent_or_wrongly_coupled_fails(s):
    phi_run = s["phi_tab"] * S
    D0 = s["D"].copy(); D0[:, M] = 0.0
    assert not A1.inactive_aero(Q, s["an"], s["h"], D0, s["X"], phi_run, S, M, s["xi"])["ok"]
    D7 = s["D"].copy(); D7[:, M] += 1e-3 * np.abs(D7[:, M]).max()
    r = A1.inactive_aero(Q, s["an"], s["h"], D7, s["X"], phi_run, S, M, s["xi"])
    assert not r["ok"] and r["gaf_col_rel"] > 1e-6


def test_full_equivalence_exact_and_swapped_coupling(s):
    phi_run = s["phi_tab"] * S
    ok = A1.full_equivalence(Q, s["an"], s["h"], s["D"], s["X"], phi_run, S, s["xi"], ACT, INA)
    assert ok["ok"] and ok["c1_dcp_motion_rel"] < 1e-13 and ok["c2_gaf_full_rel"] < 1e-13
    assert set(ok["c2_coupling_blocks_rel"]) == {"Q_IA", "Q_AI", "Q_II"} and len(ok["c3_modal_work_rel"]) == N_M
    D8 = s["D"].copy(); D8[:, [0, 1]] = D8[:, [1, 0]]
    bad = A1.full_equivalence(Q, s["an"], s["h"], D8, s["X"], phi_run, S, s["xi"], ACT, INA)
    assert not bad["ok"] and bad["c1_dcp_motion_rel"] > 1e-6 and bad["c2_gaf_full_rel"] > 1e-6


def test_stored_gaf_comparison_uses_the_G4_value(s):
    phi_run = s["phi_tab"] * S
    QT = s["h"].T @ (s["an"][:, None] * (s["D"] * S))
    r = A1.full_equivalence(Q, s["an"], s["h"], s["D"], s["X"], phi_run, S, s["xi"], ACT, INA, Q_stored=QT * (1 + 2e-3))
    assert not r["ok"] and r["c2_vs_stored_gaf_rel"] == pytest.approx(2e-3 / (1 + 2e-3), rel=1e-6)
