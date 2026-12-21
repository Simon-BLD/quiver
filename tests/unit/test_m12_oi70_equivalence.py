"""OI-70 / SR-007: synthetic analytic tests of the basis-equivalence gate G2-E (docs/m12_oi70_preregistration.md section 5).

Synthetic bases: n_w interface points, rows [w; dw/dx; dw/dy], a known sign map S, random coupling operators and a random
basis-free pressure operator X with D = X Phi_tab (the table construction).
"""
from __future__ import annotations

import numpy as np
import pytest

from agard_flutter.postproc import equivalence as EQ

N_W, N_M, N_P, N_J = 20, 4, 30, 25
S = np.array([1.0, -1.0, 1.0, -1.0])
B_REF, K = 0.279349, 0.2


@pytest.fixture()
def sys_():
    r = np.random.default_rng(7)
    phi_tab = r.normal(size=(3 * N_W, N_M))
    X = r.normal(size=(N_P, 3 * N_W)) + 1j * r.normal(size=(N_P, 3 * N_W))
    return {"phi_tab": phi_tab, "X": X, "D": X @ phi_tab, "Hx": r.normal(size=(N_J, 3 * N_W)), "H": r.normal(size=(N_J, 3 * N_W)),
            "h_modes": r.normal(size=(N_P, N_M)), "area_nz": r.uniform(0.5, 1.5, N_P),
            "xi": r.normal(size=N_M) + 1j * r.normal(size=N_M), "r": r}


def slope_noise(r, phi, rel):
    d = np.zeros_like(phi)
    d[N_W:] = rel * np.abs(phi).max(axis=0)[None, :] * r.uniform(-1, 1, size=(2 * N_W, N_M))
    return d


def checks(s, phi_run, signs=S):
    keep = range(N_M)
    return (EQ.identify_transformation(phi_run, s["phi_tab"], N_W), EQ.w_rows_identity(phi_run, s["phi_tab"], signs, N_W),
            EQ.normalwash_equivalence(s["Hx"], s["H"], K, B_REF, phi_run, s["phi_tab"], signs, s["xi"], keep),
            EQ.dcp_reconstruction(s["D"], s["X"], phi_run, signs, s["xi"], keep),
            EQ.work_equivalence(1e3, s["area_nz"], s["h_modes"], s["D"], s["X"], phi_run, signs, s["xi"], keep))


def test_known_sign_map_with_an_explained_slope_perturbation_passes(sys_):
    phi_run = sys_["phi_tab"] * S + slope_noise(sys_["r"], sys_["phi_tab"], 1e-8)
    e1, e2, e4, e5, e6 = checks(sys_, phi_run)
    assert e1["ok"] and e1["signs"] == S.astype(int).tolist() and e2["ok"] and e4["ok"] and e5["ok"] and e6["ok"]
    assert e1["T_dev_max"] < 1e-7 and e4["rel_motion"] < 1e-6


def test_mode_mixing_fails_E1(sys_):
    T = np.diag(S) + 1e-3 * (1 - np.eye(N_M))
    assert not EQ.identify_transformation(sys_["phi_tab"] @ T, sys_["phi_tab"], N_W)["ok"]


def test_documented_sign_mismatch_fails_E1(sys_):
    e1 = EQ.identify_transformation(sys_["phi_tab"] * S, sys_["phi_tab"], N_W, expected_signs=-S)
    assert not e1["ok"] and not e1["expected_signs_match"]


def test_w_row_perturbation_fails_E2(sys_):
    phi_run = sys_["phi_tab"] * S
    phi_run[:N_W] += 1e-8 * np.abs(sys_["phi_tab"][:N_W]).max(axis=0)
    assert not EQ.w_rows_identity(phi_run, sys_["phi_tab"], S, N_W)["ok"]


def test_large_slope_perturbation_fails_E4(sys_):
    phi_run = sys_["phi_tab"] * S + slope_noise(sys_["r"], sys_["phi_tab"], 1e-3)
    assert not checks(sys_, phi_run)[2]["ok"]


def test_wrong_sign_on_one_mode_fails_E4_E5_E6(sys_):
    phi_run = sys_["phi_tab"] * S
    wrong = S.copy()
    wrong[1] *= -1
    _, _, e4, e5, e6 = checks(sys_, phi_run, wrong)
    assert not e4["ok"] and not e5["ok"] and not e6["ok"] and e5["rel_motion"] > 1e-2


def test_exact_reconstruction_passes_at_round_off(sys_):
    _, e2, e4, e5, e6 = checks(sys_, sys_["phi_tab"] * S)
    assert e2["residual_rel"] == [0.0] * N_M and e4["rel_motion"] == 0.0
    assert e5["rel_motion"] < 1e-13 and max(e5["rel_modes"]) < 1e-13
    assert e6["rel_gaf"] < 1e-13 and e6["rel_generalised_work"] < 1e-12 and e6["rel_panel_work"] < 1e-12


def test_near_null_column_makes_the_full_least_squares_E1_ill_posed(sys_):
    """Documents the OI-70 Model A finding: a basis column of relative size 1e-11 (an in-plane mode) lets a 1e-8 slope
    perturbation of the other modes project onto it with coefficients >> 1e-6, so the registered E1 fails although the
    diagonal is exactly +-1."""
    phi_tab = sys_["phi_tab"].copy()
    phi_tab[:, -1] *= 1e-11
    phi_run = phi_tab * S + slope_noise(sys_["r"], phi_tab, 1e-8) * (np.arange(N_M) < N_M - 1)
    e1 = EQ.identify_transformation(phi_run, phi_tab, N_W)
    assert not e1["ok"] and e1["T_dev_max"] > 1.0
    T = np.linalg.lstsq(phi_tab, phi_run, rcond=None)[0]
    assert np.allclose(np.abs(np.diag(T)), 1.0, atol=1e-6) and np.abs(T[:-1, :] - np.diag(S)[:-1, :]).max() < 1e-6
