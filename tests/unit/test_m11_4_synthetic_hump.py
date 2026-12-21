"""M11.4 (DEV-5 assessment): SYNTHETIC hump-mode benchmark with an exactly known onset-recovery-onset sequence.

Evidence for DEV-5a (hump-mode detection capability: SATISFIED; owner decision 2026-12-18 splitting DEV-5 after M11.5).
Not a physical aerodynamic model and not a replacement for T8: DEV-5b, the T8 demonstration, is NOT DEMONSTRATED and
`test_T8_multiple_crossings_on_one_branch` stays strict xfail. Purpose: show that the production chain (flutterrun.analyse_modal -> flutter3d.analyse -> p-k sweep with SR-003 /
SR-004 -> pk_flutter_points) detects and orders three g = 0 crossings on ONE branch when they exist, against a closed
form that uses no project solver.

Construction (formulation Eq. 4.1, unit modal mass): mode 1 with structural frequency w_s, Q_R = 0 and
    Q_I(k) = c (k - k1)(k - k2)(k - k3)        (a cubic: reproduced exactly by the not-a-knot cubic GAF interpolation)
so F(p) = p^2 + B_eff p + w_s^2 with B_eff = -q b/(V k) Q_I(k), Re p = -B_eff / 2 and sign(g) = sign(Q_I(k*)). At a zero
k_i of Q_I, B_eff = 0, p = +- i w_s exactly, hence the consistent k* = w_s b / V and the crossing speeds are EXACTLY
    V_i = w_s b / k_i.
With c < 0 and k1 > k2 > k3 the root is stable for k > k1 and V increasing (k* decreasing) gives onset at V_1, recovery
at V_2, onset at V_3. Mode 2 is a decoupled, aerodynamically inert companion (second column; Q = 0 in its row/column).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "tools",):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agard_flutter.coupling.gaf import GAFTable  # noqa: E402

B_REF = 1.0
W_S = 2 * np.pi * 10.0          # rad/s
W_2 = 2 * np.pi * 5.0           # rad/s, inert companion; consistent k = W_2 b / V in [0.24, 0.90] inside the table
K_ZEROS = (1.5, 1.0, 0.6)
C = -1.0
RHO = 1.225
SETTINGS = {"interpolation": "cubic", "low_k": "none", "v_start_margin": 1.15, "k_min": 0.01, "n_k": 400,
            "tol_abs": 1e-12, "tol_rel": 1e-11}


def table():
    k = np.round(np.arange(0, 401) * 0.005, 12)
    QI = C * (k - K_ZEROS[0]) * (k - K_ZEROS[1]) * (k - K_ZEROS[2])
    Q = np.zeros((len(k), 2, 2), complex)
    Q[:, 0, 0] = 1j * QI
    return GAFTable(mach=0.0, k=k, Q=Q, b_ref=B_REF, mode_ids=(1, 2),
                    meta={"source": "SYNTHETIC hump benchmark (M11.4), not an aerodynamic model"})


@pytest.fixture(scope="module")
def run():
    from aerocase.flutterrun import analyse_modal
    freq = np.array([W_S, W_2]) / (2 * np.pi)
    s, fa, st, err = analyse_modal(table(), freq, RHO, 0.0, SETTINGS, (35.0, 130.0, 0.5))
    assert err is None, err
    return s, fa, st


def test_exact_crossing_speeds_from_the_closed_form():
    V = [W_S * B_REF / k for k in K_ZEROS]
    assert V == sorted(V) and V[0] > 35.0 and V[-1] < 130.0 and max(W_S, W_2) * B_REF / 35.0 < 2.0


def test_three_crossings_on_one_branch_onset_recovery_onset(run):
    s, fa, st = run
    by = {}
    for d in fa.pk_points:
        by.setdefault(int(d["branch"]), []).append(d)
    hump = [r for r, v in by.items() if len(v) >= 3]
    assert len(hump) == 1
    cr = sorted(by[hump[0]], key=lambda d: d["V"])
    assert [d["direction"] for d in cr] == ["onset", "recovery", "onset"]
    exact = [W_S * B_REF / k for k in K_ZEROS]
    for d, Ve in zip(cr, exact):
        assert abs(d["V"] - Ve) / Ve <= 1e-8, (d["V"], Ve)
        assert abs(d["k"] - K_ZEROS[exact.index(Ve)]) <= 1e-8


def test_g_sign_pattern_on_the_grid_matches_the_closed_form(run):
    s, fa, st = run
    V = np.asarray(fa.pk.V)
    col = [r for r in range(len(fa.pk.points)) if abs(fa.pk.points[r][0].p.imag - W_S) < 0.5 * W_S][0]
    g = fa.pk.array("g")[:, col]
    k_exact = W_S * B_REF / V                       # away from the zeros k* differs; the SIGN is sign(Q_I(k*))
    QI = C * (k_exact - K_ZEROS[0]) * (k_exact - K_ZEROS[1]) * (k_exact - K_ZEROS[2])
    far = np.min(np.abs(V[:, None] - np.array([W_S * B_REF / k for k in K_ZEROS])[None, :]), axis=1) > 1.0
    assert np.all(np.sign(g[far]) == np.sign(QI[far]))


def test_driver_reports_flutter_onset_not_a_validated_physical_result(run):
    s, fa, st = run
    assert st == "flutter_onset_found"
