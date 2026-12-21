"""M17 exact oracles for the SR-010 density continuation (docs/m17/preregistration.md Amendment A-10). Category: SV.

A tabulated GAF Q(k) = a - i c k (cubic interpolation is exact for a linear Q) gives, in the p-k formulation of
pk_solver (aerodynamic damping (q b / V) Im Q / k), for one DOF of unit modal mass and circular frequency w:

    p^2 + beta p + (w^2 - q a) = 0,   beta = rho V b c / 2,   q = rho V^2 / 2          (independent of k)

  (a) a = 0: the root pair becomes real exactly at rho* = 4 w / (V b c);
  (b) two uncoupled DOFs: two losses in different coarse steps, or one simultaneous loss for equal rho*;
  (c) a > 0: real at rho_L, root of (rho V b c / 2)^2 = 4 (w^2 - rho V^2 a / 2); statically divergent beyond
      rho_d = 2 w^2 / (a V^2) > rho_L.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from aerocase import outcome as O  # noqa: E402
from aerocase.flutterrun import analyse_modal, assess_instability, modal_system  # noqa: E402

from agard_flutter.coupling.gaf import GAFTable  # noqa: E402
from agard_flutter.coupling.gaf_interp import GAFInterpolator  # noqa: E402
from agard_flutter.flutter3d import density_continuation  # noqa: E402

B = 0.5          # b_ref [m]
V0 = 50.0        # [m/s]
KN = np.linspace(0.0, 2.0, 21)
TOL = {"tol_abs": 1e-12, "tol_rel": 1e-11}
S = {"interpolation": "cubic", "low_k": "none", "v_start_margin": 1.15, "k_min": 0.01, "n_k": 400, **TOL}


def table(a, c):
    a, c = np.atleast_1d(a).astype(float), np.atleast_1d(c).astype(float)
    n = len(c)
    Q = np.zeros((len(KN), n, n), complex)
    for i in range(n):
        Q[:, i, i] = a[i] - 1j * c[i] * KN
    return GAFTable(mach=0.5, k=KN, Q=Q, b_ref=B, mode_ids=tuple(range(1, n + 1)), meta={"units": "Q [m]"})


def system(freq_hz, a, c, rho):
    tab = table(a, c)
    Qk = GAFInterpolator(tab, "cubic", "none", tuple(tab.mode_ids))
    return tab, modal_system(freq_hz, Qk, rho)


def rho_star(f_hz, c):
    return 4 * 2 * np.pi * f_hz / (V0 * B * c)


def loss_events(diag):
    return [e for e in diag.get("events", []) if e["kind"] == "ROOT_LEFT_OSCILLATORY_DOMAIN"]


def test_a_one_dof_exact_loss_density():
    f, c = 5.0, 1.0
    rs = rho_star(f, c)
    rho = 1.7 * rs                                                         # rho*/rho = 0.588 (not a coarse node)
    _, s = system([f], 0.0, c, rho)
    refs, d = density_continuation(s, V0, **TOL)
    (ev,) = loss_events(d)
    lo, hi = ev["frac_interval"]
    assert ev["certified"] and ev["root"] == 0 and lo * rho < rs <= hi * rho
    assert hi - lo <= (1 / 20) / 2**10 * (1 + 1e-12)                       # the frozen bisection depth localises it
    assert d["unresolved"] == [] and d["endpoint_certified"] is True
    assert d["endpoint_census"]["census"]["n_census"] == 0 and d["endpoint_census"]["census"]["static_unstable"] == 0
    p = complex(refs[0][2])
    assert abs(p.imag) <= 1e-9 * abs(p)                                    # real at rho (exact: both roots real)
    beta, w = rho * V0 * B * c / 2, 2 * np.pi * f
    exact = np.roots([1.0, beta, w * w])
    assert np.min(np.abs(exact - p.real)) <= 1e-8 * abs(p)


def test_b_two_dofs_two_losses_in_different_steps():
    f, c = [5.0, 8.0], [1.0, 1.0]
    rs = [rho_star(f[0], c[0]), rho_star(f[1], c[1])]
    rho = 1.23 * max(rs)                                                   # rho*/rho = 0.508, 0.813 (not coarse nodes)
    _, s = system(f, [0.0, 0.0], c, rho)
    _, d = density_continuation(s, V0, **TOL)
    ev = sorted(loss_events(d), key=lambda e: e["root"])
    assert [e["root"] for e in ev] == [0, 1] and all(e["certified"] for e in ev)
    assert ev[0]["coarse_interval"] != ev[1]["coarse_interval"]
    for e, r in zip(ev, rs):
        assert e["frac_interval"][0] * rho < r <= e["frac_interval"][1] * rho
    assert d["unresolved"] == [] and d["endpoint_certified"] is True


def test_b_two_dofs_simultaneous_loss():
    f = [5.0, 8.0]
    c = [1.0, 8.0 / 5.0]                                                   # equal rho*
    rs = rho_star(f[0], c[0])
    assert np.isclose(rs, rho_star(f[1], c[1]), rtol=1e-14)
    rho = 1.6 * rs
    _, s = system(f, [0.0, 0.0], c, rho)
    _, d = density_continuation(s, V0, **TOL)
    ev = loss_events(d)
    assert sorted(e["root"] for e in ev) == [0, 1] and all(e["certified"] for e in ev)
    assert ev[0]["coarse_interval"] == ev[1]["coarse_interval"]
    assert ev[0]["census_start"]["n_census"] - ev[0]["census_end"]["n_census"] == 2
    assert d["unresolved"] == [] and d["endpoint_certified"] is True


def test_c_loss_then_static_divergence_unstable_at_sweep_start():
    f, c = 5.0, 1.0
    w = 2 * np.pi * f
    rho_d = 7.0
    a = 2 * w * w / (rho_d * V0**2)
    # rho_L: (V b c / 2)^2 rho^2 + 2 V^2 a rho - 4 w^2 = 0
    rho_L = max(np.roots([(V0 * B * c / 2) ** 2, 2 * V0**2 * a, -4 * w * w]).real)
    assert rho_L < rho_d
    rho = 8.0
    tab, s = system([f], a, c, rho)
    _, d = density_continuation(s, V0, **TOL)
    (ev,) = loss_events(d)
    assert ev["certified"] and ev["frac_interval"][0] * rho < rho_L <= ev["frac_interval"][1] * rho
    end = d["endpoint_census"]["census"]
    assert d["endpoint_certified"] is True and end["static_unstable"] == 1
    s2, fa, st, err = analyse_modal(tab, [f], rho, 0.0, S, (V0, V0 + 4.0, 1.0))
    assert err is None and fa.continuation["unresolved"] == []
    a_ = assess_instability(fa, st, (V0, V0 + 4.0))
    oc = O.derive(st, a_, [V0, V0 + 4.0])
    assert a_["classification"] == "divergence" and a_["n_unresolved"] == 0
    assert oc["outcome"] == "unstable_at_sweep_start" and oc["conclusive"] and oc["kind"] == "divergence"


def test_c_unresolved_start_evidence_is_not_bypassed_by_a_threshold_below_the_sweep():
    """Codex review B F6: with the exact divergence below the sweep, unresolved evidence AT V0 keeps the result
    inconclusive (the threshold is kept as the first instability, a partial finding)."""
    f, c = 5.0, 1.0
    w = 2 * np.pi * f
    a = 2 * w * w / (7.0 * V0**2)
    tab, _ = system([f], a, c, 8.0)
    s2, fa, st, err = analyse_modal(tab, [f], 8.0, 0.0, S, (V0, V0 + 4.0, 1.0))
    fa.continuation["unresolved"] = [0.5]                 # injected: an unresolved continuation leaf at V_start
    a_ = assess_instability(fa, st, (V0, V0 + 4.0))
    oc = O.derive(st, a_, [V0, V0 + 4.0])
    assert a_["classification"] == "inconclusive" and not oc["conclusive"]
    assert a_["first_instability"]["kind"] == "divergence" and a_["first_instability"]["V_m_s"] < V0
