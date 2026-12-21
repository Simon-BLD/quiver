"""M17 logic tests of the SR-010 density continuation with a deterministic fake solver and census (Amendment A-10).

No physics: pk_solve, the label-free census (pk_continuation.consistent_set) and the eigen-solve of the tracked-radius
check are replaced by scripts of the density fraction f = rho / rho_sweep. The real certified matching
(pk_continuation.match) is used. Category SV (logic paths).
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import agard_flutter.pk_continuation as PC  # noqa: E402
import agard_flutter.pk_solver as PS  # noqa: E402
from agard_flutter.flutter3d import density_continuation  # noqa: E402
from agard_flutter.pk_solver import PKPoint  # noqa: E402

sys.path.insert(0, str(ROOT / "tests" / "unit"))
import test_m17_continuation_oracles as OR  # noqa: E402

RHO = 1.0
V0 = 50.0
W = (2 * np.pi * 5.0, 2 * np.pi * 8.0)
FROZEN_KEYS = {"steps", "bisections", "min_mac", "unresolved"}


def p_osc(r, f):
    return complex(-1.0 - f, W[r] * (1.0 - 0.1 * f))


class Script:
    """Per-root behaviour as a function of f: 'osc', 'lost', 'fail' (not converged), or 'dup' (selects root 0's p)."""

    def __init__(self, beh, census_complete=lambda f: True, births=lambda f: [], shift=0.0, rejected_im=None):
        self.beh, self.census_complete, self.births = beh, census_complete, births
        self.shift = shift                  # census AND eigen-solve values displaced from the tracked ones (review B F2)
        self.rejected_im = rejected_im      # 'lost' returned as '...: real root (rejected)' with this Im before projection

    def osc_set(self, f):
        return [p_osc(r, f) for r in range(2) if self.beh(r, f) in ("osc", "fail")] + list(self.births(f))


@pytest.fixture
def fake(monkeypatch):
    _, sys_ = OR.system([5.0, 8.0], [0.0, 0.0], [1.0, 1.0], RHO)
    state = {}

    def pk_solve(s, V, k0, x_ref, p_ref, **kw):
        f = s.rho / RHO
        r = int(np.argmax(np.abs(x_ref)))
        b = state["script"].beh(r, f)
        x = np.asarray(x_ref, complex)
        if b == "lost":
            im = state["script"].rejected_im
            if im is not None:
                return PKPoint(V, complex(-5.0 - r, 0.0), 0.0, x, False, 1, "brent: real root (rejected)", 0.0, False, 1.0,
                               imag_before_projection=im * abs(-5.0 - r))
            return PKPoint(V, complex(-5.0 - r, 0.0), 0.0, x, False, 1, "non-oscillatory", 0.0, False, 1.0)
        p = p_osc(0 if b == "dup" else r, f)
        return PKPoint(V, p, p.imag * s.b_ref / V, x, b != "fail", 1, "failed" if b == "fail" else "fixed-point", 0.0,
                       True, 1.0)

    def consistent_set(s, V, k_max, prm=None, budget=None):
        f = s.rho / RHO
        P = [p + state["script"].shift for p in state["script"].osc_set(f)]
        roots = [SimpleNamespace(p=p, delta=1e-6) for p in P]
        return SimpleNamespace(complete=bool(state["script"].census_complete(f)), roots=roots, p=np.array(P, complex),
                               static_unstable=0, n_real_unstable=0)

    def pk_eigensystem(s, V, k):
        sc = state["script"]
        return np.array([p + sc.shift for p in sc.osc_set(s.rho / RHO)] + [-5.0, -6.0], complex), None, None

    monkeypatch.setattr(PS, "pk_solve", pk_solve)
    monkeypatch.setattr(PS, "pk_eigensystem", pk_eigensystem)
    monkeypatch.setattr(PC, "consistent_set", consistent_set)

    def run(script, system=None):
        state["script"] = script
        return density_continuation(system or sys_, V0)

    run.system = sys_
    return run


def lost_after(fl):
    return lambda r, f: "lost" if (r == 1 and f > fl) else "osc"


def test_no_loss_takes_frozen_path(fake):
    _, d = fake(Script(lambda r, f: "osc"))
    assert set(d) == FROZEN_KEYS and d["unresolved"] == [] and d["bisections"] == 0 and d["steps"] == 20


def test_loss_only_is_certified_and_ended(fake):
    refs, d = fake(Script(lost_after(0.53)))
    (ev,) = d["events"]
    assert ev["certified"] and ev["root"] == 1 and ev["frac_interval"][0] <= 0.53 < ev["frac_interval"][1]
    assert d["unresolved"] == [] and d["endpoint_certified"] is True
    assert d["bisections"] == 10                        # localisation of the loss only: no bisection after it


def test_loss_together_with_another_failure_is_unresolved(fake):
    beh = lambda r, f: ("lost" if f > 0.53 else "osc") if r == 1 else ("fail" if 0.53 < f <= 0.5301 else "osc")
    _, d = fake(Script(beh))
    assert not [e for e in d.get("events", []) if e["kind"] == "ROOT_LEFT_OSCILLATORY_DOMAIN"]
    assert len(d["unresolved"]) >= 1 and 0.53 < d["unresolved"][0] <= 0.5301
    assert d["bisections"] <= 2 * 10 + 1                # the set-aside root never triggers a bisection again


def test_reentry_is_recorded_unresolved(fake):
    beh = lambda r, f: "lost" if (r == 1 and 0.53 < f <= 0.8) else "osc"
    _, d = fake(Script(beh))
    kinds = [e["kind"] for e in d["events"]]
    assert "ROOT_REENTERED" in kinds and any(u > 0.8 for u in d["unresolved"])


def test_incomplete_census_refuses_certification(fake):
    _, d = fake(Script(lost_after(0.53), census_complete=lambda f: f < 0.5))
    (ev,) = d["events"]
    assert not ev["certified"] and "certification failed" in ev["note"]
    assert d["unresolved"] and d["endpoint_certified"] is False and d["unresolved"][-1] == 1.0


def test_loss_and_birth_in_one_step_is_not_certified(fake):
    births = lambda f: [complex(-0.5, 400.0)] if f > 0.531 else []
    _, d = fake(Script(lost_after(0.53), births=births))
    (ev,) = d["events"]
    assert not ev["certified"] and d["unresolved"]


def test_two_roots_selecting_one_eigenvalue_is_never_a_loss(fake):
    beh = lambda r, f: "dup" if (r == 1 and 0.53 < f <= 0.56) else "osc"     # contains the coarse node 0.55
    _, d = fake(Script(beh))
    assert set(d) == FROZEN_KEYS and d["unresolved"] and 0.53 < d["unresolved"][0] <= 0.5301   # frozen path, unresolved


def test_no_k_range_no_census(fake):
    sys_ = replace(fake.system, Q=SimpleNamespace(mode_ids=fake.system.Q.mode_ids))
    _, d = fake(Script(lost_after(0.53)), system=sys_)
    (ev,) = d["events"]
    assert not ev["certified"] and ev["note"] == "no tabulated k range: no census"
    assert d["endpoint_census"] is None and d["endpoint_certified"] is False and d["unresolved"]


# ------------------------------------------------------------------------------------------------ Codex review B
def test_return_while_pending_is_never_certified(fake):
    """F1: root 1 is lost at 0.531 (pending), oscillatory again in (0.54, 0.545] and lost again after it; root 0 fails in
    (0.54, 0.55], which forces new evaluations inside the return window while the loss is pending. The return is seen:
    ROOT_REENTERED, unresolved, the pending loss is not certified. (A return BETWEEN two evaluated densities is not
    observable by any sampled method: stated limitation.)"""
    def beh(r, f):
        if r == 1:
            return "osc" if (f <= 0.531 or 0.54 < f <= 0.545) else "lost"
        return "fail" if 0.54 < f <= 0.55 else "osc"
    _, d = fake(Script(beh))
    kinds = [e["kind"] for e in d["events"]]
    assert "ROOT_REENTERED" in kinds
    assert not any(e["kind"] == "ROOT_LEFT_OSCILLATORY_DOMAIN" and e["certified"] for e in d["events"])
    assert any(0.54 < u <= 0.545 for u in d["unresolved"])


@pytest.mark.parametrize("shift,certified", [(1e-3, False), (5.0, False), (1e-14, True)])
def test_displaced_tracked_set_is_rejected_by_the_radius_cap(fake, shift, certified):
    """F2: census and eigen-solve displaced by D from the tracked values give delta_t = D and |dp| / 2 (delta + delta_t)
    < 1 for ANY D; the independent cap must reject a D that is not a solver-tolerance effect."""
    _, d = fake(Script(lost_after(0.53), shift=shift))
    (ev,) = [e for e in d["events"] if e["kind"] == "ROOT_LEFT_OSCILLATORY_DOMAIN"]
    assert ev["certified"] is certified
    if not certified:
        assert ev["census_start"]["census"]["tracked_radius_within_cap"] is False and d["unresolved"]


@pytest.mark.parametrize("im_rel,eligible", [(0.5e-9, True), (2e-9, False)])
def test_rejected_real_root_uses_imag_before_projection(fake, im_rel, eligible):
    """F3: the '...: real root (rejected)' return is projected (Im 0); eligibility uses Im before the projection."""
    _, d = fake(Script(lost_after(0.53), rejected_im=im_rel))
    ev = [e for e in d.get("events", []) if e["kind"] == "ROOT_LEFT_OSCILLATORY_DOMAIN"]
    if eligible:
        assert len(ev) == 1 and ev[0]["certified"] and d["unresolved"] == []
    else:
        assert ev == [] and d["unresolved"]                        # a real-axis return that is NOT a loss: unresolved


def test_other_unresolved_leaf_in_the_coarse_step_blocks_attribution(fake):
    """F7: a loss leaf plus another unresolved leaf in the same coarse step: the event is not certified."""
    beh = lambda r, f: ("lost" if f > 0.53 else "osc") if r == 1 else ("fail" if 0.545 < f <= 0.55 else "osc")
    _, d = fake(Script(beh))
    (ev,) = [e for e in d["events"] if e["kind"] == "ROOT_LEFT_OSCILLATORY_DOMAIN"]
    assert not ev["certified"] and "attribution not certified" in ev["note"]
