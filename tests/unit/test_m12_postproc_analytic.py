"""M12 (SR-006) analytic oracles for src/agard_flutter/postproc (docs/m12_preregistration.md section 5).

Every expected value here is computed independently of the implementation path: brute-force sampling, closed forms,
direct NumPy evaluation or an analytic eigenvalue family. Tolerances are the pre-registered ones.
"""
from __future__ import annotations

import numpy as np
import pytest

from agard_flutter.postproc import diagnostics as DG
from agard_flutter.postproc import fields as F
from agard_flutter.postproc import pressure as P
from agard_flutter.postproc import work as W

RNG = np.random.default_rng(20261218)


def _cvec(*shape):
    return RNG.standard_normal(shape) + 1j * RNG.standard_normal(shape)


# ------------------------------------------------------------------------------------------------ P2 fields
def test_O2_1_vector_peak_equals_brute_force_maximum_over_the_cycle():
    u = _cvec(500, 3)
    u[0] = [1 + 0j, 2 + 0j, -1 + 0j]                       # real (in-phase) motion: peak = |a|
    u[1] = [1, 1j, 0]                                      # circular motion: peak = rms = 1
    th = np.linspace(0, 2 * np.pi, 7200, endpoint=False)
    brute = np.max(np.linalg.norm(u.real[None] * np.cos(th)[:, None, None] - u.imag[None] * np.sin(th)[:, None, None], axis=-1), axis=0)
    pk = F.vector_peak(u)
    assert np.max(np.abs(pk - brute) / brute) <= 1e-6 and np.all(pk >= brute - 1e-12)
    assert pk[0] == pytest.approx(np.sqrt(6), rel=1e-15) and pk[1] == pytest.approx(1.0, rel=1e-15)
    rms = np.sqrt(np.mean(np.linalg.norm(u.real[None] * np.cos(th)[:, None, None] - u.imag[None] * np.sin(th)[:, None, None], axis=-1) ** 2, axis=0))
    assert np.allclose(F.vector_rms(u), rms, rtol=1e-12)


def test_O2_2_instantaneous_and_phase_against_direct_evaluation():
    z = _cvec(1000)
    for th in (0.0, np.pi / 2, np.pi, float(RNG.uniform(0, 2 * np.pi))):
        ref = np.real(z * np.exp(1j * th))
        assert np.max(np.abs(F.representation(z, "inst", th) - ref)) <= 1e-14 * np.abs(z).max()
    assert np.array_equal(F.representation(z, "re"), z.real) and np.array_equal(F.representation(z, "im"), z.imag)
    assert np.array_equal(F.representation(z, "abs"), np.abs(z))
    ph = F.representation(z, "phase_deg")
    ref = np.degrees(np.arctan2(z.imag, z.real))
    assert np.max(np.abs(ph - np.where(ref <= -180, ref + 360, ref))) <= 1e-12
    assert np.all((ph > -180) & (ph <= 180))
    assert F.phase_deg(np.array([-1 + 0j]))[0] == 180.0         # (-180, 180]: the negative real axis is +180
    # positive = lead: z = i (a quarter period ahead of cos) has +90 deg
    assert F.phase_deg(np.array([1j, 1]))[0] == pytest.approx(90.0)
    # masked phase where the amplitude vanishes
    zz = np.array([1.0, 1e-12, 0.0, 1e-8], complex)
    m = F.phase_deg(zz)
    assert np.isnan(m[1]) and np.isnan(m[2]) and np.isfinite(m[0]) and np.isfinite(m[3])
    with pytest.raises(ValueError):
        F.representation(z, "inst")
    with pytest.raises(ValueError):
        F.representation(z, "magnitude")


def test_assemble_and_N1():
    phi = RNG.standard_normal((40, 6))
    xi = _cvec(6)
    u = F.assemble(phi, xi)
    assert np.allclose(u, sum(phi[:, i] * xi[i] for i in range(6)), rtol=0, atol=1e-13)
    f = F.n1_factor(u)
    assert np.max(np.abs(F.assemble(phi, f * xi))) == pytest.approx(1.0, rel=1e-14)
    with pytest.raises(ValueError):
        F.n1_factor(np.zeros(3))
    with pytest.raises(ValueError):
        F.assemble(phi, xi[:5])


# ------------------------------------------------------------------------------------------------ P3 gates
def test_gates_G1_G2_G3():
    c = RNG.standard_normal((20, 4, 2))
    assert P.mesh_identity(c, c.copy())["ok"]
    c2 = c.copy(); c2[3, 1, 0] += 1e-9
    g1 = P.mesh_identity(c, c2)
    assert not g1["ok"] and "differ" in g1["reason"]
    assert not P.mesh_identity(c, c[:-1])["ok"]
    phi = RNG.standard_normal((363, 6))
    s = np.array([-1, 1, -1, 1, 1, -1])
    g2 = P.basis_sign_map(phi * s, phi)
    assert g2["ok"] and g2["signs"] == s.tolist() and max(g2["residual_rel"]) == 0.0
    bad = phi * s; bad[:, 2] = RNG.standard_normal(363)
    g2b = P.basis_sign_map(bad, phi)
    assert not g2b["ok"] and "[2]" in g2b["reason"]
    assert P.k_agreement(0.2 * (1 + 9e-6), 0.2)["ok"] and not P.k_agreement(0.2 * (1 + 2e-5), 0.2)["ok"]


def test_dcp_uses_the_sign_map():
    D = _cvec(30, 4)
    xi = _cvec(4)
    s = [1, -1, -1, 1]
    assert np.allclose(P.dcp(D, s, xi), sum(D[:, i] * s[i] * xi[i] for i in range(4)), atol=1e-13)


# ------------------------------------------------------------------------------------------------ P4 work
def test_O4_6_sign_convention_single_panel():
    """Force leading displacement by 90 deg feeds energy into the structure: Delta c_p = i c h with c > 0 -> W > 0."""
    q, A, c = 5000.0, 0.02, 0.7
    for h in (0.01 + 0j, 0.003 - 0.004j):
        Wp = W.panel_work(q, np.array([A]), np.array([h]), np.array([1j * c * h]))[0]
        assert Wp > 0 and Wp == pytest.approx(np.pi * q * A * c * abs(h) ** 2, rel=1e-15)
        # direct time integration of f dh over one cycle (independent path)
        t = np.linspace(0, 2 * np.pi, 200001)
        hh, ff = np.real(h * np.exp(1j * t)), np.real(q * A * 1j * c * h * np.exp(1j * t))
        assert np.trapezoid(ff * np.gradient(hh, t), t) == pytest.approx(Wp, rel=1e-6)
    # force in phase with displacement does no work
    assert W.panel_work(q, np.array([A]), np.array([0.01 + 0j]), np.array([2.0 + 0j]))[0] == 0.0


def test_O4_1_panel_sum_equals_generalised_work_and_modal_split():
    n_p, n = 300, 5
    Hm = RNG.standard_normal((n_p, n))
    D = _cvec(n_p, n)
    anz = RNG.uniform(1e-3, 3e-3, n_p)
    s = np.array([1, -1, 1, 1, -1])
    xi = _cvec(n)
    q = 7000.0
    Wp = W.panel_work(q, anz, Hm @ xi, P.dcp(D, s, xi))
    QD = W.table_gaf(Hm, anz, D, s)
    Wg = W.generalised_work(q, QD, xi)
    assert abs(Wp.sum() - Wg) <= 1e-12 * np.abs(Wp).sum()
    assert abs(W.modal_work(q, QD, xi).sum() - Wg) <= 1e-12 * np.abs(Wp).sum()


def test_O4_5_scaling_dimensions():
    n_p = 50
    anz, h, d = RNG.uniform(1e-3, 2e-3, n_p), _cvec(n_p), _cvec(n_p)
    q = 1234.5
    W0 = W.panel_work(q, anz, h, d)
    a, b, c = 3.0, 0.25, 7.0
    assert np.allclose(W.panel_work(q, anz, a * h, a * d), a * a * W0, rtol=1e-14, atol=0)   # xi -> a xi: quadratic
    assert np.allclose(W.panel_work(b * q, anz, h, d), b * W0, rtol=1e-14, atol=0)           # q -> b q: linear
    assert np.allclose(W.panel_work(q, c * anz, h, d), c * W0, rtol=1e-14, atol=0)           # A -> c A: linear
    Q, xi = _cvec(4, 4), _cvec(4)
    assert W.generalised_work(q, Q, a * xi) == pytest.approx(a * a * W.generalised_work(q, Q, xi), rel=1e-13)


def test_O4_4_pk_energy_identity_on_an_exact_pk_root():
    """Build Eq. 4.1 with a constant (k-independent) Q, solve the quadratic eigenproblem exactly, and check the identity
    at every oscillatory root, including g != 0 and B != 0 (independent path: companion-matrix eigenvalues)."""
    n, q = 4, 900.0
    K = np.diag([40.0, 300.0, 900.0, 2500.0])
    B = np.diag([0.3, 0.1, 0.5, 0.2])
    Q = _cvec(n, n) * 0.05
    checked = 0
    for target in range(n):
        omega = np.sqrt(K[target, target])
        for _ in range(200):                      # p-k: Q^I/omega uses the root's own omega (fixed point)
            C = B - (q / omega) * Q.imag
            Kt = K - q * Q.real
            Acomp = np.block([[np.zeros((n, n)), np.eye(n)], [-Kt, -C]])
            ev, vec = np.linalg.eig(Acomp)
            j = np.argmin(np.abs(ev - 1j * omega))
            p = ev[j]
            if abs(p.imag - omega) < 1e-13 * omega:
                break
            omega = p.imag
        xi = vec[:n, j]
        r = W.pk_energy_identity(p, xi, q, Q, B)
        assert abs(r["residual"]) <= 1e-10 * r["scale"]
        checked += 1
    assert checked == n
    with pytest.raises(ValueError):
        W.pk_energy_identity(-3.0 + 0j, np.ones(n), q, Q)


def test_gates_G4_G5():
    Q = _cvec(6, 6)
    assert W.gaf_consistency(Q * (1 + 1e-4), Q)["ok"] and not W.gaf_consistency(Q * 1.01, Q)["ok"]
    Qb = Q.copy(); Qb[5, :] = 99; Qb[:, 5] = 99
    assert W.gaf_consistency(Qb, Q, keep=range(5))["ok"]
    assert W.energy_balance(np.array([1.0, -1.0, 0.5, -0.5]))["ok"]
    g5 = W.energy_balance(np.array([1.0, -0.5]))
    assert not g5["ok"] and g5["ratio"] == pytest.approx(1 / 3)


# ------------------------------------------------------------------------------------------------ P5 diagnostics
def test_O5_1_exceptional_point_versus_frequency_proximity():
    """[[a, lam], [-lam, b]] has eigenvalues (a+b)/2 +- sqrt(((b-a)/2)^2 - lam^2): an exceptional point (eigenvalues AND
    eigenvectors coalesce) at lam = (b-a)/2. A symmetric pair [[a, e], [e, b]] with b -> a has close eigenvalues but
    orthogonal eigenvectors (MAC = 0): frequency proximity, never coalescence."""
    a, b = 100.0, 103.0
    lam_ep = (b - a) / 2
    lams = lam_ep * np.array([0.0, 0.5, 0.9, 0.999999, 1.0])
    pa, pb, xa, xb = [], [], [], []
    for lam in lams:
        M = np.array([[a, lam], [-lam, b]])
        mu, V = np.linalg.eig(M)
        o = np.argsort(mu.real)
        disc = np.sqrt(complex(((b - a) / 2) ** 2 - lam ** 2))
        exact = np.array([(a + b) / 2 - disc, (a + b) / 2 + disc])
        assert np.allclose(np.sort_complex(mu), np.sort_complex(exact), atol=1e-6)
        pa.append(1j * mu[o[0]]); pb.append(1j * mu[o[1]])            # treat mu as omega: p = i omega
        xa.append(V[:, o[0]]); xb.append(V[:, o[1]])
    m = DG.pair_metrics(np.array(pa), np.array(pb), np.array(xa), np.array(xb))
    lab = DG.pair_labels(m["df"], m["delta"], m["mac"])
    exact_delta = np.abs(2 * np.sqrt(((b - a) / 2) ** 2 - lams ** 2 + 0j)) / ((a + b) / 2)
    assert np.allclose(m["delta"], exact_delta, atol=2e-6)
    assert lab["eigenvalue_coalescence"][-1] and lab["eigenvalue_coalescence"][-2] and not lab["eigenvalue_coalescence"][0]
    assert m["mac"][-1] == pytest.approx(1.0, abs=1e-6) and m["mac"][0] == pytest.approx(0.0, abs=1e-12)
    # symmetric near-degenerate pair: close frequencies, orthogonal modes
    S = np.array([[a, 0.2], [0.2, a + 0.5]])
    mu, V = np.linalg.eigh(S)
    m2 = DG.pair_metrics(np.array([1j * mu[0]]), np.array([1j * mu[1]]), V[:, [0]].T, V[:, [1]].T)
    lab2 = DG.pair_labels(m2["df"], m2["delta"], m2["mac"])
    assert lab2["frequency_proximity"][0] and not lab2["eigenvalue_coalescence"][0] and not lab2["mode_similarity"][0]
    assert m2["mac"][0] <= 1e-10


def test_O5_2_root_locus_and_participation():
    p = _cvec(3, 7)
    osc = RNG.uniform(size=(3, 7)) > 0.3
    valid = RNG.uniform(size=(3, 7)) > 0.2
    rl = DG.root_locus(p, osc, valid)
    m = osc & valid
    assert np.array_equal(rl["osc_re"][m], p.real[m]) and np.array_equal(rl["osc_im"][m], p.imag[m])
    assert np.all(np.isnan(rl["osc_re"][~m]))
    r = ~osc & valid
    assert np.array_equal(rl["real_re"][r], p.real[r]) and np.all(rl["real_im"][r] == 0)
    assert np.all(np.isnan(rl["real_re"][~r]))
    x = _cvec(3, 7, 6)
    pt = DG.participation(x)
    assert np.max(np.abs(pt.sum(-1) - 1)) <= 1e-15 * 8
    assert np.all(np.isnan(DG.participation(np.zeros((2, 3)))))
