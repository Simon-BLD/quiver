"""M9.1 regression: the AGARD 445.6 configuration in the generic case format reproduces the verified inputs exactly, the
case files are deterministic, the synthetic non-AGARD case validates without AGARD assumptions, and the "disguised AGARD"
invariants hold for what the EXISTING architecture supports (geometry under frame changes, unit systems, modal
permutation / sign as a basis change of the GAF eigenproblem). Full-solver invariance is NOT claimed: the flutter chain is
not driven by case files in M9.1."""
import copy
import hashlib
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from aerocase import canonical, modal, units  # noqa: E402
from aerocase.validate import validate, validate_file  # noqa: E402

from agard_flutter import flutter3d, pk_solver  # noqa: E402
from agard_flutter.aero3d.mesh import trapezoidal_wing  # noqa: E402
from agard_flutter.aero3d.planforms import agard_mesh  # noqa: E402
from agard_flutter.flight_conditions import load_test_conditions  # noqa: E402

CASES = ROOT / "cases" / "agard445_6"
SYN = ROOT / "cases" / "synthetic_cantilever" / "synthetic_cantilever.case.json"
PY = sys.executable


def load(m):
    return canonical.load_strict((CASES / f"agard445_6_{m}.case.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def reports():
    return {m: validate_file(CASES / f"agard445_6_{m}.case.json") for m in "RAB"}


# ------------------------------------------------------------------------------------------------ determinism
@pytest.mark.parametrize("tool", ["tools/m9_1/build_agard_cases.py", "tools/m9_1/build_synthetic_case.py"])
def test_case_files_equal_a_fresh_build(tool):
    r = subprocess.run([PY, str(ROOT / tool), "--check"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr


def test_case_files_are_canonical_lf_utf8():
    for f in list(CASES.glob("*.case.json")) + list(SYN.parent.glob("*.case.json")):
        b = f.read_bytes()
        assert b"\r" not in b and b.endswith(b"\n")
        c = canonical.load_strict(b.decode("utf-8"))
        assert canonical.file_text(c).encode("utf-8") == b
        assert c["integrity"]["canonical_sha256"] == canonical.case_checksum(c)


# ------------------------------------------------------------------------------------------- AGARD preservation
def test_agard_cases_valid(reports):
    for m, r in reports.items():
        assert r.status == "valid_supported", (m, r.diagnostics)
        assert not [d for d in r.diagnostics if d["level"] in ("error", "warning")]
        lv = {c["feature"]: c["level"] for c in r.capabilities}
        assert lv[f"modal format {load(m)['structure']['modal_dataset']['format']}"] == "agard_specific"


def test_agard_mesh_bitwise(reports):
    s = reports["R"].si["surfaces"][0]
    m = trapezoidal_wing(root_le=tuple(s["root_le_m"]), root_chord=s["root_chord_m"], tip_le=tuple(s["tip_le_m"]),
                         tip_chord=s["tip_chord_m"], n_chord=s["n_chord"], n_span=s["n_span"],
                         chord_spacing=s["chord_spacing"], span_spacing=s["span_spacing"])
    ref = agard_mesh(32, 64)
    assert np.array_equal(m.corners, ref.corners)


def test_agard_reference_values(reports):
    import json
    pf = json.loads((ROOT / "data/processed/aero/agard4456_planform.json").read_text(encoding="utf-8"))
    for m, r in reports.items():
        assert r.si["b_ref_m"] == pf["b_ref_m"] == 0.279349          # TN D-1616 b_s, not the FE root semichord
        assert r.si["b_ref_m"] != 0.278892
        c = load(m)
        tc = load_test_conditions((3, 2, 1))
        assert [s["mach"] for s in c["flight_conditions"]["states"]] == [t.mach for t in tc]
        assert [r.si["states"][s["id"]]["rho"] for s in c["flight_conditions"]["states"]] == [t.rho for t in tc]
        assert all(s["class"] == "EXP" and "speed_of_sound" not in s and "velocity" not in s for s in c["flight_conditions"]["states"])
        assert [s["scope"] for s in c["flight_conditions"]["states"]] == ["validation", "validation", "extended"]


def test_agard_k_grid_and_modes_match_frozen_gaf_tables(reports):
    for m in "AB":
        for M in ("0p499", "0p678"):
            g = np.load(ROOT / f"data/processed/gaf/m3b/agard_weakened3_gaf_case{m}_M{M}_32x64_quartic_ips_rot.npz", allow_pickle=True)
            assert g["k"].tolist() == load(m)["aerodynamics"]["reduced_frequencies"]["values"]
            assert g["mode_ids"].tolist() == load(m)["structure"]["modes"]["retained"]
            assert float(g["b_ref"]) == reports[m].si["b_ref_m"]


def test_agard_frequencies_and_datasets(reports):
    from agard_flutter.coupling.modal import load_weakened3
    from agard_flutter.structure.modal_export import load_fem_modalset
    sets = {"R": load_weakened3((1, 2, 3, 4, 5, 6)),
            "A": load_fem_modalset(ROOT / "fem/modal_output/M3_A0_S8R_r8.npz", (1, 2, 3, 4, 5, 6)),
            "B": load_fem_modalset(ROOT / "fem/modal_output/M3_B0_C3D20R_r4nz2.npz", (1, 2, 3, 4, 5, 6))}
    for m, ms in sets.items():
        assert reports[m].si["modes"]["freq_hz"] == list(map(float, ms.freq_hz))
        d = reports[m].si["modal_data"]
        assert np.array_equal(d.translation[:, 2, :6], ms.w)
        assert sorted(load(m)["structure"]["boundary_conditions"]["constrained_point_ids"]) == list(range(3, 10))


def test_agard_flutter_settings_match_frozen_chain():
    sys.path.insert(0, str(ROOT / "tools" / "m9_1"))
    import build_agard_cases as B
    S = B.m3b_settings()
    f = load("R")["flutter"]
    assert (f["pk"]["tol_abs_k"], f["pk"]["tol_rel_k"]) == tuple(S["tol"])
    assert f["k_method"]["n_k"] == S["n_k"] and f["k_method"]["k_min"] == 0.01
    assert f["tracking"]["v_start_margin"] == 1.15 and f["tracking"]["mac_min"] == 0.9
    sw = load("R")["flight_conditions"]["sweeps"][0]
    assert sw["velocity"]["step"]["value"] == S["dV"] and sw["velocity"]["end"]["value"] == S["V_end"]
    assert load("R")["structure"]["damping"]["g"] == S["g"] == 0.0
    import inspect
    assert inspect.signature(pk_solver.pk_solve).parameters["max_iter"].default == f["pk"]["max_iter"]
    assert inspect.signature(flutter3d.v_start).parameters["margin"].default == f["tracking"]["v_start_margin"]


def test_agard_inputs_checksums_are_current_files():
    for m in "RAB":
        for inp in load(m)["provenance"]["inputs"]:
            p = (CASES / inp["path"]).resolve()
            assert hashlib.sha256(p.read_bytes()).hexdigest() == inp["sha256"]
            assert ROOT.resolve() in p.parents


def test_agard_annotations_label_historical_vs_new():
    a = load("R")["annotations"]
    assert a["/aerodynamics/reference/semichord_b_ref"]["status"] == "historical"
    assert a["/frames"]["status"] == "new_schema_metadata"
    assert {v["status"] for v in a.values()} == {"historical", "new_schema_metadata"}


# ------------------------------------------------------------------------------------------- disguised AGARD
def _disguise(case):
    """Surface coordinates moved to a rotated, translated frame in INCHES; flight states in slug/ft^3."""
    c = copy.deepcopy(case)
    ang = math.radians(37.0)
    R = np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1]])
    o = np.array([0.31, -1.7, 0.05])                                    # [m] in the aerodynamic frame
    c["frames"].append({"id": "body", "parent": "wing", "origin": {"value": (o / 0.0254).tolist(), "unit": "in"},
                        "x_axis": R[:, 0].tolist(), "y_axis": R[:, 1].tolist()})
    s = c["aerodynamics"]["surfaces"][0]
    s["frame"] = "body"
    for k in ("root_le", "tip_le"):
        p = np.array(units.to_si(s[k], "length"))
        s[k] = {"value": (R.T @ (p - o) / 0.0254).tolist(), "unit": "in"}
    for k in ("root_chord", "tip_chord"):
        s[k] = units.from_si(units.to_si(s[k], "length"), "ft", "length")
    c["aerodynamics"]["reference"]["semichord_b_ref"] = units.from_si(0.279349, "in", "length")
    for st in c["flight_conditions"]["states"]:
        st["density"] = units.from_si(units.to_si(st["density"], "density"), "slug/ft^3", "density")
    return canonical.with_checksum(c)


def test_disguised_agard_geometry_and_units_invariant(reports):
    ref = reports["R"]
    r = validate(_disguise(load("R")), base_dir=CASES)
    assert r.status == "valid_supported", r.diagnostics
    a, b = ref.si["surfaces"][0], r.si["surfaces"][0]
    np.testing.assert_allclose(b["root_le_m"], a["root_le_m"], atol=1e-14)
    np.testing.assert_allclose(b["tip_le_m"], a["tip_le_m"], atol=1e-14)
    assert b["root_chord_m"] == pytest.approx(a["root_chord_m"], rel=1e-15)
    assert r.si["b_ref_m"] == pytest.approx(0.279349, rel=1e-15)
    for sid, s in ref.si["states"].items():
        assert r.si["states"][sid]["rho"] == pytest.approx(s["rho"], rel=1e-14)
    # mesh from the disguised case equals the historical mesh to round-off (rounding: 1e-15 m, not bitwise)
    m = trapezoidal_wing(root_le=tuple(b["root_le_m"]), root_chord=b["root_chord_m"], tip_le=tuple(b["tip_le_m"]),
                         tip_chord=b["tip_chord_m"], n_chord=32, n_span=64)
    np.testing.assert_allclose(m.corners, agard_mesh(32, 64).corners, atol=1e-14)


def test_disguised_frame_shift_detected_if_inconsistent():
    """Moving only the surface (not its coordinates) is not a disguise: the interface points no longer lie on it."""
    c = copy.deepcopy(load("R"))
    c["frames"].append({"id": "body", "parent": "wing", "origin": {"value": [0.5, 0.0, 0.0], "unit": "m"},
                        "x_axis": [1.0, 0.0, 0.0], "y_axis": [0.0, 1.0, 0.0]})
    c["aerodynamics"]["surfaces"][0]["frame"] = "body"
    r = validate(canonical.with_checksum(c), base_dir=CASES)
    assert "INTERFACE_OUTSIDE_SURFACE" in r.codes("warning")


def _qep_eigs(K, Q, qdyn):
    """Eigenvalues lambda^2 of (lambda^2 I + K - q Q) x = 0 at fixed k (unit modal mass): eig(q Q - K)."""
    return np.sort_complex(np.linalg.eigvals(qdyn * Q - K))


def test_disguised_modal_permutation_and_sign_is_a_basis_change():
    """Q' = T^T Q T, K' = T^T K T with T = permutation x diag(+-1): the GAF eigenproblem is unchanged (tracked M3b table,
    case A, M = 0.499, every k node). This is what the architecture supports today: a basis change of the modal set."""
    g = np.load(ROOT / "data/processed/gaf/m3b/agard_weakened3_gaf_caseA_M0p499_32x64_quartic_ips_rot.npz", allow_pickle=True)
    f = np.array(load("A")["structure"]["modes"]["frequencies"]["value"])
    K = np.diag((2 * np.pi * f) ** 2)
    perm, sign = [2, 0, 5, 1, 4, 3], np.array([1, -1, -1, 1, 1, -1.0])
    T = np.eye(6)[:, perm] * sign
    for i in range(len(g["k"])):
        Q = g["Q"][i]
        e0 = _qep_eigs(K, Q, 4000.0)
        e1 = _qep_eigs(T.T @ K @ T, T.T @ Q @ T, 4000.0)
        np.testing.assert_allclose(e1, e0, rtol=1e-10)


def test_retained_order_permutes_case_metadata_consistently():
    """Permuting 'retained' requires permuting the frequencies identically (validator check)."""
    c = copy.deepcopy(load("A"))
    c["structure"]["modes"]["retained"] = [2, 1, 3, 4, 5, 6]
    assert "MODAL_FREQUENCY_MISMATCH" in validate(canonical.with_checksum(c), base_dir=CASES).codes("error")
    f = c["structure"]["modes"]["frequencies"]["value"]
    f[0], f[1] = f[1], f[0]
    assert validate(canonical.with_checksum(c), base_dir=CASES).status == "valid_supported"


# --------------------------------------------------------------------------------------------- synthetic case
def test_synthetic_case_has_no_agard_assumption():
    c = canonical.load_strict(SYN.read_text(encoding="utf-8"))
    r = validate_file(SYN)
    assert r.status == "valid_unsupported" and not r.errors
    assert c["case"]["kind"] == "synthetic"
    assert c["structure"]["modes"]["sign_convention"]["rule"] == "as_provided"
    assert len(c["structure"]["modes"]["retained"]) == 4 and r.si["modal_data"].n_points == 45
    assert c["structure"]["modal_dataset"]["units"]["length"] == "in"
    assert all(s.get("class") == "ASM" for s in c["flight_conditions"]["states"])
    assert r.si["b_ref_m"] == pytest.approx(6 * 0.0254)
    text = SYN.read_text(encoding="utf-8").lower()
    for word in ("agard", "tn d-1616", "tm-100492", "0.279349", "flutter_speed_index"):
        assert word not in text
    # interface points on the surface after the 90-degree structural frame rotation
    assert r.si["interface_max_out_of_plane_m"] == 0.0
    p = r.si["interface_points_aero_m"]
    assert p[:, 0].min() == pytest.approx(3 * 0.0254) and p[:, 0].max() == pytest.approx(15 * 0.0254)
    assert p[:, 1].min() == pytest.approx(2 * 0.0254) and p[:, 1].max() == pytest.approx(42 * 0.0254)
