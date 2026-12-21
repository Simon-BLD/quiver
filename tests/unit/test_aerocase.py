"""M9.1 unit tests of tools/aerocase: units, frames, schema interpreter, canonical form, validator diagnostics, modal
reader / SI conversion, OI-51 display classification. Cases are built in memory from the synthetic case file."""
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from aerocase import canonical, frames, modal, postprocessing, units  # noqa: E402
from aerocase.schema import SchemaError, Validator, load_schema  # noqa: E402
from aerocase.validate import resolve_state, validate, validate_file  # noqa: E402

SYN = ROOT / "cases" / "synthetic_cantilever" / "synthetic_cantilever.case.json"


@pytest.fixture()
def syn():
    return canonical.load_strict(SYN.read_text(encoding="utf-8"))


def run(case, files=True):
    return validate(canonical.with_checksum(case), base_dir=SYN.parent, check_files=files)


# ------------------------------------------------------------------------------------------------------------ units
def test_unit_factors_from_project_constants():
    from agard_flutter.units import FT, IN, LBF, SLUG
    assert units.to_si({"value": 1.0, "unit": "in"}, "length") == IN
    assert units.to_si({"value": 1.0, "unit": "slug/ft^3"}, "density") == pytest.approx(SLUG / FT**3, rel=1e-15)
    assert units.to_si({"value": 1.0, "unit": "lbf*s^2/in"}, "mass") == pytest.approx(175.1268, rel=1e-6)
    assert units.to_si({"value": 2 * math.pi, "unit": "rad/s"}, "frequency") == pytest.approx(1.0, rel=1e-15)
    assert units.to_si({"value": 518.67, "unit": "degR"}, "temperature") == pytest.approx(288.15, rel=1e-12)
    assert units.to_si({"value": 1716.49, "unit": "ft*lbf/(slug*degR)"}, "gas_constant") == pytest.approx(287.05, rel=2e-4)
    assert LBF > 0


def test_unit_round_trip_and_kind_errors():
    for u in units.units_of("velocity"):
        q = units.from_si(123.456, u, "velocity")
        assert units.to_si(q, "velocity") == pytest.approx(123.456, rel=1e-14)
    with pytest.raises(units.UnitError, match="length unit, expected mass"):
        units.to_si({"value": 1.0, "unit": "m"}, "mass")
    with pytest.raises(units.UnitError, match="unknown unit"):
        units.factor("furlong")
    with pytest.raises(units.UnitError, match="quantity object"):
        units.to_si(3.0, "length")
    with pytest.raises(units.UnitError, match="finite"):
        units.to_si({"value": float("nan"), "unit": "m"}, "length")


def test_modal_scale_matches_frozen_tm100492_conversion():
    """formulation §1.2: phi_SI = phi_TM / sqrt(175.1268), theta_SI = theta_TM / (0.0254 sqrt(175.1268)); checked against
    the frozen v1.0 dataset (original units vs SI files)."""
    import csv
    d = ROOT / "data/processed/modal_reference_v1.0"
    rd = lambda f: list(csv.DictReader(ln for ln in (d / f).read_text(encoding="utf-8").splitlines() if not ln.startswith("#")))  # noqa: E731
    o, s = rd("tm100492_weakened3_modes_original_units.csv"), rd("tm100492_weakened3_modes_SI_unit_modal_mass.csv")
    f = units.modal_scale_to_si("in", "lbf*s^2/in", 1.0)
    for col, fac in (("w", f["translation"]), ("u", f["translation"]), ("theta_x", f["rotation"]), ("theta_y", f["rotation"])):
        a = np.array([float(r[f"m3_{col}"]) for r in o]) * fac
        b = np.array([float(r[f"m3_{col}"]) for r in s])
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-12 * np.abs(b).max())
    g = units.modal_scale_to_si("in", "lbf*s^2/in", 4.0)          # modal mass 4 -> factor halves
    assert g["translation"] == pytest.approx(f["translation"] / 2)


# ----------------------------------------------------------------------------------------------------------- frames
def test_frame_composition_and_tensor_transform():
    c, s = math.cos(0.3), math.sin(0.3)
    fr = frames.Frames([{"id": "a", "x_axis": [c, s, 0], "y_axis": [-s, c, 0], "origin_m": [1, 2, 3]},
                        {"id": "b", "parent": "a", "x_axis": [0, 1, 0], "y_axis": [-1, 0, 0], "origin_m": [0.5, 0, 0]}])
    p = np.array([[0.1, 0.2, 0.3], [1.0, -2.0, 0.5]])
    q = fr.points(fr.points(p, "b", "global"), "global", "b")
    np.testing.assert_allclose(q, p, atol=1e-14)
    R, _ = fr.between("b", "a")
    np.testing.assert_allclose(R, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-15)
    assert np.linalg.det(fr.to_global("b")[0]) == pytest.approx(1.0)
    T = np.diag([1.0, 2.0, 3.0])
    Tg = fr.tensors(T, "b", "global")
    assert np.trace(Tg) == pytest.approx(6.0) and np.allclose(Tg, Tg.T)
    v = np.array([1.0, 0.0, 0.0])                          # x_b = y_a
    np.testing.assert_allclose(fr.vectors(v, "b", "a"), [0, 1, 0], atol=1e-15)


def test_frame_errors():
    with pytest.raises(frames.FrameError, match="orthogonal"):
        frames.rotation_from_axes([1, 0, 0], [0.1, 0.99498743710662, 0])
    with pytest.raises(frames.FrameError, match="unit"):
        frames.rotation_from_axes([2, 0, 0], [0, 1, 0])
    with pytest.raises(frames.FrameError, match="cyclic"):
        frames.Frames([{"id": "a", "parent": "b", "x_axis": [1, 0, 0], "y_axis": [0, 1, 0], "origin_m": [0, 0, 0]},
                       {"id": "b", "parent": "a", "x_axis": [1, 0, 0], "y_axis": [0, 1, 0], "origin_m": [0, 0, 0]}])
    with pytest.raises(frames.FrameError, match="reserved"):
        frames.Frames([{"id": "global", "x_axis": [1, 0, 0], "y_axis": [0, 1, 0], "origin_m": [0, 0, 0]}])


def test_slopes_rotation_vector_consistency():
    """w = a x + b y: theta = (b, -a, 0); a small rotation u = theta x r gives u_z = theta_x y - theta_y x = w."""
    a, b = 0.3, -0.7
    th = frames.slopes_to_rotation(a, b)
    r = np.array([0.4, 1.3, 0.0])
    assert np.cross(th, r)[2] == pytest.approx(a * r[0] + b * r[1])
    assert frames.rotation_to_slopes(th) == pytest.approx((a, b))
    # rotating the frame by 90 deg about z: rotate the VECTOR, then re-derive slopes in the new frame
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])     # new-frame components -> old: x_new = y_old
    th_new = R.T @ th
    dx_new, dy_new = frames.rotation_to_slopes(th_new)
    assert (dx_new, dy_new) == pytest.approx((b, -a))       # dw/dx_new = dw/dy_old, dw/dy_new = -dw/dx_old


# ----------------------------------------------------------------------------------------------------------- schema
def test_schema_uses_only_supported_keywords():
    Validator(load_schema("aeroelastic-case/1.0"))
    with pytest.raises(SchemaError, match="unsupported"):
        Validator({"type": "object", "patternProperties": {}})


def test_unsupported_version_and_missing_fields(syn):
    syn["schema_version"] = "aeroelastic-case/2.0"
    r = validate(syn)
    assert r.codes() == ["UNSUPPORTED_SCHEMA_VERSION"] and r.status == "invalid"
    c = copy.deepcopy(syn)
    c["schema_version"] = "aeroelastic-case/1.0"
    del c["structure"]["damping"]
    del c["flutter"]
    r = run(c)
    paths = {d["path"] for d in r.errors if d["code"] == "MISSING_FIELD"}
    assert {"/structure/damping", "/flutter"} <= paths


@pytest.mark.parametrize("mutate,code,path", [
    (lambda c: c["aerodynamics"]["reference"]["semichord_b_ref"].update(unit="kg"), "INVALID_UNIT", "/aerodynamics/reference/semichord_b_ref/unit"),
    (lambda c: c["aerodynamics"]["reference"].update(semichord_b_ref=0.15), "SCHEMA_TYPE", "/aerodynamics/reference/semichord_b_ref"),
    (lambda c: c["coupling"].update(metod="ips"), "UNKNOWN_FIELD", "/coupling/metod"),
    (lambda c: c["aerodynamics"]["formulation"].update(kernel="cubic"), "SCHEMA_ENUM", "/aerodynamics/formulation/kernel"),
    (lambda c: c["structure"]["modes"].update(retained=[1.5]), "SCHEMA_TYPE", "/structure/modes/retained/0"),
    (lambda c: c["case"].update(id="9bad id"), "SCHEMA_PATTERN", "/case/id"),
    (lambda c: c["flight_conditions"]["sweeps"][1]["velocity"].update(start="automatic"), "SCHEMA_ONEOF", "/flight_conditions/sweeps/1/velocity/start"),
])
def test_schema_errors_name_field_and_hint(syn, mutate, code, path):
    mutate(syn)
    r = run(syn)
    hit = [d for d in r.errors if d["code"] == code and d["path"] == path]
    assert hit, r.diagnostics
    assert r.status == "invalid"
    if code in ("INVALID_UNIT", "UNKNOWN_FIELD", "SCHEMA_TYPE"):
        assert hit[0]["hint"]


def test_unknown_field_suggests_close_match(syn):
    syn["coupling"]["metod"] = "ips"
    d = next(d for d in run(syn).errors if d["code"] == "UNKNOWN_FIELD")
    assert "'method'" in d["hint"]


# ---------------------------------------------------------------------------------------------------- canonical form
def test_canonical_checksum_deterministic_and_format_independent(syn):
    h = canonical.case_checksum(syn)
    reordered = json.loads(json.dumps(syn, sort_keys=True), object_pairs_hook=lambda kv: dict(reversed(kv)))
    assert canonical.case_checksum(reordered) == h
    assert canonical.case_checksum(json.loads(json.dumps(syn, indent=4))) == h
    syn["aerodynamics"]["mach_numbers"][0] = 0.30000000000000004
    assert canonical.case_checksum(syn) != h
    assert canonical.file_text(canonical.with_checksum(syn)) == canonical.file_text(canonical.with_checksum(copy.deepcopy(syn)))


def test_checksum_mismatch_and_strict_json(syn, tmp_path):
    syn["flutter"]["pk"]["max_iter"] = 7                  # edited after the checksum was set
    r = validate(syn, base_dir=SYN.parent)
    assert "CASE_CHECKSUM_MISMATCH" in r.codes("error")
    with pytest.raises(ValueError, match="duplicate key"):
        canonical.load_strict('{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match="non-finite"):
        canonical.load_strict('{"a": NaN}')
    f = tmp_path / "dup.case.json"
    f.write_text('{"schema_version": "aeroelastic-case/1.0", "schema_version": "x"}', encoding="utf-8")
    assert validate_file(f).codes() == ["JSON_PARSE"]


# ---------------------------------------------------------------------------------------------- integrity / paths
def test_paths_and_input_checksums(syn, tmp_path):
    c = copy.deepcopy(syn)
    c["provenance"]["inputs"][0]["path"] = "C:/data/modes.npz"
    assert "PATH_ABSOLUTE" in run(c).codes("error")
    c["provenance"]["inputs"][0]["path"] = "sub\\modes.npz"
    assert "PATH_STYLE" in run(c).codes("error")
    c["provenance"]["inputs"][0]["path"] = "missing.npz"
    assert "PATH_NOT_FOUND" in run(c).codes("error")
    c = copy.deepcopy(syn)
    c["provenance"]["inputs"][0]["sha256"] = "0" * 64
    assert "CHECKSUM_MISMATCH" in run(c).codes("error")
    # resolved relative to the case file's directory (not the working directory)
    import shutil
    (tmp_path / "data").mkdir()
    (tmp_path / "cases").mkdir()
    shutil.copy(SYN.parent / "synthetic_cantilever_modes.npz", tmp_path / "data" / "m.npz")
    c = copy.deepcopy(syn)
    c["provenance"]["inputs"][0]["path"] = "../data/m.npz"
    f = tmp_path / "cases" / "c.case.json"
    f.write_text(canonical.file_text(canonical.with_checksum(c)), encoding="utf-8")
    assert validate_file(f).status == "valid_unsupported"
    assert "PATH_NOT_FOUND" in validate(canonical.with_checksum(c), base_dir=tmp_path).codes("error")
    assert "PATH_UNRESOLVED" in validate(canonical.with_checksum(c), base_dir=None).codes("error")


def test_duplicate_and_unknown_ids(syn):
    c = copy.deepcopy(syn)
    c["flight_conditions"]["states"][1]["id"] = c["flight_conditions"]["states"][0]["id"]
    assert "DUPLICATE_ID" in run(c).codes("error")
    c = copy.deepcopy(syn)
    c["structure"]["frame"] = "nowhere"
    d = next(d for d in run(c).errors if d["code"] == "FRAME_UNKNOWN")
    assert d["path"] == "/structure/frame" and "struct" in d["hint"]
    c = copy.deepcopy(syn)
    c["flight_conditions"]["sweeps"][0]["state"] = "nostate"
    assert "UNKNOWN_STATE" in run(c).codes("error")
    c = copy.deepcopy(syn)
    c["frames"][1]["y_axis"] = [-1.0, 0.0, 0.1]
    assert "FRAME_INVALID" in run(c).codes("error")
    c = copy.deepcopy(syn)
    c["annotations"]["/aerodynamics/nothing"] = {"status": "synthetic", "source": "x"}
    assert "ANNOTATION_POINTER" in run(c).codes("error")


# ------------------------------------------------------------------------------------------------------- physical
def test_flight_state_consistency():
    gas = {"gamma": 1.4, "gas_constant": {"value": 287.05, "unit": "J/(kg*K)"}}
    a = math.sqrt(1.4 * 287.05 * 288.15)
    ok = {"id": "s", "mach": 0.5, "density": {"value": 1.2, "unit": "kg/m^3"}, "class": "ASM",
          "temperature": {"value": 288.15, "unit": "K"}, "velocity": {"value": 0.5 * a, "unit": "m/s"},
          "speed_of_sound": {"value": a / 0.3048, "unit": "ft/s"}}
    s = resolve_state(ok, gas)
    assert not s["problems"] and s["V"] == pytest.approx(0.5 * a, rel=1e-12)
    bad = dict(ok, velocity={"value": 0.5 * a * 1.01, "unit": "m/s"})
    assert [p[0] for p in resolve_state(bad, gas)["problems"]] == ["FLIGHT_INCONSISTENT"]
    assert [p[0] for p in resolve_state(ok, None)["problems"]] == ["MISSING_GAS_MODEL"]
    only = {"id": "s", "mach": 0.5, "density": {"value": 1.2, "unit": "kg/m^3"}, "class": "ASM"}
    assert resolve_state(only, gas)["V"] is None


def test_mach_velocity_coupling_rules(syn):
    c = copy.deepcopy(syn)
    c["flight_conditions"]["sweeps"][1]["acknowledge_mach_velocity_decoupling"] = False
    assert "MACH_VELOCITY_DECOUPLING" in run(c).codes("error")
    c = copy.deepcopy(syn)                                 # matched sweep on a state without a speed of sound
    st = c["flight_conditions"]["states"][0]
    del st["temperature"]
    assert "FLIGHT_UNDERDETERMINED" in run(c).codes("error")
    c = copy.deepcopy(syn)
    c["flight_conditions"]["sweeps"][0]["velocity"] = c["flight_conditions"]["sweeps"][1]["velocity"]
    assert "INCOMPATIBLE_OPTION" in run(c).codes("error")
    c = copy.deepcopy(syn)
    c["flight_conditions"]["sweeps"][0]["density_range"]["end"] = {"value": 1e-5, "unit": "slug/ft^3"}
    assert "INVALID_SWEEP" in run(c).codes("error")


@pytest.mark.parametrize("mutate,code", [
    (lambda c: c["aerodynamics"]["mach_numbers"].append(1.05), "MACH_INVALID_FOR_METHOD"),
    (lambda c: c["aerodynamics"]["mach_numbers"].append(0.3), "DUPLICATE_VALUE"),
    (lambda c: c["aerodynamics"]["reference"]["semichord_b_ref"].update(value=0.0), "NONPOSITIVE_DIMENSION"),
    (lambda c: c["aerodynamics"]["surfaces"][0]["tip_chord"].update(value=-1.0), "NONPOSITIVE_DIMENSION"),
    (lambda c: c["aerodynamics"]["surfaces"][0]["tip_le"].update(value=[3.0, -38.0, 0.0]), "GEOMETRY_INVALID"),
    (lambda c: c["aerodynamics"]["reduced_frequencies"].update(values=[0.0, 0.2, 0.1]), "GRID_NOT_INCREASING"),
    (lambda c: c["flight_conditions"]["states"][0].update(mach=0.4), "MACH_NOT_TABULATED"),
    (lambda c: c["flight_conditions"]["states"][1]["density"].update(value=-0.6), "INVALID_FLIGHT_STATE"),
    (lambda c: c["structure"]["modes"]["frequencies"]["value"].pop(), "MODAL_COUNT_MISMATCH"),
    (lambda c: c["structure"]["modes"]["frequencies"]["value"].__setitem__(1, -6.5), "MODAL_FREQUENCY_INVALID"),
    (lambda c: c["structure"]["modes"]["frequencies"]["value"].__setitem__(1, 6.6), "MODAL_FREQUENCY_MISMATCH"),
    (lambda c: c["structure"]["modes"].update(retained=[2, 1, 3, 9]), "MODE_NOT_IN_DATASET"),
    (lambda c: c["structure"]["modes"].update(retained=[2, 2, 3, 4]), "DUPLICATE_MODE"),
    (lambda c: c["structure"]["modes"]["normalization"]["modal_mass"].update(value=2.0), "MODAL_NORMALIZATION_MISMATCH"),
    (lambda c: c["structure"]["modal_dataset"]["units"].update(length="m"), "MODAL_UNITS_MISMATCH"),
    (lambda c: c["structure"]["modal_dataset"].update(point_count=44), "MODAL_POINT_COUNT"),
    (lambda c: c["structure"]["boundary_conditions"].update(constrained_point_ids=[101]), "BC_MISMATCH"),
    (lambda c: c["coupling"]["quality_control"]["max_interface_to_surface_distance"].update(value=-1.0), "INTERFACE_OFF_SURFACE"),
])
def test_physical_errors(syn, mutate, code):
    mutate(syn)
    r = run(syn)
    assert code in r.codes("error"), r.diagnostics
    d = next(d for d in r.errors if d["code"] == code)
    assert d["path"].startswith("/") and d["message"]


def test_frame_error_moves_interface_points_off_surface(syn):
    """A wrong structural frame (unit or axis mistake) is caught geometrically."""
    syn["frames"][1]["origin"] = {"value": [9.0, 2.0, 0.0], "unit": "m"}         # metres instead of inches
    r = run(syn)
    assert "INTERFACE_OUTSIDE_SURFACE" in r.codes("warning")
    syn["frames"][1]["origin"] = {"value": [9.0, 2.0, 0.0], "unit": "in"}
    syn["frames"][1]["y_axis"] = [0.0, 0.0, 1.0]                               # structure stood on its edge
    syn["frames"][1]["x_axis"] = [0.0, 1.0, 0.0]
    assert "INTERFACE_OFF_SURFACE" in run(syn).codes("error")


def test_transonic_warning(syn):
    syn["aerodynamics"]["mach_numbers"].append(0.96)
    r = run(syn)
    assert "MACH_LIMITATION" in r.codes("warning") and r.status != "invalid"


# ---------------------------------------------------------------------------------------------------- capabilities
def test_status_levels(syn):
    r = run(syn)
    assert r.status == "valid_unsupported"
    lv = {c["feature"]: c["level"] for c in r.capabilities}
    assert lv["modal format aerocase-modal-npz/1"] == "not_implemented"
    assert lv["edge augmentation (IPS-R)"] == "not_implemented"
    c = copy.deepcopy(syn)
    c["aerodynamics"]["surfaces"].append(copy.deepcopy(c["aerodynamics"]["surfaces"][0]))
    c["aerodynamics"]["surfaces"][1]["id"] = "tail"
    r = run(c)
    assert {x["feature"]: x["level"] for x in r.capabilities}["lifting surfaces"] == "not_implemented"
    assert r.status == "valid_unsupported"
    c = copy.deepcopy(syn)
    c["structure"]["preload"]["included"] = True
    assert any(x["feature"].startswith("preload") for x in run(c).capabilities)


def test_invalid_demo_file_reports_each_planted_error():
    r = validate_file(SYN.parent / "synthetic_cantilever_invalid.case.json")
    assert r.status == "invalid"
    assert {"NONPOSITIVE_DIMENSION", "MACH_INVALID_FOR_METHOD", "MACH_NOT_TABULATED", "FLIGHT_INCONSISTENT",
            "MACH_VELOCITY_DECOUPLING", "MODAL_FREQUENCY_INVALID"} <= set(r.codes("error"))
    assert all(d["hint"] for d in r.errors)


# ------------------------------------------------------------------------------------------------------ modal I/O
def test_generic_modal_roundtrip_deterministic_and_normalised():
    data = modal.read(SYN.parent / "synthetic_cantilever_modes.npz", modal.GENERIC)
    G = modal.generalized_mass_lumped(data)
    np.testing.assert_allclose(G, np.eye(4), atol=1e-12)
    assert data.meta["native_units"] == {"length": "in", "mass": "lbf*s^2/in"}
    np.testing.assert_allclose(data.xyz_m[:, 0].max(), 40 * 0.0254, rtol=1e-15)
    a = {"point_id": np.array([1, 2]), "xyz": np.zeros((2, 3)), "translation": np.zeros((2, 3, 1)),
         "rotation": np.zeros((2, 3, 1)), "freq_hz": np.array([1.0]), "mode_id": np.array([1])}
    m = {"units": {"length": "m", "mass": "kg"}, "modal_mass": 1.0}
    assert modal.write_generic(a, m) == modal.write_generic(dict(reversed(list(a.items()))), m)


def test_generic_modal_shape_errors(tmp_path):
    a = {"point_id": np.array([1, 2]), "xyz": np.zeros((2, 3)), "translation": np.zeros((2, 3, 2)),
         "rotation": np.zeros((2, 3, 1)), "freq_hz": np.array([1.0]), "mode_id": np.array([1])}
    f = tmp_path / "bad.npz"
    f.write_bytes(modal.write_generic(a, {"units": {"length": "m", "mass": "kg"}, "modal_mass": 1.0}))
    with pytest.raises(ValueError, match="translation"):
        modal.read(f, modal.GENERIC)
    with pytest.raises(ValueError, match="no reader"):
        modal.read(f, "nastran-op2")


# ------------------------------------------------------------------------------------------------- OI-51 display
def test_oi51_classifier_analytical():
    rng = np.random.default_rng(0)
    phys = rng.standard_normal((50, 3)) + 1j * rng.standard_normal((50, 3))
    noise = 1e-11 * (rng.standard_normal((50, 1)))
    F = np.hstack([phys, noise])
    cls = postprocessing.classify(F)
    assert [c["negligible"] for c in cls] == [False, False, False, True]
    assert cls[3]["ratio"] == pytest.approx(np.abs(noise).max() / np.abs(phys).max())
    assert "negligible" in cls[3]["label"]
    # values are never modified
    F0 = F.copy()
    postprocessing.classify(F)
    postprocessing.colour_limits(F, "shared")
    np.testing.assert_array_equal(F, F0)
    # scale invariance: the classification depends on ratios only
    assert [c["negligible"] for c in postprocessing.classify(1e7 * F)] == [c["negligible"] for c in cls]
    # threshold edges and degenerate sets
    G = np.array([[1.0, 1e-6, 0.99e-6]])
    assert [c["negligible"] for c in postprocessing.classify(G, 1e-6)] == [False, False, True]
    assert all(c["negligible"] for c in postprocessing.classify(np.zeros((4, 2))))
    with pytest.raises(ValueError):
        postprocessing.classify(F, 0.0)
    with pytest.raises(ValueError):
        postprocessing.classify(np.array([[np.nan, 1.0]]))
    lim, lab = postprocessing.colour_limits(F, "shared")
    assert np.all(lim == np.abs(F).max()) and "shared" in lab
    lim, lab = postprocessing.colour_limits(F, "per_field")
    assert lim[3] == np.abs(noise).max() and "normalised per field" in lab


def test_oi51_on_m8_6_pressure_table():
    """Applied to the tracked M8.6 table: exactly the A / B mode-6 fields are negligible, with > 4 decades of margin."""
    d = np.load(ROOT / "data/processed/pressure/m7_modal_dcp_kf_v1.npz")
    neg, ratios_neg, ratios_phys = [], [], []
    for key in sorted(k for k in d.files if k.startswith("D_")):
        for c in postprocessing.classify(d[key]):
            (ratios_neg if c["negligible"] else ratios_phys).append(c["ratio"])
            if c["negligible"]:
                neg.append((key, c["field"] + 1))
    assert neg == [(f"D_{m}_{M}", 6) for m in "AB" for M in ("M0p499", "M0p678", "M0p901")]
    assert max(ratios_neg) < 1e-10 and min(ratios_phys) > 1e-3


# ------------------------------------------------------------------------------------------ verify_all 'cases' group
def test_verify_all_cases_group_agrees_with_canonical_form(tmp_path, monkeypatch, syn):
    import shutil
    import verify_all as va
    monkeypatch.setattr(va, "ROOT", tmp_path)
    d = tmp_path / "cases" / "s"
    d.mkdir(parents=True)
    shutil.copy(SYN.parent / "synthetic_cantilever_modes.npz", d)
    (d / "a.case.json").write_text(canonical.file_text(syn), encoding="utf-8")
    bad = copy.deepcopy(syn)
    bad["flutter"]["pk"]["max_iter"] = 5                    # edited without updating the checksum
    (d / "b.case.json").write_text(canonical.file_text(bad), encoding="utf-8")
    rep = va.Report()
    va.g_cases(rep, skip_optional=False)
    st = {item: s for _, item, s, _ in rep.rows}
    assert st["cases/s/a.case.json (canonical checksum)"] == "OK"
    assert st["cases/s/b.case.json (canonical checksum)"] == "CHECKSUM"
    assert st["cases/s/synthetic_cantilever_modes.npz"] == "OK"
    (d / "synthetic_cantilever_modes.npz").write_bytes(b"tampered")
    rep = va.Report()
    va.g_cases(rep, skip_optional=False)
    assert {item: s for _, item, s, _ in rep.rows}["cases/s/synthetic_cantilever_modes.npz"] == "CHECKSUM"
