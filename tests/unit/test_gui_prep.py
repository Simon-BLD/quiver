"""M10.1 FEM-DLM preprocessor (tools/gui/prep.py, prep_api.py): equality with the M9.2 / M9.3 / M9.4 chain, frames,
recipe checks, case validation and plan, save / reopen / overwrite protection, path safety.

Writes only to work/gui/ (Git-ignored): the project folder is redirected to work/gui/test_projects and the drafts to
work/gui/test_drafts. No DLM, FE or flutter computation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))

from aerocase import coupling as cpl  # noqa: E402
from aerocase import interface, meshio  # noqa: E402
from gui import fem as FEM  # noqa: E402
from gui import make_examples as EX  # noqa: E402
from gui import prep as PREP  # noqa: E402
from gui import prep_api as API  # noqa: E402

A0 = "cases/agard445_6/modal_import/A0.calculix.json"
B0 = "cases/agard445_6/modal_import/B0.calculix.json"
PLATE = "cases/synthetic_plate/plate.calculix.json"


def _have(spec):
    return any(s["path"] == spec and s["deck_available"] and s["modes_available"] for s in FEM.import_specs())


need_a0 = pytest.mark.skipif(not _have(A0), reason="A0 deck / .frd not available")
need_b0 = pytest.mark.skipif(not _have(B0), reason="B0 deck / .frd not available")


@pytest.fixture()
def sandbox(monkeypatch):
    proj, drafts = ROOT / "work" / "gui" / "test_projects", ROOT / "work" / "gui" / "test_drafts"
    for d in (proj, drafts):
        shutil.rmtree(d, ignore_errors=True)
    monkeypatch.setattr(PREP, "PROJECTS_DIR", proj)
    monkeypatch.setattr(PREP, "DRAFTS_DIR", drafts)
    yield proj, drafts
    for d in (proj, drafts):
        shutil.rmtree(d, ignore_errors=True)


def _ops(c):
    return {k: hashlib.sha256(np.ascontiguousarray(getattr(c, k)).tobytes()).hexdigest() for k in ("H_j", "H_xj", "H_l", "phi_s")}


def _no_analysis(model):
    p = EX.recipe(model)
    p["analysis"] = None
    return p


# ------------------------------------------------------------------------------------------------ chain equality
@need_a0
def test_a0_example_reproduces_m92_interface_and_m93_mesh(sandbox):
    p = _no_analysis("A0")
    r = PREP.build(p, stages=("structure", "interface", "geometry"))
    assert [q for q in r["problems"] if q["level"] == "error"] == []
    ref = meshio.read(ROOT / "data/processed/aero_mesh/agard445_6_A0_fem_guided.aeromesh.npz")[1]["array_sha256"]
    assert r["stages"]["geometry"]["array_sha256"] == ref                       # bitwise identical M9.3 mesh arrays
    F = interface.load_field(sandbox[1] / p["id"] / f"{p['id']}.interface.npz")
    R = interface.load_field(ROOT / "data/processed/modal_generic/agard445_6_A0_S8R_r8.interface.npz")
    assert F.point_id.tolist() == R.source_point_id.tolist()                    # GUI ids = deck node ids
    for k in ("xyz", "translation", "slopes", "freq_hz"):
        assert np.array_equal(getattr(F, k), getattr(R, k)), k
    assert np.array_equal(F.constrained, R.constrained)


@need_b0
def test_b0_example_reproduces_m93_mesh_from_through_thickness_columns(sandbox):
    p = _no_analysis("B0")
    r = PREP.build(p, stages=("structure", "interface", "geometry", "coupling"))
    assert [q for q in r["problems"] if q["level"] == "error"] == []
    ref = meshio.read(ROOT / "data/processed/aero_mesh/agard445_6_B0_fem_guided.aeromesh.npz")[1]["array_sha256"]
    assert r["stages"]["geometry"]["array_sha256"] == ref
    F = interface.load_field(sandbox[1] / p["id"] / f"{p['id']}.interface.npz")
    R = interface.load_field(ROOT / "data/processed/modal_generic/agard445_6_B0_C3D20R_r4nz2.interface.npz")
    for k in ("xyz", "translation", "slopes"):
        assert np.array_equal(getattr(F, k), getattr(R, k)), k
    c = r["stages"]["coupling"]
    assert c["ready_for_gaf"] and "NOT validated" in c["status_text"]


@pytest.mark.parametrize("model", ["A0", "B0"])
def test_coupling_on_the_r_planform_equals_the_m94_reference_operators(sandbox, model):
    if not _have(MODEL_SPEC[model]):
        pytest.skip("deck / .frd not available")
    case = json.loads((ROOT / "cases/agard445_6/agard445_6_R.case.json").read_text(encoding="utf-8"))
    srf = case["aerodynamics"]["surfaces"][0]
    p = _no_analysis(model)
    a = p["aerodynamics"]
    assert srf["kind"] == "planar_trapezoid"              # corners: LE and LE + chord * x (the M9.3 trapezoid rule)
    xyz = lambda q: {"coordinates": {"value": [float(v) for v in q], "unit": "m"}, "frame": "aero"}  # noqa: E731
    st = []
    for sid, le, ch in (("root", srf["root_le"]["value"], srf["root_chord"]["value"]), ("tip", srf["tip_le"]["value"], srf["tip_chord"]["value"])):
        st.append({"id": sid, "le": xyz(le), "te": xyz(np.asarray(le, float) + ch * np.array([1.0, 0.0, 0.0]))})
    dz = srf["discretization"]
    a["stations"] = st
    a["segments"] = [{"id": "s1", "n_span": dz["n_span"], "span_spacing": dz["span_spacing"]}]
    a["chordwise"] = {"n": dz["n_chord"], "spacing": dz["chord_spacing"]}
    a["reference_surface"] = {"definition": "planform", "note": ""}
    r = PREP.build(p, stages=("structure", "interface", "geometry", "coupling"))
    assert r["stages"]["geometry"]["array_sha256"] == meshio.read(ROOT / "data/processed/aero_mesh/agard445_6_R.aeromesh.npz")[1]["array_sha256"]
    spec = json.loads((ROOT / f"cases/coupling/agard445_6_{model}_ips_r.coupling.json").read_text(encoding="utf-8"))
    ref = cpl.build(spec, ROOT / "cases" / "coupling")
    assert r["stages"]["coupling"]["operator_sha256"] == _ops(ref)               # H_j, H_xj, H_l, phi_s bitwise
    assert r["stages"]["coupling"]["ready_for_gaf"]


MODEL_SPEC = {"A0": A0, "B0": B0}


# ------------------------------------------------------------------------------------------------ recipe checks
@need_b0
def test_solid_station_node_groups_must_be_columns(sandbox):
    m = FEM.load({"spec": B0})
    p = _no_analysis("B0")
    assert [q for q in PREP.check(p, m) if q["level"] == "error" or q["code"] == "NOT_A_COLUMN"] == []   # example columns
    col = p["aerodynamics"]["stations"][0]["le"]["node_group"]
    p["aerodynamics"]["stations"][0]["le"] = {"node_group": col[:1]}                 # one node disguised as a group
    assert "SOLID_SURFACE_NODE" in {q["code"] for q in PREP.check(p, m)}
    other = p["aerodynamics"]["stations"][0]["te"]["node_group"]
    p["aerodynamics"]["stations"][0]["le"] = {"node_group": col[:2] + other[:1]}      # not on one line
    assert any(q["code"] == "NOT_A_COLUMN" and q["level"] == "warning" for q in PREP.check(p, m))


def test_station_coordinate_unit_and_column_normal_are_checked():
    p = PREP.new_project({"spec": PLATE}, "plate_units")
    p["aerodynamics"]["stations"] = [{"id": "root", "le": {"coordinates": {"value": [0, 0, 0], "unit": "yd"}, "frame": "aero"},
                                      "te": {"coordinates": {"value": [1, 0, 0], "unit": "mm"}, "frame": "aero"}}]
    codes = [(q["code"], q["where"]) for q in PREP.check(p)]
    assert ("BAD_UNIT", "aerodynamics.stations[0].le") in codes
    assert not any(c == "BAD_UNIT" and w.endswith(".te") for c, w in codes)
    nid = int(FEM.load({"spec": PLATE}).node_ids[0])
    for bad in ([0, 0, 0], [0, 0], ["a", 0, 1]):
        with pytest.raises(API.ApiError) as e:
            API.route("POST", ["fem", "column"], {"source": {"spec": PLATE}, "id": nid, "normal": bad})
        assert e.value.code == "BAD_NORMAL"


@need_b0
def test_single_surface_node_of_a_solid_is_rejected_and_slope_surface_required(sandbox):
    p = _no_analysis("B0")
    p["aerodynamics"]["stations"][0]["le"] = {"node": 1}
    p["interface"]["slope_surface"] = None
    codes = {q["code"] for q in PREP.check(p, FEM.load({"spec": B0}))}
    assert {"SOLID_SURFACE_NODE", "SLOPE_SURFACE_REQUIRED"} <= codes
    r = PREP.build(p)
    assert "geometry" not in r["stages"] and "coupling" not in r["stages"]


def test_recipe_errors_are_reported_with_location():
    p = PREP.new_project({"spec": PLATE}, "Bad ID!")
    p["aerodynamics"].update({"k_values": [0.2, 0.1], "chordwise": {"n": 0, "spacing": "log"}, "b_ref_m": -1,
                              "stations": [{"id": "r", "le": {"node": 1}, "te": None}]})
    p["coupling"]["method"] = "nearest"
    p["interface"]["selection"] = {"point_ids": [1, 2]}
    p["analysis"] = {"states": [{"id": "s", "mach": 1.2, "density_kg_m3": 0, "class": "EXP", "source": ""}],
                     "sweeps": [{"id": "w", "state": "s", "v_start": "auto", "v_end": 10, "v_step": 1}]}
    codes = {q["code"] for q in PREP.check(p)}
    assert {"BAD_ID", "TOO_FEW_STATIONS", "REFERENCE_MISSING", "BAD_K_VALUES", "BAD_NUMBER", "BAD_SPACING", "BAD_METHOD",
            "TOO_FEW_INTERFACE_POINTS", "SUPERSONIC", "SOURCE_MISSING"} <= codes
    p2 = PREP.new_project({"spec": PLATE}, "plate_planes")
    p2["interface"]["selection"] = {"plane": {"point": {"value": "0, 0, 0", "unit": "m"}, "normal": [0, 0, 1]}}
    p2["interface"]["slope_surface"] = {"plane": {"point": {"value": [0, 0, 0], "unit": "m"}, "normal": [0, 0, 0]}}
    assert [q["where"] for q in PREP.check(p2) if q["code"] == "BAD_PLANE"] == ["interface.selection.plane", "interface.slope_surface.plane"]


def test_malformed_selection_reaching_m92_is_a_reported_problem(sandbox):
    p = PREP.new_project({"spec": PLATE}, "plate_bad_sel")
    p["interface"]["selection"] = {"plane": {"point": {"value": ["a", 0, 0], "unit": "m"}, "normal": [0, 0, 1]}}
    r = PREP.build(p, stages=("structure", "interface"))
    assert any(q["code"] in ("BAD_SELECTION", "NOT_A_NUMBER") for q in r["problems"])


# ------------------------------------------------------------------------------------------------ frames
@need_a0
def test_struct_to_aero_translation_moves_the_mesh_and_keeps_the_coupling_consistent(sandbox):
    p0, p1 = _no_analysis("A0"), _no_analysis("A0")
    p1["id"] = "a0_shifted"
    p1["frames"]["struct_in_aero"] = {"origin_m": [0.1, 0.05, 0.0], "angle_z_deg": 0.0}
    p1["aerodynamics"]["stations"][1]["te"]["coordinates"]["value"] = [1.1775948 + 0.1, 0.762 + 0.05, 0.0]   # aero-frame input moves too
    r0 = PREP.build(p0, stages=("structure", "interface", "geometry", "coupling"))
    r1 = PREP.build(p1, stages=("structure", "interface", "geometry", "coupling"))
    n0, n1 = np.asarray(r0["stages"]["geometry"]["mesh"]["nodes"]), np.asarray(r1["stages"]["geometry"]["mesh"]["nodes"])
    assert np.allclose(n1 - n0, [0.1, 0.05, 0.0], atol=1e-12)
    c1 = r1["stages"]["coupling"]
    assert c1["ready_for_gaf"] and c1["transform"]["translation_m"] == [0.1, 0.05, 0.0]
    assert np.allclose(c1["w_aero_nodes"], r0["stages"]["coupling"]["w_aero_nodes"], atol=1e-10)


def test_frames_are_right_handed_and_rotation_is_about_z_only():
    p = PREP.new_project({"spec": PLATE}, "plate_frames")
    p["frames"]["struct_in_aero"] = {"origin_m": [1, 2, 3], "angle_z_deg": 30.0}
    R, t = PREP.struct_in_aero(p)
    assert np.isclose(np.linalg.det(R), 1.0) and np.allclose(R @ [0, 0, 1], [0, 0, 1]) and t.tolist() == [1, 2, 3]
    m = FEM.load({"spec": PLATE})
    for f in PREP.frames_list(p, m):
        x, y = np.asarray(f["x_axis"]), np.asarray(f["y_axis"])
        assert np.isclose(x @ y, 0, atol=1e-12) and np.isclose(np.linalg.norm(x), 1) and np.isclose(np.linalg.norm(y), 1)


def test_suggested_import_frame_is_a_proper_rotation():
    m = FEM.load({"spec": PLATE})
    ids = m.node_ids
    xyz = m.xyz_native
    a = int(ids[np.argmin(xyz[:, 0] + xyz[:, 1])])
    b = int(ids[np.argmax(xyz[:, 0] - xyz[:, 1])])
    c = int(ids[np.argmax(xyz[:, 1] - xyz[:, 0])])
    fr = PREP.frame_from_nodes(m, a, b, c)
    R = np.asarray(fr["rotation"])
    assert np.isclose(np.linalg.det(R), 1.0) and np.allclose(R @ R.T, np.eye(3), atol=1e-12)
    with pytest.raises(PREP.PrepError, match="DEGENERATE_FRAME"):
        PREP.frame_from_nodes(m, a, a, c)


def test_draft_import_rejects_reflections_units_and_missing_modes(sandbox):
    base = {"id": "plate_draft", "inp": "cases/synthetic_plate/plate.inp", "frd": "cases/synthetic_plate/plate.frd",
            "length_unit": "m", "mass_unit": "kg"}
    with pytest.raises(PREP.PrepError, match="BAD_FRAME"):
        PREP.draft_import(dict(base, frame={"rotation": [[1, 0, 0], [0, 1, 0], [0, 0, -1]]}))
    with pytest.raises(PREP.PrepError, match="BAD_UNIT"):
        PREP.draft_import(dict(base, length_unit="furlong"))
    with pytest.raises(PREP.PrepError, match="NO_MODES"):
        PREP.draft_import(dict(base, frd=None))
    if (ROOT / base["frd"]).is_file():
        r = PREP.draft_import(base)
        assert r["spec"].startswith("work/gui/test_drafts/plate_draft/") and r["summary"]["modes"]


# ------------------------------------------------------------------------------------------------ case / plan
@need_a0
def test_case_validation_and_plan_follow_the_m95_gates(sandbox):
    p = EX.recipe("A0")
    r = PREP.build(p)
    cs = r["stages"]["case"]
    assert cs["validation"]["status"] == "valid_unsupported"
    assert cs["plan"]["accepted"] and not cs["plan"]["executable"]               # store only: matrices missing, nothing computed
    run = json.loads((sandbox[1] / p["id"] / f"{p['id']}.run.json").read_text(encoding="utf-8"))
    assert run["aero_matrices"]["compute"]["allowed"] is False
    assert [s["kind"] for s in run["aero_matrices"]["sources"]] == ["store"]
    p["analysis"]["acknowledge"] = {}
    r2 = PREP.build(p)
    assert not r2["stages"]["case"]["plan"]["accepted"]
    assert any(q["code"] == "DLM_GEOMETRY_UNVERIFIED" for q in r2["stages"]["case"]["plan"]["problems"])
    p["analysis"]["acknowledge"] = {"unverified_dlm_geometry": True}
    p["analysis"]["reuse_legacy_agard_cache"] = True                             # 16 x 32 FE-guided mesh != legacy 32 x 64
    r3 = PREP.build(p)
    assert any(q["code"] == "AERO_MATRIX_INCOMPATIBLE" for q in r3["stages"]["case"]["plan"]["problems"])


@need_a0
def test_rejected_coupling_gives_no_case_and_skips_are_reported(sandbox, monkeypatch):
    p = EX.recipe("A0")

    def reject(spec, base):
        raise cpl.CouplingError([{"code": "TEST_REJECT", "where": "coupling", "message": "forced rejection"}])
    monkeypatch.setattr(cpl, "build", reject)
    r = PREP.build(p)
    c = r["stages"]["coupling"]
    assert c["ready_for_gaf"] is False and c["rejected"][0]["code"] == "TEST_REJECT" and "REJECTED" in c["status_text"]
    assert "case" not in r["stages"]                                             # no case / plan from a rejected coupling
    assert not (sandbox[1] / p["id"] / f"{p['id']}.run.json").exists()
    assert any(q["code"] == "STAGE_SKIPPED" and q["where"] == "case" for q in r["problems"])
    q = _no_analysis("A0")
    q["interface"]["selection"] = None                                          # coupling requested without an interface
    r2 = PREP.build(q, stages=("structure", "interface", "geometry", "coupling"))
    assert "coupling" not in r2["stages"] and any(x["code"] == "STAGE_SKIPPED" and x["where"] == "coupling" for x in r2["problems"])


@need_a0
def test_readiness_is_read_from_ladder_level_7_not_a_list_position(sandbox, monkeypatch):
    real = cpl.build

    def shuffled(spec, base):
        c = real(spec, base)                    # level 7 failing and FIRST; position 6 holds a passing level
        c.ladder = ([{"level": 7, "name": "coupling", "status": "fail", "reasons": ["test"]}] +
                    [{"level": i, "name": f"L{i}", "status": "pass", "reasons": []} for i in range(1, 7)] +
                    [{"level": 8, "name": "L8", "status": "unavailable", "reasons": []}])
        return c
    monkeypatch.setattr(cpl, "build", shuffled)
    r = PREP.build(EX.recipe("A0"))
    assert r["stages"]["coupling"]["ready_for_gaf"] is False and "case" not in r["stages"]


# ------------------------------------------------------------------------------------------------ save / reopen
@need_a0
def test_save_reopen_overwrite_protection(sandbox):
    proj, _ = sandbox
    p = EX.recipe("A0")
    r = PREP.save(p)
    assert r["status"]["mesh_built"] and r["status"]["coupling_ready_for_gaf"] and r["status"]["validated"] is False
    d = json.loads((ROOT / r["path"]).read_text(encoding="utf-8"))
    assert d["recipe"]["structure"]["spec"] == "../../../../cases/agard445_6/modal_import/A0.calculix.json"   # relative to the folder
    for name, sha in d["artefacts"].items():
        assert hashlib.sha256((proj / p["id"] / name).read_bytes()).hexdigest() == sha
    for f in (proj / p["id"]).glob("*.json"):
        t = f.read_text(encoding="utf-8")
        assert str(ROOT) not in t and str(ROOT).replace("\\", "/") not in t                          # no absolute paths
    o = PREP.open_project(r["path"])
    assert o["reproducibility"]["all_identical"]
    with pytest.raises(PREP.PrepError, match="EXISTS"):
        PREP.save(p)
    before = {f.name: f.read_bytes() for f in (proj / p["id"]).iterdir()}
    with pytest.raises(PREP.PrepError):
        PREP.save(p)
    assert {f.name: f.read_bytes() for f in (proj / p["id"]).iterdir()} == before                   # nothing touched
    assert PREP.save(p, confirm_overwrite=True)["status"]["coupling_ready_for_gaf"]
    (proj / "foreign").mkdir()
    (proj / "foreign" / "keep.txt").write_text("x", encoding="utf-8")
    q = copy.deepcopy(p)
    q["id"] = "foreign"
    with pytest.raises(PREP.PrepError, match="NOT_A_GUI_PROJECT"):
        PREP.save(q, confirm_overwrite=True)
    assert (proj / "foreign" / "keep.txt").read_text(encoding="utf-8") == "x"


@need_a0
def test_failed_replacement_keeps_the_previous_project(sandbox, monkeypatch):
    proj, _ = sandbox
    p = _no_analysis("A0")
    PREP.save(p)
    before = {f.name: f.read_bytes() for f in (proj / p["id"]).iterdir()}

    def boom(*a, **k):
        raise RuntimeError("simulated failure during the rebuild")
    monkeypatch.setattr(PREP, "build", boom)
    with pytest.raises(RuntimeError):
        PREP.save(p, confirm_overwrite=True)
    assert {f.name: f.read_bytes() for f in (proj / p["id"]).iterdir()} == before    # restored byte for byte
    assert [d.name for d in proj.iterdir()] == [p["id"]]                            # no backup folder left
    assert [x["id"] for x in PREP.list_projects()] == [p["id"]]


def test_open_refuses_paths_outside_the_project_folder(sandbox):
    with pytest.raises((PREP.PrepError, FEM.FemError)):
        PREP.open_project("cases/agard445_6/agard445_6_A.case.json")
    with pytest.raises((PREP.PrepError, FEM.FemError)):
        PREP.open_project("../x.project.json")


@need_a0
def test_reopen_detects_a_modified_artefact(sandbox):
    p = _no_analysis("A0")
    r = PREP.save(p)
    f = sandbox[0] / p["id"] / f"{p['id']}.coupling.json"
    f.write_bytes(f.read_bytes().replace(b'"ips_r"', b'"ips_r" '))
    o = PREP.open_project(r["path"])
    assert not o["reproducibility"]["all_identical"]
    assert o["reproducibility"]["artefacts"][f.name]["file_unchanged"] is False


def test_example_projects_in_the_repository_reopen_identically():
    for m in ("a0", "b0"):
        p = ROOT / f"cases/gui_projects/agard445_6_{m}_gui_example/agard445_6_{m}_gui_example.project.json"
        if not p.is_file() or not _have(MODEL_SPEC[m.upper()]):
            pytest.skip("example project or FE files not available")
        o = PREP.open_project(str(p.relative_to(ROOT).as_posix()))
        assert o["reproducibility"]["all_identical"], o["reproducibility"]


# ------------------------------------------------------------------------------------------------ API
def test_api_validates_requests():
    with pytest.raises(API.ApiError) as e:
        API.route("POST", ["fem", "model"], {"source": "cases"})
    assert e.value.code == "BAD_REQUEST"
    with pytest.raises(API.ApiError) as e:
        API.route("POST", ["prep", "build"], {"project": PREP.new_project({"spec": PLATE}, "plate_api"), "stages": ["dlm"]})
    assert e.value.code == "BAD_REQUEST"
    with pytest.raises(API.ApiError) as e:
        API.route("POST", ["fem", "node"], {"source": {"spec": PLATE}, "id": "x"})
    assert e.value.code == "BAD_REQUEST"
    with pytest.raises(API.ApiError) as e:
        API.route("POST", ["fem", "node"], {"source": {"spec": PLATE}, "id": 123456789})
    assert e.value.code == "UNKNOWN_NODE" and str(e.value).count("UNKNOWN_NODE") == 1
    assert API.route("GET", ["catalog"], None) is None and API.route("POST", ["jobs"], {}) is None
    st, d = API.route("GET", ["fem", "sources"], None)
    assert st == 200 and {s["path"] for s in d["specs"]} >= {PLATE}
