"""M10.2 coverage of the M10.1 preprocessor paths that the manual A0 test did not exercise (brief §4).

Every expectation comes from an independent source, never from the GUI helper that produced the value:
  general FEM import + plain IPS   the synthetic S8 plate (rotated CAD frame, mm) built by the GUI equals the M9.2 interface
                                   field (tools/m9_2/build_synthetic_plate.py), the M9.5 r2 mesh and the M9.4 coupling
                                   built from the stored r2 plain-IPS specification
  alternative interface selection  deck NSET (JOINTS, AERO_POINTS) and geometric plane against the picked point ids / the
                                   deck NSET NALL
  cosine spacing                   panel corners against 0.5 (1 - cos(pi i / n)) written out here
  dependency invalidation          a change of one recipe input changes exactly the dependent artefacts
Writes only to work/gui/ (Git-ignored). No DLM, FE or flutter computation.
"""
from __future__ import annotations

import copy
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

A0 = "cases/agard445_6/modal_import/A0.calculix.json"
PLATE = "cases/synthetic_plate/plate.calculix.json"
HAVE = {s["path"] for s in FEM.import_specs() if s["deck_available"] and s["modes_available"]}
need_a0 = pytest.mark.skipif(A0 not in HAVE, reason="A0 deck / .frd not available")
need_plate = pytest.mark.skipif(PLATE not in HAVE, reason="synthetic plate files not available")
WORK = ROOT / "work" / "gui" / "test_coverage"


@pytest.fixture()
def work():
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    yield WORK
    shutil.rmtree(WORK, ignore_errors=True)


def _plate_recipe(selection=None, method="ips"):
    p = PREP.new_project({"spec": PLATE}, "cov_plate", "coverage: synthetic plate")
    p["interface"]["selection"] = selection or {"node_set": "AERO_POINTS"}
    a = p["aerodynamics"]
    a["stations"] = [{"id": "root", "le": {"node": 1}, "te": {"node": 13}}, {"id": "tip", "le": {"node": 201}, "te": {"node": 213}}]
    a["segments"] = [{"id": "s1", "n_span": 32, "span_spacing": "uniform"}]
    a["chordwise"] = {"n": 16, "spacing": "uniform"}
    a["reference_surface"] = {"definition": "shell_midsurface", "note": "S8 midsurface"}
    a["b_ref_m"], a["kernel"] = 0.1625, "parabolic"
    p["coupling"]["method"] = method
    return p


def _field(path):
    return interface.load_field(path)


# ------------------------------------------------------------------------------------------------ general import, IPS
@need_plate
def test_general_import_with_plain_ips_equals_the_m92_m95_reference_chain(work):
    p = _plate_recipe()
    r = PREP.build(p, target=work, stages=("structure", "interface", "geometry", "coupling"))
    assert [q for q in r["problems"] if q["level"] == "error"] == []
    assert r["stages"]["structure"]["summary"]["families"]["quad8"]["types"] == ["S8"]
    F, R = _field(work / "cov_plate.interface.npz"), _field(ROOT / "cases/synthetic_plate/plate_interface.npz")
    assert np.array_equal(F.point_id, R.point_id)
    for k in ("xyz", "translation", "slopes"):
        assert np.array_equal(getattr(F, k), getattr(R, k)), k
    ref_mesh = meshio.read(ROOT / "cases/synthetic_plate/synthetic_plate_segmented_m9_5_r2.aeromesh.npz")
    gui_mesh = meshio.read(work / "cov_plate.aeromesh.npz")
    np.testing.assert_allclose(gui_mesh[0]["corners"], ref_mesh[0]["corners"], rtol=0, atol=1e-12)
    spec = json.loads((ROOT / "cases/flutter_runs/couplings/synthetic_plate_segmented_m9_5_r2_ips.coupling.json").read_text(encoding="utf-8"))
    ref = cpl.build(spec, ROOT / "cases/flutter_runs/couplings")
    c = r["stages"]["coupling"]
    assert c["method"] == "ips" and c["ready_for_gaf"]
    got = cpl.build(json.loads((work / "cov_plate.coupling.json").read_text(encoding="utf-8")), work)
    for k in ("H_j", "H_xj", "H_l", "phi_s"):
        np.testing.assert_allclose(getattr(got, k), getattr(ref, k), rtol=0, atol=1e-12 * max(1.0, np.abs(getattr(ref, k)).max()), err_msg=k)


@need_plate
def test_plane_selection_equals_the_deck_set_of_all_nodes(work):
    m = FEM.load({"spec": PLATE})
    pl = {"plane": {"point": {"value": [0.0, 0.0, 0.0], "unit": "m"}, "normal": [0.0, 0.0, 1.0], "tol_rel": 1e-6}}
    r = PREP.build(_plate_recipe(pl), target=work, stages=("structure", "interface"))
    assert [q for q in r["problems"] if q["level"] == "error"] == []
    assert sorted(r["stages"]["interface"]["point_id"]) == sorted(int(i) for i in m.nsets["NALL"])
    assert r["stages"]["interface"]["selection_record"]["rule"] == pl


# ------------------------------------------------------------------------------------------------ A0: node set, cosine
@need_a0
def test_node_set_selection_equals_the_picked_tm_joint_nodes(work):
    picked = EX.recipe("A0")
    nset = copy.deepcopy(picked)
    nset["interface"]["selection"] = {"node_set": "JOINTS"}
    ra = PREP.build(picked, target=work / "a", stages=("structure", "interface"))
    rb = PREP.build(nset, target=work / "b", stages=("structure", "interface"))
    Fa, Fb = (_field(work / s / f"{picked['id']}.interface.npz") for s in ("a", "b"))
    assert sorted(int(i) for i in FEM.load({"spec": A0}).nsets["JOINTS"]) == sorted(picked["interface"]["selection"]["point_ids"])
    assert np.array_equal(Fa.point_id, Fb.point_id)
    for k in ("xyz", "translation", "slopes"):
        assert np.array_equal(getattr(Fa, k), getattr(Fb, k)), k
    assert rb["stages"]["interface"]["selection_record"]["rule"] == {"node_set": "JOINTS"}
    assert ra["stages"]["interface"]["selection_record"]["rule"] != rb["stages"]["interface"]["selection_record"]["rule"]


@need_a0
def test_cosine_spacing_places_panel_edges_at_the_cosine_fractions(work):
    p = EX.recipe("A0")
    n_c, n_s = 8, 6
    p["aerodynamics"]["chordwise"] = {"n": n_c, "spacing": "cosine"}
    p["aerodynamics"]["segments"] = [{"id": "s1", "n_span": n_s, "span_spacing": "cosine"}]
    r = PREP.build(p, target=work)
    assert [q for q in r["problems"] if q["level"] == "error"] == []
    corners = meshio.read(work / f"{p['id']}.aeromesh.npz")[0]["corners"].reshape(-1, 3)
    cos = lambda n: 0.5 * (1.0 - np.cos(np.pi * np.arange(n + 1) / n))      # noqa: E731
    y = np.unique(np.round(corners[:, 1], 12))
    np.testing.assert_allclose((y - y[0]) / (y[-1] - y[0]), cos(n_s), atol=1e-12)
    root = corners[np.abs(corners[:, 1] - y[0]) < 1e-12]
    x = np.unique(np.round(root[:, 0], 12))
    np.testing.assert_allclose((x - x[0]) / (x[-1] - x[0]), cos(n_c), atol=1e-11)
    assert r["stages"]["coupling"]["ready_for_gaf"]


# ------------------------------------------------------------------------------------------------ invalidation
@need_a0
def test_a_recipe_change_invalidates_exactly_the_dependent_artefacts(work, monkeypatch):
    from gui import execution as EXE
    base = EX.recipe("A0")
    pid = base["id"]
    mesh_change = copy.deepcopy(base)
    mesh_change["aerodynamics"]["chordwise"]["n"] = 8
    sel_change = copy.deepcopy(base)
    sel_change["interface"]["selection"] = {"point_ids": base["interface"]["selection"]["point_ids"][:-11]}   # no tip row
    out, res = {}, {}
    for name, p in (("base", base), ("mesh", mesh_change), ("sel", sel_change)):
        res[name] = PREP.build(p, target=work / name)
        out[name] = res[name]["files"]
    f = lambda k: f"{pid}.{k}"                                                # noqa: E731
    arr = {k: r["stages"]["geometry"]["array_sha256"] for k, r in res.items()}
    # mesh input changed: interface unchanged; mesh, geometry, coupling operators and case changed (the run file names the
    # case by path; a changed case is caught by the plan hash over all project files)
    assert out["mesh"][f("interface.npz")] == out["base"][f("interface.npz")]
    assert arr["mesh"] != arr["base"]
    for k in ("aeromesh.npz", "geometry.json", "case.json"):
        assert out["mesh"][f(k)] != out["base"][f(k)], k
    ops = {k: r["stages"]["coupling"].get("operator_sha256") for k, r in res.items()}
    assert ops["mesh"]["H_j"] != ops["base"]["H_j"]
    # interface input changed: the mesh arrays are unchanged (the mesh FILE records its interface source and changes);
    # the coupling no longer passes M9.4 level 7, so NO case / run is generated (no stale downstream artefact)
    assert arr["sel"] == arr["base"]
    assert out["sel"][f("interface.npz")] != out["base"][f("interface.npz")]
    assert res["sel"]["stages"]["coupling"]["ready_for_gaf"] is False
    assert f("case.json") not in out["sel"] and f("run.json") not in out["sel"]
    assert any(q["code"] == "STAGE_SKIPPED" and q["where"] == "case" for q in res["sel"]["problems"])
    # ... and saved, such a project is not executable: the execution plan reports the missing run file
    monkeypatch.setattr(PREP, "PROJECTS_DIR", work / "projects")
    saved = PREP.save(sel_change)
    ep = EXE.execution_plan(saved["path"], 60)
    assert not ep["admissible"] and [q["code"] for q in ep["problems"]] == ["NO_RUN_FILE"]
