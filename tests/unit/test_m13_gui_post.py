"""M13 server side (docs/m13_preregistration.md): phase-sync check P1, FE-mesh exports E1-E5, colour registry C1 and the
example library X1-X4. Read-only on the repository: exports and example copies go to temporary folders.

P1   /api/post/sync: for all nine AGARD results (R / A / B x M 0.499 / 0.678 / 0.901) the coordinate vector of the
     pressure equals c times the vector superposed for the displacement with c real > 0 (c = the N1 factor: the page
     superposes the stored eigenvector, the pressure route the N1-normalised one) to 1e-12; disabled with a reason
     where no Delta c_p exists.
E1-E5 FE node CSV / element CSV / VTU round trips against fe_export.fe_field and the FE model (deck ids, exact cells
     23 / 25 with the deck connectivity), the M12 metadata contract, selected-node export, refusals, no stresses.
X1-X4 contents classes, Open-ability (stored results), copy as a new folder with suffixed run ids, modification
     detection, Pazy / BSCW local-only, Goland "NOT VALIDATED".
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from gui import data as D  # noqa: E402
from gui import examples as XL  # noqa: E402
from gui import fem as FEM  # noqa: E402
from gui import post as P  # noqa: E402
from gui import post_export as X  # noqa: E402
from gui import server as srv  # noqa: E402
from gui import workspace as WS  # noqa: E402

A0 = "cases/agard445_6/modal_import/A0.calculix.json"
B0 = "cases/agard445_6/modal_import/B0.calculix.json"
HAVE = {s["path"] for s in FEM.import_specs() if s.get("deck_available") and s.get("modes_available")}
need_fe = pytest.mark.skipif(not {A0, B0} <= HAVE, reason="A0 / B0 FE files not available")
SWEEPS = ("sweep_tp3_M0p499", "sweep_tp2_M0p678", "sweep_tp1_M0p901")
PALETTES_SHA256 = "149de4f23f06e7427f2f77e9ddc7c4e315248fdf15b9e9c2ab37321da30c9d94"   # M12 registry (C1: unchanged)


# ------------------------------------------------------------------------------------------------ P1
@pytest.mark.parametrize("model", ["R", "A", "B"])
@pytest.mark.parametrize("sweep", SWEEPS)
def test_p1_sync_enabled_for_agard_with_positive_real_factor(model, sweep):
    run = f"agard445_6_{model}"
    s = P.sync(run, sweep)
    assert s["enabled"], s
    assert s["c_re"] > 0 and abs(s["c_im"]) <= 1e-12 * s["c_re"] and s["residual_rel"] <= 1e-12
    assert abs(s["c_re"] - s["n1_factor_per_m"]) <= 1e-12 * s["n1_factor_per_m"]   # c is exactly the N1 factor
    assert "not a time-domain simulation" in s["label"]
    st, body = srv.route("GET", f"/api/post/sync/{run}/{sweep}", None, None)
    assert st == 200 and body["enabled"] and body["c_re"] == s["c_re"]


def test_p1_sync_disabled_with_reason_without_pressure():
    s = P.sync("synthetic_plate", "vg_M0p5")
    assert s["enabled"] is False and s["reason"]


def test_p1_sync_refuses_a_zero_coordinate_vector(monkeypatch):
    """Review B SYNC-005 (confirmed in part): a zero / non-finite stored vector is refused with a reason, never NaN."""
    real = D.results

    def zero(run, sweep):
        r = json.loads(json.dumps(real(run, sweep)))
        r["crit_x"]["re"] = [[0.0] * len(v) for v in r["crit_x"]["re"]]
        r["crit_x"]["im"] = [[0.0] * len(v) for v in r["crit_x"]["im"]]
        return r
    monkeypatch.setattr(D, "results", zero)
    s = P.sync("agard445_6_R", SWEEPS[0])
    assert s["enabled"] is False and "zero or not finite" in s["reason"]
    json.dumps(s, allow_nan=False)


def test_api_generation():
    assert srv.API_VERSION == "m13"


# ------------------------------------------------------------------------------------------------ C1
def test_c1_palettes_unchanged_and_defaults_by_kind():
    p = ROOT / "gui" / "web" / "data" / "palettes.json"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == PALETTES_SHA256
    d = json.loads(p.read_text(encoding="utf-8"))
    cls = {q["id"]: q["class"] for q in d["palettes"]}
    assert len(cls) == 29
    assert cls[d["defaults"]["signed"]] == "diverging" and cls[d["defaults"]["magnitude"]] == "sequential"
    assert cls[d["defaults"]["phase"]] == "cyclic" and "rainbow" not in {cls[v] for v in d["defaults"].values()}
    assert any(c == "rainbow" for c in cls.values())                        # still selectable


# ------------------------------------------------------------------------------------------------ E1-E5
@pytest.fixture()
def xdir(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "export_dir", lambda: tmp_path)
    return tmp_path


def _csv(text: str) -> tuple[dict, list[dict]]:
    md, rows = {}, []
    lines = text.splitlines()
    body = [ln for ln in lines if not ln.startswith("# ")]
    for ln in lines:
        if ln.startswith("# "):
            k, v = ln[2:].split(": ", 1)
            md[k] = json.loads(v)
    rows = list(csv.DictReader(io.StringIO("\n".join(body))))
    return md, rows


def _num(s: str) -> float:
    return float("nan") if s == "" else float(s)


@need_fe
@pytest.mark.parametrize("run,point", [("agard445_6_A", "mode2"), ("agard445_6_A", "crit"), ("agard445_6_B", "crit")])
def test_e1_e3_fe_node_csv_round_trip(xdir, run, point):
    from gui import fe_export as FX
    from agard_flutter.postproc import fields as FL
    sweep, th = SWEEPS[0], 37.0
    r = X.export({"run": run, "sweep": sweep, "kind": "fe_nodes", "format": "csv", "point": point, "theta_deg": th})
    text = (xdir / r["file"]).read_text(encoding="utf-8")
    md, rows = _csv(text)
    assert not [k for k in X.REQUIRED if k not in md]                     # E3: M12 metadata contract
    assert md["fe_source"] and md["modal_basis_check"]["compatible"] is True and md["phase_theta_deg"] == th
    assert "never enters" in md["magnification"] and "stresses" in md["not_exported"]
    fd = FX.fe_field(run, sweep, point)
    m, u = fd["m"], fd["u"]
    assert [int(x["node_id"]) for x in rows] == m.node_ids.tolist()       # deck ids, every node, deck order
    assert not any("stress" in k or "strain" in k for k in rows[0])
    t = np.radians(th)
    for c, name in enumerate(("ux", "uy", "uz")):
        z = u[:, c]
        for col, ref in (("re", z.real), ("im", z.imag), ("abs", np.abs(z)), ("inst", FL.instantaneous(z, t))):
            got = np.array([_num(x[f"{name}_{col}"]) for x in rows])
            assert np.array_equal(got, ref), (name, col)                 # 17 significant digits: exact
        ph = np.array([_num(x[f"{name}_phase_deg"]) for x in rows])
        ref = FL.phase_deg(z)
        assert np.array_equal(np.isnan(ph), np.isnan(ref)) and np.array_equal(ph[~np.isnan(ph)], ref[~np.isnan(ref)])
        if point.startswith("mode"):
            assert np.all(z.imag == 0)
    xyz = np.array([[float(x["x"]), float(x["y"]), float(x["z"])] for x in rows])
    assert np.array_equal(xyz, m.xyz)


@need_fe
@pytest.mark.parametrize("run,spec,cell", [("agard445_6_A", A0, 23), ("agard445_6_B", B0, 25)])
def test_e2_vtu_exact_quadratic_cells_and_deck_ids(xdir, run, spec, cell):
    from gui import fe_export as FX
    r = X.export({"run": run, "sweep": SWEEPS[1], "kind": "fe_nodes", "format": "vtu", "point": "crit", "theta_deg": 0})
    root = ET.parse(xdir / r["file"]).getroot()
    piece = root.find("UnstructuredGrid/Piece")
    arr = {a.get("Name"): a for a in root.iter("DataArray")}
    m = FEM.load({"spec": spec})
    fam = "quad8" if cell == 23 else "hex20"
    conn = np.array(arr["connectivity"].text.split(), int)
    off = np.array(arr["offsets"].text.split(), int)
    types = np.array(arr["types"].text.split(), int)
    d = m.families[fam]
    assert set(types) == {cell} and len(types) == len(d["ids"]) == int(piece.get("NumberOfCells"))
    assert np.array_equal(conn.reshape(len(types), -1), d["conn"]) and np.array_equal(off, np.arange(1, len(types) + 1) * d["conn"].shape[1])
    assert np.array_equal(np.array(arr["deck_node_id"].text.split(), int), m.node_ids)
    assert np.array_equal(np.array(arr["deck_element_id"].text.split(), int), np.asarray(d["ids"]))
    pts = np.array(root.find("UnstructuredGrid/Piece/Points/DataArray").text.split(), float).reshape(-1, 3)
    assert np.array_equal(pts, m.xyz)
    fd = FX.fe_field(run, SWEEPS[1], "crit")
    ure = np.array(arr["u_re"].text.split(), float).reshape(-1, 3)
    assert np.array_equal(ure, fd["u"].real)
    fdata = {a.get("Name"): json.loads(a.text) for a in root.find("UnstructuredGrid/FieldData")}
    assert not [k for k in X.REQUIRED if k not in fdata] and "VTK_QUADRATIC" in fdata["vtk_cells"]


@need_fe
def test_e4_selected_nodes_and_element_table(xdir):
    from gui import fe_export as FX
    run, sweep = "agard445_6_B", SWEEPS[0]
    fd = FX.fe_field(run, sweep, "crit")
    m = fd["m"]
    ids = [int(m.node_ids[5]), int(m.node_ids[500]), int(m.node_ids[-1])]
    r = X.export({"run": run, "sweep": sweep, "kind": "fe_nodes", "format": "csv", "point": "crit", "theta_deg": 0, "nodes": ids})
    md, rows = _csv(r["content"])
    assert [int(x["node_id"]) for x in rows] == ids and md["selection"]["nodes"] == 3
    full = _csv(X.export({"run": run, "sweep": sweep, "kind": "fe_nodes", "format": "csv", "point": "crit", "theta_deg": 0})["content"] or
                (xdir / sorted(xdir.iterdir())[-1].name).read_text(encoding="utf-8"))[1]
    byid = {int(x["node_id"]): x for x in full}
    for x in rows:                                                       # the same columns and values as the full export
        assert x == byid[int(x["node_id"])]
    r = X.export({"run": run, "sweep": sweep, "kind": "fe_nodes", "format": "vtu", "point": "crit", "theta_deg": 0, "nodes": ids})
    types = [a for a in ET.fromstring(r["content"]).iter("DataArray") if a.get("Name") == "types"][0].text.split()
    assert types == ["1", "1", "1"]
    r = X.export({"run": run, "sweep": sweep, "kind": "fe_elements", "format": "csv", "point": "crit", "theta_deg": 0})
    md, rows = _csv(r["content"] or (xdir / r["file"]).read_text(encoding="utf-8"))
    assert "display aggregate" in md["aggregate"] and len(rows) == len(m.families["hex20"]["ids"])
    e0 = rows[0]
    nodes = [int(v) for v in e0["nodes"].split()]
    assert len(nodes) == 20 and int(e0["element_id"]) == int(m.families["hex20"]["ids"][0])
    um = fd["u"][m.index(nodes)].mean(axis=0)
    assert float(e0["ux_mean_re"]) == um[0].real and float(e0["uz_mean_im"]) == um[2].imag


@need_fe
def test_e5_refusals():
    with pytest.raises(P.PostError) as ei:                               # R has no FE mesh
        X.export({"run": "agard445_6_R", "sweep": SWEEPS[0], "kind": "fe_nodes", "format": "csv", "point": "crit"})
    assert ei.value.code == "FIELD_UNAVAILABLE"
    for body, code in (({"kind": "fe_elements", "format": "vtu"}, "EXPORT_FORMAT"), ({"kind": "fe_nodes", "format": "vtp"}, "EXPORT_FORMAT"),
                       ({"kind": "fe_nodes", "format": "csv", "nodes": []}, "EXPORT_SELECTION"),
                       ({"kind": "fe_nodes", "format": "csv", "nodes": ["x"]}, "EXPORT_SELECTION"),
                       ({"kind": "fe_nodes", "format": "csv", "point": "mode999"}, "FIELD_UNAVAILABLE")):
        with pytest.raises(P.PostError) as ei:
            X.export(dict({"run": "agard445_6_A", "sweep": SWEEPS[0], "point": "crit"}, **body))
        assert ei.value.code == code, body


# ------------------------------------------------------------------------------------------------ X1-X4
@pytest.fixture()
def ws(tmp_path, monkeypatch):
    w = tmp_path / "ws"
    w.mkdir()
    monkeypatch.setattr(WS, "WORKSPACE", w)
    return w


def test_x1_x4_contents_classes_and_status():
    e = {x["id"]: x for x in XL.catalog()["examples"]}
    ag = e["agard445_6"]["contents"]
    assert ag["class"] == "complete" and {r["id"] for r in ag["runs"]} == {"agard445_6_R", "agard445_6_A", "agard445_6_B"}
    assert all(s["result"] and s["location"] == "application" for r in ag["runs"] for s in r["sweeps"])
    for k in ("parametric/cantilever_beam", "parametric/rectangular_plate"):
        assert e[k]["contents"]["class"] == "structural_only"
    for k in ("pazy", "bscw"):
        assert e[k]["contents"]["class"] == "local_only" and not e[k]["copyable"]
    assert "NOT VALIDATED" in e["goland_wing"]["status"]["aeroelastic_validation"]
    gl = e["goland_wing"]["contents"]
    assert {r["id"] for r in gl["runs"]} == {"goland_S1_baseline", "goland_S1_r2"}
    for r in gl["runs"]:                                                 # results, if present, are local (not distributed)
        assert all(s["location"] in (None, "local_work") for s in r["sweeps"])


def test_x2_copy_as_new_folder_and_modification_detection(ws):
    a = XL.copy("goland_wing")
    assert a["status"] == "copied"
    c = {x["id"]: x for x in XL.catalog()["examples"]}["goland_wing"]["copy"]
    assert c["modified"] is False and c["contents"]["class"] == "case_without_results"   # output goes into the copy
    dst = ws / "work" / "examples" / "goland_wing"
    readme = dst / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8") + "\nuser note\n", encoding="utf-8")
    (dst / "output").mkdir(exist_ok=True)
    (dst / "output" / "x.txt").write_text("result", encoding="utf-8")     # results never count as a modification
    before = {p: p.read_bytes() for p in dst.rglob("*") if p.is_file()}
    c = {x["id"]: x for x in XL.catalog()["examples"]}["goland_wing"]["copy"]
    assert c["modified"] is True
    assert XL.copy("goland_wing")["status"] == "exists"                  # never replaced
    b = XL.copy("goland_wing", new_folder=True)
    assert b["status"] == "copied" and b["dir"] == "work/examples/goland_wing-2"
    assert {p: p.read_bytes() for p in dst.rglob("*") if p.is_file()} == before   # the modified copy untouched
    ids = XL.copied_runs()
    assert {"goland_S1_baseline", "goland_S1_r2", "goland_S1_baseline-2", "goland_S1_r2-2"} == set(ids)
    run = json.loads(ids["goland_S1_baseline-2"].read_text(encoding="utf-8"))
    out = (ids["goland_S1_baseline-2"].parent / run["output"]["dir"]).resolve()
    assert out == (ws / "work" / "examples" / "goland_wing-2" / "output" / "goland_S1_baseline-2").resolve()
    e = {x["id"]: x for x in XL.catalog()["examples"]}["goland_wing"]
    assert [o["dir"] for o in e["other_copies"]] == ["work/examples/goland_wing-2"] and e["other_copies"][0]["modified"] is False
    assert XL.copy("goland_wing", new_folder=True)["dir"] == "work/examples/goland_wing-3"
    assert D.family("goland_S1_baseline-2", "benchmark") == "example"
    st, body = srv.route("POST", "/api/examples/copy", {"id": "goland_wing", "new_folder": True}, None)
    assert st == 200 and body["dir"] == "work/examples/goland_wing-4"


def test_x2_x3_new_folder_refusals_and_no_computation(ws):
    with pytest.raises(XL.ExampleError):
        XL.copy("pazy", new_folder=True)
    with pytest.raises(XL.ExampleError):
        XL.copy("agard445_6", new_folder=True)
    XL.copy("goland_wing")
    rp = ws / "work" / "examples" / "goland_wing"
    assert not (rp / "output").exists()                                   # copying computes nothing
