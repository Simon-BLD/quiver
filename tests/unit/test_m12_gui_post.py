"""M12 GUI postprocessing backend: API routes, disabled-field reasons and the P6 export contract (oracles O6.1-O6.4).

Exports are redirected to a temporary folder. Round trips use readers independent of the writers: the csv module,
xml.etree.ElementTree for .vtp, a PNG chunk walk and ElementTree for SVG.
"""
from __future__ import annotations

import base64
import csv
import io
import json
import struct
import sys
import zlib
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "tools", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from gui import post as P  # noqa: E402
from gui import post_export as X  # noqa: E402
from gui import server as srv  # noqa: E402

R = ("agard445_6_R", "sweep_tp3_M0p499")


@pytest.fixture(autouse=True)
def tmp_exports(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "export_dir", lambda: tmp_path)
    return tmp_path


def _route(method, path, body=None):
    return srv.route(method, path, body, None)


def test_routes_answer_and_refuse_with_reasons():
    st, av = _route("GET", f"/api/post/availability/{R[0]}/{R[1]}")
    assert st == 200 and av["fields"]["P3"]["available"] and av["fields"]["P4a"]["available"]
    assert [g["gate"] for g in av["gates"]] == ["G1", "G2", "G3", "G4", "G5"]
    st, av = _route("GET", "/api/post/availability/synthetic_plate/vg_M0p5")
    assert st == 200 and not av["fields"]["P3"]["available"] and "no stored Delta c_p table" in av["fields"]["P3"]["reason"]
    assert "P7 deferred" in av["fields"]["P3"]["other_points"]
    st, av = _route("GET", "/api/post/availability/agard445_6_B/sweep_tp2_M0p678")       # M12.1: G2 FAIL, route G2-RB
    assert av["fields"]["P3"]["available"] and av["basis_route"].startswith("G2-RB")
    assert [g["gate"] for g in av["gates"]][:3] == ["G1", "G2", "G2-RB"] and not av["gates"][1]["ok"]
    st, f = _route("GET", f"/api/post/field/{R[0]}/{R[1]}/b0:20")
    assert st == 200 and f["available"] and f["labels"]["oi27"].startswith("OI-27")
    st, f = _route("GET", f"/api/post/field/{R[0]}/{R[1]}/mode2")
    assert f["available"] and "per unit modal coordinate" in f["normalisation"]
    st, pr = _route("GET", f"/api/post/pressure/{R[0]}/{R[1]}")
    assert pr["available"] and len(pr["phase_deg"]) == 2048
    st, d = _route("GET", f"/api/post/diagnostics/{R[0]}/{R[1]}")
    assert st == 200 and d["pairs"]
    with pytest.raises(P.PostError):
        _route("GET", f"/api/post/field/{R[0]}/{R[1]}/b99:0")
    assert srv.API_VERSION == "m13"
    json.dumps(pr, allow_nan=False)                                    # the server refuses non-finite payloads
    json.dumps(_route("GET", f"/api/post/work/{R[0]}/{R[1]}")[1], allow_nan=False)
    json.dumps(d, allow_nan=False)


def _csv(text):
    meta, rows = {}, []
    lines = text.splitlines()
    body = [ln for ln in lines if not ln.startswith("# ")]
    for ln in lines:
        if ln.startswith("# "):
            k, v = ln[2:].split(": ", 1)
            meta[k] = json.loads(v)
    rows = list(csv.reader(io.StringIO("\n".join(body))))
    return meta, rows[0], rows[1:]


def test_O6_1_csv_round_trip_and_O6_4_metadata(tmp_exports):
    r = X.export({"run": R[0], "sweep": R[1], "kind": "pressure", "format": "csv", "theta_deg": 45})
    meta, head, rows = _csv((tmp_exports / r["file"]).read_text(encoding="utf-8"))
    assert all(k in meta for k in X.REQUIRED) and meta["phase_theta_deg"] == 45
    assert meta["validation_status"]["class"] == "benchmark_validation" and meta["k_rel_diff"] <= 1e-5
    assert any("not experimental validation" in s for s in meta["scope_labels"]) and any(s.startswith("OI-27") for s in meta["scope_labels"])
    assert meta["provenance"]["dcp_table_sha256"] == P.dcp_table()["sha256"] and meta["source_revision"]["src_tree_sha256"]
    assert "SR-006" in meta["source_revision"]["approved_chain"]
    pr = P.pressure(*R)
    col = {h: [row[i] for row in rows] for i, h in enumerate(head)}
    assert [float(v) for v in col["dcp_re"]] == pr["re"] and [float(v) for v in col["dcp_im"]] == pr["im"]
    th = np.radians(45)
    inst = np.array(pr["re"]) * np.cos(th) - np.array(pr["im"]) * np.sin(th)
    assert np.array_equal(np.array([float(v) for v in col["dcp_inst"]]), inst)
    assert len(rows) == 2048 and "mode6_re" in head


def test_metadata_k_point_is_separate_from_k_crit():
    """M12 review R4 F1: k_crit is always the critical k; k_point / V_m_s belong to the exported point."""
    cx = P.ctx(*R)
    k_c = float(cx.a["pk_crit_k"][cx.crit_index()])
    md = X.metadata(*R, quantity="q", component="c", representation="re", units="u", normalisation="N1", point="b0:20")
    pt = cx.point("b0:20")
    assert md["k_crit"] == k_c and md["k_point"] == pt["k"] and md["V_m_s"] == pt["V"] and md["k_point"] != k_c
    mc = X.metadata(*R, quantity="q", component="c", representation="re", units="u", normalisation="N1")
    assert mc["k_point"] == mc["k_crit"] == k_c


def test_O6_2_vtp_round_trip(tmp_exports):
    r = X.export({"run": R[0], "sweep": R[1], "kind": "work", "format": "vtp"})
    root = ET.parse(tmp_exports / r["file"]).getroot()
    fd = {a.get("Name"): json.loads(a.text) for a in root.iter("Array")}
    assert all(k in fd for k in X.REQUIRED) and fd["component"] == "W_p"
    piece = root.find("PolyData/Piece")
    npts, npol = int(piece.get("NumberOfPoints")), int(piece.get("NumberOfPolys"))
    pts = np.array(piece.find("Points/DataArray").text.split(), float).reshape(npts, 3)
    geo = P.D.geometry(R[0])
    assert np.array_equal(pts, np.asarray(geo["aero"]["nodes"], float)) and npol == 2048
    cd = {a.get("Name"): np.array(a.text.split(), float) for a in piece.find("CellData")}
    w = P.work(*R)["panel"]
    assert np.array_equal(cd["W_p"], np.array(w["W_p"])) and abs(cd["W_p"].sum()) <= 1e-3 * np.abs(cd["W_p"]).sum()
    conn = np.array(piece.find("Polys/DataArray[@Name='connectivity']").text.split(), int)
    assert np.array_equal(conn.reshape(-1, 4), np.asarray(geo["aero"]["panels"], int))
    r2 = X.export({"run": R[0], "sweep": R[1], "kind": "displacement_interface", "format": "vtp", "point": "crit"})
    p2 = ET.parse(tmp_exports / r2["file"]).getroot().find("PolyData/Piece")
    pd = {a.get("Name"): np.array(a.text.split(), float) for a in p2.find("PointData")}
    assert np.max(pd["w_abs"]) == pytest.approx(1.0, rel=1e-15)              # N1


def _png(w=4, h=3):
    raw = b"".join(b"\x00" + bytes([200, 100, 50] * w) for _ in range(h))

    def ch(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw)) + ch(b"IEND", b"")


def test_O6_3_png_and_svg_metadata(tmp_exports):
    data = "data:image/png;base64," + base64.b64encode(_png()).decode()
    r = X.image({"run": R[0], "sweep": R[1], "format": "png", "data": data, "name": "vg", "quantity": "damping g",
                 "units": "-", "colour_map": {"palette": "viridis"}})
    png = (tmp_exports / r["file"]).read_bytes()
    md = json.loads(X.png_text(png)["Quiver-metadata"])
    assert all(k in md for k in X.REQUIRED) and md["quantity"] == "damping g" and md["colour_map"] == {"palette": "viridis"}
    i = 8                                                                   # every chunk CRC valid (independent walk)
    while i < len(png):
        n = struct.unpack(">I", png[i:i + 4])[0]
        assert struct.unpack(">I", png[i + 8 + n:i + 12 + n])[0] == zlib.crc32(png[i + 4:i + 8 + n]) & 0xFFFFFFFF
        i += 12 + n
    r = X.image({"run": R[0], "sweep": R[1], "format": "svg", "data": '<svg width="10" height="10"><rect width="5" height="5"/></svg>',
                 "name": "rootlocus", "quantity": "root locus"})
    root = ET.parse(tmp_exports / r["file"]).getroot()
    ns = "{http://www.w3.org/2000/svg}"
    md = json.loads(root.find(f"{ns}metadata").text)
    assert all(k in md for k in X.REQUIRED) and root.find(f"{ns}title").text == "root locus"
    with pytest.raises(X.ExportError):
        X.image({"run": R[0], "sweep": R[1], "format": "png", "data": base64.b64encode(b"GIF89a").decode()})


def test_exports_refuse_unavailable_fields_and_bad_formats():
    with pytest.raises(X.ExportError, match="Delta c_p table"):                           # A: OI-70 A1, B: G2-RB
        X.export({"run": "synthetic_plate", "sweep": "vg_M0p5", "kind": "pressure", "format": "csv"})
    with pytest.raises(X.ExportError, match="P7"):
        X.export({"run": R[0], "sweep": R[1], "kind": "pressure", "format": "csv", "point": "b0:5"})
    with pytest.raises(X.ExportError):
        X.export({"run": R[0], "sweep": R[1], "kind": "diagnostics", "format": "vtp"})
    with pytest.raises(X.ExportError):
        X.export({"run": R[0], "sweep": R[1], "kind": "stress", "format": "csv"})


def test_sweep_work_and_diagnostics_csv(tmp_exports):
    r = X.export({"run": "synthetic_plate", "sweep": "vg_M0p5", "kind": "sweep_work", "format": "csv"})
    meta, head, rows = _csv((tmp_exports / r["file"]).read_text(encoding="utf-8"))
    assert meta["validation_status"]["class"] == "synthetic_demo" and "g = 0" in meta["note"]
    assert "identity_residual_rel" in head and meta["identity_max_rel"] <= 1e-8
    r = X.export({"run": R[0], "sweep": R[1], "kind": "diagnostics", "format": "csv"})
    meta, head, rows = _csv((tmp_exports / r["file"]).read_text(encoding="utf-8"))
    assert "B1B2_mac" in head and "identifies" in meta["note"]


def test_existing_labels_unchanged():
    """M12 must keep the M9.5 deviations and the scope labels (acceptance criterion 3)."""
    st = P.D.status()
    ids = [d["id"] for d in st["deviations"]]
    assert ids == ["DEV-1", "DEV-2", "DEV-5b"]
    a, meta = P.D._read(P.D.results_path("agard445_6_A", "sweep_tp3_M0p499"))
    assert [d["id"] for d in P.D.classify("agard445_6_A", "sweep_tp3_M0p499", meta)["deviations"]] == ["DEV-1"]
    lab = P.labels(P.ctx("agard445_6_A", "sweep_tp3_M0p499"))
    assert [d["id"] for d in lab["deviations"]] == ["DEV-1"] and "DEV-5b" in lab["project_deviations"]
