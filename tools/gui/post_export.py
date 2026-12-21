"""M12 P6 exports of postprocessed fields and figures (docs/m12_preregistration.md section 6).

Formats: CSV (comment header + one row per point / panel), VTK XML PolyData .vtp (ASCII; full metadata in an XML
comment and as FieldData string arrays), PNG (metadata in tEXt chunks) and SVG (metadata in <metadata>). Files are
written to the WORKSPACE folder work/exports/ (M10.4 writable subtree; Git-excluded) and returned for download. Nothing
is written to results/ or data/. Every export carries the metadata contract of the pre-registration (REQUIRED).
"""
from __future__ import annotations

import base64
import csv
import io
import json
import re
import struct
import time
import zlib
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from gui import data as D
from gui import post as P

EXPORT_DIR_REL = "work/exports"
REQUIRED = ("quantity", "component", "representation", "units", "normalisation", "run", "sweep", "case_id", "model",
            "mach", "rho_kg_m3", "point", "V_m_s", "k_point", "k_crit", "k_f_table", "k_rel_diff", "phase_theta_deg",
            "source_revision", "provenance", "validation_status", "scope_labels", "generator", "created_utc")
KINDS = ("pressure", "work", "displacement_interface", "displacement_aero", "sweep_work", "diagnostics", "fe_nodes", "fe_elements")
MAX_IMAGE_BYTES = 3 * 1024 * 1024


class ExportError(D.GuiDataError):
    pass


def export_dir() -> Path:
    d = D.WS.WORKSPACE / EXPORT_DIR_REL
    d.mkdir(parents=True, exist_ok=True)
    return d


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)[:120]


def _write(name: str, data: bytes) -> dict:
    d = export_dir()
    stamp = time.strftime("%Y%m%dT%H%M%S")
    p = d / f"{stamp}_{_safe(name)}"
    n = 1
    while p.exists():                                              # never overwrite
        p = d / f"{stamp}_{n}_{_safe(name)}"; n += 1
    p.write_bytes(data)
    return {"file": p.name, "folder": EXPORT_DIR_REL, "path": str(p), "bytes": len(data)}


def metadata(run_id: str, sweep_id: str, *, quantity: str, component: str, representation: str, units: str,
             normalisation: str, point: str = "crit", theta_deg: float | None = None, table: bool = False,
             extra: dict | None = None) -> dict:
    cx = P.ctx(run_id, sweep_id)
    lab = P.labels(cx)
    k_crit = k_point = k_f = k_rel = None
    V = None
    ic = cx.crit_index()
    if ic is not None:                          # k_crit is always the critical point's k (M12 review R4 F1)
        k_crit = float(cx.a["pk_crit_k"][ic])
    if point == "crit" and ic is not None:
        V, k_point = float(cx.a["pk_crit_V"][ic]), k_crit
    elif point and point.startswith("b"):       # V_m_s / k_point belong to the exported point
        pt = cx.point(point)
        V, k_point = pt["V"], pt["k"]
    if table:
        G = P.gates_of(run_id, sweep_id)
        g3 = next((g for g in G["gates"] if g["gate"] == "G3"), None)
        if g3:
            k_f, k_rel = g3["k_f"], g3["rel_diff"]
    prov = P.provenance(cx, table=table, route=P.gates_of(run_id, sweep_id).get("dcp_route") if table else None)
    scope = [lab["not_validation"], lab["oi27"]] + [f"{d['id']}: {d['title']}" for d in lab["deviations"]] + \
            [f"project deviations recorded: {', '.join(lab['project_deviations'])}"]
    md = {"quantity": quantity, "component": component, "representation": representation, "units": units,
          "normalisation": normalisation, "run": run_id, "sweep": sweep_id,
          "case_id": cx.meta.get("case", {}).get("id") or cx.meta.get("case", {}).get("path"), "model": cx.model,
          "mach": cx.mach, "rho_kg_m3": cx.rho, "point": point, "V_m_s": V, "k_point": k_point, "k_crit": k_crit, "k_f_table": k_f,
          "k_rel_diff": k_rel, "phase_theta_deg": theta_deg,
          "source_revision": {"git_commit": prov["git_commit"], "src_tree_sha256": prov["src_tree_sha256"],
                              "approved_chain": prov["source_revisions"]},
          "provenance": {k: v for k, v in prov.items() if k not in ("git_commit", "src_tree_sha256", "source_revisions")},
          "validation_status": {"class": lab["classification"], "label": lab["classification_label"]},
          "scope_labels": scope, "generator": "Quiver M12 postprocessing (tools/gui/post_export.py; src/agard_flutter/postproc SR-006)",
          "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "conventions": "SI; x aft, y outboard, z up; e^{+i omega t}; instantaneous = Re[z e^{i theta}]; phase in "
                         "(-180, 180] deg, positive = lead; unit modal mass (Phi^T M Phi = I kg)"}
    if table:
        G = P.gates_of(run_id, sweep_id)
        md["basis_route"] = G.get("basis_route")
        if G.get("basis_label"):                                 # OI-70 amendment A1 / route G2-RB (post-observation)
            md["scope_labels"].append(G["basis_label"])
        elif G.get("basis_route", "") and G["basis_route"].startswith("G2-E"):
            md["scope_labels"].append("basis equivalence by G2-E (OI-70, docs/m12_oi70_preregistration.md), not basis identity; "
                                      "the original gate G2 failed")
    if extra:
        md.update(extra)
    missing = [k for k in REQUIRED if k not in md]
    if missing:
        raise ExportError("EXPORT_METADATA_INCOMPLETE", f"missing metadata {missing}")
    return md


# ------------------------------------------------------------------------------------------------ tabular / geometry
def _num(v) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    return repr(float(v)) if not isinstance(v, (int, np.integer)) else str(int(v))


def to_csv(md: dict, columns: dict) -> bytes:
    """'# key: value' header lines (JSON values), then a header row and one row per entry (17 significant digits)."""
    buf = io.StringIO()
    for k, v in md.items():
        buf.write(f"# {k}: {json.dumps(v, ensure_ascii=False)}\n")
    w = csv.writer(buf, lineterminator="\n")
    names = list(columns)
    w.writerow(names)
    n = len(next(iter(columns.values())))
    for i in range(n):
        w.writerow([columns[c][i] if isinstance(columns[c][i], str) else _num(columns[c][i]) for c in names])
    return buf.getvalue().encode("utf-8")


def to_vtp(md: dict, points: np.ndarray, polys: list | None, verts: bool, point_data: dict, cell_data: dict) -> bytes:
    """VTK XML PolyData, ASCII. Metadata as an XML comment (JSON) and as FieldData string arrays (key = value)."""
    P_ = np.asarray(points, float)
    out = ['<?xml version="1.0"?>',
           "<!-- Quiver M12 export metadata (JSON):\n" + json.dumps(md, indent=1).replace("--", "- -") + "\n-->",
           '<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian">', "<PolyData>", "<FieldData>"]
    for k, v in md.items():
        s = escape(json.dumps(v, ensure_ascii=False))
        out.append(f'<Array type="String" Name="{escape(k)}" NumberOfTuples="1" format="ascii">{s}</Array>')
    out.append("</FieldData>")
    ncell = len(polys) if polys is not None else (len(P_) if verts else 0)
    out.append(f'<Piece NumberOfPoints="{len(P_)}" NumberOfVerts="{len(P_) if verts else 0}" NumberOfLines="0" '
               f'NumberOfStrips="0" NumberOfPolys="{len(polys) if polys is not None else 0}">')
    out.append('<Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">')
    out.append(" ".join(repr(float(x)) for x in P_.ravel()))
    out.append("</DataArray></Points>")

    def arrays(tag, data):
        out.append(f"<{tag}>")
        for name, vals in data.items():
            v = np.asarray(vals, float)
            out.append(f'<DataArray type="Float64" Name="{escape(name)}" format="ascii">')
            out.append(" ".join("nan" if not np.isfinite(x) else repr(float(x)) for x in v))
            out.append("</DataArray>")
        out.append(f"</{tag}>")
    arrays("PointData", point_data)
    arrays("CellData", cell_data)
    if verts:
        out.append('<Verts><DataArray type="Int64" Name="connectivity" format="ascii">' + " ".join(map(str, range(len(P_)))) +
                   '</DataArray><DataArray type="Int64" Name="offsets" format="ascii">' + " ".join(map(str, range(1, len(P_) + 1))) +
                   "</DataArray></Verts>")
    if polys is not None:
        conn, off, o = [], [], 0
        for pl in polys:
            conn += [int(i) for i in pl]; o += len(pl); off.append(o)
        out.append('<Polys><DataArray type="Int64" Name="connectivity" format="ascii">' + " ".join(map(str, conn)) +
                   '</DataArray><DataArray type="Int64" Name="offsets" format="ascii">' + " ".join(map(str, off)) +
                   "</DataArray></Polys>")
    out += ["</Piece>", "</PolyData>", "</VTKFile>", ""]
    assert ncell >= 0
    return "\n".join(out).encode("utf-8")


def _inst(re_, im_, theta_deg):
    th = np.radians(theta_deg or 0.0)
    return np.asarray(re_, float) * np.cos(th) - np.asarray(im_, float) * np.sin(th)


def export(body: dict) -> dict:
    """POST /api/post/export {run, sweep, kind, format: csv|vtp, point, theta_deg}."""
    run, sweep = str(body.get("run", "")), str(body.get("sweep", ""))
    kind, fmt = str(body.get("kind", "")), str(body.get("format", ""))
    point = str(body.get("point", "crit"))
    theta = float(body.get("theta_deg") or 0.0)
    if kind not in KINDS:
        raise ExportError("EXPORT_KIND", f"kind must be one of {KINDS}")
    if kind.startswith("fe_"):                                     # M13: FE-mesh fields (tools/gui/fe_export.py)
        from gui import fe_export as FX
        return FX.export(body, metadata, to_csv, _write)
    if fmt not in ("csv", "vtp") or (fmt == "vtp" and kind in ("sweep_work", "diagnostics")):
        raise ExportError("EXPORT_FORMAT", f"format {fmt!r} not available for {kind!r} (VTK only for spatial fields)")
    cx = P.ctx(run, sweep)
    geo = D.geometry(run)
    aero = geo["aero"]
    nodes = np.asarray(aero["nodes"], float)
    panels = np.asarray(aero["panels"], int)
    cen = nodes[panels].mean(axis=1)
    if kind == "pressure":
        pr = P.pressure(run, sweep, point)
        if not pr["available"]:
            raise ExportError("FIELD_UNAVAILABLE", pr["reason"])
        md = metadata(run, sweep, quantity=pr["quantity"], component="Delta c_p", representation="re, im, abs, phase_deg, inst(theta)",
                      units=pr["units"], normalisation=pr["normalisation"], point=point, theta_deg=theta, table=True,
                      extra={"gates": pr["gates"], "modal_columns": "mode<i>_re / _im: per unit modal coordinate [1/m] (result basis)"})
        cols = {"panel": list(range(len(panels))), "panel_key": aero["panel_key"], "x_c": cen[:, 0], "y_c": cen[:, 1], "z_c": cen[:, 2],
                "area_m2": aero["area"], "dcp_re": pr["re"], "dcp_im": pr["im"], "dcp_abs": pr["abs"], "dcp_phase_deg": pr["phase_deg"],
                "dcp_inst": _inst(pr["re"], pr["im"], theta)}
        for m in pr["modal"]:
            cols[f"mode{m['mode']}_re"], cols[f"mode{m['mode']}_im"] = m["re"], m["im"]
        cell = {k: v for k, v in cols.items() if k not in ("panel", "panel_key", "x_c", "y_c", "z_c")}
        data = to_csv(md, cols) if fmt == "csv" else to_vtp(md, nodes, panels.tolist(), False, {}, cell)
    elif kind == "work":
        w = P.work(run, sweep)
        pn = w["panel"]
        if not pn["available"]:
            raise ExportError("FIELD_UNAVAILABLE", pn["reason"])
        md = metadata(run, sweep, quantity="aerodynamic work per cycle on each panel (by the air on the structure; > 0 destabilising)",
                      component="W_p", representation="W_p, W_p / A_p, W_p / sum|W_p|", units=pn["W_p_units"], normalisation="N1",
                      point="crit", table=True, extra={"gates": pn["gates"], "sum_W": pn["sum_W"], "sum_abs_W": pn["sum_abs_W"]})
        cols = {"panel": list(range(len(panels))), "panel_key": aero["panel_key"], "x_c": cen[:, 0], "y_c": cen[:, 1], "z_c": cen[:, 2],
                "area_m2": aero["area"], "W_p": pn["W_p"], "W_density": pn["density"], "W_fraction": pn["fraction"]}
        cell = {k: v for k, v in cols.items() if k not in ("panel", "panel_key", "x_c", "y_c", "z_c")}
        data = to_csv(md, cols) if fmt == "csv" else to_vtp(md, nodes, panels.tolist(), False, {}, cell)
    elif kind in ("displacement_interface", "displacement_aero"):
        f = P.field(run, sweep, point)
        if not f["available"]:
            raise ExportError("FIELD_UNAVAILABLE", f["reason"])
        comps = ("w", "dw_dx", "dw_dy") if kind == "displacement_interface" else ("w_aero",)
        md = metadata(run, sweep, quantity="displacement (complex amplitude)", component=", ".join(comps),
                      representation="re, im, abs, phase_deg, inst(theta)", units={c: f["components"][c]["units"] for c in comps},
                      normalisation=f["normalisation"], point=point, theta_deg=theta,
                      extra={"location": {c: f["location"][c] for c in comps}, "magnification": "none (physical values)"})
        pts = np.asarray(geo["interface"]["xyz"], float) if kind == "displacement_interface" else nodes
        cols = {"point": list(range(len(pts))), "x": pts[:, 0], "y": pts[:, 1], "z": pts[:, 2]}
        if kind == "displacement_interface":
            cols["point_id"] = geo["interface"]["point_id"]
        for c in comps:
            z = f["components"][c]
            cols.update({f"{c}_re": z["re"], f"{c}_im": z["im"], f"{c}_abs": z["abs"], f"{c}_phase_deg": z["phase_deg"],
                         f"{c}_inst": _inst(z["re"], z["im"], theta)})
        pdat = {k: v for k, v in cols.items() if k not in ("point", "x", "y", "z", "point_id")}
        data = to_csv(md, cols) if fmt == "csv" else (
            to_vtp(md, pts, None, True, pdat, {}) if kind == "displacement_interface" else to_vtp(md, pts, panels.tolist(), False, pdat, {}))
    elif kind == "sweep_work":
        sw = P.work(run, sweep)["sweep_work"]
        md = metadata(run, sweep, quantity="generalised aerodynamic work per cycle along the sweep (p-k harmonic approximation)",
                      component="W, W_i", representation="value", units=sw["units"], normalisation="N1", point="all valid p-k points",
                      extra={"note": sw["note"], "identity_max_rel": sw["identity_max_rel"], "interpolation": sw["interpolation"]})
        V = sw["V"]
        cols = {"branch": [], "V_m_s": [], "W": [], "identity_residual_rel": []}
        for i_m, m in enumerate(sw["mode_id"]):
            cols[f"W_mode{m}"] = []
        for r, row in enumerate(sw["W"]):
            for i, Vi in enumerate(V):
                cols["branch"].append(r + 1); cols["V_m_s"].append(Vi); cols["W"].append(row[i])
                cols["identity_residual_rel"].append(sw["identity_residual_rel"][r][i])
                for i_m, m in enumerate(sw["mode_id"]):
                    cols[f"W_mode{m}"].append(sw["W_modal"][r][i][i_m])
        data = to_csv(md, cols)
    else:
        dg = P.diagnostics(run, sweep)
        res = D.results(run, sweep)
        md = metadata(run, sweep, quantity="p-k diagnostics (participation, root locus, pair metrics)", component="all branches",
                      representation="value", units={"p": "1/s", "f": "Hz", "participation": "-", "df/delta/MAC": "-"},
                      normalisation="participation |x_i|^2 / ||x||^2 (unit modal mass)", point="all p-k points",
                      extra={"note": dg["note"], "thresholds": dg["thresholds"]})
        cols = {"branch": [], "V_m_s": [], "p_re": [], "p_im": [], "f_hz": [], "g": [], "valid_oscillatory": []}
        for m in dg["mode_id"]:
            cols[f"participation_mode{m}"] = []
        for r, b in enumerate(res["branches"]):
            for i, Vi in enumerate(dg["V"]):
                cols["branch"].append(r + 1); cols["V_m_s"].append(Vi)
                cols["p_re"].append(b["p"]["re"][i]); cols["p_im"].append(b["p"]["im"][i])
                cols["f_hz"].append(b["f_hz"][i]); cols["g"].append(b["g"][i])
                cols["valid_oscillatory"].append(1 if dg["root_locus"]["osc_re"][r][i] is not None else 0)
                for j, m in enumerate(dg["mode_id"]):
                    cols[f"participation_mode{m}"].append(dg["participation"][r][i][j])
        for pr_ in dg["pairs"]:
            tag = f"B{pr_['a'] + 1}B{pr_['b'] + 1}"
            for key in ("df", "delta", "mac"):
                cols[f"{tag}_{key}"] = [pr_[key][i] for _r in range(len(res["branches"])) for i in range(len(dg["V"]))]
        data = to_csv(md, cols)
    name = f"{run}__{sweep}__{kind}.{fmt}"
    out = _write(name, data)
    out.update({"metadata": md, "content": data.decode("utf-8") if len(data) <= 8 * 1024 * 1024 else None,
                "mime": "text/csv" if fmt == "csv" else "application/xml"})
    return out


# ------------------------------------------------------------------------------------------------ images
def _png_with_text(png: bytes, md: dict) -> bytes:
    if png[:8] != b"\x89PNG\r\n\x1a\n":
        raise ExportError("BAD_PNG", "not a PNG image")
    ihdr_end = 8 + 4 + 4 + struct.unpack(">I", png[8:12])[0] + 4

    def chunk(key: str, text: str) -> bytes:
        body = b"tEXt" + key.encode("latin-1") + b"\x00" + text.encode("latin-1", "replace")
        return struct.pack(">I", len(body) - 4) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    extra = chunk("Quiver-metadata", json.dumps(md, ensure_ascii=True)) + chunk("Description", md.get("quantity", ""))
    return png[:ihdr_end] + extra + png[ihdr_end:]


def png_text(png: bytes) -> dict:
    """tEXt chunks of a PNG (independent reader used by the tests)."""
    out, i = {}, 8
    while i < len(png):
        n = struct.unpack(">I", png[i:i + 4])[0]
        typ = png[i + 4:i + 8]
        if typ == b"tEXt":
            k, v = png[i + 8:i + 8 + n].split(b"\x00", 1)
            out[k.decode("latin-1")] = v.decode("latin-1")
        i += 12 + n
    return out


def _svg_with_metadata(svg: str, md: dict) -> str:
    if "<svg" not in svg:
        raise ExportError("BAD_SVG", "not an SVG document")
    meta = f'<metadata id="quiver-metadata">{escape(json.dumps(md, ensure_ascii=False))}</metadata>'
    title = f"<title>{escape(str(md.get('quantity', '')))}</title>"
    i = svg.index(">", svg.index("<svg")) + 1
    s = svg[:i] + title + meta + svg[i:]
    if 'xmlns="http://www.w3.org/2000/svg"' not in s[:i + 200]:
        s = s.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + s


def image(body: dict) -> dict:
    """POST /api/post/image {run, sweep, format: png|svg, data (PNG: base64 data URL; SVG: text), name, quantity, units,
    representation, normalisation, point, theta_deg, table}."""
    run, sweep, fmt = str(body.get("run", "")), str(body.get("sweep", "")), str(body.get("format", ""))
    if fmt not in ("png", "svg"):
        raise ExportError("EXPORT_FORMAT", "image format must be png or svg")
    md = metadata(run, sweep, quantity=str(body.get("quantity") or "figure"), component=str(body.get("component") or "-"),
                  representation=str(body.get("representation") or "figure"), units=str(body.get("units") or "-"),
                  normalisation=str(body.get("normalisation") or "-"), point=str(body.get("point") or "crit"),
                  theta_deg=body.get("theta_deg"), table=bool(body.get("table")),
                  extra={"figure": str(body.get("name") or "figure"), "colour_map": body.get("colour_map")})
    raw = body.get("data") or ""
    if fmt == "png":
        b64 = raw.split(",", 1)[1] if raw.startswith("data:") else raw
        png = base64.b64decode(b64, validate=True)
        if len(png) > MAX_IMAGE_BYTES:
            raise ExportError("IMAGE_TOO_LARGE", f"{len(png)} bytes > {MAX_IMAGE_BYTES}")
        data = _png_with_text(png, md)
    else:
        data = _svg_with_metadata(str(raw), md).encode("utf-8")
    out = _write(f"{run}__{sweep}__{_safe(str(body.get('name') or 'figure'))}.{fmt}", data)
    out.update({"metadata": md, "mime": "image/png" if fmt == "png" else "image/svg+xml"})
    return out
