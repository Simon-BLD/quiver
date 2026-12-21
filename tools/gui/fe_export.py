"""M13 FE-mesh field exports (docs/m13_preregistration.md section 5, criteria E1-E5).

Kinds (POST /api/post/export, dispatched by post_export.export):
  fe_nodes     csv | vtu   nodal displacement field on the FULL FE mesh of the run (deck node ids, exact coordinates)
  fe_elements  csv         element table: deck element id, family / type, connectivity (deck node ids), corner centroid,
                           arithmetic mean of the element's nodal complex values (a display aggregate, NOT an element
                           result of the solver)
Points: 'mode<id>' (structural mode, real, per unit modal coordinate), 'crit' or 'b<branch>:<V index>' (aeroelastic
eigenvector, N1-normalised, only when the M10.3 modal-basis check passed: the result's modes ARE the FE import's
modes). Values: u = Phi xi with the FE modal translations at every deck node (no interpolation); per component Re, Im,
|.|, phase (masked where |u_c| <= 1e-9 max|u_c|, M12 rule) and Re[u e^{i theta}]; |u| instantaneous / peak / RMS.
No stresses, strains or reaction forces exist in the stored results: none are exported.

VTK: XML UnstructuredGrid (.vtu, ASCII) with the EXACT quadratic cells VTK_QUADRATIC_QUAD (23, S8 / S8R / M3D8 / CPS8)
and VTK_QUADRATIC_HEXAHEDRON (25, C3D20 / C3D20R). CalculiX and VTK number these cells identically (corners, then the
edge midsides in edge order; hex20: bottom edges, top edges, vertical edges), so the deck connectivity is written as is.
A selected-node export writes the nodes as VTK_VERTEX cells (1).
"""
from __future__ import annotations

import json
from xml.sax.saxutils import escape

import numpy as np

from gui import fem as FEM
from gui import fullfem as FF
from gui import post as P

from agard_flutter.postproc import fields as FL

VTK_CELL = {"quad8": 23, "hex20": 25}
VTK_VERTEX = 1
KINDS = ("fe_nodes", "fe_elements")
NODE_KIND = ("corner", "midside", "corner+midside", "unused")


class FeExportError(P.PostError):
    pass


def fe_field(run: str, sweep: str, point: str) -> dict:
    """Complex FE nodal displacement u (n, 3) of a structural mode or an aeroelastic point, with its labels."""
    info = FF.info(run)
    if not info.get("available"):
        raise FeExportError("FIELD_UNAVAILABLE", f"no FE mesh is linked to {run}: {info.get('reason', '')}")
    m = FEM.load(info["source"])
    if m.modes is None:
        raise FeExportError("FIELD_UNAVAILABLE", m.modes_note or "the FE model has no modal data")
    ids = [int(x) for x in m.modes["mode_id"]]
    T = np.asarray(m.modes["translation"], float)                         # (n, 3, n_modes)
    cx = P.ctx(run, sweep)
    if point.startswith("mode"):
        mid = int(point[4:])
        if not info.get("structural_modes") or mid not in ids:
            raise FeExportError("FIELD_UNAVAILABLE", f"structural mode {mid} is not an FE mode of this run")
        u = T[:, :, ids.index(mid)].astype(complex)
        return {"m": m, "info": info, "u": u, "units": "m per unit modal coordinate", "point": point,
                "normalisation": "unit modal mass (Phi^T M Phi = I kg); per unit modal coordinate - not a physical amplitude",
                "label": f"structural mode {mid}", "theta_rule": "real mode: instantaneous = u cos(theta)"}
    if not info.get("aeroelastic_full_field"):
        raise FeExportError("FIELD_UNAVAILABLE", "the modal-basis check did not pass: the aeroelastic eigenvector is not "
                            "superposed on the FE mesh")
    pt = cx.point(point)
    if not pt["valid"]:
        raise FeExportError("FIELD_UNAVAILABLE", "invalid p-k point (non-oscillatory, unconverged or failed checks): no stored mode shape")
    missing = [q for q in cx.mode_id if q not in ids]
    if missing:
        raise FeExportError("FIELD_UNAVAILABLE", f"result modes {missing} are not FE modes")
    f = FL.n1_factor(cx.w_if @ pt["xi"])
    xi = f * pt["xi"]
    u = np.einsum("ncm,m->nc", T[:, :, [ids.index(q) for q in cx.mode_id]], xi)
    return {"m": m, "info": info, "u": u, "units": "m/m (N1: per m of peak interface displacement amplitude)", "point": point,
            "n1_factor_per_m": f, "label": pt["label"],
            "normalisation": "N1: eigenvector scaled so that max |w| over the structural interface points = 1 m; "
                             "u = sum_m xi_m Phi_m with the FE modal translations (display phase = stored phase reference)",
            "theta_rule": "instantaneous = Re[u e^{i theta}]"}


def node_columns(fd: dict, theta_deg: float, nodes: list | None = None) -> tuple[dict, np.ndarray]:
    m, u = fd["m"], fd["u"]
    sel = np.arange(m.n_nodes) if not nodes else m.index(nodes)
    th = np.radians(theta_deg or 0.0)
    cols = {"node_id": m.node_ids[sel].tolist(), "kind": [NODE_KIND[int(k)] for k in m.node_kind[sel]],
            "x": m.xyz[sel, 0], "y": m.xyz[sel, 1], "z": m.xyz[sel, 2]}
    for c, name in enumerate(("ux", "uy", "uz")):
        z = u[:, c]
        ph = FL.phase_deg(z)                     # masked against the max over ALL FE nodes (selection does not change it)
        cols.update({f"{name}_re": z.real[sel], f"{name}_im": z.imag[sel], f"{name}_abs": np.abs(z)[sel],
                     f"{name}_phase_deg": ph[sel], f"{name}_inst": FL.instantaneous(z, th)[sel]})
    cols.update({"mag_inst": FL.vector_instantaneous(u, th)[sel], "mag_peak": FL.vector_peak(u)[sel], "mag_rms": FL.vector_rms(u)[sel]})
    return cols, sel


def element_columns(fd: dict) -> dict:
    m, u = fd["m"], fd["u"]
    cols = {"element_id": [], "family": [], "types": [], "n_nodes": [], "nodes": [], "xc": [], "yc": [], "zc": []}
    for c in ("ux", "uy", "uz"):
        cols[f"{c}_mean_re"], cols[f"{c}_mean_im"] = [], []
    for fam in sorted(m.families):
        d = m.families[fam]
        conn = d["conn"]
        cen = m.xyz[conn[:, :FEM.N_CORNER[fam]]].mean(axis=1)
        um = u[conn].mean(axis=1)                                            # (ne, 3) mean of the nodal complex values
        cols["element_id"] += [int(e) for e in d["ids"]]
        cols["family"] += [fam] * len(conn)
        cols["types"] += ["/".join(d["types"])] * len(conn)
        cols["n_nodes"] += [conn.shape[1]] * len(conn)
        cols["nodes"] += [" ".join(str(int(x)) for x in m.node_ids[r]) for r in conn]
        cols["xc"] += cen[:, 0].tolist(); cols["yc"] += cen[:, 1].tolist(); cols["zc"] += cen[:, 2].tolist()
        for k, c in enumerate(("ux", "uy", "uz")):
            cols[f"{c}_mean_re"] += um[:, k].real.tolist(); cols[f"{c}_mean_im"] += um[:, k].imag.tolist()
    return cols


def to_vtu(md: dict, m, sel: np.ndarray | None, point_data: dict, cell_data_ids: bool = True) -> bytes:
    """VTK XML UnstructuredGrid (ASCII). sel None: the full mesh with exact quadratic cells; else the selected nodes as
    vertices. point_data: name -> (n,) or (n, 3) arrays aligned with the written points."""
    full = sel is None
    idx = np.arange(m.n_nodes) if full else np.asarray(sel)
    pts = m.xyz[idx]
    if full:
        conn, off, typ, eid = [], [], [], []
        o = 0
        for fam in sorted(m.families):
            d = m.families[fam]
            for e, r in zip(d["ids"], d["conn"]):
                conn += [int(x) for x in r]; o += len(r); off.append(o); typ.append(VTK_CELL[fam]); eid.append(int(e))
    else:
        conn = list(range(len(idx))); off = list(range(1, len(idx) + 1)); typ = [VTK_VERTEX] * len(idx); eid = None
    out = ['<?xml version="1.0"?>',
           "<!-- Quiver M13 FE export metadata (JSON):\n" + json.dumps(md, indent=1).replace("--", "- -") + "\n-->",
           '<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">', "<UnstructuredGrid>", "<FieldData>"]
    for k, v in md.items():
        out.append(f'<Array type="String" Name="{escape(k)}" NumberOfTuples="1" format="ascii">{escape(json.dumps(v, ensure_ascii=False))}</Array>')
    out.append("</FieldData>")
    out.append(f'<Piece NumberOfPoints="{len(pts)}" NumberOfCells="{len(typ)}">')
    out.append('<Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">' + " ".join(repr(float(x)) for x in pts.ravel()) + "</DataArray></Points>")
    out.append('<Cells><DataArray type="Int64" Name="connectivity" format="ascii">' + " ".join(map(str, conn)) + "</DataArray>"
               '<DataArray type="Int64" Name="offsets" format="ascii">' + " ".join(map(str, off)) + "</DataArray>"
               '<DataArray type="UInt8" Name="types" format="ascii">' + " ".join(map(str, typ)) + "</DataArray></Cells>")
    out.append("<PointData>")
    out.append('<DataArray type="Int64" Name="deck_node_id" format="ascii">' + " ".join(str(int(x)) for x in m.node_ids[idx]) + "</DataArray>")
    for name, v in point_data.items():
        a = np.asarray(v, float)
        nc = 1 if a.ndim == 1 else a.shape[1]
        out.append(f'<DataArray type="Float64" Name="{escape(name)}" NumberOfComponents="{nc}" format="ascii">' +
                   " ".join("nan" if not np.isfinite(x) else repr(float(x)) for x in a.ravel()) + "</DataArray>")
    out.append("</PointData>")
    if full and cell_data_ids:
        out.append('<CellData><DataArray type="Int64" Name="deck_element_id" format="ascii">' + " ".join(map(str, eid)) + "</DataArray></CellData>")
    out += ["</Piece>", "</UnstructuredGrid>", "</VTKFile>", ""]
    return "\n".join(out).encode("utf-8")


def export(body: dict, metadata, to_csv, write) -> dict:
    """POST /api/post/export with kind fe_nodes (csv | vtu) or fe_elements (csv); optional 'nodes' (deck ids)."""
    run, sweep = str(body.get("run", "")), str(body.get("sweep", ""))
    kind, fmt = str(body.get("kind", "")), str(body.get("format", ""))
    point = str(body.get("point", "crit"))
    theta = float(body.get("theta_deg") or 0.0)
    nodes = body.get("nodes")
    if nodes is not None:
        if not isinstance(nodes, list) or not nodes or not all(isinstance(x, int) for x in nodes):
            raise FeExportError("EXPORT_SELECTION", "nodes: a non-empty list of deck node ids")
    if (kind == "fe_nodes" and fmt not in ("csv", "vtu")) or (kind == "fe_elements" and fmt != "csv"):
        raise FeExportError("EXPORT_FORMAT", f"format {fmt!r} not available for {kind!r} (fe_nodes: csv | vtu; fe_elements: csv)")
    try:
        fd = fe_field(run, sweep, point)
    except FEM.FemError as e:
        raise FeExportError("FIELD_UNAVAILABLE", str(e)) from None
    m, info = fd["m"], fd["info"]
    mb = info.get("modal_basis") or {}
    extra = {"location": "FE mesh nodes (deck node ids), canonical structural frame of the import [m]",
             "fe_source": info["source"], "fe_representation": info.get("representation"),
             "fe_link": info.get("link"), "modal_basis_check": {k: mb.get(k) for k in ("compatible", "points_coincide", "max_point_node_distance_m", "criteria")},
             "theta_rule": fd["theta_rule"], "magnification": "none (physical values; the display magnification never enters)",
             "not_exported": "stresses, strains, reaction forces (not part of the stored results)",
             "point_label": fd["label"]}
    if "n1_factor_per_m" in fd:
        extra["n1_factor_per_m"] = fd["n1_factor_per_m"]
    if nodes:
        extra["selection"] = {"nodes": len(nodes), "note": "selected FE nodes only; phases masked against the whole mesh"}
    if kind == "fe_nodes":
        md = metadata(run, sweep, quantity="displacement u on the FE mesh (complex amplitude)", component="u_x, u_y, u_z, |u|",
                      representation="re, im, abs, phase_deg, inst(theta); |u| inst / peak / rms", units=fd["units"],
                      normalisation=fd["normalisation"], point=point, theta_deg=theta, extra=extra)
        cols, sel = node_columns(fd, theta, nodes)
        if fmt == "csv":
            data = to_csv(md, cols)
        else:
            md["vtk_cells"] = ("exact quadratic cells: VTK_QUADRATIC_QUAD (23) for 8-node shells, VTK_QUADRATIC_HEXAHEDRON (25) for "
                               "20-node solids; CalculiX node order = VTK node order" if not nodes else "selected nodes as VTK_VERTEX (1)")
            th = np.radians(theta)
            u = fd["u"][sel]
            pdat = {"u_re": u.real, "u_im": u.imag, "u_inst": (fd["u"] * np.exp(1j * th)).real[sel]}
            pdat.update({k: v for k, v in cols.items() if k.endswith(("_abs", "_phase_deg")) or k.startswith("mag_")})
            data = to_vtu(md, m, None if not nodes else sel, pdat)
    else:
        md = metadata(run, sweep, quantity="FE element table with the mean of the element's nodal displacement values",
                      component="u_x, u_y, u_z (element mean of nodal complex values)", representation="re, im",
                      units=fd["units"], normalisation=fd["normalisation"], point=point, theta_deg=theta,
                      extra=dict(extra, aggregate="arithmetic mean of the element's nodal values (display aggregate, not an element result of the solver)"))
        data = to_csv(md, element_columns(fd))
    tag = "_sel" if nodes else ""
    out = write(f"{run}__{sweep}__{kind}{tag}__{point.replace(':', '-')}.{fmt}", data)
    out.update({"metadata": md, "content": data.decode("utf-8") if len(data) <= 2 * 1024 * 1024 else None,   # large files: path only
                "mime": "text/csv" if fmt == "csv" else "application/xml"})
    return out
