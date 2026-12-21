"""Structural interface field for the aerodynamic coupling (M9.2; docs/modal_import.md §6).

``extract(dataset, selection, target_frame, slopes)`` -> InterfaceField, the hand-over object to a future generic
spline (format ``aerocase-interface-field/1``):
  point_id (n,)          interface point ids (table ids, or source point ids)
  source_point_id (n,)   matched dataset points (no interpolation: values are taken at existing points only)
  xyz (n, 3)             [m] target (aerodynamic) frame
  translation (n, 3, m)  dimensionless, unit modal mass, target frame;  w = translation[:, 2, :] (normal displacement)
  slopes (n, 2, m)       dw/dx, dw/dy [1/m] in the target frame, or absent (method recorded)
  constrained (n,), freq_hz (m,), mode_id (m,), meta (dataset summary, selection, frame, slope method, readiness)

Order of operations (Task 5): coordinates and vectors are transformed into the target frame FIRST; direction-dependent
quantities (normal displacement, surface gradients) are reconstructed afterwards, in that frame.

Selections (geometry tolerance = tol_rel x model size, size = bounding-box diagonal of the dataset points):
  {"all": true} | {"point_ids": [...]} | {"node_set": "NAME"} (deck NSET kept by the importer)
  {"plane": {"point": {value, unit}, "normal": [..], "tol_rel": r}}  (canonical frame)
  {"table": {"rows": [[id, x, y, z], ...], "unit": u, "frame": f | None, "tol_rel": r}}: each row is matched to the
      unique dataset point within the tolerance; none -> NO_MATCH, two or more -> AMBIGUOUS_MATCH (never interpolated)
Slope methods:
  "mesh_surface_gradient"  tangential gradient of w on 8-node faces (shell elements, or solid faces on a node set /
                           plane); the face normals must be parallel to the target z within max_normal_angle
  "rotation_vector"        dw/dx = -theta_y, dw/dy = +theta_x (target frame); needs genuinely provided rotations and
                           interface points in one plane z = const of the target frame
  "none"                   no slopes (enough for plain IPS on w)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from . import femesh, units
from .modaldata import ModalDataset, ModalImportError, _npz_bytes, frame_from_spec, meta_from_npz, problem, rotate_partial

SCHEMA = "aerocase-interface-field/1"


@dataclass
class InterfaceField:
    point_id: np.ndarray
    source_point_id: np.ndarray
    xyz: np.ndarray
    translation: np.ndarray
    slopes: np.ndarray | None
    constrained: np.ndarray | None
    freq_hz: np.ndarray
    mode_id: np.ndarray
    meta: dict = field(default_factory=dict)
    modal_damping: np.ndarray | None = None   # M18.1: per mode, convention in meta["damping"]; optional, additive

    @property
    def w(self):
        return self.translation[:, 2, :]


def model_size(xyz) -> float:
    span = np.ptp(np.asarray(xyz, float), axis=0)
    return float(np.linalg.norm(span)) or 1.0


def select(ds: ModalDataset, selection: dict, tol_rel: float = 1e-6):
    """-> (interface ids, dataset point indices, record)."""
    ids = ds.point_id
    pos = {int(n): k for k, n in enumerate(ids.tolist())}
    size = model_size(ds.xyz)
    rec = {"rule": {k: v for k, v in selection.items() if k != "table"}, "model_size_m": size}
    if selection.get("all"):
        k = np.arange(ds.n_points)
        return ids.copy(), k, rec
    if "point_ids" in selection or "node_set" in selection:
        req = selection.get("point_ids")
        if req is None:
            name = selection["node_set"].upper()
            if name not in ds.node_sets:
                raise ModalImportError([problem("UNKNOWN_SET", "selection.node_set", f"node set {name!r} not available",
                                                f"available: {sorted(ds.node_sets)}")])
            req = ds.node_sets[name].tolist()
        miss = [int(n) for n in req if int(n) not in pos]
        if miss:
            raise ModalImportError([problem("NO_MATCH", "selection", f"{len(miss)} requested ids are not dataset points, e.g. {miss[:5]}",
                                            "interface points must be existing structural points")])
        req = np.asarray(req, int)
        if len(np.unique(req)) != len(req):
            raise ModalImportError([problem("DUPLICATE_POINT_ID", "selection", "repeated ids in the selection")])
        return req, np.array([pos[int(n)] for n in req]), rec
    if "plane" in selection:
        pl = selection["plane"]
        p0 = np.array(units.to_si(pl["point"], "length"))
        nrm = np.asarray(pl["normal"], float)
        nrm = nrm / np.linalg.norm(nrm)
        tol = pl.get("tol_rel", tol_rel) * size
        k = np.where(np.abs((ds.xyz - p0) @ nrm) <= tol)[0]
        if not len(k):
            raise ModalImportError([problem("NO_MATCH", "selection.plane", "no dataset point on the plane", "check point, normal and units")])
        rec["tolerance_m"] = tol
        return ids[k], k, rec
    if "table" in selection:
        tb = selection["table"]
        rows = np.asarray(tb["rows"], float)
        L = units.factor(tb.get("unit", "m"), "length")
        R, o = frame_from_spec(tb.get("frame"))
        P = (rows[:, 1:4] * L) @ R.T + o
        tol = tb.get("tol_rel", tol_rel) * size
        from scipy.spatial import cKDTree
        tree = cKDTree(ds.xyz)
        out, bad = [], []
        for i, p in enumerate(P):
            hits = tree.query_ball_point(p, tol)
            if len(hits) != 1:
                bad.append((int(rows[i, 0]), len(hits)))
            else:
                out.append(hits[0])
        if bad:
            code = "AMBIGUOUS_MATCH" if any(h > 1 for _, h in bad) else "NO_MATCH"
            raise ModalImportError([problem(code, "selection.table",
                                            f"{len(bad)} table points have {set(h for _, h in bad)} dataset points within {tol:.3g} m, "
                                            f"e.g. ids {[b[0] for b in bad[:5]]}",
                                            "interface points must coincide with structural points (no interpolation in M9.2); "
                                            "check units, frame and tolerance")])
        t_ids = rows[:, 0].astype(int)
        if len(np.unique(t_ids)) != len(t_ids):
            raise ModalImportError([problem("DUPLICATE_POINT_ID", "selection.table", "repeated interface ids")])
        k = np.array(out)
        if len(np.unique(k)) != len(k):
            raise ModalImportError([problem("AMBIGUOUS_MATCH", "selection.table", "two table points match the same structural point")])
        rec.update({"tolerance_m": tol, "max_match_distance_m": float(np.linalg.norm(ds.xyz[k] - P, axis=1).max()), "n_rows": len(rows),
                    "table_source": tb.get("source"), "table_unit": tb.get("unit", "m"), "table_frame": tb.get("frame")})
        return t_ids, k, rec
    raise ModalImportError([problem("SELECTION", "selection", f"unknown selection {sorted(selection)}",
                                    "all | point_ids | node_set | plane | table")])


def extract(ds: ModalDataset, selection: dict, target_frame=None, slopes=None, tol_rel: float = 1e-6,
            max_normal_angle: float = 1e-6) -> InterfaceField:
    slopes = slopes or {"method": "none"}
    ids, k, rec = select(ds, selection, tol_rel)
    Rt, ot = frame_from_spec(target_frame)                      # target frame in canonical coordinates
    to_t = lambda p: (p - ot) @ Rt                              # noqa: E731  p_t = Rt^T (p_c - o_t)
    X_all = to_t(ds.xyz)
    T_all = np.einsum("ji,njm->nim", Rt, ds.translation)        # v_t = Rt^T v_c
    method = slopes["method"]
    S = None
    srec = {"method": method}
    if method == "mesh_surface_gradient":
        if not ds.elements:
            raise ModalImportError([problem("NO_CONNECTIVITY", "slopes", "the dataset has no element connectivity",
                                            "use rotation_vector slopes or import the mesh")])
        fams = [f for f in ds.elements if f in femesh.SUPPORTED]
        if len(fams) != 1:
            raise ModalImportError([problem("UNSUPPORTED_ELEMENTS", "slopes", f"element families {sorted(ds.elements)}",
                                            f"surface gradient implemented for one family of {femesh.SUPPORTED}")])
        fam = fams[0]
        surf = slopes.get("surface", {"all_elements": True})
        if fam == "quad8" and surf.get("all_elements"):
            node_set = ds.point_id
        elif "plane" in surf:
            _, kk, _ = select(ds, {"plane": surf["plane"]}, tol_rel)
            node_set = ds.point_id[kk]
        elif "node_set" in surf:
            node_set = ds.node_sets[surf["node_set"].upper()]
        else:
            raise ModalImportError([problem("SURFACE", "slopes.surface", f"surface {surf} not usable for {fam}",
                                            "solid elements need a surface: plane or node_set")])
        faces = femesh.faces_on_node_set(fam, ds.elements[fam]["conn"], node_set)
        if not len(faces):
            raise ModalImportError([problem("SURFACE", "slopes.surface", "no element face lies on the selected surface",
                                            "check the plane / node set")])
        try:
            G, nrm = femesh.surface_gradient(ds.point_id, X_all, faces, T_all[:, 2, :], ds.point_id[k])
        except femesh.MeshError as e:
            raise ModalImportError([problem("SURFACE", "slopes", str(e), "interface points must lie on the selected surface")]) from None
        ang = np.arccos(np.clip(np.abs(nrm[:, 2]), 0, 1))
        if ang.max() > max_normal_angle:
            raise ModalImportError([problem("SURFACE_NOT_NORMAL_TO_Z", "slopes",
                                            f"surface normals deviate from the target z by up to {ang.max():.3g} rad",
                                            "slopes dw/dx, dw/dy are defined for a surface normal to z of the target frame; "
                                            "choose the aerodynamic frame accordingly")])
        S = G[:, :2, :]
        srec.update({"family": fam, "n_faces": int(len(faces)), "max_normal_angle_rad": float(ang.max()),
                     "rule": "tangential gradient of the target-frame w on 8-node faces, node average (exact for quadratic fields)"})
    elif method == "rotation_vector":
        if ds.rotation is None:
            raise ModalImportError([problem("NO_ROTATIONS", "slopes", "the dataset has no rotations",
                                            "use mesh_surface_gradient (needs connectivity) or method none")])
        Th = rotate_partial(Rt.T, ds.rotation[k])            # theta_t = Rt^T theta_c (undefined components tracked)
        if not np.all(np.isfinite(Th[:, :2, :])):
            raise ModalImportError([problem("ROTATION_UNDEFINED", "slopes", "theta_x / theta_y undefined in the target frame "
                                            "(a drilling rotation of the source would be needed)",
                                            "keep the surface normal of the source along z of the target frame")])
        z = X_all[k, 2]
        if np.ptp(z) > tol_rel * model_size(ds.xyz):
            raise ModalImportError([problem("NOT_PLANAR", "slopes", f"interface points span {np.ptp(z):.3g} m in target z",
                                            "rotation_vector slopes assume a surface z = const of the target frame")])
        S = np.stack([-Th[:, 1, :], Th[:, 0, :]], 1)
        srec["rule"] = "dw/dx = -theta_y, dw/dy = +theta_x (right-hand rule, surface z = const)"
    elif method != "none":
        raise ModalImportError([problem("SLOPE_METHOD", "slopes.method", f"unknown method {method!r}",
                                        "mesh_surface_gradient | rotation_vector | none")])
    nm = ds.meta["normalization"]
    meta = {"schema": SCHEMA, "dataset_id": ds.meta.get("id"), "structural_model_id": ds.meta.get("structural_model_id"),
            "provenance": ds.meta.get("provenance"), "normalization_status": nm["status"],
            "normalization_production_eligible": nm["production_eligible"], "dataset_normalization": nm,
            "frequency_record": ds.meta.get("frequencies"), "sign_convention": ds.meta.get("sign_convention"),
            "target_frame": {"rotation": Rt.tolist(), "origin_m": ot.tolist(),
                             "rule": "p_t = R^T (p_c - o); v_t = R^T v_c (canonical structural -> target)"},
            "selection": rec, "slopes": srec,
            "units": {"xyz": "m", "translation": "m per m of modal coordinate", "slopes": "1/m", "freq_hz": "Hz"}}
    if ds.modal_damping is not None:          # M18.1: carried by mode id, applied only if a run selects it explicitly
        meta["damping"] = dict(ds.meta["damping"])
    return InterfaceField(point_id=np.asarray(ids, int), source_point_id=ds.point_id[k], xyz=X_all[k], translation=T_all[k],
                          slopes=S, constrained=None if ds.constrained is None else ds.constrained[k], freq_hz=ds.freq_hz.copy(),
                          mode_id=ds.mode_id.copy(), meta=meta,
                          modal_damping=None if ds.modal_damping is None else np.asarray(ds.modal_damping, float).copy())


def field_bytes(f: InterfaceField) -> bytes:
    a = {"point_id": f.point_id.astype(np.int64), "source_point_id": f.source_point_id.astype(np.int64), "xyz": f.xyz,
         "translation": f.translation, "freq_hz": f.freq_hz, "mode_id": f.mode_id.astype(np.int64)}
    if f.slopes is not None:
        a["slopes"] = f.slopes
    if f.constrained is not None:
        a["constrained"] = f.constrained
    if f.modal_damping is not None:
        a["modal_damping"] = f.modal_damping
    a["meta_json"] = np.array(json.dumps(f.meta, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return _npz_bytes(a)


def load_field(path) -> InterfaceField:
    with np.load(path, allow_pickle=False) as d:
        a = {k: d[k] for k in d.files}
    meta = meta_from_npz(a, path)
    if meta.get("schema") != SCHEMA:
        raise ModalImportError([problem("SCHEMA", str(path), f"not an {SCHEMA} file")])
    if ("modal_damping" in a) != ("damping" in meta):
        raise ModalImportError([problem("DAMPING_INVALID", str(path), "modal_damping array and meta 'damping' must both be "
                                        "present or both absent")])
    from .modaldata import _integer_id_problems
    P = _integer_id_problems(a["mode_id"], "mode_id", str(path))           # review C F1: before any int cast
    if not P and len(np.unique(a["mode_id"])) != len(a["mode_id"]):
        P.append(problem("DUPLICATE_MODE", str(path), "duplicate mode ids"))
    if P:
        raise ModalImportError(P)
    if "modal_damping" in a:
        from .modaldata import damping_record_problems
        if a["modal_damping"].shape != a["mode_id"].shape:
            raise ModalImportError([problem("DAMPING_INVALID", str(path), "one damping value per mode is required")])
        dp = damping_record_problems(meta["damping"], a["modal_damping"], a["mode_id"], str(path))
        if dp:
            raise ModalImportError(dp)
    return InterfaceField(point_id=a["point_id"], source_point_id=a["source_point_id"], xyz=a["xyz"],
                          translation=a["translation"], slopes=a.get("slopes"), constrained=a.get("constrained"),
                          freq_hz=a["freq_hz"], mode_id=a["mode_id"], meta=meta, modal_damping=a.get("modal_damping"))
