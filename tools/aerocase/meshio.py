"""Versioned, portable aerodynamic panel-mesh format ``aerocase-aero-mesh/1`` (M9.3; docs/aero_geometry.md §6).

One deterministic NPZ (ZIP_STORED, fixed timestamps, no pickle) with the arrays below and a 0-d ``meta_json`` string
(validated by schemas/aerocase-aero-mesh-1.0.schema.json). SI units (m, m^2), aerodynamic frame of the source case.

    nodes (N,3) node_surface node_i node_j (N,)                     conforming node grid
    panel_nodes (n,4) corners (n,4,3)                               corner order 1 inner LE, 2 inner TE, 3 outer TE, 4 outer LE
    panel_key (n,) str   surface_index segment_index strip row region (n,)   region -1 = fixed, else control_keys index
    adjacency (n,4) [upstream, downstream, inboard, outboard], -1 = boundary
    P1 P3 (n,3)          1/4-chord doublet-line end points
    doublet_point (n,3)  1/4-chord mid-span point (AeroMesh.point_l)
    collocation_point (n,3)  3/4-chord mid-span point (AeroMesh.point_j)
    normal (n,3) area chord span_width (n,)

meta.array_sha256 holds sha256(dtype | shape | C-order bytes) per array; ``read`` verifies every checksum.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .aeromesh import PanelMesh
from .modaldata import _npz_bytes

SCHEMA = "aerocase-aero-mesh/1"
GENERATOR = "tools/aerocase/aeroprep.py (aerocase-aeroprep/1.0, M9.3)"


class MeshFormatError(ValueError):
    pass


def array_sha(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a) if a.ndim else a
    h = hashlib.sha256(f"{a.dtype.str}|{a.shape}|".encode())
    h.update(np.asarray(a).copy(order="C").tobytes())
    return h.hexdigest()


def arrays_of(pm: PanelMesh) -> dict:
    am = pm.to_aeromesh()
    return {"nodes": pm.nodes, "node_surface": pm.node_surface.astype(np.int64), "node_i": pm.node_i.astype(np.int64),
            "node_j": pm.node_j.astype(np.int64), "panel_nodes": pm.panel_nodes, "corners": pm.corners,
            "panel_key": pm.panel_key.astype(str), "surface_index": pm.surface_index, "segment_index": pm.segment_index,
            "strip": pm.strip, "row": pm.row, "region": pm.region, "adjacency": pm.adjacency, "P1": am.P1, "P3": am.P3,
            "doublet_point": am.point_l, "collocation_point": am.point_j, "normal": am.normal, "area": am.area,
            "chord": am.chord, "span_width": am.span_width}


def to_bytes(arrays: dict, meta: dict) -> bytes:
    a = {k: np.asarray(v) for k, v in arrays.items()}
    meta = dict(meta)
    meta["array_sha256"] = {k: array_sha(v) for k, v in sorted(a.items())}
    a["meta_json"] = np.array(json.dumps(meta, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return _npz_bytes(a)


def read(path) -> tuple[dict, dict]:
    """Load and verify an aero-mesh file. Raises MeshFormatError on schema / checksum problems."""
    with np.load(path, allow_pickle=False) as d:
        a = {k: d[k] for k in d.files}
    m = a.pop("meta_json", None)
    if m is None or m.ndim != 0:
        raise MeshFormatError(f"{path}: meta_json missing")
    meta = json.loads(str(m[()]))
    if meta.get("schema") != SCHEMA:
        raise MeshFormatError(f"{path}: not an {SCHEMA} file")
    sums = meta.get("array_sha256", {})
    if set(sums) != set(a):
        raise MeshFormatError(f"{path}: array set {sorted(a)} does not match the checksum list")
    bad = [k for k, v in a.items() if array_sha(v) != sums[k]]
    if bad:
        raise MeshFormatError(f"{path}: checksum mismatch for arrays {bad}")
    return a, meta


def to_panelmesh(a: dict, meta: dict) -> PanelMesh:
    """Rebuild a PanelMesh (topology + coordinates) from a loaded file, for re-checking quality."""
    return PanelMesh(nodes=a["nodes"], node_surface=a["node_surface"], node_j=a["node_j"], node_i=a["node_i"],
                     panel_nodes=a["panel_nodes"], surface_index=a["surface_index"], segment_index=a["segment_index"],
                     strip=a["strip"], row=a["row"], region=a["region"], panel_key=a["panel_key"], adjacency=a["adjacency"],
                     surface_ids=[s["id"] for s in meta["surfaces"]], segment_keys=list(meta["segment_keys"]),
                     control_keys=list(meta["control_keys"]))
