"""Modal datasets referenced by a case (docs/case_schema.md §5): readers, SI conversion and metadata checks.

Formats:
* ``agard-tm100492-modes-csv/1.0``  frozen TM-100492 dataset (data/processed/modal_reference_v1.0): CSV in SI, unit modal
  mass, slopes dw/dx, dw/dy; frequencies in the companion ``metadata.json`` (published FE). AGARD-specific.
* ``agard-m3-fem-modalset-npz/1``   CalculiX modal sets exported in M3 (fem/modal_output): read with the verified
  ``structure.modal_export.load_fem_modalset`` (its own checksum check); unit modal mass; slopes. AGARD-specific grid.
* ``aerocase-modal-npz/1``          GENERIC format (new in M9.1): arrays ``point_id`` (n,), ``xyz`` (n, 3) [length],
  ``translation`` (n, 3, m) [dimensionless: length per length of modal coordinate], ``rotation`` (n, 3, m) [rad per
  length unit of modal coordinate, rotation vector], ``freq_hz`` (m,), ``mode_id`` (m,), optional ``constrained`` (n,) and ``lumped_mass`` (n,) [mass]; ``meta_json``
  with ``schema``, ``units`` {length, mass}, ``modal_mass`` (number, in the mass unit). Coordinates in the case's
  structural frame. Reader implemented and tested; NOT yet connected to the coupling / flutter pipeline (M9.2).
* ``aerocase-interface-field/1``    M9.2 interface field written by tools/aerocase/interface.py from an imported modal
  dataset (docs/modal_import.md §6): SI, unit modal mass, target (= case structural) frame, slopes dw/dx, dw/dy or none,
  normalisation record of the import. Connected to the existing coupling input only through tools/aerocase/adapter.py.

All readers return :class:`ModalData` in the project SI convention (coordinates in m, dimensionless translations per
unit modal mass 1 kg, rotation vectors in rad per m of modal coordinate; formulation §1.2), with the
conversion factors logged. No sign alignment is applied (``as_provided``); the AGARD-specific alignment to the
TM-100492 basis is a separate, labelled step of the historical chain (tools/m3b/m3b_common.align_to).
"""
from __future__ import annotations

import csv
import io
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from .units import modal_scale_to_si  # noqa: E402
from .frames import slopes_to_rotation  # noqa: E402

GENERIC = "aerocase-modal-npz/1"


@dataclass
class ModalData:
    point_id: np.ndarray            # (n,)
    xyz_m: np.ndarray               # (n, 3) structural frame [m]
    translation: np.ndarray         # (n, 3, m) dimensionless (m per m of modal coordinate), unit modal mass in SI
    rotation: np.ndarray            # (n, 3, m) [rad per m of modal coordinate]; NaN where the format has no such component
    freq_hz: np.ndarray             # (m,)
    mode_id: np.ndarray             # (m,)
    constrained: np.ndarray         # (n,) bool
    lumped_mass_kg: np.ndarray | None = None
    generalized_mass_kg: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    @property
    def n_points(self) -> int:
        return len(self.point_id)

    @property
    def n_modes(self) -> int:
        return len(self.mode_id)


def _tm_csv(path: Path) -> ModalData:
    rows = list(csv.DictReader(line for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("#")))
    meta = json.loads((path.parent / "metadata.json").read_text(encoding="utf-8"))
    keys = [k for k, mo in meta["models"].items() if f"_{mo['key']}_" in path.name]
    if len(keys) != 1:
        raise ValueError(f"{path.name}: cannot identify the TM-100492 model in metadata.json")
    fe = np.array(meta["models"][keys[0]]["fe_frequencies_Hz_as_printed"], float)
    nm = len([k for k in rows[0] if k.endswith("_w")])
    col = lambda q: np.column_stack([[float(r[f"m{m}_{q}"]) for r in rows] for m in range(1, nm + 1)])  # noqa: E731
    w, dwdx, dwdy = col("w"), col("dwdx"), col("dwdy")
    n = len(rows)
    tr = np.stack([col("u"), col("v"), w], 1)
    rot = np.transpose(slopes_to_rotation(dwdx, dwdy), (0, 2, 1))
    rot[:, 2, :] = np.nan                                     # theta_z not part of the dataset
    return ModalData(point_id=np.array([int(r["joint"]) for r in rows]),
                     xyz_m=np.column_stack([[float(r["x_m"]) for r in rows], [float(r["y_m"]) for r in rows], np.zeros(n)]),
                     translation=tr, rotation=rot, freq_hz=fe[:nm], mode_id=np.arange(1, nm + 1),
                     constrained=np.array([r["constrained"] in ("1", "True", "true") for r in rows]),
                     meta={"format": "agard-tm100492-modes-csv/1.0", "normalisation_record": meta["conventions"],
                           "frequency_record": "metadata.json models['4'].fe_frequencies_Hz_as_printed (published FE, CAL)",
                           "si_factors": {"translation": 1.0, "rotation": 1.0}})


def _m3_npz(path: Path) -> ModalData:
    from agard_flutter.structure.modal_export import load_fem_modalset
    ms = load_fem_modalset(path)                              # verifies the checksum recorded in the companion JSON
    d = np.load(path)
    rot = np.transpose(slopes_to_rotation(ms.dwdx, ms.dwdy), (0, 2, 1))
    rot[:, 2, :] = np.nan
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return ModalData(point_id=np.asarray(ms.joint), xyz_m=np.column_stack([ms.x, ms.y, np.zeros(len(ms.x))]),
                     translation=np.stack([ms.u, ms.v, ms.w], 1), rotation=rot, freq_hz=np.asarray(ms.freq_hz),
                     mode_id=np.asarray(ms.mode_ids), constrained=np.asarray(ms.constrained, bool),
                     generalized_mass_kg=np.asarray(d["generalized_mass_kg"], float),
                     meta={"format": "agard-m3-fem-modalset-npz/1", "normalisation_record": meta["normalisation"],
                           "model_id": meta["model_id"], "si_factors": {"translation": 1.0, "rotation": 1.0}})


def _generic_npz(path: Path) -> ModalData:
    with np.load(path, allow_pickle=False) as d:
        a = {k: d[k] for k in d.files}
    meta = json.loads(str(a.pop("meta_json")))
    if meta.get("schema") != GENERIC:
        raise ValueError(f"{path.name}: meta_json schema {meta.get('schema')!r} is not {GENERIC!r}")
    u = meta["units"]
    f = modal_scale_to_si(u["length"], u["mass"], float(meta["modal_mass"]))
    n, m = a["xyz"].shape[0], a["freq_hz"].shape[0]
    for k, shp in (("point_id", (n,)), ("translation", (n, 3, m)), ("rotation", (n, 3, m)), ("mode_id", (m,))):
        if a[k].shape != shp:
            raise ValueError(f"{path.name}: array {k} has shape {a[k].shape}, expected {shp}")
    lm = a.get("lumped_mass")
    return ModalData(point_id=a["point_id"].astype(int), xyz_m=a["xyz"] * f["length_factor"],
                     translation=a["translation"] * f["translation"], rotation=a["rotation"] * f["rotation"],
                     freq_hz=a["freq_hz"].astype(float), mode_id=a["mode_id"].astype(int),
                     constrained=a.get("constrained", np.zeros(n, bool)).astype(bool),
                     lumped_mass_kg=None if lm is None else lm * f["mass_factor"],
                     meta={"format": GENERIC, "native_units": u, "modal_mass_native": meta["modal_mass"],
                           "si_factors": {k: f[k] for k in ("translation", "rotation")}, "description": meta.get("description", "")})


INTERFACE = "aerocase-interface-field/1"


def _interface_field(path: Path) -> ModalData:
    """M9.2 interface field -> ModalData (values unchanged). Rotations from the slopes by the right-hand rule
    (theta_x = +dw/dy, theta_y = -dw/dx, theta_z undefined); all NaN when the field carries no slopes. The generalised
    masses are 1 kg only when the import established a production-eligible normalisation; otherwise None."""
    from .interface import load_field
    f = load_field(path)
    n, m = f.xyz.shape[0], f.freq_hz.shape[0]
    for k, v, shp in (("translation", f.translation, (n, 3, m)), ("point_id", f.point_id, (n,)), ("mode_id", f.mode_id, (m,))):
        if v.shape != shp:
            raise ValueError(f"{path.name}: array {k} has shape {v.shape}, expected {shp}")
    rot = np.full((n, 3, m), np.nan)
    if f.slopes is not None:
        rot[:, 0, :], rot[:, 1, :] = f.slopes[:, 1, :], -f.slopes[:, 0, :]
    ok = bool(f.meta.get("normalization_production_eligible"))
    return ModalData(point_id=f.point_id.astype(int), xyz_m=f.xyz, translation=f.translation, rotation=rot,
                     freq_hz=f.freq_hz.astype(float), mode_id=f.mode_id.astype(int),
                     constrained=np.zeros(n, bool) if f.constrained is None else f.constrained.astype(bool),
                     generalized_mass_kg=np.ones(m) if ok else None,
                     meta={"format": INTERFACE, "normalisation_record": f.meta.get("dataset_normalization"),
                           "normalization_status": f.meta.get("normalization_status"), "production_eligible": ok,
                           "slopes": f.meta.get("slopes"), "has_slopes": f.slopes is not None,
                           "has_constrained": f.constrained is not None, "dataset_id": f.meta.get("dataset_id"),
                           "si_factors": {"translation": 1.0, "rotation": 1.0}})


READERS = {"agard-tm100492-modes-csv/1.0": _tm_csv, "agard-m3-fem-modalset-npz/1": _m3_npz, GENERIC: _generic_npz,
           INTERFACE: _interface_field}


def read(path: Path, fmt: str) -> ModalData:
    if fmt not in READERS:
        raise ValueError(f"no reader for modal format {fmt!r}")
    return READERS[fmt](Path(path))


def generalized_mass_lumped(md: ModalData) -> np.ndarray:
    """Phi^T M Phi with translational lumped masses only [kg] (rotary inertia not included)."""
    if md.lumped_mass_kg is None:
        raise ValueError("dataset has no lumped mass")
    T = md.translation
    return np.einsum("pim,p,pin->mn", T, md.lumped_mass_kg, T)


def write_generic(arrays: dict, meta: dict) -> bytes:
    """Deterministic aerocase-modal-npz/1 bytes (sorted members, fixed timestamps, no pickle)."""
    import zipfile
    buf = io.BytesIO()
    items = dict(arrays)
    items["meta_json"] = np.array(json.dumps(dict(meta, schema=GENERIC), sort_keys=True, separators=(",", ":")))
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for k in sorted(items):
            b = io.BytesIO()
            np.lib.format.write_array(b, np.asarray(items[k]), allow_pickle=False)
            zi = zipfile.ZipInfo(f"{k}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, b.getvalue())
    return buf.getvalue()
