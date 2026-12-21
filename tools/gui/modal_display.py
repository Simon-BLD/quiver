"""M13.2: compact FE mode shapes for display, used when the CalculiX .frd named by an import specification is absent.

fem/modal_display/manifest.json lists one .npz per .frd, identified by the SHA-256 of the .frd AND of the deck that the
import specification declares. Built by tools/m13_2/build_modal_display.py from the project's own CalculiX results.

The .frd prints DISP in E12.5, i.e. every value is m * 10^e with |m| <= 999999. The file stores m (three bytes, offset
2^23) and e (int8): decoding returns the SAME double as reading the .frd text (checked for every value when it is built). Deck
node ids, mode ids, frequencies and the normalisation record of the M9.2 import are stored with it.

Display only: no coupling field, GAF or flutter result is computed from it (FemModel.dataset stays None, so the
preprocessor still asks for the .frd). Nothing is interpolated, smoothed or re-normalised.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

SCHEMA = "quiver-modal-display/1"
FOLDER = "fem/modal_display"
OFFSET = 1 << 23


class ModalDisplayError(ValueError):
    pass


def encode(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(digits uint8 (3, ...), exponent int8 (...)) of 6-significant-digit decimals; refuses anything that is not."""
    txt = [f"{x:.5e}".split("e") for x in np.asarray(T, float).ravel().tolist()]
    man = np.array([int(a.replace(".", "")) for a, _ in txt], np.int64)
    exp = np.array([int(b) - 5 for _, b in txt], np.int64)
    exp[man == 0] = 0
    if np.abs(exp).max() > 127:
        raise ModalDisplayError("exponent out of range")
    u = (man + OFFSET).astype(np.uint32)
    dig = np.stack([(u >> s & 255).astype(np.uint8) for s in (0, 8, 16)]).reshape((3,) + np.shape(T))
    ex = exp.astype(np.int8).reshape(np.shape(T))
    if not np.array_equal(decode(dig, ex), T):
        raise ModalDisplayError("values are not 6-significant-digit decimals: the compact form would change them")
    return dig, ex


def decode(dig: np.ndarray, ex: np.ndarray) -> np.ndarray:
    """m * 10^e, correctly rounded: 10^|e| is exact in a double up to |e| = 22; beyond that through decimal text."""
    d = dig.astype(np.int64)
    m, e = d[0] + (d[1] << 8) + (d[2] << 16) - OFFSET, ex.astype(int)
    p = 10.0 ** np.minimum(np.abs(e), 22)
    out = np.where(e < 0, m / p, m * p)
    far = np.abs(e) > 22
    if far.any():
        out[far] = [float(f"{a}e{b}") for a, b in zip(m[far].tolist(), e[far].tolist())]
    return out


def npz_bytes(arrays: dict) -> bytes:
    """Deterministic .npz (fixed member order and time)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k in sorted(arrays):
            b = io.BytesIO()
            np.lib.format.write_array(b, np.asarray(arrays[k], order="C"), allow_pickle=False)
            zi = zipfile.ZipInfo(k + ".npy", (1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, b.getvalue(), compresslevel=9)
    return buf.getvalue()


def find(root: Path, spec: dict) -> dict | None:
    """Manifest record for the .frd + deck checksums of an import specification whose file exists, else None."""
    mp = Path(root) / FOLDER / "manifest.json"
    if not mp.is_file():
        return None
    files = spec.get("files", {})
    want = tuple((files.get(r) or {}).get("sha256") for r in ("frd", "inp"))
    for rec in json.loads(mp.read_text(encoding="utf-8")).get("files", []):
        if None not in want and (rec["frd_sha256"], rec["inp_sha256"]) == want and (mp.parent / rec["file"]).is_file():
            return {**rec, "path": mp.parent / rec["file"]}
    return None


def load(rec: dict, spec: dict, node_ids: np.ndarray) -> dict:
    """The modes record of gui.fem.FemModel (translations in deck-node order node_ids); raises ModalDisplayError."""
    raw = Path(rec["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != rec["sha256"]:
        raise ModalDisplayError(f"{rec['file']}: SHA-256 differs from {FOLDER}/manifest.json")
    if spec.get("frame") is not None or spec["units"]["length"] != "m":
        raise ModalDisplayError("the specification transforms the model; the compact modes are stored for the identity frame in metres")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        if meta.get("schema") != SCHEMA or meta["frd_sha256"] != rec["frd_sha256"] or meta["inp_sha256"] != rec["inp_sha256"]:
            raise ModalDisplayError(f"{rec['file']}: metadata do not match the manifest")
        ids, mode_id, f = z["node_id"], z["mode_id"], z["freq_hz"]
        if not np.array_equal(ids, node_ids):
            raise ModalDisplayError("node ids differ from the deck")
        want = spec.get("modes")
        if want is not None and list(want) != mode_id.tolist():
            raise ModalDisplayError("mode list differs from the specification")
        T = decode(z["digits"], z["exponent"])
    return {"mode_id": [int(x) for x in mode_id], "freq_hz": [float(x) for x in f], "translation": T,
            "dataset_id": meta["dataset_id"], "normalization_status": meta["normalization_status"],
            "frame": "canonical structural frame of the import (vectors rotated by R)", "max_coordinate_deviation_m": 0.0}
