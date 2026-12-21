"""M11.1 OI-63 PROTOTYPE (non-frozen; CP-008): crash-safe, concurrency-safe aero-matrix store.

`AtomicStore` subclasses the pinned `tools/aerocase/aeromatrix.Store` and overrides exactly `load_with_check` and `save`
(plus a new `recover`); the method bodies are the proposed replacement text for aeromatrix.py (CP-008). The stored file
format (schema, meta, checksums) is unchanged, so every existing verified entry loads byte-identically.

Write protocol (`save`):
 1. serialise to bytes in memory (unchanged `_npz_bytes`);
 2. write to a UNIQUE temporary file in the SAME directory (".<mid>.<uuid>.tmp": same filesystem, so the publish is a
    rename / hard link, never a copy), flush, fsync, close;
 3. re-read the temporary file and verify it completely (load + schema + identifier + record + every array checksum +
    Qss equality with the input): a short or damaged write is never published;
 4. publish WITHOUT overwrite: os.link(tmp, final) (atomic, fails if final exists), fallback os.rename on Windows
    (also fails if final exists); then remove the temporary file. Exactly one writer wins; a loser verifies the winner's
    entry and returns it if equal, otherwise refuses (write-once, as before);
 5. a pre-existing entry that is DAMAGED (cannot be read / fails verification) is never overwritten in place: it is
    renamed to "<mid>.npz.damaged-<utc>-<uuid>" (kept as evidence) and the new entry is published by step 4.
Read protocol (`load_with_check`): the file is read into memory and parsed there (np.load on a damaged zip leaks its
file handle, which on Windows locks the file against the quarantine rename: measured in M11.1); any failure to read the container (truncated zip, bad member, missing key, bad
JSON) is an AERO_MATRIX_PROVENANCE problem (as a checksum mismatch already is), never an uncaught BadZipFile.
`recover()`: lists damaged entries and removes ONLY stale temporary files (older than `stale_s`) of this store (exact
name pattern ".<mid>.<32 hex>.tmp"); valid entries are never touched.
M11.1 review r24 (resolved here): quarantine only for a damaged FILE (DamagedEntry), never for a request mismatch;
race-safe quarantine (byte digest check, move back); no-clobber quarantine moves; POSIX directory fsync after publish.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
import time
import uuid
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "tools", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from aerocase import aeromatrix as am  # noqa: E402
from aerocase.aeromatrix import STORE_SCHEMA, AeroMatrixError, _p as _prob, array_sha, identifier  # noqa: E402
from aerocase.modaldata import _npz_bytes  # noqa: E402

READ_ERRORS = (zipfile.BadZipFile, EOFError, ValueError, KeyError, OSError, json.JSONDecodeError, TypeError)


class DamagedEntry(AeroMatrixError):
    """The FILE is damaged (unreadable container, schema, identifier / stored-record inconsistency, checksum): the only
    condition under which `save` quarantines. `sha256` identifies the exact bytes judged damaged (review r24 F1)."""

    def __init__(self, problems, sha256: str | None):
        super().__init__(problems)
        self.sha256 = sha256


class AtomicStore(am.Store):
    TMP_SUFFIX = ".tmp"
    TMP_RE = re.compile(r"^\.(?P<mid>.+)\.(?P<uuid>[0-9a-f]{32})\.tmp$")   # exactly this store's temporaries (r24 F4)

    # ------------------------------------------------------------------------------------------------ read
    def _read_verified(self, p: Path, mid: str, record: dict) -> tuple[np.ndarray, dict]:
        raw = p.read_bytes()                             # FileNotFoundError propagates (absent entry)
        digest = hashlib.sha256(raw).hexdigest()
        try:                                             # parse from memory: np.load on a DAMAGED zip leaks its
            with np.load(io.BytesIO(raw), allow_pickle=False) as d:  # file handle (Windows: file then locked)
                a = {k: d[k] for k in d.files}
            meta = json.loads(str(a.pop("meta_json")[()]))
        except READ_ERRORS as e:
            raise DamagedEntry([_prob("AERO_MATRIX_PROVENANCE",
                                      f"store file {p}: unreadable container ({type(e).__name__}: {e})")], digest) from None
        damage = []                                      # properties of the FILE alone
        if meta.get("schema") != STORE_SCHEMA:
            damage.append("schema")
        if meta.get("identifier") != mid or identifier(meta.get("record", {})) != mid:
            damage.append("identifier does not match the stored record")
        sums = meta.get("array_sha256", {})
        if set(sums) != set(a) or any(array_sha(v) != sums[k] for k, v in a.items()):
            damage.append("array checksum mismatch")
        if damage:
            raise DamagedEntry([_prob("AERO_MATRIX_PROVENANCE", f"store file {p}: {'; '.join(damage)}")], digest)
        if meta.get("record") != record:                 # an intact file that is not the requested one: a REQUEST
            raise AeroMatrixError([_prob("AERO_MATRIX_PROVENANCE",   # problem, never grounds for quarantine (r24 F2)
                                         f"store file {p}: stored record differs from the requested inputs")])
        return a["Qss"], meta.get("check", {})

    def load_with_check(self, mid: str, record: dict) -> tuple[np.ndarray, dict] | None:
        p = self.path(mid)
        try:
            return self._read_verified(p, mid, record)
        except FileNotFoundError:
            return None

    # ------------------------------------------------------------------------------------------------ write
    def _publish(self, tmp: Path, p: Path) -> bool:
        """Atomic no-overwrite publish. True if this call created p; False if p existed already."""
        try:
            os.link(tmp, p)
            return True
        except FileExistsError:
            return False
        except (OSError, NotImplementedError):          # no hard links (e.g. FAT / some network shares)
            if os.name != "nt":
                raise                                    # POSIX rename overwrites: never used as a fallback there
            try:
                os.rename(tmp, p)                        # Windows: fails with FileExistsError if p exists
                return True
            except FileExistsError:
                return False

    def save(self, mid: str, record: dict, Qss: np.ndarray, check: dict) -> Path:
        if identifier(record) != mid:                    # caller error: refuse before touching anything (r24 F2)
            raise AeroMatrixError([_prob("AERO_MATRIX_PROVENANCE", f"identifier {mid} does not match the record")])
        p = self.path(mid)
        arrays = {"Qss": np.ascontiguousarray(Qss), "k": np.array([float(k) for k in record["k_nodes"]]),
                  "mach": np.array(float(record["mach"]))}
        meta = {"schema": STORE_SCHEMA, "identifier": mid, "record": record, "check": check,
                "array_sha256": {k: array_sha(v) for k, v in sorted(arrays.items())},
                "statement": "numerical cache of Q_ss for exactly the recorded inputs; reuse is not physical validation"}
        b = _npz_bytes({**arrays, "meta_json": np.array(json.dumps(meta, sort_keys=True, separators=(",", ":")))})
        self.dir.mkdir(parents=True, exist_ok=True)
        for _attempt in range(3):                        # bounded: at most three attempts (one quarantine each)
            if p.exists():
                try:
                    old, _ = self._read_verified(p, mid, record)
                except FileNotFoundError:
                    continue                             # quarantined by a concurrent writer: retry the publish
                except DamagedEntry as e:
                    self._quarantine(p, e.sha256)        # damaged: kept as evidence, never overwritten in place
                    continue
                if not np.array_equal(old, Qss):
                    raise AeroMatrixError([_prob("AERO_MATRIX_PROVENANCE", f"refusing to overwrite {p} with different content")])
                return p
            tmp = self.dir / f".{mid}.{uuid.uuid4().hex}{self.TMP_SUFFIX}"
            try:
                with open(tmp, "xb") as fh:
                    fh.write(b)
                    fh.flush()
                    os.fsync(fh.fileno())
                got, _ = self._read_verified(tmp, mid, record)       # verify what is ON DISK before publishing
                if not np.array_equal(got, Qss):
                    raise AeroMatrixError([_prob("AERO_MATRIX_PROVENANCE", f"temporary file {tmp} does not reproduce Q_ss")])
                created = self._publish(tmp, p)
                if created:
                    self._fsync_dir()
            finally:
                try:
                    tmp.unlink()
                except FileNotFoundError:
                    pass
            if created:
                return p
            # lost the race: loop once more and verify the winner's entry (equal -> return, different -> refuse)
        raise AeroMatrixError([_prob("AERO_MATRIX_PROVENANCE", f"could not publish {p} (repeatedly damaged or contended)")])

    def _fsync_dir(self) -> None:
        """Durability of the publish (review r24 F5): fsync the directory entry where the OS allows it (POSIX). On
        Windows a directory cannot be opened for fsync; NTFS journals the metadata change."""
        if os.name == "nt":
            return
        fd = os.open(self.dir, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _move_noclobber(self, src: Path, dst: Path) -> None:
        """Move src to dst, never replacing an existing dst (review r24 F6: POSIX rename overwrites)."""
        if os.name == "nt":
            os.rename(src, dst)                          # raises FileExistsError if dst exists
            return
        os.link(src, dst)                                # raises FileExistsError if dst exists
        os.unlink(src)

    def _quarantine(self, p: Path, damaged_sha256: str | None) -> Path | None:
        """Move the entry judged damaged aside. Race-safe (review r24 F1): the moved bytes are compared with the bytes
        that were judged damaged; if a concurrent writer had published a VALID entry in between, it is moved back
        (no-overwrite) and nothing is lost or mislabelled."""
        for _ in range(3):
            q = p.with_name(f"{p.name}.damaged-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex}")
            try:
                self._move_noclobber(p, q)
                break
            except FileNotFoundError:
                return None                              # already moved by a concurrent writer
            except FileExistsError:
                continue                                 # quarantine-name collision: new name
        else:
            return None
        if damaged_sha256 is not None and hashlib.sha256(q.read_bytes()).hexdigest() != damaged_sha256:
            try:
                self._move_noclobber(q, p)               # not the damaged file: put it back
                return None
            except FileExistsError:                      # p re-published meanwhile: keep the moved file, labelled
                d = q.with_name(q.name.replace(".damaged-", ".displaced-"))
                self._move_noclobber(q, d)
                return d
        return q

    # ------------------------------------------------------------------------------------------------ recovery
    def recover(self, stale_s: float = 3600.0, now: float | None = None) -> dict:
        """Report damaged entries (quarantined files and unreadable *.npz); remove stale temporary files only."""
        now = time.time() if now is None else now
        out = {"removed_temporary": [], "kept_recent_temporary": [], "quarantined": [], "unreadable_entries": []}
        if not self.dir.is_dir():
            return out
        for f in sorted(self.dir.iterdir()):
            if self.TMP_RE.match(f.name):
                try:
                    if now - f.stat().st_mtime > stale_s:
                        f.unlink()
                        out["removed_temporary"].append(f.name)
                    else:
                        out["kept_recent_temporary"].append(f.name)  # may belong to a running writer
                except FileNotFoundError:                # removed by its writer meanwhile (r24 F4)
                    pass
            elif ".npz.damaged-" in f.name or ".npz.displaced-" in f.name:
                out["quarantined"].append(f.name)
            elif f.suffix == ".npz":
                try:
                    with np.load(io.BytesIO(f.read_bytes()), allow_pickle=False) as d:
                        json.loads(str(d["meta_json"][()]))
                except READ_ERRORS:
                    out["unreadable_entries"].append(f.name)
        return out
