"""Structural-DOF aerodynamic matrices Q_ss(M, k) of a coupling: identity, store, cost, computation, legacy caches
(M9.5 Task 4 / 13; docs/m9_5_preregistration.md §3.3).

    Q_ss(M, k) = H_l^T diag(A_p n_z) A(M, k)^-1 (H_xj + i (k / b_ref) H_j)      [m per structural DOF^2]
    Q_hh(M, k) = Phi_s^T Q_ss(M, k) Phi_s                                       [m]  (unit modal mass: f = q_inf Q xi [N])

(formulation Eq. 3.6a rearranged; identical to tools/m3b/compute_qss.py, verified there against ``gaf_at`` to 1.2e-15).
Q_ss depends on the aero mesh, the DLM kernel / steady part / symmetry, M, the k nodes, b_ref and the coupling
operators, NOT on the modes; a modal basis change (permutation, sign, scaling) is applied by Phi_s only.

Sources, in the order a run lists them:
* ``store``  generic content-addressed files ``<dir>/<id>.npz`` (``aerocase-aero-matrix/1``). The identifier is the
  SHA-256 of a canonical record of EVERY input that influences Q_ss, including the software revision (SHA-256 of
  src/agard_flutter/aero3d/*.py and of this module, NumPy / SciPy versions). Files are written once, never overwritten,
  and re-verified (identifier, record, array checksums) on every read.
* ``legacy_registry``  the AGARD Q_ss caches of M3b / M7 (unversioned files, external assets). Accepted for a
  coupling ONLY after explicit equivalence checks (file SHA-256; M, k, b_ref; mesh corners vs agard_mesh; interface
  points mapped one-to-one to the cache joints; operators vs the M5 operators rebuilt on the joints <= 1e-10). The
  cache is then permuted into the coupling's DOF order. Reuse of a cache is a NUMERICAL identity statement, never a
  physical validation.
Computation (only if the run allows it and the estimate is within budget): ``assemble_aic`` + LU (frozen), and the
identity Phi^T Q_ss Phi = gaf_at(...) is checked at one (M, k) per table.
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
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from .meshio import array_sha  # noqa: E402
from .modaldata import _npz_bytes  # noqa: E402

STORE_SCHEMA = "aerocase-aero-matrix/1"      # storage-format identity (unchanged by CP-009)
RECORD_KIND = "structural_dof_aero_matrix/2"  # CP-009 (M11.3): semantic identity record (operator + numerics, no writer)
LEGACY_RECORD_KIND = "structural_dof_aero_matrix/1"   # M9.5 / CP-008 records (software.generator_sha256); read-only
OPERATOR_ALGORITHM = "Qss=H_l^T diag(A_p n_z) A(M,k)^-1 (H_xj + i k/b_ref H_j); assemble_aic + LU/1"
OPERATOR_FUNCTION = "compute"                 # the function whose normalised token stream is the operator fingerprint
LEGACY_GENERATORS = Path(__file__).with_name("legacy_generators.json")
OPERATOR_TOL = 1e-10          # legacy equivalence: max |dH| / max |H| per operator
MESH_TOL_REL = 1e-12          # legacy equivalence: corners vs agard_mesh, relative to the span
POINT_TOL_M = 1e-12           # legacy equivalence: interface point -> cache joint
GAF_IDENTITY_TOL = 1e-12      # computed tables: Phi^T Q_ss Phi vs gaf_at
COST_REF = {"n_panels": 2048, "s_per_case": 345.0, "source": "work/m3b/qss_32x64_M0p499_perf.json (mean 348 s), "
            "M0p678 (342 s); conservative for small meshes (M9.4 A5: 512 panels 6.5 s)"}


class AeroMatrixError(ValueError):
    def __init__(self, problems: list[dict]):
        self.problems = problems
        super().__init__("; ".join(f"{p['code']}: {p['message']}" for p in problems))


def _p(code, msg, where="aero_matrices"):
    return {"code": code, "where": where, "message": msg}


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def aero3d_tree_sha256(root: Path = ROOT) -> str:
    """SHA-256 of the frozen DLM package src/agard_flutter/aero3d/*.py (name + bytes, sorted)."""
    h = hashlib.sha256()
    for p in sorted((Path(root) / "src/agard_flutter/aero3d").glob("*.py")):
        h.update(p.name.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def operator_fingerprint(source: str, name: str = OPERATOR_FUNCTION) -> str:
    """CP-009: fingerprint of the Q_ss operator implementation = SHA-256 of the token stream of the top-level function
    ``name`` in ``source`` with comments, blank lines and the docstring removed (token type + string; whitespace inside
    a line is not a token). Independent of the Python version's ``ast.dump`` format and of everything else in the
    module (store, legacy adapter, cost model), so a storage / writer refactor does not change it while ANY change to
    the statements of ``compute`` does. Raises AeroMatrixError if the function is absent or defined more than once."""
    import ast
    import tokenize
    tree = ast.parse(source)
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(fns) != 1:
        raise AeroMatrixError([_p("AERO_MATRIX_PROVENANCE", f"operator function {name!r} defined {len(fns)} times")])
    f = fns[0]
    lines = source.splitlines(keepends=True)
    first = min([f.lineno] + [d.lineno for d in f.decorator_list])
    seg = "".join(lines[first - 1:f.end_lineno])
    doc = None
    if f.body and isinstance(f.body[0], ast.Expr) and isinstance(getattr(f.body[0], "value", None), ast.Constant) \
            and isinstance(f.body[0].value.value, str):
        doc = (f.body[0].lineno - first + 1, f.body[0].col_offset)
    skip = {tokenize.COMMENT, tokenize.NL, tokenize.ENCODING, tokenize.ENDMARKER}
    h = hashlib.sha256()
    drop_newline = False
    for t in tokenize.generate_tokens(io.StringIO(seg).readline):
        if t.type in skip:
            continue
        if doc is not None and t.type == tokenize.STRING and t.start == doc:
            drop_newline = True                          # the docstring statement and its NEWLINE
            continue
        if drop_newline and t.type == tokenize.NEWLINE:
            drop_newline = False
            continue
        h.update(f"{tokenize.tok_name[t.type]}\0{t.string}\0".encode())
    return h.hexdigest()


def operator_identity() -> dict:
    """CP-009 (M11.3) MATHEMATICAL OPERATOR identity: what maps the recorded inputs to Q_ss. The algorithm label, the
    frozen DLM package (aero3d tree) and the fingerprint of ``compute`` (the statements that assemble Q_ss). Not the
    writer: a change to the store / legacy / cost code of this module leaves it unchanged."""
    return {"algorithm": OPERATOR_ALGORITHM, "aero3d_tree_sha256": aero3d_tree_sha256(),
            "compute_fingerprint_sha256": operator_fingerprint(Path(__file__).read_text(encoding="utf-8"))}


def numerical_provenance() -> dict:
    """CP-009 NUMERICAL PROVENANCE that can change Q_ss bitwise for an unchanged operator: NumPy / SciPy (LAPACK LU)
    versions and the result dtype. Part of the identifier (conservative: a version change re-keys)."""
    import scipy
    return {"numpy": np.__version__, "scipy": scipy.__version__, "dtype": "complex128"}


def writer_provenance() -> dict:
    """CP-009 WRITER implementation identity: provenance only (stored in the entry meta, NOT in the identifier)."""
    return {"aeromatrix_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "store_schema": STORE_SCHEMA,
            "record_kind": RECORD_KIND}


def software_revision(generator_sha256: str | None = None) -> dict:
    """LEGACY (record kind /1) software block: aero3d tree + generator_sha256 (SHA-256 of the aeromatrix.py that wrote
    the entry) + NumPy / SciPy. Used only to reconstruct the records of M9.5 / CP-008 entries for read-only lookup."""
    import scipy
    g = generator_sha256 or hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return {"aero3d_tree_sha256": aero3d_tree_sha256(), "generator_sha256": g, "numpy": np.__version__,
            "scipy": scipy.__version__}


def _problem_record(corners: np.ndarray, H_j, H_xj, H_l, mach: float, k_nodes, b_ref: float, kernel: str, symmetry: str,
                    steady: str) -> dict:
    """The INPUTS of Q_ss (mesh, operators, M, k nodes, b_ref, DLM options); identical in record kinds /1 and /2."""
    return {"aero_mesh_corners_sha256": array_sha(np.ascontiguousarray(corners, float)),
            "n_panels": int(len(corners)), "operators_sha256": {"H_j": array_sha(H_j), "H_xj": array_sha(H_xj), "H_l": array_sha(H_l)},
            "n_dof": int(H_j.shape[1]), "mach": repr(float(mach)), "k_nodes": [repr(float(k)) for k in k_nodes],
            "b_ref_m": repr(float(b_ref)), "kernel": kernel, "symmetry": symmetry, "steady": steady}


def identity_record(corners: np.ndarray, H_j, H_xj, H_l, mach: float, k_nodes, b_ref: float, kernel: str, symmetry: str,
                    steady: str = "vlm") -> dict:
    """CP-009 identity record (kind /2) = inputs + operator identity + numerical provenance. The identifier is the
    SHA-256 of its canonical JSON (``identifier``)."""
    return {"kind": RECORD_KIND, **_problem_record(corners, H_j, H_xj, H_l, mach, k_nodes, b_ref, kernel, symmetry, steady),
            "operator": operator_identity(), "numerics": numerical_provenance()}


def legacy_identity_records(record: dict, registry: Path = LEGACY_GENERATORS) -> list[tuple[dict, dict]]:
    """CP-009 read-only legacy lookup: the kind-/1 records under which a COMMITTED, operator-identical earlier writer
    would have stored exactly the inputs of the kind-/2 ``record``. A registered generator is admissible only if its
    recorded operator fingerprint equals the CURRENT one and the current operator identity's algorithm is the one the
    registry was proven for; the aero3d tree and NumPy / SciPy of the reconstructed record are the CURRENT ones, so a
    legacy entry matches only if those were identical when it was written. Unregistered (e.g. uncommitted) writers are
    never admissible. Returns [(generator entry, legacy record)]."""
    if record.get("kind") != RECORD_KIND:
        raise AeroMatrixError([_p("AERO_MATRIX_PROVENANCE", f"legacy lookup needs a {RECORD_KIND} record")])
    reg = json.loads(Path(registry).read_text(encoding="utf-8"))
    op, nm = record["operator"], record["numerics"]
    if reg.get("schema") != "aerocase-legacy-generators/1" or reg.get("operator_algorithm") != op["algorithm"] \
            or nm.get("dtype") != "complex128":
        return []
    prob = {k: v for k, v in record.items() if k not in ("kind", "operator", "numerics")}
    out = []
    for g in reg["generators"]:
        if g["compute_fingerprint_sha256"] != op["compute_fingerprint_sha256"]:
            continue
        sw = {"aero3d_tree_sha256": op["aero3d_tree_sha256"], "generator_sha256": g["generator_sha256"],
              "numpy": nm["numpy"], "scipy": nm["scipy"]}
        out.append((g, {"kind": LEGACY_RECORD_KIND, **prob, "software": sw}))
    return out


def identifier(record: dict) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def estimate(n_panels: int, n_cases: int) -> dict:
    """Conservative cost of n_cases (M, k) AIC assemblies + LU from the largest measured case: t ~ n^2 below it (assembly
    dominated; conservative, M9.4/M9.5 measurements) and t ~ n^3 above it (the LU term grows fastest; M9.5 review F5)."""
    r = n_panels / COST_REF["n_panels"]
    per = COST_REF["s_per_case"] * (r ** 2 if r <= 1.0 else r ** 3)
    return {"n_panels": int(n_panels), "n_cases": int(n_cases), "s_per_case": per, "wall_s": per * n_cases,
            "aic_bytes": 16 * n_panels * n_panels, "peak_bytes_estimate": 4 * 16 * n_panels * n_panels,
            "basis": COST_REF}


@dataclass
class Resolution:
    mach: float
    Qss: np.ndarray | None                 # (n_k, n_dof, n_dof) in the coupling's DOF order
    provider: str                          # legacy_cache_operator_equivalent | store | computed | missing
    record: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------------------- store
READ_ERRORS = (zipfile.BadZipFile, EOFError, ValueError, KeyError, OSError, json.JSONDecodeError, TypeError)


class DamagedEntry(AeroMatrixError):
    """The FILE is damaged (unreadable container, schema, identifier / stored-record inconsistency, checksum): the only
    condition under which `save` quarantines. `sha256` identifies the exact bytes judged damaged (review r24 F1)."""

    def __init__(self, problems, sha256: str | None):
        super().__init__(problems)
        self.sha256 = sha256



class Store:
    """Write-once store of Q_ss entries (schema aerocase-aero-matrix/1). M11.2 (CP-008, OI-63): crash- and
    concurrency-safe protocol, ported unchanged from the M11.1 prototype tools/m11_1/atomic_store.py (15 fault-injection
    tests there; tests/unit/test_aeromatrix_atomic_store.py here). The stored FILE FORMAT is unchanged, so every
    existing verified entry loads byte-identically.

    save: in-memory serialisation; UNIQUE temporary file ".<mid>.<uuid32>.tmp" in the same directory (exclusive create,
    flush, fsync); complete re-verification of the temporary file (schema, identifier, record, every array checksum,
    Q_ss equality) before publication; atomic NO-OVERWRITE publication (os.link; on Windows os.rename, which also
    refuses an existing target); POSIX directory fsync. Exactly one concurrent writer wins; a loser verifies the winner
    (equal -> returns it, different -> refuses: write-once). A DAMAGED existing entry is never overwritten in place: it
    is moved aside to "<mid>.npz.damaged-<utc>-<uuid>" (race-safe: byte digest re-checked after the move) and kept as
    evidence. An identifier that does not match the record is refused before anything is written.
    load_with_check: the file is read into memory and parsed there; an unreadable container (truncated zip, bad member,
    bad JSON) or a schema / identifier / checksum fault raises DamagedEntry (an AERO_MATRIX_PROVENANCE problem), never
    an uncaught BadZipFile; an intact entry of DIFFERENT inputs raises AeroMatrixError (request problem, no quarantine).
    recover: reports quarantined and unreadable entries and removes ONLY stale temporary files of this store (exact
    name pattern); valid entries are never touched."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)

    def path(self, mid: str) -> Path:
        return self.dir / f"{mid}.npz"

    def load(self, mid: str, record: dict) -> np.ndarray | None:
        r = self.load_with_check(mid, record)
        return None if r is None else r[0]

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
            raise DamagedEntry([_p("AERO_MATRIX_PROVENANCE",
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
            raise DamagedEntry([_p("AERO_MATRIX_PROVENANCE", f"store file {p}: {'; '.join(damage)}")], digest)
        if meta.get("record") != record:                 # an intact file that is not the requested one: a REQUEST
            raise AeroMatrixError([_p("AERO_MATRIX_PROVENANCE",   # problem, never grounds for quarantine (r24 F2)
                                         f"store file {p}: stored record differs from the requested inputs")])
        return a["Qss"], meta.get("check", {})

    def load_with_check(self, mid: str, record: dict) -> tuple[np.ndarray, dict] | None:
        p = self.path(mid)
        try:
            return self._read_verified(p, mid, record)
        except FileNotFoundError:
            return None

    def load_legacy(self, record: dict, registry: Path = LEGACY_GENERATORS) -> tuple[np.ndarray, dict, dict] | None:
        """CP-009 READ-ONLY legacy lookup for a kind-/2 ``record``: entries written by registered, operator-identical
        committed writers under a kind-/1 identifier (``legacy_identity_records``). Every hit is fully re-verified
        (schema, identifier, stored record == reconstructed record, array checksums). Nothing is ever written, moved
        or quarantined here: a damaged legacy file raises DamagedEntry (reported, left in place). Several hits must
        carry identical Q_ss array checksums (else AERO_MATRIX_PROVENANCE: ambiguous). Returns (Q_ss, check, legacy
        block) or None."""
        hits = []
        for g, rec in legacy_identity_records(record, registry):
            mid = identifier(rec)
            r = self.load_with_check(mid, rec)
            if r is not None:
                hits.append((g, mid, rec, r))
        if not hits:
            return None
        sums = {array_sha(np.ascontiguousarray(h[3][0])) for h in hits}
        if len(sums) != 1:
            raise AeroMatrixError([_p("AERO_MATRIX_PROVENANCE", "ambiguous legacy entries for one semantic identity: "
                                      f"{[h[1][:12] for h in hits]} carry different Q_ss")])
        g, mid, rec, (Q, chk) = hits[0]
        block = {"identifier": mid, "record": rec, "path": str(self.path(mid)),
                 "generator": {k: g[k] for k in ("generator_sha256", "commit", "compute_fingerprint_sha256")},
                 "equivalent_entries": [h[1] for h in hits[1:]], "qss_sha256": sums.pop(),
                 "rule": "CP-009: kind-/1 entry of a registered committed writer whose compute fingerprint equals the "
                         "current operator; aero3d tree, NumPy, SciPy and every input identical; read-only"}
        return Q, chk, block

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
            raise AeroMatrixError([_p("AERO_MATRIX_PROVENANCE", f"identifier {mid} does not match the record")])
        p = self.path(mid)
        arrays = {"Qss": np.ascontiguousarray(Qss), "k": np.array([float(k) for k in record["k_nodes"]]),
                  "mach": np.array(float(record["mach"]))}
        meta = {"schema": STORE_SCHEMA, "identifier": mid, "record": record, "check": check, "writer": writer_provenance(),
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
                    raise AeroMatrixError([_p("AERO_MATRIX_PROVENANCE", f"refusing to overwrite {p} with different content")])
                return p
            tmp = self.dir / f".{mid}.{uuid.uuid4().hex}{self.TMP_SUFFIX}"
            try:
                with open(tmp, "xb") as fh:
                    fh.write(b)
                    fh.flush()
                    os.fsync(fh.fileno())
                got, _ = self._read_verified(tmp, mid, record)       # verify what is ON DISK before publishing
                if not np.array_equal(got, Qss):
                    raise AeroMatrixError([_p("AERO_MATRIX_PROVENANCE", f"temporary file {tmp} does not reproduce Q_ss")])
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
        raise AeroMatrixError([_p("AERO_MATRIX_PROVENANCE", f"could not publish {p} (repeatedly damaged or contended)")])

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


# ----------------------------------------------------------------------------------------------------- computation
def compute(mesh, H_j, H_xj, H_l, mach: float, k_nodes, b_ref: float, kernel: str, symmetry: str,
            phi_check: np.ndarray | None = None, steady: str = "vlm") -> tuple[np.ndarray, dict]:
    """Q_ss at every k node (frozen ``assemble_aic`` + LU). Optional identity check against ``gaf_at``.

    Returns (Q_ss, check, wall_s). ``check`` is deterministic (it is stored and reported in the results); the wall time is
    returned separately so that results do not depend on whether the matrices were computed or reused (F1)."""
    from scipy.linalg import lu_factor, lu_solve
    from agard_flutter.aero3d.aic import assemble_aic
    from agard_flutter.coupling.gaf import gaf_at
    from agard_flutter.coupling.operators import CouplingOperators
    fz = mesh.area * mesh.normal[:, 2]
    n = H_j.shape[1]
    Q = np.zeros((len(k_nodes), n, n), complex)
    t0 = time.perf_counter()
    for ik, k in enumerate(k_nodes):
        A = assemble_aic(mesh, float(mach), float(k), float(b_ref), kernel, steady=steady, symmetry=symmetry).A.astype(complex)
        X = lu_solve(lu_factor(A), H_xj + 1j * (float(k) / b_ref) * H_j)
        Q[ik] = H_l.T @ (fz[:, None] * X)
    wall = time.perf_counter() - t0
    check = {}
    if phi_check is not None:
        ik = int(np.argmin(np.abs(np.asarray(k_nodes) - 0.5 * max(k_nodes))))
        ops = CouplingOperators(H_j=H_j, H_xj=H_xj, H_l=H_l, method="generic", mesh_label=mesh.label, spline_condition=0.0)
        Qd = gaf_at(mesh, ops, phi_check, float(mach), float(k_nodes[ik]), float(b_ref), kernel, symmetry)
        Qa = phi_check.T @ Q[ik] @ phi_check
        err = float(np.abs(Qa - Qd).max() / np.abs(Qd).max())
        check.update({"gaf_at_identity_k": float(k_nodes[ik]), "gaf_at_identity_rel_err": err, "tolerance": GAF_IDENTITY_TOL})
        if not err <= GAF_IDENTITY_TOL:
            raise AeroMatrixError([_p("AERO_MATRIX_INCOMPATIBLE", f"Phi^T Q_ss Phi differs from gaf_at by {err:.3g}")])
    return Q, check, wall


# -------------------------------------------------------------------------------------------------- legacy adapter
def _point_map(xy_gen: np.ndarray, xy_old: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree
    d, j = cKDTree(xy_old).query(xy_gen)
    if d.max() > POINT_TOL_M or len(set(j.tolist())) != len(j) or len(j) != len(xy_old):
        raise AeroMatrixError([_p("AERO_MATRIX_INCOMPATIBLE", f"interface points do not map one-to-one onto the cache joints "
                                  f"(max distance {d.max():.3g} m, {len(xy_gen)} vs {len(xy_old)} points)")])
    return j


class LegacyRegistry:
    """AGARD Q_ss caches of M3b / M7 (registry JSON: path, sha256, mesh, kernel, symmetry, steady, arrays, operators)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.doc = json.loads(self.path.read_text(encoding="utf-8"))
        self._m5 = {}

    def entries(self, mach: float):
        return [e for e in self.doc["entries"] if float(e["mach"]) == float(mach)]

    def _m5_operators(self, e, joints, method_m5, constrained):
        from agard_flutter.aero3d.planforms import agard_mesh, load_agard_planform
        from agard_flutter.coupling.operators import build_operators
        key = (e["mesh"]["n_chord"], e["mesh"]["n_span"], method_m5)
        if key not in self._m5:
            pf = load_agard_planform()
            mesh = agard_mesh(e["mesh"]["n_chord"], e["mesh"]["n_span"])
            kw = {"constrained": constrained} if method_m5 == "ips_rot" else {}
            self._m5[key] = (mesh, build_operators(mesh, joints[:, 0], joints[:, 1], method_m5, pf, **kw))
        return self._m5[key]

    def resolve(self, cv, mach: float, k_nodes, b_ref: float, kernel: str, symmetry: str, steady: str = "vlm"):
        """(Qss in the coupling's DOF order, record) from the first matching entry, or None if no entry applies.
        Raises AeroMatrixError if an entry for this Mach exists but fails a check (never silently skipped)."""
        cands = [e for e in self.entries(mach) if cv.method in e["arrays"]]
        if not cands:
            return None
        e = cands[0]
        P = []
        p = (ROOT / e["path"]).resolve()
        if not p.exists():
            raise AeroMatrixError([_p("AERO_MATRIX_MISSING", f"legacy cache {e['path']} is not present (external asset; "
                                      "restore with tools/external_assets.py)")])
        sha = _sha_file(p)
        man = json.loads((ROOT / self.doc["external_assets_manifest"]).read_text(encoding="utf-8"))
        man_sha = {f["path"]: f["sha256"] for f in man["files"]}.get(e["path"])
        if sha != e["sha256"] or man_sha != e["sha256"]:
            raise AeroMatrixError([_p("AERO_MATRIX_PROVENANCE", f"legacy cache {e['path']}: SHA-256 {sha[:12]}… does not match "
                                      f"the registry / external-assets manifest")])
        for k_, v in (("kernel", kernel), ("symmetry", symmetry), ("steady", steady)):
            if e[k_] != v:
                P.append(_p("AERO_MATRIX_INCOMPATIBLE", f"legacy cache {k_} {e[k_]!r} != case {v!r}"))
        with np.load(p, allow_pickle=False) as d:
            machs, kk, bb = d["machs"], d["k"], float(d["b_ref"])
            joints = np.column_stack([d["joint_x"], d["joint_y"]])
            cons = d["constrained"].astype(bool)
            im = [i for i, M in enumerate(machs) if float(M) == float(mach)]
            Qold = d[e["arrays"][cv.method]][im[0]] if im else None
        if not im:
            P.append(_p("AERO_MATRIX_INCOMPATIBLE", f"M = {mach} not in the legacy cache"))
        if not (len(kk) == len(k_nodes) and np.array_equal(kk, np.asarray(k_nodes, float))):
            P.append(_p("AERO_MATRIX_INCOMPATIBLE", "k nodes of the legacy cache differ from the case k grid"))
        if bb != float(b_ref):
            P.append(_p("AERO_MATRIX_INCOMPATIBLE", f"b_ref {bb} of the legacy cache != case {b_ref}"))
        if P:
            raise AeroMatrixError(P)
        mesh_old, ops_old = self._m5_operators(e, joints, e["m5_operators"][cv.method], cons)
        span = float(np.ptp(mesh_old.corners[:, :, 1]))
        if cv.aeromesh.corners.shape != mesh_old.corners.shape:
            raise AeroMatrixError([_p("AERO_MATRIX_INCOMPATIBLE", "panel count / order differs from the legacy mesh")])
        dmesh = float(np.abs(cv.aeromesh.corners - mesh_old.corners).max())
        if dmesh > MESH_TOL_REL * span:
            raise AeroMatrixError([_p("AERO_MATRIX_INCOMPATIBLE", f"mesh corners differ from the legacy mesh by {dmesh:.3g} m "
                                      f"(> {MESH_TOL_REL} x span)")])
        j = _point_map(cv.xy, joints)
        if not np.array_equal(cons[j], cv.constrained):
            raise AeroMatrixError([_p("AERO_MATRIX_INCOMPATIBLE", "constraint flags differ from the cache joints")])
        n = len(j)
        nb = cv.H_j.shape[1] // n
        idx = np.concatenate([b * n + j for b in range(nb)])
        if ops_old.H_j.shape[1] != nb * n:
            raise AeroMatrixError([_p("AERO_MATRIX_INCOMPATIBLE", "DOF layout differs from the legacy operators")])
        dev = {}
        for name in ("H_j", "H_xj", "H_l"):
            Hg, Ho = getattr(cv, name), getattr(ops_old, name)[:, idx]
            dev[name] = float(np.abs(Hg - Ho).max() / np.abs(Ho).max())
        if max(dev.values()) > OPERATOR_TOL:
            raise AeroMatrixError([_p("AERO_MATRIX_INCOMPATIBLE", f"coupling operators differ from the operators the legacy "
                                      f"cache was built with: {dev} (> {OPERATOR_TOL})")])
        Q = np.ascontiguousarray(Qold[:, idx][:, :, idx])
        rec = {"provider": "legacy_cache_operator_equivalent", "path": e["path"], "sha256": sha, "array": e["arrays"][cv.method],
               "built_by": e["built_by"], "source_record": e["source_record"], "mesh": e["mesh"],
               "equivalence": {"operator_max_rel_diff": dev, "operator_tolerance": OPERATOR_TOL,
                               "mesh_corner_max_abs_diff_m": dmesh, "mesh_tolerance_m": MESH_TOL_REL * span,
                               "point_map_identity": bool(np.array_equal(j, np.arange(n))), "k_nodes_equal": True,
                               "b_ref_equal": True, "mach_equal": True},
               "statement": "numerical reuse of a verified cache for operators equal to its own within the stated "
                            "tolerance; not a physical validation"}
        return Q, rec
