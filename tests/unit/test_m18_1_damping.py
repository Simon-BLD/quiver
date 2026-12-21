"""M18.1 Amendment A.6: per-mode damping from the modal dataset, transported dataset -> interface field -> retained
modes (by id) -> run -> results. Independent expected matrices, both conventions, permuted non-consecutive modes,
refusals, the default path unchanged, and an end-to-end run that must reproduce a fresh uniform-g run bitwise (two
fresh runs in the same process environment: platform independent; review B F5).

Every test works on copies (run, case, coupling, interface field) in a temporary directory; nothing in cases/ changes.
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "tools", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from aerocase import flutterrun as FR, interface, modaldata as MD, modalsource as MS  # noqa: E402

PLATE = ROOT / "cases/synthetic_plate/plate.calculix.json"
FIELD = ROOT / "cases/synthetic_plate/plate_interface.npz"
RUN = ROOT / "cases/flutter_runs/synthetic_plate.run.json"
STORED = ROOT / "results/m9_5/synthetic_plate/synthetic_plate__vg_M0p5.flutter.npz"
ZETA = [0.0, 0.01, 0.02, 0.005, 0.03]                    # modes 1..5, distinct, including zero


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _field(damping=None) -> interface.InterfaceField:
    ds = MS.load(PLATE)
    if damping is not None:
        ds = MD.with_damping(ds, damping)
    return interface.extract(ds, {"node_set": "AERO_POINTS"}, None, {"method": "mesh_surface_gradient"})


def clone(tmp: Path, damping=None, *, sd=True, schema="aerocase-flutter-run/1.1", case_damping=None, retained=None,
          ack=True, store: Path | None = None) -> Path:
    """Run + case + coupling + interface field copied to tmp (absolute paths); returns the run file."""
    fpath = tmp / "plate_interface_m18_1.npz"
    fpath.write_bytes(interface.field_bytes(_field(damping)))
    run = json.loads(RUN.read_text(encoding="utf-8"))
    case_src = (RUN.parent / run["case"]).resolve()
    cpl_src = (RUN.parent / run["coupling"]).resolve()
    case = json.loads(case_src.read_text(encoding="utf-8"))
    (tmp / "plate.inp").write_bytes((case_src.parent / "plate.inp").read_bytes())    # relative inputs next to the case
    for inp in case["provenance"]["inputs"]:
        if inp["path"] == "plate_interface.npz":
            inp["path"], inp["sha256"] = fpath.name, _sha(fpath)
    case["structure"]["damping"] = case_damping or {"model": "none"}
    if retained is not None:
        f_all = dict(zip([1, 2, 3, 4, 5], [11.0, 38.5, 61.0, 120.0, 175.0]))
        case["structure"]["modes"]["retained"] = list(retained)
        case["structure"]["modes"]["frequencies"]["value"] = [f_all[m] for m in retained]
    cpl = json.loads(cpl_src.read_text(encoding="utf-8"))
    cpl["interface_field"] = fpath.as_posix()
    cpl["aero_mesh"] = (cpl_src.parent / cpl["aero_mesh"]).resolve().as_posix()
    from aerocase import canonical
    (tmp / "case.case.json").write_bytes(canonical.file_text(canonical.with_checksum(case)).encode("utf-8"))
    (tmp / "cpl.coupling.json").write_text(json.dumps(cpl, indent=1), encoding="utf-8")
    run["schema"] = schema
    run["case"], run["coupling"] = (tmp / "case.case.json").as_posix(), (tmp / "cpl.coupling.json").as_posix()
    for s in run["aero_matrices"]["sources"]:
        s["path"] = (RUN.parent / s["path"]).resolve().as_posix()
    # review C F9: the FIRST store source receives computed matrices -> a temporary store; the repository store (absent
    # in a fresh clone) stays a read-only fallback, so a test never writes into the checkout
    run["aero_matrices"]["sources"].insert(0, {"kind": "store", "path": (store or tmp / "store").as_posix()})
    run["output"]["dir"] = (tmp / "out").as_posix()
    run["acknowledgements"]["structural_damping"] = ack
    if sd:
        run["structural_damping"] = {"model": "from_dataset"}
    (tmp / "run.run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    return tmp / "run.run.json"


# ------------------------------------------------------------------------------------- the transported field
def test_damped_field_differs_from_the_undamped_field_only_by_the_damping():
    plain = interface.field_bytes(_field())
    f = _field({"values": ZETA, "convention": "viscous_zeta", "source": "test"})
    assert np.array_equal(f.modal_damping, ZETA) and f.meta["damping"]["mode_id"] == [1, 2, 3, 4, 5]
    g = copy.deepcopy(f)
    g.modal_damping, g.meta = None, {k: v for k, v in f.meta.items() if k != "damping"}
    assert interface.field_bytes(g) == plain


# -------------------------------------------------------------------------- independent expected system matrices
class _Q:
    """Minimal GAF: mode ids, b_ref and Q(k) (zero); enough for AeroelasticSystem (review B F13: no skip)."""
    def __init__(self, ids):
        self.mode_ids, self.b_ref = tuple(ids), 0.5

    def __call__(self, k):
        return np.zeros((len(self.mode_ids),) * 2, complex)


@pytest.mark.parametrize("conv, vals", [("viscous_zeta", [0.0, 0.02, 0.0065]), ("hysteretic_g", [0.0, 0.04, 0.013])])
def test_system_matrices_with_unequal_frequencies_masses_and_damping(conv, vals):
    f = np.array([3.0, 7.0, 11.0])
    m = np.array([1.5, 0.7, 2.0])
    g = MD.g_from_record(vals, conv)
    assert np.allclose(g, [0.0, 0.04, 0.013], rtol=0, atol=1e-17)
    s = FR.modal_system(f, _Q([7, 2, 9]), rho=1.2, g=g, modal_mass=m, mode_ids=[7, 2, 9])
    w = 2 * np.pi * f
    assert np.array_equal(s.M, np.diag(m))
    assert np.array_equal(s.K, np.diag(m * w**2))
    assert np.allclose(s.B, np.diag([0.0, 0.04 * 0.7 * w[1], 0.013 * 2.0 * w[2]]), rtol=1e-15, atol=0)
    assert np.allclose(s.K_hyst, np.diag(m * w**2 * (1 + 1j * np.array([0.0, 0.04, 0.013]))), rtol=1e-15, atol=0)
    assert np.all(np.diag(s.B) >= 0) and np.all(np.diag(s.K_hyst).imag >= 0)          # dissipative, e^{+i omega t}


# --------------------------------------------------------------------------------- run preparation (no numerics)
def test_retained_modes_permuted_and_non_consecutive_take_their_own_damping(tmp_path):
    run = clone(tmp_path, {"values": ZETA, "convention": "viscous_zeta", "source": "test"}, retained=[4, 1, 3])
    prep = FR.prepare(run, resolve_matrices=False)
    assert prep.retained == [4, 1, 3]
    assert np.array_equal(prep.freq_hz, [120.0, 11.0, 61.0])
    assert np.array_equal(prep.g, [2 * 0.005, 0.0, 2 * 0.02])
    assert any("only at each mode's natural frequency" in w for w in prep.warnings)


def test_hysteretic_g_convention_is_used_as_given(tmp_path):
    run = clone(tmp_path, {"values": [0.0, 0.03, 0.01, 0.0, 0.05], "convention": "hysteretic_g", "source": "test"})
    assert np.array_equal(FR.prepare(run, resolve_matrices=False).g, [0.0, 0.03, 0.01, 0.0])


def test_default_path_is_unchanged(tmp_path):
    run = clone(tmp_path, {"values": ZETA, "convention": "viscous_zeta", "source": "test"}, sd=False,
                case_damping={"model": "hysteretic_uniform", "g": 0.02})
    prep = FR.prepare(run, resolve_matrices=False)
    assert isinstance(prep.g, float) and prep.g == 0.02          # dataset damping present but NOT selected: ignored


@pytest.mark.parametrize("kind, code", [
    ("conflict", "DAMPING_CONFLICT"), ("conflict_g0", "DAMPING_CONFLICT"), ("no_damping_in_field", "DAMPING_UNAVAILABLE"),
    ("no_ack", "STRUCTURAL_DAMPING_UNVERIFIED"), ("schema_1_0", "RUN_INVALID")])
def test_refusals(tmp_path, kind, code):
    kw = {"conflict": dict(damping={"values": ZETA, "convention": "viscous_zeta", "source": "t"},
                           case_damping={"model": "hysteretic_uniform", "g": 0.02}),
          "conflict_g0": dict(damping={"values": ZETA, "convention": "viscous_zeta", "source": "t"},
                              case_damping={"model": "hysteretic_uniform", "g": 0.0}),
          "no_damping_in_field": dict(damping=None),
          "no_ack": dict(damping={"values": ZETA, "convention": "viscous_zeta", "source": "t"}, ack=False),
          "schema_1_0": dict(damping={"values": ZETA, "convention": "viscous_zeta", "source": "t"},
                             schema="aerocase-flutter-run/1")}[kind]
    run = clone(tmp_path, **kw)
    with pytest.raises(FR.RunError) as e:
        FR.prepare(run, resolve_matrices=False)
    assert code in e.value.codes, e.value.codes


@pytest.mark.parametrize("vals", [[0.0, 0.01, float("nan"), 0.0, 0.0], [0.0, -0.01, 0.0, 0.0, 0.0], [0.01, 0.01]])
def test_malformed_dataset_damping_is_refused_before_any_run(vals):
    with pytest.raises(MD.ModalImportError) as e:
        MD.with_damping(MS.load(PLATE), {"values": vals, "convention": "viscous_zeta", "source": "t"})
    assert [p["code"] for p in e.value.problems] == ["DAMPING_INVALID"]


# ------------------------------------------------------------------------------------------------- end to end
def _run(run: Path, out: Path) -> Path:
    r = subprocess.run([sys.executable, str(ROOT / "tools/aerocase/run_flutter.py"), "run", str(run), "--out", str(out),
                        "--authorize-dlm"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return out / STORED.name


def test_end_to_end_zeta_equal_to_g_over_2_reproduces_the_uniform_g_run_bitwise(tmp_path):
    """Two fresh runs of the synthetic plate: (a) the case's uniform g = 0.02 with the undamped field, (b) the case
    damping 'none' and zeta = 0.01 per mode from the dataset (g = 2 zeta = 0.02 exactly). The numerical result arrays
    must be identical, and (b) records the per-mode g. The stored M9.5 file is checked to round-off only (it comes
    from another platform in a fresh clone; the bitwise check against it is internal, tools/m18_1/baselines.py)."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    st = tmp_path / "store"                                     # shared: run (a) may compute, run (b) reads
    ra = _run(clone(tmp_path / "a", None, sd=False, case_damping={"model": "hysteretic_uniform", "g": 0.02}, store=st),
              tmp_path / "a" / "out")
    rb = _run(clone(tmp_path / "b", {"values": [0.01] * 5, "convention": "viscous_zeta", "source": "test"}, store=st),
              tmp_path / "b" / "out")
    old, new, stored = np.load(ra), np.load(rb), np.load(STORED)
    num = [k for k in old.files if old[k].dtype.kind not in "USO"]
    assert num and [k for k in num if k not in new.files or new[k].tobytes() != old[k].tobytes() or new[k].shape != old[k].shape] == []
    assert json.loads(str(new["meta_json"]))["structure"]["g_struct"] == [0.02, 0.02, 0.02, 0.02]   # per-mode g recorded
    assert json.loads(str(old["meta_json"]))["structure"]["g_struct"] == 0.02
    for k in num:
        if old[k].dtype.kind in "fc":                    # NaN marks absent points (complex arrays too)
            fin = np.isfinite(stored[k])
            assert np.array_equal(np.isfinite(old[k]), fin), k
            assert np.allclose(old[k][fin], stored[k][fin], rtol=1e-9, atol=1e-12), k
        else:
            assert np.array_equal(old[k], stored[k]), k
