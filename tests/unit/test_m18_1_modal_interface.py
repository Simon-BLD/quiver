"""M18.1: common structural modal data interface (docs/m18/M18_1_preregistration.md, Amendment A).

A1 registry and dispatch; A3 disguise invariance against an independent full-precision reference; A4 the preregistered
truth table (tests/data/m18_1/prerequisites_truth.json, written before the implementation); A6 provenance minimum;
A.5 byte compatibility and the /1.1 schema.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "tools", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from aerocase import importers, modaldata as MD, modalsource as MS  # noqa: E402
from aerocase.modaldata import ModalImportError  # noqa: E402

TRUTH = json.loads((ROOT / "tests/data/m18_1/prerequisites_truth.json").read_text(encoding="utf-8"))
PLATE = ROOT / "cases/synthetic_plate/plate.calculix.json"
LAWING = ROOT / "examples/public/light_aircraft_wing/model/lawing.csvmap.json"
CANT = ROOT / "cases/synthetic_cantilever/synthetic_cantilever_modes.npz"


def codes(exc) -> list[str]:
    return [p["code"] for p in exc.value.problems]


def wrap(adapter, spec, op="import", **kw):
    return dict({"schema": MS.WRAPPER, "adapter": adapter, "operation": op, "spec": spec}, **kw)


def load_fixture(name):
    if name == "plate_calculix":
        return MS.load(PLATE)
    if name == "lawing_csv":
        return MS.load(LAWING)
    return MS.load(wrap("aerocase_modal_npz", CANT.name), CANT.parent)


# ============================================================================== A1: registry and dispatch
def test_registry_lists_implemented_and_planned_capabilities_separately():
    reg = {a["name"]: a["capabilities"] for a in MS.registry()}
    assert reg["calculix"] == {"import": "implemented", "execute": "planned"}
    assert reg["csv_mapping"] == {"import": "implemented"} and reg["aerocase_modal_npz"] == {"import": "implemented"}
    assert reg["modal_dataset"] == {"import": "implemented"}
    assert reg["code_aster"] == {"import": "planned", "execute": "planned"}
    assert reg["pyfem"] == {"import": "planned", "execute": "planned"}
    assert reg["nastran_op2"] == {"import": "planned"}


@pytest.mark.parametrize("adapter, op", [("calculix", "execute"), ("code_aster", "import"), ("code_aster", "execute"),
                                         ("pyfem", "import"), ("pyfem", "execute"), ("nastran_op2", "import")])
def test_planned_capabilities_are_refused_never_partially_imported(adapter, op):
    with pytest.raises(ModalImportError) as e:
        MS.load(wrap(adapter, {"path": "anything"}, op), ROOT)
    assert codes(e) == ["SOURCE_NOT_IMPLEMENTED"]


def test_offered_operation_missing_is_refused():
    with pytest.raises(ModalImportError) as e:
        MS.load(wrap("csv_mapping", str(LAWING), "execute"), ROOT)
    assert codes(e) == ["SOURCE_NOT_IMPLEMENTED"]


@pytest.mark.parametrize("spec, code", [({"schema": MS.WRAPPER, "adapter": "ansys", "operation": "import", "spec": {}}, "SOURCE_UNKNOWN"),
                                        ({"schema": MS.WRAPPER, "adapter": "calculix", "operation": "solve", "spec": {}}, "OPERATION_UNKNOWN"),
                                        ({"schema": "something/1"}, "SOURCE_UNKNOWN")])
def test_unknown_adapter_operation_or_schema(spec, code):
    with pytest.raises(ModalImportError) as e:
        MS.load(spec, ROOT)
    assert codes(e) == [code]


def test_conflicting_selectors_are_refused():
    with pytest.raises(ModalImportError) as e:
        MS.load(wrap("calculix", str(LAWING)), ROOT)          # CSV mapping under the CalculiX adapter
    assert codes(e) == ["SOURCE_CONFLICT"]
    with pytest.raises(ModalImportError) as e:
        MS.load(wrap("aerocase_modal_npz", str(LAWING)), ROOT)
    assert codes(e) == ["SOURCE_CONFLICT"]


@pytest.mark.parametrize("spec_path", [PLATE, LAWING])
def test_legacy_specs_unchanged_and_byte_identical_to_the_direct_importer(spec_path):
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    fn = importers.import_calculix if spec["schema"] == "aerocase-calculix-import/1" else importers.import_csv
    direct = MD.dataset_bytes(fn(copy.deepcopy(spec), spec_path.parent))
    assert MD.dataset_bytes(MS.load(spec_path)) == direct
    assert MD.dataset_bytes(MS.load(wrap(MS.LEGACY[spec["schema"]], spec), spec_path.parent)) == direct
    assert MD.dataset_bytes(MS.load(spec, spec_path.parent)) == direct


def test_pre_m18_1_dataset_bytes_are_reproduced():
    """Amendment A.5 / A.7: the importer bytes recorded before any M18.1 code change (baselines_pre.json)."""
    base = ROOT / "verification_logs/M18_1_evidence/baselines_pre.json"
    if not base.exists():
        pytest.skip("internal asset not present in this tree: verification_logs/M18_1_evidence/baselines_pre.json")
    rec = json.loads(base.read_text(encoding="utf-8"))["importers"]
    for rel in ("cases/synthetic_plate/plate.calculix.json", "examples/public/light_aircraft_wing/model/lawing.csvmap.json"):
        b = MD.dataset_bytes(MS.load(ROOT / rel))
        assert hashlib.sha256(b).hexdigest() == rec[rel]["dataset_bytes_sha256"], rel


def test_modal_dataset_adapter_round_trip(tmp_path):
    ds = MS.load(PLATE)
    p = tmp_path / "plate_dataset.npz"
    p.write_bytes(MD.dataset_bytes(ds))
    again = MS.load(wrap("modal_dataset", {"path": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}), tmp_path)
    assert MD.dataset_bytes(again) == p.read_bytes()
    with pytest.raises(ModalImportError) as e:
        MS.load(wrap("modal_dataset", {"path": p.name, "sha256": "0" * 64}), tmp_path)
    assert codes(e) == ["CHECKSUM"]


# ================================================================== A.3: generic NPZ through the raw adapter
def _npz_copy(tmp_path, drop=(), change=None):
    with np.load(CANT, allow_pickle=False) as d:
        a = {k: d[k] for k in d.files}
    for k in drop:
        a.pop(k)
    if change:
        a.update(change(a))
    p = tmp_path / "cant.npz"
    np.savez(p, **a)
    return p


def test_npz_inconsistent_declaration_fails_its_cross_check(tmp_path):
    """Negative control: halved shapes with a declared modal mass 4 contradict the lumped mass (phi^T L phi = 1/4)."""
    p = _npz_copy(tmp_path, change=lambda a: {"translation": a["translation"] / 2.0, "rotation": a["rotation"] / 2.0,
                                              "meta_json": np.array(json.dumps(dict(json.loads(str(a["meta_json"])), modal_mass=4.0)))})
    pr = MD.prerequisites(MS.load(wrap("aerocase_modal_npz", p.name), tmp_path))
    assert pr["quantities"]["normalisation"]["state"] == "invalid" and pr["level"] == "parsed" and not pr["met"]


def test_npz_absent_constrained_is_unavailable_not_all_false(tmp_path):
    ds = MS.load(wrap("aerocase_modal_npz", _npz_copy(tmp_path, drop=("constrained",)).name), tmp_path)
    assert ds.constrained is None and ds.meta["availability"]["constrained"] is False
    ds2 = MS.load(wrap("aerocase_modal_npz", _npz_copy(tmp_path, change=lambda a: {"constrained": np.zeros(45, bool)}).name), tmp_path)
    assert ds2.constrained is not None and not ds2.constrained.any()


def test_npz_non_unit_native_modal_mass_is_normalised_once(tmp_path):
    """Hand computation: phi_si = phi_native / sqrt(m_native [kg]); the modal coordinate is a length, so the translation
    ratio is unit-free and the rotation per modal-coordinate length scales with 1 / L."""
    from aerocase import units
    m_nat = 4.0                     # lbf*s^2/in, declared; shapes doubled -> phi^T L phi = 4 (consistent cross-check)
    p = _npz_copy(tmp_path, change=lambda a: {"translation": a["translation"] * 2.0, "rotation": a["rotation"] * 2.0,
                                              "lumped_mass": a["lumped_mass"],
                                              "meta_json": np.array(json.dumps(dict(json.loads(str(a["meta_json"])), modal_mass=m_nat)))})
    ds = MS.load(wrap("aerocase_modal_npz", p.name), tmp_path)
    with np.load(CANT) as d:
        T0, R0 = d["translation"], d["rotation"]
    mk = m_nat * units.factor("lbf*s^2/in", "mass")
    L = units.factor("in", "length")
    assert np.allclose(ds.translation, (T0 * 2.0) / np.sqrt(mk), rtol=1e-14, atol=0)
    assert np.allclose(ds.rotation, (R0 * 2.0) / np.sqrt(mk) / L, rtol=1e-14, atol=0)
    assert ds.meta["normalization"]["status"] == "declared" and ds.meta["normalization"]["production_eligible"]
    # the same file through the legacy reader gives the same SI values (one normalisation, no double scaling)
    from aerocase import modal
    md = modal.read(p, "aerocase-modal-npz/1")
    assert np.allclose(md.translation, ds.translation, rtol=1e-12, atol=0)


# ============================================================================ A4: the preregistered truth table
@pytest.mark.parametrize("fixture", sorted(TRUTH["base_expectations"]))
def test_truth_table_base_expectations(fixture):
    pr = MD.prerequisites(load_fixture(fixture))
    for q, exp in TRUTH["base_expectations"][fixture].items():
        got = pr["quantities"][q]
        for k, v in exp.items():
            if k != "note":
                assert got.get(k) == v, (fixture, q, k, got.get(k), v)
    assert pr["context"] == "not_evaluated" and pr["met"] is True and pr["level"] == "structurally_validated"


def _plate_raw():
    """The plate import, intercepted at modaldata.build: (raw record, build kwargs)."""
    spec = json.loads(PLATE.read_text(encoding="utf-8"))
    cap = {}
    real = MD.build

    def grab(raw, **kw):
        cap["raw"], cap["kw"] = raw, kw
        return real(raw, **kw)
    MD.build = grab
    try:
        importers.import_calculix(spec, PLATE.parent)
    finally:
        MD.build = real
    return copy.deepcopy(cap["raw"]), cap["kw"]


def _variant(v):
    """Apply a truth-table variant; returns a ModalDataset or raises ModalImportError (stage 'build')."""
    vid = v["id"]
    if vid in ("V1", "V2", "V3", "V4", "V6"):
        raw, kw = _plate_raw()
        kw = dict(kw)
        if vid == "V1":
            raw["translation"] = np.array(raw["translation"], float)
            raw["translation"][3, 2, 1] = np.nan
        elif vid == "V2":
            raw["frequencies"] = dict(raw["frequencies"], value=[0.0] + list(raw["frequencies"]["value"][1:]))
        elif vid == "V3":
            raw["frequencies"] = dict(raw["frequencies"], value=[])
        elif vid == "V4":
            ev = []
            for e in kw["evidence"]:
                e = dict(e)
                if e["kind"] == "generalized_mass" and "PGM" in e.get("label", ""):
                    e["values"] = (np.asarray(e["values"], float) * 1.1).tolist()
                ev.append(e)
            kw["evidence"] = ev
        elif vid == "V6":
            q8 = raw["elements"]["quad8"]
            raw["elements"] = {"quad4": {"ids": q8["ids"], "conn": np.asarray(q8["conn"])[:, :4]}}
        return MD.build(raw, **kw)
    if vid in ("V5", "V7", "V8", "V9"):
        raw, kw = MS.npz_raw(CANT)
        kw = dict(kw)
        if vid == "V5":
            kw["evidence"] = [e for e in kw["evidence"] if e["kind"] == "mass_matrix"]
        elif vid == "V7":
            raw.pop("constrained")
        elif vid == "V8":
            raw["constrained"] = np.zeros(len(raw["point_id"]), bool)
        elif vid == "V9":
            raw["translation"] = np.asarray(raw["translation"]).astype(complex) * (1 + 0.1j)
        return MD.build(raw, **kw)
    if vid in ("V10", "V11", "V12", "V13"):
        d = {"V10": {"values": [0, 0.01, 0.02, 0.005, 0.03], "convention": "viscous_zeta"},
             "V11": {"values": [0, 0.01, -0.02, 0.005, 0.03], "convention": "viscous_zeta"},
             "V12": {"values": [0, 0.01, 0.02, 0.005], "convention": "viscous_zeta"},
             "V13": {"values": [0, 0.01, 0.02, 0.005, 0.03], "convention": "structural_percent"}}[vid]
        return MS.load(wrap("calculix", PLATE.name, modal_damping=dict(d, source="truth-table variant")), PLATE.parent)
    if vid == "V14":
        spec = json.loads(LAWING.read_text(encoding="utf-8"))
        spec["frame"] = {"kind": "local_nodal"}
        return MS.load(spec, LAWING.parent)
    raise AssertionError(vid)


@pytest.mark.parametrize("v", TRUTH["variants"], ids=[v["id"] for v in TRUTH["variants"]])
def test_truth_table_variants(v):
    if v["stage"] == "build":
        with pytest.raises(ModalImportError) as e:
            _variant(v)
        assert sorted(set(codes(e))) == sorted(v["codes"]), (v["id"], codes(e))
        return
    pr = MD.prerequisites(_variant(v))
    for q, exp in v["expect"].items():
        for k, val in exp.items():
            assert pr["quantities"][q].get(k) == val, (v["id"], q, k, pr["quantities"][q].get(k), val)
    assert pr["level"] == v["level"], (v["id"], pr["level"])


# ================================================================== A6 / A.5: provenance, schema /1.1 compatibility
@pytest.mark.parametrize("fixture", sorted(TRUTH["base_expectations"]))
def test_provenance_minimum(fixture):
    pv = MS.provenance(load_fixture(fixture))
    for k in ("source", "solver", "solver_version", "analysis", "files", "units", "frame", "nulls"):
        assert k in pv
    assert pv["source"] == TRUTH["fixtures"][fixture]["adapter"]
    assert pv["files"] and all(len(f["sha256"]) == 64 and f["role"] for f in pv["files"])
    assert pv["analysis"] == "real normal modes"
    assert [n for n in pv["nulls"] if n in ("solver", "solver_version")] == TRUTH["base_expectations"][fixture]["provenance"]["nulls"]


def test_dataset_without_damping_stays_schema_1_and_with_damping_round_trips_as_1_1(tmp_path):
    ds = MS.load(PLATE)
    assert ds.meta["schema"] == MD.SCHEMA and b"modal_damping" not in MD.dataset_bytes(ds)
    dd = MS.load(wrap("calculix", PLATE.name, modal_damping={"values": [0, 0.01, 0.02, 0.005, 0.03],
                                                              "convention": "viscous_zeta", "source": "test"}), PLATE.parent)
    assert dd.meta["schema"] == MD.SCHEMA_11 and dd.meta["availability"]["modal_damping"] is True
    p = tmp_path / "d.npz"
    p.write_bytes(MD.dataset_bytes(dd))
    back = MD.load_dataset(p)
    assert np.array_equal(back.modal_damping, dd.modal_damping) and back.meta["damping"]["convention"] == "viscous_zeta"
    assert MD.dataset_bytes(back) == p.read_bytes()
    assert np.array_equal(MD.hysteretic_g(back), 2 * np.array([0, 0.01, 0.02, 0.005, 0.03]))
    # the original dataset is unchanged by with_damping
    assert ds.modal_damping is None and ds.meta["schema"] == MD.SCHEMA


@pytest.mark.parametrize("breakage", ["array_without_meta", "meta_without_array", "schema_1_with_damping", "negative_value"])
def test_malformed_damping_combinations_are_refused_on_load(tmp_path, breakage):
    dd = MS.load(wrap("calculix", PLATE.name, modal_damping={"values": [0, 0.01, 0.02, 0.005, 0.03],
                                                              "convention": "hysteretic_g", "source": "test"}), PLATE.parent)
    with np.load(io.BytesIO(MD.dataset_bytes(dd)), allow_pickle=False) as d:
        a = {k: d[k] for k in d.files}
    meta = json.loads(str(a["meta_json"]))
    if breakage == "array_without_meta":
        meta.pop("damping")
    elif breakage == "meta_without_array":
        a.pop("modal_damping")
    elif breakage == "schema_1_with_damping":
        meta["schema"] = MD.SCHEMA
    else:
        a["modal_damping"] = a["modal_damping"] * -1 - 0.01
    a["meta_json"] = np.array(json.dumps(meta))
    p = tmp_path / "bad.npz"
    np.savez(p, **a)
    with pytest.raises(ModalImportError) as e:
        MD.load_dataset(p)
    assert codes(e) == ["DAMPING_INVALID"]


def test_hysteretic_g_is_used_as_given():
    dd = MS.load(wrap("calculix", PLATE.name, modal_damping={"values": [0.0, 0.03, 0.01, 0.0, 0.05],
                                                              "convention": "hysteretic_g", "source": "test"}), PLATE.parent)
    assert np.array_equal(MD.hysteretic_g(dd), [0.0, 0.03, 0.01, 0.0, 0.05])


# ================================================================ A3: disguise invariance, independent reference
def _plate_reference():
    """Full-precision modes of the synthetic-plate generator (tools/m9_2/build_synthetic_plate.model), in the local
    plate frame [m], unit modal mass [kg]: independent of the .frd / CSV / NPZ routes."""
    sys.path.insert(0, str(ROOT / "tools" / "m9_2"))
    import build_synthetic_plate as G
    mdl = G.model()
    phi = mdl["Un"]                                                # native frame, max |phi| = 1, pgm in t
    phi = np.einsum("ji,njm->nim", mdl["R0"], phi)                 # back to the local plate frame
    phi = phi / np.sqrt(mdl["pgm"] * 1000.0)                       # unit modal mass, kg
    return {"point_id": np.asarray(mdl["ids"]), "xyz": mdl["X"] / 1000.0, "phi": phi, "f": np.array(G.FREQ_HZ),
            "constrained": np.isin(mdl["ids"], mdl["root"])}


def _align(ds, ref):
    idx = [list(ds.point_id).index(i) for i in ref["point_id"]]
    T = ds.translation[idx]
    s = np.sign(np.einsum("nim,nim->m", T, ref["phi"]))
    return ds.xyz[idx], T * s, idx, s


def _scaled_norm(a, b):
    return np.sqrt(np.einsum("nim,nim->m", a - b, a - b) / np.einsum("nim,nim->m", b, b))


def _check_subspaces(f):
    """Modes whose frequencies agree within 1e-6 relative would be compared as subspaces (Amendment A.7)."""
    rel = np.abs(f[:, None] / f[None, :] - 1)
    np.fill_diagonal(rel, np.inf)
    return bool((rel < 1e-6).any())


def test_disguise_frd_route_against_independent_reference():
    ref = _plate_reference()
    assert not _check_subspaces(ref["f"])                         # distinct frequencies: per-mode comparison is valid
    ds = MS.load(PLATE)
    x, T, _, _ = _align(ds, ref)
    assert np.abs(x - ref["xyz"]).max() <= 5.5e-6 * np.abs(ref["xyz"]).max()
    assert np.max(np.abs(ds.freq_hz / ref["f"] - 1)) <= 1e-6
    assert _scaled_norm(T, ref["phi"]).max() <= 5e-5


def _write_csv_route(tmp, ref, Rt, origin_m, length_unit, mass_unit, cscale):
    from aerocase import units
    L = units.factor(length_unit, "length")
    Mf = units.factor(mass_unit, "mass")
    xn = (ref["xyz"] - origin_m) @ Rt / L                          # p_c = o + Rt (L p_n)
    phin = np.einsum("ji,njm->nim", Rt, ref["phi"]) * cscale        # native vectors, arbitrary per-mode scale
    m = phin.shape[2]
    head = ["point_id", "x", "y", "z", "constrained"] + [f"m{j + 1}_{c}" for j in range(m) for c in "xyz"]
    rows = [",".join(head)]
    for n in range(len(xn)):
        vals = [str(int(ref["point_id"][n]))] + [repr(float(v)) for v in xn[n]] + [str(int(ref["constrained"][n]))]
        vals += [repr(float(phin[n, c, j])) for j in range(m) for c in range(3)]
        rows.append(",".join(vals))
    csvp = tmp / "route.csv"
    csvp.write_text("\n".join(rows) + "\n", encoding="utf-8")
    spec = {"schema": "aerocase-csv-mapping/1",
            "dataset": {"id": "disguise", "structural_model_id": "plate reference", "description": "A3 disguise route"},
            "source": {"path": csvp.name, "sha256": hashlib.sha256(csvp.read_bytes()).hexdigest()},
            "units": {"length": length_unit},
            "frame": {"rotation": Rt.tolist(), "origin": {"value": (origin_m / L).tolist(), "unit": length_unit}},
            "columns": {"point_id": "point_id", "x": "x", "y": "y", "z": "z", "constrained": "constrained"},
            "modes": {"ids": list(range(1, m + 1)), "translation": {"x": "m{mode}_x", "y": "m{mode}_y", "z": "m{mode}_z"}},
            "frequencies": {"unit": "Hz", "values": ref["f"].tolist()},
            "normalization": {"kind": "generalized_mass", "values": (cscale**2 / Mf).tolist(), "unit": mass_unit,
                              "label": "disguised generalised masses"},
            "sign_convention": "as_provided"}
    return spec


def _tilt():
    from aerocase.frames import rotation_from_axes
    return rotation_from_axes([0.6, 0.8, 0.0], [-0.48, 0.36, 0.8], tol=1e-10)


def test_disguise_csv_route_full_precision(tmp_path):
    ref = _plate_reference()
    Rt = _tilt()
    cscale = np.array([2.5, 0.3, 7.0, 1.0, 0.05])
    spec = _write_csv_route(tmp_path, ref, Rt, np.array([0.4, -1.2, 0.3]), "mm", "g", cscale)
    ds = MS.load(spec, tmp_path)
    x, T, _, s = _align(ds, ref)
    assert np.all(s == 1)                                          # disguises keep the signs
    assert np.abs(x - ref["xyz"]).max() <= 1e-12 * np.abs(ref["xyz"]).max()
    assert np.max(np.abs(ds.freq_hz / ref["f"] - 1)) <= 1e-12
    assert _scaled_norm(T, ref["phi"]).max() <= 1e-12


def test_disguise_npz_route_full_precision_with_rotations(tmp_path):
    """Consistency check (NOT the independent oracle, see test_disguise_npz_route_against_independent_reference): the
    cantilever NPZ rewritten in another frame (tilted, offset) and in m / kg agrees with its original route to round-off,
    including the rotations, which the plate reference does not have."""
    from aerocase import units
    base = MS.load(wrap("aerocase_modal_npz", CANT.name), CANT.parent)
    Rt = _tilt()
    o = np.array([0.2, 0.1, -0.05])
    with np.load(CANT) as d:
        a = {k: d[k] for k in d.files}
    L0 = units.factor("in", "length")
    M0 = units.factor("lbf*s^2/in", "mass")
    a["xyz"] = (base.xyz - o) @ Rt                                 # metres, tilted frame
    a["translation"] = np.einsum("ji,njm->nim", Rt, base.translation)          # unit modal mass already (1 kg)
    a["rotation"] = np.einsum("ji,njm->nim", Rt, base.rotation)
    a["lumped_mass"] = a["lumped_mass"] * M0                       # kg
    a["meta_json"] = np.array(json.dumps({"schema": "aerocase-modal-npz/1", "units": {"length": "m", "mass": "kg"},
                                          "modal_mass": 1.0, "description": "A3 disguise"}))
    p = tmp_path / "disg.npz"
    np.savez(p, **a)
    ds = MS.load(wrap("aerocase_modal_npz", {"path": p.name, "frame": {"rotation": Rt.tolist(),
                                                                       "origin": {"value": o.tolist(), "unit": "m"}}}), tmp_path)
    assert L0 > 0
    assert np.abs(ds.xyz - base.xyz).max() <= 1e-12 * np.abs(base.xyz).max()
    assert _scaled_norm(ds.translation, base.translation).max() <= 1e-12
    assert _scaled_norm(ds.rotation, base.rotation).max() <= 1e-12
    assert np.array_equal(ds.freq_hz, base.freq_hz)


def test_dataset_meta_validates_against_its_schema_version():
    from aerocase.schema import Validator
    v10 = Validator(json.loads((ROOT / "schemas/aerocase-modal-dataset-1.0.schema.json").read_text(encoding="utf-8")))
    v11 = Validator(json.loads((ROOT / "schemas/aerocase-modal-dataset-1.1.schema.json").read_text(encoding="utf-8")))
    ds = MS.load(PLATE)
    dd = MD.with_damping(ds, {"values": [0, 0.01, 0.02, 0.005, 0.03], "convention": "viscous_zeta", "source": "test"})
    meta = lambda d: json.loads(json.dumps(d.meta))                                  # noqa: E731
    assert v10.errors(meta(ds)) == [] and v11.errors(meta(dd)) == []
    assert v10.errors(meta(dd)) and v11.errors(meta(ds))                             # each version refuses the other


def _field_arrays(b: bytes):
    with np.load(io.BytesIO(b), allow_pickle=False) as d:
        a = {k: d[k] for k in d.files}
    return a, json.loads(str(a.pop("meta_json")))


def _close(x, y, rtol=1e-12):
    """Equal structure; equal integers / strings / booleans; floats to rtol (stored files come from another platform)."""
    if isinstance(x, dict):
        return isinstance(y, dict) and x.keys() == y.keys() and all(_close(x[k], y[k], rtol) for k in x)
    if isinstance(x, list):
        return isinstance(y, list) and len(x) == len(y) and all(_close(u, v, rtol) for u, v in zip(x, y))
    if isinstance(x, float) or isinstance(y, float):
        return np.isclose(x, y, rtol=rtol, atol=1e-300) or (np.isnan(x) and np.isnan(y))
    return x == y


def _field_close(b_new: bytes, b_stored: bytes):
    a, ma = _field_arrays(b_new)
    s, ms = _field_arrays(b_stored)
    assert a.keys() == s.keys() and _close(ma, ms)
    for k in a:
        assert a[k].dtype == s[k].dtype and a[k].shape == s[k].shape, k
        if a[k].dtype.kind == "f":
            fin = np.isfinite(s[k])
            assert np.array_equal(np.isfinite(a[k]), fin), k
            assert np.allclose(a[k][fin], s[k][fin], rtol=1e-12, atol=1e-12 * max(1.0, np.abs(s[k][fin]).max(initial=0))), k
        else:
            assert np.array_equal(a[k], s[k]), k


def _direct(spec_path):
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    fn = importers.import_calculix if spec["schema"] == "aerocase-calculix-import/1" else importers.import_csv
    return fn(spec, spec_path.parent)


@pytest.mark.parametrize("spec_path, sel, slopes, stored", [
    (PLATE, {"node_set": "AERO_POINTS"}, {"method": "mesh_surface_gradient"}, ROOT / "cases/synthetic_plate/plate_interface.npz"),
    (LAWING, {"all": True}, None, LAWING.parent / "lawing.interface.npz")])
def test_registry_path_regenerates_the_interface_fields_the_stored_runs_used(spec_path, sel, slopes, stored):
    """A2 through the registry (review B F5): modalsource.load -> interface.extract gives the SAME bytes as the direct
    importer route (in-process, platform independent), and reproduces the stored interface fields from which the stored
    flutter results were computed (bitwise on the recording platform; round-off elsewhere). The same extraction calls as
    the builders (tools/m9_2/build_synthetic_plate.py, examples/public/light_aircraft_wing/generate.py)."""
    from aerocase import interface
    via_registry = interface.field_bytes(interface.extract(MS.load(spec_path), sel, None, slopes))
    via_direct = interface.field_bytes(interface.extract(_direct(spec_path), sel, None, slopes))
    assert via_registry == via_direct
    _field_close(via_registry, stored.read_bytes())


# ===================================================================== review B: contract and robustness fixes
def _stored(tmp_path, ds, edit):
    with np.load(io.BytesIO(MD.dataset_bytes(ds)), allow_pickle=False) as d:
        a = {k: d[k] for k in d.files}
    meta = json.loads(str(a["meta_json"]))
    edit(a, meta)
    a["meta_json"] = np.array(json.dumps(meta))
    p = tmp_path / "x.npz"
    np.savez(p, **a)
    return p


def _set(a, k, v):
    a[k] = v


@pytest.mark.parametrize("edit, code", [
    (lambda a, m: _set(a, "translation", a["translation"] + 0j), "COMPLEX_MODES"),
    (lambda a, m: _set(a, "mode_id", np.array([1, 1, 3, 4, 5])), "DUPLICATE_MODE"),
    (lambda a, m: _set(a, "mode_id", np.array([1.2, 2, 3, 4, 5])), "NONINTEGER_ID"),
    (lambda a, m: a["xyz"].__setitem__((0, 0), np.nan), "NONFINITE"),
    (lambda a, m: a["translation"].__setitem__((0, 0, 0), np.inf), "NONFINITE"),
    (lambda a, m: _set(a, "freq_hz", a["freq_hz"][:4]), "SHAPE"),
    (lambda a, m: a["freq_hz"].__setitem__(0, -1.0), "NONPHYSICAL_FREQUENCY"),
    (lambda a, m: a.pop("xyz"), "SCHEMA")])
def test_stored_canonical_dataset_is_checked_on_load(tmp_path, edit, code):
    with pytest.raises(ModalImportError) as e:
        MD.load_dataset(_stored(tmp_path, MS.load(PLATE), edit))
    assert code in codes(e), codes(e)


def _damped():
    return MS.load(wrap("calculix", PLATE.name, modal_damping={"values": [0, 0.01, 0.02, 0.005, 0.03],
                                                               "convention": "viscous_zeta", "source": "test"}), PLATE.parent)


@pytest.mark.parametrize("edit", [
    lambda a, m: m["damping"].__setitem__("mode_id", [2, 1, 3, 4, 5]),                 # F2: ids disagree
    lambda a, m: m.__setitem__("damping", None),                                       # F11: null record
    lambda a, m: m["damping"].pop("note"),                                              # F7: required metadata
    lambda a, m: m["availability"].__setitem__("modal_damping", False),                # F7: flag disagrees
    lambda a, m: m["damping"].__setitem__("source", 5),                                 # F11: source not a string
    lambda a, m: _set(a, "modal_damping", np.array(["0.1"] * 5))])                     # F11: strings
def test_stored_damping_record_inconsistencies_are_refused(tmp_path, edit):
    with pytest.raises(ModalImportError) as e:
        MD.load_dataset(_stored(tmp_path, _damped(), edit))
    assert "DAMPING_INVALID" in codes(e), codes(e)


def test_schema_1_1_without_damping_is_refused(tmp_path):
    def edit(a, m):
        a.pop("modal_damping")
        m.pop("damping")
    with pytest.raises(ModalImportError) as e:
        MD.load_dataset(_stored(tmp_path, _damped(), edit))
    assert codes(e) == ["DAMPING_INVALID"]


@pytest.mark.parametrize("values", [["0.1"] * 5, [True] * 5, [[0.1]] * 5, [1e308] * 5])
def test_damping_values_must_be_plain_finite_numbers(values):
    with pytest.raises(ModalImportError) as e:
        MD.with_damping(MS.load(PLATE), {"values": values, "convention": "viscous_zeta", "source": "t"})
    assert codes(e) == ["DAMPING_INVALID"]
    with pytest.raises(ModalImportError):
        MD.g_from_record([1e308], "viscous_zeta")


def test_noninteger_npz_mode_ids_are_refused_not_merged(tmp_path):
    p = _npz_copy(tmp_path, change=lambda a: {"mode_id": a["mode_id"].astype(float) + 0.2})
    with pytest.raises(ModalImportError) as e:
        MS.load(wrap("aerocase_modal_npz", p.name), tmp_path)
    assert "NONINTEGER_ID" in codes(e)


@pytest.mark.parametrize("frame", [{"kind": "local_nodal"}, {"kind": "local"}, "cylindrical"])
def test_npz_local_frame_declaration_in_meta_is_refused(tmp_path, frame):
    p = _npz_copy(tmp_path, change=lambda a: {"meta_json": np.array(json.dumps(dict(json.loads(str(a["meta_json"])), frame=frame)))})
    with pytest.raises(ModalImportError) as e:
        MS.load(wrap("aerocase_modal_npz", p.name), tmp_path)
    assert codes(e) == ["LOCAL_FRAME_UNRESOLVED"]


def test_npz_explicit_global_frame_is_accepted(tmp_path):
    p = _npz_copy(tmp_path, change=lambda a: {"meta_json": np.array(json.dumps(dict(json.loads(str(a["meta_json"])), frame={"kind": "global"})))})
    assert MS.load(wrap("aerocase_modal_npz", p.name), tmp_path).n_modes > 0


def test_calculix_deck_with_transform_is_refused(tmp_path):
    spec = json.loads(PLATE.read_text(encoding="utf-8"))
    for k in ("frd", "dat"):
        (tmp_path / spec["files"][k]["path"]).write_bytes((PLATE.parent / spec["files"][k]["path"]).read_bytes())
    inp = (PLATE.parent / "plate.inp").read_text(encoding="utf-8").replace("*NODE", "*TRANSFORM, NSET=NALL, TYPE=C\n0.,0.,0.,0.,0.,1.\n*NODE", 1)
    (tmp_path / "plate.inp").write_text(inp, encoding="utf-8")
    spec["files"]["inp"]["sha256"] = hashlib.sha256((tmp_path / "plate.inp").read_bytes()).hexdigest()
    with pytest.raises(ModalImportError) as e:
        MS.load(spec, tmp_path)
    assert codes(e) == ["LOCAL_FRAME_UNRESOLVED"]


def test_npz_missing_frequency_member_gives_a_coded_refusal(tmp_path):
    with pytest.raises(ModalImportError) as e:
        MS.load(wrap("aerocase_modal_npz", _npz_copy(tmp_path, drop=("freq_hz",)).name), tmp_path)
    assert codes(e) == ["MISSING_MEMBER"]


def test_data_adapters_refuse_contradictory_inner_schemas():
    for adapter, inner in (("aerocase_modal_npz", {"schema": MD.SCHEMA, "path": CANT.name}),
                           ("modal_dataset", {"schema": "aerocase-modal-npz/1", "path": CANT.name})):
        with pytest.raises(ModalImportError) as e:
            MS.load(wrap(adapter, inner), CANT.parent)
        assert codes(e) == ["SOURCE_CONFLICT"]


def test_top_level_relative_spec_path_is_resolved_against_base_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert MD.dataset_bytes(MS.load(PLATE.name, PLATE.parent)) == MD.dataset_bytes(MS.load(PLATE))


def test_malformed_checksum_and_json_give_coded_refusals(tmp_path):
    with pytest.raises(ModalImportError) as e:
        MS.load(wrap("aerocase_modal_npz", {"path": CANT.name, "sha256": ""}), CANT.parent)
    assert codes(e) == ["CHECKSUM"]
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ModalImportError) as e:
        MS.load(wrap("calculix", "bad.json"), tmp_path)
    assert codes(e) == ["SPEC"]


# ============================================== A3 (review B F6): NPZ route from the independent plate reference
def test_disguise_npz_route_against_independent_reference(tmp_path):
    """The plate reference written DIRECTLY (not via any importer) as aerocase-modal-npz/1 in a tilted, offset frame, in
    cm and g, with a common arbitrary modal-coordinate scale declared as modal mass; compared with the reference."""
    from aerocase import units
    ref = _plate_reference()
    Rt, o = _tilt(), np.array([0.4, -1.2, 0.3])
    c = 3.7                                                         # native phi = c * phi_ref -> modal mass c^2 kg
    L = units.factor("cm", "length")
    a = {"point_id": ref["point_id"].astype(np.int64), "xyz": (ref["xyz"] - o) @ Rt / L,
         "translation": np.einsum("ji,njm->nim", Rt, ref["phi"]) * c, "freq_hz": ref["f"],
         "mode_id": np.arange(1, ref["f"].size + 1), "constrained": ref["constrained"],
         "meta_json": np.array(json.dumps({"schema": "aerocase-modal-npz/1", "units": {"length": "cm", "mass": "g"},
                                           "modal_mass": c**2 * 1000.0, "description": "A3 NPZ route"}))}
    np.savez(tmp_path / "plate.npz", **a)
    ds = MS.load(wrap("aerocase_modal_npz", {"path": "plate.npz", "frame": {"rotation": Rt.tolist(),
                                             "origin": {"value": (o / L).tolist(), "unit": "cm"}}}), tmp_path)
    x, T, _, s = _align(ds, ref)
    assert np.all(s == 1)
    assert np.abs(x - ref["xyz"]).max() <= 1e-12 * np.abs(ref["xyz"]).max()
    assert np.max(np.abs(ds.freq_hz / ref["f"] - 1)) <= 1e-12
    assert _scaled_norm(T, ref["phi"]).max() <= 1e-12


# ===================================================================== review C: remaining input-integrity fixes
def test_field_with_fractional_or_duplicate_mode_ids_is_refused(tmp_path):
    from aerocase import interface
    f = interface.extract(_damped(), {"node_set": "AERO_POINTS"}, None, {"method": "mesh_surface_gradient"})
    for ids, code in (([1.2, 2.2, 3.2, 4.2, 5.2], "NONINTEGER_ID"), ([1, 1, 3, 4, 5], "DUPLICATE_MODE")):
        with np.load(io.BytesIO(interface.field_bytes(f)), allow_pickle=False) as d:
            a = {k: d[k] for k in d.files}
        meta = json.loads(str(a["meta_json"]))
        a["mode_id"] = np.array(ids)
        meta["damping"]["mode_id"] = [int(i) for i in ids]          # metadata matching the truncated ids
        a["meta_json"] = np.array(json.dumps(meta))
        np.savez(tmp_path / "f.npz", **a)
        with pytest.raises(ModalImportError) as e:
            interface.load_field(tmp_path / "f.npz")
        assert code in codes(e), codes(e)


@pytest.mark.parametrize("frame", [{"kind": "global", "local_frames": {"1": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}},
                                   {"kind": "global", "rotation": [[0, 1, 0], [1, 0, 0], [0, 0, 1]]}])
def test_npz_global_kind_never_hides_other_frame_content(tmp_path, frame):
    p = _npz_copy(tmp_path, change=lambda a: {"meta_json": np.array(json.dumps(dict(json.loads(str(a["meta_json"])), frame=frame)))})
    with pytest.raises(ModalImportError) as e:
        MS.load(wrap("aerocase_modal_npz", p.name), tmp_path)
    assert codes(e) == ["LOCAL_FRAME_UNRESOLVED"]


@pytest.mark.parametrize("flags", [lambda n: np.full(n, 2), lambda n: -np.ones(n), lambda n: np.full(n, np.nan),
                                   lambda n: np.zeros(n - 1, bool)])
def test_npz_constrained_flags_are_validated_not_coerced(tmp_path, flags):
    p = _npz_copy(tmp_path, change=lambda a: {"constrained": flags(len(a["point_id"]))})
    with pytest.raises(ModalImportError) as e:
        MS.load(wrap("aerocase_modal_npz", p.name), tmp_path)
    assert codes(e) == ["CONSTRAINED_INVALID"]


def test_npz_constrained_zero_one_numbers_are_accepted(tmp_path):
    p = _npz_copy(tmp_path, change=lambda a: {"constrained": a["constrained"].astype(float)})
    ref = MS.load(wrap("aerocase_modal_npz", CANT.name), CANT.parent)
    assert np.array_equal(MS.load(wrap("aerocase_modal_npz", p.name), tmp_path).constrained, ref.constrained)


def test_npz_infinite_rotation_is_refused(tmp_path):
    def ch(a):
        r = a["rotation"].copy()
        r[0, 0, 0] = np.inf
        return {"rotation": r}
    with pytest.raises(ModalImportError) as e:
        MS.load(wrap("aerocase_modal_npz", _npz_copy(tmp_path, change=ch).name), tmp_path)
    assert "NONFINITE" in codes(e)


def test_ids_outside_int64_are_refused():
    assert codes_of(MD._integer_id_problems(np.array([1, 2**64 - 1], np.uint64), "mode_id", "t")) == ["NONINTEGER_ID"]
    assert codes_of(MD._integer_id_problems(np.array(5), "mode_id", "t")) == ["SHAPE"]


def codes_of(problems):
    return [p["code"] for p in problems]


@pytest.mark.parametrize("edit, code", [
    (lambda a, m: _set(a, "xyz", a["xyz"].astype(str)), "SHAPE"),
    (lambda a, m: _set(a, "mode_id", np.array(3)), "SHAPE"),
    (lambda a, m: _set(a, "elements_quad8_ids", a["elements_quad8_ids"]) or a.pop("elements_quad8_conn"), "SCHEMA")])
def test_malformed_canonical_arrays_give_coded_refusals(tmp_path, edit, code):
    with pytest.raises(ModalImportError) as e:
        MD.load_dataset(_stored(tmp_path, MS.load(PLATE), edit))
    assert code in codes(e), codes(e)


def test_availability_flag_must_be_a_literal_boolean(tmp_path):
    with pytest.raises(ModalImportError) as e:
        MD.load_dataset(_stored(tmp_path, _damped(), lambda a, m: m["availability"].__setitem__("modal_damping", "false")))
    assert codes(e) == ["DAMPING_INVALID"]


def test_explicit_null_wrapper_damping_is_refused_not_ignored():
    with pytest.raises(ModalImportError) as e:
        MS.load(wrap("calculix", PLATE.name, modal_damping=None), PLATE.parent)
    assert codes(e) == ["DAMPING_INVALID"]
