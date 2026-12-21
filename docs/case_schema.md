# Generic aeroelastic case format: `aeroelastic-case/1.0` (M9.1), `1.1` (M9.2) and `1.2` (M9.3)

Schema: `schemas/aeroelastic-case-1.0.schema.json`; version 1.1 (`schemas/aeroelastic-case-1.1.schema.json`, M9.2) adds the modal format `aerocase-interface-field/1` and the annotation status `generic_import`, nothing else.
Validator and diagnostics: `tools/aerocase/` (CLI `tools/aerocase/cli.py`).
Case files: `cases/`.

> **Scope.** A case file **describes** a linear aeroelastic analysis:
>
> modal structure → lifting surfaces → coupling → GAF → p–k flutter → outputs.
>
> In M9.1 the numerical code (`src/agard_flutter`) is **not** driven by case files. The AGARD results are still produced by the historical milestone tools.
>
> A case reported as `valid_supported` means every feature it requests exists in verified code. It does **not** mean the case can be executed from the file; that execution path is planned for M9.2–M9.5.
>
> Being describable in the schema does not imply solver support (see §7).

## 1. Structure of a case

| Section | Content |
|---|---|
| `schema_version` | `"aeroelastic-case/1.0"`. Any other value gives `UNSUPPORTED_SCHEMA_VERSION`. |
| `case` | `id`, `title`, `kind` (benchmark / synthetic / project), `description`, `scope_notes`. Kind `synthetic` marks architecture test data, which is never validation evidence. |
| `provenance` | `references`, `inputs` (path, SHA-256, role, evidence class), `generated_by`, `software` (solver package, revision, `src_tree_sha256`). |
| `frames` | Named right-handed frames with a parent, `origin` (length), `x_axis` and `y_axis` (§4). |
| `structure` | `frame`, `modal_dataset` (input, format, native units, rotation representation, point count), `modes` (retained ids, frequencies, frequency class, normalisation, sign convention), `damping`, `boundary_conditions`, `preload`. |
| `aerodynamics` | `frame`, `formulation` (DLM, quartic or parabolic kernel, VLM steady part, symmetry), `reference` (b_ref, chord, span, area, point), `surfaces[]` (planar trapezoids, optionally in their own frame), `mach_numbers`, `reduced_frequencies` (definition, values, interpolation; extrapolation is forbidden). |
| `coupling` | `method` (ips_rot / ips / grid), `load_transfer` = transpose of the displacement spline, `excluded_points`, `edge_augmentation`, `quality_control`. |
| `flight_conditions` | Optional `gas` (γ, R), `states[]` (Mach, ρ, and optionally a, T, V; class, source, scope), `sweeps[]` (convention, velocity or density range). |
| `flutter` | `method` p–k, `cross_checks`, p–k tolerances, tracking, crossing detection, k-method sampling, stability conventions (fixed constants). |
| `output` | Requested results, formats, visualisation options (including the OI-51 negligibility ratio), provenance recording. |
| `annotations` | JSON pointer → `{status: historical / new_schema_metadata / synthetic, source}`. |
| `integrity` | `canonical_sha256` (§8). |

Every object has `additionalProperties: false`, so a misspelt key is an error (`UNKNOWN_FIELD`, with a close-match suggestion).

## 2. Interpreter

No JSON-Schema package is installed, and installing one would need authorisation. `tools/aerocase/schema.py` therefore interprets a **documented subset** of JSON Schema 2020-12:

* keywords: `type`, `required`, `properties`, `additionalProperties`, `enum`, `const`, `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `minItems`, `maxItems`, `items`, `pattern`, `minLength`, `oneOf`, and local `$ref`;
* annotations: `$schema`, `$id`, `title`, `description`, `$defs`.

Any other keyword in the schema raises `SchemaError`, so the schema can never rely silently on an unchecked rule.

## 3. Units

* **Quantity objects.** Every dimensional number is `{"value": <number or list>, "unit": "<unit>"}`. The allowed units depend on the quantity kind of the field:
  * length: m, mm, cm, in, ft
  * area: m², in², ft²
  * mass: kg, slug, lbf·s²/in
  * frequency: Hz, rad/s
  * velocity: m/s, ft/s, in/s, km/h, kn
  * density: kg/m³, slug/ft³, lbf·s²/in⁴
  * temperature: K, °R (written `degR`). Offset scales (°C, °F) are rejected.
  * gas constant: J/(kg·K), ft·lbf/(slug·°R)
* **Plain numbers** are allowed only where the field name fixes a dimensionless meaning: Mach number, reduced frequency k, damping g, tolerances, MAC, fractions. A bare number in a dimensional field gives `SCHEMA_TYPE` with the hint "use a quantity object".
* **Conversion constants** come only from `agard_flutter.units` (IN, FT, LBF, SLUG; CLAUDE.md §2). Conversion is multiplicative. Frequency in rad/s is converted with f = ω/2π; the canonical frequency unit is Hz.
* **Modal data.** The project convention is formulation §1.2:
  * unit modal mass, ΦᵀMΦ = I kg;
  * translations dimensionless (length of displacement per length of modal coordinate);
  * rotations in rad per metre of modal coordinate.

  A dataset normalised to m_n [mass unit] with length unit L and mass factor M is converted by

  $$\phi_{SI} = \phi/\sqrt{m_n M},\qquad \theta_{SI} = \theta/(L\sqrt{m_n M})$$

  For TM-100492 this is φ/√175.1268 and θ/(0.0254 √175.1268), which reproduces the frozen v1.0 conversion. This is tested against the frozen files to 1e-6; the residual is the rounding of 175.1268.
* **Generalised forces.** With this normalisation Q_hh is in m and f = q∞ Q ξ in N, with q∞ = ½ρV² in Pa.
* **Reduced frequency.** k = ω b_ref / V, with b_ref given explicitly in `aerodynamics.reference.semichord_b_ref`. It is never derived from the mesh. For AGARD it is 0.279349 m (TN D-1616 b_s), not the FE root semichord 0.278892 m.
* **Time and damping conventions.** Time dependence is e^{+iωt}; the p–k eigenvalue is p = ω(γ + i) and g = 2γ. These are fixed constants in `flutter.stability` and cannot be changed by a case.

## 4. Coordinate frames

* **Definition.** A frame is given by its parent (default `global`), an origin in parent coordinates (a length quantity) and unit axes x̂, ŷ. Then ẑ = x̂ × ŷ, so every frame is right-handed and det R = +1 by construction. Non-unit or non-orthogonal axes (tolerance 1e-12), unknown parents and cycles are errors.
* **Transformations** (`tools/aerocase/frames.py`):
  * points: p_parent = o + R p
  * vectors (displacements, forces): v_parent = R v
  * small-rotation vectors: θ_parent = R θ (proper rotations only)
  * tensors (for example a 3×3 mass block): T_parent = R T Rᵀ
* **Slopes are not vectors.** A surface-slope dataset (∂w/∂x, ∂w/∂y) is converted to the rotation vector (θx, θy) = (+∂w/∂y, −∂w/∂x) in its own frame (right-hand rule, u = θ × r). The rotation vector is then transformed, and slopes are re-derived in the target frame (unit test `test_slopes_rotation_vector_consistency`).
* **NASA column labels are AGARD-specific.** The TM-100492 column relabelling (printed "dz/dx" = θx) is a property of that dataset's reader (`agard-tm100492-modes-csv/1.0`). It is not a rule of the case format. A generic dataset declares `rotation_representation: rotation_vector` or `surface_slopes` explicitly.
* **Where frames are used:**
  * structure, aerodynamics and each surface name a frame;
  * the validator transforms surface coordinates into the aerodynamic frame;
  * it transforms interface points from the structural frame into the aerodynamic frame, then checks that they lie on the lifting surface (`INTERFACE_OUTSIDE_SURFACE`; in-plane tolerance 1e-5 of the planform size) and within the out-of-plane QC distance (`INTERFACE_OFF_SURFACE`).

## 5. Modal datasets

| Format | Content | Status |
|---|---|---|
| `agard-tm100492-modes-csv/1.0` | Frozen TM-100492 dataset (SI, unit modal mass, slopes); frequencies from `metadata.json` | AGARD-specific, verified chain |
| `agard-m3-fem-modalset-npz/1` | CalculiX M3 exports via `load_fem_modalset` (with its own checksum check) | AGARD-specific grid, verified chain |
| `aerocase-modal-npz/1` | Generic format with arrays `point_id`, `xyz`, `translation (n,3,m)`, `rotation (n,3,m)`, `freq_hz`, `mode_id`, and optional `constrained` and `lumped_mass`; `meta_json` holds the units and modal mass | Reader and tests only; **not connected** to the coupling, GAF or flutter code |
| `aerocase-interface-field/1` (schema 1.1) | M9.2 interface field from the generic import (`docs/modal_import.md` §6): SI, unit modal mass, slopes or none, normalisation record. Rotations for the validator: θx = dw/dy, θy = −dw/dx | Connected to the existing `ModalSet` only through `tools/aerocase/adapter.py`; GAF / flutter not executed from it (`available_unverified`). A field whose normalisation is not production-eligible gives `MODAL_NORMALIZATION_UNESTABLISHED` |

The validator compares the case with the dataset:

* point count and unique ids;
* retained modes present;
* frequencies equal to a relative tolerance of 1e-9;
* declared units and modal mass;
* constrained points;
* normalisation, checked either from the lumped mass (ΦᵀMΦ = I to 1e-6 after SI conversion) or from the dataset's normalisation record.

The `retained` order may permute the dataset modes. Frequencies follow the same order.

**Sign convention.** `as_provided` is the generic rule. `aligned_to_reference_dataset` records the historical AGARD step (MAC sign alignment of the CalculiX modes to TM-100492). Flutter results are invariant to it.

## 6. Flight conditions

* **States.** A state fixes Mach and ρ. Optionally it also gives a speed of sound a, a temperature T (with `gas`: a = √(γRT)) and a velocity V. Every pair of these must satisfy V = M·a and a = √(γRT) to a relative tolerance of 1e-6; otherwise the error is `FLIGHT_INCONSISTENT`. A temperature without a gas model gives `MISSING_GAS_MODEL`. The state Mach number must be one of `aerodynamics.mach_numbers`, because GAFs are tabulated per Mach number.
* **Sweeps.** Mach and V cannot be varied independently at a fixed atmosphere, so the sweep convention is explicit:
  * `fixed_mach_density_velocity_sweep`: V is swept at fixed (M, ρ). The implied speed of sound V/M changes along the sweep, so at most one point is a physical atmospheric state. The case must set `acknowledge_mach_velocity_decoupling: true`, otherwise `MACH_VELOCITY_DECOUPLING`. This is the project's primary convention (formulation §4.3, OI-13). When a or T is known, the validator reports the matched point V = M·a.
  * `matched_velocity_density_sweep`: V = M·a is fixed by the state and ρ is swept over `density_range`. The state must determine V (`FLIGHT_UNDERDETERMINED`), and no velocity range is allowed.
* **Blind protocol.** The AGARD cases contain only the test conditions (M, ρ; TN D-1616 Table II, EXP), never flutter results.

## 7. Validation levels, status and capability

| Level | Checks (diagnostic codes) |
|---|---|
| 1 schema | `MISSING_FIELD`, `UNKNOWN_FIELD`, `SCHEMA_TYPE`, `SCHEMA_ENUM`, `INVALID_UNIT`, `SCHEMA_CONST`, `SCHEMA_RANGE`, `SCHEMA_PATTERN`, `SCHEMA_ITEMS`, `SCHEMA_ONEOF`, `UNSUPPORTED_SCHEMA_VERSION`, `JSON_PARSE` (including duplicate keys and NaN) |
| 2 integrity | `CASE_CHECKSUM_MISMATCH`, `DUPLICATE_ID`, `FRAME_UNKNOWN`, `FRAME_INVALID`, `UNKNOWN_INPUT`, `UNKNOWN_STATE`, `UNKNOWN_REFERENCE`, `ANNOTATION_POINTER`, `PATH_ABSOLUTE`, `PATH_STYLE`, `PATH_NOT_FOUND`, `PATH_UNRESOLVED`, `CHECKSUM_MISMATCH` |
| 3 physical | `NONPOSITIVE_DIMENSION`, `GEOMETRY_INVALID`, `MACH_INVALID_FOR_METHOD` (M ≥ 1), warning `MACH_LIMITATION` (M ≥ 0.95), `DUPLICATE_VALUE`, `GRID_NOT_INCREASING`, `MACH_NOT_TABULATED`, `INVALID_FLIGHT_STATE`, `FLIGHT_INCONSISTENT`, `MISSING_GAS_MODEL`, `FLIGHT_UNDERDETERMINED`, `MACH_VELOCITY_DECOUPLING`, `INCOMPATIBLE_OPTION`, `INVALID_SWEEP`, `MODAL_COUNT_MISMATCH`, `MODAL_FREQUENCY_INVALID`, `MODAL_FREQUENCY_MISMATCH`, `MODE_NOT_IN_DATASET`, `DUPLICATE_MODE`, `MODAL_POINT_COUNT`, `DUPLICATE_POINT_ID`, `MODAL_UNITS_MISMATCH`, `MODAL_NORMALIZATION_MISMATCH`, `MODAL_NORMALIZATION_FAILED`, `NORMALIZATION_RECORD_MISSING`, warning `NORMALIZATION_UNVERIFIED`, `BC_MISMATCH`, warning `INTERFACE_OUTSIDE_SURFACE`, `INTERFACE_OFF_SURFACE`, `MODAL_READ_FAILED` |
| 4 capability | Each requested feature is classified as `verified`, `agard_specific`, `available_unverified` or `not_implemented` |

**Diagnostics.** Every diagnostic has a level, a code, the JSON pointer of the offending value, a message and a recommended correction (`hint`).

**Status:**
* `invalid`: at least one error.
* `valid_unsupported`: a correct case that needs a feature that is `not_implemented` or `available_unverified`.
* `valid_supported`: a correct case in which every feature is `verified` or `agard_specific`.

`agard_specific` means the feature works only for the AGARD datasets in the verified chain. A case using it is supported **for those datasets only**.

Current capability classification (from `tools/aerocase/validate.py`; reviewed against the code in M9.1):

| Feature | Level | Reason |
|---|---|---|
| Single planar trapezoid | verified | `aero3d.mesh.trapezoidal_wing` (M4) |
| Several surfaces | not_implemented | No multi-surface DLM or interference |
| Cosine spacing | available_unverified | Mesh option exists; no verified flutter chain uses it |
| Quartic / parabolic kernel | verified | M4 (quartic = baseline, parabolic = cross-check) |
| Symmetry symmetric | verified | y = 0 mirror of the verified chain |
| Symmetry none / antisymmetric | available_unverified | AIC unit tests only |
| GAF interpolation cubic / pchip / linear, k ln k | verified | `GAFInterpolator` (M6 selection: cubic, none) |
| k grid not starting at 0 | not_implemented | The interpolator needs k = 0 |
| Coupling ips / ips_rot | verified | M5 (IPS-R = baseline) |
| Coupling grid | agard_specific | 11 × 11 joint grid only |
| Edge augmentation | verified only if the frames coincide, the root LE is at the aerodynamic origin, the spacing fraction is 0.1 and there is one surface; else not_implemented | Hard-wired in `operators.edge_augmentation` |
| AGARD modal formats | agard_specific | 121-joint datasets |
| Generic modal format `aerocase-modal-npz/1` | not_implemented | Reader only |
| Interface field `aerocase-interface-field/1` | available_unverified | Generic import + adapter to `ModalSet` (M9.2); no GAF / flutter run from it yet |
| Sign alignment to a reference | agard_specific | `m3b_common.align_to` |
| Convention fixed (M, ρ) | verified | `flutter3d.analyse` (M6 primary) |
| Convention matched V | verified | `flutter3d.solve_density_at_speed` (M6 secondary) |
| Structural damping g > 0 | available_unverified | `agard_system` supports it; not exercised in a verified 3-D chain |
| Preload | not_implemented | — |

### Readiness ladder (M9.2)

Reported separately from the status (`Report.readiness`, `{level, reasons}`; `docs/modal_import.md` §7):

| Level | Reached when |
|---|---|
| `not_parsed` / `not_evaluated` | the dataset could not be read / files were not checked |
| `parsed` | the dataset was read, but the case has errors or the normalisation cannot be verified (`check: not_available`) |
| `structurally_validated` | no error; normalisation established and checked |
| `coupling_ready` | the interface geometry was checked on the surface, no interface point outside it, the coupling method (and edge augmentation) is not `not_implemented`, slopes present for `ips_rot`, constrained flags present when excluded |
| `flutter_executable` | never in M9.2 (no case-driven run path) |

M9.2 values: the AGARD R/A/B cases (1.0 and the 1.1 generic-import variants) are `coupling_ready`; the M9.1 synthetic cantilever is `structurally_validated` (its edge augmentation is not implemented for a non-AGARD planform); the M9.2 synthetic plate (`cases/synthetic_plate/`, plain `ips`) is `coupling_ready`.

## 8. Deterministic serialisation and checksum

* **Canonical form.** The case object **without** `integrity`, written as JSON with sorted keys, separators `,` and `:`, unescaped UTF-8, no NaN or Infinity, and floats in Python's shortest round-trip repr. The case checksum is the SHA-256 of these bytes, stored in `integrity.canonical_sha256`.
* **File form.** Insertion order, indent 1, LF, final newline. Changing whitespace or key order does not change the checksum; changing any value does.
* **Where the checksum is checked:**
  * the validator (`CASE_CHECKSUM_MISMATCH`);
  * `verify_all` group `cases` (standard library only, same canonical form, plus every declared input SHA-256).
* **Input paths** are relative to the case file's directory and use forward slashes. Absolute paths are rejected.

## 9. Versioning

* A change that existing cases could fail, or that changes the meaning of a field, needs a new schema version (`aeroelastic-case/2.0`) and a new entry in `schema.SCHEMAS`.
* Purely additive optional fields may be added in a minor version, `aeroelastic-case/1.x`, which needs a new `$id` and its own validator entry.
* Case files are never upgraded in place. A converter writes a new file with a new checksum.
* `aeroelastic-case/1.1` (M9.2) is such a minor version: the 1.0 schema and the 1.0 case files are unchanged; the 1.1 generic-import AGARD cases are new files (`cases/agard445_6_generic/`, built by `tools/m9_2/build_modal_generic.py`).
* `aeroelastic-case/1.2` (M9.3) is a further minor version (generated by `tools/m9_3/make_schemas.py`). It adds:
  * the surface kind `segmented`: stations, segments, chordwise bands, control surfaces, and reference points from coordinates or structural node selections;
  * `aerodynamics.geometry_sources`.

  Nothing else changes, and `planar_trapezoid` is still accepted. For segmented surfaces, the validator:
  * resolves the geometry through `tools/aerocase/aerogeom.py` (fatal diagnostics → errors);
  * reports unsupported geometry as `not_implemented` capabilities;
  * checks interface points with the M9.3 coverage diagnostics.

  The format, the geometry-only specification `aerocase-aero-geometry/1.0`, the mesh export and the capability ladder (levels 1–7) are described in `docs/aero_geometry.md`. First 1.2 case: `cases/synthetic_plate/synthetic_plate_segmented.case.json` (`valid_unsupported`, `coupling_ready`).

## 10. Commands

```
.venv\Scripts\python tools\aerocase\cli.py validate cases\agard445_6\agard445_6_R.case.json
.venv\Scripts\python tools\aerocase\cli.py validate <case> --json
.venv\Scripts\python tools\aerocase\cli.py checksum <case> [--write]
.venv\Scripts\python tools\m9_1\build_agard_cases.py --check
.venv\Scripts\python tools\m9_1\build_synthetic_case.py --check
.venv\Scripts\python tools\verify_all.py --only cases
```
