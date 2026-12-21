# Generic structural modal import (M9.2)

> **Public repository:** the verification reports, preregistrations, build scripts (`tools/m9_2/`) and AGARD 445.6
> outputs named in this document belong to the development history and are not distributed (see `docs/README.md`).

**Status:** implemented and verified on 2026-12-05. See `verification_logs/M9_2_verification_report.md` and the preregistration `docs/m9_2_preregistration.md`.

**Code:** all of it is in `tools/aerocase/`, which contains no `src/` change:

| Module | Role |
|---|---|
| `calculix_io.py` | CalculiX `.frd` / `.inp` / `.dat` readers |
| `importers.py` | Specification-driven CalculiX and CSV importers |
| `modaldata.py` | Data model, normalisation, transforms |
| `femesh.py` | Consistent mass and surface gradients |
| `interface.py` | Interface extraction and the interface field |
| `adapter.py` | Boundary to the existing `ModalSet` |
| `ccx_fixtures.py` | Test-fixture writers |

**Schemas** (in `schemas/`):

| File | Defines |
|---|---|
| `aerocase-calculix-import-1.0` | CalculiX import specification |
| `aerocase-csv-mapping-1.0` | CSV mapping specification |
| `aerocase-modal-dataset-1.0` | Metadata of the dataset |
| `aerocase-interface-field-1.0` | Metadata of the interface field |
| `aeroelastic-case-1.1` | Case schema, adding the interface-field format |

## 1. What the downstream chain needs, and what the sources provide

**Minimal information for the GAF and p–k.** At each interface point the chain needs:
* the coordinates in the aerodynamic frame;
* the normal displacement w;
* ∂w/∂x and ∂w/∂y, only for IPS-R;
* a constrained flag.

For each mode it needs the natural frequency and the unit modal mass. In-plane u and v are carried but are not used by the DLM.

| Source | Stored | Reconstructed by the importer | Assumed | Not available |
|---|---|---|---|---|
| CalculiX `.frd` (2.22, ASCII) | node coordinates (6 digits); connectivity; DISP D1–D3 per mode (6 digits); frequency (10 digits); PGM and PGK | — | nothing | rotations: S8R with `OUTPUT=2D` and solids write no rotation field |
| CalculiX `.inp` | full-precision coordinates; NSETs; `*BOUNDARY`; densities; sections; nodal thickness | consistent mass (check); constrained flags | — | — |
| CalculiX `.dat` | eigenvalues (7 digits); participation factors; effective modal masses | Γ²/m_eff (a second modal-mass record) | — | — |
| TM-100492 CSV (frozen v1.0) | u, v, w; θx and θy (original units) or dw/dx and dw/dy (SI) | — | normalisation: a source **declaration** (1 lbf·s²/in), verified in M1 by reconstruction to −6 % / +4 % | mass matrix; θz |
| Slopes for the coupling | — | tangential gradient of w on element faces (§5), or from genuinely provided rotations | — | for solids, never artificial rotational DOFs |

## 2. Data model `aerocase-modal-dataset/1`

**Arrays** (NPZ, written deterministically by `modaldata.dataset_bytes`):

| Array | Shape | Unit / meaning |
|---|---|---|
| `point_id` | (n,) | unique integer ids |
| `xyz` | (n, 3) | m, canonical frame |
| `translation` | (n, 3, m) | dimensionless: m per m of modal coordinate |
| `rotation` | (n, 3, m) | rad per m of modal coordinate, rotation vector. Present **only** when the source provides rotations; NaN marks an undefined component, e.g. the missing drilling rotation of a slope dataset |
| `freq_hz` | (m,) | Hz |
| `mode_id` | (m,) | mode ids |
| `generalized_mass_kg` | (m,) | 1 after normalisation; NaN if unestablished |
| `generalized_stiffness_N_m` | (m,) | derived as ω² × unit mass; absent if unestablished |
| `constrained` | (n,) | constrained-point flags |
| `elements_<family>_ids` / `_conn` | — | element connectivity |

**`meta_json`** (schema `aerocase-modal-dataset-1.0`) records:
* ids and provenance: importer, every source file with its SHA-256 and size, solver name and version;
* native and canonical units;
* the transform (R, o, L and the rule);
* DOFs and array layout;
* the modal-coordinate dimension;
* availability flags for: translation, rotation (and which components are defined), connectivity, constrained flags, generalised stiffness and mass matrix;
* the frequency record and its checks;
* the normalisation record (§4);
* the sign convention;
* importer-specific blocks: source format, boundary conditions, normalisation notes.

**Conventions:**
* SI units in the canonical structural frame.
* Unit modal mass: ΦᵀMΦ = I kg with φ dimensionless (formulation §1.2).
* Rotations follow the right-hand rule. For a surface z = const, dw/dx = −θy and dw/dy = +θx.

The native data can be recovered exactly with `ModalDataset.to_native()` (inverse transform, scale and signs).

## 3. Readers

### 3.1 CalculiX (`calculix_io`, `importers.import_calculix`)

The implemented subset is listed in the `calculix_io` docstring:
* `.frd`: ASCII, node block `2C`, element block `3C` (FRD types 1–12), result blocks `100C` with the step parameters `1P` (STEP, GM, GK, MODE), and the field header and components `-4` / `-5`.
* `.inp`: without `*INCLUDE`.
* `.dat`: eigenvalue table, participation factors, effective modal masses.

Binary `.frd` files are rejected. Every format error names the file and the line.

**Facts that the reader relies on (M9.2 audit):**
* he20 elements are written to the `.frd` with node positions 13–16 and 17–20 swapped relative to the deck. The reader converts them to deck order, and a test verifies this.
* Static steps in the same file are skipped with a warning.
* Element blocks are sorted by element id, so record order is irrelevant.

**Specification** (`aerocase-calculix-import/1`):
* `files`: frd (required), inp and dat, each with a path relative to the specification file and its SHA-256. A file that differs from its declared checksum is rejected (SOURCE_CHECKSUM).
* `units`: the deck's consistent system. Length is m, mm, cm, in or ft. Mass is kg, g, t, slug, lbf·s²/in or lbm. lbf is a force and is rejected as a mass unit.
* `frame`: native → canonical frame.
* `modes`: optional mode selection.
* `normalization`: which evidence is used, the deck-mass quadrature, an optional declaration, tolerances.
* `sign_convention`: `as_provided` or the display rule `largest_component_positive`.

**Checks performed:**

| Check | Code(s) |
|---|---|
| Modes present, unique and with a DISP field | NO_MODES, DUPLICATE_MODE, MODE_NOT_FOUND, MISSING_DISPLACEMENT |
| Every mode covers the same node set | INCONSISTENT_NODES |
| Deck coordinates (preferred: full precision) agree with the `.frd` within the `.frd` precision (5.5e-6 relative) | DECK_MISMATCH |
| Deck and `.frd` connectivity identical | DECK_MISMATCH |
| `.frd` frequency agrees with √(PGK/PGM)/2π and with the `.dat` to 1e-6 | FREQUENCY_INCONSISTENT |
| No non-positive eigenvalues | NONPHYSICAL_FREQUENCY |

Constrained flags are the nodes whose translations 1–3 are fixed by `*BOUNDARY`. Deck NSETs smaller than the model are kept in memory for interface selection.

### 3.2 CSV with a mapping (`importers.import_csv`)

The CSV is a wide layout: one row per point, columns per mode via templates such as `"m{mode}_w"`. The mapping (`aerocase-csv-mapping/1`) is validated against its schema **before** the file is read. It declares:
* ids, coordinates (a column, or a constant `{"value": …}`) and the constrained flag;
* all three translations, which are required;
* rotations, as `rotation_vector` (θx, θy, θz columns; any may be missing) or `surface_slopes` (dw/dx, dw/dy);
* frequencies in Hz or rad/s, given inline or by a JSON pointer into a checksummed file;
* the length unit and the frame;
* normalisation: `declared` (needs a reference), `generalized_mass` (values and unit), or `none`.

Errors name the file, row, column and mode, for example `d.csv:3, column 'm1_uz', mode 1`. Error codes:
* MISSING_COLUMN (with close-match hints)
* BAD_VALUE
* ROW_LENGTH
* DUPLICATE_COLUMN
* DUPLICATE_POINT_ID
* NONFINITE
* MISSING_COMPONENT

**No commercial format is claimed.** Data from Nastran, Abaqus, ANSYS or other codes enter only through CalculiX-layout files or a CSV export with a mapping.

## 4. Normalisation (explicit and auditable)

The target is K Φ = M Φ Ω² with M_modal = ΦᵀMΦ = I kg. A scale factor is **never** inferred from the vector amplitude. Evidence is passed explicitly to `modaldata.normalize`.

| Source priority | Evidence kind | Status |
|---|---|---|
| 1 | Generalised masses reported by the solver or user (FRD PGM; mapping values). The modal coordinate is a length for a mass unit and dimensionless for a mass × length² unit | `solver_generalized_mass` |
| 2 | Complete mass matrix (user-supplied, or assembled independently from the deck for solids) | `mass_matrix` |
| 3 | Referenced declaration (a document statement with its verification) | `declared` |
| — | Nothing | `unestablished`: the vectors are kept unscaled; not production-eligible |

* **Cross-checks.** Every piece of evidence that is not the source becomes a cross-check with a relative tolerance (defaults: generalised mass 1e-5, complete matrix 1e-5, incomplete matrix 1e-2, orthogonality 1e-4, declaration 1e-6).
* **Orthogonality.** When a mass matrix is available, |φᵢᵀMφⱼ|/√(mᵢmⱼ) is checked.
* **Incomplete mass matrices.** A shell's deck mass is incomplete because it omits rotary inertia. It is accepted only as a check: the result must lie in [1 − 1e-2, 1 + 1e-5], and orthogonality only to 1e-2. It is never the source.
* **Not checkable.** The record lists everything that cannot be checked, for example "orthogonality needs a mass matrix" when only diagonal masses are given.
* **Production eligibility.** `production_eligible` is true only if a source exists and every check passes.
* **Audit trail.** The original vectors and every scale factor are preserved: `scale_translation`, `scale_rotation` (= scale / L), the native modal masses, and the signs.

Independent deck mass (`femesh.mass_matrix`):
* S8/S8R shells: ∫ρtNN dA with nodal or section thickness, 3 × 3 Gauss. Translational only.
* C3D20/C3D20R solids: ∫ρNN dV with reduced 2 × 2 × 2 Gauss (the M3 rule) or full 3 × 3 × 3. This is complete for solids.

## 5. Slopes from the mesh (no artificial rotations)

`femesh.surface_gradient` computes, at a face node a, T = dN(s_a)ᵀX and ∇ₛf = Tᵀ(TTᵀ)⁻¹dN(s_a)ᵀf. The result is averaged over the faces sharing the node, and the unit normals are returned with it.
* **Shells:** the faces are the elements.
* **Solids:** the hex20 faces whose eight nodes lie on a selected plane or node set. For AGARD B this is the mid-plane z = 0.
* **Exactness:** exact for fields that are quadratic on the face (test T4: 1e-10).
* **Order of operations:** coordinates and translations are transformed into the target frame **first**; w and its gradient are reconstructed afterwards. The face normals must be parallel to the target z within 1e-6 rad, otherwise SURFACE_NOT_NORMAL_TO_Z is raised.

## 6. Frames, units and the interface field

**Frames.** A frame is given as an origin {value, unit} plus x and y axes, or as a 3 × 3 rotation. Only proper rotations are accepted: orthonormal to 1e-10 with det = +1, otherwise INVALID_FRAME.
* Import: p_c = o + R(L p_n); v_c = R v_n; θ_c = R θ_n.
* Extraction to a target frame: p_t = Rᵀ(p_c − o); v_t = Rᵀv_c.

Rotation vectors with undefined components are rotated with `rotate_partial`. A result component that would need an undefined input, such as a tilted frame applied to a slope dataset with no θz, stays undefined, and extraction reports ROTATION_UNDEFINED. Nothing is guessed.

**Units:**
* Length: m, mm, cm, in, ft.
* Mass: kg, g, t, slug, lbm, lbf·s²/in. Mass × length² (dimensionless modal coordinate): kg·m², lbf·s²·in, slug·ft².
* Frequency: Hz or rad/s, always explicit.
* lbf, lb and kgf are rejected as masses, with an explanation.

**Interface selection** (`interface.select` / `extract`). The geometry tolerance is relative to the model size (the bounding-box diagonal); default 1e-6.

| Selection | Behaviour |
|---|---|
| `{"all": true}` | every dataset point |
| `{"point_ids": […]}` | explicit ids; ids that are not dataset points give NO_MATCH |
| `{"node_set": NAME}` | a deck NSET kept by the importer |
| `{"plane": …}` | points on a plane |
| `{"table": {rows [[id, x, y, z]], unit, frame, tol_rel, source}}` | each row must match exactly one structural point: NO_MATCH or AMBIGUOUS_MATCH otherwise. **No interpolation** in M9.2 |

Nothing assumes 121 joints, an 11 × 11 grid, the AGARD leading edge, span, chord or spacing, or identical frames.

**Slope methods:** `mesh_surface_gradient`, `rotation_vector` (dw/dx = −θy, dw/dy = +θx; needs points in z = const of the target frame), or `none`.

**Interface field** `aerocase-interface-field/1`. This is the hand-over to the future generic spline (M9.3+). Contents:
* `point_id`, and `source_point_id` (the matched structural points);
* `xyz` (m, target frame) and `translation` (n, 3, m), with w = `translation[:, 2, :]`;
* `slopes` (n, 2, m) or none;
* `constrained`, `freq_hz`, `mode_id`;
* meta: dataset normalisation record, provenance, target frame, selection record (tolerance, maximum match distance, table source), slope method and rule.

## 7. Adapter and readiness

**Adapter.** `adapter.to_modalset(field)` fills the verified `agard_flutter.coupling.modal.ModalSet` with the values unchanged. It refuses:
* non-planar fields (NOT_PLANAR);
* missing slopes, when they are required;
* missing constrained flags;
* a normalisation that is not production-eligible.

`adapter.coupling_readiness(field, method, agard_planform)` gives the level reached for `ips`, `ips_rot` or `grid`. AGARD edge augmentation is never applied silently: `ips_rot` is coupling-ready only with `agard_planform=True` (OI-52), and `grid` only for the 11 × 11 joint grid.

**Readiness ladder.** It is reported by `modaldata.readiness`, by `adapter.coupling_readiness`, and by the case validator (`Report.readiness`):

| Level | Meaning |
|---|---|
| 1 `parsed` | the files were read |
| 2 `structurally_validated` | ids unique; values finite; frequencies positive; normalisation established and every check passed; checksums recorded |
| 3 `coupling_ready` | the interface points lie on the aerodynamic surface; the coupling method and edge augmentation are implemented for the case; slopes are present if the method needs them |
| 4 `flutter_executable` | **not reachable in M9.2**: there is no case-driven run path |

**Case schema 1.1** adds the modal format `aerocase-interface-field/1` and the annotation status `generic_import`. The validator classifies this format as `available_unverified`: the GAF and flutter chain has not been executed from an imported field. Schema 1.0 cases are unchanged.

## 8. AGARD regression through the generic path

`tools/m9_2/build_modal_generic.py` imports four datasets: R (the frozen SI CSV and the original-unit CSV), A0 and B0 (the M3 `.frd` + `.inp` + `.dat`). It selects the 121 joints **by coordinates** from `data/processed/agard4456_reference_fem_joints.csv`.

**Outputs:**

| Location | Contents |
|---|---|
| `data/processed/modal_generic/` | the interface fields; `m9_2_agard_regression.json` (preregistered criteria, measured values, PASS / DEVIATION); `MANIFEST.json` |
| `cases/agard445_6_generic/` | case files using schema 1.1 |

Results are in the M9.2 report:
* R is bitwise equal to `load_weakened3`.
* A and B u, v, w are bitwise equal to the M3 exports.
* Four preregistration deviations are explained there: A8, A9 at the constrained root joints, R2 coordinates, and T3.

## 9. Fixtures, synthetic data and tests

`ccx_fixtures` writes `.inp`, `.frd` and `.dat` files in the inspected ccx 2.22 record layout. They are used only for tests and synthetic data, and no solver is run.

`tools/m9_2/build_synthetic_plate.py` builds the non-AGARD dataset in `cases/synthetic_plate/`, with these properties:
* a swept, tapered S8 plate;
* mm–t–s units, with a rotated and translated CAD frame;
* assumed modes, M-orthonormalised and then printed with max |φ| = 1, so PGM ≠ 1;
* assigned frequencies (ASM).

It imports through the same path as A and B. It is `structurally_validated`, and `coupling_ready` for plain `ips` only.

**Tests:**
* `tests/unit/test_modal_import.py`:
  * analytic cases T1–T4 in two frames and two unit systems;
  * normalisation, units and frames;
  * the negative cases;
  * reordered files.
* `tests/regression/test_m9_2_modal_import.py`:
  * builders and manifest;
  * preregistered verdicts;
  * R1 live;
  * disguised AGARD D1–D5;
  * cases and readiness.

## 10. Limitations

* **Rotations.** CalculiX shells with `OUTPUT=2D` and all solids provide no rotations. Slopes are reconstructed from the mesh. Rotations from expanded 3-D shell nodes are not read.
* **Element families.** Mass and gradient are implemented for quad8 and hex20. Other families (quad4, tet10, beams) are read but reported as unsupported for mass and slopes.
* **Interface matching.** Interface points must coincide with structural points; there is no interpolation. Curved and non-planar lifting surfaces are not coupling-ready, because `ModalSet` is planar.
* **Full flutter invariance under disguise is not claimed.** No GAF or p–k run is made from imported data in M9.2.
* **Synthetic plate.** Its deck-mass check is not independent: the generator uses the same consistent-mass routine.
