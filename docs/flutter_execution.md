# Case-driven flutter execution (M9.5)

Written for engineers who want to run a flutter analysis from a case file without editing Python. Design record and
acceptance criteria: `docs/m9_5_preregistration.md`. Evidence: `verification_logs/M9_5_verification_report.md`.

## 1. What it does

```
case (aeroelastic-case/1.x) ──► M9.1 validation
  modal input (M9.2 interface field) ─┐
  aero mesh (M9.3, rebuilt from case) ├─► M9.4 coupling (IPS / IPS-R, explicit frame transform) ─► Phi = [w; dw/dx; dw/dy]
                                      │
aerodynamic matrices Q_ss(M, k) ◄─────┘  (legacy AGARD cache | content-addressed store | DLM computation within budget)
GAF   Q(k) = Phi^T Q_ss(k) Phi  [m per unit modal coordinate, unit modal mass]
p-k   frozen flutter3d.analyse (density continuation, tracked sweep, Brent-refined g = 0 crossings, k-method cross-check)
out   aerocase-flutter-results/1 (.flutter.npz + .summary.md), one file per sweep
```

The numerical algorithms (DLM, GAF, p–k, stability) are the verified, frozen ones in `src/agard_flutter/`. The driver
(`tools/aerocase/flutterrun.py`) only orchestrates them and checks that the inputs belong together.

## 2. Command line

```
.venv/Scripts/python tools/aerocase/run_flutter.py plan  <run.json> [--json]
.venv/Scripts/python tools/aerocase/run_flutter.py run   <run.json> [--out DIR] [--authorize-dlm]
.venv/Scripts/python tools/aerocase/run_flutter.py check <run.json> [--out DIR]
```

* `plan` – validation and preparation only. Lists the case, coupling, modes, flight conditions, every reused
  aerodynamic dataset (path, SHA-256, provider, equivalence numbers) and every missing matrix with its estimated cost.
  No AIC is assembled and no p–k is run (checked by instrumentation, G3).
* `run` – executes and writes `<out>/<run id>__<sweep id>.flutter.npz` and `.summary.md`.
* `check` – re-executes in memory and compares with the written files (all arrays and metadata except the declared
  `provenance.run_environment` block). Prints `OK`, `DIFFERS` or `MISSING` per sweep.
* Exit codes: 0 success, 1 rejected / failed / differs, 2 usage error.
* `--authorize-dlm` – explicit authorisation to compute missing matrices above the run's budget (the run must still
  allow computation).

Example (supported, AGARD model R, all three TN D-1616 conditions, cached matrices, about 40 s):

```
.venv/Scripts/python tools/aerocase/run_flutter.py run cases/flutter_runs/agard445_6_R.run.json
```

## 3. Run file `aerocase-flutter-run/1`

Schema `schemas/aerocase-flutter-run-1.0.schema.json`; paths are relative to the run file. Physical inputs come only
from the case; the run says what to execute and from where matrices may be taken.

```json
{"schema": "aerocase-flutter-run/1", "id": "agard445_6_R",
 "case": "../agard445_6_generic/agard445_6_R_generic_import.case.json",
 "coupling": "../coupling/agard445_6_R_ips_r.coupling.json",
 "sweeps": ["sweep_tp3_M0p499", "sweep_tp2_M0p678", "sweep_tp1_M0p901"],
 "aero_matrices": {"sources": [{"kind": "legacy_registry", "path": "legacy_qss_registry.json"},
                               {"kind": "store", "path": "../../work/m9_5/aero_matrices"}],
                   "compute": {"allowed": false, "max_estimated_wall_s": 600}},
 "acknowledgements": {"unverified_dlm_geometry": false, "structural_damping": false, "reason": "..."},
 "output": {"dir": "../../results/m9_5/agard445_6"}}
```

Supplied runs (`tools/m9_5/build_runs.py`): `agard445_6_{R,A,B}.run.json`, `synthetic_plate.run.json` (8 × 16),
`synthetic_plate_r2.run.json` (16 × 32).

## 4. Flight condition convention

Only `fixed_mach_density_velocity_sweep` is executed: the GAF is that of the state's Mach number, the density is the
state's, and V is swept. This is a V–g diagram, **not an atmospheric trajectory**: the implied speed of sound V / M
varies along the sweep. When the state defines a speed of sound, the matched point V = M a is reported (never used to
change the solution). The case must acknowledge the decoupling (`acknowledge_mach_velocity_decoupling`).
`matched_velocity_density_sweep` is rejected (`UNSUPPORTED_SOLVER_OPTION`). No atmosphere model is ever inferred.
q = ρ V² / 2 and k = ω b_ref / V are computed by the frozen `AeroelasticSystem`. M ≥ 0.95 is rejected
(`MACH_LIMITATION`).

## 5. Aerodynamic matrices and caches

* **Legacy AGARD caches** (`cases/flutter_runs/legacy_qss_registry.json`): the M3b / M7 32 × 64 Q_ss files
  (Git-excluded external assets). Used only after: file SHA-256 = registry = external-assets manifest; equal M, k nodes,
  b_ref, kernel, symmetry, steady part; mesh corners equal to the AGARD mesh (≤ 1e-12 × span); one-to-one point map
  (≤ 1e-12 m) with equal constraint flags; generic coupling operators equal to the M5 operators rebuilt on the cache
  joints (≤ 1e-10). Provider `legacy_cache_operator_equivalent`.
* **Store** (content-addressed, `work/m9_5/aero_matrices/<id>.npz`): identifier = SHA-256 over the mesh corners, the
  operator digests, M, k nodes, b_ref, kernel, symmetry, steady part and the software revision (aero3d sources,
  generator module, NumPy / SciPy). Write-once; every use re-verifies identifier, record and array checksums
  (`AERO_MATRIX_PROVENANCE` otherwise). A change of the generator or DLM code therefore invalidates the cache.
* **Computation** – frozen `assemble_aic` + LU, only if `compute.allowed` and the estimate is within
  `max_estimated_wall_s` (else `AERO_MATRIX_MISSING` unless `--authorize-dlm`). Estimate t = 345 s × r² per (M, k) for
  r = n_panels / 2048 ≤ 1, × r³ above (review F5). Computed matrices are written to the store (if one is listed) and
  re-read through its verification, so a first run and a rerun give identical results (provider `store`, with the
  generation check Φᵀ Q_ss Φ = `gaf_at` ≤ 1e-12); the computation and its wall time appear only in
  `provenance.run_environment`.
* **Cache reuse is a numerical identity statement, never physical validation.**

## 6. Capability gates

Fatal (the run is rejected with all codes found; nothing numerical is executed):

| Code | Rejected when |
|---|---|
| `RUN_INVALID` | the run file violates its schema |
| `CASE_INVALID` | M9.1 status `invalid` (schema, checksum, references, physical checks) |
| `MODAL_MASS_UNVERIFIED` | unit modal mass not established (normalisation not production-eligible or check `not_available`) |
| `MODES_MISMATCH` | retained modes missing from / duplicated in the coupling; case frequencies ≠ coupled data (> 1e-9) |
| `STRUCTURE_MISMATCH` | case modal input ≠ coupling interface field (path or SHA-256) |
| `MESH_MISMATCH` | coupling mesh ≠ mesh rebuilt from the case; b_ref differs |
| `COUPLING_CASE_MISMATCH` | case coupling block ≠ M9.4 spec (method, load transfer, augmentation); case structural frame ≠ coupling transform (≤ 1e-12) |
| `COUPLING_NOT_READY` | M9.4 level 7 fails or a coupling rejection code applies |
| `DLM_GEOMETRY_UNVERIFIED` | aero level 5 `available_unverified` without `acknowledgements.unverified_dlm_geometry` |
| `STRUCTURAL_DAMPING_UNVERIFIED` | g ≠ 0 without `acknowledgements.structural_damping` |
| `FLIGHT_STATE_INCONSISTENT` | sweep / state undefined, V ≠ M a, untabulated M, ρ ≤ 0, bad velocity grid, missing acknowledgement |
| `MACH_LIMITATION` | M ≥ 0.95 |
| `UNSUPPORTED_SOLVER_OPTION` | matched-velocity sweep; any solver option the frozen analysis cannot honour (max_iter 200, oscillatory tol 1e-9, MAC 0.9, 10 refinements, 20 continuation steps, inert noise 1e-9, Brent, density continuation, ascending labels); extrapolation; k grid not from 0; missing k-method block; damping value with model `none`; preload |
| `AERO_MATRIX_INCOMPATIBLE` / `_PROVENANCE` / `_MISSING` | §5 checks fail / checksum or metadata mismatch / not available and not computable within budget |

Non-fatal (reported, run proceeds): M9.4 `pass_with_warnings` items (in-plane modes, coverage gaps, conditioning),
M9.3 geometric warnings, matched-point information. Level 8 `flutter_executable` is `verified` only if every
dependency is verified (AGARD: yes), otherwise `available_unverified` and the results say *integration demonstration,
not validated*.

Many inconsistencies are caught twice (M9.1 validator, then the driver); the driver checks are defence in depth.

## 7. Results `aerocase-flutter-results/1`

Deterministic NPZ (`tools/aerocase/flutterio.py`), metadata schema `schemas/aerocase-flutter-results-1.0.schema.json`,
array checksums verified on read.

* Arrays: `mode_id`, `freq_hz`; GAF at the nodes `gaf_k`, `gaf_Q`; the M8.5 eigensolution export with prefix `pk_`
  (`pk_V`, `pk_p`, `pk_g`, `pk_f`, `pk_k`, `pk_x_raw` (n_root, n_V, n_mode), `pk_status` 0 valid / 1 uncertain /
  2 invalid, `pk_flags`, crossing arrays `pk_crit_*`); k-method arrays `km_*`; stability arrays `stab_*`.
  **A non-oscillatory, unconverged or failed point never carries an eigenvector** (`pk_x_raw` = NaN, status 2).
* Metadata: run, case (path, checksum, status), flight condition (convention label, units, matched point), structure
  (modes, frequencies, normalisation, damping convention, in-plane modes), aerodynamics (kernel, symmetry, b_ref, k grid,
  interpolation, aero-matrix identifier, provider and equivalence record, GAF row/column norms), coupling (id, method,
  operator digests), solver settings, flutter (status, critical point, all crossings with relevance labels, divergence,
  stability-inconsistent V, inert branches), convergence, eigensolutions, warnings, capability ladder 1–8,
  unsupported features, scope and disclaimer, provenance (src tree hash per the M7a definition, tools hash, input
  hashes, run environment).
* Flutter status: `flutter_onset_found`, `no_onset_in_sweep`, `rejected_k_range`, `aborted_k_range`, `aborted_error`.
  An aborted sweep is an error, never "stable".
* Reporting conventions: g = 2 Re p / Im p (p = ω(γ + i)); the critical point is the lowest-V converged oscillatory
  onset; recoveries and unconverged crossings are listed with their labels; damping of strongly damped roots is not a
  physical result (OI-27). The k-method onset/recovery label is not used (`label_not_used`).

The `.summary.md` companion is the engineer-readable view. The historical Results Explorer datasets are not changed;
an adapter from this format is a follow-up (verification report §10).

## 8. Supported scope and limitations

Supported: one planar lifting surface (single trapezoid or planar segmented, M9.3), IPS or IPS-R coupling, unit-modal-
mass modal data, uniform hysteretic damping (p–k viscous equivalent), symmetric half model, quartic or parabolic DLM,
subsonic M < 0.95, fixed-(M, ρ) velocity sweeps. Not supported (rejected or labelled, never claimed): matched-velocity
or atmospheric sweeps, several surfaces, control surfaces, nonplanar / dihedral DLM (OI-54), transonic flow, preload,
nonlinear aerodynamics. Known open items: OI-27, OI-36, OI-44, OI-56, OI-57, OI-58, OI-59 (`docs/open_issues.md`).

* OI-58: a strongly damped root that turns real can make the frozen p–k fallback fail. The sweep is then reported as `aborted_error`.
* OI-59: near a close root pair, or when a real unstable root re-selects an oscillatory neighbour, two tracked roots can collapse onto one eigenvalue. The frozen sweep then bisects every remaining step to full depth and runs practically forever. **`run_flutter.py` has no per-run time limit:** interrupt such a run by hand and treat it as aborted, never as stable. If the sweep ever completes, the collapse appears only as the warning "two roots selected the same eigenvalue (unresolved after 10 bisections)", and a branch has then been lost. Corrections are proposed in CP-007 §3b.
