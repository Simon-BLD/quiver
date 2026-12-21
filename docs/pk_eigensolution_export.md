# p–k eigensolution export: format and conventions (schema `pk-eigensolution-export/1`, M8.5)

The export stores the tracked p–k eigensolutions of a velocity sweep: eigenvalues, complex eigenvectors, solver status, re-evaluation checks and branch-continuity metrics. It is a **serialisation** of what `pk_solver.pk_sweep` computes; no setting or label is changed.

* **Generic exporter:** `tools/pk_export/pk_eigen_export.py`. Its input is any `AeroelasticSystem` + `PKSweep` (+ crossings), and it contains no benchmark constant.
* **AGARD driver:** `tools/m8_5/export_pk_modes.py`.
* **Criteria:** `docs/m8_5_preregistration.md`.

## 1. Files
| File | Content |
|---|---|
| `results/m8_5/pk_modes/{case}.npz` | one case (structural model × flight condition); NumPy arrays (no pickled objects) plus `meta_json` |
| `results/m8_5/pk_modes_manifest.json` | schema `pk-eigensolution-manifest/1`: conventions, flag bits, criteria, provenance, per-case summary, SHA-256 and size of every NPZ, `all_pass` |

**Deterministic NPZ:**
* the members are uncompressed and in sorted key order;
* zip timestamps are fixed at 1980-01-01;
* `allow_pickle=False`.

A complete re-run (`--check`) reproduces every byte. Load a file with `pk_eigen_export.load_npz(path)`, which returns `(arrays, meta)`.

## 2. Arrays (nR tracked roots, nV velocities, n generalised coordinates)
| Key | Shape, dtype | Meaning / unit |
|---|---|---|
| `V` | (nV,) f8 | velocity [m/s] (ascending, including bisection refinements) |
| `p` | (nR, nV) c16 | eigenvalue p = σ + iω [1/s], upper-half-plane member |
| `k` | (nR, nV) f8 | reduced frequency Im p · b_ref / V [-]; 0 for non-oscillatory points |
| `g`, `f` | (nR, nV) f8 | g = 2 Re p / Im p [-], f = Im p / 2π [Hz]; NaN for non-oscillatory points |
| `x_raw` | (nR, nV, n) c16 | solver eigenvector: **displacement** block of z = [x; p x], unit 2-norm, LAPACK phase, never modified |
| `generalised_mass` | (nR, nV) f8 | x_rawᴴ M_hh x_raw (= 1 for unit-modal-mass modes) |
| `phase_ref_index`, `phase_ref_factor` | (nR, nV) i4 / c16 | display convention: j_ref = argmax \|x_i\|² M_ii, c = conj(x_jref)/\|x_jref\| (\|c\| = 1); x_disp = c · x_raw |
| `converged`, `oscillatory` | (nR, nV) bool | solver status |
| `iterations`, `method` | (nR, nV) i4 / U24 | solver iterations and method ("fixed-point", "relaxed", "brent", "brent-scan", "non-oscillatory", "no consistent k (fold)", "failed") |
| `residual_solver`, `residual_recomputed` | (nR, nV) f8 | relative QEP residual as reported by the solver, and recomputed with the matrices at the stored (V, k) |
| `consistency`, `uniqueness`, `pairing` | (nR, nV) f8 | re-solved QEP at (V, k): \|p′ − p\|/\|p\|; second-nearest / nearest eigenvalue distance; 1 − MAC(x, x′) |
| `qep_index`, `qep_spectrum`, `spectral_gap` | (nR, nV) i4; (nR, nV, 2n) c16; (nR, nV) f8 | solver mode index (column of the selected pair in that root's QEP); all eigenvalues of that QEP; nearest other eigenvalue relative to \|p\| |
| `selection_mac`, `mac_prev`, `mac_next` | (nR, nV) f8 | solver selection MAC; MAC with the same root at the previous / next velocity (NaN where not applicable) |
| `close_rel` | (nR, nV) f8 | min over other oscillatory tracked roots of \|p_s − p_r\|/\|p_r\| |
| `flags`, `status`, `envelope_ok` | (nR, nV) i4 / i1 / bool | reason bits (§3); 0 valid, 1 uncertain, 2 invalid; linear-envelope permission (valid or uncertain, oscillatory, \|g\| ≤ 0.10) |
| `inert_branch` | (nR,) bool | \|g\| ≤ 1e-9 on the whole branch |
| `crit_*` | (nc, …) | the g = 0 crossings (`pk_flutter_points`): `crit_V`, `crit_root`, `crit_p`, `crit_k`, `crit_x_raw`, `crit_direction`, `crit_residual_solver`, `crit_residual_recomputed`, `crit_consistency`, `crit_pairing`, `crit_converged`, `crit_bracket_V`, `crit_phase_ref_index`, `crit_phase_ref_factor` |

**`meta_json` (string):**
* schema and case id;
* structural model and modal-set sources;
* aerodynamic dataset (Q_ss cache, DLM, coupling, GAF definition);
* flight condition and convention;
* solver settings, V_start and the density-continuation diagnostics;
* `summary` (counts, flag counts, maxima and minima of the checks, the lists of uncertain and invalid points, phase-reference changes, crossings, solver warnings);
* `reproduction` (R1–R3 against the frozen predictions);
* `invariants` (N1, N2, N6).

## 3. Flag bits and validity classes
| Bit | Name | Class effect |
|---|---|---|
| 0 | NOT_CONVERGED | invalid |
| 1 | NON_OSCILLATORY | invalid (p–k assumption k = Im p b/V does not hold; OI-27) |
| 2 | RESIDUAL | invalid (solver > 1e-10 or recomputed > 1e-9) |
| 3 | CONSISTENCY | invalid (\|p′ − p\| > 1e-9 \|p\| or uniqueness < 10) |
| 4 | PAIRING | invalid (1 − MAC > 1e-9) |
| 5 | NORMALISATION | invalid (\|‖x‖ − 1\| > 1e-12) |
| 6 | LOW_SELECTION_MAC | uncertain (< 0.90) |
| 7, 8 | LOW_STEP_MAC_PREV / _NEXT | uncertain (< 0.90) |
| 9, 10 | ASSIGN_SWAP_PREV / _NEXT | uncertain (the Hungarian assignment differs from the solver label) |
| 11, 12 | ASSIGN_AMBIGUOUS_PREV / _NEXT | uncertain (margin rule of `mode_tracking.assign`) |
| 13 | CLOSE_MODES | information (another root within 5 % in \|p\|) |
| 14 | INERT_BRANCH | information |
| 15 | STRONGLY_DAMPED | information (\|g\| > 0.10: no linear envelope) |

* The bits are also stored in the manifest (`conventions.flags`).
* A non-converged or non-oscillatory point usually also fails the re-evaluation checks (bits 2–4) as a consequence. The explorer then shows only the primary reason; the export keeps all the bits.
* **Labels are never changed.** An uncertain point keeps the solver's label, vector and eigenvalue.

## 4. Conventions
* **Time dependence:** ξ(t) = Re[a x e^{pt}], with p = ω(γ + i) and g = 2γ. The amplitude a is arbitrary (linear eigenvector).
* **Modal coordinates:** ξ [m] of unit-modal-mass modes (ΦᵀMΦ = I kg). For AGARD the unit 2-norm of `x_raw` is therefore the generalised-mass norm.
* **Physical displacement field:** u(x, y, t) = Re[a Σ_i x_i φ_i(x, y) e^{pt}].
* **Growth rate:** away from g = 0, σ = Re p is the p–k (Hassig) approximation. M2b found |Δg| ≈ 0.003 for |g| ≲ 0.08 and up to 0.013 at |g| ≈ 0.2 on the 2-DOF section. It is not an exact transient decay rate, and it is not a prediction of finite amplitudes.

## 5. Regeneration
```powershell
.venv\Scripts\python tools\external_assets.py verify               # Q_ss caches present (restore from the M8.3 archive otherwise)
.venv\Scripts\python tools\m8_5\export_pk_modes.py --check         # recompute (~35 s), compare every byte; never overwrites
.venv\Scripts\python tools\viewer\build_explorer_data_v2.py --check
.venv\Scripts\python tools\viewer\build_explorer.py --check
```

**Using the exporter for another model** (no AGARD assumption):
```python
arrays, summary = pk_eigen_export.export_sweep(system, sweep, crossings)   # system: AeroelasticSystem; sweep: PKSweep
open(path, "wb").write(pk_eigen_export.npz_bytes(arrays, {"schema": pk_eigen_export.SCHEMA, "summary": summary, ...}))
```
