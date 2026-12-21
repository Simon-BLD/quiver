# Flutter results: synthetic_swept_plate_m9_3_segmented_m9_5_r2 / sweep vg_M0p5

**Scope:** case kind 'synthetic', flight-state scope 'test', state class ASM. INTEGRATION DEMONSTRATION: executed with acknowledged unverified dependencies; NOT VALIDATED; no reference flutter speed exists for this case.

* Case: `cases/synthetic_plate/synthetic_plate_segmented_m9_5_r2.case.json` (`aeroelastic-case/1.2`, canonical sha256 `010bff1202032d2d…`); run `synthetic_plate_r2`
* Flight condition: M = 0.5, rho = 0.6 kg/m^3, V = 93.9336 … 398.934 m/s (dV 5); fixed-Mach, fixed-density velocity sweep: V-g diagram at the aerodynamics of M (GAF of M) and the density rho; NOT an atmospheric trajectory (the implied speed of sound V / M varies along the sweep)
* Matched point V = M a: 160.25 m/s (V = M a of the state; reported only, the solution is not changed)
* Modes: [1, 2, 3, 4] at [11.0, 38.5, 61.0, 120.0] Hz; normalisation solver_generalized_mass; structural damping g = 0.02
* GAF: parabolic DLM, symmetric, b_ref = 0.1625 m, k nodes 0 … 1.5 (pchip / low-k none; no extrapolation); Q_ss provider `store`

## Critical point (first p-k onset)

| V [m/s] | f [Hz] | k [-] | q [Pa] | branch | participation |
|---|---|---|---|---|---|
| 174.125775 | 22.260395 | 0.130528 | 9095.94 | 1 | [0.8704, 0.1272, 0.0024, 0.0] |

## All g = 0 crossings (candidates)

| # | branch | direction | V [m/s] | f [Hz] | k | relevance |
|---|---|---|---|---|---|---|
| 0 | 1 | onset | 174.125775 | 22.260395 | 0.130528 | critical (first onset) |

## Stability and convergence

* Status: flutter_onset_found; p-k all converged: True; continuation bisections 0; non-oscillatory points 42
* Divergence speeds below V_end: [206.09443271163786]; stability-inconsistent V: []
* Eigensolution validity counts: {'invalid': 42, 'uncertain': 0, 'valid': 206}

## Warnings

* coupling: surface 'plate': root coverage gap 0.103 mean chords (> 0.1)
* coupling: surface 'plate': leading_edge coverage gap 0.142 mean chords (> 0.1)
* coupling: surface 'plate': trailing_edge coverage gap 0.139 mean chords (> 0.1)
* coupling: mode 5 is essentially in-plane (|w| / |u| = 4.24e-07): the planar coupling transmits only w; its slope errors are not meaningful
* analysis: k-method: 20480 ambiguous tracking steps

## Capability ladder

| level | name | status |
|---|---|---|
| 1 | case_valid | pass |
| 2 | structural_dataset_valid | pass |
| 3 | aero_geometry_valid | pass |
| 4 | mesh_generated_quality_checked | pass |
| 5 | suitable_for_current_planar_dlm | available_unverified |
| 6 | structurally_aerodynamically_compatible | pass_with_warnings |
| 7 | structurally_aerodynamically_coupled_ready_for_gaf | pass_with_warnings |
| 8 | flutter_executable | available_unverified |

*Linear subsonic DLM with p-k at fixed (M, rho). A numerical prediction of the stated model; agreement with another computation (cache reuse, regression) is not physical validation.*
