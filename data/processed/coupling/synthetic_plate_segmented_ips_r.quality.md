# Coupling quality report: `synthetic_plate_segmented_ips_r`

synthetic swept plate, generic IPS-R with explicit augmentation (offsets 0.025 local chord / span; root clamped nodes not augmented)

* method **ips_r**; load model **quarter_chord_point**; format `aerocase-coupling/1`
* interface field `cases/synthetic_plate/plate_interface.npz` (slopes: mesh_surface_gradient); aero mesh `data/processed/aero_mesh/synthetic_plate_segmented.aeromesh.npz`
* normalisation: solver_generalized_mass (production-eligible: True)
* frame transform: normal sign s = 1, det R = 1

| Item | Value |
|---|---|
| interface points / constrained / virtual / spline points | 77 / 7 / 27 / 104 |
| NN spacing min / median / max [m] | 0.04167 / 0.05417 / 0.06667 |
| evaluation points outside the interface hull | 0.0% (max 0 m = 0 h_med) |
| max / RMS gap (nearest interface point / h_med) | 0.912 / 0.558 |
| M9.3 geometric coverage verdict | compatible_with_warnings |
| condition number | 1.151e+05 (ok) |
| rigid-body reproduction (values rel / slopes abs) | 1.78e-12 / 3.27e-11 |
| interpolation residual at the points, max over modes | 2.17e-12 |
| leave-one-out RMS per mode (rel. max w) | 0.00133, 0.00427, 0.00166, 0.00349, 0.064 |
| out-of-plane fraction per mode | 1, 1, 1, 1, 4.24e-07 |
| slope reconstruction, gradient rel. error per mode | 0.00915, 0.00686, 0.0167, 0.0215, 1.08 |
| virtual work / equilibrium (quarter_chord_point) | 4.2e-17 / 8.5e-13 |
| virtual work / equilibrium (quarter_chord_line) | 5.1e-18 / 8.5e-13 |
| virtual work / equilibrium (panel_area) | 2.2e-17 / 8.3e-13 |

**Checks:** S2_rigid_values pass, S2_rigid_slopes pass, S3_node_residual pass, L1_virtual_work pass, L2_equilibrium pass, finite_operators pass

**Capability ladder**

1. `case_valid`: **pass**
2. `structural_dataset_valid`: **pass**
3. `aero_geometry_valid`: **pass**
4. `mesh_generated_quality_checked`: **pass**
5. `suitable_for_current_planar_dlm`: **available_unverified**
6. `structurally_aerodynamically_compatible`: **pass_with_warnings**
7. `structurally_aerodynamically_coupled_ready_for_gaf`: **pass_with_warnings**
8. `flutter_executable`: **unavailable**

**Warnings**

* surface 'plate': root coverage gap 0.103 mean chords (> 0.1)
* surface 'plate': leading_edge coverage gap 0.142 mean chords (> 0.1)
* surface 'plate': trailing_edge coverage gap 0.139 mean chords (> 0.1)
* mode 5 is essentially in-plane (|w| / |u| = 4.24e-07): the planar coupling transmits only w; its slope errors are not meaningful

> A small spline residual or leave-one-out error is NOT evidence of flutter convergence; convergence must be shown on the GAF / flutter results with interface-point and panel refinement.
