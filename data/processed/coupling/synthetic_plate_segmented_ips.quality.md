# Coupling quality report: `synthetic_plate_segmented_ips`

synthetic swept plate (M9.2 S8 deck, 77 interface nodes) on the M9.3 FEM-guided segmented mesh; plain IPS

* method **ips**; load model **quarter_chord_point**; format `aerocase-coupling/1`
* interface field `cases/synthetic_plate/plate_interface.npz` (slopes: mesh_surface_gradient); aero mesh `data/processed/aero_mesh/synthetic_plate_segmented.aeromesh.npz`
* normalisation: solver_generalized_mass (production-eligible: True)
* frame transform: normal sign s = 1, det R = 1

| Item | Value |
|---|---|
| interface points / constrained / virtual / spline points | 77 / 7 / 0 / 77 |
| NN spacing min / median / max [m] | 0.04167 / 0.05417 / 0.06667 |
| evaluation points outside the interface hull | 0.0% (max 0 m = 0 h_med) |
| max / RMS gap (nearest interface point / h_med) | 0.912 / 0.558 |
| M9.3 geometric coverage verdict | compatible_with_warnings |
| condition number | 1.023e+04 (ok) |
| rigid-body reproduction (values rel / slopes abs) | 6.16e-14 / 7.80e-13 |
| interpolation residual at the points, max over modes | 3.37e-14 |
| leave-one-out RMS per mode (rel. max w) | 0.00175, 0.0129, 0.00693, 0.0306, 0.164 |
| out-of-plane fraction per mode | 1, 1, 1, 1, 4.24e-07 |
| slope reconstruction, gradient rel. error per mode | 0.0422, 0.0758, 0.131, 0.228, 1.08 |
| virtual work / equilibrium (quarter_chord_point) | 4.0e-17 / 1.7e-14 |
| virtual work / equilibrium (quarter_chord_line) | 1.3e-16 / 1.8e-14 |
| virtual work / equilibrium (panel_area) | 1.8e-17 / 1.6e-14 |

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
