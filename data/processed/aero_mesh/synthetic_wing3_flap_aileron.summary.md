# Aerodynamic mesh summary: synthetic_wing3_flap_aileron

Geometry and panel topology only (M9.3). No aerodynamic, control-surface or coupling result is implied.

* Source: `cases/aero_geometry/synthetic_wing3_flap_aileron.geometry.json` (aerocase-aero-geometry/1.0), sha256 `bb3d9396355b7976…`
* Aerodynamic frame: `wing`; units m, m²
* Panels: 158; nodes: 195; surfaces: 2
* b_ref (case input): 0.7 m; k_max: 1.0; symmetry: symmetric
* Bitwise equal to `agard_mesh(32, 64)`: False

## Surfaces

### wing (wing, segmented; reference surface: planform)

n_chord = 8 in bands [(6, 'uniform'), (2, 'uniform')]; n_span = 16

| station | LE x, y, z [m] | chord [m] | breaks | LE from |
|---|---|---|---|---|
| root | 0, 0, 0 | 2 | 0.72 | coordinates |
| kink1 | 0.3, 1.5, 0 | 1.6 | 0.72 | coordinates |
| kink2 | 0.8, 3.5, 0 | 1.2 | 0.75 | coordinates |
| tip | 1.6, 5.5, 0 | 0.6 | 0.75 | coordinates |

| segment | stations | n_span | spacing |
|---|---|---|---|
| inboard | root → kink1 | 4 | uniform |
| mid | kink1 → kink2 | 6 | uniform |
| outboard | kink2 → tip | 6 | cosine |

* Control surface **flap** (flap): stations root → kink1, hinge break 0, 8 panels; hinge straightness 1.87e-17 L
* Control surface **aileron** (aileron): stations kink2 → tip, hinge break 0, 12 panels; hinge straightness 6.76e-17 L

### htail (horizontal_tail, segmented; reference surface: planform)

n_chord = 6 in bands [(4, 'uniform'), (2, 'uniform')]; n_span = 5

| station | LE x, y, z [m] | chord [m] | breaks | LE from |
|---|---|---|---|---|
| root | 6, 0, 0.5 | 1.2 | 0.7 | coordinates |
| tip | 6.6, 2, 0.5 | 0.6 | 0.7 | coordinates |

| segment | stations | n_span | spacing |
|---|---|---|---|
| s1 | root → tip | 5 | uniform |

* Control surface **elevator** (elevator): stations root → tip, hinge break 0, 10 panels; hinge straightness 2.29e-16 L

## Quality

* Valid: True (0 fatal, 1 warnings)
* Convergence: not_assessed (requires an aerodynamic refinement study; geometry only)
* Max shared-edge gap: 0.00e+00 L

* [warning] ASPECT_RATIO: panel aspect ratio max(AR, 1/AR) > 4 (26)
* wing: area 7.3 m², aspect max 4.848, skew max 21.8 deg, warp max 0.00e+00, V−E+F = 1
* htail: area 1.8 m², aspect max 4.04, skew max 16.7 deg, warp max 0.00e+00, V−E+F = 1

## Geometry diagnostics

* [unsupported] MULTIPLE_SURFACES: 2 lifting surfaces: geometry and topology are represented; multi-surface DLM (interference, wake interaction) is not verified

## Planar-DLM suitability

* Suitable: False
* MULTIPLE_SURFACES: 2 lifting surfaces: geometry and topology are represented; multi-surface DLM (interference, wake interaction) is not verified

## Control-surface capability (three separate levels)

* geometry_and_panel_topology: implemented (M9.3; geometry tests H1-H7)
* unsteady_aerodynamics_of_assembled_surfaces: unavailable: multi-surface DLM, flap gaps and deflected control surfaces are not verified
* control_surface_dynamics_and_coupling: unavailable: no hinge modes, actuator models or coupling

## Capability ladder

| level | name | status | reasons |
|---|---|---|---|
| 1 | case_valid | pass |  |
| 2 | structural_dataset_valid | not_applicable | geometry specification: no structural modal dataset (structure points, if any, are used for geometric diagnostics only) |
| 3 | aero_geometry_valid | pass |  |
| 4 | mesh_generated_quality_checked | pass | warning ASPECT_RATIO; convergence: not_assessed (requires an aerodynamic refinement study; geometry only) |
| 5 | suitable_for_current_planar_dlm | unsupported | MULTIPLE_SURFACES: 2 lifting surfaces: geometry and topology are represented; multi-surface DLM (interference, wake interaction) is not verified |
| 6 | structurally_aerodynamically_compatible | not_applicable | no structural points |
| 7 | flutter_executable | unavailable | no case-driven GAF / flutter execution path for generic cases (OI-52; planned M9.4-M9.5) |
