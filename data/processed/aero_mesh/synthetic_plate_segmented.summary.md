# Aerodynamic mesh summary: synthetic_swept_plate_m9_3_segmented

Geometry and panel topology only (M9.3). No aerodynamic, control-surface or coupling result is implied.

* Source: `cases/synthetic_plate/synthetic_plate_segmented.case.json` (aeroelastic-case/1.2), sha256 `60e799a05209cfcd…`
* Aerodynamic frame: `aero`; units m, m²
* Panels: 128; nodes: 153; surfaces: 1
* b_ref (case input): 0.1625 m; k_max: 1.5; symmetry: symmetric
* Bitwise equal to `agard_mesh(32, 64)`: False

## Surfaces

### plate (wing, segmented; reference surface: shell_midsurface)

n_chord = 8 in bands [(8, 'uniform')]; n_span = 16

| station | LE x, y, z [m] | chord [m] | breaks | LE from |
|---|---|---|---|---|
| root | 0, -1.110223e-16, 0 | 0.4 | – | node |
| tip | 0.2, 0.9, 1.110223e-16 | 0.25 | – | node |

| segment | stations | n_span | spacing |
|---|---|---|---|
| s1 | root → tip | 16 | uniform |


## Quality

* Valid: True (0 fatal, 0 warnings)
* Convergence: not_assessed (requires an aerodynamic refinement study; geometry only)
* Max shared-edge gap: 0.00e+00 L

* plate: area 0.2925 m², aspect max 1.767, skew max 12.53 deg, warp max 2.12e-32, V−E+F = 1

## Geometry diagnostics

* none

## Planar-DLM suitability

* Suitable: True

## Structural–aerodynamic geometric diagnostics

* Verdict: **compatible_with_warnings** (77 points)
* plate: max normal distance 1.33e-16 m, max outside planform 2.22e-16 m, collocation outside hull 0, edge coverage {'root': 0.10256410256410256, 'tip': 0.06410256410256457, 'leading_edge': 0.14183914549681348, 'trailing_edge': 0.13867504905630715}
* surface 'plate': root coverage gap 0.103 mean chords (> 0.1)
* surface 'plate': leading_edge coverage gap 0.142 mean chords (> 0.1)
* surface 'plate': trailing_edge coverage gap 0.139 mean chords (> 0.1)

## Capability ladder

| level | name | status | reasons |
|---|---|---|---|
| 1 | case_valid | pass |  |
| 2 | structural_dataset_valid | pass | M9.2 readiness: coupling_ready |
| 3 | aero_geometry_valid | pass |  |
| 4 | mesh_generated_quality_checked | pass | convergence: not_assessed (requires an aerodynamic refinement study; geometry only) |
| 5 | suitable_for_current_planar_dlm | available_unverified | single planar horizontal surface accepted by AeroMesh.check(); no DLM verification for this geometry |
| 6 | structurally_aerodynamically_compatible | pass_with_warnings | surface 'plate': root coverage gap 0.103 mean chords (> 0.1); surface 'plate': leading_edge coverage gap 0.142 mean chords (> 0.1); surface 'plate': trailing_edge coverage gap 0.139 mean chords (> 0.1) |
| 7 | flutter_executable | unavailable | no case-driven GAF / flutter execution path for generic cases (OI-52; planned M9.4-M9.5) |
