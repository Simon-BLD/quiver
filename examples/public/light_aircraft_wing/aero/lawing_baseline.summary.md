# Aerodynamic mesh summary: lawing_baseline

Geometry and panel topology only (M9.3). No aerodynamic, control-surface or coupling result is implied.

* Source: `examples/public/light_aircraft_wing/aero/lawing_baseline.geometry.json` (aerocase-aero-geometry/1.0), sha256 `28fa4764c4a59622…`
* Aerodynamic frame: `wing`; units m, m²
* Panels: 128; nodes: 153; surfaces: 1
* b_ref (case input): 0.65 m; k_max: None; symmetry: none
* Bitwise equal to `agard_mesh(32, 64)`: False

## Surfaces

### wing (wing, segmented; reference surface: planform)

n_chord = 8 in bands [(8, 'uniform')]; n_span = 16

| station | LE x, y, z [m] | chord [m] | breaks | LE from |
|---|---|---|---|---|
| root | 0, 0, 0 | 1.6 | – | coordinates |
| tip | 0.24, 4.5, 0 | 1 | – | coordinates |

| segment | stations | n_span | spacing |
|---|---|---|---|
| s1 | root → tip | 16 | uniform |


## Quality

* Valid: True (0 fatal, 0 warnings)
* Convergence: not_assessed (requires an aerodynamic refinement study; geometry only)
* Max shared-edge gap: 0.00e+00 L

* wing: area 5.85 m², aspect max 2.209, skew max 4.574 deg, warp max 0.00e+00, V−E+F = 1

## Geometry diagnostics

* none

## Planar-DLM suitability

* Suitable: True

## Capability ladder

| level | name | status | reasons |
|---|---|---|---|
| 1 | case_valid | pass |  |
| 2 | structural_dataset_valid | not_applicable | geometry specification: no structural modal dataset (structure points, if any, are used for geometric diagnostics only) |
| 3 | aero_geometry_valid | pass |  |
| 4 | mesh_generated_quality_checked | pass | convergence: not_assessed (requires an aerodynamic refinement study; geometry only) |
| 5 | suitable_for_current_planar_dlm | available_unverified | single planar horizontal surface accepted by AeroMesh.check(); no DLM verification for this geometry |
| 6 | structurally_aerodynamically_compatible | not_applicable | no structural points |
| 7 | flutter_executable | unavailable | no case-driven GAF / flutter execution path for generic cases (OI-52; planned M9.4-M9.5) |
