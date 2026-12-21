# Generic aerodynamic geometry and DLM panel preprocessor (M9.3)

Tools: `tools/aerocase/`:

| Module | Role |
|---|---|
| `aerogeom.py` | Stations, segments, reference points |
| `aeromesh.py` | Conforming panel mesh |
| `meshquality.py` | Quality report and planar-DLM suitability |
| `coverage.py` | Structural–aerodynamic geometric diagnostics |
| `meshio.py` | Export format |
| `preview.py` | Offline HTML preview |
| `aeroprep.py` | Pipeline, capability ladder, CLI |

Schemas:
* `aeroelastic-case-1.2`;
* `aerocase-aero-geometry-1.0`;
* `aerocase-aero-mesh-1.0`.

Builder: `tools/m9_3/build_aero_meshes.py`. Preregistration: `docs/m9_3_preregistration.md`.

**Scope.** This is geometry and panel topology only. No VLM or DLM result, spline, load, control-surface aerodynamics or flutter result is produced or implied. The frozen solver (`src/agard_flutter/aero3d`) is used read-only, through its `AeroMesh` container, and is unchanged. No SR record is needed.

## 1. Audit of the existing aerodynamic geometry (summary)

The facts are in preregistration §1.

**Generic conventions (kept):**
* corner order 1 = inner LE, 2 = inner TE, 3 = outer TE, 4 = outer LE;
* panels left to right, with an upward normal;
* P1 / P3 on the ¼-chord line;
* ¼-chord sending point and ¾-chord collocation point at mid-span;
* normal and area from the diagonals;
* streamwise side edges;
* constant-percent-chord lines;
* uniform or full-cosine spacing.

**AGARD-specific items.** These live in tools only and stay in OI-52:
* root LE at the origin (edge augmentation);
* structural frame = aerodynamic frame;
* the 11 × 11 joint grid;
* `agard_mesh` itself, which reads the register planform.

**Genuine DLM restrictions:**
* subsonic;
* streamwise side edges;
* planar quadrilaterals;
* upward normals;
* y ≥ 0 with the image symmetry;
* verification only for single, planar, horizontal surfaces (M4).

The DLM kernel has nonplanar terms (dihedral γ), but they are **not verified**, so nonplanar support is not assumed.

**b_ref.** b_ref is a case input (AGARD: 0.279349 m, G29) and is never derived from a mesh. Half the FE root chord (0.278892 m) is not used.

## 2. Geometry model

### 2.1 Surfaces, stations and segments

A lifting surface is an assembly of connected quadrilateral **segments** between **stations**:

| Item | Content |
|---|---|
| Station | LE point, plus either a chord length (along the free stream) or a TE point; optional `chord_breaks` (band boundaries, e.g. hinge lines), as fractions or as reference points projected onto the chord |
| Segment | Two station ids, `n_span`, `span_spacing` (uniform / cosine) |
| Surface | Stations; segments forming **one open chain**; chordwise `bands` [{n, spacing}]; optional control surfaces; `role` (wing / horizontal_tail / vertical_tail / canard / other); `freestream_direction` (+x required by the DLM); `reference_surface` |

* **Chain order.** The chain is ordered from the end with the smaller aerodynamic y (root) to the tip. The declaration order of stations and segments, and the direction in which a segment is declared, are therefore irrelevant: the mesh is bitwise identical.
* **Several surfaces** (wing and tails) are represented, each with its own chain.
* **Representation is not support.** The capability ladder (§7) states what the solver supports.

### 2.2 Reference points (FEM-guided definition)

A reference point (LE, TE, chord break or hinge-axis point) is one of:

```json
{"coordinates": {"value": [x, y, z], "unit": "mm"}, "frame": "cad"}
{"node": 161, "source": "A0deck"}
{"node_group": [1, 4962, 6643, 11604, 13285], "source": "B0deck", "reduction": "centroid"}
{"node_set": "LE_ROOT", "source": "deck", "reduction": "centroid"}
```

* **Sources.** Sources are declared in `aerodynamics.geometry_sources`: CalculiX `.inp` or an M9.2 interface field. Each has a path, SHA-256, frame and length unit.
* **Transformation.** Coordinates are transformed from the source frame to the aerodynamic frame (proper frames only) and then to SI.
* **Points need not be nodes.** Coordinates and node selections can be mixed (A0 demo: tip TE as free coordinates).
* **Provenance.** Each resolved station records its provenance: method, node ids, reduction, and the spread of the selection (e.g. the B0 through-thickness extent).
* **Designed for a future GUI.** Selections are stored as ids and named sets rather than typed coordinates, so an interactive tool can write them directly: "pick nodes → node_group", "pick a node set → node_set". Every selection can carry a `label`. No GUI is implemented in M9.3.
* **Solid models.** The physical airfoil surfaces (upper and lower skins, z = ±t/2) are **not** the DLM reference surface. The DLM surface is the mean surface: `reference_surface.definition = "mean_surface"`, with points from through-thickness node groups reduced to their centroid. A single node of a solid model gives the warning `REFERENCE_ON_PHYSICAL_SURFACE`. Shell models use `shell_midsurface`.
* **Separation from coupling.** Node ids are geometry provenance only. Nothing here reads displacements or slopes, or builds a spline (M9.4).

### 2.3 Section diagnostics (no silent flattening)

The chord direction of a station given by LE and TE points is decomposed relative to the free stream.

| Condition | Result |
|---|---|
| Twist > 1e-9 rad | `TWISTED_SECTION` (unsupported); the twisted chord is kept and the mesh is warped |
| Yaw > 1e-9 rad | `NON_STREAMWISE_CHORD` (unsupported) |
| Angles ≤ 1e-9 rad (rounding, e.g. transformed CAD decks) | Chord rebuilt along the free stream with the projected length; the residual angle is logged in the station provenance (`regularised`) |
| TE upstream of LE | `INVERTED_SECTION` (fatal) |
| Chord ≤ 1e-9 L | `DEGENERATE_CHORD` (fatal) |
| Segment dihedral > 1e-9 rad | `NONPLANAR_SURFACE` (unsupported, represented) |
| Δy ≤ 0 along the chain | `SPANWISE_FOLD` or `UNSUPPORTED_ORIENTATION` (fatal) |
| Coincident stations | `DEGENERATE_SEGMENT` (fatal) |
| Branched or disconnected chains | `BRANCHED_SEGMENTS` / `DISCONNECTED_SEGMENTS` (fatal) |
| Duplicate ids | `DUPLICATE_ID` (fatal) |
| Unknown node, empty selection, unknown set, unknown source, source checksum | `NODE_UNKNOWN`, `EMPTY_NODE_GROUP`, `NODE_SET_UNKNOWN`, `SOURCE_UNKNOWN`, `SOURCE_CHECKSUM` (fatal) |

## 3. Panel mesh

* **Node grid.** Each surface is a structured (n_span + 1) × (n_chord + 1) node grid. Station rows are computed once and shared by the adjacent segments, so the topology is conforming and the shared corners are **bitwise** identical.
* **Ordering:**
  * surfaces in declaration order;
  * per surface, span (root → tip) outer and chord (LE → TE) inner, as in `trapezoidal_wing`;
  * panel index j·n_chord + i.
* **Node position** at segment fraction s (preregistration §6.1):
  * x = le(s) + f·c(s) when the node's chord fraction f is the same at both stations; this is the `trapezoidal_wing` arithmetic, so the AGARD mesh is reproduced bitwise;
  * otherwise x = le(s) + (1−s)·f_a·c_a + s·f_b·c_b, a straight line between the station points.
* **Derived quantities.** P1, P3, point_l, point_j, normal, area, chord, span_width and local axes come from the frozen `AeroMesh` (`PanelMesh.to_aeromesh()`).
* **Adjacency** is [upstream, downstream, inboard, outboard], with −1 at a boundary.
* **Membership.** Each panel records its surface, segment, strip, row and region (−1 = fixed, otherwise the control-surface index).
* **Stable panel keys** have the form `"<surface>/<segment>/j<strip in segment>/i<row>"`. They identify panels independently of global indices.

## 4. Control-surface topology (geometry level only)

* **Hinge lines.** Chordwise **bands** align hinge lines with mesh lines. A control surface names:
  * its parent surface;
  * two chain stations (spanwise extent);
  * the band boundary used as the hinge (`hinge_break`);
  * a type (flap / aileron / elevator / rudder / tab / other);
  * optionally a declared `hinge_axis` (two reference points), which is checked against the mesh.
* **Movable set.** The movable panel set is the panels aft of the hinge row within the extent. It is reported as stable panel keys.
* **Positive rotation.** Right-hand rule about the hinge axis directed inboard → outboard, i.e. trailing edge down for a left-to-right surface (test H6).
* **Checks:**
  * `HINGE_OFF_CHORD` (a break point is not on the chord);
  * `HINGE_MISMATCH` (declared axis vs mesh, > 1e-6 L);
  * `HINGE_NOT_STRAIGHT` (a multi-segment control surface whose breaks are not collinear, > 1e-9 L);
  * `HINGE_EDGE_MISMATCH`;
  * `CONTROL_OVERLAP`;
  * `CONTROL_EXTENT_INVALID`;
  * `HINGE_BREAK_INVALID`;
  * `BREAKS_INVALID`.

**Three capability levels, kept separate.** They are reported per case in `control_surface_capability`:

| Level | Status |
|---|---|
| 1. Geometry and panel topology | **Implemented and tested** (M9.3) |
| 2. Verified unsteady aerodynamics of the assembled surfaces | **Unavailable** (multi-surface DLM, flap gaps, deflected surfaces not verified) |
| 3. Verified control-surface dynamics and aeroelastic coupling | **Unavailable** |

## 5. Quality report

`meshquality.check` acts on the corner array and adjacency, so it also catches defects in files built elsewhere. Thresholds are dimensionless, relative to L (surface bounding-box diagonal) or d_p (panel diagonal), and were preregistered.

* **Fatal (mesh invalid):**
  * non-finite coordinates;
  * zero area (≤ 1e-12 L²);
  * inverted panel (n_z ≤ 0 or chord ≤ 0);
  * degenerate corners (edge < 1e-9 L);
  * folded or bow-tie panel;
  * shared-edge gap (> 1e-12 L);
  * invalid adjacency;
  * normal flip (> 90°);
  * topology (V − E + F ≠ 1, non-manifold edges);
  * duplicate ids;
  * surface overlap;
  * control-surface errors (§4).
* **Warnings:**
  * warped panel (> 1e-9 d_p; also makes the planar DLM unsupported);
  * normal crease (> 30°);
  * aspect ratio (> 4);
  * skew (> 60°);
  * coarse discretisation (n_chord < 4; segment n_span < 2; Δx > 0.08 · 2π b_ref / k_max).
* **Convergence.** A valid mesh is reported with `convergence: not_assessed`. It is never labelled converged.
* **Planar-DLM suitability** (`dlm_planar_suitability`) is separate from validity. It requires:
  * a single surface;
  * no unsupported geometry diagnostic;
  * a horizontal planar surface;
  * y ≥ 0 with symmetry;
  * `AeroMesh.check()` passing.

## 6. Structural–aerodynamic geometric diagnostics (`coverage.py`)

The input is the interface points (M9.2 field), transformed into the aerodynamic frame.

**Per point:**
* closest panel;
* normal distance;
* in-plane outside distance;
* surface parameters (u = x, v = spanwise arc length).

**Per surface:**
* root / tip / LE / TE edge coverage (max distance to the nearest point / mean chord);
* fraction of collocation points outside the convex hull of the points (future spline extrapolation regions);
* frame alignment (best-fit plane vs surface normal);
* out-of-plane spread.

**Verdict:**

| Verdict | Condition |
|---|---|
| `incompatible` | Any point off the surface or planform by more than 1e-5 L, or fewer than 3 non-collinear points |
| `compatible_with_warnings` | Extrapolation regions, edge gaps > 0.1 mean chord, or surfaces without points |
| `compatible` | Otherwise |

Nothing is projected, no slope is inferred, and no spline or load is built.

## 7. Capability ladder (`aeroprep.run`)

| Level | Name | Statuses |
|---|---|---|
| 1 | case_valid | pass / fail (validator, or geometry schema) |
| 2 | structural_dataset_valid | pass (M9.2 readiness ≥ structurally_validated) / fail / not_applicable (geometry specification) |
| 3 | aero_geometry_valid | pass / fail (fatal definition diagnostics) |
| 4 | mesh_generated_quality_checked | pass / fail (fatal quality findings; warnings listed) |
| 5 | suitable_for_current_planar_dlm | verified (bitwise equal to `agard_mesh(32, 64)`) / available_unverified / unsupported |
| 6 | structurally_aerodynamically_compatible | pass / pass_with_warnings / fail / not_applicable |
| 7 | flutter_executable | **unavailable** for every generic case (OI-52) |

**Multi-surface meshes** reach at most level 4: `MULTIPLE_SURFACES` is unsupported at level 5. A mesh alone never demonstrates multi-surface DLM capability.

## 8. Formats

| File | Content |
|---|---|
| Geometry specification `aerocase-aero-geometry/1.0` | id, kind (benchmark / synthetic / project / negative_example), provenance (references, notes, parameter classes), frames, `aerodynamics` (frame, reference, symmetry, k values, geometry sources, surfaces), optional `structure_points` (diagnostics only) and `expected` codes (negative examples) |
| Case `aeroelastic-case/1.2` | 1.1 plus `kind: segmented` surfaces and `aerodynamics.geometry_sources`. 1.0/1.1 files are unchanged; `planar_trapezoid` is meshed as an equivalent two-station segmented surface |
| Mesh export `aerocase-aero-mesh/1` (`<id>.aeromesh.npz`) | Deterministic NPZ (see `meshio.py` docstring for the arrays). The 0-d `meta_json` holds:<br>• source (path, sha256, schema version);<br>• aerodynamic frame and its global pose;<br>• units and conventions;<br>• reference (b_ref, k_max, symmetry);<br>• surfaces (stations with provenance, segments, bands, control surfaces);<br>• segment and control keys;<br>• geometry diagnostics, quality, DLM suitability, coverage, capability ladder;<br>• a SHA-256 per array (verified on read) |
| Human-readable summary | `<id>.summary.md` |
| Preview | `<id>.preview.html`: static SVG, no scripts or external resources, separate from the Results Explorer. Shows segments, fixed and movable regions, hinge lines, LE/TE, root/tip and station chords, station reference points, structural points (off-surface points marked), invalid panels, and a front view with normals |

## 9. M9.3 cases and outputs (`data/processed/aero_mesh/`)

| Case | Content | Ladder (levels 3–7) |
|---|---|---|
| `agard445_6_R` (M9.1 R case) | AGARD 32 × 64, `planar_trapezoid` | pass, pass, **verified**, pass, unavailable |
| `agard445_6_A0_fem_guided` | Stations from S8R node ids (one free-coordinate point), 16 × 32 | pass, pass, available_unverified, pass, unavailable |
| `agard445_6_B0_fem_guided` | Mean surface from C3D20R through-thickness node groups, 2 segments | pass, pass, available_unverified, pass, unavailable |
| `goland_rectangular_wing` (Case A) | 20 ft × 6 ft, in feet, 10 × 20, geometry only (ASM, OI-53) | pass, pass, available_unverified, n/a, unavailable |
| `synthetic_plate_segmented` (Case B) | M9.2 plate, stations from node ids of the rotated mm CAD deck | pass, pass, available_unverified, pass_with_warnings, unavailable |
| `synthetic_wing3_flap_aileron` (Case C) | 3 segments with different sweep and taper, flap, aileron, horizontal tail with elevator | pass, pass, unsupported (multi-surface), n/a, unavailable |
| `cases/aero_geometry/negative/` (12) | Degenerate, inverted, fold, twisted, dihedral, overlap, hinge not straight, hinge mismatch, control overlap, duplicate ids, disconnected, vertical | Expected codes reported (`m9_3_negative_examples.json`) |

**AGARD regression** (`m9_3_agard_regression.json`):
* the R case gives `agard_mesh(32, 64)` **bitwise**, including every derived quantity and the `check()` report;
* the FEM-guided A0 and B0 stations agree with the planform register to 8e-7 m (deck coordinate precision).

**Usage:**
```
python tools/aerocase/aeroprep.py build cases/aero_geometry/synthetic_wing3_flap_aileron.geometry.json --out <dir>
python tools/m9_3/build_aero_meshes.py --check
```
