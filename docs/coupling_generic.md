# Generic structural–aerodynamic coupling (M9.4)

> **Public repository:** the change proposals, preregistrations, verification reports, build scripts and AGARD 445.6
> data named in this document belong to the development history and are not distributed (see `docs/README.md`).

**Scope.** This document covers how M9.4 couples an M9.2 interface field (structural mode shapes at interface points, in the interface's own frame) to an M9.3 panel mesh (aerodynamic frame). The result is a set of operators for the frozen GAF.

**Change control.** CP-005 (`docs/change_proposals/CP-005_generic_coupling.md`); no `src/` change. Acceptance criteria are in `docs/m9_4_preregistration.md`. Evidence is in `verification_logs/M9_4_verification_report.md`.

**Code.**
* `tools/aerocase/coupling_geom.py`: frames, planform, coverage, rejections;
* `spline.py`: IPS and IPS-R;
* `load_transfer.py`;
* `coupling.py`: orchestration, quality, ladder;
* `couplingio.py`: file format.

**Builders:** `tools/m9_4/`.

## 1. Chain and conventions

```
interface field (M9.2, frame i) ──explicit transform p_a = R p_i + t──▶ aero frame
        │                                                                │
        ▼                                                                ▼
 u = w  or  [w; ∂w/∂x; ∂w/∂y]  ──one spline──▶  H_j, H_xj (¾-chord), H_l (¼-chord load points)
                                                          │
             W = −(H_xj + i k/b_ref H_j) Φ   (formulation Eq. 3.2)     F_s = H_lᵀ F_l   (virtual work)
                                                          │
                       frozen gaf_at:  Q_hh = (H_l Φ)ᵀ diag(A n_z) ΔC_p   [m];  f = q∞ Q ξ [N]
```

| Item | Convention |
|---|---|
| Aerodynamic frame | x streamwise aft, y spanwise, z up = the normal of the planar surface. |
| Time and frequency | e^{+iωt}; k = ω b_ref/V. b_ref is a case input; the coupling never derives it. |
| Slopes | θx = +∂w/∂y, θy = −∂w/∂x. Interface-field slopes keep their recorded method: `rotation_vector` only where rotations were supplied, `mesh_surface_gradient` for shells and solid faces. Slopes are never invented. |
| Units | Points in m; H_j and H_l in m/m; H_xj and H_yj in 1/m; Φ is w in m and slopes in 1/m per metre of modal coordinate. The format declares metres and has no unit field: the inputs must be SI (M9.2/M9.3 guarantee this). Invariance I3 scales the coordinates only and keeps w in m (unit-modal-mass normalisation), so H_xj scales by 0.0254. |
| Normalisation | The operators do not depend on it. Φ carries the interface-field normalisation, which is recorded. The GAF-ready level requires a production-eligible (unit-modal-mass) normalisation. Under ξ → Sξ, Q → SQS; a permutation P gives Q → PᵀQP. |
| Frame transform | R must be proper (det = +1, \|RᵀR − I\| ≤ 1e-12) and satisfy R e_z = s e_z with s = ±1. Then w_a = s w_i and ∇_a w = s R₂ ∇_i w. A reflection is rejected, never treated as a rotation. |

## 2. Geometry and coverage

* **Planform outline.** The leading- and trailing-edge polylines and the root and tip spans come from the node rows of the panel mesh. A cranked (multisegment) planform is therefore represented exactly, with any root position, sweep and taper. Panels and interface points need not coincide.
* **Mesh topology.** Node rows must run root → tip and the chordwise node index LE → TE (x_te > x_le in every row); otherwise `NONPLANAR`.
* **Mode selection.** `modes` lists interface-field mode ids; unknown, duplicate or empty lists are rejected `SPEC`.
* **Geometric diagnostics.** The M9.3 diagnostics (`coverage.diagnostics`) reject points off the surface.
* **Spline coverage** (h_med = median nearest-neighbour spacing of the interface points):
  * extrapolation (¾- and ¼-chord points outside the convex hull of the interface points): rejected above 0.5 h_med, warned above 1e-9 L;
  * gaps (distance to the nearest interface point): rejected above 4 h_med, warned above 2 h_med.
* **Gap-metric limitation.** The gap is measured relative to the set's own spacing. A *uniformly* sparse set (e.g. only a boundary ring) is therefore warned, not rejected (negative example `boundary_ring_only_warns`). Sparse sets must be judged with the quality report and with GAF convergence, never with the spline residual.

## 3. IPS and IPS-R

* **Kernel.** The kernel is the frozen `InfinitePlateSpline` (Harder–Desmarais r² ln r², analytic slopes, centred and scaled coordinates), unchanged.
* **`ips`.** The spline passes through the interface points and acts on w.
* **`ips_r`.** The spline adds virtual points just outside the free edges, carrying first-order Taylor values, and acts on [w; ∂w/∂x; ∂w/∂y]:
  * LE: (x − d, y), value w − d ∂w/∂x;
  * TE: (x + d, y), value w + d ∂w/∂x;
  * tip: (x, y + e), value w + e ∂w/∂y;
  * root: (x, y − e), value w − e ∂w/∂y;
  * d = `offset_chord_frac`·c(y); e = `offset_span_frac`·b_s.
* **Edge classification** uses the mesh outline: |f| ≤ τ_f (LE), |f − 1| ≤ τ_f (TE), |y − y_tip| ≤ τ_y b_s (tip), and likewise for the root.
* **Configuration.** Every key is required (`AUGMENTATION_CONFIG_MISSING` otherwise). Constrained points are augmented only if `augment_constrained` is set. The **M5-equivalent** AGARD configuration is:
  * le, te, tip on; root off;
  * offsets 0.025 / 0.025;
  * constrained points skipped;
  * τ_f = 1e-4, τ_y = 1e-9.

  It reproduces the frozen `ips_rot` operators to 8e-18 (relative).
* **Rejections:**
  * `NO_SLOPES`: missing slopes, or non-finite slopes at any interface point (every slope enters φ_s);
  * `EDGE_AMBIGUOUS`: a free point outside the planform, or a point that is both LE and TE;
  * `NO_EDGE_POINTS`;
  * `VIRTUAL_POINT_COLLISION`: closer than 0.5 × offset to another point;
  * `VIRTUAL_POINT_INSIDE`;
  * `ILL_CONDITIONED`: κ > 1e12; a warning above 1e8.
* **AGARD IPS-R conditioning** (offset sweep, R2):

| Offset fraction | κ |
|---|---|
| 0.05 | 6.2e4 |
| 0.025 | 1.5e5 |
| 0.01 | 6.4e5 |
| 0.005 | 2.1e6 |

  The interior operator changes by 3–5% over that range.

## 4. Load transfer

* **The two points are different.** The DLM applies the panel force F_p = q A_p Δc_p n on the ¼-chord doublet line (resultant at its midpoint, `point_l`). The downwash is imposed at the ¾-chord point `point_j`.
* **Transfer rule.** Loads are returned with the displacement map **at the load points**: F_s = H(P_load)ᵀ f_load. Then δu_sᵀF_s = (H δu_s)ᵀ f holds for every δu_s. The transpose of the ¾-chord map (H_jᵀ) is never used: it misplaces each force by c/2 (negative control L3; 16% change of Q_hh on AGARD 16 × 32).

| Load model | Points | Use |
|---|---|---|
| `quarter_chord_point` | point_l, weight A n_z | **baseline (= M5, consistent with the DLM)** |
| `quarter_chord_line` | 3 Gauss points on P1–P3 | diagnostic (spanwise distribution; Q_hh modes 1–4 within 0.17% on AGARD 16 × 32, M 0.499, k 0.15) |
| `panel_area` | 2 × 2 Gauss over the panel, uniform Δc_p | diagnostic only: resultant at the centroid, inconsistent with the DLM idealisation (8% on AGARD) |

* **Equilibrium.** F_z, M_x = Σ(y − y0)F and M_y = −Σ(x − x0)F from the structural forces (work on the rigid generalised vectors) equal those of the aerodynamic loads at their own points, to round-off. This holds for every model and reference point.
* **Known pressure fields** (`pressure_field_forces`) are integrated with 3 × 3 Gauss points per panel. This is exact for the force and first moments of quadratic fields.

## 5. Quality report and capability

Each `<id>.quality.md` (and the `quality` block of the file metadata) reports:
* the point count and distribution;
* coverage, extrapolation and gaps;
* the M9.3 geometric verdict;
* κ;
* rigid-body reproduction;
* the interpolation residual and the leave-one-out residual (Rippa);
* the out-of-plane fraction per mode (modes with |w|/|u| < 1e-2 are warned as in-plane);
* slope reconstruction against the interface slopes (per component, M5 definition, and full gradient);
* virtual-work and equilibrium errors for every load model;
* the normalisation and frame records;
* warnings;
* the disclaimer: *a spline residual is not evidence of flutter convergence*.

**Ladder.** Levels 1–6 are copied verbatim from the aero-mesh file (M9.3). The coupling adds:

| Level | Name | Granted when |
|---|---|---|
| 7 | `structurally_aerodynamically_coupled_ready_for_gaf` | every check passes, the normalisation is production-eligible and the DLM level is `verified` / `available_unverified` (the latter is stated). Status `pass`, or `pass_with_warnings` if there are warnings. |
| 8 | `flutter_executable` | never: always `unavailable` in M9.4 (M9.5). |

## 6. File format `aerocase-coupling/1` and M9.5 consumption

**Container.** An NPZ (ZIP_STORED, fixed timestamps, deterministic bytes) holding the JSON metadata `meta_json` and a SHA-256 per array. Metadata schema: `schemas/aerocase-coupling-1.0.schema.json`.

**Arrays:**

| Array | Shape | Content |
|---|---|---|
| `spline_points` | (n_sp, 2) | real then virtual points |
| `data_map` | (n_sp, n_dof) | R |
| `coef` | (n_sp + 3, n_sp) | IPS coefficients |
| `center`, `scale_L` | (2,), () | IPS coordinate normalisation |
| `point_j`, `point_l` | (n_p, 3) | evaluation points |
| `phi_s` | (n_dof, m) | structural vectors of the modes |
| `mode_id`, `freq_hz` | (m,) | |
| `interface_point_id`, `constrained`, `virtual_source` | | |

The evaluated operators (5.9 MB each at 32 × 64) are **not** stored. Their SHA-256 is.

**Consumption** (the AGARD file named below is not distributed in the public repository; the distributed equivalent is
`data/processed/coupling/synthetic_plate_segmented_ips.coupling.npz` with its mesh
`data/processed/aero_mesh/synthetic_plate_segmented.aeromesh.npz`):
```python
from aerocase import couplingio
ops, phi_s, meta = couplingio.load_operators("data/processed/coupling/agard445_6_R_ips_r.coupling.npz")
# verifies: array checksums, coefficients vs points, evaluation points vs the aero mesh (SHA-256), operator digests,
# and phi_s / R / spline points re-derived exactly from the interface field (SHA-256)
from agard_flutter.coupling.gaf import gaf_at                      # frozen GAF, unchanged
Q = gaf_at(mesh, ops, phi_s, M, k, b_ref, "quartic", "symmetric")   # mesh = the aero mesh named in meta["inputs"]
```

M9.5 must:
* take b_ref from the case (`meta["inputs"]["aero_mesh"]["reference"]`);
* refuse files whose `ready_for_gaf` is false;
* keep `flutter_executable` unavailable until its own verification passes.

## 7. Supported and unsupported geometries

| Geometry / data | Status |
|---|---|
| One planar surface, any root position, sweep, taper; several planar segments (kinks) | **supported** (analytic tests D1–D2, I6; AGARD regression) |
| Interface points not coincident with panels; irregular distributions | **supported** (jittered points in all analytic tests) |
| Interface frame ≠ aero frame (translation; rotation about z; 180° about x) | **supported** with an explicit transform (I1–I2) |
| Units other than m in the interface | handled by M9.2 (SI in the field); scale invariance tested (I3) |
| No clamped root / free root edge | **supported** (`edges.root`, analytic tests without constraints) |
| Solid-derived slopes (C3D20R faces) | **supported** as recorded by M9.2. The B0 root-joint deviation A9 is carried; constrained joints are not augmented. |
| Several lifting surfaces, control surfaces | **rejected** (`MULTI_SURFACE`, `CONTROL_SURFACE`; OI-54) |
| Dihedral or nonplanar panels; interface plane not parallel to the aero plane | **rejected** (`NONPLANAR`, `SURFACE_NORMAL_NOT_ALIGNED`) |
| Interface points off the aerodynamic plane | **rejected** (`INTERFACE_NOT_COPLANAR`), unless a projection tolerance `normal_offset_m` is declared, recorded and warned |
| In-plane (u, v) aerodynamic coupling | not modelled (planar DLM); in-plane modes are warned |
| 11 × 11 grid spline | AGARD only (frozen M5 variant; not generalised) |
