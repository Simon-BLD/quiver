# Example: generic light-aircraft cantilever wing (synthetic)

**What this is.** An original, fully synthetic example of the Quiver project. A tapered cantilever wing panel with
the size of a two-seat light aircraft's wing. It runs Quiver's whole modal flutter chain:

1. a structural beam model;
2. normal modes;
3. modal import;
4. a doublet-lattice mesh;
5. a spline coupling;
6. aerodynamic matrices (DLM);
7. a p–k flutter sweep with an explicit outcome.

**What this is not.** It is not a model of any existing aircraft, and no experimental data exist for it. The flutter
speed below is a numerical prediction of the stated model. It is **not validated** and it is no design or safety
statement for any aircraft.

The physical inputs are in [`params.json`](params.json), with their unit and class (the numerical discretisation
choices, such as the reduced-frequency table and the interface points, are constants of `generate.py`, named in its
docstring):
* **ASM**: engineering assumption of this example;
* **REF**: published standard value (ISA sea level);
* **DER**: derived.

The parameters were fixed before the first aeroelastic computation and were not changed afterwards. The retained
modes, the reduced-frequency table and the velocity range follow written rules (`choice_rules`), applied to the
structural frequencies only.

## Model

| Item | Value |
|---|---|
| Semispan, root / tip chord | 4.5 m, 1.6 m / 1.0 m (linear taper; elastic axis 40 % chord, straight and unswept) |
| Section centre of gravity | 45 % chord (5 % of the chord aft of the elastic axis) |
| Mass per length (root) | 14 kg/m, scaling with (c/c_root)²; the panel mass is 42.3 kg |
| Radius of gyration about the centre of gravity | 0.25 c |
| EI, GJ (root) | 4.0 × 10⁵ N·m², 3.0 × 10⁵ N·m², both scaling with (c/c_root)⁴ |
| Structure | Euler–Bernoulli bending and Saint-Venant torsion beam on the elastic axis (details below the table) |
| Not modelled | chordwise and in-plane flexibility, shear deformation, warping restraint, fuel, control surfaces, stores |
| Air | ISA sea level (ρ = 1.225 kg/m³, a = 340.29 m/s); DLM at fixed Mach 0.3 |
| Aerodynamics | planar quartic DLM, symmetric half model, b_ref = 0.65 m (half the mean geometric chord); meshes 8 × 16 (baseline) and 16 × 32 (r2) chordwise × spanwise boxes |
| Coupling | plain infinite-plate spline on six chordwise points per beam station; loads by the transpose of the displacement spline |
| Damping | structural g = 0 |

The beam model in detail:
* inertial bending–torsion coupling through the offset of the centre of gravity;
* 40 finite elements (cubic Hermite bending, linear twist) with consistent mass;
* a clamped root;
* modes normalised to unit modal mass (Φᵀ M Φ = I kg).

## Reproduce

From the repository root, with the environment of the main README:

```
python examples/public/light_aircraft_wing/generate.py --check
python tools/aerocase/run_flutter.py plan examples/public/light_aircraft_wing/runs/lawing_baseline.run.json
python tools/aerocase/run_flutter.py run  examples/public/light_aircraft_wing/runs/lawing_baseline.run.json --authorize-dlm
python tools/aerocase/run_flutter.py run  examples/public/light_aircraft_wing/runs/lawing_r2.run.json --authorize-dlm
python examples/public/light_aircraft_wing/check_results.py
```

The commands do the following:
* `generate.py --check` recomputes the model, the modes and every input file in a temporary folder. It compares them
  with the stored files. `generate.py` without `--check` rewrites the stored files.
* The two `run` commands compute the aerodynamic matrices and write the results to
  `work/examples/light_aircraft_wing/` (Git-ignored). Each result is a `.flutter.npz` file with a `.summary.md`.
* `check_results.py` compares the results with [`expected_results.json`](expected_results.json).

On the development computer (Windows 11, Python 3.13), a run took:
* baseline: 15 s, including 8 s for the DLM;
* r2: 2 min 20 s.

No CalculiX installation is needed.

## Structural verification (no aerodynamics)

These checks are recorded in [`structural_results.json`](structural_results.json).

| Check | Result |
|---|---|
| S1: uniform variant (no taper, no CG offset) against the exact cantilever frequencies, 40 elements | bending modes 1–3 error +6.0 × 10⁻⁹, +1.3 × 10⁻⁷, +1.0 × 10⁻⁶; torsion modes 1–3 error +6.4 × 10⁻⁵, +5.8 × 10⁻⁴, +1.6 × 10⁻³. Each error is between 0.33 and 0.67 of its limit (pass). |
| S2: mesh convergence of the tapered, coupled model (40 vs 160 elements, modes 1–4) | max 4.0 × 10⁻⁴ (limit 10⁻³), pass |
| S3: modal orthonormality | ‖ΦᵀMΦ − I‖_max = 1.5 × 10⁻¹⁵; off-diagonal ΦᵀKΦ / max diagonal = 6.9 × 10⁻¹²; limit 10⁻¹⁰, pass. Also reported, without a limit (added after an external review, after these results existed): off-diagonal ΦᵀKΦ / √(G_ii G_jj) = 1.1 × 10⁻¹⁰ and the relative eigenpair residual ‖Kφ − λMφ‖ / ‖Kφ‖ = 1.0 × 10⁻⁸. Both are at round-off level: every mode's residual is within a factor 6 of the round-off estimate ε (‖K‖ + λ‖M‖) ‖φ‖ / ‖Kφ‖, which is largest for mode 1 because the low modes have small ‖Kφ‖ |
| C1: rigid heave and pitch displacements reproduced by the spline at the collocation points (both meshes); slopes and load points are not checked separately | pass (limit 10⁻⁸) |

The S1 limits are engineering acceptance tolerances: 1.5 times the leading terms of the asymptotic discretisation
errors of the elements (not rigorous bounds for a finite mesh):
* (β_n h)⁴/720 for Hermite bending;
* (k_n h)²/24 for linear twist.

The errors must also be ≥ 0, because consistent-mass elements overestimate the frequencies. This sign test has no
allowance for round-off; the smallest error (bending mode 1, +6.0 × 10⁻⁹) is far above it.

**History of the criteria** (disclosed because it was decided after a failed first check):
* **First draft.** It had a flat limit of 2 × 10⁻⁴ for all six S1 modes. Its S3 measure divided each off-diagonal
  stiffness term by its own diagonal.
* **Failures.** The first computation failed S1 for torsion modes 2 and 3, by the expected h² error of linear twist
  elements. It failed S3 at 1.5 × 10⁻⁹, because round-off was divided by the smallest diagonal.
* **Second failure.** A second draft kept a flat 10⁻⁶ limit for bending. It failed bending mode 3 at 1.03 × 10⁻⁶,
  again by the normal h⁴ error.
* **Final criteria.** Both were replaced by the theory-based limits and the measure above.
* **Scope of the change.** These changes concern the verification criteria only. No model parameter was changed. They
  were made before any aerodynamic computation.

The run also needed one change that is not a model parameter. The first coupling, with three interface points per
station, was refused by the coverage gate on the r2 mesh (a gap of 4.18 median spacings, limit 4.0). Six chordwise
points per station are used instead, which is consistent with the rigid-chord assumption.

**Modes** (unit modal mass), 40 elements:

| Mode | Frequency |
|---|---|
| 1 | 5.644 Hz (first bending) |
| 2 | 26.357 Hz (coupled bending–torsion) |
| 3 | 29.023 Hz (coupled bending–torsion) |
| 4 | 63.113 Hz |
| 5 | 70.370 Hz |

Modes 1–4 are retained.

## Expected results (p–k, fixed Mach 0.3, sea-level density)

| Mesh | Outcome | Onset V | f | k | Branch | Later instability |
|---|---|---|---|---|---|---|
| baseline 8 × 16 | **ONSET FOUND** (conclusive) | 179.396 m/s | 15.829 Hz | 0.3604 | 1 | static divergence at 193.62 m/s |
| r2 16 × 32 | **ONSET FOUND** (conclusive) | 181.752 m/s | 15.482 Hz | 0.3479 | 1 | static divergence at 194.62 m/s |

Notes on these results:
* **Sweep.** The sweep starts at 74.1 m/s, chosen automatically so that k ≤ 4 for every retained mode, and ends at
  250 m/s.
* **Flutter mechanism.** The flutter branch is mostly the first bending mode, with participations 0.89 (mode 1) and
  0.11 (mode 3): a classical bending–torsion flutter.
* **Mesh sensitivity.** Refining the DLM mesh changes the onset speed by +1.3 % and the frequency by −2.2 %. The
  baseline mesh is therefore not converged at the 1 % level.
* **Modal truncation not studied.** Only modes 1–4 are retained (written rule). The structural checks show that
  these modes are converged; they do not show that the flutter result is converged with respect to the number of
  modes. A comparison with 6 or 8 of the stored modes has not been made.
* **Warning in the result files.** A root coverage gap of 0.123 mean chords (above the 0.1 warning level). It is
  attributed to the root station's interface points, which are constrained and therefore excluded from the spline;
  this explanation was not checked separately.
* **Plausibility (not verification).** A strip-theory estimate of the divergence dynamic pressure of a uniform wing
  with comparable properties gives a speed of the same order, about 150 m/s.

## Limitations

* **Fixed-Mach sweep.** The aerodynamics are those of Mach 0.3 at every speed of the sweep. At the predicted onset
  speed the true Mach number at sea level would be about 0.53. A matched-Mach analysis would need matrices at that
  Mach number. The difference is a stated modelling simplification; it is not corrected.
* **DLM on this planform.** The DLM of this planform is *available but unverified*: Quiver's DLM is verified against
  independent references for other planforms, not for this one (see the main README). Agreement between the two
  meshes is a convergence indication, not a verification.
* **Linear, planar, subsonic aerodynamics.** Linear planar subsonic potential flow, without thickness, camber, viscous
  or transonic effects.
* **Beam model.** A beam model of an idealised wing. The model's frequencies and its flutter speed are not
  representative of any real aircraft, and must not be used as a design value.

## Files

| File | Content |
|---|---|
| `params.json` | all inputs, units, classes and rules |
| `generate.py` | beam model, verification S1–S3, modes, meshes, couplings, case and run files |
| `model/` | `lawing_modes.csv`, the CSV mapping, the interface field |
| `aero/` | planform, DLM meshes, coupling specifications |
| `lawing_<mesh>.case.json`, `runs/` | case and run files (`aeroelastic-case/1.2`, `aerocase-flutter-run/1`) |
| `structural_results.json` | frequencies and checks |
| `expected_results.json`, `check_results.py` | documented flutter results and their comparison |
