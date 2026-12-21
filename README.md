<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="gui/web/brand/signature-dark.svg">
    <img src="gui/web/brand/signature-light.svg" alt="Quiver: computational aeroelasticity, by BlueLeaf Dynamics" width="420">
  </picture>
</p>

# Quiver: an open-source, solver-agnostic aeroelastic analysis platform

*Quiver by BlueLeaf Dynamics*

Quiver is research and development software for **linear, frequency-domain aeroelastic stability analysis** of
lifting surfaces. It takes structural normal modes from an external finite-element model and builds unsteady
aerodynamic forces with the doublet-lattice method (DLM). It couples the two through spline interpolation and solves
the flutter problem with the p–k and k methods. Every stage records how its result was obtained, and every sweep
states whether it is conclusive.

> **Status: early public source preview (0.18.0.dev0).** Quiver is not certified, not qualified for industrial,
> airworthiness or safety-critical use, and is not a substitute for an engineering organisation's validated tools.
> Its results are numerical predictions of the model you supply. They carry the limitations listed below.

## Capabilities in this repository

| Area | What is implemented | How it is checked in this repository |
|---|---|---|
| 2-D unsteady aerodynamics | Theodorsen function; typical section with 2 and 3 degrees of freedom (plunge, pitch, control surface); finite-state rational approximation for the time domain | NASA/TP-2015-218765 standard cases (flutter speed and reduced frequency reproduced) |
| Steady 3-D aerodynamics | vortex-lattice method (VLM) on planar panel meshes | lifting-line limit; code-to-code comparison with DLR PanelAero reference matrices |
| Unsteady 3-D aerodynamics | subsonic **doublet-lattice method**: quartic (baseline) and parabolic kernel approximations; symmetric half models | PanelAero reference matrices reproduced to round-off; k → 0 and Mach consistency; 2-D limit |
| Aerodynamic geometry | segmented lifting surfaces, chordwise bands, control-surface topology, mesh quality report | negative examples, unit tests |
| Structural modal input | import of mode shapes from **CalculiX** results (`.frd`, `.inp`, `.dat`) and from mapped **CSV** files; explicit units, frames and modal normalisation | unit tests; synthetic plate fixture |
| Coupling | infinite-plate spline (IPS) and slope-augmented IPS; loads by the transpose of the displacement spline (virtual-work consistent); coverage, conditioning and rigid-body checks | rigid-body reproduction, virtual-work and equilibrium tests |
| Generalised aerodynamic forces | modal GAF tables Q(M, k), interpolation in k without extrapolation | unit and regression tests |
| Flutter | p–k with density continuation and certified root tracking; k-method (V–g) cross-check; static divergence: exact count of the statically unstable directions at every sweep speed, divergence speeds located by sign changes of det(K − qQ(0)) on a 400-point grid refined by Brent's method (zeros of even multiplicity or closer than the grid spacing can be missed); explicit outcome of every sweep: `onset_found`, `no_onset_in_resolved_sweep`, `unstable_at_sweep_start`, or a non-conclusive outcome | analytic and typical-section cases; robustness tests of the continuation; the public example |
| Case files | JSON schemas for cases, geometry, coupling, modal data, flutter runs and results; validation with diagnostics | schema and negative-example tests |
| GUI | local browser workbench (Python standard-library server on 127.0.0.1): 3-D views of interface points, DLM meshes, coupling and modes; V–g / V–f plots; project preparation; bounded, cancellable flutter jobs. An optional desktop window uses WebView2 on Windows. | backend tests; browser tests with headless Firefox (when installed) |

**Structural solvers.** Quiver does not contain a finite-element solver for general structures. The supported routes
are:
* CalculiX modal results, for the element families and output layouts documented in
  [`docs/modal_import.md`](docs/modal_import.md);
* modal data in CSV form, with a mapping file.

Quiver can call a **separately installed** CalculiX executable. It finds it through the `AGARD_CCX` environment
variable, a Git-ignored `local_config.json` or `PATH` (check with `python tools/ccx_info.py`). CalculiX is not
distributed with Quiver. There is no Code_Aster or Nastran interface yet (see [ROADMAP.md](ROADMAP.md)). Support for
arbitrary finite-element models is **not** claimed: an import outside the documented scope is refused, not guessed.

## Verification and validation

Quiver separates three things:
* **verification**: the equations are solved correctly; shown against exact solutions, independent formulations or
  another code;
* **validation**: the model predicts a physical experiment;
* **agreement between two computations**: this is never validation.

**Reproducible from this repository** (`pytest`, see below):
* typical-section flutter against NASA/TP-2015-218765;
* VLM / DLM against the DLR PanelAero reference matrices and analytic limits;
* coupling identities;
* the flutter driver on analytic and synthetic cases;
* robustness tests of the p–k continuation;
* the public engineering example ([below](#public-example)).

**AGARD 445.6 research (internal evidence, not reproducible from this repository).** Quiver was developed against the
AGARD 445.6 weakened model 3 wing, tested in air (NASA TN D-1616; NASA TM-100492). In that study:
* subsonic DLM p–k with the published NASA reference modes predicted the measured flutter speed within +2.1 % at
  M = 0.499 and within +3.7 % at M = 0.678;
* two independent CalculiX models gave −1.3 % to +1.6 % at the same two Mach numbers;
* the flutter **frequency** was over-predicted by +4 % to +11 % in every model at these two Mach numbers, and this is
  not explained.

The transcribed NASA datasets, the derived models and the frozen evidence of that study are **not** included here
(see [Data and licensing](#data-and-licensing)). The numbers above are reported results of the project, not something
a user can re-run from this repository. M = 0.901 was only an extended comparison. For this wing, the test points at M ≥ 0.95 lie in the transonic dip,
where linear subsonic aerodynamics do not apply; they were treated as limitation cases only.

## Known limitations

* **Aerodynamic model.** The aerodynamics are linear, subsonic, inviscid and planar: no thickness, no camber, no
  transonic effects. Quiver does **not** predict transonic flutter, and the DLM does not reproduce the transonic dip.
* **DLM verification by planform.** In this repository the DLM is verified against the DLR PanelAero reference
  matrices of its "simplewing" (a full-span rectangular wing, 10 × 40 panels) and against the two-dimensional
  (Theodorsen) limit, extrapolated from rectangular wings of aspect ratio 40 and 80. Internally it was also compared on the AGARD 445.6 planform and on an aspect-ratio-2 rectangular
  wing (kernel-function reference). For any other planform the GUI and the case driver label it *available but
  unverified*.
* **p–k damping.** p–k damping values are physical only near g = 0. Strongly damped and non-oscillatory roots are not
  physical results.
* **Fixed-Mach sweeps.** Velocity sweeps run at fixed Mach number and density. The aerodynamics do not follow the
  speed, and the result files state this.
* **Continuation robustness.** Root-loss certification in the density continuation (introduced in 0.17) uses a
  certification rule (B-1) that was adjusted after the first observations on the fixture that motivated it. The rule
  as originally preregistered failed on that fixture. The fix is demonstrated on that fixture and on synthetic tests.
  It is **not** a proof of robustness for arbitrary models.
* **Non-conclusive sweeps.** Dense synthetic test sections can still end `inconclusive`, and the iteration can leave
  the tabulated k range. Such sweeps are reported as non-conclusive, never as stable.
* **Modal import scope.** The CalculiX import supports the documented element families and output layouts only. The
  GUI has no CSV modal import yet; CSV import works from the command line.
* **Supported operating systems.**
  * **Windows 11:** the development and test platform.
  * **Linux and macOS:** the numerical core is pure Python with NumPy and SciPy and is expected to work there, but
    these platforms are **not yet qualified**.
  * **Desktop window:** Windows only.
* **No Windows installer.** No Windows installer is published. This repository is a source release.

## Installation

Requirements: Python 3.13 (the only qualified version, and the pinned environment) and Git.

```
git clone https://github.com/Simon-BLD/quiver.git quiver
cd quiver
python -m venv .venv
.venv\Scripts\activate          # Windows cmd; PowerShell: .venv\Scripts\Activate.ps1; Linux / macOS: source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python -m pytest
```

Run everything from the repository checkout. `python -m pip install .` installs only the numerical engine (package
`agard_flutter`); the GUI, the case tools, the examples and the data stay in the checkout and are not in the wheel.

Optional:
* **desktop window (Windows):**
  ```
  python -m pip install -r requirements-desktop.lock.txt
  ```
  It needs the Microsoft Edge WebView2 Runtime, which is part of current Windows 11.
* **CalculiX** for running structural models: install it separately and point `AGARD_CCX` (or `local_config.json`,
  template `local_config.example.json`) at the executable.
* **Firefox** enables the browser-based GUI tests. Without it, those tests are skipped and say so.

Some tests exercise the AGARD 445.6 research data, the frozen internal evidence or internal tools, none of which are
in this repository. They are listed, each with its reason, in [`tests/internal_assets.json`](tests/internal_assets.json)
and are reported as skipped ("internal asset not present in this tree: …"). They are not counted as passes.

## Public example

[`examples/public/light_aircraft_wing/`](examples/public/light_aircraft_wing/README.md) is an original, synthetic,
tapered cantilever wing with the size of a light aircraft's wing. It runs the full chain:
1. beam finite-element model and modes;
2. CSV modal import;
3. DLM mesh;
4. spline coupling;
5. aerodynamic matrices;
6. p–k flutter sweep with an explicit outcome.

```
python examples/public/light_aircraft_wing/generate.py --check
python tools/aerocase/run_flutter.py run examples/public/light_aircraft_wing/runs/lawing_baseline.run.json --authorize-dlm
python examples/public/light_aircraft_wing/check_results.py --mesh baseline
```

The baseline run takes about 15 s. The refined mesh (`runs/lawing_r2.run.json`, about 2.5 min) is checked with
`--mesh r2`, both with `--mesh both` (the default).

Expected baseline result: a conclusive flutter onset at 179.40 m/s (15.83 Hz), followed by static divergence at
193.6 m/s, at fixed Mach 0.3 and sea-level density. This is a numerical prediction of a synthetic model. No
experiment exists for it, and it is not a design value for any aircraft. The example's README lists its verification
checks and its limitations.

## Using Quiver

* **Command line:**
  * `tools/aerocase/run_flutter.py plan|run|check <run.json>` validates, plans and runs a case
    ([`docs/flutter_execution.md`](docs/flutter_execution.md));
  * case and exchange formats: [`docs/case_schema.md`](docs/case_schema.md), [`schemas/`](schemas/).
* **GUI:**
  * `python tools/gui/server.py` (or `launch_gui.cmd` on Windows) opens `http://127.0.0.1:8765/`;
  * `python tools/gui/desktop.py` (or `launch_desktop.cmd`) opens a desktop window;
  * see [`docs/gui/user_guide.md`](docs/gui/user_guide.md).
* **Python:** the numerical engine is the package `agard_flutter` in `src/`. The name is historical: the engine was
  developed on the AGARD 445.6 benchmark, and renaming it would break the link to the recorded verification evidence.
  A stable public Python API under the name `quiver` is planned (see [ROADMAP.md](ROADMAP.md)); until then, internal
  module interfaces may change.

Documentation: [`docs/`](docs/README.md). The formulation, with sign conventions and units, is in
[`docs/mathematical_formulation.md`](docs/mathematical_formulation.md). That document was written for the AGARD
study and cites its data register by identifier. The register itself is not part of this repository.

## Data and licensing

* **Quiver's own code and documentation** are licensed under the [Apache License 2.0](LICENSE).
  Copyright 2026 Szymon Betliński.
* **Third-party material** keeps its own terms and is listed in
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), with the licence texts in [`LICENSES/`](LICENSES/):
  * 27 colour tables taken from Matplotlib 3.11.2 (Matplotlib licence; ColorBrewer tables under the ColorBrewer
    licence; CC0 tables; turbo, Apache-2.0, Google LLC; berlin, MIT, F. Crameri);
  * reference numbers derived from DLR PanelAero test data (BSD-3-Clause);
  * case data, and NACA Report 496 Table II as reproduced there, transcribed from NASA/TP-2015-218765, a US Government
    work.
* **Not included:**
  * the AGARD 445.6 transcriptions and derived datasets;
  * other third-party benchmark data whose redistribution terms are uncertain;
  * Windows installers.
* **Names and logos:** the Quiver logos (`gui/web/brand/`) are part of the repository. The use of the names "Quiver"
  and "BlueLeaf Dynamics" and of the logos to identify a product or service is described in
  [BRANDING.md](BRANDING.md); Apache-2.0 §6 grants no trademark rights, and BRANDING.md restricts none of the rights the
  licence grants.

## Contributing, security, citation

* **Contributing:** [CONTRIBUTING.md](CONTRIBUTING.md). Changes that affect numerical results need verification
  evidence and the maintainer's approval.
* **Security:** [SECURITY.md](SECURITY.md).
* **Conduct:** [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
* **Citation:** [CITATION.cff](CITATION.cff).
* **Changes and plans:** [CHANGELOG.md](CHANGELOG.md), [ROADMAP.md](ROADMAP.md).

Quiver is maintained by Szymon Betliński. BlueLeaf Dynamics GmbH may offer engineering services around Quiver.
Quiver itself is and remains open source, independent of any single company or platform. No external organisation is
a partner of the project at this time.
