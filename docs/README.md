# Documentation

| Document | Content |
|---|---|
| [mathematical_formulation.md](mathematical_formulation.md) | equations, sign conventions, units, reduced frequency, modal normalisation, DLM / VLM, coupling, p–k and k methods, stability classification |
| [case_schema.md](case_schema.md) | the case format `aeroelastic-case/1.x` and its validation |
| [modal_import.md](modal_import.md) | CalculiX and CSV modal import, frames, units and normalisation evidence, interface extraction |
| [aero_geometry.md](aero_geometry.md) | aerodynamic geometry specification and DLM panel preprocessing |
| [coupling_generic.md](coupling_generic.md) | IPS / IPS-R coupling, load transfer, quality checks |
| [flutter_execution.md](flutter_execution.md) | the flutter driver: plan / run / check, aerodynamic-matrix store, results format |
| [pk_eigensolution_export.md](pk_eigensolution_export.md) | the p–k eigensolution export along a sweep |
| [gui/user_guide.md](gui/user_guide.md) | the local GUI |
| [../examples/public/light_aircraft_wing/README.md](../examples/public/light_aircraft_wing/README.md) | the public engineering example |

## About references to internal records

Quiver was developed in a series of milestones (M1 to M17) in an internal repository. That repository also holds the
AGARD 445.6 datasets and the frozen verification evidence. Docstrings, comments and some of these documents still name
that history, for example:
* milestone numbers;
* open issues `OI-nn`;
* change proposals `CP-nnn` and source revisions `SR-nnn`;
* data-register identifiers;
* paths under `data/`, `results/` or `verification_logs/`.

These records are **not** part of the public repository. Such a reference explains where a decision came from. It is
not a file you should expect to find here. Where a public test reproduces a result, the test is the public evidence.

In particular, [mathematical_formulation.md](mathematical_formulation.md) was written for the AGARD 445.6 study. Its
numerical values identify the conventions used there. They are cited from the NASA reports and are not a dataset of
this repository.

## Modules whose reference data are not distributed

Some modules of `src/agard_flutter` belong to the AGARD 445.6 study or to literature cases whose data could not be
cleared for redistribution. They are included because the rest of the code shares their conventions, but their
default data files are absent, so calling them without your own data raises `FileNotFoundError`:

| Module / function | Default data (not in this repository) |
|---|---|
| `aero3d.planforms` (AGARD planform), `coupling.modal`, `flight_conditions` | AGARD 445.6 planform, NASA reference modes, TN D-1616 test points |
| `structure.geometry`, `structure.materials`, `structure.identification` | AGARD 445.6 joint grid, airfoil, material constants, digitised stiffness curves |
| `reference_cases.load_naca741_fig3_case`, `load_naca741_fig3_digitised` | NACA 741 section data and its digitised recomputation |
| `time_domain.load_rational_approximation` | published rational approximations of the Theodorsen function; pass your own coefficients as a `RationalC` (or a CSV path) instead |

The tests that need these data are listed in [`../tests/internal_assets.json`](../tests/internal_assets.json).
