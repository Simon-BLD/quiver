# Changelog

All notable changes of the public repository. Versions follow PEP 440 development versions until the first release.

## Unreleased: M18.1, common structural modal data interface

Added:
* `tools/aerocase/modalsource.py`: a solver-neutral registry of modal data sources. Import and execute are separate
  capabilities, each `implemented` or `planned`; planned ones are refused, never partially imported.
  * Implemented: CalculiX import, CSV mapping, generic NPZ (`aerocase-modal-npz/1`), Quiver's own dataset.
  * Planned: CalculiX execution, Code_Aster, PyFEM, Nastran OP2.
* Dataset-level prerequisites per quantity (`modaldata.prerequisites`) and a provenance minimum.
* Optional per-mode modal damping (`viscous_zeta` or `hysteretic_g`), carried from the dataset
  (`aerocase-modal-dataset/1.1`) through the interface field to the flutter run (`aerocase-flutter-run/1.1`,
  `structural_damping: {"model": "from_dataset"}`). g = 2ζ, equivalent only at each mode's natural frequency.
* Contract checks: complex modes, local nodal frames, non-integer ids and inconsistent stored datasets are refused with
  codes.

Unchanged: datasets without damping (`/1`), interface fields and flutter results of existing cases. Details:
`docs/modal_import.md` §11.

## 0.18.0.dev0: initial public source preview (unreleased)

First publication of Quiver's source code under the Apache License 2.0. The content was selected from the internal
development repository by an explicit allowlist.

Included:
* the numerical engine (`src/agard_flutter/`):
  * typical-section aerodynamics;
  * VLM and subsonic DLM;
  * modal coupling and generalised aerodynamic forces;
  * the p–k and k methods, with density continuation and certified root tracking;
* the case tools (`tools/aerocase/`):
  * schemas and validation;
  * CalculiX and CSV modal import;
  * aerodynamic geometry and meshing;
  * coupling;
  * the flutter driver with its explicit outcome model;
* the local GUI (`tools/gui/`, `gui/web/`);
* the public test suite;
* a new original example (`examples/public/light_aircraft_wing/`);
* documentation of the formulation and of the file formats;
* the Quiver logos and application icons (`gui/web/brand/`), with the naming and logo rules in `BRANDING.md`.

Excluded:
* AGARD 445.6 datasets and evidence;
* third-party data with uncertain terms;
* installer tooling.

Development history before this version (milestones M1 to M17) is recorded in the internal repository and is
summarised in the README.
