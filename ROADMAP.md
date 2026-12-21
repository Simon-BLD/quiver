# Roadmap

This roadmap is provisional. The order follows technical dependencies and verification needs, and it may change.
Nothing listed here is implemented unless the README says so.

| Step | Content | Depends on |
|---|---|---|
| **0.18 (M18.0)** | Public source preview: this repository, the public example, contribution and licensing documents | — |
| **M18.1** | **Common structural modal data interface**: one solver-independent data model; M17 robustness follow-up | M18.0 |
| **M18.2** | **CalculiX execution adapter**: run a separately installed CalculiX from Quiver, import its modes, complete structure-to-flutter workflow in the GUI | M18.1 |
| **M18.3** | **Generic modal import and Code_Aster result import**: CSV import in the GUI; Code_Aster modal results | M18.1 |
| **M18.4** | Stable Python API (`quiver` package) and CLI; additional public benchmarks | M18.1–M18.3 |
| M19 | Further release qualification (Linux, clean-machine tests), desktop distribution and installer | M18.4 |
| M20 | Optional MCP server and AI-agent integration (local, opt-in) | M18.4 |
| M21 | Static aeroelasticity (trim, load redistribution, divergence studies) | M18.4 |
| M22 | Nastran interoperability: modal results from MSC / Simcenter Nastran (OP2 or other documented formats) | M18.1 |
| M23 | Whirl flutter | M21 |
| M24 | OpenMDAO / MPhys integration, optimisation and aeroelastic tailoring | M18.4, M21 |
| M25+ | Gust response, aeroservoelasticity, engineering benchmark environments | M21, M24 |

## M18.1: the common modal data model

* **The data model.** It will hold:
  * structural mesh, node identifiers and coordinate systems;
  * frequencies;
  * translational and rotational mode shapes;
  * modal normalisation, generalised mass and stiffness;
  * damping and units;
  * the provenance needed for a physically consistent coupling.
* **Completeness rule.** An import that lacks a required quantity (for example the normalisation) is refused or
  explicitly completed, never guessed.

## Two separate capabilities for structural solvers

1. **Importing** externally computed modal results, independent of how they were produced.
2. **Executing** an external solver from Quiver.

| Solver | Import | Execution |
|---|---|---|
| CalculiX | priority (partly available today) | priority (M18.2) |
| Code_Aster | secondary (M18.3): MED and documented text exports, still to be investigated, including how the normalisation is obtained | optional, later |
| MSC / Simcenter Nastran | future (M22) | not planned (a proprietary executable is never required by the core) |

Displacement fields alone are not enough for a consistent coupling. Every route must also provide or establish the
modal normalisation, the frames and units, and the rotations where the spline uses them.

## Platforms

* **Windows 11** remains supported.
* **Linux** is planned as an important supported platform. The numerical core is platform-independent Python; Linux
  qualification is scheduled with M19.

## Open research items

The internal verification record has some open research items:
* the over-prediction of the AGARD 445.6 flutter frequency (+4 % to +11 %);
* the lift phase of the DLM against a 3-D kernel-function reference;
* robustness of the p–k continuation on dense synthetic sections.

They will be carried into public issues once the corresponding public test cases exist.

## Publication and archiving (under consideration, no commitment)

* release archiving with a DOI (for example Zenodo) once versioned releases exist;
* a software paper (for example in the Journal of Open Source Software) after the API and the public benchmarks have
  matured; JOSS asks for at least six months of public development history (releases, issues, pull requests) and an
  AI-usage disclosure, so it is not an option for the initial publication;
* a technical paper on the numerical methods and their verification.
