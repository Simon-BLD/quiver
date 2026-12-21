"""AGARD 445.6 independent classical flutter workflow.

M2 modules (2-DOF typical-section verification):

* ``units``                  conversion constants (single source)
* ``theodorsen``             Theodorsen circulation function C(k)
* ``typical_section``        structural model of the 2-DOF section (mass, stiffness, damping)
* ``aero_2d``                Theodorsen unsteady aerodynamic matrix Q(k)
* ``aeroelastic_system``     solver-agnostic container (M, B, K, Q(k), b_ref, rho)
* ``quadratic_eigenvalue``   quadratic eigenvalue problem (companion linearisation)
* ``mode_tracking``          mass-weighted complex MAC, branch assignment
* ``k_method``               classical k-method (V-g) and direct neutral-stability solve
* ``pk_solver``              p-k method with converged iteration and tracking
* ``flutter_plots``          V-g, V-f, root locus, C(k) plots
* ``reference_cases``        loaders for verification cases stored in ``data/``

M2b modules (V1 completion):

* ``t_functions``            Theodorsen aileron constants T1-T14 (NACA 496 p. 5)
* ``aero_3dof``              3-DOF (h, alpha, beta) Theodorsen aerodynamics, split operator
* ``typical_section_3dof``   3-DOF structural model, NACA 741 damping and partial-span coefficient
* ``time_domain``            finite-state model with rational C(k) (Jones / least squares)
* ``stability``              four-class eigenvalue classification, divergence, assessment

M4 subpackage ``aero3d`` (3-D lifting-surface aerodynamics): mesh, VLM, DLM kernel and integration,
AIC assembly, loads, lifting-line reference, AGARD planform, plots (see aero3d/__init__.py).

M5 subpackage ``coupling``: TM-100492 modal import, IPS / IPS-R / grid-spline operators, modal
normalwash and generalized aerodynamic forces Q(M, k) [m] (see coupling/__init__.py).
M6: ``coupling.gaf_interp`` (Q(k) interpolation, no extrapolation), ``flight_conditions`` (OI-13 conventions,
similarity parameters from data/), ``flutter3d`` (modal AGARD system, density continuation, analysis driver).
M3 subpackage ``structure``: orthotropic materials, AGARD meshes (S8R / C3D20R), CalculiX writer/runner/readers,
independent FE mass, identification from measured EI/GJ, MAC/correlation and modal export/import.

Conventions: ``docs/mathematical_formulation.md`` §0, §2, §3, §4.
"""
__version__ = "0.7.0"
