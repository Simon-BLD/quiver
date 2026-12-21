"""Postprocessing derivations of stored aeroelastic results (M12, CP-010 / SR-006; docs/m12_preregistration.md).

Pure functions on NumPy arrays: no file I/O, no solver call, no GUI import. Nothing here feeds back into a solver.

Conventions (CLAUDE.md section 3; formulation sections 3.9, 4.1, 4.1a; pre-registration section 1):
  * SI; x aft, y outboard, z up; time dependence e^{+i omega t}; a complex amplitude z has the instantaneous value
    Re[z e^{i theta}], theta = omega t; phase = atan2(Im z, Re z) in degrees in (-180, 180], positive = lead.
  * Unit modal mass Phi^T M Phi = I kg: Phi is dimensionless (m of displacement per m of modal coordinate) and the
    modal coordinate xi is in m. Hence the Delta c_p table D is in 1/m, Q in m and q_inf Q xi in N.
  * Delta c_p = c_p,lower - c_p,upper (positive +z); panel force f_p = q_inf A_p n_z,p Delta c_p [N], applied at the
    load point (1/4 chord) and returned through H_l.
  * Normalisation N1: xi_hat = xi / max_r |w_r(xi)| over the structural interface points, so linear fields are per m of
    peak interface displacement amplitude and work per m^2 of it.

Modules: fields (P2), pressure (P3), work (P4), diagnostics (P5).
"""
