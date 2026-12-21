"""Structural-aerodynamic coupling and generalized aerodynamic forces (M5).

Modules
-------
* ``modal``        import of the frozen TM-100492 modal dataset (weakened model 3), frequency sets
                   (published FE vs measured, explicitly labelled hybrids), modal checks
* ``ips``          infinite plate spline (Harder & Desmarais) interpolation operator
* ``grid_spline``  two-stage cubic interpolation on the structured TM joint grid (alternative,
                   for interpolation sensitivity)
* ``operators``    displacement / slope / load-point mapping operators H (one per mesh, cached),
                   virtual-work-consistent force transfer H^T
* ``gaf``          modal normalwash, DLM solution, load projection, GAF tables Q(M, k), export

Conventions: formulation doc §3.4-3.9 (corrected in M4/M5). Q(M, k) is DIMENSIONAL [m] for modal
coordinates xi [m] with unit modal mass 1 kg: generalized aerodynamic force f = q_inf Q xi [N].
"""
# M6: gaf_interp -- interpolation of tabulated complex GAFs in reduced frequency.
