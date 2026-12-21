"""Three-dimensional lifting-surface aerodynamics (M4): steady VLM and subsonic DLM.

Modules
-------
* ``mesh``         aerodynamic panel mesh (geometry, reference points, normals, checks, mirroring)
* ``vlm``          steady horseshoe-vortex influence (Biot-Savart), Prandtl-Glauert
* ``dlm_kernel``   Landahl kernel K1, K2, integral approximations I1, I2 (Laschka/Desmarais)
* ``dlm``          parabolic / quartic spanwise integration of the doublet lines (unsteady increment)
* ``aic``          AIC assembly A_jj(M, k), conventions, reduced-frequency adapter, solution
* ``loads``        normalwash from motion fields, pressure -> forces/moments, integrated coefficients
* ``lifting_line`` independent Prandtl lifting-line reference (verification only)
* ``planforms``    AGARD 445.6 planform from the data register; generic trapezoidal wings
* ``plots``        mesh and pressure visualisation

Primary source: DLR-IB-AE-GO-2020-137 (Voss), Sects. 2.1-2.3, Eqs. (2.1)-(2.66), which document
Albano & Rodden (1968), Rodden et al. (1971, 1972, 1998). Conventions: formulation doc §3.
"""
