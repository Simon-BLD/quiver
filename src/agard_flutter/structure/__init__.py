"""M3 structural modelling with CalculiX 2.22 (docs/structural_fem_methodology.md, docs/m3_preregistration.md).

* materials      orthotropic engineering constants, admissibility, Jenkin mahogany and NASA constants (register)
* geometry       planform from the 121 TM joints, NACA 65A004 thickness, S8R / S4 / C3D20R meshes
* calculix       input writer, runner, .dat / .frd readers
* fe_mass        independent consistent-mass integration and shape-function slopes
* identification effective moduli from the measured EI / GJ (TN D-1616 Figs. 8-9)
* modal_export   joint modal data, MAC / pairing / motion metrics, export and ModalSet import
"""
