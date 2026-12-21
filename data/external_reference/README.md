# External reference data (code-to-code verification)

## `panelaero_simplewing_reference.npz` [EXT]

- **Source:** DLR PanelAero, https://github.com/DLR-AE/PanelAero, branch `master`, commit
  `c688ddfb3300329d255ef54efece23e12aa738c0` (2025-11-10), files `tests/reference_data/*.pickle`.
- **Licence:** BSD-3-Clause, © Deutsches Zentrum für Luft- und Raumfahrt e.V. (DLR). Derived numerical data are redistributed here with attribution.
- **Accessed:** 2026-11-24. The source code was inspected read-only. PanelAero was **not installed**, and none of its code is used by this project.
- **Content:** "simplewing" (full-span rectangular wing, chord 0.1 m, span 1.104 m, 10 × 40 panels).
  - VLM AIC at Ma 0 and 0.3.
  - DLM AIC at Ma 0 and 0.3, k = 0.2 (PanelAero's **dimensional** ω/U [1/m]), parabolic and quartic.
- **Stored (not the full matrices):**
  - geometry;
  - Q·W for 4 fixed test vectors;
  - 3000 fixed random entries (seed 20261124);
  - diagonals and Frobenius norms;
  - the SHA-256 of each source pickle.
- **How it was produced:** `tools/m4/panelaero_reference.py`. It uses a **restricted unpickler** that only resolves NumPy array-reconstruction globals; the pickles were checked statically with `pickletools` beforehand.
- **Note:** the PanelAero generation script writes both quartic cases to the same file name. The Mach number of each stored quartic file was therefore established from the data: the Frobenius norms equal those of the Ma 0 and Ma 0.3 parabolic matrices, so the file names are correct.
