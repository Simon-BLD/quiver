# Third-party notices

Quiver's own code and documentation are licensed under the Apache License 2.0 ([LICENSE](LICENSE)). The material
below is **not** original Quiver work: it keeps its own terms, and the licence texts are in [`LICENSES/`](LICENSES/).

This file is a technical record of origins and terms. It is not a legal opinion.

## Material included in this repository

### Colour tables taken from Matplotlib (`gui/web/data/palettes.json`)

27 of the 29 colour tables were copied from Matplotlib 3.11.2 (the remaining two, `hsv_br` and `phase_oklch`, are
defined by Quiver). Each table records its source and licence in the file itself. The Matplotlib licence text, with
the notices of the components Matplotlib distributes (including ColorBrewer), is in
[`LICENSES/Matplotlib-3.11.2-LICENSE.txt`](LICENSES/Matplotlib-3.11.2-LICENSE.txt), byte-identical to the `LICENSE` file
of the matplotlib 3.11.2 wheel.

| Tables | Terms as distributed with Matplotlib |
|---|---|
| jet, rainbow, hsv, cividis, coolwarm, twilight, twilight_shifted | Matplotlib licence (PSF-based), Copyright (c) 2012- Matplotlib Development Team |
| Greys, Blues, Greens, Oranges, Purples, Reds, YlGnBu, YlOrRd, RdBu, RdYlBu, Spectral, BrBG, PiYG, PRGn | ColorBrewer: Apache-style licence, Copyright (c) 2002 Cynthia Brewer, Mark Harrower, and The Pennsylvania State University |
| viridis, plasma, inferno, magma | CC0 (van der Walt, Smith, Nunez), as recorded in `palettes.json` from Matplotlib |
| turbo | Apache-2.0, Google LLC (below) |
| berlin | MIT, F. Crameri (below) |

Quiver stores each table as 256 colours with 8 bits per channel.

### Colour table "turbo" (`gui/web/data/palettes.json`)

| Item | Detail |
|---|---|
| Original | Anton Mikhailov, Google LLC, *Turbo, An Improved Rainbow Colormap for Visualization* (Google Research blog, 20 Aug 2019) |
| Source file | `turbo_colormap.c`, https://gist.github.com/mikhailov-work/6a308c20e494d9e0ccc29036b28faa7a |
| Header of the source file | `// Copyright 2019 Google LLC.` / `// SPDX-License-Identifier: Apache-2.0` / `// Author: Anton Mikhailov` |
| Licence | Apache License 2.0, [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) |
| Change made by Quiver | the 256 sRGB values rounded to 8 bits per channel (hexadecimal colours); the values are otherwise unchanged |

### Colour table "berlin" (`gui/web/data/palettes.json`)

| Item | Detail |
|---|---|
| Original | Fabio Crameri, *Scientific colour maps*, https://doi.org/10.5281/zenodo.1243862 |
| Copyright and licence | "Colormaps in cmcrameri/cm/cmaps: Copyright (c) 2020 Fabio Crameri", MIT License, as distributed with the `cmcrameri` package; full text in [`LICENSES/MIT-cmcrameri.txt`](LICENSES/MIT-cmcrameri.txt) (byte-identical) |
| Change made by Quiver | the 256 values rounded to 8 bits per channel |
| Citation requested by the author | Crameri, F. (2018). Scientific colour maps. Zenodo. https://doi.org/10.5281/zenodo.1243862 |

### PanelAero reference numbers (`data/external_reference/panelaero_simplewing_reference.npz`)

| Item | Detail |
|---|---|
| Source | DLR PanelAero, https://github.com/DLR-AE/PanelAero, commit `c688ddfb3300329d255ef54efece23e12aa738c0`, test data `tests/reference_data/*.pickle` |
| Content | numbers derived from PanelAero's VLM / DLM test matrices: selected products, entries, diagonals and norms (no PanelAero code) |
| Use | code-to-code verification of Quiver's VLM / DLM. Agreement with another DLM code is verification, never validation. |
| Licence | BSD 3-Clause License, Copyright (c) 2020-2022, Deutsches Zentrum für Luft- und Raumfahrt e.V.; text in [`LICENSES/BSD-3-Clause-PanelAero.txt`](LICENSES/BSD-3-Clause-PanelAero.txt) |
| Text provenance | read from the `LICENSE` file at that commit on 2026-12-21 [EXT]. The text was transferred by a fetch tool, so whitespace may differ from the original file; the wording is complete. |

PanelAero is not installed, imported or wrapped by Quiver.

### NASA/TP-2015-218765 typical-section cases

Files:
* `data/raw/tp2015_218765_*.csv`;
* `data/processed/typical_section/tp2015_*.json`;
* `data/raw/naca496_table2_theodorsen.csv` (Theodorsen, NACA Report 496, Table II, as reproduced in the same report).

| Item | Detail |
|---|---|
| Source | Perry, B., NASA/TP-2015-218765 (2015), NASA Technical Reports Server record 20150014000 |
| Status | the NTRS record states "Work of the US Gov. Public Use Permitted" (read 2026-12-21) |
| Content | the standard-case parameters and published results, and the reproduced NACA 496 Table II (Theodorsen function), transcribed with page references and the project's annotations of printed errors; SI conversion by the project |

## Software used but not distributed

Quiver's source repository contains no third-party code. The packages below are installed by the user from their
own distributors and keep their own licences:

| Package | Licence (package metadata) | Use |
|---|---|---|
| NumPy | BSD-3-Clause (and bundled components: 0BSD, MIT, Zlib, CC0-1.0) | core |
| SciPy | BSD-3-Clause | core |
| Matplotlib | Matplotlib licence (PSF-based) | figures |
| pytest | MIT | tests |
| pywebview (optional) | BSD-3-Clause | desktop window |
| pythonnet, clr_loader, bottle, proxy_tools (optional, pywebview dependencies) | MIT, according to their package metadata. proxy_tools' source header and upstream licence file state a BSD licence; the conflict is unresolved upstream. | desktop window |

The other packages of `requirements*.lock.txt` are their dependencies.

External programs:
* **CalculiX** (GPL-2.0-or-later) is called as a separate, separately installed executable. It is not distributed,
  linked or modified by Quiver.
* The **Microsoft Edge WebView2 Runtime** (part of Windows) is used by the optional desktop window and is not
  distributed.

## Not included

These items are deliberately excluded from this repository, because their redistribution terms are uncertain or they
are restricted:
* the AGARD 445.6 / NASA TN D-1616 / NASA TM-100492 transcriptions and derived datasets;
* NACA Report 741 data obtained through NASA/TP-20230010473;
* ANC-18 material constants;
* ARC R&M 2932 tables;
* values from commercial books;
* the Goland wing example;
* third-party benchmark files (BSCW, Pazy);
* the Quiver / BlueLeaf Dynamics artwork.
