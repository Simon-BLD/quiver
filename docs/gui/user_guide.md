# Quiver GUI: quick guide (public source repository)

The GUI is a local workbench in the browser. A small Python server (standard library only) listens on
**127.0.0.1** and serves the page; nothing is sent over the network. It shows the data and results of the cases in
this repository, prepares new projects and runs flutter jobs that you authorise explicitly.

> This guide covers the public source repository. Results shown in the GUI are numerical predictions. They are labelled
> **NOT validated** unless a comparison with experiments is part of the repository, and in this repository none is.

## Start and stop

| Way | Command (from the repository root, with the environment of the README active) |
|---|---|
| Browser | `python tools/gui/server.py` (options `--port N`, `--no-browser`); Windows: `launch_gui.cmd` |
| Desktop window (Windows) | `python tools/gui/desktop.py` after `pip install -r requirements-desktop.lock.txt`; Windows: `launch_desktop.cmd` |

The browser opens `http://127.0.0.1:8765/`. Stop the server with **Ctrl+C**; a running job is cancelled first. The
desktop window stops the server when it is closed.

## What you can do

* **Inspect a case.** The project list shows the case runs in `cases/flutter_runs/` (in this repository the
  synthetic plate). For each case it shows:
  * the interface points, the DLM panel mesh and the coupling;
  * the case and its provenance;
  * the execution plan.
* **Run a flutter analysis.** A run needs explicit confirmations:
  * the case is admissible;
  * you acknowledge that the result is **not validated**;
  * you authorise the DLM computation shown in the plan.

  Jobs run one at a time in a separate process tree under a wall-clock limit and can be cancelled. Results are
  registered only when complete and verified.
* **Read results.** Results include:
  * V–g and V–f diagrams, the root locus and the flutter candidates;
  * the outcome of the sweep: `ONSET FOUND`, `NO ONSET IN THE RESOLVED SWEEP`, `ALREADY UNSTABLE AT THE SWEEP START`,
    or a non-conclusive outcome, which is never shown as a stability statement;
  * structural modes and the computed complex flutter mode in 3-D, with colour maps.
* **Prepare a project.** From a CalculiX deck and its results you can build:
  * the interface (leading and trailing edges);
  * the DLM mesh;
  * the coupling;
  * a case.

  The import is limited to the element families and output layouts documented in
  [`../modal_import.md`](../modal_import.md). CSV modal import is available from the command line only (see the
  public example).

## What is not in the public repository

* The AGARD 445.6 analyses, projects and comparison data, which the GUI shows in the internal development version.
* The example library catalogue: the GUI reports "example library not installed". The public example
  ([`examples/public/light_aircraft_wing/`](../../examples/public/light_aircraft_wing/README.md)) is run from the
  command line.
* The Quiver artwork. The GUI shows the text "Quiver" where the logo would be.

## Keyboard and help

Shortcuts are active only when no text, number or list field has the focus; typing is never intercepted. A dialog blocks them for the page behind it. Browser and operating-system combinations (Ctrl+W, Ctrl+T, Alt+…, F5, F11) are not used. **?** shows this table in the page.

| Key | Action |
|---|---|
| `F` | Fit the model to the viewport |
| `1` / `2` / `3` / `4` | Isometric / top / front (along x) / root-side (along y) view |
| `5` / `6` / `7` | Back (from downstream) / tip (from +y) / bottom view |
| `P` | Perspective / orthographic projection |
| `O` | Rotate about the selected entity (the entity keeps its screen position) |
| `R` | Reset the view: isometric, orthographic, fitted |
| `I` | Isolate the selected FE element or DLM panel (display only; `Shift+H` or *Restore all* shows everything) |
| `Space` | Play / pause the mode animation (a focused button keeps its own Space) |
| `Esc` | Close a menu or dialog; otherwise clear the selection |
| `H` | Hide the selected FE elements (display only; never part of a project) |
| `Shift+H` | Show all hidden elements |
| `L` | Open / close the layer menu |
| `V` | 3-D view |
| `G` / `Shift+G` | Flutter plots / root locus |
| `X` | Split view on / off |
| `E` / `N` | Explorer / inspector on or off; in the Preprocessor the steps / the properties |
| `C` | Colour scale editor |
| `M` | FE mesh on / off |
| `F1` | This guide |
| `F10` | Menu bar: arrow keys, Enter, first letter, Esc |
| `Ctrl+S` | Save the project (Preprocessor; also while a field has the focus). In Results it only suppresses the browser's "save page" |
| `?` | Shortcut reference |

In the explorer and in the tabs: arrow keys, Home, End, Enter; `Shift+F10` opens the context menu of the explorer. `Esc` closes the topmost open thing first and gives the focus back.

Mouse: drag rotates, right-drag or Shift+drag pans, the wheel zooms, a click selects. In the Preprocessor, Shift+click extends and Ctrl+click removes; the Box tool selects by rectangle.

* Press `?` for the keyboard shortcuts.
* *Help > Status & Limitations* shows the scope rules of this repository (from `gui/status.json`).

## Troubleshooting

* **"Port in use".** Another Quiver server is already running. Use it, or start this one with `--port`.
* **Browser tests skipped.** The automated GUI tests need Firefox. Without it they are skipped, and the skip names
  the reason.
