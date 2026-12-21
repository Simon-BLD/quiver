"""Aerodynamic visualisation (static report figures). Style as agard_flutter.flutter_plots:
palette slots in fixed order, line style as secondary encoding, recessive grid, ink text.
Sequential pressure maps use a single-hue light->dark ramp; signed (real/imag) maps use a
diverging blue/orange pair with a neutral midpoint (never a rainbow)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from ..flutter_plots import GRID, INK, INK2, SURFACE, _axes  # noqa: E402

SERIES4 = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
STYLES4 = ("-", "--", "-.", ":")
DIVERGING = LinearSegmentedColormap.from_list("bo", ["#184f95", "#86b6ef", "#f0efec", "#f0a37f", "#b2401a"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])


def _fig(nrows=1, ncols=1, size=(7.0, 4.4)):
    fig, axs = plt.subplots(nrows, ncols, figsize=size, facecolor=SURFACE, constrained_layout=True)
    for ax in np.atleast_1d(axs).ravel():
        _axes(ax)
    return fig, axs


def plot_meshes(meshes, titles, path: Path):
    """Planform views (x down the page as in wind-tunnel convention is NOT used: x to the right, y up)."""
    fig, axs = _fig(1, len(meshes), size=(4.2 * len(meshes), 4.0))
    for ax, m, t in zip(np.atleast_1d(axs), meshes, titles):
        polys = m.corners[:, :, [0, 1]]
        ax.add_collection(PolyCollection(polys, facecolors="#f4f3ef", edgecolors=INK2, linewidths=0.4))
        ax.plot(m.point_l[:, 0], m.point_l[:, 1], ".", ms=1.2, color=SERIES4[0])
        ax.plot(m.point_j[:, 0], m.point_j[:, 1], ".", ms=1.2, color=SERIES4[1])
        ax.set_aspect("equal")
        ax.autoscale()
        ax.set_xlabel("x [m] (streamwise)")
        ax.set_ylabel("y [m] (span, symmetry plane at y = 0)")
        ax.set_title(t, color=INK, fontsize=9.5, loc="left")
    fig.suptitle("AGARD 445.6 planar DLM meshes (blue dots: 1/4-chord load points l; orange: 3/4-chord collocation j)",
                 color=INK, fontsize=9.5)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_pressure_maps(mesh, fields, titles, path: Path, signed=True, cbar_label="Δc_p"):
    """Panel maps of real-valued fields (one panel per field)."""
    fig, axs = _fig(1, len(fields), size=(4.3 * len(fields), 4.2))
    for ax, f, t in zip(np.atleast_1d(axs), fields, titles):
        f = np.asarray(f, dtype=float)
        if signed:
            lim = max(np.abs(f).max(), 1e-300)
            norm, cmap = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim), DIVERGING
        else:
            norm, cmap = matplotlib.colors.Normalize(vmin=0, vmax=f.max()), SEQUENTIAL
        pc = PolyCollection(mesh.corners[:, :, [0, 1]], array=f, cmap=cmap, norm=norm, edgecolors="none")
        ax.add_collection(pc)
        ax.set_aspect("equal")
        ax.autoscale()
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(t, color=INK, fontsize=9, loc="left")
        cb = fig.colorbar(pc, ax=ax, shrink=0.8)
        cb.set_label(cbar_label, color=INK)
        cb.ax.tick_params(colors=INK2, labelsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_series(series, xlabel, ylabel, title, path: Path, points=(), logx=False, logy=False, hline=None):
    """Lines (x, y, label) in palette order + reference markers (x, y, label)."""
    fig, ax = _fig()
    for i, (x, y, lab) in enumerate(series):
        ax.plot(x, y, STYLES4[i % 4], color=SERIES4[i % 4], lw=2, label=lab, marker="o", ms=4)
    for j, (x, y, lab) in enumerate(points):
        ax.plot(x, y, ["o", "D", "s", "^"][j % 4], ms=7, mfc="white", mec=INK, mew=1.2, ls="none", label=lab)
    if hline is not None:
        ax.axhline(hline, color=INK2, lw=1.0)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, color=INK, fontsize=9.5, loc="left")
    ax.legend(fontsize=8, frameon=False, labelcolor=INK)
    ax.grid(True, which="both", color=GRID, lw=0.6)
    fig.savefig(path, dpi=160)
    plt.close(fig)
