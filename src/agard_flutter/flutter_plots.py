"""Static report figures: V-g, V-f, root locus, Theodorsen C(k).

Style: categorical slots 1-2 of the project's validated reference palette (blue, orange),
with line style (solid/dashed) and direct labels as secondary encoding so identity is never
carried by colour alone; recessive grid; text in ink colours, never series colours.

Damping definitions plotted (stated on every V-g axis label):
* p-k     : g = 2 Re(p)/Im(p)   (formulation §0; ~ 2 zeta for light damping)
* k-method: g = required artificial structural damping, Im(lambda)/Re(lambda) (Eq. 4.2);
            physically meaningful only at g = 0.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES = ("#2a78d6", "#eb6834")     # palette slots 1, 2 (light surface)
STYLES = ("-", "--")
_S3 = ("#2a78d6", "#eb6834", "#1baf7a")   # slots 1-3, used when more than two modes are plotted
_L3 = ("-", "--", "-.")
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"


def _axes(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def _fig(nrows=1, ncols=1, size=(7.0, 4.2)):
    fig, axs = plt.subplots(nrows, ncols, figsize=size, facecolor=SURFACE, constrained_layout=True)
    for ax in np.atleast_1d(axs).ravel():
        _axes(ax)
    return fig, axs


def _label_end(ax, x, y, text, color_idx):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.any():
        i = np.where(ok)[0][-1]
        ax.annotate(text, (x[i], y[i]), xytext=(4, 0), textcoords="offset points", fontsize=8.5,
                    color=INK, va="center")


def _mark_flutter(ax, V, y, label, offset=(8, 10)):
    ax.plot([V], [y], marker="o", ms=8, mfc="white", mec=INK, mew=1.6, zorder=5)
    ax.annotate(label, (V, y), xytext=offset, textcoords="offset points", fontsize=8.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))


def plot_vg_vf(V, g, f, mode_names, V_f, f_f, title, path: Path, V_unit_factor=1.0, V_unit="m/s",
               damping_label="g = 2 Re(p)/Im(p)  [-]", method_tag="p-k", flutter_label=None, V_max=None,
               notes=()):
    """Two stacked panels sharing V: damping (top) and frequency [Hz] (bottom).

    V: (nV,) or (nV, nmodes) [m/s]; g, f: (nV, nmodes); V_f [m/s], f_f [Hz]: flutter point.
    NaN entries (e.g. flagged non-oscillatory p-k roots) are left as gaps.
    notes: iterable of (panel 0|1, x [plot units], y, text) annotations.
    """
    fig, (a1, a2) = _fig(2, 1, size=(7.0, 6.4))
    V2 = np.asarray(V, dtype=float)
    if V2.ndim == 1:
        V2 = np.repeat(V2[:, None], g.shape[1], axis=1)
    for r in range(g.shape[1]):
        Vp = V2[:, r] * V_unit_factor
        sel = np.ones_like(Vp, dtype=bool) if V_max is None else (V2[:, r] <= V_max)
        col, sty = (SERIES[r % 2], STYLES[r % 2]) if g.shape[1] <= 2 else (_S3[r % 3], _L3[r % 3])
        a1.plot(Vp[sel], g[sel, r], sty, color=col, lw=2, label=f"{mode_names[r]} ({method_tag})")
        a2.plot(Vp[sel], f[sel, r], sty, color=col, lw=2, label=f"{mode_names[r]} ({method_tag})")
        _label_end(a1, Vp[sel], g[sel, r], mode_names[r], r)
        _label_end(a2, Vp[sel], f[sel, r], mode_names[r], r)
    a1.axhline(0.0, color=INK2, lw=1.0)
    _mark_flutter(a1, V_f * V_unit_factor, 0.0,
                  flutter_label or f"flutter  V = {V_f * V_unit_factor:.2f} {V_unit}", offset=(-250, 28))
    for panel, xn, yn, text in notes:
        (a1, a2)[panel].annotate(text, (xn, yn), xytext=(30, 45), textcoords="offset points", fontsize=8,
                                 color=INK2, arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    _mark_flutter(a2, V_f * V_unit_factor, f_f, f"f = {f_f:.3f} Hz")
    a1.set_ylabel(damping_label)
    a2.set_ylabel("frequency  Im(p)/2π  [Hz]")
    a2.set_xlabel(f"airspeed V  [{V_unit}]")
    a1.set_title(title, color=INK, fontsize=10.5, loc="left")
    a1.legend(fontsize=8, frameon=False, labelcolor=INK, loc="lower left")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_root_locus(p, mode_names, p_f, title, path: Path, V=None, notes=()):
    """Root locus Re(p) vs Im(p)/2π [1/s, Hz] of the tracked p-k roots; arrows show increasing V."""
    fig, ax = _fig(size=(6.4, 4.8))
    for r in range(p.shape[1]):
        ok = np.isfinite(p[:, r])
        x, y = p[ok, r].real, p[ok, r].imag / (2 * np.pi)
        ax.plot(x, y, STYLES[r % 2], color=SERIES[r % 2], lw=2, label=mode_names[r])
        ax.plot(x[0], y[0], marker="s", ms=8, color=SERIES[r % 2], mec="white", mew=1.5)
        n = len(x)
        for i in (n // 4, n // 2, 3 * n // 4):
            if i + 1 < n:
                ax.annotate("", (x[i + 1], y[i + 1]), (x[i], y[i]),
                            arrowprops=dict(arrowstyle="->", color=SERIES[r % 2], lw=1.5))
    ax.axvline(0.0, color=INK2, lw=1.0)
    _mark_flutter(ax, p_f.real, p_f.imag / (2 * np.pi), "flutter (Re p = 0)")
    for xn, yn, text in notes:
        ax.annotate(text, (xn, yn), xytext=(25, 30), textcoords="offset points", fontsize=8, color=INK2,
                    arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    ax.set_xlabel("Re(p)  [1/s]   (stable < 0)")
    ax.set_ylabel("Im(p)/2π  [Hz]")
    sub = f" — V from {V[0]:.1f} to {V[-1]:.1f} m/s (squares: start)" if V is not None else ""
    ax.set_title(title + sub, color=INK, fontsize=10, loc="left")
    ax.legend(fontsize=8.5, frameon=False, labelcolor=INK)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_theodorsen(k, C, table=None, path: Path | None = None):
    """Four panels vs k (log axis): F, -G, |C|, phase(C) [deg]. ``table``: NACA 496 Table II points."""
    fig, axs = _fig(2, 2, size=(8.6, 6.0))
    (aF, aG), (aM, aP) = axs
    panels = ((aF, C.real, "F = Re C(k)"), (aG, -C.imag, "−G = −Im C(k)"),
              (aM, np.abs(C), "|C(k)|"), (aP, np.degrees(np.angle(C)), "phase C(k)  [deg]"))
    for ax, y, lab in panels:
        ax.semilogx(k, y, "-", color=SERIES[0], lw=2, label="present (Hankel H⁽²⁾, SciPy)")
        ax.set_ylabel(lab)
        ax.set_xlabel("reduced frequency k = ωb/V  [-]")
    if table is not None:
        kt = table["k"]
        ok = np.isfinite(kt) & (kt > 0)
        flag = table["flag"] == "SA-02"
        good, badf = ok & ~flag, ok & flag
        aF.semilogx(kt[good], table["F"][good], "o", ms=8, mfc="white", mec=INK, mew=1.3,
                    label="NACA 496 Table II")
        aG.semilogx(kt[good], table["minus_G"][good], "o", ms=8, mfc="white", mec=INK, mew=1.3)
        aF.semilogx(kt[badf], table["F"][badf], "x", ms=8, color=INK, mew=1.6,
                    label="Table II, flagged source error (SA-02)")
        aG.semilogx(kt[badf], table["minus_G"][badf], "x", ms=8, color=INK, mew=1.6)
    aF.axhline(0.5, color=INK2, lw=0.8, ls=":")
    aF.axhline(1.0, color=INK2, lw=0.8, ls=":")
    aF.legend(fontsize=7.5, frameon=False, labelcolor=INK, loc="center left", bbox_to_anchor=(0.0, 0.45))
    fig.suptitle("Theodorsen function C(k) = H₁⁽²⁾/(H₁⁽²⁾ + iH₀⁽²⁾), convention e^(+iωt)", color=INK, fontsize=10.5)
    if path is not None:
        fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- M2b additions
SERIES3 = ("#2a78d6", "#eb6834", "#1baf7a")   # palette slots 1-3
STYLES3 = ("-", "--", "-.")
CLASS_MARK = {"stable oscillatory": ("o", "white"), "unstable oscillatory": ("o", INK),
              "stable non-oscillatory": ("s", "white"), "unstable non-oscillatory": ("s", INK)}


def plot_lines(series, xlabel, ylabel, title, path: Path, points=None, hline=None, logx=False, notes=()):
    """Generic comparison plot. series: list of (x, y, label); points: list of (x, y, label) drawn
    as open/filled black markers (reference data). Colours follow palette order; line style is the
    secondary encoding."""
    fig, ax = _fig(size=(7.0, 4.4))
    for i, (x, y, lab) in enumerate(series):
        fn = ax.semilogx if logx else ax.plot
        fn(x, y, STYLES3[i % 3], color=SERIES3[i % 3], lw=2, label=lab)
    for j, (x, y, lab) in enumerate(points or []):
        ax.plot(x, y, "o" if j == 0 else "D", ms=7, mfc="white" if j == 0 else INK2, mec=INK, mew=1.2,
                ls="none", label=lab)
    if hline is not None:
        ax.axhline(hline, color=INK2, lw=1.0)
    for xn, yn, text in notes:
        ax.annotate(text, (xn, yn), xytext=(10, 12), textcoords="offset points", fontsize=8, color=INK2,
                    arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False, labelcolor=INK)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_classification_map(V, rows, labels, title, path: Path, events=()):
    """Root classes vs airspeed. rows: list (one per row label) of lists of class strings per V.
    Marker shape = oscillatory (circle) / non-oscillatory (square); filled = unstable."""
    fig, ax = _fig(size=(7.4, 0.7 * len(rows) + 1.8))
    for r, (cls_list, lab) in enumerate(zip(rows, labels)):
        for v, c in zip(V, cls_list):
            m, fc = CLASS_MARK[c]
            ax.plot(v, r, m, ms=5, mfc=fc, mec=INK, mew=0.9)
    for v, text in events:
        ax.axvline(v, color=INK2, lw=1.0, ls=":")
        ax.annotate(text, (v, len(rows) - 0.4), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlabel("airspeed V  [m/s]")
    handles = [plt.Line2D([], [], marker=CLASS_MARK[k][0], mfc=CLASS_MARK[k][1], mec=INK, ls="none", label=k)
               for k in CLASS_MARK]
    ax.legend(handles=handles, fontsize=7.5, frameon=False, labelcolor=INK, loc="upper center",
              bbox_to_anchor=(0.5, -0.32), ncol=4)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    fig.savefig(path, dpi=160)
    plt.close(fig)
