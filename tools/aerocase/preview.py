"""Offline static HTML/SVG preview of an aerodynamic panel mesh (M9.3). No scripts, no external resources, no new
dependencies; separate from the AGARD Results Explorer. Deterministic output (fixed number formatting).

Shows: planform (top view, x to the right = free stream, y up = outboard) with panel boundaries, segment boundaries,
root and tip chords, LE and TE lines, station chord lines and reference points, hinge lines, fixed vs movable regions
(one colour per control surface), structural interface points (off-surface points marked), invalid panels (fatal
quality findings); front view (y-z) with panel normals. Hover a panel for its stable key (meshes <= 600 panels).
"""
from __future__ import annotations

import html

import numpy as np

from .aeromesh import PanelMesh

SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac", "#008a17"]     # control surfaces (fixed order)
CRIT = "#d03b3b"
HINGE = "#191919"
MAX_TITLES = 600          # per-panel hover keys only for small meshes (file size)


def _f(x):
    return f"{x:.2f}"


def _poly(pts, **attr):
    a = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in attr.items())
    return f'<polygon points="{" ".join(_f(p[0]) + "," + _f(p[1]) for p in pts)}" {a}/>'


def _line(p, q, **attr):
    a = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in attr.items())
    return f'<line x1="{_f(p[0])}" y1="{_f(p[1])}" x2="{_f(q[0])}" y2="{_f(q[1])}" {a}/>'


def render(pm: PanelMesh, title: str, summary_rows: list[tuple[str, str]], points=None, point_ok=None,
           fatal_mask=None, reference_points=None, width: int = 900) -> str:
    X = pm.nodes
    allp = X if points is None or not len(points) else np.vstack([X, points])
    xmin, xmax = allp[:, 0].min(), allp[:, 0].max()
    ymin, ymax = allp[:, 1].min(), allp[:, 1].max()
    span = max(xmax - xmin, ymax - ymin, 1e-12)
    pad = 40
    sc = (width - 2 * pad) / span
    H = int((ymax - ymin) * sc + 2 * pad)
    W = int((xmax - xmin) * sc + 2 * pad)

    def T(p):                                   # top view: x right, y up
        return ((p[0] - xmin) * sc + pad, (ymax - p[1]) * sc + pad)

    C = pm.corners
    fm = np.zeros(pm.n, bool) if fatal_mask is None else fatal_mask
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
           f'aria-label="planform of {html.escape(title)}">']
    for p in range(pm.n):
        r = int(pm.region[p])
        seg = int(pm.segment_index[p])
        fill = SERIES[r % len(SERIES)] if r >= 0 else ("var(--fixed-a)" if seg % 2 == 0 else "var(--fixed-b)")
        op = "0.55" if r >= 0 else "1"
        attrs = {"fill": fill, "fill_opacity": op, "stroke": "var(--grid)", "stroke_width": "0.5"}
        if fm[p]:
            attrs.update(fill=CRIT, fill_opacity="0.8")
        if pm.n <= MAX_TITLES:
            svg.append(_poly([T(c) for c in C[p]], **attrs)[:-2] + f'><title>{html.escape(str(pm.panel_key[p]))}</title></polygon>')
        else:
            svg.append(_poly([T(c) for c in C[p]], **attrs))
    # segment boundaries, root / tip, LE / TE
    for k, sid in enumerate(pm.surface_ids):
        m = pm.node_surface == k
        J, I = int(pm.node_j[m].max()), int(pm.node_i[m].max())
        G = X[m].reshape(J + 1, I + 1, 3)
        for j in pm.station_rows.get(sid, [0, J]):
            w = "2.5" if j in (0, J) else "1.5"
            svg.append(_line(T(G[j, 0]), T(G[j, -1]), stroke="var(--text)", stroke_width=w))
        svg.append('<polyline points="' + " ".join(_f(T(p)[0]) + "," + _f(T(p)[1]) for p in G[:, 0]) +
                   '" fill="none" stroke="var(--text)" stroke-width="2"/>')
        svg.append('<polyline points="' + " ".join(_f(T(p)[0]) + "," + _f(T(p)[1]) for p in G[:, -1]) +
                   '" fill="none" stroke="var(--text)" stroke-width="2" stroke-dasharray="6 3"/>')
        lx, ly = T(G[0, 0])
        svg.append(f'<text x="{_f(lx - 4)}" y="{_f(ly + 14)}" class="lbl" text-anchor="end">{html.escape(sid)} root</text>')
        tx, ty = T(G[J, 0])
        svg.append(f'<text x="{_f(tx - 4)}" y="{_f(ty - 4)}" class="lbl" text-anchor="end">tip</text>')
    for key, h in pm.hinges.items():
        P = X[h["nodes"]]
        svg.append('<polyline points="' + " ".join(_f(T(p)[0]) + "," + _f(T(p)[1]) for p in P) +
                   f'" fill="none" stroke="{HINGE}" stroke-width="2.5" stroke-dasharray="2 2"/>')
        mx, my = T(P[len(P) // 2])
        svg.append(f'<text x="{_f(mx + 4)}" y="{_f(my - 4)}" class="lbl">{html.escape(key)} hinge</text>')
    for rp in reference_points or []:
        x, y = T(rp["xyz"])
        svg.append(f'<rect x="{_f(x - 4)}" y="{_f(y - 4)}" width="8" height="8" fill="none" stroke="var(--text)" '
                   f'stroke-width="1.5"><title>{html.escape(rp["label"])}</title></rect>')
    if points is not None:
        ok = np.ones(len(points), bool) if point_ok is None else point_ok
        for q, p in enumerate(points):
            x, y = T(p)
            if ok[q]:
                svg.append(f'<circle cx="{_f(x)}" cy="{_f(y)}" r="2.6" fill="var(--text)"/>')
            else:
                svg.append(f'<path d="M{_f(x - 4)},{_f(y - 4)}L{_f(x + 4)},{_f(y + 4)}M{_f(x - 4)},{_f(y + 4)}L{_f(x + 4)},'
                           f'{_f(y - 4)}" stroke="{CRIT}" stroke-width="2"/>')
    svg.append("</svg>")

    # front view (y right, z up) with normals of a panel subsample
    zmin, zmax = allp[:, 2].min(), allp[:, 2].max()
    hz = max(zmax - zmin, 0.12 * span)
    Hf = int(hz * sc + 2 * pad)
    zc = 0.5 * (zmin + zmax)

    def F(p):
        return ((p[1] - ymin) * sc + pad, (zc + 0.5 * hz - p[2]) * sc + pad)

    am = pm.to_aeromesh()
    front = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{Hf}" viewBox="0 0 {W} {Hf}" role="img" '
             'aria-label="front view with panel normals">']
    for p in range(pm.n):
        front.append(_line(F(C[p, 0]), F(C[p, 3]), stroke="var(--grid)", stroke_width="1"))
    step = max(1, pm.n // 60)
    ln = 0.04 * span
    for p in range(0, pm.n, step):
        c = am.point_k[p]
        front.append(_line(F(c), F(c + ln * am.normal[p]), stroke=SERIES[0], stroke_width="1.2"))
    if points is not None:
        for p in points:
            x, y = F(p)
            front.append(f'<circle cx="{_f(x)}" cy="{_f(y)}" r="2" fill="var(--text)"/>')
    front.append("</svg>")

    legend = ['<span class="sw" style="background:var(--fixed-a)"></span>fixed region (alternate shade = next segment)']
    for q, key in enumerate(pm.control_keys):
        legend.append(f'<span class="sw" style="background:{SERIES[q % len(SERIES)]};opacity:.55"></span>{html.escape(key)} (movable)')
    legend += ['<span class="ln"></span>LE (solid) / TE (dashed), root / tip / station chords',
               f'<span class="ln" style="border-top:2.5px dashed {HINGE}"></span>hinge line',
               '<span class="dot"></span>structural interface point',
               f'<span class="x" style="color:{CRIT}">✕</span>point off the surface',
               f'<span class="sw" style="background:{CRIT}"></span>invalid panel (fatal finding)',
               '<span class="sq"></span>station reference point (LE / TE / break)']
    rows = "".join(f"<tr><th>{html.escape(a)}</th><td>{html.escape(b)}</td></tr>" for a, b in summary_rows)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
.viz-root{{color-scheme:light;--surface:#ffffff;--text:#191919;--muted:#666666;--grid:#9a9a9a;--fixed-a:#e8e8e8;--fixed-b:#d4d4d4}}
@media (prefers-color-scheme: dark){{.viz-root{{color-scheme:dark;--surface:#191919;--text:#efefef;--muted:#9c9c9c;--grid:#5a5a5a;--fixed-a:#2e2e2e;--fixed-b:#3d3d3d}}}}
body{{margin:0}} .viz-root{{background:var(--surface);color:var(--text);font:13px/1.45 system-ui,sans-serif;padding:16px}}
h1{{font-size:17px;margin:0 0 4px}} .note{{color:var(--muted)}} .lbl{{font-size:11px;fill:var(--text)}}
table{{border-collapse:collapse;margin:8px 0 12px}} th,td{{text-align:left;padding:2px 10px 2px 0;vertical-align:top}} th{{color:var(--muted);font-weight:500}}
.legend span{{display:inline-block;vertical-align:middle;margin:0 4px 0 14px}} .sw{{width:14px;height:10px}}
.ln{{width:18px;border-top:2px solid var(--text)}} .dot{{width:6px;height:6px;border-radius:50%;background:var(--text)}}
.sq{{width:7px;height:7px;border:1.5px solid var(--text)}}
</style></head>
<body><div class="viz-root">
<h1>{html.escape(title)}</h1>
<div class="note">Geometry and panel topology only (M9.3). No aerodynamic, control-surface or coupling result is shown or implied.</div>
<table>{rows}</table>
<div class="legend">{"".join(legend)}</div>
<h2 style="font-size:14px">Planform (top view; free stream left to right, span upward)</h2>
{"".join(svg)}
<h2 style="font-size:14px">Front view (y to the right, z up; panel normals, every {step}. panel)</h2>
{"".join(front)}
</div></body></html>
"""
