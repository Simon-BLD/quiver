/* M10 plots: small dependency-free SVG charts (line plots with hover / click, grouped bars).
 * Only the supplied values are drawn; null values break a line (no interpolation across gaps). */
(function (root) {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const el = (n, a, p) => { const e = document.createElementNS(NS, n); for (const k in a || {}) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };

  function niceTicks(lo, hi, n) {
    if (!(hi > lo)) { hi = lo + 1; }
    const raw = (hi - lo) / Math.max(1, n), mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= raw) || 10 * mag;
    const t = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9 * step; v += step) t.push(Math.abs(v) < 1e-12 * step ? 0 : v);
    return t;
  }
  const fmt = (v) => { const a = Math.abs(v); return a === 0 ? "0" : a >= 1000 || a < 0.01 ? v.toExponential(1) : +v.toPrecision(4) + ""; };

  /* spec: {series:[{id,label,color,x,y,dash,width,hollow:Set(idx),opacity}], xLabel, yLabel, xRange, yRange,
   *        marks:[{x,y,shape:'diamond'|'circle'|'square'|'cross',color,label,stroke}], vlines:[{x,label,color}],
   *        band:{y0,y1,label}, corner:{top,bottom}, selected:{id, i}, tooltip(seriesId, i) -> html, onClick(seriesId, i), height} */
  function line(host, spec) {
    host.innerHTML = "";
    const W = host.clientWidth || 600, H = spec.height || 260, m = { l: 58, r: 14, t: 12, b: 38 };
    const svg = el("svg", { width: W, height: H, class: "plot", role: "img", "aria-label": spec.title || "" }, host);
    let xs = [], ys = [];
    for (const s of spec.series) s.x.forEach((x, i) => { const y = s.y[i]; if (x != null && y != null) { xs.push(x); ys.push(y); } });
    for (const mk of spec.marks || []) { xs.push(mk.x); if (mk.y != null) ys.push(mk.y); }
    const xr = spec.xRange || [Math.min(...xs), Math.max(...xs)];
    let yr = spec.yRange || [Math.min(...ys), Math.max(...ys)];
    if (!isFinite(xr[0])) return { svg };
    if (!(yr[1] > yr[0])) yr = [yr[0] - 1, yr[0] + 1];
    const pad = spec.yRange ? 0 : 0.05 * (yr[1] - yr[0]); yr = [yr[0] - pad, yr[1] + pad];
    const X = v => m.l + (v - xr[0]) / (xr[1] - xr[0]) * (W - m.l - m.r);
    const Y = v => H - m.b - (v - yr[0]) / (yr[1] - yr[0]) * (H - m.t - m.b);
    const clipId = "c" + Math.random().toString(36).slice(2);
    el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b }, el("clipPath", { id: clipId }, el("defs", {}, svg)));
    const grid = el("g", { class: "grid" }, svg);
    for (const t of niceTicks(xr[0], xr[1], Math.max(3, Math.round(W / 90)))) {
      el("line", { x1: X(t), x2: X(t), y1: m.t, y2: H - m.b }, grid);
      el("text", { x: X(t), y: H - m.b + 15, "text-anchor": "middle", class: "tick" }, svg).textContent = fmt(t);
    }
    for (const t of niceTicks(yr[0], yr[1], Math.max(3, Math.round(H / 55)))) {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: t === 0 ? "zero" : "" }, grid);
      el("text", { x: m.l - 6, y: Y(t) + 4, "text-anchor": "end", class: "tick" }, svg).textContent = fmt(t);
    }
    el("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle", class: "axis-title" }, svg).textContent = spec.xLabel || "";
    el("text", { x: 14, y: (m.t + H - m.b) / 2, "text-anchor": "middle", class: "axis-title", transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})` }, svg).textContent = spec.yLabel || "";
    const body = el("g", { "clip-path": `url(#${clipId})` }, svg);
    if (spec.band) {
      el("rect", { x: m.l, width: W - m.l - m.r, y: Y(Math.min(spec.band.y1, yr[1])), height: Math.max(0, Y(Math.max(spec.band.y0, yr[0])) - Y(Math.min(spec.band.y1, yr[1]))), class: "band" }, body);
    }
    if (spec.corner) {                            // region labels (M10.3a: stable / unstable side of the damping axis)
      if (spec.corner.top) el("text", { x: W - m.r - 6, y: m.t + 14, "text-anchor": "end", class: "corner top" }, body).textContent = "▲ " + spec.corner.top;
      if (spec.corner.bottom) el("text", { x: W - m.r - 6, y: H - m.b - 6, "text-anchor": "end", class: "corner bottom" }, body).textContent = "▼ " + spec.corner.bottom;
    }
    const labels = [];                             // M14.2: over the curves, which crossed them before
    for (const v of spec.vlines || []) {
      el("line", { x1: X(v.x), x2: X(v.x), y1: m.t, y2: H - m.b, class: "vline", stroke: v.color || "" }, body);
      if (v.label) labels.push(v);
    }
    const pts = [];
    for (const s of spec.series) {
      let d = "", pen = false;
      s.x.forEach((x, i) => {
        const y = s.y[i];
        if (x == null || y == null) { pen = false; return; }
        d += (pen ? "L" : "M") + X(x).toFixed(1) + "," + Y(y).toFixed(1); pen = true;
        pts.push({ s, i, px: X(x), py: Y(y) });
      });
      el("path", { d, fill: "none", stroke: s.color, "stroke-width": s.width || 2, "stroke-dasharray": s.dash || "", opacity: s.opacity == null ? 1 : s.opacity, "stroke-linejoin": "round", "stroke-linecap": "round" }, body);
      if (s.hollow) s.hollow.forEach(i => { if (s.y[i] != null) el("rect", { x: X(s.x[i]) - 4, y: Y(s.y[i]) - 4, width: 8, height: 8, fill: "var(--surface-1)", stroke: s.color, "stroke-width": 1.5 }, body); });
    }
    for (const v of labels) el("text", { x: X(v.x) + 4, y: m.t + 12, class: "vlabel" }, body).textContent = v.label;
    for (const mk of spec.marks || []) drawMark(body, mk, X(mk.x), mk.y == null ? m.t + 8 : Y(mk.y));
    const sel = spec.selected && spec.series.find(s => s.id === spec.selected.id);
    if (sel && sel.y[spec.selected.i] != null) {
      el("circle", { cx: X(sel.x[spec.selected.i]), cy: Y(sel.y[spec.selected.i]), r: 6, fill: "none", stroke: "var(--select)", "stroke-width": 2.2 }, body);
    }
    const hov = el("circle", { r: 5, fill: "none", stroke: "var(--text-primary)", "stroke-width": 1.5, visibility: "hidden" }, svg);
    const tip = host.appendChild(document.createElement("div")); tip.className = "tip"; tip.style.display = "none";
    const nearest = (ev) => {
      const r = svg.getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top;
      let b = null, bd = 18 * 18;
      for (const p of pts) { const dd = (p.px - x) ** 2 + (p.py - y) ** 2; if (dd < bd) { bd = dd; b = p; } }
      return { b, x, y };
    };
    svg.addEventListener("mousemove", ev => {
      const { b, x, y } = nearest(ev);
      if (!b) { hov.setAttribute("visibility", "hidden"); tip.style.display = "none"; return; }
      hov.setAttribute("cx", b.px); hov.setAttribute("cy", b.py); hov.setAttribute("visibility", "visible");
      tip.innerHTML = spec.tooltip ? spec.tooltip(b.s.id, b.i) : `${b.s.label}: ${fmt(b.s.x[b.i])}, ${fmt(b.s.y[b.i])}`;
      tip.style.display = "block";
      tip.style.left = Math.min(x + 14, W - 230) + "px"; tip.style.top = Math.max(0, y - 10) + "px";
    });
    svg.addEventListener("mouseleave", () => { hov.setAttribute("visibility", "hidden"); tip.style.display = "none"; });
    svg.addEventListener("click", ev => { const { b } = nearest(ev); if (b && spec.onClick) spec.onClick(b.s.id, b.i); });
    return { svg, X, Y };
  }

  function drawMark(g, mk, x, y) {
    const c = mk.color || "var(--text-primary)", st = { fill: mk.fill || c, stroke: mk.stroke || "var(--surface-1)", "stroke-width": 1.5 };
    if (mk.shape === "diamond") el("path", Object.assign({ d: `M${x},${y - 7}L${x + 7},${y}L${x},${y + 7}L${x - 7},${y}Z` }, st), g);
    else if (mk.shape === "square") el("rect", Object.assign({ x: x - 5, y: y - 5, width: 10, height: 10 }, st), g);
    else if (mk.shape === "cross") el("path", { d: `M${x - 6},${y - 6}L${x + 6},${y + 6}M${x - 6},${y + 6}L${x + 6},${y - 6}`, stroke: c, "stroke-width": 2.4 }, g);
    else el("circle", Object.assign({ cx: x, cy: y, r: 5.5 }, st), g);
    if (mk.label) el("text", { x: x + 9, y: mk.below ? y + 17 : y - 8, class: "mlabel" }, g).textContent = mk.label;
  }

  /* spec: {labels:[...], groups:[{label,color,values,outline}], yLabel, height} */
  function bars(host, spec) {
    host.innerHTML = "";
    const W = host.clientWidth || 500, H = spec.height || 200, m = { l: 48, r: 10, t: 10, b: 34 };
    const svg = el("svg", { width: W, height: H, class: "plot" }, host);
    const ymax = Math.max(1e-12, ...spec.groups.flatMap(g => g.values.filter(v => v != null)));
    const Y = v => H - m.b - v / ymax * (H - m.t - m.b), n = spec.labels.length, gw = (W - m.l - m.r) / n;
    const bw = Math.min(26, (gw - 8) / spec.groups.length);
    const grid = el("g", { class: "grid" }, svg);
    for (const t of niceTicks(0, ymax, 4)) {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) }, grid);
      el("text", { x: m.l - 6, y: Y(t) + 4, "text-anchor": "end", class: "tick" }, svg).textContent = fmt(t);
    }
    spec.labels.forEach((lb, i) => {
      const x0 = m.l + i * gw + (gw - bw * spec.groups.length - 2 * (spec.groups.length - 1)) / 2;
      spec.groups.forEach((g, k) => {
        const v = g.values[i]; if (v == null) return;
        const x = x0 + k * (bw + 2), y = Y(v), h = Math.max(0, H - m.b - y);
        const r = Math.min(4, bw / 2, h);
        const d = `M${x},${H - m.b}V${y + r}Q${x},${y} ${x + r},${y}H${x + bw - r}Q${x + bw},${y} ${x + bw},${y + r}V${H - m.b}Z`;
        el("path", g.outline ? { d, fill: "none", stroke: g.color, "stroke-width": 1.8 } : { d, fill: g.color }, svg);
      });
      el("text", { x: m.l + i * gw + gw / 2, y: H - m.b + 15, "text-anchor": "middle", class: "tick" }, svg).textContent = lb;
    });
    el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "baseline" }, svg);
    el("text", { x: 12, y: (m.t + H - m.b) / 2, "text-anchor": "middle", class: "axis-title", transform: `rotate(-90 12 ${(m.t + H - m.b) / 2})` }, svg).textContent = spec.yLabel || "";
    return { svg };
  }

  root.GUI = root.GUI || {};
  root.GUI.plots = { line, bars, niceTicks, fmt };
})(window);
