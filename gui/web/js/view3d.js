/* M10 3-D viewport: Canvas 2D, orthographic camera, painter's algorithm. Draws only stored data:
 * interface points and their display triangulation (structure layer), DLM panels (aerodynamic layer), collocation /
 * load points, and displacement fields supplied by the caller (structural mode or aeroelastic eigenvector).
 * Conventions: x aft, y outboard, z up (SI). Displacement shown = Re[w e^{i theta}] scaled for display only. */
(function (root) {
  "use strict";

  function Viewport(canvas, opts) {
    this.c = canvas;
    this.ctx = canvas.getContext("2d");
    this.opts = opts || {};
    this.cam = { yaw: -0.55, pitch: 0.5, zoom: 1.0, panX: 0, panY: 0, persp: false };
    this.geom = null;
    this.field = null;          // {pts: Float64Array|null, nodes: Float64Array|null, label}
    this.layers = { structure: true, points: true, aero: true, colloc: false, loads: false, undeformed: true, constrained: true, axes: true };
    this.colorBy = "w";         // "w" | "flat"
    this.paint = null;          // M12: {panel(i) -> css|null, tri(i) -> css|null, legend(ctx, W, H, T)} from GUI.post (physical values)
    this.selection = null;
    this.onSelect = null;
    this._drag = null;
    this._hits = { pts: [], panels: [] };
    this._bind();
  }

  Viewport.prototype.setGeometry = function (g) {
    this.geom = g; this._hits = { pts: [], panels: [] };         // M14: no pick of the previous run
    if (!g) { this.field = null; this.selection = null; this.draw(); return; }   // M10.3a: cleared while a run loads
    const P = g.interface.xyz, N = g.aero.nodes;
    let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const p of P.concat(N)) for (let i = 0; i < 3; i++) { lo[i] = Math.min(lo[i], p[i]); hi[i] = Math.max(hi[i], p[i]); }
    this.center = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])]; this.center0 = this.center.slice();
    this.extent = Math.max(hi[0] - lo[0], hi[1] - lo[1], 1e-9);
    this.span = hi[1] - lo[1];
    this.outline = planformOutline(g);
    this.selection = null;
    this.draw();
  };

  Viewport.prototype.setField = function (f) { this.field = f; this.draw(); };

  Viewport.prototype.preset = function (name) {
    // M13: the same standard views as the FE scene (iso, top, bottom, front, back, left = root side, right = tip side)
    const P = (root.GUI.Scene && root.GUI.Scene.VIEWS || {})[name] ||
      { iso: [-0.55, 0.5], top: [0, Math.PI / 2 - 1e-3], front: [Math.PI / 2, 0.02], side: [0, 0.02] }[name];
    if (P) { this.cam.yaw = P[0]; this.cam.pitch = P[1]; this.cam.panX = 0; this.cam.panY = 0; this.cam.zoom = 1; this.recenter(); this.draw(); }
  };
  Viewport.prototype.recenter = function () { if (this.center0) this.center = this.center0.slice(); };
  Viewport.prototype.reset = function () { this.cam.persp = false; this.preset("iso"); };
  Viewport.prototype.orbitAbout = function (p) {
    // rotation centre := p, keeping p at its current screen position (no jump)
    if (!p || !this.geom) return false;
    const s = this._proj()(p);
    this.center = [p[0], p[1], p[2]];
    this.cam.panX = s[0] - this.c.clientWidth / 2; this.cam.panY = s[1] - this.c.clientHeight / 2;
    this.draw(); return true;
  };

  function planformOutline(g) {
    // outer boundary edges of the panel mesh (edges used by exactly one panel), drawn as the undeformed planform
    const cnt = new Map(), key = (a, b) => (a < b ? a + "," + b : b + "," + a);
    for (const q of g.aero.panels) for (let i = 0; i < 4; i++) { const k = key(q[i], q[(i + 1) % 4]); cnt.set(k, (cnt.get(k) || 0) + 1); }
    const edges = [];
    cnt.forEach((n, k) => { if (n === 1) edges.push(k.split(",").map(Number)); });
    return edges;
  }

  // M14: the numbers of _proj as the camera record of the WebGL2 renderer (same meaning as GUI.Scene._basis)
  Viewport.prototype._basis = function () {
    const W = this.c.clientWidth, H = this.c.clientHeight, cam = this.cam, cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    return { cy, sy, cp, sp, W, H, s: cam.zoom * 1.05 * Math.min(W, H) / this.extent, c0: this.center, px: cam.panX, py: cam.panY, persp: !!cam.persp,
             D: 2.2 * this.extent, dpr: window.devicePixelRatio || 1, view: [-cp * sy, -cp * cy, sp] };
  };
  Viewport.prototype._legacyCodes = function (T, vmax) {
    const d = this._disp(), g = this.geom, code = (v) => Math.round((Math.max(-1, Math.min(1, v / vmax)) + 1) * 127), n = d.nodes, p = d.pts;
    return { panel: n && Uint16Array.from(g.aero.panels, q => code(0.25 * (n[q[0]] + n[q[1]] + n[q[2]] + n[q[3]]))), tri: p && Uint16Array.from(g.interface.triangles, t => code((p[t[0]] + p[t[1]] + p[t[2]]) / 3)),
             lut: root.GUI.Scene.divergingLut(T), lutKey: "w|" + T.divNeg + T.divMid + T.divPos };
  };
  Viewport.prototype.snapshot = function () { this.draw(); return root.GUI.Scene.compose(this); };

  Viewport.prototype._proj = function () {
    const W = this.c.clientWidth, H = this.c.clientHeight, cam = this.cam;
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const s = cam.zoom * 1.05 * Math.min(W, H) / this.extent, c0 = this.center, D = 2.2 * this.extent, persp = !!cam.persp;
    // camera basis: screen-right r, screen-up u, depth d (towards viewer); M13: optional perspective (eye at D)
    return (p) => {
      const x = p[0] - c0[0], y = p[1] - c0[1], z = p[2] - c0[2];
      const xr = cy * x - sy * y, yr = sy * x + cy * y;          // rotate about z
      const up = sp * yr + cp * z, depth = -cp * yr + sp * z;   // tilt about screen-right (right-handed: r x u = d)
      let k = 1; if (persp) { const den = D - depth; k = D / (den > 0.05 * D ? den : 0.05 * D); }
      return [W / 2 + cam.panX + s * k * xr, H / 2 + cam.panY - s * k * up, depth];
    };
  };

  Viewport.prototype._disp = function () {
    // displacement arrays (z) for interface points and aero nodes; null = undeformed
    const f = this.field;
    if (!f) return { pts: null, nodes: null };
    return { pts: f.pts, nodes: f.nodes };
  };

  Viewport.prototype.draw = function () {
    const c = this.c, ctx = this.ctx, dpr = window.devicePixelRatio || 1;
    const W = c.clientWidth, H = c.clientHeight;
    if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const T = theme();
    ctx.fillStyle = T.bg; ctx.fillRect(0, 0, W, H);
    const g = this.geom, backend = W && H && root.GUI.render ? root.GUI.render.use(this) : null;      // M14
    this._gl = null;
    if (!g && backend) backend.clear();
    if (!g) { ctx.fillStyle = T.muted; ctx.font = "14px system-ui, Segoe UI, sans-serif"; ctx.fillText("Select a project in the model tree", 20, 30); return; }
    const pr = this._proj(), L = this.layers, d = this._disp();
    const P = g.interface.xyz, N = g.aero.nodes;
    const pz = (i) => [P[i][0], P[i][1], P[i][2] + (d.pts ? d.pts[i] : 0)];
    const nz = (i) => [N[i][0], N[i][1], N[i][2] + (d.nodes ? d.nodes[i] : 0)];
    const PP = P.map((_, i) => pr(pz(i))), NN = N.map((_, i) => pr(nz(i)));
    let vmax = 0;
    if (d.nodes) for (const v of d.nodes) vmax = Math.max(vmax, Math.abs(v));
    if (d.pts) for (const v of d.pts) vmax = Math.max(vmax, Math.abs(v));
    vmax = vmax || 1;
    const PT = this.paint;
    const colored = !PT && this.colorBy === "w" && (d.nodes || d.pts);
    if (backend) {
      try { backend.paint(this, this._basis(), T, !!colored, vmax); this._gl = backend; ctx.clearRect(0, 0, W, H); }
      catch (e) { root.GUI.render.failed(this, e); }             // this frame is drawn below with Canvas 2D
    }
    const gl = !!this._gl;
    const polys = [];
    if (gl) { /* surfaces, lines and markers are drawn by gl_scene.js */ }
    else if (L.aero) g.aero.panels.forEach((q, i) => {
      const pts = q.map(k => NN[k]);
      const wv = d.nodes ? 0.25 * (d.nodes[q[0]] + d.nodes[q[1]] + d.nodes[q[2]] + d.nodes[q[3]]) : 0;
      polys.push({ pts, depth: (pts[0][2] + pts[1][2] + pts[2][2] + pts[3][2]) / 4, kind: "aero", i, w: wv });
    });
    if (L.structure && !gl) g.interface.triangles.forEach((t, i) => {
      const pts = t.map(k => PP[k]);
      const wv = d.pts ? (d.pts[t[0]] + d.pts[t[1]] + d.pts[t[2]]) / 3 : 0;
      polys.push({ pts, depth: (pts[0][2] + pts[1][2] + pts[2][2]) / 3 + 1e-6, kind: "struct", i, w: wv });
    });
    polys.sort((a, b) => a.depth - b.depth);
    this._hits.panels = [];
    for (const p of polys) {
      ctx.beginPath(); ctx.moveTo(p.pts[0][0], p.pts[0][1]);
      for (let k = 1; k < p.pts.length; k++) ctx.lineTo(p.pts[k][0], p.pts[k][1]);
      ctx.closePath();
      if (p.kind === "aero") {
        if (PT && PT.panel) { const c = PT.panel(p.i); ctx.fillStyle = c || T.aeroFill; ctx.fill(); }
        else if (PT && PT.tri) { /* interface-only field: panels unfilled so the structure colours show */ }
        else { ctx.fillStyle = colored ? diverging(p.w / vmax, T, 0.85) : T.aeroFill; ctx.fill(); }
        ctx.strokeStyle = T.aeroEdge; ctx.lineWidth = 0.5; ctx.stroke();
        this._hits.panels.push(p);
      } else {
        ctx.fillStyle = PT && PT.tri ? (PT.tri(p.i) || T.structFill) : colored && !L.aero ? diverging(p.w / vmax, T, 0.75) : T.structFill; ctx.fill();
        ctx.strokeStyle = T.structEdge; ctx.lineWidth = 0.8; ctx.stroke();
      }
    }
    if (!gl && L.undeformed && this.outline) {
      ctx.setLineDash([5, 4]); ctx.strokeStyle = T.undeformed; ctx.lineWidth = 1.1;
      ctx.beginPath();
      for (const [a, b] of this.outline) { const A = pr(N[a]), B = pr(N[b]); ctx.moveTo(A[0], A[1]); ctx.lineTo(B[0], B[1]); }
      ctx.stroke(); ctx.setLineDash([]);
    }
    if (!gl && L.colloc) dots(ctx, g.aero.collocation.map((p, i) => pr([p[0], p[1], p[2]])), 1.6, T.colloc);
    if (!gl && L.loads) dots(ctx, g.aero.load_points.map(p => pr([p[0], p[1], p[2]])), 1.6, T.loads);
    this._hits.pts = [];
    if (L.points) {
      PP.forEach((q, i) => {
        const con = g.interface.constrained[i];
        if (con && !L.constrained) return;
        this._hits.pts.push({ i, x: q[0], y: q[1], depth: q[2] });
        if (gl) return;
        ctx.beginPath();
        if (con) { ctx.rect(q[0] - 3.5, q[1] - 3.5, 7, 7); ctx.fillStyle = T.constrained; }
        else { ctx.arc(q[0], q[1], 2.6, 0, 2 * Math.PI); ctx.fillStyle = T.point; }
        ctx.fill(); ctx.strokeStyle = T.bg; ctx.lineWidth = 1.2; ctx.stroke();
      });
    }
    const s = this.selection;
    if (s && !gl) {
      ctx.strokeStyle = T.select; ctx.lineWidth = 2.2;
      if (s.kind === "point") { const q = PP[s.i]; ctx.beginPath(); ctx.arc(q[0], q[1], 8, 0, 2 * Math.PI); ctx.stroke(); }
      if (s.kind === "panel") { const q = g.aero.panels[s.i].map(k => NN[k]); ctx.beginPath(); ctx.moveTo(q[0][0], q[0][1]); q.slice(1).forEach(v => ctx.lineTo(v[0], v[1])); ctx.closePath(); ctx.stroke(); }
    }
    if (L.axes) axesGizmo(ctx, this.cam, W, H, T);
    if (this.cam.persp) { ctx.font = "11.5px system-ui, Segoe UI, sans-serif"; ctx.fillStyle = T.warning; ctx.fillText("perspective", 12, H - 28); }
    if (PT && PT.legend) PT.legend(ctx, W, H, T);
    else if (colored) colorBar(ctx, W, H, T);
  };

  function dots(ctx, pts, r, col) {
    ctx.fillStyle = col;
    for (const q of pts) { ctx.beginPath(); ctx.arc(q[0], q[1], r, 0, 2 * Math.PI); ctx.fill(); }
  }

  function axesGizmo(ctx, cam, W, H, T) {
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const o = [46, H - 46], L = 30;
    const ax = [["x", [1, 0, 0]], ["y", [0, 1, 0]], ["z", [0, 0, 1]]];
    ctx.font = "11px system-ui, Segoe UI, sans-serif";
    for (const [n, v] of ax) {
      const xr = cy * v[0] - sy * v[1], yr = sy * v[0] + cy * v[1], up = sp * yr + cp * v[2];
      ctx.strokeStyle = T.muted; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(o[0] + L * xr, o[1] - L * up); ctx.stroke();
      ctx.fillStyle = T.text; ctx.fillText(n, o[0] + (L + 7) * xr - 3, o[1] - (L + 7) * up + 4);
    }
  }

  function colorBar(ctx, W, H, T) {
    const x0 = W - 150, y0 = H - 30, w = 120;
    for (let i = 0; i < w; i++) { ctx.fillStyle = diverging(2 * i / (w - 1) - 1, T, 1); ctx.fillRect(x0 + i, y0, 1, 8); }
    ctx.fillStyle = T.muted; ctx.font = "11px system-ui, Segoe UI, sans-serif";
    ctx.fillText("-|w|max", x0 - 2, y0 - 4); ctx.fillText("0", x0 + w / 2 - 3, y0 - 4); ctx.fillText("+|w|max", x0 + w - 40, y0 - 4);
    ctx.fillText("w (z up), display", x0, y0 + 21);
  }

  function hexRgb(h) { const n = parseInt(h.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }
  function diverging(t, T, a) {
    // blue (-) <-> neutral gray (0) <-> red (+); validated reference diverging pair
    t = Math.max(-1, Math.min(1, t));
    const mid = hexRgb(T.divMid), end = hexRgb(t < 0 ? T.divNeg : T.divPos), u = Math.abs(t);
    const c = mid.map((m, i) => Math.round(m + (end[i] - m) * u));
    return `rgba(${c[0]},${c[1]},${c[2]},${a})`;
  }

  function theme() {
    const cs = getComputedStyle(document.documentElement), v = n => cs.getPropertyValue(n).trim();
    return { bg: v("--surface-1"), text: v("--text-primary"), muted: v("--text-secondary"), aeroFill: v("--aero-fill"),
      aeroEdge: v("--aero-edge"), structFill: v("--struct-fill"), structEdge: v("--struct-edge"), point: v("--struct-point"),
      constrained: v("--constrained"), colloc: v("--colloc"), loads: v("--loads"), undeformed: v("--undeformed"),
      select: v("--select"), divNeg: v("--div-neg"), divPos: v("--div-pos"), divMid: v("--div-mid"), warning: v("--warning") };
  }

  Viewport.prototype._bind = function () {
    const c = this.c;
    c.addEventListener("contextmenu", e => e.preventDefault());
    c.addEventListener("pointerdown", e => {
      try { c.setPointerCapture(e.pointerId); } catch (err) { /* synthetic events (tests) */ }
      this._drag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, pan: e.button === 2 || e.shiftKey || e.button === 1 };
    });
    c.addEventListener("pointermove", e => {
      const d = this._drag; if (!d) return;
      const dx = e.clientX - d.x, dy = e.clientY - d.y; d.x = e.clientX; d.y = e.clientY; if (Math.hypot(d.x - d.x0, d.y - d.y0) >= 4) d.moved = true;      // also when it ends where it began
      if (d.pan) { this.cam.panX += dx; this.cam.panY += dy; }
      else { this.cam.yaw += 0.008 * dx; this.cam.pitch = Math.max(-1.55, Math.min(1.55, this.cam.pitch + 0.008 * dy)); }
      if (!this._pending) { this._pending = true; requestAnimationFrame(() => { this._pending = false; this.draw(); }); }   // M13: one draw per frame
    });
    c.addEventListener("pointerup", e => {
      const d = this._drag; this._drag = null;
      if (!d || d.moved || Math.hypot(e.clientX - d.x0, e.clientY - d.y0) >= 4) { if (d && this.onUserCamera) this.onUserCamera(); return; }   // M17 OI-89
      const r = c.getBoundingClientRect();
      if (e.button === 0 && this.onLegend && this.onLegend(e.clientX - r.left, e.clientY - r.top)) return;       // M14.1: legend_edit.js
      this._pick(e);
    });
    c.addEventListener("wheel", e => {
      e.preventDefault();
      const r = c.getBoundingClientRect(), mx = e.clientX - r.left - c.clientWidth / 2, my = e.clientY - r.top - c.clientHeight / 2;
      const f = Math.exp(-0.0015 * e.deltaY), z0 = this.cam.zoom, z1 = Math.max(0.2, Math.min(30, z0 * f)), k = z1 / z0;
      this.cam.panX = mx - k * (mx - this.cam.panX); this.cam.panY = my - k * (my - this.cam.panY); this.cam.zoom = z1;
      this.draw(); if (this.onUserCamera) this.onUserCamera();                       // M17 OI-89: a deliberate camera move
    }, { passive: false });
    new ResizeObserver(() => this.draw()).observe(c);
  };

  Viewport.prototype._pick = function (e) {
    const r = this.c.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    let best = null;
    for (const h of this._hits.pts) {
      const dd = Math.hypot(h.x - x, h.y - y);
      if (dd < 9 && (!best || dd < best.d)) best = { kind: "point", i: h.i, d: dd };
    }
    if (!best && this._gl) {                          // M14: front-most panel of the displayed frame
      try { const i = this._gl.panelAt(x, y); if (i >= 0) best = { kind: "panel", i }; }
      catch (err) { root.GUI.render.failed(this, err); this.draw(); }
    }
    if (!best && !this._gl) {
      let top = null;
      for (const p of this._hits.panels) if (inPoly(x, y, p.pts) && (!top || p.depth > top.depth)) top = p;
      if (top) best = { kind: "panel", i: top.i };
    }
    this.selection = best;
    this.draw();
    if (this.onSelect) this.onSelect(best);
  };

  function inPoly(x, y, pts) {
    let ins = false;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const a = pts[i], b = pts[j];
      if ((a[1] > y) !== (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) ins = !ins;
    }
    return ins;
  }

  root.GUI = root.GUI || {};
  root.GUI.Viewport = Viewport;
})(window);
