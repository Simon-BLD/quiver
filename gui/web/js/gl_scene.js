/* M14: GUI.Scene and GUI.Viewport on the WebGL2 renderer (docs/m14_preregistration.md section 2).
 * Only geometry, layers and identifiers: field values, ranges and colour codes come from post.js / colormap.js, the
 * projection, display factor, hidden sets and selection from the scene; both backends read the same objects.
 *   FE face f     9 vertices = its 8 deck nodes + the serendipity centre (-1/4 sum corners + 1/2 sum midsides), 8 triangles
 *                 (centre, q, q + 1), q = 0..7; every vertex carries f, so the identifier pass returns f (-> faceElem, faceLocal)
 *   panel p       4 vertices, 2 triangles (0 1 2) (0 2 3), every vertex carries p
 * Layers: opaque surfaces (depth test) | panels with a field over an FE surface ("front": own depth range) | lines |
 * translucent fills (after the opaque ones, no depth write, sorted by centroid depth) | markers and selection on top.
 * Limitation: translucent faces that intersect each other, and the translucent FE faces against the panel fill (panels first), can still be blended in the wrong order. */
(function (root) {
  "use strict";
  const EPS_PANEL = 1e-4, EPS_LINE = 2e-4, EPS_NODE = 2e-3;        // coplanar layers: shift towards the viewer [model extents]
  const HEX20 = [[0, 8, 1], [1, 9, 2], [2, 10, 3], [3, 11, 0], [4, 12, 5], [5, 13, 6], [6, 14, 7], [7, 15, 4], [0, 16, 4], [1, 17, 5], [2, 18, 6], [3, 19, 7]];
  const QUAD8 = [[0, 4, 1], [1, 5, 2], [2, 6, 3], [3, 7, 0]];
  const colours = new Map();
  function rgba(css) {                                              // "#rgb", "#rrggbb", "rgb()", "rgba()" -> [0..1] x 4
    let c = colours.get(css); if (c) return c;
    const s = String(css).trim(), m = /^rgba?\(([^)]+)\)$/.exec(s);
    if (m) { const v = m[1].split(/[\s,\/]+/).map(Number); c = [v[0] / 255, v[1] / 255, v[2] / 255, v.length > 3 ? v[3] : 1]; }
    else { let h = s.replace("#", ""); if (h.length === 3) h = h.replace(/./g, "$&$&"); const n = parseInt(h, 16); c = isFinite(n) ? [(n >> 16 & 255) / 255, (n >> 8 & 255) / 255, (n & 255) / 255, 1] : [0.5, 0.5, 0.5, 1]; }
    colours.set(css, c); return c;
  }

  // ---------------------------------------------------------------------------------------------- geometry
  // 9 x 3 values per face from nodal values (n x 3); corners = even, midsides = odd ring positions
  function faceVertices(ring, nf, V, off) {
    const out = new Float32Array(27 * nf), o = off || [0, 0, 0];
    for (let f = 0; f < nf; f++) for (let c = 0; c < 3; c++) {
      let mid = 0;
      for (let q = 0; q < 8; q++) { const v = V[3 * ring[8 * f + q] + c] - o[c]; out[27 * f + 3 * q + c] = v; mid += q & 1 ? 0.5 * v : -0.25 * v; }
      out[27 * f + 24 + c] = mid;
    }
    return out;
  }
  function faceIndex(list) {
    const ix = new Uint32Array(24 * list.length); let m = 0;
    for (const f of list) for (let q = 0; q < 8; q++) { ix[m++] = 9 * f + 8; ix[m++] = 9 * f + q; ix[m++] = 9 * f + (q + 1) % 8; }
    return ix;
  }
  function polyVertices(polys, n, get) {
    const out = new Float32Array(3 * n * polys.length); let m = 0;
    for (const p of polys) for (let q = 0; q < n; q++) { const v = get(p[q]); out[m++] = v[0]; out[m++] = v[1]; out[m++] = v[2]; }
    return out;
  }
  function polyIndex(list, n) {
    const ix = new Uint32Array(3 * (n - 2) * list.length); let m = 0;
    for (const p of list) for (let q = 1; q < n - 1; q++) { ix[m++] = n * p; ix[m++] = n * p + q; ix[m++] = n * p + q + 1; }
    return ix;
  }
  function prims(count, per) { const a = new Uint32Array(count * per); for (let i = 0; i < a.length; i++) a[i] = Math.floor(i / per); return a; }
  function faceNormals(F) { const n = new Float32Array(27 * F.nf); for (let f = 0; f < F.nf; f++) for (let q = 0; q < 9; q++) for (let c = 0; c < 3; c++) n[27 * f + 3 * q + c] = F.faceNrm[3 * f + c]; return n; }
  // 0..1: how far the edges of a mesh can be shown. Mean distance of the lines on screen = root of the mean projected cell
  // area [css px]; below `lo` they would cover the surface and its colours (Canvas 2D has the same kind of limit per face)
  function edgeFade(area, view, s, lo, hi) {
    let a = 0; const n = area.length / 3;
    for (let i = 0; i < n; i++) a += Math.abs(area[3 * i] * view[0] + area[3 * i + 1] * view[1] + area[3 * i + 2] * view[2]);
    const t = Math.max(0, Math.min(1, (s * Math.sqrt(a / Math.max(1, n)) - lo) / (hi - lo))); return t * t * (3 - 2 * t);
  }
  function panelAreas(A) {                                           // vector areas (half the cross product of the diagonals)
    const o = new Float32Array(3 * A.panels.length);
    A.panels.forEach((q, i) => { const [a, b, c, d] = q.map(j => A.nodes[j]), u = [0, 1, 2].map(k => c[k] - a[k]), v = [0, 1, 2].map(k => d[k] - b[k]);
      o[3 * i] = 0.5 * (u[1] * v[2] - u[2] * v[1]); o[3 * i + 1] = 0.5 * (u[2] * v[0] - u[0] * v[2]); o[3 * i + 2] = 0.5 * (u[0] * v[1] - u[1] * v[0]); });
    return o;
  }
  const faded = (css, f) => { const c = rgba(css); return [c[0], c[1], c[2], c[3] * f]; };
  function elemPairs(fam, el, out) { for (const t of fam === "hex20" ? HEX20 : QUAD8) out.push(el[t[0]], el[t[1]], el[t[1]], el[t[2]]); }
  function unique(pairs) {                                           // each undirected segment once; flat [a, b, a, b, ...]
    const seen = new Set(), out = [];
    for (let i = 0; i < pairs.length; i += 2) { const a = pairs[i], b = pairs[i + 1], k = a < b ? a * 67108864 + b : b * 67108864 + a; if (!seen.has(k)) { seen.add(k); out.push(a, b); } }
    return out;
  }
  // 9 floats (x, Re u, Im u) per point i of the list: line ends (two per segment) or markers; pos / re / im write (i, array, offset)
  function records(list, pos, re, im) {
    const s = new Float32Array(9 * list.length);
    for (let i = 0; i < list.length; i++) { pos(list[i], s, 9 * i); if (re) re(list[i], s, 9 * i + 3); if (im) im(list[i], s, 9 * i + 6); }
    return s;
  }
  const flat3 = (V, o) => (i, s, j) => { s[j] = V[3 * i] - o[0]; s[j + 1] = V[3 * i + 1] - o[1]; s[j + 2] = V[3 * i + 2] - o[2]; };
  const list3 = (P, o) => (i, s, j) => { const p = P[i]; s[j] = p[0] - o[0]; s[j + 1] = p[1] - o[1]; s[j + 2] = p[2] - o[2]; };
  const zOnly = (z) => z && ((i, s, j) => { s[j + 2] = z[i]; });
  const range = (n) => Array.from({ length: n }, (_, i) => i);
  const ZERO = [0, 0, 0];

  function camera(B, origin, radius) {                               // the rows of GUI.Scene.proj
    return { W: B.W, H: B.H, dpr: B.dpr, s: B.s, px: B.px, py: B.py, persp: B.persp, D: B.D, R: radius, view: B.view,
             right: [B.cy, -B.sy, 0], up: [B.sp * B.sy, B.sp * B.cy, B.cp], depth: [-B.cp * B.sy, -B.cp * B.cy, B.sp],
             cen: [B.c0[0] - origin[0], B.c0[1] - origin[1], B.c0[2] - origin[2]] };
  }
  function boxOf(lists) {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const P of lists) for (const p of P) for (let c = 0; c < 3; c++) { if (p[c] < lo[c]) lo[c] = p[c]; if (p[c] > hi[c]) hi[c] = p[c]; }
    return { lo, hi, origin: lo.map((v, c) => 0.5 * (v + hi[c])) };
  }
  function radiusAbout(box, c0, extra) {
    let r = 0;
    for (const x of [box.lo[0], box.hi[0]]) for (const y of [box.lo[1], box.hi[1]]) for (const z of [box.lo[2], box.hi[2]]) r = Math.max(r, Math.hypot(x - c0[0], y - c0[1], z - c0[2]));
    return 1.05 * (r + extra) + 1e-12;
  }

  // ---------------------------------------------------------------------------------------------- common part
  function Base(renderer) { this.r = renderer; this.o = {}; this.k = {}; this.frame = null; }
  // rebuild object `name` only when one of its inputs (compared by identity / value) changed
  Base.prototype._when = function (name, key, build) {
    const old = this.k[name];
    if (old && old.length === key.length && old.every((v, i) => v === key[i])) return this.o[name];
    const before = this.o[name], o = build(before);
    if (before && before !== o) this.r.free(before);
    this.o[name] = o; this.k[name] = key; return o;
  };
  Base.prototype.clear = function () { for (const n in this.o) this.r.free(this.o[n]); this.o = {}; this.k = {}; this.frame = null; this.fem = this.aero = this.geom = undefined; };
  Base.prototype._codes = function (o, codes) { if (codes && o.codesOf !== codes) { this.r.setCodes(o, codes); o.codesOf = codes; } };
  Base.prototype._points = function (name, key, list, rec, opt) {
    this.r.drawPoints(this.frame.cam, this._when(name, key, (old) => this.r.points(records(list(), ...rec), old)), opt);
  };
  Base.prototype._lines = function (name, key, pairs, rec, opt) {
    this.r.drawLines(this.frame.cam, this._when(name, key, (old) => this.r.lines(records(pairs(), ...rec), old)), opt);
  };

  // ---------------------------------------------------------------------------------------------- GUI.Scene
  function SceneGL(renderer) { Base.call(this, renderer); }
  SceneGL.prototype = Object.create(Base.prototype);

  SceneGL.prototype.paint = function (sc, B, T) {
    const r = this.r, F = sc.fem, A = sc.aero, L = sc.layers, PT = sc.paint, d = sc._d, w = sc._w, ext = sc.extent;
    if (this.fem !== F || this.aero !== A) {                        // another model: nothing of the previous one stays on the GPU
      this.clear(); this.fem = F; this.aero = A; this.visRev = 0;
      const X = []; if (F) for (let i = 0; i < F.n; i++) X.push([F.xyz[3 * i], F.xyz[3 * i + 1], F.xyz[3 * i + 2]]);
      this.box = boxOf([X, A ? A.nodes : []]);
    }
    const O = this.box.origin, kk = sc._dispPair(), K = [kk[0], kk[1]], KW = [kk[2], kk[3]];
    const cam = camera(B, O, radiusAbout(this.box, B.c0, Math.abs(sc.scale) * 0.12 * ext + 0.05 * ext));
    this.frame = { cam, K, KW, faces: null, panels: null };
    r.begin(Math.round(B.W * B.dpr), Math.round(B.H * B.dpr), rgba(T.bg));
    const faceMode = !!(F && L.fem && sc.style !== "wireframe"), through = !(sc.style === "surface" && sc.opacity >= 0.9);
    const moved = K[0] !== 0 || K[1] !== 0 || KW[0] !== 0 || KW[1] !== 0;
    const codes = PT ? PT.codes : sc.colorByW && moved ? sc._legacyCodes(T) : null;
    if (codes && codes.lut) r.setLut(codes.lut, codes.lutKey);
    const fe = F ? [flat3(F.xyz, O), d && flat3(d.re, ZERO), d && d.im && flat3(d.im, ZERO)] : null, dk = d ? [d.re, d.im, d.rev] : [null];
    const ae = A ? [list3(A.nodes, O), w && zOnly(w.re), w && w.im && zOnly(w.im)] : null, wk = w ? [w.re, w.im, w.rev] : [null];

    // ---- FE faces
    let surf = null, vis = null;
    if (F) {
      vis = sc._faceVisible(); this.visRev = F.visRev;
    }
    if (faceMode) {
      surf = this._when("faces", [F.ring], () => r.surface({ pos: faceVertices(F.ring, F.nf, F.xyz, O), nrm: faceNormals(F), prim: prims(F.nf, 9), idx: new Uint32Array(0) }));
      if (surf.dispOf !== (d && d.rev)) { r.setDisp(surf, d ? faceVertices(F.ring, F.nf, d.re) : null, d && d.im ? faceVertices(F.ring, F.nf, d.im) : null); surf.dispOf = d && d.rev; }
      if (through) { r.setIndex(surf, faceIndex(this._sorted(F, d, K, cam, vis))); surf.idxOf = null; }          // translucent: far first
      else if (surf.idxOf !== this.visRev) { r.setIndex(surf, faceIndex(range(F.nf).filter(f => vis[f]))); surf.idxOf = this.visRev; }
      const fc = codes && codes.face; this._codes(surf, fc);
      const a = !through ? 1 : sc.style === "transparent" ? (fc ? (PT ? 0.95 : 0.3) : 0.16) : sc.opacity * (fc ? 0.95 : 0.92), c = T.femRgb;
      surf.look = { k: K, codes: !!fc, shade: true, color: [c[0] / 255, c[1] / 255, c[2] / 255, a], blend: through };
      if (!through) r.drawSurface(cam, surf, surf.look);
      this.frame.faces = surf;
    }
    // ---- DLM panels
    const hp = sc.hiddenPanels, hk = hp.size ? Array.from(hp).join() : "", onTop = !!(A && L.aero && faceMode && PT && PT.values && PT.values.panel && !PT.face);
    const over = onTop && !through, pl = onTop ? "front" : "base", shown = () => range(A.panels.length).filter(i => !hp.has(i)), faint = !!(PT && PT.face && !PT.panel);
    let pan = null, fill = null, panLook = null;
    if (A && L.aero) {
      const at = (i) => { const p = A.nodes[i]; return [p[0] - O[0], p[1] - O[1], p[2] - O[2]]; };
      pan = this._when("panels", [A, hk], () => r.surface({ pos: polyVertices(A.panels, 4, at), prim: prims(A.panels.length, 4), idx: polyIndex(shown(), 4) }));
      if (pan.dispOf !== (w && w.rev)) { r.setDisp(pan, w ? polyVertices(A.panels, 4, i => [0, 0, w.re[i]]) : null, w && w.im ? polyVertices(A.panels, 4, i => [0, 0, w.im[i]]) : null); pan.dispOf = w && w.rev; }
      const pc = codes && codes.panel; this._codes(pan, pc);
      if (pc) panLook = { k: KW, codes: true, layer: pl, bias: EPS_PANEL * ext, keep: over };
      else if (!faint) fill = { k: KW, color: rgba(T.aeroFill), layer: pl, bias: EPS_PANEL * ext, blend: true };
      this.frame.panels = pan;
    }
    // ---- lines on the surfaces (on translucent ones: after them)
    let edges = null;
    if (F && L.fem && (sc.style === "wireframe" || L.femEdges)) {
      const wire = sc.style === "wireframe", field = PT && PT.face;
      const pairs = () => {
        const p = [];
        if (!wire) { for (let f = 0; f < F.nf; f++) if (vis[f]) for (let q = 0; q < 8; q++) p.push(F.ring[8 * f + q], F.ring[8 * f + (q + 1) % 8]); }
        else if (!sc.hiddenElems.size && !F.clipped) for (let i = 0; i < F.edgeBuf.length; i += 3) p.push(F.edgeBuf[i], F.edgeBuf[i + 1], F.edgeBuf[i + 1], F.edgeBuf[i + 2]);
        else F.conn.forEach((cn, fk) => cn.forEach((el, j) => { if (!sc._elemGone(F.famIds[fk][j])) elemPairs(F.families[fk], el, p); }));
        return unique(p);
      };
      // edges fade out where the mesh is too fine on screen to show them (they would hide the surface)
      edges = () => this._lines("edges", [F.ring, this.visRev, wire, wire ? sc._goneRev() : 0, ...dk], pairs, fe,
                  { k: K, color: faded(T.femEdge, wire ? 1 : edgeFade(F.faceArea, B.view, B.s, field ? 3 : 2, field ? 9 : 6)), width: wire ? 0.7 : field ? 0.6 : 1.1, bias: EPS_LINE * ext });
    }
    // ---- FE node markers: hidden behind an opaque surface, else on top
    const markers = () => {
      if (!F || !(L.femNodes || L.constrained)) return;
      const nk = [F.ring, this.visRev, L.interior ? sc._goneRev() : 0, ...dk], look = { k: K, layer: !faceMode || through ? "top" : "base", bias: EPS_NODE * ext, mark: over };
      const which = (test) => () => { const ok = sc._pickable(); return range(F.n).filter(i => ok[i] && test(i)); };
      const put = (name, test, o) => this._points(name, nk, which(test), fe, Object.assign(o, look));
      if (L.femNodes) {
        put("nodesC", i => F.kind[i] === 0, { shape: "square", size: 4.6, color: rgba(T.feCorner) });
        put("nodesX", i => F.kind[i] > 1, { shape: "square", size: 4.6, color: rgba(T.critical) });
        if (L.midside) put("nodesM", i => F.kind[i] === 1, { shape: "ring", size: 7, line: 1.5, color: rgba(T.feMid) });
      }
      if (L.constrained) put("nodesF", i => F.constrained[i], { shape: "square", size: 5.2, color: rgba(T.constrained) });
    };
    // Field panels over an opaque mesh: edges and node markers are tested against the FE surface alone; the panels then leave the
    // visible markers free. Otherwise everything opaque first, then the lines on it.
    const solid = surf && !through ? [[surf, surf.look]] : [];
    if (over) { r.relief(cam, solid); if (edges) edges(); edges = null; markers(); }
    if (panLook) { r.drawSurface(cam, pan, panLook); solid.push([pan, panLook]); }
    if (solid.length) r.relief(cam, solid);
    if (edges && !(surf && through)) { edges(); edges = null; }
    if (pan) {
      if (!pan.areas) pan.areas = panelAreas(A);
      const pairs = () => unique(shown().flatMap(i => { const q = A.panels[i]; return [q[0], q[1], q[1], q[2], q[2], q[3], q[3], q[0]]; }));
      this._lines("panelEdges", [A, hk, ...wk], pairs, ae, { k: KW, color: faded(T.aeroEdge, (faint ? 0.18 : 1) * edgeFade(pan.areas, B.view, B.s, 2, 8)), width: faint ? 0.5 : 0.7, layer: pl, keep: over, bias: (EPS_PANEL + EPS_LINE) * ext });
    }
    // ---- translucent fills
    if (L.refPlane && A && A.reference_plane) this._refPlane(sc, cam, T, O);
    if (pan && fill) r.drawSurface(cam, pan, fill);
    if (surf && through) r.drawSurface(cam, surf, surf.look);
    if (edges) edges();
    const top = (o) => Object.assign({ layer: "top" }, o);
    if (F && moved && L.undeformed) this._lines("outline", [F.ring, this.visRev], () => Array.from(sc._outlineEdges()), [fe[0]], top({ color: rgba(T.undeformed), width: 1, dash: [5, 4] }));
    if (!over) markers();
    // ---- markers on top by rule (they lie inside a solid or on the mid-surface)
    const bg = rgba(T.bg), NEW = {};                                 // key NEW: rebuilt at every draw (few entities)
    if (F && L.iface && sc.ifacePreview) this._points("preview", [sc.ifacePreview, ...dk], () => Array.from(sc.ifacePreview), fe, top({ k: K, size: 7.4, color: rgba(T.iface), border: bg }));
    if (sc.iface && L.ifacePts) {
      const I = sc.iface, con = (i) => !!(I.constrained && I.constrained[i]), n = I.xyz.length;
      const rec = [(i, s, j) => { const p = I.xyz[i]; s[j] = p[0] - O[0]; s[j + 1] = p[1] - O[1]; s[j + 2] = p[2] - O[2] + (I.w ? kk[4] * I.w[i] : 0); }];
      this._points("ifaceA", [NEW], () => range(n).filter(i => !con(i)), rec, top({ size: 7.4, color: rgba(T.iface), border: bg }));
      this._points("ifaceB", [NEW], () => range(n).filter(con), rec, top({ size: 7.4, color: rgba(T.constrained), border: bg }));
      if (sc.selPoints.size) this._points("selPts", [NEW], () => Array.from(sc.selPoints).filter(i => i < n), rec, top({ shape: "ring", size: 14, line: 2, color: rgba(T.select) }));
    }
    const fixed = (name, P, o, pan) => this._points(name, [P, pan ? hk : ""], () => range(P.length).filter(i => !pan || !hp.has(i)), [list3(P, O)], top(o));
    if (sc.coupling && L.virtual && sc.coupling.virtual) fixed("virtual", sc.coupling.virtual, { shape: "cross", size: 6, line: 1.2, color: rgba(T.virtual) });
    if (A && L.loads) fixed("loads", A.load_points, { size: 3.6, color: rgba(T.loads) }, true);
    if (A && L.colloc) fixed("colloc", A.collocation, { size: 3.6, color: rgba(T.colloc) }, true);
    if (A && L.normals && A.normals) {
      const n = A.collocation.length, ln = 0.035 * ext, P = A.collocation.concat(A.collocation.map((p, i) => p.map((v, c) => v + ln * A.normals[i][c])));
      this._lines("normals", [A, ext, hk], () => range(n).filter(i => !hp.has(i)).flatMap(i => [i, n + i]), [list3(P, O)], top({ color: rgba(T.normal), width: 1 }));
    }
    // ---- selection (always visible)
    const S = rgba(T.select), goneK = F && (sc.hiddenElems.size || F.clipped) ? sc._goneRev() : 0;
    if (A && sc.selPanels.size)
      this._lines("selPanels", [NEW], () => Array.from(sc.selPanels).filter(i => A.panels[i] && !hp.has(i)).flatMap(i => { const q = A.panels[i]; return [q[0], q[1], q[1], q[2], q[2], q[3], q[3], q[0]]; }), ae, top({ k: KW, color: S, width: 2.4 }));
    if (F && sc.selElems.size)
      this._lines("selElems", [sc._setRev("elems", sc.selElems), goneK, ...dk], () => { const p = []; for (const id of sc._shownElems()) { const ix = F.elemIndex.get(id); elemPairs(F.families[ix[0]], F.conn[ix[0]][ix[1]], p); } return unique(p); }, fe, top({ k: K, color: S, width: 2.2 }));
    if (F && sc.selFace && sc.selFace.f < F.nf && vis[sc.selFace.f]) {
      const ring = F.ring.slice(8 * sc.selFace.f, 8 * sc.selFace.f + 8);
      const o = this._when("selFace", [F.ring, sc.selFace.f, ...dk], () => { const s = r.surface({ pos: faceVertices(ring, 1, F.xyz, O), prim: prims(1, 9), idx: faceIndex([0]) }); r.setDisp(s, d ? faceVertices(ring, 1, d.re) : null, d && d.im ? faceVertices(ring, 1, d.im) : null); return s; });
      r.drawSurface(cam, o, top({ k: K, color: [S[0], S[1], S[2], 0.25] }));
      this._lines("selFaceEdge", [F.ring, sc.selFace.f, ...dk], () => range(8).flatMap(q => [ring[q], ring[(q + 1) % 8]]), fe, top({ k: K, color: S, width: 2.6 }));
    }
    if (F && sc.selNodes.size) this._points("selNodes", [sc._setRev("nodes", sc.selNodes), goneK, ...dk], () => sc._shownNodes().map(id => F.idIndex.get(id)), fe, top({ k: K, shape: "ring", size: 13, line: 2, color: S }));
    r.check("drawing the view");
  };
  // visible faces by the depth of their mean displayed node position, far first (the order of the Canvas renderer)
  SceneGL.prototype._sorted = function (F, d, K, cam, vis) {
    const D = cam.depth, z = new Float64Array(F.nf), l = [], X = F.xyz;
    for (let f = 0; f < F.nf; f++) {
      if (!vis[f]) continue; let s = 0;
      for (let q = 0; q < 8; q++) { const j = 3 * F.ring[8 * f + q]; for (let c = 0; c < 3; c++) s += D[c] * (X[j + c] + (d ? K[0] * d.re[j + c] + (d.im ? K[1] * d.im[j + c] : 0) : 0)); }
      z[f] = s; l.push(f);
    }
    return l.sort((a, b) => z[a] - z[b]);
  };
  SceneGL.prototype._refPlane = function (sc, cam, T, O) {
    const z = sc.aero.reference_plane.z_m, m = 0.05 * sc.extent, { lo, hi } = this.box;
    const P = [[lo[0] - m, lo[1] - m, z], [hi[0] + m, lo[1] - m, z], [hi[0] + m, hi[1] + m, z], [lo[0] - m, hi[1] + m, z]];
    const o = this._when("plane", [sc.aero, sc.extent], () => this.r.surface({ pos: Float32Array.from(P.flatMap(p => [p[0] - O[0], p[1] - O[1], p[2] - O[2]])), prim: prims(1, 4), idx: polyIndex([0], 4) }));
    this.r.drawSurface(cam, o, { color: rgba(T.plane), blend: true });
    this._lines("planeEdge", [sc.aero, sc.extent], () => [0, 1, 1, 2, 2, 3, 3, 0], [list3(P, O)], { color: rgba(T.planeEdge), width: 1, dash: [3, 3] });
  };
  // identifiers of the displayed frame at (x, y) [css px]: FE face index / panel index, -1 = none
  SceneGL.prototype.faceAt = function (x, y) { const f = this.frame; return f && f.faces ? this.r.pick(f.cam, x, y, f.faces, f.K) : -1; };
  SceneGL.prototype.panelAt = function (x, y) { const f = this.frame; return f && f.panels ? this.r.pick(f.cam, x, y, f.panels, f.KW) : -1; };
  // The same question on the CPU for thousands of positions (box selection): (x, y) -> front-most face index or -1.
  // Ray cast on the displayed 8 triangles of every face near (x, y), depth at the position itself; exact, no pixel grid.
  // Homogeneous coordinates (screen position times w): also right for faces that cross the near plane, where the GPU cuts them.
  SceneGL.prototype.faceCaster = function (sc) {
    const cam = this.frame.cam, S = sc._hit.S, R = sc.fem.ring, ix = sc._faceIndex(), cx = cam.W / 2, cy = cam.H / 2, NEAR = 0.05;
    const X = new Float64Array(9), Y = new Float64Array(9), Q = new Float64Array(9), Z = new Float64Array(9);
    const cell = (v, v0, c) => Math.min(ix.G - 1, Math.floor((v - v0) / c));
    // corners of face f: X, Y = screen offset from the centre times w (S holds positions projected with w >= NEAR), Q = w, Z = depth
    const load = (f) => {
      let hx = 0, hy = 0, hw = 0, hd = 0, near = false;
      for (let q = 0; q < 8; q++) {
        const j = 3 * R[8 * f + q], w = cam.persp ? (cam.D - S[j + 2]) / cam.D : 1, wc = Math.max(w, NEAR), c = q & 1 ? 0.5 : -0.25;
        X[q] = (S[j] - cx - cam.px) * wc + cam.px * w; Y[q] = (S[j + 1] - cy - cam.py) * wc + cam.py * w; Q[q] = w; Z[q] = S[j + 2]; near = near || w < NEAR;
        hx += c * X[q]; hy += c * Y[q]; hw += c * w; hd += c * Z[q];                          // centre vertex before the projection
      }
      X[8] = hx; Y[8] = hy; Q[8] = hw; Z[8] = hd; return near || hw < NEAR;
    };
    const crossing = cam.persp ? ix.list.filter(load) : [], cut = new Set(crossing);          // their screen boxes are not reliable: always tested
    return (x, y) => {
      const px = x - cx, py = y - cy; let best = -1, zb = -Infinity;
      const test = (f) => {
        load(f);
        for (let q = 0; q < 8; q++) {
          const b = (q + 1) % 8, ax = X[8] - px * Q[8], ay = Y[8] - py * Q[8], bx = X[q] - px * Q[q], by = Y[q] - py * Q[q], dx = X[b] - px * Q[b], dy = Y[b] - py * Q[b];
          const la = bx * dy - by * dx, lb = dx * ay - dy * ax, lc = ax * by - ay * bx, s = la + lb + lc; if (Math.abs(s) < 1e-12) continue;
          const u = la / s, v = lb / s, t = lc / s; if (u < -1e-9 || v < -1e-9 || t < -1e-9 || u * Q[8] + v * Q[q] + t * Q[b] < NEAR) continue;
          const z = u * Z[8] + v * Z[q] + t * Z[b]; if (z > zb) { zb = z; best = f; }
        }
      };
      crossing.forEach(test);
      if (x < ix.x0 || x > ix.x1 || y < ix.y0 || y > ix.y1) return best;
      for (const n of ix.cells[cell(x, ix.x0, ix.cw) * ix.G + cell(y, ix.y0, ix.ch)]) {
        if (cut.has(ix.list[n]) || x < ix.bb[4 * n] - 1 || x > ix.bb[4 * n + 2] + 1 || y < ix.bb[4 * n + 1] - 1 || y > ix.bb[4 * n + 3] + 1) continue;
        test(ix.list[n]);
      }
      return best;
    };
  };

  // ---------------------------------------------------------------------------------------------- GUI.Viewport (interface points)
  function ViewportGL(renderer) { Base.call(this, renderer); }
  ViewportGL.prototype = Object.create(Base.prototype);
  ViewportGL.prototype.paint = function (vp, B, T, colored, vmax) {
    // displacements are the real z values of the caller at the current phase, so they are sent at every draw (small meshes)
    const r = this.r, g = vp.geom, L = vp.layers, PT = vp.paint, d = vp._disp(), ext = vp.extent, N = g.aero.nodes, P = g.interface.xyz, TR = g.interface.triangles, Q = g.aero.panels;
    if (this.geom !== g) { this.clear(); this.geom = g; this.box = boxOf([P, N]); this.pairs = {}; }
    const O = this.box.origin; let amp = 0; for (const a of [d.pts, d.nodes]) if (a) for (const v of a) amp = Math.max(amp, Math.abs(v));
    const cam = camera(B, O, radiusAbout(this.box, B.c0, amp)), K = [1, 0]; this.frame = { cam, K, KW: K, panels: null };
    r.begin(Math.round(B.W * B.dpr), Math.round(B.H * B.dpr), rgba(T.bg));
    const codes = PT ? PT.codes : colored ? vp._legacyCodes(T, vmax) : null; if (codes && codes.lut) r.setLut(codes.lut, codes.lutKey);
    const edgesOf = (name, polys) => this.pairs[name] || (this.pairs[name] = unique(polys.flatMap(q => q.flatMap((a, i) => [a, q[(i + 1) % q.length]]))));
    const surface = (name, polys, n, V, z) => {
      const o = this._when(name, [g], () => r.surface({ pos: polyVertices(polys, n, i => [V[i][0] - O[0], V[i][1] - O[1], V[i][2] - O[2]]), prim: prims(polys.length, n), idx: polyIndex(range(polys.length), n) }));
      if (o.dispOf !== z) { r.setDisp(o, z ? polyVertices(polys, n, i => [0, 0, z[i]]) : null, null); o.dispOf = z; } return o;
    };
    const soft = [], lines = [], solid = [], NEW = {};
    if (L.aero) {
      const o = this.frame.panels = surface("panels", Q, 4, N, d.nodes), c = codes && codes.panel; this._codes(o, c);
      if (c) solid.push([o, { k: K, codes: true }]); else if (!(PT && PT.tri && !PT.panel)) soft.push({ polys: Q, n: 4, V: N, z: d.nodes, color: rgba(T.aeroFill) });
      lines.push(["panelEdges", [g, d.nodes], () => edgesOf("p", Q), [list3(N, O), zOnly(d.nodes)], { k: K, color: rgba(T.aeroEdge), width: 0.5, bias: EPS_LINE * ext }]);
    }
    if (L.structure) {
      const o = surface("tris", TR, 3, P, d.pts), c = codes && (PT || !L.aero) ? codes.tri : null; this._codes(o, c);
      if (c) solid.push([o, { k: K, codes: true, bias: EPS_PANEL * ext }]); else soft.push({ polys: TR, n: 3, V: P, z: d.pts, color: rgba(T.structFill) });
      lines.push(["triEdges", [g, d.pts], () => edgesOf("t", TR), [list3(P, O), zOnly(d.pts)], { k: K, color: rgba(T.structEdge), width: 0.8, bias: (EPS_PANEL + EPS_LINE) * ext }]);
    }
    for (const [o, q] of solid) r.drawSurface(cam, o, q);
    if (solid.length) r.relief(cam, solid);
    for (const a of lines) this._lines(...a);
    if (soft.length) this._soft(soft, cam, K, O, g, EPS_PANEL * ext);
    const top = (o) => Object.assign({ layer: "top", k: K }, o), bg = rgba(T.bg), pts = [list3(P, O), zOnly(d.pts)];
    if (L.undeformed && vp.outline) this._lines("outline", [g], () => vp.outline.flat(), [list3(N, O)], top({ color: rgba(T.undeformed), width: 1.1, dash: [5, 4] }));
    for (const [on, name, V, css] of [[L.colloc, "colloc", g.aero.collocation, T.colloc], [L.loads, "loads", g.aero.load_points, T.loads]])
      if (on) this._points(name, [g], () => range(V.length), [list3(V, O)], top({ size: 3.2, color: rgba(css) }));
    if (L.points) {
      const con = g.interface.constrained;
      this._points("pts", [g, d.pts], () => range(P.length).filter(i => !con[i]), pts, top({ size: 6.4, line: 1.2, color: rgba(T.point), border: bg }));
      if (L.constrained) this._points("ptsC", [g, d.pts], () => range(P.length).filter(i => con[i]), pts, top({ shape: "square", size: 8.2, line: 1.2, color: rgba(T.constrained), border: bg }));
    }
    const s = vp.selection;
    if (s && s.kind === "point") this._points("selPoint", [NEW], () => [s.i], pts, top({ shape: "ring", size: 18, line: 2.2, color: rgba(T.select) }));
    if (s && s.kind === "panel") { const q = Q[s.i]; this._lines("selPanel", [NEW], () => [q[0], q[1], q[1], q[2], q[2], q[3], q[3], q[0]], [list3(N, O), zOnly(d.nodes)], top({ color: rgba(T.select), width: 2.2 })); }
    r.check("drawing the view");
  };
  // translucent panels and display triangles in ONE list, sorted by the depth of their centroids (far first, as in Canvas 2D)
  ViewportGL.prototype._soft = function (parts, cam, K, O, g, bias) {
    const r = this.r, D = cam.depth, idx = [], items = [], at = (s, i) => [s.V[i][0] - O[0], s.V[i][1] - O[1], s.V[i][2] - O[2]];
    const join = (f) => { const a = parts.map(f), o = new Float32Array(a.reduce((m, v) => m + v.length, 0)); let k = 0; for (const v of a) { o.set(v, k); k += v.length; } return o; };
    const o = this._when("soft", [g, parts.map(s => s.n).join()], () => {
      const prim = parts.flatMap((s, p) => s.polys.flatMap((_, i) => Array(s.n).fill(i + (p ? parts[0].polys.length : 0))));
      return r.surface({ pos: join(s => polyVertices(s.polys, s.n, i => at(s, i))), prim: Uint32Array.from(prim), idx: new Uint32Array(0) });
    });
    if (!o.dispOf || parts.some((s, p) => o.dispOf[p] !== s.z)) { r.setDisp(o, join(s => (s.z ? polyVertices(s.polys, s.n, i => [0, 0, s.z[i]]) : new Float32Array(3 * s.n * s.polys.length))), null); o.dispOf = parts.map(s => s.z); }
    let first = 0;
    for (const s of parts) for (const q of s.polys) {
      let z = 0; for (const i of q) z += D[0] * s.V[i][0] + D[1] * s.V[i][1] + D[2] * (s.V[i][2] + (s.z ? s.z[i] : 0));
      items.push([z / q.length, first, s.n]); first += s.n;
    }
    for (const [, a, n] of items.sort((p, q) => p[0] - q[0])) for (let t = 1; t < n - 1; t++) idx.push(a, a + t, a + t + 1);
    r.setIndex(o, Uint32Array.from(idx));
    r.drawSurface(cam, o, { k: K, color: parts[0].color, color2: parts[1] && parts[1].color, split: parts[0].polys.length, bias, blend: true });
  };
  ViewportGL.prototype.panelAt = SceneGL.prototype.panelAt;

  root.GUI = root.GUI || {};
  root.GUI.glScene = { SceneGL, ViewportGL, faceVertices, faceIndex, unique, rgba };
})(window);
