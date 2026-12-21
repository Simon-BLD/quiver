/* M10.1 / M13 FEM & preprocessor scene: Canvas 2D, painter's algorithm (depth-sorted faces), orthographic or
 * perspective camera. Draws only data supplied by the API, all in ONE display frame (the aerodynamic frame of the
 * project; the caller transforms the canonical structural coordinates with the explicit struct->aero transform):
 *   FE mesh       exact node positions; 8-node faces (shell elements, or the EXTERNAL faces of 20-node solids) as flat
 *                 polygons through all 8 nodes, quadratic edges as two segments through the midside node
 *   FE mode       real modal translations at every deck node (no interpolation), displayed as x + s cos(theta) T
 *   DLM mesh      panels, 1/4-chord load points, 3/4-chord collocation points, normals, ids (M9.3 output)
 *   coupling      interface points, virtual (augmentation) points, aero-node displacement w = H phi (M9.4 output)
 *   stations      LE / TE, chord vectors, station boundaries, span directions, reference plane
 * Display scaling never changes data; labels are capped (LABEL_LIMIT) and the cap is stated on the canvas.
 *
 * M13 (docs/m13_preregistration.md S1-S9): ONE projection (proj) is used for drawing and picking, so a pick always
 * refers to the displayed geometry (camera, perspective, deformation at the current phase and magnification, hidden /
 * isolated / clipped elements). A rendered FE primitive is one 8-node face: face f -> deck element id faceElem[f],
 * local face faceLocal[f], ring nodes -> deck node ids; a DLM panel -> its index and key. Nothing is triangulated, so
 * no triangle index can stand for an element id. Geometry buffers (typed arrays) are built once per mesh; a field or
 * phase change only re-projects and recolours.
 *
 * M14 (docs/m14_preregistration.md): the surfaces, lines and markers can also be drawn by WebGL2 (gl_scene.js; chosen by
 * render.js) on a canvas below this one; this canvas then holds only labels, legend, triad, scale bar and station lines.
 * This file stays the complete Canvas 2D renderer, the fallback and the reference. State, projection, display factor,
 * selection rules and the order of events are common. With WebGL2 the triangles of a face carry the face index f. */
(function (root) {
  "use strict";
  const HEX20_EDGES = [[0, 8, 1], [1, 9, 2], [2, 10, 3], [3, 11, 0], [4, 12, 5], [5, 13, 6], [6, 14, 7], [7, 15, 4],
                       [0, 16, 4], [1, 17, 5], [2, 18, 6], [3, 19, 7]];
  const QUAD8_EDGES = [[0, 4, 1], [1, 5, 2], [2, 6, 3], [3, 7, 0]];
  // camera presets [yaw, pitch]; the view direction towards the viewer is (-cos p sin y, -cos p cos y, sin p)
  const VIEWS = { iso: [-0.55, 0.5], top: [0, Math.PI / 2 - 1e-3], bottom: [0, -Math.PI / 2 + 1e-3],
                  front: [Math.PI / 2, 0.02], back: [-Math.PI / 2, 0.02], left: [0, 0.02], side: [0, 0.02], right: [Math.PI, 0.02] };
  const PERSP_DIST = 2.2;            // perspective: eye distance from the rotation centre, in model extents

  let REV = 0;                       // M14: revision of a displacement set (graphics buffers follow it)

  function Scene(canvas) {
    this.c = canvas;
    this.ctx = canvas.getContext("2d");
    this.cam = { yaw: -0.55, pitch: 0.5, zoom: 1.0, panX: 0, panY: 0, persp: false };
    this.center = [0, 0, 0]; this.extent = 1;
    this.fem = null; this.disp = null; this.dispMax = 0;
    this.aero = null; this.aeroW = null;
    this.coupling = null; this.refs = []; this.ifacePreview = null; this.iface = null;
    this.layers = { fem: true, femEdges: true, femNodes: false, midside: true, interior: false, constrained: true,
                    iface: true, ifacePts: false, aero: true, colloc: false, loads: false, normals: false, panelIds: false, lete: true,
                    stations: true, chordVec: true, spanDir: true, refPlane: false, virtual: false, nodeLabels: false,
                    elemLabels: false, undeformed: true, axes: true, ruler: false };
    this.style = "surface";            // surface | wireframe | transparent
    this.opacity = 1;                  // M13: surface opacity (< 0.9: the surface no longer hides what lies behind it)
    this.colorByW = true;
    this.paint = null;          // M12: {face(f) -> css|null, panel(i) -> css|null, legend(ctx, W, H, T)} from GUI.post (physical values)
    this.scale = 1; this.theta = 0;
    this.tool = "node";                // node | element | panel | point | box
    this.op = "replace";               // replace | extend | remove (modifier keys override: shift extend, ctrl remove)
    this.selNodes = new Set(); this.selElems = new Set();
    this.selFace = null;               // M13: {f} picked face (outlined)
    this.selPanels = new Set(); this.selPoints = new Set();
    this.hiddenElems = new Set();      // M10.3: element ids hidden by the user (display only; H / Shift+H)
    this.hiddenPanels = new Set();     // M13: DLM panel indices hidden by an isolation (display only)
    this.onPick = null;                // (kind, ids, op, info) -> caller updates the selection and calls draw()
    this.onCamera = null;              // M13: called after a camera change by the user (locked-camera comparisons)
    this.status = "";
    this.labelLimit = 400;
    this.lastDrawMs = 0;
    this._drag = null; this._box = null;
    this._cache = new Map();           // css strings of the Lambert shading (quantised)
    this._bind();
  }

  // ---------------------------------------------------------------------------------------------- data
  // Displacement sets: {re, im, phase, rev}; displayed = Re[(re + i im) e^{i phase}]. A real set (im null) is used as given.
  // `disp` (FE nodes, 3 per node) and `aeroW` (aero nodes, w) read as the real array at the phase, evaluated on demand.
  function evalSet(s) {
    if (!s) return null;
    if (!s.im) return s.re;
    if (s.out && s.at === s.phase) return s.out;
    const c = Math.cos(s.phase), q = Math.sin(s.phase), n = s.re.length, o = s.out || (s.out = new Float64Array(n));
    for (let j = 0; j < n; j++) o[j] = s.re[j] * c - s.im[j] * q;
    s.at = s.phase; return o;
  }
  function complexSet(old, re, im, phase) {
    if (old && old.re === re && old.im === im) { old.phase = phase; return old; }
    return { re, im, phase, rev: ++REV, out: null, at: null };
  }
  Object.defineProperty(Scene.prototype, "disp", { get() { return evalSet(this._d); }, set(v) { this._d = v ? { re: v, im: null, phase: 0, rev: ++REV } : null; } });
  Object.defineProperty(Scene.prototype, "aeroW", { get() { return evalSet(this._w); }, set(v) { this._w = v ? { re: v, im: null, phase: 0, rev: ++REV } : null; } });
  // M14: complex modal displacement u = re + i im of the FE nodes and of the aero nodes at ONE common phase
  Scene.prototype.setComplex = function (re, im, max, wre, wim, wmax, phase) {
    this._d = complexSet(this._d, re, im, phase); this.dispMax = max;
    this._w = complexSet(this._w, wre, wim, phase); this.aeroWmax = wmax; this.theta = 0;
  };
  Scene.prototype.setFem = function (f) {
    // f: {ids, xyz (n x 3, display frame), kind, constrained, faces {ring, elem, family, local}, edges, families, elements, label_limit}
    if (!f) { this.fem = null; this.draw(); return; }
    const n = f.ids.length, xyz = new Float64Array(3 * n);
    for (let i = 0; i < n; i++) { const p = f.xyz[i]; xyz[3 * i] = p[0]; xyz[3 * i + 1] = p[1]; xyz[3 * i + 2] = p[2]; }
    const famIds = f.families.map(() => []);
    f.elements.id.forEach((id, i) => famIds[f.elements.family[i]].push(id));
    const elemIndex = new Map();                 // element id -> [family index, local index]
    famIds.forEach((ids, fk) => ids.forEach((id, e) => elemIndex.set(id, [fk, e])));
    const idIndex = new Map(); for (let i = 0; i < n; i++) idIndex.set(f.ids[i], i);
    const kind = Uint8Array.from(f.kind), constrained = Uint8Array.from(f.constrained, v => (v ? 1 : 0));
    this.fem = { ids: f.ids, xyz, n, kind, constrained, faces: f.faces, edges: f.edges,
                 families: f.families, conn: f.families.map(fm => f.elements.conn[fm]), famIds, elemIndex, idIndex,
                 solid: f.families.includes("hex20") };
    this._faceBuffers();
    this._edgeBuffer();
    if (f.label_limit) this.labelLimit = f.label_limit;
    this.disp = null; this.hiddenElems = new Set(); this.selFace = null;
    this._hit = null;                  // M13 review: no pick may use face indices / screen arrays of the previous mesh
  };
  Scene.prototype._faceBuffers = function () {
    // typed per-face arrays of the CURRENT face set (all faces, or the clipped set)
    const F = this.fem, R = F.faces.ring, nf = R.length;
    const ring = new Int32Array(8 * nf), elem = new Float64Array(nf), local = new Int16Array(nf), nrm = new Float32Array(3 * nf), area = new Float32Array(3 * nf);
    const surf = new Uint8Array(F.n), X = F.xyz;
    for (let f = 0; f < nf; f++) {
      const r = R[f];
      for (let q = 0; q < 8; q++) { ring[8 * f + q] = r[q]; surf[r[q]] = 1; }
      elem[f] = F.famIds[F.faces.family[f]][F.faces.elem[f]];
      local[f] = F.faces.local ? F.faces.local[f] : 0;
      const a = 3 * r[0], b = 3 * r[2], c = 3 * r[4], d = 3 * r[6];
      const u0 = X[c] - X[a], u1 = X[c + 1] - X[a + 1], u2 = X[c + 2] - X[a + 2], v0 = X[d] - X[b], v1 = X[d + 1] - X[b + 1], v2 = X[d + 2] - X[b + 2];
      const n0 = u1 * v2 - u2 * v1, n1 = u2 * v0 - u0 * v2, n2 = u0 * v1 - u1 * v0, nn = Math.hypot(n0, n1, n2) || 1;
      nrm[3 * f] = n0 / nn; nrm[3 * f + 1] = n1 / nn; nrm[3 * f + 2] = n2 / nn;
      area[3 * f] = 0.5 * n0; area[3 * f + 1] = 0.5 * n1; area[3 * f + 2] = 0.5 * n2;      // vector area (M14: edge density on screen)
    }
    Object.assign(F, { nf, ring, faceElem: elem, faceLocal: local, faceNrm: nrm, faceArea: area, surf, _outline: null });
  };
  Scene.prototype._edgeBuffer = function () {
    const F = this.fem, E = F.edges, e = new Int32Array(3 * E.length);
    E.forEach((t, i) => { e[3 * i] = t[0]; e[3 * i + 1] = t[1]; e[3 * i + 2] = t[2]; });
    F.edgeBuf = e;
  };
  Scene.prototype.setFaces = function (faces, removed) {
    // a new face set (clipping): the drawn / pickable surface nodes and the undeformed outline follow it
    // removed: deck ids of the clipped elements (interior elements have no face, the wireframe needs them)
    const F = this.fem;
    if (F) { F.clipped = removed && removed.length ? new Set(removed) : null; F.faces = faces; this._faceBuffers(); this.selFace = null; this._hit = null; }
    this.draw();
  };
  Scene.prototype.setDisp = function (T) {       // (n x 3) display-frame translations of one mode, or null
    if (!T || !this.fem) { this.disp = null; this.dispMax = 0; return; }
    const d = new Float64Array(3 * this.fem.n); let m = 0;
    T.forEach((v, i) => { d[3 * i] = v[0]; d[3 * i + 1] = v[1]; d[3 * i + 2] = v[2]; m = Math.max(m, Math.hypot(v[0], v[1], v[2])); });
    this.disp = d; this.dispMax = m;
  };
  Scene.prototype.setAero = function (mesh) { this.aero = mesh || null; this.hiddenPanels = new Set(); this.selPanels = new Set(); };
  Scene.prototype.setAeroW = function (w, wmax) { this.aeroW = w || null; this.aeroWmax = wmax || 0; };
  Scene.prototype.setCoupling = function (c) { this.coupling = c || null; };
  Scene.prototype.setRefs = function (refs) { this.refs = refs || []; };
  Scene.prototype.setIfacePreview = function (idx) { this.ifacePreview = idx || null; };
  // M13: interface points of the run's coupling field {xyz: [[x,y,z]], ids: [str], constrained: [bool], w: Float64Array|null}
  Scene.prototype.setIface = function (pts) { this.iface = pts || null; this.selPoints = new Set(); };

  Scene.prototype.bounds = function () {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    const add = (x, y, z) => { if (x < lo[0]) lo[0] = x; if (y < lo[1]) lo[1] = y; if (z < lo[2]) lo[2] = z;
                               if (x > hi[0]) hi[0] = x; if (y > hi[1]) hi[1] = y; if (z > hi[2]) hi[2] = z; };
    if (this.fem) for (let i = 0; i < this.fem.n; i++) add(this.fem.xyz[3 * i], this.fem.xyz[3 * i + 1], this.fem.xyz[3 * i + 2]);
    if (this.aero) for (const p of this.aero.nodes) add(p[0], p[1], p[2]);
    for (const r of this.refs) for (const p of [r.le, r.te]) if (p) add(p[0], p[1], p[2]);
    if (!isFinite(lo[0])) return null;
    return { lo, hi };
  };
  Scene.prototype.fit = function () {
    const b = this.bounds();
    if (!b) return;
    this.center = [0, 1, 2].map(i => 0.5 * (b.lo[i] + b.hi[i]));
    this.extent = Math.max(b.hi[0] - b.lo[0], b.hi[1] - b.lo[1], b.hi[2] - b.lo[2], 1e-9);
    // zoom so that the projected bounding box fills 88 % of the canvas in the current view direction
    this.cam.zoom = 1; this.cam.panX = 0; this.cam.panY = 0;
    const B = this._basis();
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity; const o = [0, 0, 0];
    for (const x of [b.lo[0], b.hi[0]]) for (const y of [b.lo[1], b.hi[1]]) for (const z of [b.lo[2], b.hi[2]]) {
      proj(B, x, y, z, o, 0); x0 = Math.min(x0, o[0]); x1 = Math.max(x1, o[0]); y0 = Math.min(y0, o[1]); y1 = Math.max(y1, o[1]);
    }
    if (B.W && B.H) {
      this.cam.zoom = 0.88 * Math.min(B.W / Math.max(x1 - x0, 1), B.H / Math.max(y1 - y0, 1));
      const B2 = this._basis(); let cx0 = Infinity, cx1 = -Infinity, cy0 = Infinity, cy1 = -Infinity;
      for (const x of [b.lo[0], b.hi[0]]) for (const y of [b.lo[1], b.hi[1]]) for (const z of [b.lo[2], b.hi[2]]) {
        proj(B2, x, y, z, o, 0); cx0 = Math.min(cx0, o[0]); cx1 = Math.max(cx1, o[0]); cy0 = Math.min(cy0, o[1]); cy1 = Math.max(cy1, o[1]);
      }
      this.cam.panX = B.W / 2 - 0.5 * (cx0 + cx1); this.cam.panY = B.H / 2 - 0.5 * (cy0 + cy1);   // centred bounding box
    }
    this.draw();
  };
  Scene.prototype.preset = function (name) {
    const P = VIEWS[name];
    if (P) { this.cam.yaw = P[0]; this.cam.pitch = P[1]; }
    this.fit();
  };
  Scene.prototype.reset = function () { this.cam.persp = false; this.preset("iso"); };
  Scene.prototype.setPerspective = function (on) {
    // keeps the screen position of the rotation centre; the zoom is re-fitted so that the model stays in view
    this.cam.persp = !!on; this.fit();
  };
  Scene.prototype.orbitAbout = function (p) {
    // rotation centre := p without a jump: the pan is set so that p keeps its current screen position
    if (!p) return false;
    const s = this.project(p);
    this.center = [p[0], p[1], p[2]];
    const B = this._basis();
    this.cam.panX = s[0] - B.W / 2; this.cam.panY = s[1] - B.H / 2;
    this.draw(); return true;
  };
  Scene.prototype.cameraState = function () { return { cam: Object.assign({}, this.cam), center: this.center.slice(), extent: this.extent }; };
  Scene.prototype.setCameraState = function (s) {
    if (!s) return;
    Object.assign(this.cam, s.cam); this.center = s.center.slice(); this.extent = s.extent; this.draw();
  };

  // ---------------------------------------------------------------------------------------------- projection
  Scene.prototype._basis = function () {
    const cam = this.cam, cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const W = this.c.clientWidth, H = this.c.clientHeight, s = cam.zoom * Math.min(W, H) / this.extent, c0 = this.center;
    return { cy, sy, cp, sp, W, H, s, c0, dpr: window.devicePixelRatio || 1, px: cam.panX, py: cam.panY, persp: !!cam.persp, D: PERSP_DIST * this.extent,
             view: [-cp * sy, -cp * cy, sp] };   // view: world direction towards the viewer (orthographic)
  };
  // world (x, y, z) -> screen (out[o], out[o+1]) [CSS px] and depth out[o+2] (larger = nearer the viewer)
  function proj(B, x, y, z, out, o) {
    x -= B.c0[0]; y -= B.c0[1]; z -= B.c0[2];
    const xr = B.cy * x - B.sy * y, yr = B.sy * x + B.cy * y, up = B.sp * yr + B.cp * z, d = -B.cp * yr + B.sp * z;
    let k = 1;
    if (B.persp) { const den = B.D - d; k = B.D / (den > 0.05 * B.D ? den : 0.05 * B.D); }
    out[o] = B.W / 2 + B.px + B.s * k * xr;
    out[o + 1] = B.H / 2 + B.py - B.s * k * up;
    out[o + 2] = d;
  }
  Scene.prototype.project = function (p) { const o = [0, 0, 0]; proj(this._basis(), p[0], p[1], p[2], o, 0); return o; };

  Scene.prototype._femScreen = function (B) {
    const F = this.fem, n3 = 3 * F.n;
    if (!this._S || this._S.length !== n3) this._S = new Float64Array(n3);
    const S = this._S, d = this.disp, k = this._dispFactor(), X = F.xyz;
    if (d && k) for (let j = 0; j < n3; j += 3) proj(B, X[j] + k * d[j], X[j + 1] + k * d[j + 1], X[j + 2] + k * d[j + 2], S, j);
    else for (let j = 0; j < n3; j += 3) proj(B, X[j], X[j + 1], X[j + 2], S, j);
    return S;
  };
  Scene.prototype._dispFactor = function () {
    // one display factor for the FE mode AND the coupled aero displacement (same physical scaling of both)
    const m = Math.max(this.dispMax || 0, this.aeroWmax || 0);
    return m ? this.scale * 0.12 * this.extent / m * Math.cos(this.theta) : 0;
  };
  // M14: the same factor split for the graphics buffers: [kc, ks] of the FE nodes, [kc, ks] of the aero nodes, real factor;
  // displayed shift = kc re + ks im with kc = k cos(phase), ks = -k sin(phase)
  Scene.prototype._dispPair = function () {
    const k = this._dispFactor(), p = (s) => (s && k ? (s.im ? [k * Math.cos(s.phase), -k * Math.sin(s.phase)] : [k, 0]) : [0, 0]);
    return [...p(this._d), ...p(this._w), k];
  };
  // M14: codes of the display colour w (no field selected): 0..254 = -max .. +max on the diverging theme colours
  Scene.prototype._legacyCodes = function (T) {
    const F = this.fem, D = this.disp, w = this.aeroW, A = this.aero, m = Math.max(D ? this.dispMax : 0, w ? this.aeroWmax || 0 : 0) || 1;
    const code = (v) => Math.round((Math.max(-1, Math.min(1, v / m)) + 1) * 127), out = { face: null, panel: null, lut: divergingLut(T), lutKey: "w|" + T.divNeg + T.divMid + T.divPos };
    if (F && D) { const R = F.ring, c = out.face = new Uint16Array(F.nf); for (let f = 0; f < F.nf; f++) { let z = 0; for (let q = 0; q < 8; q++) z += D[3 * R[8 * f + q] + 2]; c[f] = code(z / 8); } }
    if (A && w) out.panel = Uint16Array.from(A.panels, q => code(0.25 * (w[q[0]] + w[q[1]] + w[q[2]] + w[q[3]])));
    return out;
  };
  Scene.prototype.displayedNode = function (i) {
    // displayed (possibly deformed) world position of FE node index i
    const F = this.fem, d = this.disp, k = this._dispFactor(), j = 3 * i;
    return d && k ? [F.xyz[j] + k * d[j], F.xyz[j + 1] + k * d[j + 1], F.xyz[j + 2] + k * d[j + 2]] : [F.xyz[j], F.xyz[j + 1], F.xyz[j + 2]];
  };

  // ---------------------------------------------------------------------------------------------- draw
  Scene.prototype._shade = function (rgb, f, a) {
    const q = Math.round(f * 64), key = q * 1000 + Math.round(a * 100) + (rgb === this._shRgb ? 0 : 1e7);
    if (rgb !== this._shRgb) { this._shRgb = rgb; this._cache.clear(); }
    let s = this._cache.get(key);
    if (!s) { s = shade(rgb, q / 64, a); this._cache.set(key, s); }
    return s;
  };
  Scene.prototype._faceVisible = function () {
    // per face: 1 drawn, 0 hidden by the user / an isolation (deck element id lookup)
    const F = this.fem, hid = this.hiddenElems;
    if (!F._vis || F._vis.length !== F.nf) F._vis = new Uint8Array(F.nf);
    const v = F._vis; let changed = F._visRing !== F.ring; F._visRing = F.ring;
    for (let f = 0; f < F.nf; f++) { const s = hid.size && hid.has(F.faceElem[f]) ? 0 : 1; if (v[f] !== s) { v[f] = s; changed = true; } }
    if (changed) F.visRev = (F.visRev || 0) + 1;                     // M14: what depends on the drawn faces is rebuilt
    return v;
  };
  // M14: 1 for every node of an element that is still there; null when nothing is hidden or clipped
  Scene.prototype._keptNodes = function () {
    const F = this.fem; if (!this.hiddenElems.size && !F.clipped) return null;
    const rev = this._goneRev();
    if (!F._kept || F._keptRev !== rev) {
      const p = F._kept = new Uint8Array(F.n); F._keptRev = rev;
      F.conn.forEach((cn, fk) => cn.forEach((el, j) => { if (!this._elemGone(F.famIds[fk][j])) for (const i of el) p[i] = 1; }));
    }
    return F._kept;
  };
  // selected entities that are still there (the selection itself is kept: it is shown again after Restore all)
  Scene.prototype._shownNodes = function () { const F = this.fem, k = this._keptNodes(); return Array.from(this.selNodes).filter(id => { const i = F.idIndex.get(id); return i != null && (!k || k[i]); }); };
  Scene.prototype._shownElems = function () { return Array.from(this.selElems).filter(id => this.fem.elemIndex.has(id) && !this._elemGone(id)); };
  // a number that changes with the content of a selection set
  Scene.prototype._setRev = function (name, set) {
    const R = this._revs || (this._revs = {}), q = R[name]; let same = !!q && q.copy.size === set.size;
    if (same) for (const id of set) if (!q.copy.has(id)) { same = false; break; }
    if (!same) R[name] = { copy: new Set(set), rev: (q ? q.rev : 0) + 1 };
    return R[name].rev;
  };
  // M14: elements that are not drawn (hidden, isolated away or clipped), and a number that changes with that set
  Scene.prototype._elemGone = function (id) { const c = this.fem.clipped; return this.hiddenElems.has(id) || !!(c && c.has(id)); };
  Scene.prototype._goneRev = function () {
    const h = this.hiddenElems, c = this.fem.clipped || null, q = this._gone;
    let same = !!q && q.clipped === c && q.fem === this.fem && q.hid.size === h.size;
    if (same) for (const id of h) if (!q.hid.has(id)) { same = false; break; }
    if (!same) this._gone = { fem: this.fem, clipped: c, hid: new Set(h), rev: (q ? q.rev : 0) + 1 };
    return this._gone.rev;
  };

  Scene.prototype.draw = function () {
    const t0 = performance.now();
    const c = this.c, ctx = this.ctx, dpr = window.devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight;
    if (!this.fem && !this.aero && this.render && this.render.backend) this.render.backend.clear();       // M14: closed model, also while hidden
    if (!W || !H) return;
    // M14: face values belong to one face set; after clipping or another model they are evaluated again before anything is drawn
    const stale = () => this.fem && this.paint && this.paint.faces && this.paint.faces !== this.fem.faces;
    if (stale() && this.onFaces) this.onFaces();
    if (stale()) this.paint = null;
    if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const T = theme(), L = this.layers;
    const backend = root.GUI.render ? root.GUI.render.use(this) : null;        // M14: WebGL2 backend or null
    let gl = null;
    if (backend) {
      try { if (this.fem || this.aero) { backend.paint(this, this._basis(), T); gl = backend; } else backend.clear(); }
      catch (e) { gl = null; root.GUI.render.failed(this, e); }                 // this frame is drawn below with Canvas 2D
    }
    this._gl = gl;
    if (gl) ctx.clearRect(0, 0, W, H); else { ctx.fillStyle = T.bg; ctx.fillRect(0, 0, W, H); }
    this._hit = { faces: [], panels: [], S: null, AN: null, IP: null };
    if (!this.fem && !this.aero) {
      ctx.fillStyle = T.muted; ctx.font = "14px system-ui, Segoe UI, sans-serif";
      ctx.fillText("Load a structural model (left panel: 1 Structure)", 20, 30); return;
    }
    const B = this._basis();
    const k = this._dispFactor(), F = this.fem;
    // WebGL2: screen positions on the CPU only for labels; picking evaluates them on demand (_lazyHit)
    const S = F && (!gl || this.selNodes.size || this.selElems.size || L.nodeLabels || L.elemLabels) ? this._femScreen(B) : null;
    this._hit.S = S;
    if (gl) this._hit = this._lazyHit(B, S);
    const notes = [];
    if (L.refPlane && this.aero && this.aero.reference_plane) this._refPlane(ctx, B, T, !!gl);
    // polygons: FE faces (code f >= 0) + DLM panels (code -1 - p), depth sorted (far first)
    const showFaces = F && L.fem && this.style !== "wireframe";
    const vis = F ? this._faceVisible() : null;
    let AN = null;
    const np = this.aero ? this.aero.panels.length : 0, showPanels = this.aero && L.aero;
    if (!gl && this.aero && (L.aero || L.colloc || L.loads || L.normals || L.panelIds)) {
      const N = this.aero.nodes, w = this.aeroW;
      AN = new Float64Array(3 * N.length);
      for (let i = 0; i < N.length; i++) { const p = N[i]; proj(B, p[0], p[1], p[2] + (w && k ? k * w[i] : 0), AN, 3 * i); }
    }
    if (!gl) this._hit.AN = AN;
    const nPoly = gl ? 0 : (showFaces ? F.nf : 0) + (showPanels ? np : 0);
    const code = new Int32Array(nPoly), depth = new Float64Array(nPoly);
    let m = 0;
    if (showFaces && !gl) {
      const R = F.ring;
      for (let f = 0; f < F.nf; f++) {
        if (!vis[f]) continue;
        let dsum = 0; const o = 8 * f;
        for (let q = 0; q < 8; q++) dsum += S[3 * R[o + q] + 2];
        code[m] = f; depth[m] = dsum / 8; m++;
      }
    }
    // M13.2: a field ON the panels is drawn over the FE faces (the mesh encloses or crosses the panels and would hide it)
    const PF = this.paint, panelsOnTop = !!(showPanels && showFaces && PF && PF.values && PF.values.panel && !PF.face);
    const PANEL_NOTE = "DLM panels drawn over the FE mesh";
    if (panelsOnTop) notes.push(PANEL_NOTE);
    if (showPanels && !gl) {
      const P = this.aero.panels, lift = panelsOnTop ? 1e6 : 1e-9, hp = this.hiddenPanels.size ? this.hiddenPanels : null;
      for (let i = 0; i < np; i++) {
        if (hp && hp.has(i)) continue;
        const q = P[i];
        code[m] = -1 - i; depth[m] = (AN[3 * q[0] + 2] + AN[3 * q[1] + 2] + AN[3 * q[2] + 2] + AN[3 * q[3] + 2]) / 4 + lift; m++;
      }
    }
    const order = new Int32Array(m); for (let i = 0; i < m; i++) order[i] = i;
    order.sort((a, b) => depth[a] - depth[b]);
    const transparent = this.style === "transparent";
    const alphaF = transparent ? 0.16 : 0.92 * this.opacity;
    const PT = this.paint;
    const wcol = !PT && this.colorByW && k !== 0;
    let wmax = 0;
    if (wcol && this.disp) wmax = this.dispMax; if (wcol && this.aeroW) wmax = Math.max(wmax, this.aeroWmax || 0);
    const drawnFaces = [], drawnPanels = [], R = F ? F.ring : null, V = B.view;
    const edgeMin = PT && PT.face ? 28 : 9, faint = PT && PT.face && !PT.panel;
    for (let s = 0; s < m; s++) {
      const id = code[order[s]];
      ctx.beginPath();
      if (id >= 0) {
        const f = id, o = 8 * f;
        let j = 3 * R[o]; ctx.moveTo(S[j], S[j + 1]);
        for (let q = 1; q < 8; q++) { j = 3 * R[o + q]; ctx.lineTo(S[j], S[j + 1]); }
        ctx.closePath();
        const lam = 0.45 + 0.55 * Math.abs(F.faceNrm[3 * f] * V[0] + F.faceNrm[3 * f + 1] * V[1] + F.faceNrm[3 * f + 2] * V[2]);
        let col = null;
        if (PT && PT.face) col = PT.face(f);
        else if (wcol && this.disp) {
          let wz = 0; for (let q = 0; q < 8; q++) wz += this.disp[3 * R[o + q] + 2]; wz /= 8;
          col = diverging(wz / (wmax || 1), T, transparent ? 0.3 : 0.9 * this.opacity);
        }
        if (col && this.opacity < 1 && !transparent) ctx.globalAlpha = this.opacity;
        ctx.fillStyle = col || this._shade(T.femRgb, lam, alphaF);
        ctx.fill(); ctx.globalAlpha = 1;
        // edges only where a face is large enough on screen to show them (otherwise they would hide the surface)
        if (L.femEdges) {
          const a = 3 * R[o], b = 3 * R[o + 4], c2 = 3 * R[o + 2], d = 3 * R[o + 6];
          if (Math.abs(S[b] - S[a]) + Math.abs(S[b + 1] - S[a + 1]) + Math.abs(S[d] - S[c2]) + Math.abs(S[d + 1] - S[c2 + 1]) > edgeMin) {
            ctx.strokeStyle = T.femEdge; ctx.lineWidth = PT && PT.face ? 0.6 : 1.1; ctx.stroke();
          }
        }
        drawnFaces.push(f);
      } else {
        const p = -1 - id, q = this.aero.panels[p];
        ctx.moveTo(AN[3 * q[0]], AN[3 * q[0] + 1]);
        for (let r = 1; r < 4; r++) ctx.lineTo(AN[3 * q[r]], AN[3 * q[r] + 1]);
        ctx.closePath();
        if (PT && PT.panel) { ctx.fillStyle = PT.panel(p) || T.aeroFill; ctx.fill(); }
        else if (PT && PT.face) { /* FE-node field: panels outlined only so the FE face colours show */ }
        else if (wcol && this.aeroW) {
          const wv = 0.25 * (this.aeroW[q[0]] + this.aeroW[q[1]] + this.aeroW[q[2]] + this.aeroW[q[3]]);
          ctx.fillStyle = diverging(wv / (wmax || 1), T, 0.8); ctx.fill();
        } else { ctx.fillStyle = T.aeroFill; ctx.fill(); }
        ctx.globalAlpha = faint ? 0.18 : 1; ctx.strokeStyle = T.aeroEdge; ctx.lineWidth = faint ? 0.5 : 0.7; ctx.stroke(); ctx.globalAlpha = 1;
        drawnPanels.push(p);
      }
    }
    // pick order: front-most first
    if (!gl) { this._hit.faces = drawnFaces; this._hit.panels = drawnPanels; this._hit.fdepth = new Float64Array(drawnFaces.length); }
    if (F) for (let i = 0; i < drawnFaces.length; i++) { const o = 8 * drawnFaces[i]; let ds = 0; for (let q = 0; q < 8; q++) ds += S[3 * R[o + q] + 2]; this._hit.fdepth[i] = ds / 8; }
    // wireframe: all quadratic element edges (corner - midside - corner)
    if (!gl && F && L.fem && this.style === "wireframe") {
      ctx.strokeStyle = T.femEdge; ctx.lineWidth = 0.7; ctx.beginPath();
      if (!this.hiddenElems.size && !F.clipped) {
        const E = F.edgeBuf;
        for (let i = 0; i < E.length; i += 3) {
          ctx.moveTo(S[3 * E[i]], S[3 * E[i] + 1]); ctx.lineTo(S[3 * E[i + 1]], S[3 * E[i + 1] + 1]); ctx.lineTo(S[3 * E[i + 2]], S[3 * E[i + 2] + 1]);
        }
      } else {                                      // per visible element (shared edges drawn twice; display only)
        F.conn.forEach((cn, fk) => {
          const E = F.families[fk] === "hex20" ? HEX20_EDGES : QUAD8_EDGES;
          cn.forEach((el, j) => {
            if (this._elemGone(F.famIds[fk][j])) return;
            for (const t of E) { ctx.moveTo(S[3 * el[t[0]]], S[3 * el[t[0]] + 1]); ctx.lineTo(S[3 * el[t[1]]], S[3 * el[t[1]] + 1]); ctx.lineTo(S[3 * el[t[2]]], S[3 * el[t[2]] + 1]); }
          });
        });
      }
      ctx.stroke();
    }
    // undeformed outline of the FE model (boundary of the face set) when a mode is displayed
    if (!gl && F && k !== 0 && L.undeformed) this._undeformed(ctx, B, T);
    // FE nodes
    const pickable = !gl || L.nodeLabels ? this._pickable() : null;
    if (!gl && F && L.femNodes) {
      let nd = 0;
      for (let i = 0; i < F.n; i++) {
        if (!pickable[i]) continue;
        const kind = F.kind[i];
        if (kind === 1 && !L.midside) continue;
        const x = S[3 * i], y = S[3 * i + 1];
        if (x < -5 || y < -5 || x > W + 5 || y > H + 5) continue;
        nd++;
        if (kind === 1) { ctx.strokeStyle = T.feMid; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(x, y, 2.8, 0, 6.2832); ctx.stroke(); }
        else { ctx.fillStyle = kind === 0 ? T.feCorner : T.critical; ctx.fillRect(x - 2.3, y - 2.3, 4.6, 4.6); }
      }
      if (nd > 30000) notes.push(`${nd} nodes drawn (slow)`);
    }
    if (!gl && F && L.constrained) {
      ctx.fillStyle = T.constrained;
      for (let i = 0; i < F.n; i++) if (F.constrained[i] && pickable[i]) { const x = S[3 * i], y = S[3 * i + 1]; ctx.fillRect(x - 2.6, y - 2.6, 5.2, 5.2); }
    }
    // interface: preview of the current selection rule (indices) or the built interface field
    if (!gl && F && L.iface && this.ifacePreview) {
      ctx.fillStyle = T.iface; ctx.strokeStyle = T.bg; ctx.lineWidth = 1;
      for (const i of this.ifacePreview) { ctx.beginPath(); ctx.arc(S[3 * i], S[3 * i + 1], 3.2, 0, 6.2832); ctx.fill(); ctx.stroke(); }
    }
    // M13: interface points of the run (drawn on top; for solids they lie inside the volume) at their displayed position
    if (this.iface && L.ifacePts) {
      const P = this.iface.xyz, w = this.iface.w, IP = new Float64Array(3 * P.length);
      ctx.strokeStyle = T.bg; ctx.lineWidth = 1;
      for (let i = 0; i < P.length && !gl; i++) {
        proj(B, P[i][0], P[i][1], P[i][2] + (w && k ? k * w[i] : 0), IP, 3 * i);
        ctx.fillStyle = this.iface.constrained && this.iface.constrained[i] ? T.constrained : T.iface;
        ctx.beginPath(); ctx.arc(IP[3 * i], IP[3 * i + 1], 3.2, 0, 6.2832); ctx.fill(); ctx.stroke();
      }
      if (!gl) this._hit.IP = IP;
      if (panelsOnTop) notes[notes.indexOf(PANEL_NOTE)] = "DLM panels and points drawn over the FE mesh";      // one short line: the legend is beside it
      else if (F && F.solid) notes.push("interface points drawn on top (inside the solid)");
    }
    if (!gl && this.coupling && L.virtual && this.coupling.virtual) {
      ctx.strokeStyle = T.virtual; ctx.lineWidth = 1.2; ctx.beginPath();
      const o = [0, 0, 0];
      for (const v of this.coupling.virtual) { proj(B, v[0], v[1], v[2], o, 0); ctx.moveTo(o[0] - 3, o[1] - 3); ctx.lineTo(o[0] + 3, o[1] + 3); ctx.moveTo(o[0] - 3, o[1] + 3); ctx.lineTo(o[0] + 3, o[1] - 3); }
      ctx.stroke();
    }
    // DLM points and normals
    if (this.aero && (AN || gl)) {
      const o = [0, 0, 0], shown = (_, i) => !this.hiddenPanels.has(i);          // M14: nothing of a panel that is isolated away
      if (!gl && L.loads) { ctx.fillStyle = T.loads; this.aero.load_points.filter(shown).forEach(p => { proj(B, p[0], p[1], p[2], o, 0); ctx.beginPath(); ctx.arc(o[0], o[1], 1.8, 0, 6.2832); ctx.fill(); }); }
      if (!gl && L.colloc) { ctx.fillStyle = T.colloc; this.aero.collocation.filter(shown).forEach(p => { proj(B, p[0], p[1], p[2], o, 0); ctx.beginPath(); ctx.arc(o[0], o[1], 1.8, 0, 6.2832); ctx.fill(); }); }
      if (!gl && L.normals && this.aero.normals) {
        const ln = 0.035 * this.extent, o2 = [0, 0, 0];
        ctx.strokeStyle = T.normal; ctx.lineWidth = 1; ctx.beginPath();
        this.aero.collocation.forEach((p, i) => { if (!shown(p, i)) return; const n = this.aero.normals[i]; proj(B, p[0], p[1], p[2], o, 0); proj(B, p[0] + ln * n[0], p[1] + ln * n[1], p[2] + ln * n[2], o2, 0); ctx.moveTo(o[0], o[1]); ctx.lineTo(o2[0], o2[1]); });
        ctx.stroke();
      }
      if (L.panelIds) {
        const ids = (this.aero.panel_key || this.aero.panels.map((_, i) => String(i))).filter(shown);
        const n = this._labels(ctx, T, this.aero.collocation.filter(shown).map(p => { const q = [0, 0, 0]; proj(B, p[0], p[1], p[2], q, 0); return q; }), ids, T.text);
        if (n.capped) notes.push(`panel ids: ${n.shown} of ${n.total} shown (zoom in)`);
      }
      if (!gl && this.selPanels.size) {
        ctx.strokeStyle = T.select; ctx.lineWidth = 2.4;
        for (const p of this.selPanels) { const q = this.aero.panels[p]; if (!q || !shown(q, p)) continue; ctx.beginPath(); ctx.moveTo(AN[3 * q[0]], AN[3 * q[0] + 1]); for (let r = 1; r < 4; r++) ctx.lineTo(AN[3 * q[r]], AN[3 * q[r] + 1]); ctx.closePath(); ctx.stroke(); }
      }
    }
    if (!gl && this.selPoints.size && this._hit.IP) {
      ctx.strokeStyle = T.select; ctx.lineWidth = 2;
      for (const i of this.selPoints) { ctx.beginPath(); ctx.arc(this._hit.IP[3 * i], this._hit.IP[3 * i + 1], 6, 0, 6.2832); ctx.stroke(); }
    }
    if (L.stations || L.lete || L.chordVec || L.spanDir) this._stations(ctx, B, T);
    // selection
    if (F) {
      if (this.selElems.size) this._selElems(ctx, S, T, !!gl);
      if (!gl && this.selFace && this.selFace.f < F.nf && vis[this.selFace.f]) {
        const o = 8 * this.selFace.f; ctx.beginPath(); ctx.moveTo(S[3 * F.ring[o]], S[3 * F.ring[o] + 1]);
        for (let q = 1; q < 8; q++) ctx.lineTo(S[3 * F.ring[o + q]], S[3 * F.ring[o + q] + 1]);
        ctx.closePath(); ctx.globalAlpha = 0.25; ctx.fillStyle = T.select; ctx.fill(); ctx.globalAlpha = 1; ctx.strokeStyle = T.select; ctx.lineWidth = 2.6; ctx.stroke();
      }
      if (this.selNodes.size) {
        ctx.strokeStyle = T.select; ctx.lineWidth = 2;
        const pts = [], lab = [];
        for (const id of this._shownNodes()) { const i = F.idIndex.get(id); if (i == null) continue; if (!gl) { ctx.beginPath(); ctx.arc(S[3 * i], S[3 * i + 1], 5.5, 0, 6.2832); ctx.stroke(); } pts.push([S[3 * i], S[3 * i + 1], S[3 * i + 2]]); lab.push(String(id)); }
        const n = this._labels(ctx, T, pts, lab, T.select);
        if (n.capped) notes.push(`selected-node labels: ${n.shown} of ${n.total}`);
      }
      if (L.nodeLabels) {
        const pts = [], lab = [];
        for (let i = 0; i < F.n; i++) if (pickable[i] && (L.midside || F.kind[i] !== 1)) { pts.push([S[3 * i], S[3 * i + 1], S[3 * i + 2]]); lab.push(String(F.ids[i])); }
        const n = this._labels(ctx, T, pts, lab, T.muted);
        if (n.capped) notes.push(`node ids: ${n.shown} of ${n.total} shown (label cap ${this.labelLimit}; zoom in)`);
      }
      if (L.elemLabels) {
        const pts = [], lab = [];
        F.conn.forEach((cn, fk) => cn.forEach((e, j) => {
          if (this._elemGone(F.famIds[fk][j])) return;
          const nc = F.families[fk] === "hex20" ? 8 : 4; let x = 0, y = 0, z = 0;
          for (let q = 0; q < nc; q++) { x += S[3 * e[q]]; y += S[3 * e[q] + 1]; z += S[3 * e[q] + 2]; }
          pts.push([x / nc, y / nc, z / nc]); lab.push(String(F.famIds[fk][j]));
        }));
        const n = this._labels(ctx, T, pts, lab, T.elemLabel);
        if (n.capped) notes.push(`element ids: ${n.shown} of ${n.total} shown (zoom in)`);
      }
    }
    if (this._box) {
      const b = this._box; ctx.strokeStyle = T.select; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.2;
      ctx.strokeRect(Math.min(b.x0, b.x1), Math.min(b.y0, b.y1), Math.abs(b.x1 - b.x0), Math.abs(b.y1 - b.y0)); ctx.setLineDash([]);
    }
    if (L.axes) axesGizmo(ctx, this.cam, W, H, T);
    if (L.ruler) this._ruler(ctx, B, T, W, H);
    if (PT && PT.legend) PT.legend(ctx, W, H, T);
    else if (wcol && wmax) colorBar(ctx, W, H, T);
    if (F && this.hiddenElems.size) notes.push(`${this.hiddenElems.size} element(s) hidden (Shift+H restores)`);
    if (this.hiddenPanels.size) notes.push(`${this.hiddenPanels.size} DLM panel(s) hidden`);
    if (this.cam.persp) notes.push("perspective");
    if (this.opacity < 0.9 && this.style === "surface") notes.push("semi-transparent: picks select through the surface");
    if (!gl && F && F.nf > 60000) notes.push(`${F.nf} faces: interaction slow, use wireframe or clipping`);
    this.status = notes.join(" · ");
    if (notes.length) { ctx.font = "11.5px system-ui, Segoe UI, sans-serif"; ctx.fillStyle = T.warning; ctx.fillText(this.status, 12, H - 28); }
    this.lastDrawMs = performance.now() - t0;
  };
  // M14: the picking data of a WebGL2 frame, evaluated when a pick asks for them (same content as a Canvas frame)
  Scene.prototype._lazyHit = function (B, S) {
    const sc = this, F = this.fem, A = this.aero, L = this.layers, I = this.iface, k = this._dispFactor(), memo = {};
    const get = (name, f) => ({ get: () => (name in memo ? memo[name] : (memo[name] = f())) }), w = this.aeroW, iw = I && I.w;
    const pts = (P, z) => { const o = new Float64Array(3 * P.length); for (let i = 0; i < P.length; i++) proj(B, P[i][0], P[i][1], P[i][2] + (z && k ? k * z[i] : 0), o, 3 * i); return o; };
    return Object.defineProperties({}, {
      S: get("S", () => S || (F ? sc._femScreen(B) : null)),
      AN: get("AN", () => (A && (L.aero || L.colloc || L.loads || L.normals || L.panelIds) ? pts(A.nodes, w) : null)),
      IP: get("IP", () => (I && L.ifacePts ? pts(I.xyz, iw) : null)),
      faces: get("faces", () => { const l = []; if (F && L.fem && sc.style !== "wireframe") { const v = sc._faceVisible(); for (let f = 0; f < F.nf; f++) if (v[f]) l.push(f); } return l; }),
      panels: get("panels", () => (A && L.aero ? A.panels.map((_, i) => i).filter(i => !sc.hiddenPanels.has(i)) : [])),
      fdepth: get("fdepth", function () { const H = sc._hit, R = F && F.ring; return Float64Array.from(H.faces, f => { let d = 0; for (let q = 0; q < 8; q++) d += H.S[3 * R[8 * f + q] + 2]; return d / 8; }); }),
    });
  };
  // M14: one picture of the view (pins, PNG export, tests): with WebGL2 both canvases, drawn now, else this canvas
  Scene.prototype.snapshot = function () { this.draw(); return compose(this); };

  Scene.prototype._pickable = function () {
    // nodes on the drawn faces (all nodes of a shell model; the external-surface nodes of a solid), or every node when
    // the "interior nodes" layer is on
    const F = this.fem; if (!F) return null;
    if (this.layers.interior) {
      if (!F._all || F._all.length !== F.n) F._all = new Uint8Array(F.n).fill(1);
      return this._keptNodes() || F._all;                  // M14: only nodes of elements that are still there
    }
    if (!this.hiddenElems.size) return F.surf;
    // M13 S3: with hidden elements, only nodes of the drawn faces are pickable
    const vis = this._faceVisible(), p = new Uint8Array(F.n);
    for (let f = 0; f < F.nf; f++) if (vis[f]) for (let q = 0; q < 8; q++) p[F.ring[8 * f + q]] = 1;
    return p;
  };

  Scene.prototype._outlineEdges = function () {
    const F = this.fem, vis = this._faceVisible(), N = 67108864;      // 2^26: exact pair keys up to 67 million nodes
    if (!F._outline || F._outlineRev !== F.visRev) {     // boundary edges of the drawn faces (segments used once)
      const cnt = new Map(), R = F.ring;
      for (let f = 0; f < F.nf; f++) if (vis[f]) for (let q = 0; q < 8; q++) { const a = R[8 * f + q], b = R[8 * f + (q + 1) % 8], key = a < b ? a * N + b : b * N + a; cnt.set(key, (cnt.get(key) || 0) + 1); }
      const out = []; cnt.forEach((n, key) => { if (n === 1) out.push(Math.floor(key / N), key % N); });
      F._outline = Int32Array.from(out); F._outlineRev = F.visRev;
    }
    return F._outline;
  };
  Scene.prototype._undeformed = function (ctx, B, T) {
    const o = [0, 0, 0], o2 = [0, 0, 0], X = this.fem.xyz, E = this._outlineEdges();
    ctx.setLineDash([5, 4]); ctx.strokeStyle = T.undeformed; ctx.lineWidth = 1; ctx.beginPath();
    for (let i = 0; i < E.length; i += 2) { const a = E[i], b = E[i + 1]; proj(B, X[3 * a], X[3 * a + 1], X[3 * a + 2], o, 0); proj(B, X[3 * b], X[3 * b + 1], X[3 * b + 2], o2, 0); ctx.moveTo(o[0], o[1]); ctx.lineTo(o2[0], o2[1]); }
    ctx.stroke(); ctx.setLineDash([]);
  };

  Scene.prototype._selElems = function (ctx, S, T, labelsOnly) {
    const F = this.fem;
    ctx.strokeStyle = T.select; ctx.lineWidth = 2.2; ctx.beginPath();
    const pts = [], lab = [];
    for (const id of this._shownElems()) {
      const ix = F.elemIndex.get(id);
      const fam = F.families[ix[0]], e = F.conn[ix[0]][ix[1]];
      const E = fam === "hex20" ? HEX20_EDGES : QUAD8_EDGES;
      if (!labelsOnly) for (const t of E) { ctx.moveTo(S[3 * e[t[0]]], S[3 * e[t[0]] + 1]); ctx.lineTo(S[3 * e[t[1]]], S[3 * e[t[1]] + 1]); ctx.lineTo(S[3 * e[t[2]]], S[3 * e[t[2]] + 1]); }
      const nc = fam === "hex20" ? 8 : 4; let x = 0, y = 0;
      for (let q = 0; q < nc; q++) { x += S[3 * e[q]]; y += S[3 * e[q] + 1]; }
      pts.push([x / nc, y / nc, 0]); lab.push("E" + id);
    }
    ctx.stroke();
    this._labels(ctx, T, pts, lab, T.select);
  };

  Scene.prototype._ruler = function (ctx, B, T, W, H) {
    // scale bar: exact only for the orthographic projection (constant pixels per metre); perspective: not drawn
    ctx.save(); ctx.font = "11px system-ui, Segoe UI, sans-serif"; ctx.fillStyle = T.muted; ctx.strokeStyle = T.text;
    const x0 = 100, y0 = H - 18;
    if (B.persp) { ctx.fillText("scale bar: n/a in perspective", x0, y0); ctx.restore(); return; }
    const pxPerM = B.s, raw = 120 / pxPerM, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const L = [1, 2, 5, 10].map(f => f * mag).filter(v => v <= raw).pop() || mag, w = L * pxPerM;
    ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0 + w, y0); ctx.moveTo(x0, y0 - 4); ctx.lineTo(x0, y0 + 4); ctx.moveTo(x0 + w, y0 - 4); ctx.lineTo(x0 + w, y0 + 4); ctx.stroke();
    ctx.fillStyle = T.text; ctx.fillText(`${+L.toPrecision(3)} m (orthographic)`, x0 + w + 6, y0 + 4);
    ctx.restore();
  };

  Scene.prototype._refPlane = function (ctx, B, T, labelOnly) {
    const b = this.bounds(); if (!b) return;
    const z = this.aero.reference_plane.z_m, m = 0.05 * this.extent, o = [0, 0, 0];
    const P = [[b.lo[0] - m, b.lo[1] - m], [b.hi[0] + m, b.lo[1] - m], [b.hi[0] + m, b.hi[1] + m], [b.lo[0] - m, b.hi[1] + m]];
    if (!labelOnly) {
      ctx.beginPath();
      P.forEach((p, i) => { proj(B, p[0], p[1], z, o, 0); i ? ctx.lineTo(o[0], o[1]) : ctx.moveTo(o[0], o[1]); });
      ctx.closePath(); ctx.fillStyle = T.plane; ctx.fill(); ctx.strokeStyle = T.planeEdge; ctx.setLineDash([3, 3]); ctx.lineWidth = 1; ctx.stroke(); ctx.setLineDash([]);
    }
    proj(B, b.lo[0] - m, b.lo[1] - m, z, o, 0);
    ctx.fillStyle = T.muted; ctx.font = "11px system-ui, Segoe UI, sans-serif"; ctx.fillText(`DLM reference plane z = ${z.toPrecision(4)} m`, o[0] + 4, o[1] + 14);
  };

  Scene.prototype._stations = function (ctx, B, T) {
    const L = this.layers, o = [0, 0, 0], o2 = [0, 0, 0];
    const built = this.aero && this.aero.stations && this.aero.stations.length ? this.aero.stations : null;
    const st = built ? built.map(s => ({ id: s.id, le: s.le, te: s.te })) : this.refs;
    if (!st.length) return;
    ctx.font = "11.5px system-ui, Segoe UI, sans-serif";
    const P = (p) => { const q = [0, 0, 0]; proj(B, p[0], p[1], p[2], q, 0); return q; };
    if (L.lete) {                                     // LE and TE lines through consecutive stations
      for (const [key, col] of [["le", T.le], ["te", T.te]]) {
        ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.beginPath(); let first = true;
        for (const s of st) { if (!s[key]) { first = true; continue; } const q = P(s[key]); first ? ctx.moveTo(q[0], q[1]) : ctx.lineTo(q[0], q[1]); first = false; }
        ctx.stroke();
      }
    }
    for (const s of st) {
      const a = s.le && P(s.le), b = s.te && P(s.te);
      if (L.stations && a && b) { ctx.strokeStyle = T.station; ctx.lineWidth = 1.6; ctx.setLineDash(built ? [] : [4, 3]); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); ctx.setLineDash([]); }
      if (L.chordVec && a && b) arrow(ctx, a, b, T.station, 9);
      if (a) { ctx.fillStyle = T.le; ctx.beginPath(); ctx.arc(a[0], a[1], 4.5, 0, 6.2832); ctx.fill(); }
      if (b) { ctx.fillStyle = T.te; ctx.beginPath(); ctx.rect(b[0] - 4, b[1] - 4, 8, 8); ctx.fill(); }
      if (a || b) { const q = a || b; ctx.fillStyle = T.text; ctx.fillText(s.id + (built ? "" : " (pending)"), q[0] - 8, q[1] - 9); }
    }
    if (L.spanDir && this.aero && this.aero.segments) {
      const byId = new Map(st.map(s => [s.id, s]));
      for (const g of this.aero.segments) {
        const A = byId.get(g.stations[0]); if (!A || !A.le) continue;
        const l = 0.22 * g.le_length_m, p0 = A.le, p1 = [p0[0] + l * g.span_dir[0], p0[1] + l * g.span_dir[1], p0[2] + l * g.span_dir[2]];
        proj(B, p0[0], p0[1], p0[2], o, 0); proj(B, p1[0], p1[1], p1[2], o2, 0);
        ctx.setLineDash([2, 2]); arrow(ctx, o, o2, T.span, 8); ctx.setLineDash([]);
        ctx.fillStyle = T.span; ctx.fillText(`span ${g.id}`, o2[0] + 4, o2[1] + 4);
      }
    }
    if (L.chordVec && built) {
      const s = built[0], a = P(s.le), b = P(s.te);
      ctx.fillStyle = T.station; ctx.fillText(`chord ${s.chord_m.toPrecision(4)} m`, 0.5 * (a[0] + b[0]) + 4, 0.5 * (a[1] + b[1]) + 14);
    }
  };

  Scene.prototype._labels = function (ctx, T, pts, labels, col) {
    // at most labelLimit labels: those on screen, front-most first
    const W = this.c.clientWidth, H = this.c.clientHeight, idx = [];
    for (let i = 0; i < pts.length; i++) { const p = pts[i]; if (p[0] >= 0 && p[1] >= 0 && p[0] <= W && p[1] <= H) idx.push(i); }
    idx.sort((a, b) => pts[b][2] - pts[a][2]);
    const shown = idx.slice(0, this.labelLimit);
    ctx.font = "10.5px ui-monospace, Consolas, monospace"; ctx.lineWidth = 3; ctx.strokeStyle = T.bg; ctx.fillStyle = col;
    for (const i of shown) { const p = pts[i]; ctx.strokeText(labels[i], p[0] + 4, p[1] - 4); ctx.fillText(labels[i], p[0] + 4, p[1] - 4); }
    return { shown: shown.length, total: idx.length, capped: idx.length > shown.length };
  };

  // ---------------------------------------------------------------------------------------------- picking
  // All picks read the screen coordinates of the LAST draw (this._hit), i.e. exactly the displayed geometry.
  // M14: with WebGL2 the front-most face / panel comes from the identifier pass of the same frame (depth per position, also
  // for intersecting surfaces); nodes, markers and the rules below are common. ask(): undefined = use the Canvas rule.
  Scene.prototype._ask = function (f) {
    if (!this._gl || !this._hit) return undefined;
    try { return f(this._gl); } catch (e) { this._gl = null; root.GUI.render.failed(this, e); this.draw(); return undefined; }
  };
  function inRing(x, y, S, R, o) {               // point in the 8-node ring polygon (screen)
    let ins = false;
    for (let i = 0, j = 7; i < 8; j = i++) {
      const a = 3 * R[o + i], b = 3 * R[o + j], ay = S[a + 1], by = S[b + 1];
      if ((ay > y) !== (by > y) && x < (S[b] - S[a]) * (y - ay) / (by - ay) + S[a]) ins = !ins;
    }
    return ins;
  }
  Scene.prototype.pickNode = function (x, y, rad) {
    const F = this.fem, S = this._hit && this._hit.S; if (!F || !S) return null;
    // occlusion: when a face is drawn under the cursor, only the 8 nodes of the front-most face compete (a click never
    // selects a node hidden behind the visible surface); otherwise the nearest pickable node
    rad = rad || 7;
    const skipMid = !this.layers.midside && this.layers.femNodes;
    const gone = this._beyond(S), ok = (i) => !(skipMid && F.kind[i] === 1) && !gone(i);
    const top = this._occludes() ? this._topFace(x, y) : null;
    let best = null;
    const test = (i) => { if (!ok(i)) return; const d = Math.hypot(S[3 * i] - x, S[3 * i + 1] - y); if (d <= rad && (!best || d < best.d)) best = { i, d }; };
    if (top) { for (let q = 0; q < 8; q++) test(F.ring[8 * top.f + q]); }
    else { const pk = this._pickable(); for (let i = 0; i < F.n; i++) if (pk[i]) test(i); }
    return best ? F.ids[best.i] : null;
  };
  // M14: perspective: WebGL2 does not draw what is nearer to the eye than 5 % of the eye distance, so it is not selected either
  Scene.prototype._beyond = function (S) { const D = PERSP_DIST * this.extent, on = this._gl && this.cam.persp; return (i) => on && D - S[3 * i + 2] < 0.05 * D; };
  Scene.prototype._topFace = function (x, y) {
    // front-most drawn face under (x, y): {f, depth} or null
    if (!this.fem || !this._hit) return null;
    const id = this._ask(g => g.faceAt(x, y)); if (id !== undefined) return id < 0 ? null : { f: id };
    const F = this.fem, H = this._hit; if (!H.S) return null;
    const S = H.S, R = F.ring, list = H.faces, dep = H.fdepth;
    let top = null, td = -Infinity;
    for (let i = 0; i < list.length; i++) {
      if (dep[i] <= td) continue;
      const f = list[i], o = 8 * f;
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (let q = 0; q < 8; q++) { const j = 3 * R[o + q], sx = S[j], sy = S[j + 1]; if (sx < x0) x0 = sx; if (sx > x1) x1 = sx; if (sy < y0) y0 = sy; if (sy > y1) y1 = sy; }
      if (x < x0 || x > x1 || y < y0 || y > y1) continue;
      if (inRing(x, y, S, R, o)) { top = f; td = dep[i]; }
    }
    return top == null ? null : { f: top, depth: td };
  };
  Scene.prototype.pickFace = function (x, y) {
    const F = this.fem, top = this._topFace(x, y);
    if (!top) return null;
    const o = 8 * top.f, ring = []; for (let q = 0; q < 8; q++) ring.push(F.ids[F.ring[o + q]]);
    return { kind: "element", id: F.faceElem[top.f], f: top.f, local: F.faceLocal[top.f], family: F.families[F.faces.family[top.f]], ring };
  };
  Scene.prototype.pickPanel = function (x, y) {
    // front-most DLM panel under (x, y), on the displayed (possibly deformed) panel corners
    if (!this.aero || !this._hit) return null;
    const id = this._ask(g => g.panelAt(x, y)); if (id !== undefined) return id < 0 ? null : id;
    if (!this._hit.AN) return null;
    const AN = this._hit.AN, P = this.aero.panels; let top = null, td = -Infinity;
    for (const p of this._hit.panels) {
      const q = P[p]; let ins = false, d = 0;
      for (let i = 0, j = 3; i < 4; j = i++) {
        const a = 3 * q[i], b = 3 * q[j], ay = AN[a + 1], by = AN[b + 1];
        if ((ay > y) !== (by > y) && x < (AN[b] - AN[a]) * (y - ay) / (by - ay) + AN[a]) ins = !ins;
        d += AN[a + 2];
      }
      if (ins && d / 4 > td) { top = p; td = d / 4; }
    }
    return top;
  };
  Scene.prototype.pickPoint = function (x, y, rad) {
    // nearest drawn interface point marker within rad [px]
    const IP = this._hit && this._hit.IP; if (!IP) return null;
    rad = rad || 7; let best = null, bd = rad;
    for (let i = 0; i < IP.length / 3; i++) { const d = Math.hypot(IP[3 * i] - x, IP[3 * i + 1] - y); if (d <= bd) { best = i; bd = d; } }
    return best;
  };
  Scene.prototype._occludes = function () {
    // the same rule for a click and for the box: in the opaque surface style the visible skin hides what lies behind it;
    // wireframe, transparent and "interior nodes" select through the model
    return this.style === "surface" && this.opacity >= 0.9 && !this.layers.interior;
  };
  Scene.prototype._faceIndex = function () {
    // screen-space bins of the drawn faces (bounding boxes), for front-most-face queries at many points
    const F = this.fem, S = this._hit.S, list = this._hit.faces, G = 64, R = F.ring;
    const bb = new Float64Array(4 * list.length);
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (let k = 0; k < list.length; k++) {
      let a = Infinity, b = Infinity, c = -Infinity, d = -Infinity; const o = 8 * list[k];
      for (let q = 0; q < 8; q++) { const j = 3 * R[o + q], x = S[j], y = S[j + 1]; if (x < a) a = x; if (x > c) c = x; if (y < b) b = y; if (y > d) d = y; }
      bb[4 * k] = a; bb[4 * k + 1] = b; bb[4 * k + 2] = c; bb[4 * k + 3] = d;
      if (a < x0) x0 = a; if (c > x1) x1 = c; if (b < y0) y0 = b; if (d > y1) y1 = d;
    }
    const cw = Math.max((x1 - x0) / G, 1e-9), ch = Math.max((y1 - y0) / G, 1e-9), cells = Array.from({ length: G * G }, () => []);
    const cl = (v) => Math.max(0, Math.min(G - 1, Math.floor(v)));
    for (let k = 0; k < list.length; k++)
      for (let i = cl((bb[4 * k] - x0) / cw); i <= cl((bb[4 * k + 2] - x0) / cw); i++) for (let j = cl((bb[4 * k + 1] - y0) / ch); j <= cl((bb[4 * k + 3] - y0) / ch); j++) cells[i * G + j].push(k);
    return { list, bb, cells, G, x0, y0, cw, ch, x1, y1 };
  };
  Scene.prototype._topFaceAt = function (ix, x, y) {
    if (x < ix.x0 || x > ix.x1 || y < ix.y0 || y > ix.y1) return null;
    const i = Math.min(ix.G - 1, Math.floor((x - ix.x0) / ix.cw)), j = Math.min(ix.G - 1, Math.floor((y - ix.y0) / ix.ch));
    const S = this._hit.S, R = this.fem.ring, dep = this._hit.fdepth;
    let top = -1;
    for (const k of ix.cells[i * ix.G + j]) if ((top < 0 || dep[k] > dep[top]) && inRing(x, y, S, R, 8 * ix.list[k])) top = k;
    return top < 0 ? null : top;
  };
  Scene.prototype.boxNodes = function (b) {
    // pickable nodes inside the rectangle; in the opaque surface style only the VISIBLE ones (as for a click): a node is
    // visible when one of its drawn faces is the front-most face just inside that face next to the node
    const F = this.fem, S = this._hit && this._hit.S; if (!F || !S) return [];
    const x0 = Math.min(b.x0, b.x1), x1 = Math.max(b.x0, b.x1), y0 = Math.min(b.y0, b.y1), y1 = Math.max(b.y0, b.y1);
    const pk = this._pickable(), cand = [], gone = this._beyond(S);
    for (let i = 0; i < F.n; i++) if (pk[i] && !gone(i) && S[3 * i] >= x0 && S[3 * i] <= x1 && S[3 * i + 1] >= y0 && S[3 * i + 1] <= y1) cand.push(i);
    if (!this._occludes() || !this._hit.faces.length) return cand.map(i => F.ids[i]);
    const map = this._ask(g => g.faceCaster(this));            // M14: depth at the position itself, also for intersecting faces
    const ix = map ? { list: this._hit.faces } : this._faceIndex(), slot = new Int32Array(F.n).fill(-1), adj = cand.map(() => []), R = F.ring;
    cand.forEach((i, c) => { slot[i] = c; });
    for (let k = 0; k < ix.list.length; k++) { const o = 8 * ix.list[k]; for (let q = 0; q < 8; q++) { const s = slot[R[o + q]]; if (s >= 0) adj[s].push(k); } }
    const out = [];
    cand.forEach((i, c) => {
      const sx = S[3 * i], sy = S[3 * i + 1];
      if (!adj[c].length) { if (map ? map(sx, sy) < 0 : this._topFaceAt(ix, sx, sy) == null) out.push(F.ids[i]); return; }
      for (const k of adj[c]) {
        const o = 8 * ix.list[k]; let cx = 0, cy = 0;
        for (let q = 0; q < 8; q++) { cx += S[3 * R[o + q]]; cy += S[3 * R[o + q] + 1]; } cx /= 8; cy /= 8;
        const t = Math.min(0.2, 0.5 / Math.max(Math.hypot(cx - sx, cy - sy), 1e-9));      // M14: at most half a pixel from the node
        const px = sx + t * (cx - sx), py = sy + t * (cy - sy), top = map ? map(px, py) : -1;
        if (map ? adj[c].some(j => ix.list[j] === top) : this._topFaceAt(ix, px, py) === k) { out.push(F.ids[i]); return; }
      }
    });
    return out;
  };
  // the tool decides what a click selects; returns [kind, ids, info]
  Scene.prototype.pickAt = function (x, y) {
    if (this.tool === "element") {
      const hit = this.pickFace(x, y);
      if (hit) return ["elements", [hit.id], hit];
      const p = this.pickPanel(x, y);
      return p == null ? ["none", [], null] : ["panel", [p], null];
    }
    if (this.tool === "panel") { const p = this.pickPanel(x, y); return p == null ? ["none", [], null] : ["panel", [p], null]; }
    if (this.tool === "point") { const p = this.pickPoint(x, y, 8); return p == null ? ["none", [], null] : ["point", [p], null]; }
    const id = this.pickNode(x, y, 8);
    return id == null ? ["none", [], null] : ["nodes", [id], null];
  };

  Scene.prototype._bind = function () {
    const c = this.c;
    c.addEventListener("contextmenu", e => e.preventDefault());
    c.addEventListener("pointerdown", e => {
      try { c.setPointerCapture(e.pointerId); } catch (err) { /* synthetic events (tests) have no active pointer */ }
      const r = c.getBoundingClientRect();
      const box = this.tool === "box" && e.button === 0 && !e.altKey;
      this._drag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, pan: e.button === 2 || e.button === 1 || (e.shiftKey && !box), box };
      if (box) this._box = { x0: e.clientX - r.left, y0: e.clientY - r.top, x1: e.clientX - r.left, y1: e.clientY - r.top };
    });
    c.addEventListener("pointermove", e => {
      const d = this._drag; if (!d) return;
      const dx = e.clientX - d.x, dy = e.clientY - d.y; d.x = e.clientX; d.y = e.clientY; if (Math.hypot(d.x - d.x0, d.y - d.y0) >= 4) d.moved = true;      // also when it ends where it began
      if (d.box) { const r = c.getBoundingClientRect(); this._box.x1 = e.clientX - r.left; this._box.y1 = e.clientY - r.top; }
      else if (d.pan) { this.cam.panX += dx; this.cam.panY += dy; }
      else { this.cam.yaw += 0.008 * dx; this.cam.pitch = Math.max(-1.55, Math.min(1.55, this.cam.pitch + 0.008 * dy)); }
      this._redraw();
    });
    c.addEventListener("pointerup", e => {
      const d = this._drag; this._drag = null;
      const op = e.shiftKey ? "extend" : (e.ctrlKey || e.metaKey) ? "remove" : this.op;
      const r = c.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
      if (d && d.box) {
        const b = this._box; this._box = null;
        if (Math.hypot(b.x1 - b.x0, b.y1 - b.y0) >= 4) { if (this.onPick) this.onPick("nodes", this.boxNodes(b), op); return; }
      }
      if (!d || d.moved || Math.hypot(e.clientX - d.x0, e.clientY - d.y0) >= 4) { this.draw(); if (d && this.onCamera) this.onCamera(); return; }
      if (e.button === 0 && this.onLegend && this.onLegend(x, y)) return;                                          // M14.1: legend_edit.js
      if (this._pending) { this.draw(); }               // the pick refers to the geometry on screen
      const [kind, ids, info] = this.pickAt(x, y);
      if (this.onPick) this.onPick(kind, ids, op, info);
    });
    c.addEventListener("wheel", e => {
      e.preventDefault();
      const r = c.getBoundingClientRect(), mx = e.clientX - r.left - c.clientWidth / 2, my = e.clientY - r.top - c.clientHeight / 2;
      const f = Math.exp(-0.0015 * e.deltaY), z0 = this.cam.zoom, z1 = Math.max(0.1, Math.min(200, z0 * f)), k = z1 / z0;
      this.cam.panX = mx - k * (mx - this.cam.panX); this.cam.panY = my - k * (my - this.cam.panY); this.cam.zoom = z1;
      this._redraw(); if (this.onCamera) this.onCamera();
    }, { passive: false });
    new ResizeObserver(() => this.draw()).observe(c);
  };
  // M13: interactive camera moves are batched to one draw per animation frame
  Scene.prototype._redraw = function () {
    if (this._pending) return;
    this._pending = true;
    requestAnimationFrame(() => { this._pending = false; this.draw(); });
  };

  // ---------------------------------------------------------------------------------------------- helpers
  function arrow(ctx, a, b, col, h) {
    const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy); if (L < 1) return;
    const ux = dx / L, uy = dy / L;
    ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(b[0], b[1]); ctx.lineTo(b[0] - h * ux + 0.5 * h * uy, b[1] - h * uy - 0.5 * h * ux);
    ctx.lineTo(b[0] - h * ux - 0.5 * h * uy, b[1] - h * uy + 0.5 * h * ux); ctx.closePath(); ctx.fill();
  }
  function axesGizmo(ctx, cam, W, H, T) {
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const o = [46, H - 56], L = 30;
    ctx.font = "11px system-ui, Segoe UI, sans-serif";
    for (const [n, v] of [["x", [1, 0, 0]], ["y", [0, 1, 0]], ["z", [0, 0, 1]]]) {
      const xr = cy * v[0] - sy * v[1], yr = sy * v[0] + cy * v[1], up = sp * yr + cp * v[2];
      ctx.strokeStyle = T.muted; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(o[0] + L * xr, o[1] - L * up); ctx.stroke();
      ctx.fillStyle = T.text; ctx.fillText(n, o[0] + (L + 7) * xr - 3, o[1] - (L + 7) * up + 4);
    }
    ctx.fillStyle = T.muted; ctx.fillText("aero frame", o[0] - 26, o[1] + 44);
  }
  function colorBar(ctx, W, H, T) {
    const x0 = W - 150, y0 = H - 30, w = 120;
    for (let i = 0; i < w; i++) { ctx.fillStyle = diverging(2 * i / (w - 1) - 1, T, 1); ctx.fillRect(x0 + i, y0, 1, 8); }
    ctx.fillStyle = T.muted; ctx.font = "11px system-ui, Segoe UI, sans-serif";
    ctx.fillText("-max", x0 - 2, y0 - 4); ctx.fillText("0", x0 + w / 2 - 3, y0 - 4); ctx.fillText("+max", x0 + w - 26, y0 - 4);
    ctx.fillText("w (z up), display", x0, y0 + 21);
  }
  function hexRgb(h) { h = h.trim(); if (h[0] !== "#") return [128, 128, 128]; const n = parseInt(h.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }
  function shade(rgb, f, a) { return `rgba(${Math.round(rgb[0] * f)},${Math.round(rgb[1] * f)},${Math.round(rgb[2] * f)},${a})`; }
  function diverging(t, T, a) {
    t = Math.max(-1, Math.min(1, t));
    const mid = hexRgb(T.divMid), end = hexRgb(t < 0 ? T.divNeg : T.divPos), u = Math.abs(t);
    const c = mid.map((m, i) => Math.round(m + (end[i] - m) * u));
    return `rgba(${c[0]},${c[1]},${c[2]},${a})`;
  }
  let _lut = null, _lutKey = null;
  function divergingLut(T) {                         // M14: the colours of diverging() at t = -1 .. 1 (255 steps)
    const key = T.divNeg + T.divMid + T.divPos; if (_lutKey === key) return _lut;
    const o = new Uint8Array(4 * 259);
    for (let i = 0; i < 259; i++) { const c = diverging(Math.min(1, i / 127 - 1), T, 1).match(/[\d.]+/g); for (let j = 0; j < 3; j++) o[4 * i + j] = +c[j]; o[4 * i + 3] = 255; }
    _lut = o; _lutKey = key; return o;
  }
  function compose(view) {
    if (!view._gl) return view.c;
    const o = document.createElement("canvas"), x = o.getContext("2d"); o.width = view.c.width; o.height = view.c.height;
    x.drawImage(view.render.canvas, 0, 0); x.drawImage(view.c, 0, 0); return o;       // same task as the draw: the picture is still there
  }
  let _theme = null, _themeKey = null;
  function theme() {
    // computed once per theme switch (getComputedStyle per draw was a measurable cost)
    const key = document.documentElement.dataset.theme || "";
    if (_theme && _themeKey === key) return _theme;
    const cs = getComputedStyle(document.documentElement), v = n => cs.getPropertyValue(n).trim();
    const th = { bg: v("--surface-1"), text: v("--text-primary"), muted: v("--text-secondary"), aeroFill: v("--aero-fill"),
      aeroEdge: v("--aero-edge"), femRgb: hexRgb(v("--fem-face")), femEdge: v("--fem-edge"), feCorner: v("--fe-corner"),
      feMid: v("--fe-mid"), constrained: v("--constrained"), colloc: v("--colloc"), loads: v("--loads"), normal: v("--normal"),
      undeformed: v("--undeformed"), select: v("--select"), divNeg: v("--div-neg"), divPos: v("--div-pos"), divMid: v("--div-mid"),
      iface: v("--struct-point"), virtual: v("--series-5"), le: v("--le"), te: v("--te"), station: v("--station"), span: v("--span"),
      plane: v("--plane"), planeEdge: v("--plane-edge"), warning: v("--warning"), critical: v("--critical"), elemLabel: v("--series-3") };
    if (th.bg) { _theme = th; _themeKey = key; }       // never cache a theme read before the stylesheet applied
    return th;
  }

  root.GUI = root.GUI || {};
  root.GUI.Scene = Scene;
  root.GUI.Scene.VIEWS = VIEWS;
  root.GUI.Scene.proj = proj;
  root.GUI.Scene.divergingLut = divergingLut;
  root.GUI.Scene.compose = compose;
})(window);
