/* M14 WebGL2 renderer (docs/m14_preregistration.md section 2). Direct WebGL2, no library.
 * Draws indexed surfaces, lines of a given screen width and point markers, and returns the identifier of the front-most
 * primitive at a screen position. It knows no engineering quantity: the caller (gl_scene.js) supplies positions, complex
 * displacements, one colour code per primitive and the colour table.
 *   position   x + kc Re(u) + ks Im(u), kc = k cos(theta), ks = -k sin(theta)        (k = display factor of the scene)
 *   projection the equations of GUI.Scene.proj (orthographic / perspective), evaluated on the GPU with w = (D - d) / D
 *   colour     texelFetch(table, code[primitive]): exact table colours, no interpolation, no second mapping rule
 *   identifier primitive index + 1 in an RGBA8 target; same vertex shader, depth test and index list as the picture */
(function (root) {
  "use strict";
  const NEAR = 0.05;                     // eye-distance ratio w below which nothing is drawn (proj limits w there)
  const CODE_W = 1024;                   // width of the code texture
  const COMMON = `#version 300 es
precision highp float; precision highp int; precision highp usampler2D;
`;
  const CAMERA = `
uniform vec3 uCen, uRight, uUp, uDepth;  // camera rows; uCen: rotation centre relative to the buffer origin
uniform vec4 uScr;                       // 2 s / W, 2 s / H, 2 panX / W, 2 panY / H
uniform vec4 uZ;                         // z_clip = x w + y + z d;  w: 1 / D for the perspective projection, else 0
uniform float uBias;                     // shift towards the viewer in z_ndc
uniform vec2 uK;                         // kc, ks
uniform vec4 uPick;                      // sub-picture: centre (ndc), scale
vec4 toClip(vec3 p) {
  p -= uCen;
  float d = dot(uDepth, p), w = 1.0 - d * uZ.w;
  vec2 q = vec2(uScr.x * dot(uRight, p) + uScr.z * w, uScr.y * dot(uUp, p) - uScr.w * w);
  return vec4((q - uPick.xy * w) * uPick.zw, uZ.x * w + uZ.y + uZ.z * d - uBias * w, w);
}
`;
  const SURF_VS = COMMON + CAMERA + `
layout(location=0) in vec3 aPos; layout(location=1) in vec3 aRe; layout(location=2) in vec3 aIm;
layout(location=3) in vec3 aNrm; layout(location=4) in uint aPrim;
uniform vec3 uView;
flat out uint vPrim; flat out float vLam;
void main() { vPrim = aPrim; vLam = 0.45 + 0.55 * abs(dot(aNrm, uView)); gl_Position = toClip(aPos + uK.x * aRe + uK.y * aIm); }
`;
  const SURF_FS = COMMON + `
flat in uint vPrim; flat in float vLam; out vec4 o;
uniform usampler2D uCodes; uniform sampler2D uLut; uniform int uMode; uniform vec4 uColor, uColor2; uniform uint uSplit;  // primitives from uSplit on: uColor2
void main() {
  if (uMode == 2) { uint n = vPrim + 1u; o = vec4(n & 255u, (n >> 8) & 255u, (n >> 16) & 255u, n >> 24) / 255.0; return; }
  if (uMode == 1) { uint c = texelFetch(uCodes, ivec2(int(vPrim) % ${CODE_W}, int(vPrim) / ${CODE_W}), 0).r; o = vec4(texelFetch(uLut, ivec2(int(c), 0), 0).rgb, uColor.a); return; }
  vec4 c = vPrim >= uSplit ? uColor2 : uColor; o = vec4(uMode == 3 ? c.rgb * vLam : c.rgb, c.a);
}
`;
  const LINE_VS = COMMON + CAMERA + `
layout(location=0) in vec3 aA; layout(location=1) in vec3 aARe; layout(location=2) in vec3 aAIm;
layout(location=3) in vec3 aB; layout(location=4) in vec3 aBRe; layout(location=5) in vec3 aBIm;
uniform vec2 uPx;                        // picture size [device px]
uniform float uWidth;
out float vS; out float vWs;
void main() {
  vec4 a = toClip(aA + uK.x * aARe + uK.y * aAIm), b = toClip(aB + uK.x * aBRe + uK.y * aBIm);
  vS = 0.0; vWs = 1.0;
  if (a.w < ${NEAR} && b.w < ${NEAR}) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  if (a.w < ${NEAR}) a = mix(a, b, (${NEAR} - a.w) / (b.w - a.w)); else if (b.w < ${NEAR}) b = mix(b, a, (${NEAR} - b.w) / (a.w - b.w));
  vec2 pa = 0.5 * uPx * a.xy / a.w, pb = 0.5 * uPx * b.xy / b.w, t = pb - pa; float len = length(t);
  t = len > 1e-4 ? t / len : vec2(1.0, 0.0);
  bool end = (gl_VertexID & 1) == 1; float side = (gl_VertexID & 2) == 2 ? 1.0 : -1.0;
  vec4 c = end ? b : a;
  c.xy += (vec2(-t.y, t.x) * side * 0.5 * uWidth) * 2.0 / uPx * c.w;
  vWs = c.w; vS = (end ? len : 0.0) * c.w;
  gl_Position = c;
}
`;
  const LINE_FS = COMMON + `
in float vS; in float vWs; out vec4 o; uniform vec4 uColor; uniform vec2 uDash;
void main() { if (uDash.x > 0.0 && mod(vS / vWs, uDash.x + uDash.y) > uDash.x) discard; o = uColor; }
`;
  const PT_VS = COMMON + CAMERA + `
layout(location=0) in vec3 aPos; layout(location=1) in vec3 aRe; layout(location=2) in vec3 aIm;
uniform float uSize;
void main() { gl_Position = toClip(aPos + uK.x * aRe + uK.y * aIm); gl_PointSize = uSize + 2.0; }
`;
  const PT_FS = COMMON + `
out vec4 o; uniform vec4 uColor, uBorder; uniform float uSize, uLine; uniform int uShape;   // 0 disc, 1 square, 2 ring, 3 cross
void main() {
  vec2 p = (gl_PointCoord - 0.5) * (uSize + 2.0); float h = 0.5 * uSize, r = uShape == 1 ? max(abs(p.x), abs(p.y)) : length(p), a;
  if (uShape == 3) a = clamp(0.5 * uLine + 0.5 - abs(abs(p.x) - abs(p.y)) * 0.7071, 0.0, 1.0) * step(max(abs(p.x), abs(p.y)), h);
  else a = clamp(h + 0.5 - r, 0.0, 1.0);
  if (uShape == 2) a *= clamp(r - (h - uLine) + 0.5, 0.0, 1.0);
  vec4 c = uColor; if (uBorder.a > 0.0 && uShape < 2 && r > h - uLine) c = uBorder;
  if (a <= 0.0) discard; o = vec4(c.rgb, c.a * a);
}
`;

  function GLError(code, message) { const e = new Error(message); e.code = code; return e; }

  function Renderer(canvas) {
    this.canvas = canvas; this.bytes = 0; this.objects = new Set();
    let why = ""; const onErr = (e) => { why = e.statusMessage || ""; };
    canvas.addEventListener("webglcontextcreationerror", onErr);
    const gl = canvas.getContext("webgl2", { alpha: false, antialias: true, depth: true, stencil: true, preserveDrawingBuffer: false, powerPreference: "high-performance" });
    canvas.removeEventListener("webglcontextcreationerror", onErr);
    if (!gl) throw GLError("NO_CONTEXT", "WebGL2 context not available" + (why ? ": " + why : typeof WebGL2RenderingContext === "undefined" ? ": the browser has no WebGL2" : ""));
    this.gl = gl;
    const e = gl.getExtension("WEBGL_debug_renderer_info");
    this.info = { gpu: String(gl.getParameter(e ? e.UNMASKED_RENDERER_WEBGL : gl.RENDERER)), version: String(gl.getParameter(gl.VERSION)), samples: gl.getParameter(gl.SAMPLES), max_texture: gl.getParameter(gl.MAX_TEXTURE_SIZE) };
    this.info.software = /swiftshader|llvmpipe|softpipe|basic render|software|warp/i.test(this.info.gpu);
    this.surf = this._program("surface", SURF_VS, SURF_FS); this.line = this._program("line", LINE_VS, LINE_FS); this.pt = this._program("point", PT_VS, PT_FS);
    this.noCodes = this._texture();                                  // a complete integer texture for draws without codes
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16UI, 1, 1, 0, gl.RED_INTEGER, gl.UNSIGNED_SHORT, new Uint16Array(1));
    this.lut = this._texture(); this.lutKey = null;
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 259, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(259 * 4));
    this._selfTest();
  }
  Renderer.prototype._program = function (name, vs, fs) {
    const gl = this.gl, p = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw GLError("SHADER", `${name} shader not accepted: ${(gl.getShaderInfoLog(s) || "").slice(0, 300)}`);
      gl.attachShader(p, s); gl.deleteShader(s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw gl.isContextLost() ? GLError("LOST", "graphics context lost") : GLError("SHADER", `${name} program not accepted: ${(gl.getProgramInfoLog(p) || "").slice(0, 300)}`);
    const u = {}; for (let i = 0, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i < n; i++) { const a = gl.getActiveUniform(p, i); u[a.name] = gl.getUniformLocation(p, a.name); }
    return { p, u };
  };
  Renderer.prototype._texture = function () {
    const gl = this.gl, t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
    return t;
  };
  Renderer.prototype._selfTest = function () {
    // start-up check: the identifier of a known triangle comes back through the real shaders, buffers and read-back
    const o = this.surface({ pos: new Float32Array([-9, -9, 0, 9, -9, 0, 0, 9, 0]), prim: new Uint32Array([74564, 74564, 74564]), idx: new Uint32Array([0, 1, 2]) });
    const id = this.pick({ W: 8, H: 8, dpr: 1, s: 1, right: [1, 0, 0], up: [0, 1, 0], depth: [0, 0, 1], view: [0, 0, 1], cen: [0, 0, 0], px: 0, py: 0, D: 1, persp: false, R: 10 }, 4, 4, o, [0, 0]);
    this.free(o); this.check("start-up check");
    if (id !== 74564) throw GLError("CHECK", `start-up check failed (identifier ${id} instead of 74564)`);
  };
  Renderer.prototype.check = function (what) {
    const gl = this.gl, e = gl.getError();
    if (gl.isContextLost() || e === gl.CONTEXT_LOST_WEBGL) throw GLError("LOST", "graphics context lost");
    if (e === gl.OUT_OF_MEMORY) throw GLError("MEMORY", `not enough graphics memory (${what})`);
    if (e) throw GLError("GL", `graphics error 0x${e.toString(16)} (${what})`);
  };

  // ---------------------------------------------------------------------------------------------- buffers
  Renderer.prototype._buffer = function (o, name, data, target, usage) {
    const gl = this.gl; let b = o.buf[name];
    gl.bindVertexArray(target === gl.ELEMENT_ARRAY_BUFFER ? o.vao : null);
    if (!b) b = o.buf[name] = { h: gl.createBuffer(), bytes: 0 };
    gl.bindBuffer(target, b.h);
    if (b.bytes === data.byteLength && usage !== gl.STATIC_DRAW) gl.bufferSubData(target, 0, data); else gl.bufferData(target, data, usage);
    this.bytes += data.byteLength - b.bytes; b.bytes = data.byteLength;
    return b.h;
  };
  Renderer.prototype._attr = function (o, loc, name, data, size, div, off, stride) {
    // data null: the attribute is constant zero
    const gl = this.gl;
    if (!data) { gl.bindVertexArray(o.vao); gl.disableVertexAttribArray(loc); gl.vertexAttrib4f(loc, 0, 0, 0, 1); return; }
    const h = this._buffer(o, name, data, gl.ARRAY_BUFFER, o.dynamic ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW);
    gl.bindVertexArray(o.vao); gl.bindBuffer(gl.ARRAY_BUFFER, h); gl.enableVertexAttribArray(loc);
    if (data instanceof Uint32Array) gl.vertexAttribIPointer(loc, size, gl.UNSIGNED_INT, 0, 0); else gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride || 0, off || 0);
    if (div) gl.vertexAttribDivisor(loc, div);
  };
  Renderer.prototype._object = function (kind, dynamic) {
    const o = { kind, vao: this.gl.createVertexArray(), buf: {}, n: 0, dynamic: !!dynamic, codes: null, nCodes: 0 };
    this.objects.add(o); return o;
  };
  // g: {pos, nrm?, prim, idx}: static geometry; displacement and index list can be replaced
  Renderer.prototype.surface = function (g) {
    const o = this._object("surface");
    this._attr(o, 0, "pos", g.pos, 3); this._attr(o, 1, "re", null); this._attr(o, 2, "im", null);
    this._attr(o, 3, "nrm", g.nrm || null, 3); this._attr(o, 4, "prim", g.prim, 1); this.setIndex(o, g.idx);
    return o;
  };
  Renderer.prototype.setIndex = function (o, idx) { const gl = this.gl; if (idx.length) this._buffer(o, "idx", idx, gl.ELEMENT_ARRAY_BUFFER, gl.DYNAMIC_DRAW); o.n = idx.length; gl.bindVertexArray(null); };
  Renderer.prototype.setDisp = function (o, re, im) { this._attr(o, 1, "re", re, 3); this._attr(o, 2, "im", im, 3); this.gl.bindVertexArray(null); };
  // seg: n x 18 floats (A, Re u_A, Im u_A, B, Re u_B, Im u_B)
  Renderer.prototype.lines = function (seg, o) {
    o = o || this._object("lines"); if (!seg.length) { o.n = 0; return o; }
    for (let k = 0; k < 6; k++) { if (k === 0) this._attr(o, 0, "seg", seg, 3, 1, 0, 72); else { const gl = this.gl; gl.enableVertexAttribArray(k); gl.vertexAttribPointer(k, 3, gl.FLOAT, false, 72, 12 * k); gl.vertexAttribDivisor(k, 1); } }
    o.n = seg.length / 18; this.gl.bindVertexArray(null); return o;
  };
  // pts: n x 9 floats (x, Re u, Im u)
  Renderer.prototype.points = function (pts, o) {
    o = o || this._object("points"); if (!pts.length) { o.n = 0; return o; }
    for (let k = 0; k < 3; k++) { if (k === 0) this._attr(o, 0, "pts", pts, 3, 0, 0, 36); else { const gl = this.gl; gl.enableVertexAttribArray(k); gl.vertexAttribPointer(k, 3, gl.FLOAT, false, 36, 12 * k); } }
    o.n = pts.length / 9; this.gl.bindVertexArray(null); return o;
  };
  Renderer.prototype.setCodes = function (o, codes) {
    const gl = this.gl, n = codes.length, h = Math.max(1, Math.ceil(n / CODE_W));
    if (h > this.info.max_texture) throw GLError("SIZE", `${n} primitives exceed the texture size of this graphics device`);
    if (!o.pad || o.pad.length !== CODE_W * h) o.pad = new Uint16Array(CODE_W * h);
    o.pad.set(codes);
    if (!o.codes || o.nCodes !== h) {
      if (o.codes) { gl.deleteTexture(o.codes); this.bytes -= 2 * CODE_W * o.nCodes; }
      o.codes = this._texture(); o.nCodes = h; this.bytes += 2 * CODE_W * h;
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R16UI, CODE_W, h);
    } else gl.bindTexture(gl.TEXTURE_2D, o.codes);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, CODE_W, h, gl.RED_INTEGER, gl.UNSIGNED_SHORT, o.pad);
  };
  Renderer.prototype.setLut = function (rgba, key) {                 // 259 colours: 0..255 palette, missing, above, below
    if (key && key === this.lutKey) return;
    const gl = this.gl; gl.bindTexture(gl.TEXTURE_2D, this.lut); this.lutKey = key || null;
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 259, 1, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
  };
  Renderer.prototype.free = function (o) {
    if (!o || !this.objects.delete(o)) return;
    const gl = this.gl; gl.deleteVertexArray(o.vao);
    for (const b of Object.values(o.buf)) { gl.deleteBuffer(b.h); this.bytes -= b.bytes; }
    if (o.codes) { gl.deleteTexture(o.codes); this.bytes -= 2 * CODE_W * o.nCodes; }
  };
  Renderer.prototype.dispose = function () {
    // frees everything and gives the context back (browsers limit the number of live contexts)
    for (const o of Array.from(this.objects)) this.free(o);
    const x = this.gl.getExtension("WEBGL_lose_context"); if (x && !this.gl.isContextLost()) x.loseContext();
  };

  // ---------------------------------------------------------------------------------------------- frame
  // cam: {W, H [css px], dpr, s [css px per m], right, up, depth (camera rows), view, cen (rotation centre - buffer origin),
  //       px, py [css px], persp, D (eye distance), R (radius that contains everything drawn)}
  Renderer.prototype._camera = function (pr, cam, k, bias, pick) {
    const gl = this.gl, u = pr.u; gl.useProgram(pr.p);
    gl.uniform3fv(u.uCen, cam.cen); gl.uniform3fv(u.uRight, cam.right); gl.uniform3fv(u.uUp, cam.up); gl.uniform3fv(u.uDepth, cam.depth);
    gl.uniform4f(u.uScr, 2 * cam.s / cam.W, 2 * cam.s / cam.H, 2 * cam.px / cam.W, 2 * cam.py / cam.H);
    let b;
    if (cam.persp) {
      const wn = Math.max(NEAR, (cam.D - cam.R) / cam.D), wf = (cam.D + cam.R) / cam.D, B = 2 / (1 / wf - 1 / wn);
      gl.uniform4f(u.uZ, 1 - B / wf, B, 0, 1 / cam.D); b = -B * (bias || 0) / cam.D;
    } else { gl.uniform4f(u.uZ, 0, 0, -1 / cam.R, 0); b = (bias || 0) / cam.R; }
    gl.uniform1f(u.uBias, b); gl.uniform2f(u.uK, k ? k[0] : 0, k ? k[1] : 0);
    gl.uniform4fv(u.uPick, pick || [0, 0, 1, 1]);
  };
  Renderer.prototype.begin = function (w, h, bg) {
    const gl = this.gl, c = this.canvas;
    if (gl.isContextLost()) throw GLError("LOST", "graphics context lost");
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    if (gl.drawingBufferWidth !== w || gl.drawingBufferHeight !== h) throw GLError("MEMORY", `the graphics device gave a ${gl.drawingBufferWidth} x ${gl.drawingBufferHeight} picture instead of ${w} x ${h}`);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, w, h);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true); gl.depthRange(0, 1);
    gl.disable(gl.CULL_FACE); gl.disable(gl.SCISSOR_TEST); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.clearColor(bg[0], bg[1], bg[2], 1); gl.clearDepth(1); gl.clearStencil(0); gl.disable(gl.STENCIL_TEST); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
  };
  // layer: "base" (depth 0.1 .. 1), "front" (depth 0 .. 0.1: drawn over the base layer, still depth-tested in itself),
  //        "top" (markers: no depth test); mark: pixels drawn now are kept free by later draws with keep
  Renderer.prototype._state = function (opt) {
    const gl = this.gl, tr = opt.color && opt.color[3] < 1 || opt.blend;
    if (tr) gl.enable(gl.BLEND); else gl.disable(gl.BLEND);
    gl.depthMask(!tr && opt.layer !== "top");
    if (opt.layer === "top") gl.disable(gl.DEPTH_TEST); else gl.enable(gl.DEPTH_TEST);
    if (opt.layer === "front") gl.depthRange(0, 0.1); else gl.depthRange(0.1, 1);
    if (opt.mark || opt.keep) { gl.enable(gl.STENCIL_TEST); gl.stencilFunc(opt.mark ? gl.ALWAYS : gl.EQUAL, opt.mark ? 1 : 0, 1); gl.stencilOp(gl.KEEP, gl.KEEP, opt.mark ? gl.REPLACE : gl.KEEP); } else gl.disable(gl.STENCIL_TEST);
  };
  // Depth of the opaque surfaces for the lines and markers on them: the same surfaces again, depth only, moved back by their
  // slope, so a line is not cut by the surface it lies on. The surfaces themselves are drawn, and picked, with their true depth.
  Renderer.prototype.relief = function (cam, list) {
    const gl = this.gl; gl.depthMask(true); gl.clear(gl.DEPTH_BUFFER_BIT); gl.colorMask(false, false, false, false);
    gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 1);
    for (const [o, opt] of list) this.drawSurface(cam, o, opt);
    gl.disable(gl.POLYGON_OFFSET_FILL); gl.colorMask(true, true, true, true);
  };
  // opt: {k, color [r, g, b, a], color2 (primitives from split on), split, shade, codes (use the codes of o), bias [m], layer, mark, keep}
  Renderer.prototype.drawSurface = function (cam, o, opt) {
    if (!o || !o.n) return; const gl = this.gl, P = this.surf;
    this._state(opt); this._camera(P, cam, opt.k, opt.bias);
    gl.uniform3fv(P.u.uView, cam.view); gl.uniform4fv(P.u.uColor, opt.color || [0, 0, 0, 1]); gl.uniform4fv(P.u.uColor2, opt.color2 || [0, 0, 0, 1]); gl.uniform1ui(P.u.uSplit, opt.split == null ? 0xffffffff : opt.split); gl.uniform1i(P.u.uMode, opt.codes && o.codes ? 1 : opt.shade ? 3 : 0);
    this._textures(P, o); gl.bindVertexArray(o.vao); gl.drawElements(gl.TRIANGLES, o.n, gl.UNSIGNED_INT, 0); gl.bindVertexArray(null);
  };
  Renderer.prototype._textures = function (P, o) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.lut); gl.uniform1i(P.u.uLut, 1);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, o.codes || this.noCodes); gl.uniform1i(P.u.uCodes, 0);
  };
  // opt: {k, color, width [css px; thinner than a device pixel: one pixel, weaker], dash [on, off css px], bias, layer}
  Renderer.prototype.drawLines = function (cam, o, opt) {
    if (!o || !o.n) return; const gl = this.gl, P = this.line, d = cam.dpr;
    this._state(Object.assign({ blend: true }, opt)); this._camera(P, cam, opt.k, opt.bias);
    const px = (opt.width || 1) * d, c = opt.color;
    gl.uniform2f(P.u.uPx, this.canvas.width, this.canvas.height); gl.uniform1f(P.u.uWidth, Math.max(1, px)); gl.uniform4f(P.u.uColor, c[0], c[1], c[2], c[3] * Math.min(1, px)); gl.uniform2f(P.u.uDash, opt.dash ? opt.dash[0] * d : 0, opt.dash ? opt.dash[1] * d : 0);
    gl.bindVertexArray(o.vao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, o.n); gl.bindVertexArray(null);
  };
  const SHAPES = { disc: 0, square: 1, ring: 2, cross: 3 };
  // opt: {k, color, border, shape, size [css px], line [css px], bias, layer}
  Renderer.prototype.drawPoints = function (cam, o, opt) {
    if (!o || !o.n) return; const gl = this.gl, P = this.pt, d = cam.dpr;
    this._state(Object.assign({ blend: true }, opt)); this._camera(P, cam, opt.k, opt.bias);
    gl.uniform1f(P.u.uSize, opt.size * d); gl.uniform1f(P.u.uLine, (opt.line || 1) * d); gl.uniform1i(P.u.uShape, SHAPES[opt.shape || "disc"]);
    gl.uniform4fv(P.u.uColor, opt.color); gl.uniform4fv(P.u.uBorder, opt.border || [0, 0, 0, 0]);
    gl.bindVertexArray(o.vao); gl.drawArrays(gl.POINTS, 0, o.n); gl.bindVertexArray(null);
  };

  // ---------------------------------------------------------------------------------------------- identifiers
  Renderer.prototype._idTarget = function () {
    const gl = this.gl; if (this.idt) { gl.bindFramebuffer(gl.FRAMEBUFFER, this.idt); return; }
    this.idt = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, this.idt);
    for (const [fmt, at] of [[gl.RGBA8, gl.COLOR_ATTACHMENT0], [gl.DEPTH_COMPONENT24, gl.DEPTH_ATTACHMENT]]) {
      const b = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, b); gl.renderbufferStorage(gl.RENDERBUFFER, fmt, 1, 1); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, at, gl.RENDERBUFFER, b);
    }
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) { gl.bindFramebuffer(gl.FRAMEBUFFER, null); this.idt = null; this.check("identifier target"); throw GLError("GL", "identifier target not complete"); }
  };
  // front-most primitive of surface o exactly at (x, y) [css px], or -1: a 1 x 1 picture centred on that position
  Renderer.prototype.pick = function (cam, x, y, o, k) {
    const gl = this.gl, P = this.surf, p = new Uint8Array(4);
    if (gl.isContextLost()) throw GLError("LOST", "graphics context lost");
    this._idTarget(); gl.viewport(0, 0, 1, 1);
    gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true); gl.depthRange(0, 1); gl.disable(gl.DITHER); gl.disable(gl.STENCIL_TEST);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    this._camera(P, cam, k, 0, [2 * x / cam.W - 1, 1 - 2 * y / cam.H, cam.W * cam.dpr, cam.H * cam.dpr]); gl.uniform1i(P.u.uMode, 2); gl.uniform3fv(P.u.uView, cam.view); this._textures(P, o);
    if (o.n) { gl.bindVertexArray(o.vao); gl.drawElements(gl.TRIANGLES, o.n, gl.UNSIGNED_INT, 0); gl.bindVertexArray(null); }
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, p);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (gl.isContextLost()) throw GLError("LOST", "graphics context lost");
    return (p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24) - 1;
  };
  root.GUI = root.GUI || {};
  root.GUI.GLRenderer = Renderer;
})(window);
