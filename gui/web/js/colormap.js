/* M12 P1 colour mapping (docs/m12_preregistration.md section 2 "P1"): palette registry (data/palettes.json, 29 LUTs),
 * continuous / discrete mapping, auto / symmetric / locked / manual ranges, reversal, missing values, legends and presets.
 * Rendering only: values are never changed. Text in legends uses the theme text colours, never the palette.
 *   continuous: t = (v - vmin) / (vmax - vmin) clamped to [0, 1]; LUT index = round(t * 255)
 *   discrete n: band j = min(floor(t n), n - 1); LUT index = round((j + 0.5) / n * 255)
 *   reversed  : t -> 1 - t;  NaN / undefined -> "no value" colour (index -1), never mapped through the palette
 * M13 (docs/m13_preregistration.md C1-C4): the mapping above is unchanged. Optional explicit out-of-range colours
 * (st.oor: values above / below the range get st.overColor / st.underColor instead of the clamped end colour; off by
 * default = M12 behaviour), a user missing-value colour (st.missingColor), legend placement (st.legendPos: right | left
 * | off). Colour strings are cached per palette and alpha (no string is built per face and frame). */
(function (root) {
  "use strict";
  let REG = null, BYID = new Map(), loading = null;
  const LS_STATE = "aw.cmap.state.", LS_PRESETS = "aw.cmap.presets", LS = root.GUI.settings;

  function load() {
    if (REG) return Promise.resolve(REG);
    if (!loading) loading = fetch("data/palettes.json").then(r => { if (!r.ok) throw new Error(`palettes: HTTP ${r.status}`); return r.json(); })
      .then(j => { REG = j; BYID = new Map(j.palettes.map(p => [p.id, Object.assign(p, { rgb: p.lut.map(hex) })])); return REG; });
    return loading;
  }
  function hex(h) { const n = parseInt(h.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }
  const palette = (id) => BYID.get(id) || BYID.get(REG && REG.defaults.signed);

  // quantity kinds: "signed" (diverging, symmetric), "magnitude" (sequential, [0, max]), "phase" (cyclic, (-180, 180])
  function defaultState(kind) {
    const d = REG ? REG.defaults : { signed: "coolwarm", magnitude: "viridis", phase: "phase_oklch" };
    return { palette: d[kind] || d.signed, reversed: false, discrete: false, bands: 10,
             range: kind === "signed" ? "symmetric" : kind === "phase" ? "phase" : "auto", min: null, max: null, locked: null,
             oor: false, overColor: "#ff00ff", underColor: "#00c8c8", missingColor: null, legendPos: "right" };
  }
  function getState(key, kind) {
    let st = null;
    try { st = JSON.parse(LS.get(LS_STATE + key) || "null"); } catch (e) { st = null; }
    return Object.assign(defaultState(kind), st || {});
  }
  function setState(key, st) { LS.set(LS_STATE + key, JSON.stringify(st)); }

  // range [vmin, vmax] of a field under a state; 'amp' = max |z| over the complex field (animated values stay inside it)
  function range(values, st, kind, amp) {
    if (st.range === "locked" && st.locked) return { lo: st.locked[0], hi: st.locked[1], mode: "locked" };
    if (st.range === "manual" && isFinite(st.min) && isFinite(st.max) && st.max > st.min) return { lo: +st.min, hi: +st.max, mode: "manual" };
    if (kind === "phase" || st.range === "phase") return { lo: -180, hi: 180, mode: "phase (-180, 180]" };
    let lo = Infinity, hi = -Infinity, m = 0;
    for (const v of values) if (v != null && isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; m = Math.max(m, Math.abs(v)); }
    if (amp != null && isFinite(amp)) m = Math.max(m, amp);
    if (!isFinite(lo)) return { lo: -1, hi: 1, mode: "no finite value" };
    if (st.range === "symmetric" || (amp != null && kind === "signed")) return { lo: -(m || 1), hi: m || 1, mode: amp != null ? "symmetric, +-max|z| (animation-stable)" : "symmetric +-max|v|" };
    if (hi <= lo) { hi = lo + (Math.abs(lo) || 1); }
    return { lo, hi, mode: "auto (min..max)" };
  }

  // LUT index (0..255) or -1 for a missing value; 'over' / 'under' flags for out-of-range values
  function mapIndex(v, st, r) {
    if (v == null || !isFinite(v)) return { i: -1, over: false, under: false };
    let t = (v - r.lo) / (r.hi - r.lo);
    const over = t > 1, under = t < 0;
    t = Math.min(1, Math.max(0, t));
    if (st.reversed) t = 1 - t;
    let u = t;
    if (st.discrete) { const n = Math.max(2, Math.min(32, st.bands | 0)); const j = Math.min(Math.floor(t * n), n - 1); u = (j + 0.5) / n; }
    return { i: Math.round(u * 255), over, under };
  }
  function css(rgb, a) { return `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${a == null ? 1 : a})`; }
  const strCache = new Map();
  function lutCss(p, alpha) {                     // the 256 css strings of a palette at an alpha (cached)
    const k = p.id + "|" + (alpha == null ? 1 : alpha);
    let s = strCache.get(k); if (!s) { s = p.rgb.map(c => css(c, alpha)); strCache.set(k, s); }
    return s;
  }
  // "missing" | "over" | "under" | "in" (the rule of the legend and of the out-of-range colours)
  function classify(v, r) { return v == null || !isFinite(v) ? "missing" : v > r.hi ? "over" : v < r.lo ? "under" : "in"; }
  // M14: one colour code per value, the only place where a value becomes a colour: 0..255 LUT index, or the three below.
  // Canvas 2D looks the code up in css strings (mapper), WebGL2 in a 259-entry texture (codeTable): same code, same colour.
  const MISSING = 256, OVER = 257, UNDER = 258;
  function coder(st, r) {
    const oor = !!st.oor;
    return (v) => { const m = mapIndex(v, st, r); return m.i < 0 ? MISSING : oor && m.over ? OVER : oor && m.under ? UNDER : m.i; };
  }
  const special = (st, noValue) => [st.missingColor || noValue, st.overColor || "#ff00ff", st.underColor || "#00c8c8"];
  function mapper(st, r, noValue, alpha) {
    const L = lutCss(palette(st.palette), alpha), sp = special(st, noValue), code = coder(st, r);
    return (v) => { const c = code(v); return c < 256 ? L[c] : sp[c - 256]; };
  }
  function codeTable(st, noValue) {               // {lut: 259 x RGBA bytes, lutKey}
    const p = palette(st.palette), sp = special(st, noValue), o = new Uint8Array(4 * 259);
    p.rgb.concat(sp.map(c => root.GUI.glScene.rgba(c).slice(0, 3).map(v => Math.round(255 * v)))).forEach((c, i) => o.set([c[0], c[1], c[2], 255], 4 * i));
    return { lut: o, lutKey: [p.id, ...sp].join("|") };
  }

  function niceTicks(lo, hi, n) {
    const raw = (hi - lo) / Math.max(1, n), mag = Math.pow(10, Math.floor(Math.log10(raw || 1)));
    const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= raw) || 10 * mag, t = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9 * step; v += step) t.push(Math.abs(v) < 1e-12 * step ? 0 : v);
    return t;
  }
  const fmt = (v) => { const a = Math.abs(v); return a === 0 ? "0" : (a >= 1e4 || a < 1e-2) ? v.toExponential(1) : +v.toPrecision(3) + ""; };

  /* legend: vertical bar at the right edge with title, representation, units, normalisation, range mode, theta, warnings.
   * spec: {st, r, title, rep, units, norm, theta, warn: [..], over: bool, under: bool, kind} */
  function legend(ctx, W, H, T, spec) {
    if (!W || !H) return;                          // M13.2: a hidden view draws nothing and must not replace the layout of the shown one
    if (spec.st.legendPos === "off") {             // hidden on request: one line states what is shown
      ctx.save(); ctx.font = "11px system-ui, Segoe UI, sans-serif"; ctx.fillStyle = T.muted; ctx.textAlign = "right";
      const t = `${spec.title} [${spec.units}] - legend hidden (Colour Scale)`;
      ctx.fillText(t, W - 14, 84); spec.layout = { top: 70, bottom: 90, left: Math.max(4, W - 18 - ctx.measureText(t).width), right: W - 10, barHeight: 0, rows: [], off: true, cut: (spec.warn || []).slice(), canvasHeight: H };
      ctx.restore(); return;
    }
    const p = palette(spec.st.palette), BW = 252, x = spec.st.legendPos === "left" ? 12 : W - BW - 12, y = 72, pad = 10, bw = 14;
    const warn = spec.warn || [];
    const lines = [`range: ${spec.r.mode}`, spec.norm ? `normalisation: ${spec.norm}` : null,
                   spec.theta != null ? `phase \u03B8 = ${spec.theta.toFixed(0)}\u00B0` : null,
                   `palette: ${p.name}${spec.st.reversed ? " (reversed)" : ""}${spec.st.discrete ? `, ${spec.st.bands} bands` : ""}`].filter(Boolean);
    // M13.1: the box always fits the canvas height. Rows that do not fit are counted in the last row, never cut off
    // silently; notes come before range / palette then (all of them are listed in the Fields tab)
    if (H - y - 4 < 2 * pad + 42 + 24 + 14) {      // no room for a box: one line with quantity, units and range
      const t = `${spec.title} [${spec.units}]: ${fmt(spec.r.lo)} .. ${fmt(spec.r.hi)} (window too low for the legend; notes: Fields tab)`, yy = Math.max(12, H - 8);
      ctx.save(); ctx.font = "11px system-ui, Segoe UI, sans-serif"; ctx.fillStyle = T.text; ctx.textAlign = "right"; ctx.fillText(t, W - 14, yy, W - 28); ctx.restore();
      spec.layout = { top: yy - 10, bottom: yy + 2, left: 14, right: W - 14, barHeight: 0, rows: [t], cut: warn.slice(), canvasHeight: H }; return;
    }
    let rows = lines.map(s => [s, false]).concat(warn.map(s => ["! " + s, true]));
    const free = H - y - 4 - (2 * pad + 42), bmin = Math.max(24, Math.min(60, free - 14));   // bar height: 60 px, less on a very low canvas
    const room = Math.max(1, Math.floor((free - bmin) / 14));
    if (rows.length > room) {
      const first = /^(normalisation|phase)/;
      rows = rows.filter(q => q[1] || first.test(q[0])).concat(rows.filter(q => !q[1] && !first.test(q[0])));
      const cut = rows.length - (room - 1); rows = rows.slice(0, room - 1); rows.push([`+ ${cut} more: Fields tab`, true]);
    }
    const bh = Math.max(bmin, Math.min(200, free - 14 * rows.length));
    const boxH = 2 * pad + 32 + bh + 10 + 14 * rows.length;
    spec.layout = { top: y, bottom: y + boxH, left: x, right: x + BW, barHeight: bh, rows: rows.map(q => q[0]), cut: [], canvasHeight: H };
    const fit = (s, w) => { s = String(s); if (ctx.measureText(s).width <= w) return s; while (s.length > 1 && ctx.measureText(s + "\u2026").width > w) s = s.slice(0, -1); return s + "\u2026"; };
    ctx.save();
    ctx.globalAlpha = 0.88; ctx.fillStyle = T.bg; ctx.fillRect(x, y, BW, boxH); ctx.globalAlpha = 1;
    ctx.strokeStyle = T.muted; ctx.lineWidth = 0.5; ctx.strokeRect(x + 0.5, y + 0.5, BW - 1, boxH - 1);
    ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
    ctx.font = "600 11.5px system-ui, Segoe UI, sans-serif"; ctx.fillStyle = T.text;
    ctx.fillText(fit(spec.title, BW - 2 * pad), x + pad, y + pad + 10);
    ctx.font = "11px system-ui, Segoe UI, sans-serif"; ctx.fillStyle = T.muted;
    ctx.fillText(fit(`${spec.rep}${spec.units ? " [" + spec.units + "]" : ""}`, BW - 2 * pad), x + pad, y + pad + 25);
    const bx = x + pad, by = y + pad + 34;
    const n = spec.st.discrete ? Math.max(2, Math.min(32, spec.st.bands | 0)) : bh;
    for (let k = 0; k < n; k++) {                         // top = high values
      const v = spec.r.hi - (k + 0.5) / n * (spec.r.hi - spec.r.lo), m = mapIndex(v, spec.st, spec.r);
      ctx.fillStyle = css(p.rgb[m.i]); ctx.fillRect(bx, by + k * bh / n, bw, bh / n + 0.6);
    }
    ctx.strokeStyle = T.muted; ctx.lineWidth = 1; ctx.strokeRect(bx, by, bw, bh);
    ctx.fillStyle = T.text;
    for (const t of niceTicks(spec.r.lo, spec.r.hi, 5)) {
      const yy = by + (spec.r.hi - t) / (spec.r.hi - spec.r.lo) * bh; if (yy < by - 1 || yy > by + bh + 1) continue;
      ctx.fillRect(bx + bw, yy, 4, 1); ctx.fillText(fmt(t), bx + bw + 7, yy + 4);
    }
    ctx.fillStyle = T.muted;
    const oor = !!spec.st.oor, sw = (col, xx, yy) => { ctx.fillStyle = col; ctx.fillRect(xx, yy - 8, 9, 9); ctx.strokeStyle = T.muted; ctx.strokeRect(xx, yy - 8, 9, 9); ctx.fillStyle = T.muted; };
    if (spec.over) { if (oor) sw(spec.st.overColor || "#ff00ff", bx + bw + 58, by + 8); ctx.fillText(oor ? "values above range" : "\u25B2 values above range (clamped)", bx + bw + 70, by + 8); }
    if (spec.under) { if (oor) sw(spec.st.underColor || "#00c8c8", bx + bw + 58, by + bh); ctx.fillText(oor ? "values below range" : "\u25BC values below range (clamped)", bx + bw + 70, by + bh); }
    if (spec.missing) { sw(spec.st.missingColor || spec.noValue || "#777", bx + bw + 58, by + bh / 2); ctx.fillText("no value", bx + bw + 70, by + bh / 2); }
    // M14.1: notes that are left out or shortened here are shown as text below the view (post.js fieldNotes)
    spec.layout.cut = warn.filter(t => !rows.some(q => q[0] === "! " + t) || ctx.measureText("! " + t).width > BW - 2 * pad);
    let ly = by + bh + 18;
    for (const [s, w] of rows) { ctx.fillStyle = w ? T.warning : T.muted; ctx.fillText(fit(s, BW - 2 * pad), x + pad, ly); ly += 14; }
    ctx.restore();
  }

  function presets() { try { return JSON.parse(LS.get(LS_PRESETS) || "{}"); } catch (e) { return {}; } }
  function savePreset(name, st) { const p = presets(); p[name] = { palette: st.palette, reversed: st.reversed, discrete: st.discrete, bands: st.bands, range: st.range === "locked" ? "auto" : st.range,
    oor: !!st.oor, overColor: st.overColor, underColor: st.underColor, missingColor: st.missingColor, legendPos: st.legendPos || "right" };
    LS.set(LS_PRESETS, JSON.stringify(p)); }
  function deletePreset(name) { const p = presets(); delete p[name]; LS.set(LS_PRESETS, JSON.stringify(p)); }

  root.GUI = root.GUI || {};
  root.GUI.cmap = { load, palette, list: () => (REG ? REG.palettes : []), registry: () => REG, defaultState, getState, setState, range, mapIndex,
                    mapper, coder, codeTable, MISSING, OVER, UNDER, legend, presets, savePreset, deletePreset, css, classify };
})(window);
