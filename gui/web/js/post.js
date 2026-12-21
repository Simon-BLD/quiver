/* M12 advanced aeroelastic postprocessing in the Results workspace (docs/m12_preregistration.md).
 *   P1 colour maps (GUI.cmap) on   P2 displacement fields (interface points, aero nodes, FE nodes)
 *                                  P3 Delta c_p on the DLM panels (critical point, stored k_f only)
 *                                  P4 panel work per cycle (critical point) and generalised work along the sweep
 *   P5 diagnostics (root locus, participation, frequency proximity / eigenvalue distance / MAC)
 *   P6 exports (CSV / VTK via the server; PNG / SVG of figures with metadata)
 * Every value comes from the server (src/agard_flutter/postproc, SR-006) or is a linear evaluation of a stored complex
 * field at the phase theta (Re[z e^{i theta}]). Colours never depend on the display magnification (Scale). */
(function (root) {
  "use strict";
  const $ = (s, r) => (r || document).querySelector(s), $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const CM = root.GUI.cmap;
  const st = { field: "legacy", rep: "inst", cache: new Map(), avail: null, availKey: null, dataKey: null, data: null, reason: "", busy: false, diagKey: null };
  let G = null;            // window.__gui (app state), set in init()
  const REPS = {
    complex: [["inst", "instantaneous Re[z e^{i\u03B8}]"], ["re", "real part"], ["im", "imaginary part"], ["abs", "amplitude |z|"], ["phase", "phase arg z [deg]"]],
    vector: [["inst", "instantaneous |Re(u e^{i\u03B8})|"], ["peak", "peak over the cycle"], ["rms", "cycle RMS"]],
    value: [["value", "value"]],
  };
  const kindOf = (rep, field) => field === "work" ? "signed" : rep === "phase" ? "phase" : (rep === "abs" || rep === "peak" || rep === "rms") ? "magnitude" : "signed";

  async function get(path) {
    if (!st.cache.has(path)) {
      st.cache.set(path, fetch(path, { headers: { "X-AGARD-GUI": "1" } }).then(async r => { const j = await r.json(); if (!r.ok) throw new Error(j.message || r.status); return j; })
        .catch(e => { st.cache.delete(path); throw e; }));
    }
    return st.cache.get(path);
  }
  async function post(path, body) {
    const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json", "X-AGARD-GUI": "1" }, body: JSON.stringify(body) });
    const j = await r.json(); if (!r.ok) throw new Error(`${j.error || r.status}: ${j.message || ""}`); return j;
  }
  const log = (lvl, m) => { if (G) G.log(lvl, m); };          // M14.1: the one message list of app.js (counted, filtered)

  // ------------------------------------------------------------------------------------------ current point
  function pointId() {
    const S = G.S;
    if (S.view === "smode" && S.geom) return "mode" + S.geom.modes.mode_id[S.modeIdx];
    if (S.view !== "aemode" || !S.res || !S.sel) return null;
    if (S.sel.kind === "cand") { const c = S.res.candidates[S.sel.i]; return c && c.relevance.startsWith("critical") ? "crit" : null; }
    return `b${S.sel.b}:${S.sel.i}`;
  }
  const isFe = () => G.reprEff() === "fe";

  // fields offered for the current representation / view (unavailable ones carry their reason)
  function fieldList() {
    const S = G.S, A = st.avail, pid = pointId(), fe = isFe(), out = [];
    const crit = pid === "crit";
    out.push({ id: "off", label: "off (geometry colours)", reps: "value" });
    out.push({ id: "legacy", label: "w, display colour (normalised)", reps: "value" });
    const noPt = S.view === "geom" ? "Geometry view: choose the Structural or Aeroelastic view" : !pid ? "select a sweep point or the critical flutter candidate" : "";
    if (fe) {
      for (const [id, lab] of [["fe_ux", "u_x (FE nodes)"], ["fe_uy", "u_y (FE nodes)"], ["fe_uz", "u_z (FE nodes)"]]) out.push({ id, label: lab, reps: "complex", reason: noPt });
      out.push({ id: "fe_mag", label: "|u| displacement magnitude (FE nodes)", reps: "vector", reason: noPt });
    } else {
      out.push({ id: "w", label: "w (interface points + aero nodes)", reps: "complex", reason: noPt });
      out.push({ id: "dwdx", label: "\u2202w/\u2202x (interface points)", reps: "complex", reason: noPt });
      out.push({ id: "dwdy", label: "\u2202w/\u2202y (interface points)", reps: "complex", reason: noPt });
    }
    const p3 = A && A.fields.P3, p4 = A && A.fields.P4a;
    const pick = "select the critical flutter candidate: \u0394c_p is stored at k_f of the critical point only";
    const r3 = !A ? "loading ..." : !p3.available ? p3.reason : !pid ? pick : !crit ? p3.other_points : "";
    const r4 = !A ? "loading ..." : !p4.available ? p4.reason : !pid ? pick : !crit ? p4.other_points : "";
    out.push({ id: "dcp", label: "\u0394c_p of the flutter mode (DLM panels)", reps: "complex", reason: r3 });
    if (S.res) S.res.mode_id.forEach(m => out.push({ id: "dcp_m" + m, label: `\u0394c_p of structural mode ${m} (per unit modal coordinate)`, reps: "complex",
      reason: !A ? "loading ..." : !p3.available ? p3.reason : "" }));
    out.push({ id: "work", label: "aerodynamic work per cycle W_p / A_p (DLM panels)", reps: "value", reason: r4 });
    return out;
  }

  function fillSelects() {
    const L = fieldList(), sel = $("#pf-field");
    if (!L.find(x => x.id === st.field)) st.field = "legacy";
    const sig = JSON.stringify([L.map(x => [x.id, x.reason || ""]), st.field, st.rep]);
    if (sig === st.selSig) return L.find(x => x.id === st.field);
    sel.innerHTML = L.map(x => `<option value="${x.id}" ${x.reason && x.id !== st.field ? "disabled" : ""} title="${esc(x.reason || x.label)}">${esc(x.label)}${x.reason ? " - unavailable" : ""}</option>`).join("");
    sel.value = st.field;
    const f = L.find(x => x.id === st.field);
    const reps = REPS[f.reps];
    if (!reps.find(r => r[0] === st.rep)) st.rep = reps[0][0];
    $("#pf-rep").innerHTML = reps.map(r => `<option value="${r[0]}">${esc(r[1])}</option>`).join("");
    $("#pf-rep").value = st.rep; $("#pf-rep").disabled = reps.length < 2;
    st.selSig = JSON.stringify([L.map(x => [x.id, x.reason || ""]), st.field, st.rep]);
    return f;
  }

  // ------------------------------------------------------------------------------------------ data
  function caseChanged() {
    ["#post-rl", "#post-diag", "#post-fields"].forEach(q => { const b = $(q); if (b) b.innerHTML = `<div class="muted">${G.S.loading ? "loading ..." : "no result loaded"}</div>`; });
    $$("#ws-results .xout").forEach(x => { x.textContent = ""; });
  }
  async function ensureAvail() {
    const S = G.S; if (!S.runId || !S.sweepId || !S.res) { st.avail = null; st.availKey = null; st.sync = null; return; }
    const run = S.runId, sweep = S.sweepId, key = `${run}|${sweep}`;       // the case may change while the first answer is awaited
    if (st.availKey === key) return;
    st.availKey = key; st.avail = null; st.sync = null;         // M14: at once: a check never allows the deformation of another sweep
    try { const a = await get(`/api/post/availability/${run}/${sweep}`); if (st.availKey === key) { st.avail = a; renderFieldsTab(); G.applyField(); } }
    catch (e) { log("error", "postprocessing availability: " + e.message); }
    if (st.availKey !== key || S.runId !== run || S.sweepId !== sweep) return;
    try { const y = await get(`/api/post/sync/${run}/${sweep}`); if (st.availKey === key) { st.sync = y; G.applyField(); } }
    catch (e) { log("error", "phase synchronisation check: " + e.message); }
  }
  async function loadData() {
    const S = G.S, pid = pointId(), f = st.field;
    let path = null;
    if (["w", "dwdx", "dwdy", "fe_ux", "fe_uy", "fe_uz", "fe_mag"].includes(f) && pid) path = `/api/post/field/${S.runId}/${S.sweepId}/${pid}`;
    else if (f === "dcp" || f.startsWith("dcp_m")) path = `/api/post/pressure/${S.runId}/${S.sweepId}`;
    else if (f === "work") path = `/api/post/work/${S.runId}/${S.sweepId}`;
    if (!path) { st.data = null; st.dataKey = null; return; }
    if (st.dataKey === path && st.data) return;
    st.dataKey = path; st.data = null; st.busy = true;
    try { const d = await get(path); if (st.dataKey === path) { st.data = d; st.busy = false; G.applyField(); renderFieldsTab(); } }
    catch (e) { st.busy = false; st.reason = e.message; log("error", "postprocessing field: " + e.message); }
  }

  // M13 P1-P3: synchronised harmonic view of pressure and deformation
  //   applies: a Delta c_p field is shown together with a mode-shape deformation; ok: both are evaluated with the same
  //   modal coordinate vector at the same theta (server check for the flutter mode; e_i for a structural mode)
  function syncInfo() {
    const S = G.S, f = st.field;
    if (!(f === "dcp" || f.startsWith("dcp_m")) || S.view === "geom") return { applies: false, ok: true, text: "" };
    if (f === "dcp") {
      if (S.view !== "aemode") return { applies: true, ok: false, text: "deformation frozen: the flutter-mode \u0394c_p is not the structural mode shown" };
      if (pointId() !== "crit") return { applies: true, ok: false, text: "deformation frozen: \u0394c_p belongs to the critical point only" };
      if (!st.sync) return { applies: true, ok: false, text: "deformation frozen until the phase-reference check is loaded" };
      if (!st.sync.enabled) return { applies: true, ok: false, text: "deformation frozen, not synchronised: " + st.sync.reason };
      return { applies: true, ok: true, text: `synchronised: u and \u0394c_p share the modal coordinates (c = ${(+st.sync.c_re).toPrecision(6)} > 0, residual ${(+st.sync.residual_rel).toExponential(0)}); harmonic modal representation at k_f, not a time-domain simulation` };
    }
    const m = +f.slice(5);
    if (S.view === "smode" && S.geom && S.geom.modes.mode_id[S.modeIdx] === m)
      return { applies: true, ok: true, text: `synchronised: structural mode ${m} (real coordinate) and its \u0394c_p per unit coordinate at k_f; harmonic modal representation, not a time-domain simulation` };
    return { applies: true, ok: false, text: `deformation frozen: \u0394c_p of mode ${m} is not the deformation shown (select the Structural view of mode ${m})` };
  }
  function deformAllowed() { return syncInfo().ok; }

  // complex field -> scalar at theta
  function repVal(re, im, rep, th) {
    if (re == null || im == null) return NaN;
    switch (rep) {
      case "re": return re; case "im": return im; case "abs": return Math.hypot(re, im);
      case "phase": { const a = Math.hypot(re, im); if (!(a > 0)) return NaN; let p = Math.atan2(im, re) * 180 / Math.PI; if (p <= -180) p += 360; return p; }
      default: return re * Math.cos(th) - im * Math.sin(th);
    }
  }
  function vecVal(ar, ai, rep, th) {      // ar, ai: [3] real / imag of a vector (same definitions as postproc.fields)
    const aa = ar[0] ** 2 + ar[1] ** 2 + ar[2] ** 2, bb = ai[0] ** 2 + ai[1] ** 2 + ai[2] ** 2, ab = ar[0] * ai[0] + ar[1] * ai[1] + ar[2] * ai[2];
    if (rep === "peak") return Math.sqrt(0.5 * (aa + bb) + Math.sqrt((0.5 * (aa - bb)) ** 2 + ab ** 2));
    if (rep === "rms") return Math.sqrt(0.5 * (aa + bb));
    const c = Math.cos(th), s = Math.sin(th);
    return Math.hypot(ar[0] * c - ai[0] * s, ar[1] * c - ai[1] * s, ar[2] * c - ai[2] * s);
  }

  // values per drawn primitive: {panel: Float64Array | null, tri: Float64Array | null, face: Float64Array | null, amp, title, units, norm, warn}
  function evaluate() {
    const S = G.S, g = S.geom, d = st.data, f = st.field, rep = st.rep, th = S.theta;
    if (!d || !g) return null;
    const out = { panel: null, tri: null, face: null, amp: null, warn: [], norm: d.normalisation || "", units: "", title: "" };
    if (f === "w" || f === "dwdx" || f === "dwdy") {
      if (!d.available) { st.reason = d.reason; return null; }
      const key = { w: "w", dwdx: "dw_dx", dwdy: "dw_dy" }[f], c = d.components[key];
      out.units = c.units; out.title = { w: "displacement w", dwdx: "slope \u2202w/\u2202x", dwdy: "slope \u2202w/\u2202y" }[f] + ` - ${d.label}`;
      const tris = g.interface.triangles; out.tri = new Float64Array(tris.length);
      tris.forEach((t, i) => { const r = (c.re[t[0]] + c.re[t[1]] + c.re[t[2]]) / 3, m = (c.im[t[0]] + c.im[t[1]] + c.im[t[2]]) / 3; out.tri[i] = repVal(r, m, rep, th); });
      out.amp = Math.max(...c.abs);
      if (f === "w") {
        const a = d.components.w_aero, P = g.aero.panels; out.panel = new Float64Array(P.length);
        P.forEach((q, i) => { const r = 0.25 * (a.re[q[0]] + a.re[q[1]] + a.re[q[2]] + a.re[q[3]]), m = 0.25 * (a.im[q[0]] + a.im[q[1]] + a.im[q[2]] + a.im[q[3]]); out.panel[i] = repVal(r, m, rep, th); });
        out.amp = Math.max(out.amp, ...a.abs);
        out.warn.push("panel / triangle value = mean of the corner complex values (display)");
      } else out.warn.push("interface-point field: DLM panels left unfilled");
    } else if (f.startsWith("fe_")) {
      if (!d.available) { st.reason = d.reason; return null; }
      const FE = G.FE, fem = G.fe.fem; if (!fem) return null;
      let re, im, scale = 1;
      if (S.view === "smode") { const M = FE.modes.get(g.modes.mode_id[S.modeIdx]); if (!M) return null; re = M.d; im = null; }
      else { if (!FE.sup) return null; re = FE.sup.re; im = FE.sup.im; scale = d.n1_factor_per_m; }
      const ring = fem.faces.ring, comp = { fe_ux: 0, fe_uy: 1, fe_uz: 2 }[f];
      out.face = new Float64Array(ring.length); let amp = 0;
      for (let k = 0; k < ring.length; k++) {
        const r = ring[k];
        if (f === "fe_mag") {
          let s = 0;
          for (const q of r) s += vecVal([re[3 * q] * scale, re[3 * q + 1] * scale, re[3 * q + 2] * scale],
                                         im ? [im[3 * q] * scale, im[3 * q + 1] * scale, im[3 * q + 2] * scale] : [0, 0, 0], rep, th);
          out.face[k] = s / r.length;
        } else {
          let a = 0, b = 0; for (const q of r) { a += re[3 * q + comp]; b += im ? im[3 * q + comp] : 0; }
          a *= scale / r.length; b *= scale / r.length; out.face[k] = repVal(a, b, rep, th); amp = Math.max(amp, Math.hypot(a, b));
        }
      }
      out.amp = f === "fe_mag" ? null : amp;
      out.units = S.view === "smode" ? "m per unit modal coordinate" : "m/m (N1)";
      out.title = (f === "fe_mag" ? "displacement magnitude |u|" : `displacement ${f.slice(3)}`) + " - FE nodes (face = mean of its 8 nodes)";
      if (S.view === "smode") out.norm = "unit modal mass, per unit modal coordinate";
    } else if (f === "dcp" || f.startsWith("dcp_m")) {
      if (!d.available) { st.reason = d.reason; return null; }
      let re = d.re, im = d.im;
      if (f !== "dcp") { const m = d.modal.find(x => "dcp_m" + x.mode === f); re = m.re; im = m.im; if (m.negligible) out.warn.push(m.note); out.units = d.modal_units; out.norm = "per unit modal coordinate"; }
      else out.units = d.units;
      out.panel = Float64Array.from(re, (r, i) => repVal(r, im[i], rep, th));
      out.amp = Math.max(...re.map((r, i) => Math.hypot(r, im[i])));
      out.title = (f === "dcp" ? "\u0394c_p, flutter mode" : `\u0394c_p, structural mode ${f.slice(5)}`) + ` at k_f = ${d.k_f_table.toPrecision(6)}`;
      out.warn.push(`critical point only (k_crit - k_f) / k_f = ${d.k_rel_diff.toExponential(1)}; no other k (P7 deferred)`);
      if (d.basis_label) out.warn.push("basis: " + (d.basis_short || "post-observation route (OI-70)"));
      const sy = syncInfo(); if (sy.applies) out.warn.push(sy.text);
    } else if (f === "work") {
      const p = d.panel; if (!p || !p.available) { st.reason = (p && p.reason) || "unavailable"; return null; }
      out.panel = Float64Array.from(p.density); out.units = "J/m\u00B2 (area) per m\u00B2 peak displ. (N1)"; out.norm = "N1";
      out.title = "work per cycle W_p / A_p (> 0: air feeds the structure)";
      out.warn.push(`sum W_p / sum |W_p| = ${(p.sum_W / p.sum_abs_W).toExponential(1)} (energy balance at g = 0)`);
      if (p.basis_label) out.warn.push("basis: " + (p.basis_short || "post-observation route (OI-70)"));
    }
    return out;
  }

  // ------------------------------------------------------------------------------------------ paint
  function refresh() {
    if (!G) return;
    const vp = G.vp, fe = G.fe;
    st.last = null;                              // M13.1: describes the field drawn NOW (caption, pin, Fields tab); never a previous run / field
    if (st.field === "legacy" || !G.S.geom) { vp.paint = null; fe.paint = null; return; }
    if (st.field === "off") { const p = { panel: () => null, tri: () => null, face: () => null }; vp.paint = p; fe.paint = p; return; }
    const ev = st.unavailable ? null : evaluate();
    if (!ev) {
      const msg = st.unavailable ? "field unavailable: " + st.unavailable : st.busy ? "loading field ..." : (st.reason || "field unavailable");
      const p = { panel: () => null, tri: null, face: () => null, legend: (ctx, W, H, T) => { ctx.save(); ctx.font = "12px system-ui, Segoe UI, sans-serif"; ctx.fillStyle = T.warning; ctx.textAlign = "right";
        const words = msg.split(" "), rows = []; let row = "";
        for (const w of words) { const t = row ? row + " " + w : w; if (ctx.measureText(t).width > 300 && row) { rows.push(row); row = w; } else row = t; }
        if (row) rows.push(row); rows.slice(0, 6).forEach((r, k) => ctx.fillText(r, W - 14, 96 + 15 * k)); ctx.restore(); } };
      vp.paint = p; fe.paint = p; return;
    }
    const kind = kindOf(st.rep, st.field), key = `${st.field}:${st.rep}`, cs = CM.getState(key, kind);
    const n = (ev.panel ? ev.panel.length : 0) + (ev.tri ? ev.tri.length : 0) + (ev.face ? ev.face.length : 0), vals = new Float64Array(n);
    let o = 0; for (const a of [ev.panel, ev.tri, ev.face]) if (a) { vals.set(a, o); o += a.length; }
    const animated = st.rep === "inst" && st.field !== "work";
    const r = CM.range(vals, cs, kind, animated && ev.amp != null ? ev.amp : null);
    const th = document.documentElement.dataset.theme || "";      // the default colour of missing values belongs to the theme
    if (!st.noValue || st.noValueOf !== th) { st.noValueOf = th; st.noValue = getComputedStyle(document.documentElement).getPropertyValue("--axis").trim() || "#777"; }
    const noValue = st.noValue;
    const map = CM.mapper(cs, r, noValue, 0.95);
    let over = false, under = false, missing = false; for (let i = 0; i < n; i++) { const q = CM.classify(vals[i], r); if (q === "over") over = true; else if (q === "under") under = true; else if (q === "missing") missing = true; }
    const pal = CM.palette(cs.palette), warn = ev.warn.slice();
    if (pal.legacy) warn.push("legacy palette: not perceptually uniform");
    if (kind === "phase" && !pal.cyclic) warn.push("non-cyclic palette on a phase quantity");
    const spec = { st: cs, r, title: ev.title, rep: REPS[fieldList().find(x => x.id === st.field).reps].find(x => x[0] === st.rep)[1], units: ev.units,
                   norm: ev.norm, theta: animated ? G.S.theta * 180 / Math.PI : null, warn, over, under, missing, noValue, kind };
    const p = { panel: ev.panel ? (i) => map(ev.panel[i]) : null, tri: ev.tri ? (i) => map(ev.tri[i]) : null,
                face: ev.face ? (i) => map(ev.face[i]) : null, legend: (ctx, W, H, Th) => CM.legend(ctx, W, H, Th, spec), spec, values: ev,
                faces: ev.face ? G.fe.fem.faces : null };         // M14: the face set these values belong to (Scene.draw)
    // M14: the same values as colour codes for the WebGL2 renderer, computed when it asks
    let codes = null;
    Object.defineProperty(p, "codes", { get: () => {
      if (!codes) { const f = CM.coder(cs, r), of = (a) => (a ? Uint16Array.from(a, f) : null); codes = Object.assign({ panel: of(ev.panel), tri: of(ev.tri), face: of(ev.face) }, CM.codeTable(cs, noValue)); }
      return codes; } });
    if (!p.panel && ev.tri) p.panel = null;
    vp.paint = p; fe.paint = p; st.last = { spec, ev, key, kind };
  }
  const fieldKey = () => ({ key: `${st.field}:${st.rep}`, kind: kindOf(st.rep, st.field) });

  // called by app.js after every content change (view, point, run, phase, animation frame)
  function onField() {
    if (!G) return;
    ensureAvail();
    const f = fillSelects();
    st.unavailable = f.reason || "";             // the chosen field is kept; the view states why it is not drawn
    if (!st.unavailable) loadData();
    refresh();
    root.GUI.legendEdit.fieldChanged();
  }

  // ------------------------------------------------------------------------------------------ Fields tab
  function renderFieldsTab() {
    const box = $("#post-fields"); if (!box || !G) return;
    const S = G.S, A = st.avail;
    if (!S.res) { box.innerHTML = `<div class="muted">no result loaded</div>`; return; }
    let h = `<h3>Availability (${esc(S.runId)} / ${esc(S.sweepId)})</h3>`;
    if (!A) { box.innerHTML = h + `<div class="muted">loading ...</div>`; return; }
    const row = (id, lab, x) => `<tr><td>${id}</td><td>${lab}</td><td>${x.available ? "<b>available</b>" : "<span class='warn'>unavailable</span>"}</td><td class="small">${esc(x.reason || x.points || x.note || "")}${x.other_points && x.available ? "<br>" + esc(x.other_points) : ""}</td></tr>`;
    h += `<table class="kvt"><tr><th>package</th><th>field</th><th>state</th><th>scope / reason</th></tr>` +
      row("P2", "displacement fields", A.fields.P2) + row("P3", "\u0394c_p on the DLM panels", A.fields.P3) + row("P4a", "panel work at k_f", A.fields.P4a) +
      row("P4b", "generalised work along V", A.fields.P4b) + row("P5", "diagnostics", A.fields.P5) + `</table>`;
    if (A.gates.length) h += `<h3>Gates (G1\u2013G5, G2-E pre-registered; G2-E/A1 and G2-RB post-observation)</h3><table class="kvt"><tr><th>gate</th><th>pass</th><th>value</th></tr>` + A.gates.map(gt => {
      const v = gt.gate === "G1" ? `max corner diff ${gt.max_diff_m} m` : gt.gate === "G2" ? `signs ${JSON.stringify(gt.signs)}; max residual ${Math.max(...(gt.residual_rel || [0])).toExponential(2)} (tol ${gt.tol_rel})` :
        gt.gate === "G3" ? `k_crit ${gt.k_crit.toPrecision(8)}, k_f ${gt.k_f.toPrecision(8)}, rel ${gt.rel_diff.toExponential(2)}` : gt.gate === "G4" ? `rel ${gt.rel_frobenius.toExponential(2)} (tol ${gt.tol_rel})` :
        gt.gate === "G2-E/A1" ? `POST-OBSERVATION amendment A1 (${gt.amendment}): E1a max|T\u2212S| ${Number(gt.E1a_T_dev_max).toExponential(2)} (tol ${gt.E1a_tol}), \u03ba ${Number(gt.E1a_kappa).toPrecision(3)}; E1b ${gt.E1b_ok ? "pass" : "fail"}; E1c ${gt.E1c_ok ? "pass" : "fail"}; E2\u2013E7 unchanged ${gt.E2_E7_unchanged ? "yes" : "no"}; controls ${gt.controls_failed_as_required ? "fail as required" : "NOT as required"}${gt.reason ? "; " + gt.reason : ""}` :
        gt.gate === "G2-RB" ? `POST-OBSERVATION route G2-RB (${gt.preregistration}): run-basis \u0394c_p from the frozen operator X; RB3 (G2 on the run basis) max residual ${Number(gt.RB3_G2_residual_max || 0).toExponential(2)}; evidence ${gt.evidence_pass ? "pass" : "not passed / not bound"}; controls ${gt.controls_failed_as_required ? "fail as required" : "NOT as required"}${gt.reason ? "; " + gt.reason : ""}` :
        gt.gate === "G2-E" ? `OI-70 equivalence (${gt.preregistration}): E1 max|T\u2212S| ${Number(gt.E1_T_dev_max).toExponential(2)} (tol ${gt.E1_tol}); E2 w ${Number(gt.E2_w_residual_max).toExponential(2)}; E4 normalwash ${Number(gt.E4_normalwash_rel).toExponential(2)}; evidence ${gt.evidence_bound ? (gt.evidence_pass ? "pass" : "failed: " + (gt.evidence_failed || []).join(", ")) : "not bound"}${gt.reason ? "; " + gt.reason : ""}` : `ratio ${gt.ratio.toExponential(2)} (tol ${gt.tol})`;
      return `<tr><td>${gt.gate}</td><td>${gt.ok ? "yes" : "<b class='warn'>NO</b>"}</td><td class="small">${esc(v)}</td></tr>`; }).join("") + `</table>`;
    const L = A.labels;
    if (A.basis_label) h += `<h3>Basis</h3><div class="small"><b>${esc(A.basis_route)}</b><br>${esc(A.basis_label)}</div>`;
    h += `<h3>Labels</h3><div class="small">${esc(L.classification_label)}<br>${esc(L.not_validation)}<br>${esc(L.oi27)}` +
      (L.deviations.length ? `<br>case deviations: ${L.deviations.map(d => esc(d.id + ": " + d.title)).join("; ")}` : "") + `<br>project deviations: ${esc(L.project_deviations.join(", "))}</div>`;
    if (st.last && st.data) h += `<h3>Shown field</h3><div class="small">${esc(st.last.spec.title)}; ${esc(st.last.spec.rep)}; units ${esc(st.last.spec.units)}; ${esc(st.last.spec.norm || "")}` +
      `; range ${esc(st.last.spec.r.mode)}; palette ${esc(CM.palette(st.last.spec.st.palette).name)}${(st.last.spec.warn || []).map(w => "<br>! " + esc(w)).join("")}</div>`;
    h += `<h3>Export (written to the workspace folder work/exports/)</h3><div class="row wrap">` +
      `<button class="btn small" data-x="csv">Field CSV</button><button class="btn small" data-x="vtp">Field VTK (.vtp)</button>` +
      `<button class="btn small" data-x="png3d">3-D view PNG</button></div>` +
      `<div class="row wrap"><button class="btn small" data-x="fe_csv" title="Nodal u_x, u_y, u_z (Re, Im, |.|, phase, Re[u e^{i theta}]) and |u| at every FE node (deck ids)">FE nodes CSV</button>` +
      `<button class="btn small" data-x="fe_vtu" title="FE mesh with exact quadratic cells (VTK 23 / 25) and the nodal fields">FE mesh VTK (.vtu)</button>` +
      `<button class="btn small" data-x="fe_elem" title="Element table: connectivity, centroid, mean of the nodal values (display aggregate)">FE elements CSV</button>` +
      `<button class="btn small" data-x="fe_sel" title="Nodal values of the selected FE node / the nodes of the selected element">Selected nodes CSV</button></div>` +
      `<div class="muted small">FE exports: structural mode (per unit modal coordinate) or aeroelastic point (N1, only when the modal-basis check passed); no stresses / strains exist in the stored results. The 3-D PNG is a raster image (no vector 3-D export).</div>` +
      `<div id="post-xout" class="small muted">${st.xmsg && st.xmsg.run === `${S.runId}|${S.sweepId}` ? esc(st.xmsg.t) : ""}</div>`;
    box.innerHTML = h;
    $$("#post-fields [data-x]").forEach(b => b.addEventListener("click", () => exportField(b.dataset.x)));
  }

  // M13: the 3-D PNG carries a visible caption below the view (the viewport canvas already holds the legend with title,
  // units, normalisation and range): run / model / sweep / Mach, result classification (verification / validation
  // status), field and representation, and for pressure / work the stored-k_f limitation and the route. Raster only:
  // no vector 3-D export is offered.
  function captionLines(spec) {
    const S = G.S, r = S.res || {}, c = r.classification || {}, fc = r.flight_condition || {};
    const L = [`Quiver 3-D view - ${S.runId || "-"} / ${S.sweepId || "-"}${fc.mach != null ? ` - M = ${fc.mach}` : ""} - ${c.label || c.class || "classification n/a"}`];
    if (spec) {
      L.push(`${spec.title} [${spec.units}] - ${spec.rep}${spec.theta != null ? ` at theta = ${Number(spec.theta).toFixed(1)} deg (Re[z e^{i theta}], e^{+i omega t})` : ""} - normalisation: ${spec.norm || "-"}`);
      if (st.field === "dcp" || st.field.startsWith("dcp_m") || st.field === "work")
        L.push("Pressure / work: harmonic modal representation at the STORED flutter reduced frequency k_f only (no other k); " + (spec.warn || []).filter(w => /basis|route|sync/i.test(w)).join("; "));
    } else L.push(S.view === "geom" ? "geometry only (no field)" : st.field === "legacy" ? "display colour: w normalised for display (no physical scale, no units)" : "no field drawn");
    L.push("Modal amplitudes are arbitrary (normalised); the deformation magnification is a display choice, not a physical vibration amplitude.");
    return L.map(s => s.replace(/\s+$/, "").replace(/; $/, ""));
  }
  function captioned(src, spec) {
    const L = captionLines(spec), lh = 16, pad = 8, H = L.length * lh + 2 * pad;
    const cv = document.createElement("canvas"); cv.width = src.width; cv.height = src.height + H;
    const cx = cv.getContext("2d"), T = getComputedStyle(document.documentElement);
    const bg = T.getPropertyValue("--page").trim() || "#ffffff", fg = T.getPropertyValue("--text-primary").trim() || "#000000";
    cx.fillStyle = bg; cx.fillRect(0, 0, cv.width, cv.height);
    cx.drawImage(src, 0, 0);
    cx.fillStyle = fg; cx.font = "12px system-ui, Segoe UI, sans-serif"; cx.textBaseline = "top";
    L.forEach((s, i) => cx.fillText(s, pad, src.height + pad + i * lh, cv.width - 2 * pad));
    return cv;
  }

  function exportKind() {
    const f = st.field;
    if (f === "dcp" || f.startsWith("dcp_m")) return "pressure";
    if (f === "work") return "work";
    if (f === "w") return "displacement_aero";
    if (f === "dwdx" || f === "dwdy") return "displacement_interface";
    return null;
  }
  async function exportField(x) {
    // the message survives a re-rendered tab: it is kept in the state and written to the element that exists now
    const S = G.S, run = `${S.runId}|${S.sweepId}`, say = (t) => { root.GUI.shell.hint(t); st.xmsg = { run, t }; const o = $("#post-xout"); if (o && `${S.runId}|${S.sweepId}` === run) o.textContent = t; };
    try {
      if (x === "png3d") {
        const spec = st.last ? st.last.spec : null;
        const cv = G.withScene(() => captioned((isFe() ? G.fe : G.vp).snapshot(), spec));
        const r = await post("/api/post/image", { run: S.runId, sweep: S.sweepId, format: "png", data: cv.toDataURL("image/png"), name: "view3d_" + st.field + "_" + st.rep,
          quantity: spec ? spec.title : "3-D view", representation: spec ? spec.rep : "geometry", units: spec ? spec.units : "-", normalisation: spec ? spec.norm : "-",
          point: pointId() || "geometry", theta_deg: spec && spec.theta != null ? spec.theta : null, table: st.field.startsWith("dcp") || st.field === "work",
          colour_map: spec ? { palette: spec.st.palette, reversed: spec.st.reversed, discrete: spec.st.discrete, bands: spec.st.bands, range: [spec.r.lo, spec.r.hi], range_mode: spec.r.mode } : null });
        say(`written ${r.folder}/${r.file} (${r.bytes} bytes, metadata in PNG tEXt)`); log("ok", `exported ${r.folder}/${r.file}`); return true;
      }
      if (x.startsWith("fe_")) {                         // M13: FE-mesh fields (tools/gui/fe_export.py)
        const pid = pointId(); if (!pid) { say("FE export: select a structural mode or an aeroelastic point first"); return; }
        const body = { run: S.runId, sweep: S.sweepId, kind: x === "fe_elem" ? "fe_elements" : "fe_nodes", format: x === "fe_vtu" ? "vtu" : "csv", point: pid, theta_deg: G.S.theta * 180 / Math.PI };
        if (x === "fe_sel") {
          const e = G.S.selEnt, fem = G.fe.fem;
          if (!e || !fem || (e.kind !== "node" && e.kind !== "element")) { say("Selected nodes CSV: select an FE node or element first"); return; }
          if (e.kind === "node") body.nodes = [e.id];
          else { const ix = fem.elemIndex.get(e.id); body.nodes = fem.conn[ix[0]][ix[1]].map(i => fem.ids[i]); }
        }
        say("writing ...");
        const r = await post("/api/post/export", body);
        say(`written ${r.folder}/${r.file} (${r.bytes} bytes)`); log("ok", `exported ${r.folder}/${r.file}`); return;
      }
      const kind = exportKind();
      if (!kind) { say("this field has no panel / interface CSV / VTK export: use the FE exports below for FE-node fields; the 3-D view PNG is available"); return; }
      const r = await post("/api/post/export", { run: S.runId, sweep: S.sweepId, kind, format: x, point: pointId() || "crit", theta_deg: G.S.theta * 180 / Math.PI });
      say(`written ${r.folder}/${r.file} (${r.bytes} bytes)`); log("ok", `exported ${r.folder}/${r.file}`);
    } catch (e) { say("export refused: " + e.message); log("error", "export: " + e.message); }
  }

  // ------------------------------------------------------------------------------------------ Diagnostics tab
  // M14.1: data of the shown case or null; a late answer or a late error of another case changes nothing
  const SER = n => `var(--series-${(n % 8) + 1})`;
  async function caseData(box, kinds) {
    const S = G.S, key = `${S.runId}|${S.sweepId}`, now = () => S.res && `${S.runId}|${S.sweepId}` === key;
    if (!S.res) { box.innerHTML = `<div class="muted">${S.loading ? "loading ..." : "no stored result for this Mach case: nothing to show"}</div>`; return null; }
    try { const d = await Promise.all(kinds.map(k => get(`/api/post/${k}/${S.runId}/${S.sweepId}`))); return now() ? d : null; }
    catch (e) { if (now()) box.innerHTML = `<div class="warn">${esc(e.message)}</div>`; return null; }
  }
  const figButtons = (id) => `<button class="btn ghost small" data-fig="${id}" title="Export as SVG (vector), with case and classification">SVG</button><button class="btn ghost small" data-fig="${id}" data-png title="Export as PNG, with case and classification">PNG</button>`;
  const head = (t, id) => `<div class="plot-h"><b>${t}</b><span class="grow"></span>${figButtons(id)}</div>`;

  async function renderRL() {
    const S = G.S, box = $("#post-rl"), d = await caseData(box, ["diagnostics"]); if (!d) return;
    const D = d[0], V = D.V, R = D.root_locus;
    box.innerHTML = `<div class="small warn">${esc(D.labels.oi27)}</div>` + head("Root locus: stored p-k eigenvalues p(V)", "dg-rl") +
      `<div class="legend">${R.osc_re.map((_, b) => `<span><i style="background:${SER(b)}"></i>B${b + 1}${D.inert[b] ? " (inert)" : ""}</span>`).join("")}<span>&times; real root</span><span class="muted">a click on a curve shows the mode shape of that point</span></div>` +
      `<div id="dg-rl" class="plotbox"></div><div class="small muted">${esc(D.note)}.</div>`;
    // oscillatory lines, real roots as markers (never joined)
    const marks = [];
    R.real_re.forEach((row, b) => row.forEach((x, i) => { if (x != null) marks.push({ x, y: 0, shape: "cross", color: SER(b), label: "" }); }));
    // the same stored sweep: a point is selectable only when its velocity is exactly the one of the result
    const same = S.res.V.length === V.length && V.every((v, i) => v === S.res.V[i]), q = S.sel;
    root.GUI.plots.line($("#dg-rl"), { series: R.osc_re.map((xr, b) => ({ id: "b" + b, label: `B${b + 1}`, color: SER(b), x: xr, y: R.osc_im[b], width: 1.6 })), title: "root locus",
      marks, xLabel: "Re p [1/s] (> 0 unstable)", yLabel: "Im p [rad/s]", vlines: [{ x: 0, label: "Re p = 0", color: "var(--text-secondary)" }], height: G.plotH(1, 130),
      selected: same && q && q.kind === "pt" ? { id: "b" + q.b, i: q.i } : null, onClick: same ? (id, i) => G.selectPoint(+id.slice(1), i) : null,
      tooltip: (id, i) => `<b>${id.toUpperCase()}</b> V = ${V[i]} m/s<br>Re p ${(+R.osc_re[+id.slice(1)][i]).toPrecision(5)} 1/s<br>Im p ${(+R.osc_im[+id.slice(1)][i]).toPrecision(6)} rad/s` });
  }

  async function renderDiag() {
    const S = G.S, box = $("#post-diag"); if (!box) return;
    const d = await caseData(box, ["diagnostics", "work"]); if (!d) return;
    const [D, Wk] = d, nB = D.root_locus.osc_re.length, half = G.plotH(2, 40);
    const bsel = +($("#dg-branch") && $("#dg-branch").value) || 0, psel = ($("#dg-pair") && $("#dg-pair").value) || "0";
    box.innerHTML = `<div class="small muted">${esc(D.note)}. ${esc(D.labels.oi27)}</div>` +
      `${head("Participation along V", "dg-part")}<label class="ctl">branch <select id="dg-branch">${Array.from({ length: nB }, (_, i) => `<option value="${i}">B${i + 1}${D.inert[i] ? " (inert)" : ""}</option>`).join("")}</select></label>` +
      `<div id="dg-part" class="plotbox"></div>` +
      `${head("Branch pair: frequency proximity, eigenvalue distance, mode similarity", "dg-pair-plot")}<label class="ctl">pair <select id="dg-pair">${D.pairs.map((p, i) => `<option value="${i}">B${p.a + 1} - B${p.b + 1}</option>`).join("")}</select></label>` +
      `<div id="dg-pair-plot" class="plotbox"></div><div id="dg-pair-txt" class="small"></div>` +
      `${head("Generalised aerodynamic work per cycle along V (N1)", "dg-work")}<div id="dg-work" class="plotbox"></div><div id="dg-work-txt" class="small"></div>` +
      `<div class="row"><button class="btn small" data-csv="sweep_work">Sweep work CSV</button><button class="btn small" data-csv="diagnostics">Diagnostics CSV</button></div><div id="dg-xout" class="xout small muted" role="status"></div>`;
    $("#dg-branch").value = String(Math.min(bsel, nB - 1)); if (D.pairs.length) $("#dg-pair").value = String(Math.min(+psel, D.pairs.length - 1));
    const PL = root.GUI.plots, V = D.V;
    const b = +$("#dg-branch").value;
    PL.line($("#dg-part"), { series: D.mode_id.map((m, j) => ({ id: "m" + m, label: `mode ${m}`, color: SER(j), x: V, y: D.participation[b].map(r => r == null ? null : r[j]) })),
      xLabel: "V [m/s]", yLabel: "participation |x_i|\u00B2 / ||x||\u00B2", yRange: [0, 1], height: half });
    if (D.pairs.length) {
      const p = D.pairs[+$("#dg-pair").value];
      PL.line($("#dg-pair-plot"), { series: [{ id: "df", label: "\u0394f / f", color: SER(0), x: V, y: p.df }, { id: "delta", label: "|p_a - p_b| / |p|", color: SER(1), x: V, y: p.delta },
        { id: "mac", label: "MAC", color: SER(2), x: V, y: p.mac, dash: "4 3" }], xLabel: "V [m/s]", yLabel: "dimensionless", height: half,
        tooltip: (id, i) => `${id} at V = ${V[i]}` });
      const at = (arr) => V.filter((_, i) => arr[i]).map(v => +v.toPrecision(5));
      const co = at(p.eigenvalue_coalescence), fp = at(p.frequency_proximity), ms = at(p.mode_similarity);
      $("#dg-pair-txt").innerHTML = `B${p.a + 1}-B${p.b + 1}: min \u0394f/f = ${p.min_df == null ? "-" : p.min_df.toPrecision(3)}, min eigenvalue distance = ${p.min_delta == null ? "-" : p.min_delta.toPrecision(3)}, max MAC = ${p.max_mac == null ? "-" : p.max_mac.toPrecision(3)}.<br>` +
        `eigenvalue coalescence (\u03B4 \u2264 ${D.thresholds.delta_coalescence}): ${co.length ? co.join(", ") + " m/s" : "<b>none</b>"}; frequency proximity (\u0394f/f \u2264 ${D.thresholds.df_proximity}, not coalesced): ${fp.length ? fp.length + " points, " + fp[0] + " - " + fp[fp.length - 1] + " m/s" : "none"}; mode similarity (MAC \u2265 ${D.thresholds.mac_similar}): ${ms.length ? ms.length + " points" : "none"}.`;
    }
    const sw = Wk.sweep_work;
    PL.line($("#dg-work"), { series: sw.W.map((row, k) => ({ id: "b" + k, label: `B${k + 1}`, color: SER(k), x: sw.V, y: row })), xLabel: "V [m/s]", yLabel: "W [J per m\u00B2 of peak displacement] (> 0: energy into the structure)", height: half,
      tooltip: (id, i) => `${id.toUpperCase()} V = ${sw.V[i]}: W = ${sw.W[+id.slice(1)][i]}` });
    $("#dg-work-txt").innerHTML = `${esc(sw.note)}. Exact p-k energy identity residual: max ${sw.identity_max_rel == null ? "-" : sw.identity_max_rel.toExponential(1)} (relative; pre-registered \u2264 1e-8). Interpolation: ${esc(sw.interpolation)}.`;
    $("#dg-branch").onchange = renderDiag; $("#dg-pair").onchange = renderDiag;
    $$("#post-diag [data-csv]").forEach(btn => btn.addEventListener("click", () => exportTable(btn.dataset.csv)));
  }
  async function exportTable(kind) {
    const S = G.S, run = S.runId, sweep = S.sweepId, out = outOf();
    try { const r = await post("/api/post/export", { run, sweep, kind, format: "csv" }); out(`written ${r.folder}/${r.file}`); log("ok", `exported ${r.folder}/${r.file}`); }
    catch (e) { out("export refused: " + e.message); log("error", "export: " + e.message); }
  }
  // the answer stands in the visible pane and in the status bar
  function outOf() { const o = $("#ws-results .pane.on .xout"); return (t) => { if (o && o.isConnected) o.textContent = t; root.GUI.shell.hint(t); }; }

  // standalone SVG: CSS variables and the .plot style rules inlined (the exported file has no stylesheet)
  function standaloneSvg(svg) {
    const cs = getComputedStyle(document.documentElement), resolve = s => s.replace(/var\((--[a-z0-9-]+)\)/gi, (_, v) => cs.getPropertyValue(v).trim() || "#888");
    const c = svg.cloneNode(true);
    c.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    c.querySelectorAll("*").forEach(e => { for (const a of Array.from(e.attributes)) if (a.value.includes("var(")) e.setAttribute(a.name, resolve(a.value)); });
    let css = "";
    for (const sh of Array.from(document.styleSheets)) { let rules = []; try { rules = Array.from(sh.cssRules); } catch (e) { continue; }
      for (const r of rules) if (r.selectorText && /\.plot\b/.test(r.selectorText)) css += resolve(r.cssText) + "\n"; }
    const bg = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    bg.setAttribute("width", "100%"); bg.setAttribute("height", "100%"); bg.setAttribute("fill", cs.getPropertyValue("--surface-1").trim());
    c.insertBefore(bg, c.firstChild);
    const style = document.createElementNS("http://www.w3.org/2000/svg", "style"); style.textContent = css + `text{font-family:system-ui,Segoe UI,sans-serif;font-size:11px}`;
    c.insertBefore(style, c.firstChild);
    return new XMLSerializer().serializeToString(c);
  }
  // M14.1: every figure of one stored case. Case, classification and quantity are read before anything is awaited (a Mach
  // change during the export cannot give the picture another name) and stand below the figure as text, not only as metadata.
  const FIGS = {
    "plot-vg": ["flutter_damping", () => (G.S.damp === "zeta" ? "damping ratio zeta along V" : "damping g along V"), "Flutter Plots"],
    "plot-vf": ["flutter_frequency", () => "frequency along V", "Flutter Plots"],
    "dg-rl": ["root_locus", () => "root locus of the stored p-k eigenvalues", "Root Locus"],
    "plot-part": ["point_participation", () => "modal participation of the selected point", "Participation"],
    "dg-part": ["participation", () => `modal participation along V, branch B${+$("#dg-branch").value + 1}`, "Diagnostics"],
    "dg-pair-plot": ["pair_metrics", () => "frequency proximity / eigenvalue distance / MAC of branches " + $("#dg-pair").selectedOptions[0].textContent, "Diagnostics"],
    "dg-work": ["sweep_work", () => "generalised aerodynamic work per cycle along V", "Diagnostics"],
    "plot-gaf-abs": ["gaf_magnitude", () => `|Q_ij| of modes ${$("#gaf-i").selectedOptions[0].textContent}, ${$("#gaf-j").selectedOptions[0].textContent}`, "GAF"],
    "plot-gaf-ph": ["gaf_phase", () => `phase of Q_ij, modes ${$("#gaf-i").selectedOptions[0].textContent}, ${$("#gaf-j").selectedOptions[0].textContent}`, "GAF"],
  };
  function figureCaption(qty) {
    const r = G.S.res, c = r.classification, L = [`Quiver - ${G.S.runId} / ${G.S.sweepId} - M = ${r.flight_condition.mach} - ${qty}`, `${c.label}. Computed prediction (linear DLM / p-k), not a measurement.`];
    const no = c.deviations.map(d => d.id).concat(c.verification && !c.verification.pass ? ["regression: " + c.verification.failed_criteria.join(", ") + " fail"] : []);
    if (no.length) L.push("Deviations of this result: " + no.join("; "));
    L.push("p-k damping is physical only near g = 0 (OI-27).");
    return L;
  }
  function withCaption(svg, lines) {                 // a copy of the figure with the lines below it, wrapped to its width
    const c = svg.cloneNode(true), w = svg.width.baseVal.value || 600, h = svg.height.baseVal.value || 260, per = Math.max(30, Math.floor((w - 16) / 5.9)), rows = [];
    for (const l of lines) { let row = ""; for (const t of l.split(" ")) { if (row && (row + " " + t).length > per) { rows.push(row); row = t; } else row = row ? row + " " + t : t; } rows.push(row); }
    const H = h + 10 + 14 * rows.length;
    c.setAttribute("height", H); c.setAttribute("viewBox", `0 0 ${w} ${H}`);
    rows.forEach((t, k) => { const e = document.createElementNS("http://www.w3.org/2000/svg", "text"); e.setAttribute("x", 8); e.setAttribute("y", h + 14 + 14 * k); e.setAttribute("fill", "var(--text-primary)"); e.setAttribute("class", "caption"); e.textContent = t; c.appendChild(e); });
    return { svg: c, w, h: H };
  }
  async function exportFigure(id, fmt) {
    const S = G.S, svg = $(`#${id} svg`), out = outOf(), F = FIGS[id];
    if (!svg || !S.res || !F) { out("no figure to export"); return false; }
    const run = S.runId, sweep = S.sweepId, qty = F[1](), norm = id === "dg-work" ? "N1" : "-", e = S.sel, fig = withCaption(svg, figureCaption(qty)), s = standaloneSvg(fig.svg);
    const point = id === "plot-part" && e ? (e.kind === "cand" ? `candidate ${e.i + 1}` : `b${e.b}:${e.i}`) : "all p-k points";
    try {
      let data = s;
      if (fmt === "png") {
        const img = new Image();
        await new Promise((ok, bad) => { img.onload = ok; img.onerror = bad; img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(s); });
        const cv = document.createElement("canvas"); cv.width = 2 * fig.w; cv.height = 2 * fig.h; const cx = cv.getContext("2d"); cx.scale(2, 2); cx.drawImage(img, 0, 0); data = cv.toDataURL("image/png");
      }
      const r = await post("/api/post/image", { run, sweep, format: fmt, data, name: F[0], quantity: qty, representation: "figure", units: "see axes", normalisation: norm, point });
      out(`written ${r.folder}/${r.file} (${r.bytes} bytes, with metadata)`); log("ok", `exported ${r.folder}/${r.file}`); return true;
    } catch (err) { out("export refused: " + (err.message || err)); log("error", "export: " + (err.message || err)); return false; }
  }

  // ------------------------------------------------------------------------------------------ wiring
  function init(gui) {
    G = gui;
    CM.load().then(() => { G.applyField(); }).catch(e => log("error", "palettes: " + e.message));
    $("#pf-field").addEventListener("change", e => { st.field = e.target.value; st.reason = ""; G.applyField(); renderFieldsTab(); });
    $("#pf-rep").addEventListener("change", e => { st.rep = e.target.value; G.applyField(); });
    root.GUI.legendEdit.init(gui);
    document.addEventListener("click", e => { const b = e.target.closest && e.target.closest("[data-fig]"); if (b) exportFigure(b.dataset.fig, b.hasAttribute("data-png") ? "png" : "svg"); });
  }

  const needsFe = () => st.field.startsWith("fe_");
  root.GUI.post = { init, onField, captionLines, captioned, refresh, needsFe, renderFieldsTab, renderDiag, state: st, evaluate, repVal, vecVal, standaloneSvg, pointId, get, postJson: post,
                    syncInfo, deformAllowed, fieldKey, caseChanged, renderRL, exportField, exportFigure, exportTable, FIGS };
})(window);
