/* M13 entity inspector and probes (docs/m13_preregistration.md F1-F5, S7).
 * Entities: FE node (deck id), FE element / face (deck element id, local face, ring of deck node ids), DLM panel
 * (index, key), interface point (index, point id). Every value is a stored value or a linear evaluation of a stored
 * complex amplitude at the phase theta: Re[z e^{i theta}] (time dependence e^{+i omega t}). The deformation
 * magnification (Scale) never enters a value. A quantity that does not exist is shown as "unavailable: <reason>",
 * never as 0. No stresses, strains or reaction forces exist in the stored results. Selecting never changes data. */
(function (root) {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const f = (v, d = 6) => (v == null || !isFinite(v) ? "-" : (+v).toPrecision(d));
  const PHASE_MASK_REL = 1e-9;        // M12 rule: phase undefined where |z| <= 1e-9 max|z| over the field
  let G = null, token = 0;
  const st = { ent: null, sup: null, supKey: null, umax: null };

  const get = (path) => root.GUI.post.get(path);
  const post = (path, body) => G.getPost(path, body);          // cached read-only POST (FE node / element info)

  // complex scalar rows: Re, Im, |z|, arg z (masked), Re[z e^{i theta}]
  function crow(name, re, im, units, th, zmax) {
    const a = Math.hypot(re, im), ph = a > PHASE_MASK_REL * (zmax || a) && a > 0 ? Math.atan2(im, re) * 180 / Math.PI : NaN;
    const inst = re * Math.cos(th) - im * Math.sin(th);
    return `<tr><td>${name}</td><td class="n">${f(re)}</td><td class="n">${f(im)}</td><td class="n">${f(a)}</td>` +
      `<td class="n">${isFinite(ph) ? f(ph <= -180 ? ph + 360 : ph, 5) : "undef."}</td><td class="n">${f(inst)}</td><td class="small">${esc(units)}</td></tr>`;
  }
  const chead = (th) => `<tr><th>quantity</th><th>Re</th><th>Im</th><th>|z|</th><th>arg z [&deg;]</th><th>Re[z e<sup>i&theta;</sup>], &theta; = ${(th * 180 / Math.PI).toFixed(0)}&deg;</th><th>units</th></tr>`;
  const unavailable = (what, why) => `<div class="probe-na"><b>${esc(what)}</b>: unavailable &ndash; ${esc(why)}</div>`;
  const kv = (k, v) => `<tr><td>${k}</td><td>${v}</td></tr>`;

  // current point / context of the 3-D view
  function context() {
    const S = G.S, g = S.geom;
    if (!g) return { kind: "none" };
    if (S.view === "smode") return { kind: "smode", mode: g.modes.mode_id[S.modeIdx], freq: g.modes.freq_hz[S.modeIdx], pid: "mode" + g.modes.mode_id[S.modeIdx] };
    if (S.view === "aemode") {
      const e = G.currentEigen(); if (!e) return { kind: "none-ae" };
      return { kind: "aemode", e, pid: root.GUI.post.pointId() };
    }
    return { kind: "geom" };
  }
  function contextRows(cx) {
    const S = G.S;
    let h = kv("run / sweep", `<span class="mono">${esc(S.runId)}</span> / <span class="mono">${esc(S.sweepId || "-")}</span>`);
    if (cx.kind === "smode") h += kv("content", `structural mode ${cx.mode} (${f(cx.freq, 5)} Hz, in vacuo)`) + kv("normalisation", "unit modal mass; values per unit modal coordinate (not a physical vibration amplitude)");
    else if (cx.kind === "aemode") {
      const e = cx.e;
      h += kv("content", `aeroelastic eigenvector, branch B${e.branch + 1}, ${esc(e.what)}`) + kv("V, k", `${f(e.V, 7)} m/s, k = ${f(e.k, 5)} (b<sub>ref</sub>)`) +
        kv("normalisation", "N1: per m of peak interface displacement amplitude (arbitrary eigenvector scale removed; not a physical amplitude)");
    } else if (cx.kind === "geom") h += kv("content", "geometry (no field)");
    else h += kv("content", "aeroelastic view: no point selected");
    const cls = S.res && S.res.classification;
    if (cls) h += kv("classification", esc(cls.label));
    return h;
  }

  // ---------------------------------------------------------------------------------------------- FE values
  function feSup(cx) {
    // complex FE nodal field of the current content: {re, im, scale, units, norm} or {na: reason}
    const FE = G.FE;
    if (!FE.model) return { na: "no FE mesh is linked to this run" };
    if (cx.kind === "geom" || cx.kind === "none" || cx.kind === "none-ae") return { na: "geometry view / no point: no displacement field" };
    if (cx.kind === "smode") {
      const M = FE.modes.get(cx.mode); if (!M) return { na: "FE modal translations not loaded yet" };
      return { re: M.d, im: null, scale: 1, units: "m per unit modal coordinate", norm: "unit modal mass", key: "s" + cx.mode };
    }
    if (!(FE.info && FE.info.aeroelastic_full_field)) return { na: "modal-basis check did not pass: aeroelastic modes are not superposed on the FE mesh" };
    if (cx.e.status === 2) return { na: "invalid p-k point: no stored mode shape (OI-27)" };
    if (!FE.sup) return { na: "superposition not computed yet" };
    return { re: FE.sup.re, im: FE.sup.im, scale: null, units: "m/m (N1)", norm: "N1", key: FE.supKey };
  }
  function compMax(U) {
    // max over the FE nodes of |u_c| per component (phase mask reference)
    if (st.umax && st.umax.key === U.key && st.umax.scale === U.scale) return st.umax.m;
    const m = [0, 0, 0], n3 = U.re.length;
    for (let j = 0; j < n3; j++) { const a = Math.hypot(U.re[j], U.im ? U.im[j] : 0); if (a > m[j % 3]) m[j % 3] = a; }
    for (let c = 0; c < 3; c++) m[c] *= U.scale;
    st.umax = { key: U.key, scale: U.scale, m };
    return m;
  }
  async function nodeProbe(id, cx, my) {
    const fe = G.fe, i = fe.fem ? fe.fem.idIndex.get(id) : null;
    if (i == null) return unavailable("field", "node not in the displayed FE mesh");
    const U = feSup(cx);
    if (U.na) return unavailable("displacement u", U.na);
    if (U.scale == null) {                                   // N1 factor of this point from the server (same as the field export)
      try { const d = await get(`/api/post/field/${G.S.runId}/${G.S.sweepId}/${cx.pid}`); if (my !== token) return "";
        if (!d.available) return unavailable("displacement u", d.reason); U.scale = d.n1_factor_per_m; }
      catch (e) { return unavailable("displacement u", e.message); }
    }
    const th = G.S.theta, zm = compMax(U), s = U.scale;
    const a = [0, 1, 2].map(c => U.re[3 * i + c] * s), b = [0, 1, 2].map(c => (U.im ? U.im[3 * i + c] : 0) * s);
    const aa = a[0] ** 2 + a[1] ** 2 + a[2] ** 2, bb = b[0] ** 2 + b[1] ** 2 + b[2] ** 2, ab = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const peak = Math.sqrt(0.5 * (aa + bb) + Math.sqrt((0.5 * (aa - bb)) ** 2 + ab ** 2)), rms = Math.sqrt(0.5 * (aa + bb));
    const c = Math.cos(th), sn = Math.sin(th), inst = Math.hypot(a[0] * c - b[0] * sn, a[1] * c - b[1] * sn, a[2] * c - b[2] * sn);
    G.S.lastProbe = { kind: "node", id, re: a, im: b, theta: th, units: U.units, peak, rms, inst };
    return `<table class="probe">${chead(th)}${["x", "y", "z"].map((n, k) => crow(`u<sub>${n}</sub>`, a[k], b[k], U.units, th, zm[k])).join("")}</table>` +
      `<table class="probe"><tr><td>|u| at &theta;</td><td class="n">${f(inst)}</td><td>peak over the cycle</td><td class="n">${f(peak)}</td><td>cycle RMS</td><td class="n">${f(rms)}</td><td class="small">${esc(U.units)}</td></tr></table>` +
      `<div class="muted small">${U.im ? "complex amplitude of the superposition u = f<sub>N1</sub> &Sigma; &xi;<sub>m</sub> &Phi;<sub>m</sub> (stored eigenvector, FE modal translations)" : "real mode: Im = 0, instantaneous = u cos &theta;"}; display magnification (Scale) does not enter these values.</div>`;
  }

  // ---------------------------------------------------------------------------------------------- render
  async function render() {
    const box = $("#insp"), ent = st.ent, my = ++token;
    if (!box) return;
    if (!ent || !G.S.geom) { box.innerHTML = `<span class="muted">nothing selected</span>`; return; }
    const cx = context(), g = G.S.geom;
    let head = "", body = "";
    // the description (synchronous for panels / points) is shown at once; the probe values follow
    const early = (h) => { if (my === token) box.innerHTML = `<table class="insp">${h}${contextRows(cx)}</table><div class="muted small">loading values ...</div>`; };
    try {
      if (ent.kind === "node") {
        const d = await post("/api/fem/node", { source: G.FE.info.source, id: ent.id }); if (my !== token) return;
        const mb = G.FE.info.modal_basis || {}, j = (mb.matched_node_ids || []).indexOf(ent.id);
        head = `<tr><th colspan=2>FE node ${d.id} (deck id) &ndash; ${esc(d.kind)}${d.constrained ? ", constrained (*BOUNDARY)" : ""}</th></tr>` +
          kv("entity", "FE mesh node") + kv("x, y, z [m]", `<span class="n">${d.xyz_m.map(v => f(v, 7)).join(", ")}</span>`) +
          kv("deck coordinates", `<span class="n">${d.native.map(v => f(v, 7)).join(", ")}</span> ${esc(d.native_unit || "")}`) +
          kv("parent elements", d.elements.map(q => `${q.id} (${esc(q.family)}, local node ${q.position + 1})`).join(", ") || "-") +
          kv("node sets", esc(d.node_sets.join(", ") || "-")) +
          kv("interface point", j < 0 ? "no" : mb.points_coincide === true ? `yes: point ${esc(g.interface.point_id[j])} (real structural point, coincident; verified)` : `nearest to point ${esc(g.interface.point_id[j])}, NOT coincident (check failed)`) +
          kv("dataset", `FE model ${esc(G.FE.info.source.spec || "")} (${esc(G.FE.info.representation)})`);
        body = await nodeProbe(ent.id, cx, my);
      } else if (ent.kind === "element") {
        const d = await post("/api/fem/element", { source: G.FE.info.source, id: ent.id }); if (my !== token) return;
        head = `<tr><th colspan=2>FE element ${d.id} &ndash; ${esc(d.family)}${ent.local != null ? `, picked face ${ent.local + 1}` : ""}</th></tr>` +
          kv("type", esc(d.description)) + kv("corner nodes", `<span class="mono">${d.corner_nodes.join(", ")}</span>`) +
          kv("midside nodes", `<span class="mono">${d.midside_nodes.join(", ") || "-"}</span>`) +
          (ent.ring ? kv("face ring (deck ids)", `<span class="mono">${ent.ring.join(", ")}</span> (corner, midside, ... ; ${d.family === "hex20" ? "external face of the solid" : "shell element face"})`) : "") +
          kv("element sets", esc(d.elsets.join(", ") || "-"));
        const PT = G.fe.paint, ev = PT && PT.values;
        if (ev && ev.face && ent.f != null) body = `<table class="probe"><tr><td>shown field on this face</td><td class="n">${f(ev.face[ent.f])}</td><td class="small">${esc(ev.units)} &ndash; ${esc(PT.spec.rep)}; face value = mean of its 8 nodal values (display aggregate, not an element result)</td></tr></table>`;
        else body = `<div class="muted small">no FE-node field shown (select a u field to see the face value); nodal values: pick a node</div>`;
        body += `<div class="muted small">no stresses / strains: the stored results contain modal displacements only</div>`;
      } else if (ent.kind === "panel") {
        const i = ent.i, q = g.aero.panels[i];
        head = `<tr><th colspan=2>DLM panel ${esc(g.aero.panel_key ? g.aero.panel_key[i] : i)} (index ${i} of ${g.aero.n_panels})</th></tr>` +
          kv("entity", "DLM aerodynamic panel (mesh of the run)") +
          kv("corners [m]", q.map(k => `<span class="n">(${g.aero.nodes[k].map(v => f(v, 5)).join(", ")})</span>`).join("<br>")) +
          kv("area [m&sup2;]", `<span class="n">${f(g.aero.area[i], 7)}</span>`) + kv("normal", `<span class="n">${g.aero.normal[i].map(v => f(v, 5)).join(", ")}</span>`) +
          kv("collocation (3/4 c) [m]", `<span class="n">${g.aero.collocation[i].map(v => f(v, 6)).join(", ")}</span>`) +
          kv("load point (1/4 c) [m]", `<span class="n">${g.aero.load_points[i].map(v => f(v, 6)).join(", ")}</span>`);
        early(head);
        body = await panelProbe(i, my);
      } else if (ent.kind === "point") {
        const i = ent.i, p = g.interface.xyz[i], mb = G.FE.info && G.FE.info.modal_basis, nid = mb && mb.matched_node_ids ? mb.matched_node_ids[i] : null;
        head = `<tr><th colspan=2>Interface point ${esc(g.interface.point_id[i])}${g.interface.constrained[i] ? " (constrained)" : ""}</th></tr>` +
          kv("entity", "real structural interface point (coupling field; IPS-R virtual points are not part of the field)") +
          kv("x, y, z [m]", `<span class="n">${p.map(v => f(v, 7)).join(", ")}</span>`) +
          (nid != null && mb.points_coincide === true ? kv("FE node", `${nid} (coincident)`) : "");
        early(head);
        body = await pointProbe(i, cx, my);
      }
    } catch (e) { if (my === token) box.innerHTML = `<span class="warn">${esc(e.message)}</span>`; return; }
    if (my !== token) return;
    box.innerHTML = `<table class="insp">${head}${contextRows(cx)}</table>${body}`;
  }

  async function panelProbe(i, my) {
    const S = G.S; if (!S.res || !S.sweepId) return unavailable("\u0394c_p", "no result loaded");
    let A;
    try { A = await get(`/api/post/availability/${S.runId}/${S.sweepId}`); } catch (e) { return unavailable("\u0394c_p", e.message); }
    if (my !== token) return "";
    if (!A.fields.P3.available) return unavailable("\u0394c_p and panel work", A.fields.P3.reason);
    let pr, wk;
    try { [pr, wk] = await Promise.all([get(`/api/post/pressure/${S.runId}/${S.sweepId}`), get(`/api/post/work/${S.runId}/${S.sweepId}`)]); }
    catch (e) { return unavailable("\u0394c_p", e.message); }
    if (my !== token) return "";
    if (!pr.available) return unavailable("\u0394c_p", pr.reason);
    const th = S.theta, zmax = Math.max(...pr.abs);
    let h = `<div class="small"><b>Flutter-mode &Delta;c<sub>p</sub> at the critical point</b> (${esc(pr.label)}; stored k<sub>f</sub> = ${f(pr.k_f_table, 7)}; ` +
      `(k<sub>crit</sub> &minus; k<sub>f</sub>)/k<sub>f</sub> = ${(+pr.k_rel_diff).toExponential(1)}). Route: ${esc(pr.basis_short || "R: original verified route (G1-G5)")}. ${esc(pr.normalisation)}.</div>` +
      `<table class="probe">${chead(th)}${crow("\u0394c<sub>p</sub>", pr.re[i], pr.im[i], pr.units, th, zmax)}</table>`;
    const pn = wk.panel;
    if (pn && pn.available) {
      h += `<table class="probe"><tr><td>W<sub>p</sub> per cycle</td><td class="n">${f(pn.W_p[i])}</td><td class="small">${esc(pn.W_p_units)}</td></tr>` +
        `<tr><td>W<sub>p</sub> / A<sub>p</sub></td><td class="n">${f(pn.density[i])}</td><td class="small">${esc(pn.density_units)}</td></tr>` +
        `<tr><td>W<sub>p</sub> / &Sigma;|W<sub>p</sub>|</td><td class="n">${f(pn.fraction[i])}</td><td class="small">- (&gt; 0: air feeds the structure)</td></tr></table>`;
    } else h += unavailable("panel work", (pn && pn.reason) || "not available");
    h += `<div class="muted small">stored k<sub>f</sub> only (P7 deferred: no &Delta;c<sub>p</sub> at other k is computed); postprocessing of stored results, not experimental validation.</div>`;
    const PT = G.reprEff() === "fe" ? G.fe.paint : G.vp.paint, ev = PT && PT.values;
    if (ev && ev.panel) h += `<div class="small">shown field on this panel: <b>${f(ev.panel[i])}</b> ${esc(ev.units)} (${esc(PT.spec.title)}, ${esc(PT.spec.rep)})</div>`;
    return h;
  }

  async function pointProbe(i, cx, my) {
    const S = G.S;
    if (cx.kind !== "smode" && cx.kind !== "aemode") return unavailable("w, \u2202w/\u2202x, \u2202w/\u2202y", "geometry view / no point: no displacement field");
    if (!cx.pid) return unavailable("w", "no point");
    let d;
    try { d = await get(`/api/post/field/${S.runId}/${S.sweepId}/${cx.pid}`); } catch (e) { return unavailable("w", e.message); }
    if (my !== token) return "";
    if (!d.available) return unavailable("w, \u2202w/\u2202x, \u2202w/\u2202y", d.reason);
    const th = S.theta, C = d.components;
    const mx = (k) => Math.max(...C[k].abs);
    return `<table class="probe">${chead(th)}${crow("w", C.w.re[i], C.w.im[i], C.w.units, th, mx("w"))}` +
      `${crow("\u2202w/\u2202x", C.dw_dx.re[i], C.dw_dx.im[i], C.dw_dx.units, th, mx("dw_dx"))}${crow("\u2202w/\u2202y", C.dw_dy.re[i], C.dw_dy.im[i], C.dw_dy.units, th, mx("dw_dy"))}</table>` +
      `<div class="muted small">${esc(d.normalisation)}</div>`;
  }

  // ---------------------------------------------------------------------------------------------- selection API
  function show(ent) { st.ent = ent || null; render(); }
  function clear() { st.ent = null; token++; const b = $("#insp"); if (b) b.innerHTML = `<span class="muted">nothing selected</span>`; }
  let rq = null;
  function refresh() {                       // after a phase / content change: re-render (throttled: at most every 150 ms)
    if (!st.ent || rq) return;
    rq = setTimeout(() => { rq = null; render(); }, 150);
  }

  // typed selection: "node 123", "elem 45", "panel 17" / panel key, "point P12"
  function parse(text) {
    const t = String(text || "").trim();
    let m = t.match(/^(?:node|n)\s*#?\s*(\d+)$/i); if (m) return { kind: "node", id: +m[1] };
    m = t.match(/^(?:elem(?:ent)?|e)\s*#?\s*(\d+)$/i); if (m) return { kind: "element", id: +m[1] };
    m = t.match(/^(?:panel|pan)\s+(.+)$/i); if (m) return { kind: "panel", key: m[1].trim() };
    m = t.match(/^(?:point|pt|ip)\s+(.+)$/i); if (m) return { kind: "point", key: m[1].trim() };
    if (/^\d+$/.test(t)) return { kind: "node", id: +t };
    return null;
  }
  function resolve(q) {
    // -> {ent} or {error}
    const g = G.S.geom; if (!q) return { error: "syntax: node <id> | elem <id> | panel <index or key> | point <id>" };
    if (!g) return { error: "no run loaded" };
    const fe = G.fe, feOn = G.reprEff() === "fe" && fe.fem;
    if (q.kind === "node") {
      if (!feOn) return { error: "FE nodes: the full FE mesh is not shown for this run / view" };
      if (!fe.fem.idIndex.has(q.id)) return { error: `node ${q.id} is not in the FE model` };
      return { ent: { kind: "node", id: q.id } };
    }
    if (q.kind === "element") {
      if (!feOn) return { error: "FE elements: the full FE mesh is not shown for this run / view" };
      if (!fe.fem.elemIndex.has(q.id)) return { error: `element ${q.id} is not a displayed element of the FE model` };
      return { ent: { kind: "element", id: q.id } };
    }
    if (q.kind === "panel") {
      const keys = g.aero.panel_key || [];
      let i = keys.indexOf(q.key);
      if (i < 0 && /^\d+$/.test(q.key) && +q.key < g.aero.n_panels) i = +q.key;
      if (i < 0) return { error: `panel ${q.key} not found (index 0-${g.aero.n_panels - 1} or a panel key)` };
      return { ent: { kind: "panel", i } };
    }
    const i = g.interface.point_id.indexOf(q.key);
    if (i < 0) return { error: `interface point ${q.key} not found` };
    return { ent: { kind: "point", i } };
  }

  function init(gui) { G = gui; }
  root.GUI = root.GUI || {};
  root.GUI.inspect = { init, show, clear, refresh, parse, resolve, state: st, render };
})(window);
