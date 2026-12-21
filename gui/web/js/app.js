/* M10 GUI controller. All numbers come from the local API (stored project records); the page computes only display
 * transformations: modal superposition w = W x of stored eigenvectors, Re[w e^{i theta}], display scaling. */
(function () {
  "use strict";
  const $ = (s) => document.querySelector(s), $$ = (s) => Array.from(document.querySelectorAll(s));
  const P = window.GUI.plots, fmt = P.fmt;
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const f = (v, d = 4) => (v == null || !isFinite(v) ? "-" : (+v).toPrecision(d));
  const pct = (v) => (v == null ? "-" : (v >= 0 ? "+" : "") + (100 * v).toFixed(2) + " %");
  const SERIES = n => `var(--series-${(n % 8) + 1})`;
  const STATUS_NAME = ["valid", "uncertain (tracking)", "invalid (no shape)"];

  const S = { catalog: null, project: null, geom: null, res: null, runId: null, sweepId: null, view: "geom", modeIdx: 0,
              sel: null, scale: 1, theta: 0, playing: false, overlay: null, overlayRes: null, gRange: "phys", job: null,
              repr: "fe", damp: "g", projSeq: 0, sweepSeq: 0, overlaySeq: 0,
              active: "view3d", pane: "results", split: true, splitOn: true, loading: false, raf: 0 };
  // M14.1: active = the tab chosen last ("view3d" or a pane); pane = the result pane shown; split = wish, splitOn = shown
  // M10.3a: request sequence numbers. Every asynchronous load writes its result only if it is still the LATEST request
  // of its kind (a slow answer for a previously selected run / Mach / overlay is discarded, never attributed to the
  // current selection).
  const DMP = window.GUI.damping;
  { const d = window.GUI.settings.get("aw.damp"); if (d === "g" || d === "zeta") S.damp = d; }
  const cache = new Map();
  const icon = window.GUI.ui.icon;

  // ------------------------------------------------------------------------------------------ API + console
  async function api(path, opts) {
    const o = Object.assign({ headers: {} }, opts || {});
    if (o.method === "POST") { o.headers["X-AGARD-GUI"] = "1"; o.headers["Content-Type"] = "application/json"; }
    let r;
    try { r = await fetch(path, o); }
    catch (e) { const err = new Error(`${o.method || "GET"} ${path}: server not reachable (${e.message}); is the GUI server running?`); err.code = "NETWORK"; err.status = 0; throw err; }
    let d; try { d = await r.json(); } catch (e) { d = { error: "BAD_RESPONSE", message: `non-JSON answer (${e.message})` }; }
    if (!r.ok) { const err = new Error(`HTTP ${r.status} ${o.method || "GET"} ${path}: ${d.message || r.statusText}`); err.code = d.error; err.status = r.status; throw err; }
    return d;
  }
  const API_EXPECTED = "m13";                // must equal tools/gui/server.py API_VERSION (checked at boot)
  async function checkServer() {
    let v;
    try { v = await api("/api/version"); }
    catch (e) { v = null; log("error", `server identity unknown (${e.message}): an older GUI server may be answering on this port`); }
    const ok = v && v.api_version === API_EXPECTED;
    if (v && !ok) log("error", `server API ${v.api_version} (pid ${v.pid}, started ${v.started_utc}) differs from this page (${API_EXPECTED}): stop that server and restart launch_gui.cmd`);
    if (!ok) { $("#start").hidden = true; const b = $("#server-banner"); if (b) { b.hidden = false; b.textContent = "Server/page version mismatch: another (older) GUI server is answering on this port. Stop it and restart launch_gui.cmd. Details in the console."; } }
    else log("info", `Quiver ${v.version}, server API ${v.api_version}, pid ${v.pid}, started ${v.started_utc}`);
    S.server = v; $("#app-version").textContent = v && v.version ? v.version : "version unknown";
    window.__serverOk = !!ok;
    return ok;
  }
  async function get(path) { if (!cache.has(path)) cache.set(path, api(path).catch(e => { cache.delete(path); throw e; })); return cache.get(path); }
  async function getPost(path, body) {            // cached POST of a read-only API (FE model payloads)
    const k = path + " " + JSON.stringify(body);
    if (!cache.has(k)) cache.set(k, api(path, { method: "POST", body: JSON.stringify(body) }).catch(e => { cache.delete(k); throw e; }));
    return cache.get(k);
  }
  const logged = new Set();
  function logOnce(level, msg) { if (!logged.has(msg)) { logged.add(msg); log(level, msg); } }
  function log(level, msg) {
    const c = $("#console"), ln = document.createElement("div"), t = new Date().toTimeString().slice(0, 8);
    ln.className = "ln " + level;
    ln.innerHTML = `<span class="t">${t}</span><span class="lv">${level.toUpperCase().padEnd(5)}</span> ${esc(msg)}`;
    c.appendChild(ln); c.scrollTop = c.scrollHeight;
  }
  const badge = (lvl, icon, text, title) => `<span class="badge ${lvl}" ${title ? `title="${esc(title)}"` : ""}><span class="ic">${icon}</span>${esc(text)}</span>`;

  // ------------------------------------------------------------------------------------------ viewport
  const vp = new window.GUI.Viewport($("#view"));
  window.GUI.render.attach(vp, window.GUI.glScene.ViewportGL);                     // M14: WebGL2 or Canvas 2D (render.js)
  vp.onSelect = (s) => { S.selEnt = s ? { kind: s.kind, i: s.i } : null; if (s) window.GUI.inspect.show(S.selEnt); else window.GUI.inspect.clear(); selectionChanged(); };
  // M14.1: the status bar names the selected entity (a click opens the inspector; it never opens by itself: the view would move under the pointer)
  function selectionChanged() {
    const e = S.selEnt, g = S.geom, b = $("#sb-sel");
    b.textContent = !e ? "" : e.kind === "node" ? `FE node ${e.id}` : e.kind === "element" ? `FE element ${e.id}` : !g ? "" :
      e.kind === "panel" ? `DLM panel ${g.aero.panel_key ? g.aero.panel_key[e.i] : e.i}` : `Interface point ${g.interface.point_id[e.i]}`;
  }

  // ------------------------------------------------------------------------------------------ M10.3 full FE representation
  // The actual FE mesh of the run's structural model (linked by record, tools/gui/fullfem.py): exact deck topology
  // (shell 8-node faces / external faces of the 20-node solids), FE modal translations at every node from the .frd.
  // Aeroelastic eigenvectors are superposed on the FE modes ONLY when the server verified that the result's modal basis
  // IS the FE import's basis (same modes, frequencies, coincident interface nodes, identical w, same sign); otherwise the
  // interface-based animation is shown and labelled. No interpolation between nodal datasets.
  const fe = new window.GUI.Scene($("#view-fe"));
  window.GUI.render.attach(fe, window.GUI.glScene.SceneGL);
  Object.assign(fe.layers, { iface: false, lete: false, stations: false, chordVec: false, spanDir: false, normals: false, panelIds: false });
  const FE = { info: null, model: null, modes: new Map(), loading: null, sup: null, supKey: null, dispKey: null };
  function ifacePts(g) { return { xyz: g.interface.xyz, ids: g.interface.point_id, constrained: g.interface.constrained, w: null }; }
  function aeroMesh(g) {
    return { nodes: g.aero.nodes, panels: g.aero.panels, collocation: g.aero.collocation, load_points: g.aero.load_points,
             normals: g.aero.normal, panel_key: g.aero.panel_key };
  }
  function resetFe() {                            // synchronously on a run change: no state of the previous run survives
    // loading: null too - a pending load of the previous run must not block the new run's load (its writes are run-guarded)
    Object.assign(FE, { info: null, model: null, modes: new Map(), loading: null, sup: null, supKey: null, dispKey: null });
    fe.fem = null; fe.disp = null; fe.dispMax = 0; fe.setAeroW(null); fe.setAero(null);
    fe.selNodes = new Set(); fe.selElems = new Set(); fe.hiddenElems = new Set(); fe.selFace = null;
    fe.selPanels = new Set(); fe.selPoints = new Set(); fe.hiddenPanels = new Set(); fe.setIface(null);
    S.selEnt = null; if (window.GUI.inspect) window.GUI.inspect.clear(); selectionChanged();       // M13 S9: no entity of another mesh survives
    const ca = $("#fe-clip-axis"); if (ca) ca.value = "none";
    fe.draw(); updateRepr();
  }
  async function loadFullFe(runId) {
    let info;
    try { info = await get(`/api/fullfem/${runId}`); } catch (e) { info = { available: false, reason: e.message }; log("error", "full FE: " + e.message); }
    if (runId !== S.runId) return;
    FE.info = info;
    if (info.available) {
      try {
        const m = await getPost("/api/fem/model", { source: info.source });
        if (runId !== S.runId) return;
        FE.model = m;
        fe.setFem({ ids: m.nodes.id, xyz: m.nodes.xyz, kind: m.nodes.kind, constrained: m.nodes.constrained, faces: m.faces,
                    edges: m.edges, families: m.families, elements: m.elements, label_limit: m.label_limit });
        if (S.geom) { fe.setAero(aeroMesh(S.geom)); fe.setIface(ifacePts(S.geom)); }
        if (S.lockCam && S.camState && S.camState.fe) fe.setCameraState(S.camState.fe);   // M13: locked camera (comparisons)
        else {
          fe.cam.yaw = vp.cam.yaw; fe.cam.pitch = vp.cam.pitch; fe.cam.persp = vp.cam.persp; fe.fit();
          // M17 (OI-89): the user moved the camera while this load ran. Switching to the FE mesh now would replace that
          // view by a fitted one without notice: the view stays as the user left it and the switch is offered instead.
          if (S.camTouched && S.repr === "fe") {
            S.repr = "iface"; S.reprDeferred = true;
            log("info", "full FE mesh ready; the view was NOT switched to it because you moved the camera while it loaded: choose 'FE mesh' under Representation to switch");
          }
        }
        const ne = Object.values(m.summary.families).reduce((a, b) => a + b.elements, 0);
        log("info", `full FE mesh: ${info.representation}; ${m.summary.nodes} nodes, ${ne} elements (${Object.keys(m.summary.families).join(", ")}) from ${info.source.spec}; link: ${info.link}`);
        const mb = info.modal_basis;
        if (mb.compatible) log("ok", `modal-basis check passed: ${mb.modes.length} result modes = FE import modes (frequencies equal, ${mb.interface_points} interface points on FE nodes, ` +
          `max |w - Phi_z| / max |w| = ${Math.max(...mb.modes.map(q => q.w_rel_residual)).toExponential(1)}): aeroelastic modes are animated on the full FE mesh`);
        else (mb.problems || []).forEach(q => log("warn", `modal-basis check: ${q} - aeroelastic modes are shown on the interface representation only`));
      } catch (e) { log("error", "full FE mesh: " + e.message); FE.info = { available: false, reason: e.message }; FE.model = null; }
    } else log("info", `${runId}: no full FE mesh (${info.reason})`);
    updateRepr(); applyField();
  }
  function reprEff() {
    if (S.repr !== "fe" || !FE.model) return "iface";
    // structural AND aeroelastic modes on the FE mesh only when the result's modal basis IS the FE import's basis
    // (otherwise an FE .frd mode would be shown under the result's mode id / frequency); the geometry is always allowed
    if (S.view !== "geom" && !(FE.info && FE.info.aeroelastic_full_field)) return "iface";
    return "fe";
  }
  function updateRepr() {
    const r = reprEff(), was = !$("#view-fe").hidden;
    if ((r === "fe") !== was) sameSelection();
    $("#view").hidden = r === "fe"; $("#view-fe").hidden = r !== "fe";
    $("#ws-results").classList.toggle("repr-fe", r === "fe");
    const sel = $("#repr-sel"); sel.value = S.repr; sel.querySelector('option[value="fe"]').disabled = !FE.model;
    let t;
    if (r === "fe") {
      const s = FE.model.summary, fam = Object.entries(s.families).map(([k, v]) => `${v.elements} ${v.types.join("/")}`).join(", ");
      t = `<b>Shown: FULL FE MESH</b> &middot; ${esc(FE.info.representation)} &middot; ${fam}, ${s.nodes} nodes (${s.midside_nodes} midside) &middot; ${esc(FE.info.source.spec.split("/").pop())}`;
    } else {
      const why = !FE.info ? "" : !FE.model ? "no FE mesh is linked to this run" : S.repr === "iface" ? "selected" :
        "the modal-basis check did not pass: modes are animated on the interface representation only";
      t = `<b>Shown: INTERFACE POINTS + DISPLAY SURFACE</b> (a triangulation of the interface points, not the FE mesh)${why ? " &middot; " + why : ""}`;
    }
    $("#reprtag").className = "reprtag " + (r === "fe" ? "fe" : "iface"); $("#reprtag").innerHTML = t;
    if (r === "fe" && !was) { fe.cam = Object.assign({}, fe.cam, { yaw: vp.cam.yaw, pitch: vp.cam.pitch }); requestAnimationFrame(() => fe.fit()); }
    else requestAnimationFrame(() => (r === "fe" ? fe.draw() : vp.draw()));
  }
  function flat3(T) {
    const n = T.length, d = new Float64Array(3 * n); let m = 0;
    for (let i = 0; i < n; i++) { const v = T[i]; d[3 * i] = v[0]; d[3 * i + 1] = v[1]; d[3 * i + 2] = v[2]; m = Math.max(m, Math.hypot(v[0], v[1], v[2])); }
    return { d, max: m };
  }
  function ensureModes(ids) {
    const need = ids.filter(m => !FE.modes.has(m));
    if (!need.length || FE.loading) return;
    const run = S.runId, t0 = performance.now();
    $("#viewlabel").innerHTML = `<b>loading FE modal translations (${need.length} mode${need.length > 1 ? "s" : ""}) ...</b>`;
    const p = Promise.all(need.map(m => api("/api/fem/mode", { method: "POST", body: JSON.stringify({ source: FE.info.source, mode: m }) })
      .then(d => { if (S.runId === run) FE.modes.set(m, flat3(d.translation)); })))
      .then(() => log("info", `FE modal translations of ${need.length} mode(s) loaded (${((performance.now() - t0) / 1000).toFixed(1)} s): actual nodal values, no interpolation`))
      .catch(e => { if (S.runId === run) { log("error", "FE modes: " + e.message); S.repr = "iface"; } })
      .finally(() => { if (FE.loading === p) FE.loading = null; if (S.runId === run) { updateRepr(); applyField(); } });
    FE.loading = p;
  }
  // display of the current content on the FE scene; returns false while modal data are loading
  // M13 P1-P3: the deformation is animated together with a Delta c_p field only when both share the modal coordinate
  // vector (verified by the server) or the same real structural-mode coordinate; otherwise it is frozen (Scale 0, stated)
  function effScale() { const PO = window.GUI.post; return PO && !PO.deformAllowed() ? 0 : S.scale; }
  function applyFeField(e) {
    const g = S.geom; fe.scale = effScale(); fe.colorByW = $("#colorw").checked;
    if (S.view === "geom") { fe.disp = null; fe.dispMax = 0; fe.setAeroW(null); fe.theta = 0; FE.dispKey = null; return true; }
    if (S.view === "smode") {
      const mid = g.modes.mode_id[S.modeIdx], M = FE.modes.get(mid);
      if (!M) { ensureModes([mid]); return false; }
      if (FE.dispKey !== "s" + mid) {
        fe.disp = M.d; fe.dispMax = M.max; FE.dispKey = "s" + mid;
        const wn = g.modes.w_aero_nodes[S.modeIdx]; fe.setAeroW(wn, Math.max(...wn.map(Math.abs)));
      }
      fe.theta = S.theta; return true;
    }
    const ids = S.res.mode_id;
    if (ids.some(m => g.modes.mode_id.indexOf(m) < 0)) {   // same guard as the interface superposition (applyField)
      log("error", "result modes are not all in the coupling mode set: no full-mesh superposition");
      fe.disp = null; fe.dispMax = 0; fe.setAeroW(null); fe.draw(); return true;
    }
    const missing = ids.filter(m => !FE.modes.has(m));
    if (missing.length) { ensureModes(ids); return false; }
    const key = `${S.runId}|${S.sweepId}|${JSON.stringify(S.sel)}`;
    if (FE.supKey !== key) {                 // complex superposition u = sum_m x_m Phi_m at every FE node (stored data only)
      const n3 = fe.fem.n * 3, re = new Float64Array(n3), im = new Float64Array(n3);
      ids.forEach((m, k) => { const P = FE.modes.get(m).d, xr = e.re[k], xi = e.im[k]; for (let j = 0; j < n3; j++) { re[j] += xr * P[j]; im[j] += xi * P[j]; } });
      let um = 0; for (let j = 0; j < n3; j += 3) um = Math.max(um, Math.sqrt(re[j] ** 2 + im[j] ** 2 + re[j + 1] ** 2 + im[j + 1] ** 2 + re[j + 2] ** 2 + im[j + 2] ** 2));
      const gi = ids.map(m => g.modes.mode_id.indexOf(m)), na = g.aero.nodes.length, ar = new Float64Array(na), ai = new Float64Array(na);
      gi.forEach((gk, m) => { const w = g.modes.w_aero_nodes[gk]; for (let j = 0; j < na; j++) { ar[j] += e.re[m] * w[j]; ai[j] += e.im[m] * w[j]; } });
      let am = 0; for (let j = 0; j < na; j++) am = Math.max(am, Math.hypot(ar[j], ai[j]));
      FE.sup = { re, im, um, ar, ai, am }; FE.supKey = key;
    }
    const U = FE.sup;                        // the scene shows Re[u e^{i theta}] of both at the same theta (M14: on the GPU with WebGL2)
    fe.setComplex(U.re, U.im, U.um, U.ar, U.ai, U.am, S.theta); FE.dispKey = null;
    return true;
  }
  fe.tool = "node";
  // M13: one selection (display state only; S1-S9). The inspector (inspect.js) shows the entity and its probes.
  const INS = window.GUI.inspect;
  function sameSelection() {                       // M14: both representations mark the entity of the inspector, or nothing
    const ent = S.selEnt; markFe(ent);
    vp.selection = ent && (ent.kind === "panel" || ent.kind === "point") ? { kind: ent.kind, i: ent.i } : null;
  }
  function markFe(ent) {
    fe.selNodes = new Set(ent && ent.kind === "node" ? [ent.id] : []); fe.selElems = new Set(ent && ent.kind === "element" ? [ent.id] : []);
    fe.selFace = ent && ent.kind === "element" && ent.f != null ? { f: ent.f } : null;
    fe.selPanels = new Set(ent && ent.kind === "panel" ? [ent.i] : []); fe.selPoints = new Set(ent && ent.kind === "point" ? [ent.i] : []);
  }
  function feSelect(ent) {
    markFe(ent); S.selEnt = ent || null;
    fe.draw();
    if (ent) { INS.show(ent); log("info", `selected ${ent.kind} ${ent.id != null ? ent.id : ent.kind === "panel" ? (S.geom.aero.panel_key ? S.geom.aero.panel_key[ent.i] : ent.i) : S.geom.interface.point_id[ent.i]}`); }
    else INS.clear();
    selectionChanged();
  }
  fe.onPick = (kind, ids, op, info) => {
    if (!ids.length) { feSelect(null); return; }
    if (kind === "nodes") feSelect({ kind: "node", id: ids[0] });
    else if (kind === "elements") feSelect(info ? { kind: "element", id: info.id, f: info.f, local: info.local, ring: info.ring } : { kind: "element", id: ids[0] });
    else if (kind === "panel") feSelect({ kind: "panel", i: ids[0] });
    else if (kind === "point") feSelect({ kind: "point", i: ids[0] });
  };
  fe.onCamera = () => { S.camTouched = true; if (S.lockCam) S.camState = { fe: fe.cameraState(), vp: vpCamState() }; };
  vp.onUserCamera = () => { S.camTouched = true; };                                  // M17 (OI-89): a deliberate move of the view
  function vpCamState() { return { cam: Object.assign({}, vp.cam) }; }
  // both presentations of the selected point's damping, from the same stored eigenvalue (display only)
  function dampRows(e) {
    return `<tr><td>g = 2 Re p / Im p (stored)</td><td class="n">${f(e.g, 4)}</td></tr>` +
      `<tr><td>&zeta; = &minus;Re p / |p|</td><td class="n">${f(e.zeta, 4)}</td></tr>`;
  }
  function showEigenProps() {
    const e = currentEigen(), box = $("#sel-point"), r = S.res;
    if (!e || !r) { box.innerHTML = ""; return; }   // never a stale table (Vibe r10 A1 / A3)
    const c = r.classification, ver = c.verification ? (c.verification.pass ? "regression vs frozen prediction: pass" : "regression: " + c.verification.failed_criteria.join(", ") + " fail") : "no regression record";
    let h = `<table><tr><th colspan=2>${S.sel.kind === "cand" ? `Flutter candidate ${S.sel.i + 1}` : "p-k sweep point"} - branch B${e.branch + 1}</th></tr>` +
      `<tr><td>V</td><td class="n">${f(e.V, 7)} m/s</td></tr><tr><td>f</td><td class="n">${f(e.f, 6)} Hz</td></tr>${dampRows(e)}` +
      `<tr><td>Mach</td><td class="n">${esc(e.mach)}</td></tr><tr><td>k</td><td class="n">${f(e.k, 5)}</td></tr><tr><td>point</td><td>${esc(e.what)}</td></tr><tr><td>eigenvector</td><td>${STATUS_NAME[e.status]}</td></tr>`;
    if (S.sel.kind === "cand") { const q = r.candidates[S.sel.i]; h += `<tr><td>q</td><td class="n">${f(q.q_Pa, 5)} Pa</td></tr><tr><td>converged</td><td>${q.converged ? "yes" : "NO"}</td></tr>`; }
    h += `<tr><td>classification</td><td>${esc(c.label)}</td></tr><tr><td>verification</td><td>${esc(ver)}</td></tr>` +
      `<tr><td>deviations</td><td>${esc(c.deviations.map(d => d.id).join(", ") || "-")}</td></tr></table>`;
    box.innerHTML = h;
  }

  // ------------------------------------------------------------------------------------------ boot
  async function boot() {
    // a mismatching (e.g. stale) server is not used for results: banner + console only (Vibe r8 F7)
    { // M14: renderer choice; the status line names what draws the view now and why
      const R = window.GUI.render, sel = $("#renderer-sel"), box = $("#renderer-status");
      const show = () => { const d = R.describe(reprEff() === "fe" ? fe : vp); sel.value = d.preference;
        $("#sb-render").textContent = d.name; $("#sb-render").title = `Renderer of the 3-D view: ${d.name}${d.reason ? " (" + d.reason + ")" : ""}. A click opens the choice.`;
        box.textContent = `${d.name} is active${d.active === "webgl2" && d.info ? ` on ${d.info.gpu}${d.info.software ? " (software)" : ""}` : ""}${d.reason ? `: ${d.reason}` : ""}`; };
      sel.addEventListener("change", () => { R.setPreference(sel.value); show(); });
      R.onMessage((lv, t) => { if (lv !== "state") log(lv, t); show(); }); show();
      window.GUI.ui.onOpen["view-pop"] = show; S.rendererState = show;
    }
    window.GUI.settings.onMessage(log);                                        // M13.2: saved / taken over / damaged settings
    if (!(await checkServer())) { log("error", "results are not loaded from a server whose API differs from this page"); return; }
    try {
      S.catalog = await get("/api/catalog");
    } catch (e) { log("error", "catalogue not available: " + e.message); return; }
    const st = S.catalog.status;
    // M14.1: verification state of the project baseline in the status bar, in both workspaces; a click opens the full record
    $("#baseline").innerHTML = badge("warning", "!", `Flutter chain: ${/not fully verified/i.test(st.baseline.status) ? "NOT FULLY VERIFIED" : st.baseline.status}`, `Verification of the generic flutter chain: ${st.baseline.status} (record: milestone ${st.baseline.milestone}, commit ${st.baseline.commit})`) +
      st.deviations.map(d => badge("serious", "!", d.id, d.title)).join("");
    $("#btn-status").title = `Status & Limitations. Flutter chain: ${st.baseline.status} (milestone ${st.baseline.milestone}, commit ${st.baseline.commit}). Deviations: ${st.deviations.map(d => d.id + " " + d.title).join("; ")}. ${st.open_issues.filter(o => o.state === "OPEN").length} open issues shown.`;
    renderTree(); setView("geom"); loadExamples();
    log("info", `catalogue: ${S.catalog.projects.length} projects (${S.catalog.projects.filter(p => p.family === "agard").length} AGARD 445.6 benchmark runs, ` +
        `${S.catalog.projects.filter(p => p.family === "synthetic").length} synthetic, ${S.catalog.projects.filter(p => p.family === "gui_project").length} registered GUI-project runs)`);
    const last = window.GUI.shell.lastCase(S.catalog), first = S.catalog.projects.find(p => p.id === (last ? last.run : "agard445_6_R")) || S.catalog.projects[0];
    window.GUI.shell.startPage(S.catalog);                                     // M14.1: over the case loaded below, or not shown (preference)
    if (first) await selectProject(first.id, last ? last.sweep : first.sweeps.find(s => s.available) ? first.sweeps.find(s => s.available).id : null);
    renderCompare();
  }

  // ------------------------------------------------------------------------------------------ M11 example library
  // Compact list; details (sources, status, capabilities, size) in the modal. Structural verification and aeroelastic
  // validation are shown as SEPARATE fields. Installed examples are read-only: "Copy to workspace" is the only action.
  async function loadExamples() {
    const box = $("#examples");
    let d;
    try { d = await api("/api/examples"); }
    catch (e) { box.innerHTML = `<span class="muted small">example library unavailable (${esc(e.message)})</span>`; return; }
    S.examples = d;
    if (!d.available) { box.innerHTML = `<span class="muted small">${esc(d.message)}</span>`; return; }
    box.innerHTML = d.examples.map((e, i) => {
      const tag = e.distribution === "local_only" ? `<span class="tag syn" title="third-party data, never distributed">local only</span>` :
                  e.copy ? `<span class="tag ext" title="${esc(e.copy.dir)}">copied</span>` : "";
      return `<div class="node" data-ex="${i}" role="button" title="${esc(e.description)}">&#9656; ${esc(e.title)} ${tag}</div>`;
    }).join("");
    $$("#examples .node[data-ex]").forEach(n => n.addEventListener("click", () => showExample(S.examples.examples[+n.dataset.ex])));
  }

  function showExample(e) {
    const kb = n => n == null ? "-" : n < 1048576 ? `${(n / 1024).toFixed(0)} kB` : `${(n / 1048576).toFixed(1)} MB`;
    let h = `<p>${esc(e.description)}</p><table>` +
      `<tr><td>id</td><td class="mono">${esc(e.id)}</td></tr>` +
      `<tr><td>distribution</td><td>${esc(e.distribution)}${e.distribution === "local_only" ? " (third-party data: never in the repository or the installer)" : ""}</td></tr>` +
      `<tr><td>structural type</td><td>${esc(e.structural_type)}</td></tr>` +
      `<tr><td>structural verification</td><td>${esc(e.status.structural_verification)}</td></tr>` +
      `<tr><td>aeroelastic validation</td><td>${esc(e.status.aeroelastic_validation)}</td></tr>` +
      `<tr><td>supported</td><td>${esc(e.capabilities.supported.join("; "))}</td></tr>` +
      `<tr><td>not supported</td><td>${esc(e.capabilities.unsupported.join("; "))}</td></tr>` +
      `<tr><td>size</td><td>${e.folder ? `${kb(e.size_bytes)}, ${e.n_files} files${e.installed ? "" : " (NOT INSTALLED)"}` : e.distribution === "local_only" ? "no data distributed (local copy only)" : "referenced (no example folder)"}</td></tr>` +
      `<tr><td>external data</td><td>${esc(e.external_data)}</td></tr>` +
      `<tr><td>projects</td><td class="mono">${esc((e.projects || []).join(", ") || "-")}</td></tr>` +
      (e.copy ? `<tr><td>workspace copy</td><td class="mono">${esc(e.copy.dir)}${e.copy.source_changed ? " (the installed example has changed since this copy)" : ""}` +
        `${e.copy.modified ? " (MODIFIED by the user since copying: never overwritten)" : e.copy.modified === false ? " (unmodified)" : ""}</td></tr>` : "") +
      `</table>` + exContents(e) + `<h3>Sources</h3><ul>${e.sources.map(s => `<li><b>${esc(s.id)}</b>: ${esc(s.citation)} <span class="muted">(${esc(s.licence)})</span>${s.url ? ` <span class="mono">${esc(s.url)}</span>` : ""}</li>`).join("")}</ul>`;
    h += `<div class="row">`;
    if (e.copyable && !e.copy) h += `<button id="ex-copy" class="btn primary">Copy to workspace</button>`;
    if (e.copyable && e.copy) h += `<button id="ex-copy" class="btn" data-new="1" title="the existing copy (modified or not) is never touched: a new folder ${esc(e.id)}-2, -3, ... with its own run ids">Copy as a new folder</button>`;
    h += `</div><div id="ex-msg" class="small"></div>`;
    $("#modal-title").textContent = `Example: ${e.title}`;
    $("#modal-body").innerHTML = h; $("#modal").hidden = false;
    const cp = $("#ex-copy");
    if (cp) cp.addEventListener("click", async () => {
      cp.disabled = true;
      try {
        const r = await api("/api/examples/copy", { method: "POST", body: JSON.stringify({ id: e.id, new_folder: cp.dataset.new === "1" }) });
        $("#ex-msg").textContent = `${r.status}: ${r.dir} (${r.runs.length} run file(s); listed under "Examples" in the explorer)`;
        log("info", `example ${e.id} ${r.status} -> ${r.dir}`);
        await reloadCatalog(); await loadExamples();
      } catch (err) { $("#ex-msg").textContent = err.message; log("error", err.message); cp.disabled = false; }
    });
    // M13: "Open" only for runs that are in the GUI run catalogue (repository runs, or the workspace copy's runs);
    // opening reads stored results only and never starts a computation.
    $$("#modal-body button[data-exopen]").forEach(b => b.addEventListener("click", () => {
      $("#modal").hidden = true; $("#start").hidden = true; if (window.__prep) window.__prep.workspace("results"); selectProject(b.dataset.exopen, null);
    }));
  }

  // M13: contents of an example (from its run files; nothing is computed): completeness class, stored results per
  // sweep and where they are, aero-matrix sources, and Open buttons for catalogue runs.
  const EX_CLASS = {
    complete: "case, model and stored results for every sweep",
    partial_results: "case and model; stored results for some sweeps only",
    case_without_results: "case and model; NO stored results (a run must be started explicitly from the Run tab)",
    structural_only: "structural / parametric example only (no flutter run file)",
    local_only: "local only: third-party data never distributed; needs the user's own local copy",
  };
  const EX_LOC = { example: "in the example folder", application: "in the application tree",
                   local_work: "local result on this machine (Git-excluded, not distributed)" };
  function exRuns(c, label) {
    if (!c || !c.runs.length) return "";
    const inCat = id => ((S.catalog && S.catalog.projects) || []).some(p => p.id === id);
    const stored = r => r.sweeps.some(s => s.result);
    return `<h3>${esc(label)}</h3><table>` + c.runs.map(r => {
      const sw = r.sweeps.map(s => `${esc(s.id)}: ${s.result ? `stored result (${esc(EX_LOC[s.location] || s.location)})` : "<b>no stored result</b>"}`).join("<br>");
      const am = r.aero_matrix_sources.map(a => `${esc(a.kind)} <span class="mono">${esc(a.path)}</span> ${a.present ? "present" : "<b>missing</b>"}`).join("<br>") || "-";
      // M13 X3: Open only for catalogue runs WITH stored results; opening never starts a computation
      const op = inCat(r.id) && stored(r) ? `<button class="btn" data-exopen="${esc(r.id)}" title="opens stored results only; nothing is computed">Open</button>`
        : !inCat(r.id) ? `<span class="muted small" title="not in the run catalogue (copy the example to the workspace first)">not openable</span>`
        : `<span class="muted small" title="no stored result: run it explicitly from the Run tab">no stored result</span>`;
      return `<tr><td class="mono">${esc(r.id)}<br>${op}</td><td>${sw}<div class="muted small">aero matrices: ${am}</div></td></tr>`;
    }).join("") + `</table>`;
  }
  function exContents(e) {
    const c = e.contents;
    if (!c) return "";
    let h = `<p class="small"><b>contents:</b> ${esc(EX_CLASS[c.class] || c.class)}${c.note ? ` &mdash; ${esc(c.note)}` : ""}</p>`;
    h += exRuns(c, e.folder ? "Runs (installed example, read-only)" : "Runs");
    if (e.copy && e.copy.contents) h += exRuns(e.copy.contents, `Runs of the workspace copy (${e.copy.dir})`);
    for (const o of e.other_copies || [])
      h += exRuns(o.contents, `Runs of the further copy ${o.dir}${o.modified ? " (modified by the user)" : ""}`);
    return h;
  }

  function renderTree() { window.GUI.explorer.render(); }                      // M14.1: explorer.js

  async function selectProject(runId, sweepId) {
    const p = S.catalog.projects.find(x => x.id === runId);
    if (!p) return;
    // "changed" also while the run's geometry is not loaded yet: a second selection during the load (e.g. a Mach of the
    // same run) supersedes the first one and must then load the geometry itself
    const changed = runId !== S.runId || !S.geom, seq = ++S.projSeq;
    S.runId = runId;
    if (changed) {                                 // nothing of the previous run stays attributed to this one
      resetFe();
      S.camTouched = false;                         // M17 (OI-89): camera moves are counted per opened run
      if (S.reprDeferred) { S.repr = "fe"; S.reprDeferred = false; }   // the deferral applied to the previous run only
      S.project = null; S.geom = null; S.res = null; S.sel = null; S.sweepId = null; S.modeIdx = 0; S.loading = true;
      S.planOk = null; S.runOut = ""; $("#sweep-sel").innerHTML = ""; $("#sweep-sel").disabled = true;   // M14.1: plan, validation and Mach list belong to the run
      vp.setGeometry(null); setVF(null); fillModeSelect();
      $("#sel-point").innerHTML = ""; INS.clear();                                           // Vibe r10 A1 / A2: no region
      $("#modetag").innerHTML = ""; $("#viewlabel").innerHTML = "";                         // keeps the previous run
      renderClassbar(); renderProv(); renderCoupling();
      renderResults(); renderMode(); renderGaf(); renderTree(); renderRun(); window.GUI.post.caseChanged();
    }
    // no Mach given (a click on the run itself): keep the Mach shown for this run, else its first available one (r10 A4)
    if (!sweepId && !changed && S.sweepId) sweepId = S.sweepId;
    if (!sweepId) { const s = p.sweeps.find(x => x.available); sweepId = s ? s.id : null; }
    try {
      if (changed) {
        log("info", `loading ${runId}: case, coupling (rebuilt from its specification) and geometry`);
        const [proj, geom] = await Promise.all([get(`/api/project/${runId}`), get(`/api/geometry/${runId}`)]);
        if (seq !== S.projSeq) return;             // a newer project selection superseded this one
        S.project = proj; S.geom = geom; S.modeIdx = 0;
        vp.setGeometry(geom);
        loadFullFe(runId);
        (proj.coupling && proj.coupling.warnings || []).forEach(w => logOnce("warn", `coupling: ${w}`));
        if (proj.coupling && proj.coupling.error) log("error", proj.coupling.error);
        renderCoupling(); fillModeSelect();
      }
      await selectSweep(sweepId);
    } catch (e) { log("error", `${runId}: ${e.message}`); if (seq === S.projSeq) { S.loading = false; renderClassbar(); } }
    if (seq !== S.projSeq) return;
    renderTree(); renderProv(); renderRun();
  }

  // One Mach case (sweep) of the current run. Everything case-dependent - curves, candidates, eigenvectors, the selected
  // branch / velocity, GAF, overlay list, classification, provenance - is cleared AT ONCE (no frame shows the previous
  // Mach's data under the new selection) and refilled only from the answer to the latest request. The structural modes
  // and the mode list are run data and stay as they are.
  async function selectSweep(sweepId) {
    const run = S.runId, seq = ++S.sweepSeq;
    S.sweepId = sweepId; S.res = null; S.sel = null; S.loading = !!sweepId;
    const p = S.catalog.projects.find(x => x.id === run);
    $("#sweep-sel").disabled = false; $("#sweep-sel").innerHTML = p.sweeps.map(s => `<option value="${esc(s.id)}" ${s.id === sweepId ? "selected" : ""} ${s.available ? "" : "disabled"}>${esc(s.available ? `M ${s.mach} (${s.id})` : `${s.id} - no result`)}</option>`).join("");
    $("#sel-point").innerHTML = "";                            // a selected p-k point belongs to its Mach
    if (window.GUI.inspect) window.GUI.inspect.refresh();     // M13: the entity (same mesh) stays; its values follow the Mach
    renderClassbar(); renderProv(); window.GUI.post.caseChanged();              // M14.1: no status or diagnostics of the previous case
    renderResults(); renderMode(); renderGaf(); applyField();
    if (sweepId) {
      try {
        const r = await get(`/api/results/${run}/${sweepId}`);
        if (seq !== S.sweepSeq || run !== S.runId) return;        // superseded: never attributed to the new selection
        if (r.run !== run || r.sweep !== sweepId) throw new Error(`answer for ${r.run} / ${r.sweep}, requested ${run} / ${sweepId}`);
        S.res = r; window.GUI.shell.opened(run, sweepId);
        log(r.outcome && r.outcome.conclusive ? "ok" : "warn", `${S.runId} / ${sweepId}: ${r.status_text}`);   // M17 OI-86: by outcome
        r.warnings.forEach(w => logOnce("warn", w));
        if (!r.provenance.checks.run_file_sha256_matches || !r.provenance.checks.case_file_sha256_matches)
          log("error", "provenance: the run or case file changed since this result was written");
        const crit = r.candidates.findIndex(c => c.relevance.startsWith("critical"));
        if (crit >= 0) S.sel = { kind: "cand", i: crit };
      } catch (e) { if (seq !== S.sweepSeq) return; log("error", `results ${sweepId}: ${e.message}`); }
    }
    if (seq !== S.sweepSeq || run !== S.runId) return;
    S.loading = false;
    fillOverlay(); renderClassbar(); renderResults(); renderMode(); renderGaf(); renderTree(); renderProv(); applyField();
    if (S.pane === "run") renderRun();
    if (["rl", "diag", "fields"].includes(S.pane)) renderPane(S.pane);
    if (window.GUI.inspect) window.GUI.inspect.refresh();
  }

  // ------------------------------------------------------------------------------------------ classification bar
  function renderClassbar() {
    const r = S.res, p = S.catalog.projects.find(x => x.id === S.runId);
    $("#strip-case").textContent = p.model ? `AGARD 445.6 - ${p.model}` : p.id.replace(/_/g, " "); $("#strip-case").title = p.description || p.id;
    let h = "";
    if (p.family === "gui_project") h += badge("serious", "!", "GUI PROJECT RUN - user-defined case, NOT validated");
    else if (p.family === "example") h += badge("serious", "!", "EXAMPLE (workspace copy) - not AGARD, NOT validated; status: File > Open Example");
    else if (p.family !== "agard") h += badge("serious", "!", "SYNTHETIC - not AGARD, not validated");
    if (r) {
      const c = r.classification;
      const lvl = c.class === "benchmark_validation" ? "good" : c.class === "benchmark_extended" ? "warning" : "serious";
      const ic = c.class === "benchmark_validation" ? "&#10003;" : "!";
      h += `<span class="badge ${lvl}" title="${esc(r.scope.statement)}"><span class="ic">${ic}</span>${esc(c.label)}</span>`;
      if (c.verification) h += badge(c.verification.pass ? "good" : "serious", c.verification.pass ? "&#10003;" : "!", c.verification.pass ? "regression vs frozen prediction: pass" : `regression: ${c.verification.failed_criteria.join(", ")} fail`, c.verification.statement);
      c.deviations.forEach(d => { h += badge("serious", "!", `${d.id}: ${d.title}`, d.detail); });
      const oc = r.outcome || { conclusive: false, headline: r.status.replace(/_/g, " ") };          // M17 (OI-86): the explicit outcome
      h += `<span id="outcome-badge" data-outcome="${esc(oc.outcome || "")}" data-conclusive="${oc.conclusive ? 1 : 0}">` +
        badge(oc.conclusive ? "info" : "serious", oc.conclusive ? "i" : "!", oc.headline, r.status_text) + `</span>`;
    } else h += S.loading ? badge("info", "&#8230;", "loading the result of this Mach case") : badge("warning", "!", "no result loaded for this sweep");
    $("#classbar").innerHTML = h;
  }
  // M14.1: facts of the model in the inspector (M10.3a: read-only properties, no click action)
  function renderModelProps() {
    const p = S.catalog.projects.find(x => x.id === S.runId), g = S.geom, box = $("#model-props"); let h = "";
    if (p && g && S.project) {
      const c = S.project.coupling || {}, row = (k, v) => `<div class="prop" role="note"><b>${k}:</b> ${v}</div>`;
      h = `<div class="props-h">Model properties (read-only)</div>` + row("Model", esc(p.description || p.id)) +
        row("Structure", `${g.interface.xyz.length} interface points (${c.n_constrained || 0} constrained)`) +
        row("Structural modes", `${g.modes.mode_id.length} (${g.modes.freq_hz.map(v => f(v, 3)).join(", ")} Hz; in vacuo, the same for every Mach)`) +
        row("Aerodynamics", `DLM, ${g.aero.n_panels} panels`) + row("Coupling", esc((c.method || "").toUpperCase().replace("_", "-")));
      if (S.res) h += row(`Aeroelastic eigenvectors (M ${esc(S.res.flight_condition.mach)})`, `${S.res.branches.length} branches x ${S.res.V.length} V`);
    }
    // M10.1: the full FE mesh exists only for the CalculiX models A and B; R has the TM-100492 interface points only
    const FE_SPEC = { A: "cases/agard445_6/modal_import/A0.calculix.json", B: "cases/agard445_6/modal_import/B0.calculix.json" };
    if (p && FE_SPEC[p.model]) h += `<button class="btn small" id="btn-open-fe" data-spec="${esc(FE_SPEC[p.model])}" title="FEM &amp; Preprocessor workspace">Open full FE model (${esc(p.model)}0)</button>`;
    else if (p && p.model === "R") h += `<div class="prop" role="note">R: interface-point geometry only (no FE mesh in the project). The NASA TM-100492 modes are tabulated at 121 points; no element topology exists, none is invented.</div>`;
    box.innerHTML = h;
    const ob = $("#btn-open-fe");
    if (ob) ob.onclick = () => window.__prep && window.__prep.openSpec(ob.dataset.spec);
  }

  // ------------------------------------------------------------------------------------------ 3-D content
  // M10.3a: the structural-mode list belongs to the run (in-vacuo modes, Mach-independent): it is rebuilt only when the
  // run changes and is ALWAYS usable (it no longer depends on the 3-D view: choosing a mode shows it in the Structural
  // view). Its value is written only when it differs and never while the list has the focus (an open list is not
  // overwritten by the animation loop).
  function fillModeSelect() {
    const g = S.geom, sel = $("#mode-sel");
    sel.innerHTML = g ? g.modes.mode_id.map((m, i) => `<option value="${i}">mode ${m} - ${f(g.modes.freq_hz[i], 4)} Hz</option>`).join("")
                      : `<option value="">loading ...</option>`;
    sel.disabled = !g;
    syncModeSelect(true);
  }
  function syncModeSelect(force) {
    const sel = $("#mode-sel");
    if (!S.geom || sel.value === String(S.modeIdx)) return;
    if (force || document.activeElement !== sel) sel.value = String(S.modeIdx);
  }
  function setView(v) {
    S.view = v;
    $$("#viewmode button").forEach(b => b.classList.toggle("on", b.dataset.v === v));
    updateRepr(); applyField();
  }

  // aeroelastic eigenvector currently selected: {x:{re,im}, label, status, V, g, f, branch}
  function currentEigen() {
    const r = S.res; if (!r || !S.sel) return null;
    if (S.sel.kind === "cand") {
      const c = r.candidates[S.sel.i]; if (!c || !r.crit_x) return null;
      return { re: r.crit_x.re[S.sel.i], im: r.crit_x.im[S.sel.i], status: c.converged && c.oscillatory ? 0 : 2, V: c.V, g: 0, zeta: 0, f: c.f_hz, k: c.k,
               branch: c.branch, mach: r.flight_condition.mach, what: `${c.relevance} (g = 0 crossing)` };
    }
    const b = r.branches[S.sel.b], i = S.sel.i;
    if (!b || i == null || i < 0 || i >= r.V.length) return null;          // a selection never outlives its sweep
    return { re: b.x.re[i], im: b.x.im[i], status: b.status[i], V: r.V[i], g: b.g[i], zeta: b.g[i] == null ? null : DMP.zetaFromP(b.p.re[i], b.p.im[i]),
             f: b.f_hz[i], k: b.k[i], branch: S.sel.b, mach: r.flight_condition.mach,
             what: `sweep point ${i + 1}/${r.V.length}`, method: b.method[i], mac: b.selection_mac[i], cls: b.tracked_class && b.tracked_class[i] };
  }

  function setVF(fld) {
    const PO = window.GUI.post;
    if (PO) PO.onField();                         // M12: physical colour field (values independent of Scale)
    if (reprEff() === "fe") {                     // the FE scene shows the content; the labels stay the same
      const e = S.view === "aemode" ? currentEigen() : null;
      const none = !fld || (fld.pts === null && fld.nodes === null);
      if (S.view !== "geom" && none) { fe.disp = null; fe.dispMax = 0; fe.setAeroW(null); FE.dispKey = null; }
      else if (!applyFeField(e)) { return; }
      if (PO && PO.needsFe()) PO.refresh();                  // FE-node fields read the superposition just computed
      if (fe.iface) fe.iface.w = S.view === "geom" ? null : S.ifW || null;   // interface points move with the same display factor
      fe.draw();                                             // M13: one draw per content change / animation frame
      if (fld && fld.label) fld = Object.assign({}, fld, { sublabel: (fld.sublabel || "") + (S.view === "aemode" ? "; full FE mesh: u = sum x_m Phi_m with the FE modal translations (basis verified identical)" : S.view === "smode" ? "; full FE mesh: FE modal translations at every node" : "") });
    }
    if (PO && fld && fld.label) { const sy = PO.syncInfo(); if (sy.applies) fld = Object.assign({}, fld, { sublabel: (fld.sublabel || "") + "; " + sy.text }); }
    vp.setField(fld);
    $("#viewlabel").innerHTML = fld && fld.label ? `<b>${esc(fld.label)}</b><span>${esc(fld.sublabel || "")}</span>` : "";
    INS.refresh();                                  // M13: probe values follow the phase / point (throttled)
  }
  function applyField() {
    const g = S.geom; if (!g) return;
    syncModeSelect(false);
    const span = vp.span || 1, tag = $("#modetag");
    if (S.view === "geom") {
      setVF(null);
      tag.innerHTML = reprEff() === "fe" ? `<span class="k s">GEOMETRY</span><div class="muted">actual FE mesh (${esc(FE.info.representation)}) + ${g.aero.n_panels} DLM panels</div>` :
        `<span class="k s">GEOMETRY</span><div class="muted" title="${esc(g.interface.triangles_note)}">${S.geom.interface.xyz.length} interface points, ${g.aero.n_panels} DLM panels; grey surface = display triangulation, not the FE mesh</div>`;
      return;
    }
    let zp, zn, label, sub, cls;
    if (S.view === "smode") {
      const k = S.modeIdx, wp = g.modes.w_interface[k], wn = g.modes.w_aero_nodes[k];
      const m = Math.max(...wp.map(Math.abs), ...wn.map(Math.abs)) || 1, a = 0.18 * span * effScale() / m, c = Math.cos(S.theta);
      zp = wp.map(v => a * v * c); zn = wn.map(v => a * v * c); S.ifW = wp;
      label = `Structural mode ${g.modes.mode_id[k]}: ${f(g.modes.freq_hz[k], 5)} Hz`;
      sub = "real in-vacuo mode, unit modal mass; display amplitude x cos(theta)";
      cls = `<span class="k s">STRUCTURAL MODE</span><div class="muted">real normal mode (no aerodynamics), ${esc(g.method.toUpperCase().replace("_", "-"))} transfer to panels</div>`;
    } else {
      const e = currentEigen();
      if (!e) { setVF(null); tag.innerHTML = `<span class="k n">AEROELASTIC MODE</span><div class="muted">select a point on the V-g / V-f curves or a flutter candidate</div>`; return; }
      if (e.status === 2 || e.re == null || e.re.some(v => v == null)) {
        setVF({ pts: null, nodes: null, label: "No mode shape at this point", sublabel: "invalid p-k point (non-oscillatory, unconverged or failed checks): no eigenvector is shown" });
        tag.innerHTML = `<span class="k n">NO SHAPE</span><div class="muted">p-k status ${STATUS_NAME[2]} (OI-27)</div>`; return;
      }
      const ids = S.res.mode_id, gi = ids.map(m => g.modes.mode_id.indexOf(m));
      if (gi.some(i => i < 0)) { log("error", "result modes not in the coupling mode set"); return; }
      const sup = (Wm) => {                                      // complex superposition sum_m x_m W[m]
        const n = Wm[0].length, re = new Float64Array(n), im = new Float64Array(n);
        gi.forEach((gk, m) => { const w = Wm[gk], xr = e.re[m], xi = e.im[m]; for (let j = 0; j < n; j++) { re[j] += xr * w[j]; im[j] += xi * w[j]; } });
        return [re, im];
      };
      const [pr_, pi_] = sup(g.modes.w_interface), [nr_, ni_] = sup(g.modes.w_aero_nodes);
      let m = 0; for (let j = 0; j < pr_.length; j++) m = Math.max(m, Math.hypot(pr_[j], pi_[j])); for (let j = 0; j < nr_.length; j++) m = Math.max(m, Math.hypot(nr_[j], ni_[j]));
      const a = 0.18 * span * effScale() / (m || 1), c = Math.cos(S.theta), s = Math.sin(S.theta);
      zp = Array.from(pr_, (v, j) => a * (v * c - pi_[j] * s)); zn = Array.from(nr_, (v, j) => a * (v * c - ni_[j] * s));
      S.ifW = Float64Array.from(pr_, (v, j) => v * c - pi_[j] * s);
      label = `Aeroelastic mode B${e.branch + 1} at V = ${f(e.V, 6)} m/s (M ${S.res.flight_condition.mach})`;
      sub = `complex p-k eigenvector, ${e.what}; g = ${f(e.g, 3)} (zeta = ${f(e.zeta, 3)}), f = ${f(e.f, 5)} Hz, k = ${f(e.k, 4)}; Re[w e^{i theta}]`;
      cls = `<span class="k a">AEROELASTIC MODE</span><div class="muted">complex eigenvector (structure + aerodynamics), status ${STATUS_NAME[e.status]}</div>`;
      if (e.status === 1) cls += `<div style="color:var(--warning)">! tracking-uncertain point</div>`;
    }
    vp.colorBy = $("#colorw").checked ? "w" : "flat";
    setVF({ pts: zp, nodes: zn, label, sublabel: sub });
    tag.innerHTML = cls;
  }

  // M14.1: one animation loop; it rests while the view is hidden and goes on at the same phase
  function sceneShown() { return !$("#ws-results").hidden && (reprEff() === "fe" ? fe : vp).c.clientWidth > 0; }
  function animate() {
    if (S.raf || !S.playing || !sceneShown()) return;
    let last = performance.now();
    const step = (now) => {
      S.raf = 0;
      if (!S.playing || !sceneShown()) return;
      S.theta = (S.theta + Math.max(0, now - last) / 1000 * 2 * Math.PI * (S.speed || 0.6)) % (2 * Math.PI); last = now;
      $("#phase").value = Math.round(S.theta * 180 / Math.PI); $("#phase-val").textContent = $("#phase").value + "°";
      applyField(); S.raf = requestAnimationFrame(step);
    };
    S.raf = requestAnimationFrame(step);
  }

  // ------------------------------------------------------------------------------------------ results tab
  // height of n plots of a pane: they fill the visible part, beside each other when the pane is wide
  function plotH(n, rest) {
    const b = $("#ws-results .tabbody"), cols = b.clientWidth >= 900 ? 2 : 1, rows = Math.ceil(n / cols);
    return Math.round(Math.max(170, Math.min(560, (b.clientHeight - rest) / rows - 34)));
  }
  function fillOverlay() {
    const opts = [`<option value="">none</option>`];
    for (const p of S.catalog.projects) for (const s of p.sweeps) {
      if (!s.available || (p.id === S.runId && s.id === S.sweepId)) continue;
      if ((p.family === "agard") !== (S.catalog.projects.find(x => x.id === S.runId).family === "agard")) continue;
      const v = `${p.id}|${s.id}`;
      opts.push(`<option value="${esc(v)}" ${S.overlay === v ? "selected" : ""}>${esc((p.model ? "model " + p.model : p.id) + " M " + s.mach)}</option>`);
    }
    $("#overlay-sel").innerHTML = opts.join("");
    if (S.overlay && !opts.some(o => o.includes(`"${S.overlay}"`))) { S.overlay = null; S.overlayRes = null; S.overlaySeq++; }
  }

  function selectPoint(b, i) {                     // a stored p-k point, chosen in V-g, V-f or the root locus
    S.sel = { kind: "pt", b, i };
    if (S.view !== "aemode") setView("aemode"); else applyField();
    renderResults(); renderMode(); showEigenProps(); if (S.pane === "rl") window.GUI.post.renderRL();
  }
  function emptyNote() {
    const p = S.catalog && S.catalog.projects.find(x => x.id === S.runId), other = p && p.sweeps.find(x => x.available);
    return `<div class="card"><b>No stored result for this Mach case.</b><div class="notes">${other ? "Choose another Mach case in the explorer or in the strip above." :
      "This case has not been run. Plan &amp; Run starts a stored case; a project is run from the preprocessor (step 9)."} Nothing is estimated or interpolated.</div></div>`;
  }
  function renderResults() {
    const r = S.res;
    $("#vg-title").textContent = S.damp === "g" ? "Damping V-g" : "Damping V-\u03B6";
    if (!r) {
      ["#plot-vg", "#plot-vf", "#cand", "#legend", "#res-notes"].forEach(s => $(s).innerHTML = "");
      $("#res-status").innerHTML = S.loading ? `<span class="muted">loading the result ...</span>` : emptyNote();
      $("#cand").innerHTML = $("#res-status").innerHTML; return;
    }
    $("#res-status").innerHTML = `<b>${esc(r.status_text)}</b>${r.error ? `<div style="color:var(--critical)">${esc(r.error)}</div>` : ""}`;
    // M10.3a damping presentation (display only, gui/web/js/damping.js): "g" = the stored p-k damping (g > 0 unstable),
    // "zeta" = the damping ratio of the SAME stored eigenvalue, zeta = -Re p / |p| (zeta > 0 stable; exact, not -g/2).
    // Both are drawn only where the stored root is oscillatory; the 0 line (onset / recovery) is the same in both.
    const DM = S.damp, DL = DMP.LABEL[DM], dv = (b, i) => DMP.value(DM, b, i), dvals = (b) => b.g.map((_, i) => dv(b, i));
    if (DM === "zeta") $("#res-status").innerHTML += `<div class="muted small" id="res-status-zeta">In the &zeta; presentation an onset (g from &minus; to +) is a &zeta; crossing from + to &minus;, and a recovery from &minus; to +; at the same velocities.</div>`;
    const V = r.V, series = [], vf = [];
    r.branches.forEach((b, k) => {
      const hollow = new Set(b.status.map((s, i) => (s === 1 ? i : -1)).filter(i => i >= 0));
      series.push({ id: `b${k}`, label: b.label, color: SERIES(k), x: V, y: dvals(b), hollow, width: b.inert ? 1.2 : 2 });
      vf.push({ id: `b${k}`, label: b.label, color: SERIES(k), x: V, y: b.f_hz, hollow, width: b.inert ? 1.2 : 2 });
    });
    const ov = S.overlayRes;
    if (ov) ov.branches.forEach((b, k) => {
      series.unshift({ id: `o${k}`, label: `overlay ${b.label}`, color: SERIES(k), x: ov.V, y: dvals(b), dash: "4 4", width: 1.2, opacity: 0.55 });
      vf.unshift({ id: `o${k}`, label: `overlay ${b.label}`, color: SERIES(k), x: ov.V, y: b.f_hz, dash: "4 4", width: 1.2, opacity: 0.55 });
    });
    const marksG = [], marksF = [], vl = [];
    r.candidates.forEach((c, i) => {
      const crit = c.relevance.startsWith("critical");
      const mk = { x: c.V, shape: "diamond", color: crit ? "var(--text-primary)" : "var(--text-secondary)", label: crit ? `V_f ${f(c.V, 5)}` : "" };
      marksG.push(Object.assign({ y: 0 }, mk)); marksF.push(Object.assign({}, mk, { y: c.f_hz, label: crit ? `f_f ${f(c.f_hz, 4)} Hz` : "", below: crit && r.references && r.references.experiment && r.references.experiment.f_hz > c.f_hz }));
    });
    const ref = r.references;
    if (ref && ref.experiment) {
      marksF.push({ x: ref.experiment.V, y: ref.experiment.f_hz, shape: "square", color: "var(--surface-1)", fill: "var(--surface-1)", stroke: "var(--text-primary)", label: "EXP", below: !marksF.some(m => m.below) });
      vl.push({ x: ref.experiment.V, label: "EXP V_f (TN D-1616 Table II)" });
    }
    r.divergence_V.forEach(v => vl.push({ x: v, label: "static divergence" }));
    const sel = S.sel && S.sel.kind === "pt" ? { id: `b${S.sel.b}`, i: S.sel.i } : null;
    const both = (b, i) => `g ${f(b.g[i], 4)} &middot; &zeta; ${f(DMP.zetaFromP(b.p.re[i], b.g[i] == null ? null : b.p.im[i]), 4)}`;
    const tip = (id, i) => {
      if (id[0] === "o") { const b = ov.branches[+id.slice(1)]; return `<b>overlay ${b.label}</b> (M ${esc(ov.flight_condition.mach)}; display only, not selectable)<br>V ${f(ov.V[i], 5)} m/s<br>${both(b, i)}, f ${f(b.f_hz[i], 4)} Hz`; }
      const b = r.branches[+id.slice(1)], st = b.status[i];
      return `<b>${b.label}</b> &middot; M ${esc(r.flight_condition.mach)} &middot; point ${i + 1}<br>V ${f(V[i], 6)} m/s<br>${both(b, i)} (${DL.sym} plotted)<br>f ${f(b.f_hz[i], 5)} Hz &middot; k ${f(b.k[i], 4)}` +
        `<br>Re p ${f(b.p.re[i], 4)} 1/s<br>${STATUS_NAME[st]}${st === 2 ? " - no stored eigenvector, no shape" : " - click to animate the stored eigenvector"}`;
    };
    const click = (id, i) => { if (id[0] === "b") selectPoint(+id.slice(1), i); };
    // physical window: g in [-0.30, +0.15], mapped exactly to zeta (the axis is flipped: stable up for zeta)
    const yr = S.gRange !== "phys" ? null : DM === "g" ? [-0.3, 0.15] : [DMP.zetaFromG(0.15), DMP.zetaFromG(-0.3)];
    const band = DM === "g" ? { y0: -0.1, y1: 0.1 } : { y0: DMP.zetaFromG(0.1), y1: DMP.zetaFromG(-0.1) };
    P.line($("#plot-vg"), { series, xLabel: "V [m/s]", yLabel: DL.axis, yRange: yr, marks: marksG, vlines: vl, band,
      corner: { top: DM === "g" ? DL.unstable : DL.stable, bottom: DM === "g" ? DL.stable : DL.unstable },
      selected: sel, tooltip: tip, onClick: click, height: plotH(2, 118), title: DM === "g" ? "V-g" : "V-zeta" });
    P.line($("#plot-vf"), { series: vf, xLabel: "V [m/s]", yLabel: "frequency f [Hz]", marks: marksF, vlines: vl, selected: sel, tooltip: tip, onClick: click, height: plotH(2, 118), title: "V-f" });
    $("#legend").innerHTML = r.branches.map((b, k) => `<span><i style="background:${SERIES(k)}"></i>${b.label}${b.inert ? " (inert)" : ""}</span>`).join("") +
      `<span><span class="mk" style="background:var(--text-primary)"></span>${DL.crossing}</span>` +
      (ref && ref.experiment ? `<span>&#9633; EXP (TN D-1616 Table II)</span>` : "") + (ov ? `<span>dashed: overlay ${esc(S.overlay.split("|").join(" / "))}</span>` : "") +
      `<span>&#9633; open square: tracking-uncertain point</span>`;
    let t = `<table><tr><th>#</th><th>relevance</th><th>branch</th><th class="n">V [m/s]</th><th class="n">f [Hz]</th><th class="n">k</th><th class="n">q [Pa]</th><th>conv.</th></tr>`;
    r.candidates.forEach((c, i) => {
      t += `<tr class="click ${c.relevance.startsWith("critical") ? "crit" : ""}" data-c="${i}"><td>${i + 1}</td><td>${esc(c.relevance)}</td><td>B${c.branch + 1}</td>` +
        `<td class="n">${f(c.V, 7)}</td><td class="n">${f(c.f_hz, 6)}</td><td class="n">${f(c.k, 5)}</td><td class="n">${f(c.q_Pa, 5)}</td><td>${c.converged ? "yes" : "NO"}</td></tr>`;
    });
    t += `</table>`;
    if (ref && (ref.experiment || ref.frozen_prediction)) {
      t += `<table style="margin-top:8px"><tr><th>reference</th><th>class</th><th class="n">V [m/s]</th><th class="n">f [Hz]</th><th>source</th></tr>`;
      if (ref.experiment) t += `<tr><td>experiment</td><td>EXP</td><td class="n">${f(ref.experiment.V, 7)}</td><td class="n">${f(ref.experiment.f_hz, 6)}</td><td>${esc(ref.experiment.source)}, point ${ref.experiment.point}</td></tr>`;
      if (ref.frozen_prediction) t += `<tr><td>frozen prediction</td><td>computed</td><td class="n">${f(ref.frozen_prediction.V, 7)}</td><td class="n">${f(ref.frozen_prediction.f_hz, 6)}</td><td>${esc(ref.frozen_prediction.source)}</td></tr>`;
      if (ref.errors_vs_exp) t += `<tr><td colspan=2><b>this result vs EXP (signed)</b></td><td class="n"><b>${pct(ref.errors_vs_exp.V)}</b></td><td class="n"><b>${pct(ref.errors_vs_exp.f_hz)}</b></td><td>(prediction - EXP) / EXP</td></tr>`;
      t += `</table>`;
    } else if (ref) t += `<div class="notes">${esc(ref.note)}</div>`;
    $("#cand").innerHTML = t;
    $$("#cand tr.click").forEach(tr => tr.addEventListener("click", () => { S.sel = { kind: "cand", i: +tr.dataset.c }; setView("aemode"); renderResults(); renderMode(); showEigenProps(); if (!S.splitOn) tab("view3d"); }));
    const notes = [
      "Each curve is a tracked p-k root (branch B1 ... = continued from in-vacuo mode 1 ...); no curve is frequency-sorted.",
      "Gaps: the root is non-oscillatory there (g and f undefined); real roots are kept in the stability record, not drawn.",
      DM === "g" ? "Damping g = 2 Re p / Im p as stored (g > 0: unstable, g < 0: stable). p-k damping is physical only near g = 0 (shaded |g| <= 0.1); strongly damped values are not physical results (OI-27)."
                 : "Damping ratio zeta = -Re p / |p| of the stored eigenvalue (zeta > 0: stable, zeta < 0: unstable; display only, the stored g is unchanged). Exact relation zeta = -g / sqrt(4 + g^2); g = -2 zeta only for small damping. The zeta = 0 and g = 0 crossings are the same velocities. Physical only near zeta = 0 (shaded, = |g| <= 0.1); strongly damped values are not physical results (OI-27).",
      "Static divergence (a real root crossing zero) is marked as a vertical line; it is never drawn as a damping curve nor classified as flutter.",
      `Sweep: fixed M = ${r.flight_condition.mach}, fixed density; NOT an atmospheric trajectory. ${r.flight_condition.convention}.`];
    if (r.divergence_V.length === 0) notes.push("No static divergence below V_end (exact static criterion).");
    // M17: the record is stated with the rule the outcome uses (|g| <= 1e-9 neutral, formulation 4.5); the strict-sign
    // flags of numerically neutral roots are named as such, never as an instability beside a "no onset" outcome
    const un = r.unstable_V_neutrality_rule || r.unstable_V, neutralOnly = r.unstable_V.filter(v => !un.includes(v)).length;
    if (un.length) notes.push(`Stability record: unstable at ${un.length} of ${r.stability.V.length} sweep velocities (first ${f(un[0], 5)} m/s; rule: an oscillatory root with g > 1e-9 or a static divergence).`);
    if (neutralOnly) notes.push(`At ${neutralOnly} further velocities only numerically neutral roots (0 < g <= 1e-9, for example an inert in-plane mode) are positive: not an instability (formulation 4.5).`);
    $("#res-notes").innerHTML = "<ul>" + notes.map(n => `<li>${esc(n)}</li>`).join("") + "</ul>";
  }

  // ------------------------------------------------------------------------------------------ mode tab
  function renderMode() {
    const r = S.res, e = currentEigen();
    if (!r || !e) { $("#mode-info").innerHTML = `<div class="muted">Select a flutter candidate or a point on the V-g curve.</div>`; $("#plot-part").innerHTML = ""; return; }
    const ids = r.mode_id;
    let part = null;
    if (e.re && !e.re.some(v => v == null)) { const a = e.re.map((v, i) => v * v + e.im[i] * e.im[i]), s = a.reduce((p, q) => p + q, 0); part = a.map(v => v / s); }
    const ci = r.candidates.findIndex(c => c.relevance.startsWith("critical"));
    const cp = ci >= 0 ? r.candidates[ci].participation : null;
    let h = `<table><tr><th colspan=2>${esc(`Branch B${e.branch + 1}, ${e.what}`)}</th></tr>` +
      `<tr><td>Mach</td><td class="n">${esc(e.mach)}</td></tr><tr><td>V</td><td class="n">${f(e.V, 7)} m/s</td></tr>${dampRows(e)}` +
      `<tr><td>f</td><td class="n">${f(e.f, 6)} Hz</td></tr><tr><td>k = &omega; b_ref / V</td><td class="n">${f(e.k, 5)}</td></tr>` +
      `<tr><td>eigenvector status</td><td>${STATUS_NAME[e.status]}</td></tr>`;
    if (e.method) h += `<tr><td>p-k method</td><td>${esc(e.method)}</td></tr><tr><td>selection MAC</td><td class="n">${f(e.mac, 5)}</td></tr>`;
    if (e.cls) h += `<tr><td>root class (stability.py)</td><td>${esc(e.cls)}</td></tr>`;
    $("#mode-info").innerHTML = h + "</table>";
    const groups = [];
    if (part) groups.push({ label: "selected", color: "var(--series-1)", values: part });
    if (cp) groups.push({ label: "critical", color: "var(--series-2)", values: cp, outline: true });
    P.bars($("#plot-part"), { labels: ids.map(m => `mode ${m}`), groups, yLabel: "participation", height: Math.min(360, plotH(1, 330)) });
    $("#mode-notes").innerHTML = `<div class="legend"><span><i style="background:var(--series-1)"></i>selected point</span>${cp ? `<span><i style="background:var(--series-2)"></i>critical flutter point (outline)</span>` : ""}</div>` +
      `Participation |x_i|^2 / sum |x|^2 in the unit-modal-mass basis (kinetic-energy share). The 3-D shape is the stored complex eigenvector superposed on the stored structural modes (display phase: largest component real); nothing is interpolated between sweep velocities.`;
  }

  // ------------------------------------------------------------------------------------------ GAF tab
  function renderGaf() {
    const r = S.res; if (!r) { ["#plot-gaf-abs", "#plot-gaf-ph", "#gaf-i", "#gaf-j"].forEach(s => $(s).innerHTML = ""); $("#gaf-notes").innerHTML = ""; return; }
    const ids = r.gaf.mode_id, opt = ids.map((m, i) => `<option value="${i}">${m}</option>`).join("");
    const i0 = +($("#gaf-i").value || 0), j0 = +($("#gaf-j").value || 0);
    $("#gaf-i").innerHTML = opt; $("#gaf-j").innerHTML = opt;
    $("#gaf-i").value = String(Math.min(i0, ids.length - 1)); $("#gaf-j").value = String(Math.min(j0, ids.length - 1));
    const i = +$("#gaf-i").value, j = +$("#gaf-j").value, k = r.gaf.k;
    const absv = k.map((_, n) => r.gaf.abs[n][i][j]), ph = k.map((_, n) => r.gaf.phase_deg[n][i][j]);
    const tip = (lab, arr, u) => (id, n) => `<b>Q(${ids[i]},${ids[j]})</b> at tabulated k = ${f(k[n], 4)}<br>${lab} ${f(arr[n], 5)} ${u}`;
    P.line($("#plot-gaf-abs"), { series: [{ id: "a", label: "|Q|", color: "var(--series-1)", x: k, y: absv, hollow: new Set(k.map((_, n) => n)) }],
      xLabel: "reduced frequency k [-]", yLabel: "|Q_ij| [m]", tooltip: tip("|Q|", absv, "m"), height: plotH(2, 130) });
    P.line($("#plot-gaf-ph"), { series: [{ id: "p", label: "phase", color: "var(--series-2)", x: k, y: ph, hollow: new Set(k.map((_, n) => n)) }],
      xLabel: "reduced frequency k [-]", yLabel: "phase [deg], unwrapped", tooltip: tip("phase", ph, "deg"), height: plotH(2, 130) });
    $("#gaf-notes").innerHTML = `Generalised aerodynamic force Q_ij(M = ${r.flight_condition.mach}, k) = (H_l Phi_i)^T diag(A n_z) DCP(Phi_j) in ${esc(r.gaf.units)}; ` +
      `markers = the ${k.length} tabulated k nodes (k_max = ${f(k[k.length - 1], 3)}; no extrapolation), phase = atan2(Im, Re) unwrapped along k (no +-180 deg jumps); straight lines between nodes are display only (the solver uses ${esc(r.aerodynamics.interpolation)}). ` +
      `Source: ${esc(r.gaf.provider)} (${esc(r.aero_matrix.path || "")}).`;
  }

  // ------------------------------------------------------------------------------------------ compare tab
  function renderCompare() {
    const rows = [];
    for (const p of S.catalog.projects) for (const s of p.sweeps) if (s.available) rows.push({ p, s });
    let t = `<table><tr><th>case</th><th class="n">M</th><th>class</th><th>outcome</th><th class="n">V_f [m/s]</th><th class="n">f_f [Hz]</th><th class="n">&Delta;V vs EXP</th><th class="n">&Delta;f vs EXP</th><th>vs frozen prediction</th></tr>`;
    for (const { p, s } of rows) {
      const c = s.critical, e = s.references && s.references.errors_vs_exp, v = s.classification.verification;
      t += `<tr class="click" data-run="${esc(p.id)}" data-sweep="${esc(s.id)}"><td>${esc(p.model ? "AGARD " + p.model : p.id)}</td><td class="n">${s.mach}</td>` +
        `<td>${esc(s.classification.class.replace("benchmark_", "").replace("_", " "))}</td>` +
        // M17 (Codex review C F2): the outcome, never the bare legacy status; V_f only for a presented critical point
        `<td class="small" data-conclusive="${s.outcome && s.outcome.conclusive === true ? 1 : 0}">${esc(s.outcome ? s.outcome.headline : s.status.replace(/_/g, " "))}</td>` +
        `<td class="n">${c ? f(c.V, 6) : "-"}</td><td class="n">${c ? f(c.f_hz, 5) : "-"}</td><td class="n">${e ? pct(e.V) : "-"}</td><td class="n">${e ? pct(e.f_hz) : "-"}</td>` +
        `<td>${v ? (v.pass ? "pass" : v.failed_criteria.join(", ") + " fail") : "n/a"}${s.classification.deviations.map(d => " " + d.id).join("")}</td></tr>`;
    }
    $("#cmp-table").innerHTML = t + "</table>";
    $$("#cmp-table tr.click").forEach(tr => tr.addEventListener("click", () => { tab("results"); selectProject(tr.dataset.run, tr.dataset.sweep); }));
    const ag = rows.filter(r => r.p.family === "agard" && r.s.critical);
    const models = [...new Set(ag.map(r => r.p.model))];
    const mk = (key) => models.map((m, k) => {
      const rr = ag.filter(r => r.p.model === m).sort((a, b) => a.s.mach - b.s.mach);
      return { id: m, label: `model ${m}`, color: SERIES(k), x: rr.map(r => r.s.mach), y: rr.map(r => r.s.critical[key]) };
    });
    const exp = []; const seen = new Set();
    ag.forEach(r => { const e = r.s.references.experiment; if (e && !seen.has(e.M)) { seen.add(e.M); exp.push(e); } });
    const tip = (key, u) => (id, i) => { const rr = ag.filter(r => r.p.model === id).sort((a, b) => a.s.mach - b.s.mach)[i]; return `<b>model ${id}</b>, M ${rr.s.mach}<br>${key} ${f(rr.s.critical[key], 6)} ${u}<br>${esc(rr.s.classification.class)}`; };
    P.line($("#plot-cmp-v"), { series: mk("V"), xLabel: "Mach number", yLabel: "flutter speed V_f [m/s]", height: Math.min(300, plotH(2, 200)), tooltip: tip("V_f", "m/s"),
      marks: exp.map(e => ({ x: e.M, y: e.V, shape: "square", fill: "var(--surface-1)", stroke: "var(--text-primary)", label: "EXP" })),
      vlines: [{ x: 0.901, label: "M 0.901: extended (not validated)" }] });
    P.line($("#plot-cmp-f"), { series: mk("f_hz"), xLabel: "Mach number", yLabel: "flutter frequency f_f [Hz]", height: Math.min(300, plotH(2, 200)), tooltip: tip("f_f", "Hz"),
      marks: exp.map(e => ({ x: e.M, y: e.f_hz, shape: "square", fill: "var(--surface-1)", stroke: "var(--text-primary)", label: "EXP" })) });
    $("#cmp-legend").innerHTML = models.map((m, k) => `<span><i style="background:${SERIES(k)}"></i>model ${m}</span>`).join("") + `<span>&#9633; EXP: TN D-1616 Table II (tabulated points, weakened model 3)</span>`;
    $("#cmp-notes").innerHTML = `Lines join the three analysed Mach numbers only (no faired boundary). M 0.499 / 0.678: validation conditions; M 0.901: extended comparison. Linear subsonic DLM does not reproduce the transonic dip. ` +
      `The frequency over-prediction at M 0.499 / 0.678 is open and not attributed (OI-36). Synthetic cases have no reference and are not plotted here.`;
  }

  // ------------------------------------------------------------------------------------------ coupling tab
  function renderCoupling() {
    const c = S.project && S.project.coupling;
    if (!c || c.error) { $("#coupling").innerHTML = `<div class="card">${esc(c ? c.error : "no coupling")}</div>`; return; }
    const lv = (s) => s === "pass" || s === "verified" ? badge("good", "&#10003;", s) : s === "pass_with_warnings" || s === "available_unverified" ? badge("warning", "!", s) : badge("serious", "!", s);
    let h = `<div class="card"><h3>${esc(c.method_label)}</h3><table>` +
      `<tr><td>coupling spec</td><td class="mono">${esc(c.spec)}</td></tr><tr><td>interface points</td><td>${c.n_interface_points} (${c.n_constrained} constrained, excluded from the spline)</td></tr>` +
      `<tr><td>DLM panels</td><td>${c.n_panels}</td></tr><tr><td>load model</td><td>${esc(c.load_model)} - loads return through H_l^T (virtual-work consistent)</td></tr>` +
      `<tr><td>modes</td><td>${c.mode_id.join(", ")}</td></tr><tr><td>normalisation</td><td>${esc((c.normalisation || {}).status)}; production eligible: ${(c.normalisation || {}).production_eligible}</td></tr>` +
      (c.conditioning ? `<tr><td>spline condition number</td><td class="n">${f(c.conditioning.condition_number, 3)} (${esc(c.conditioning.status)})</td></tr>` : "") + `</table></div>`;
    h += `<h3>Quality checks (preregistered tolerances)</h3><table><tr><th>check</th><th>result</th></tr>`;
    for (const [k, v] of Object.entries(c.checks || {})) h += `<tr><td>${esc(k)}</td><td>${v ? badge("good", "&#10003;", "pass") : badge("critical", "&#10007;", "FAIL")}</td></tr>`;
    h += `</table><div class="notes">Tolerances: ${esc(Object.entries(c.tolerances || {}).map(([k, v]) => `${k} ${v}`).join(", "))}. Rigid-body reproduction: max value error ${f(c.rigid_body_reproduction && c.rigid_body_reproduction.max_value_err_rel, 3)}, max slope error ${f(c.rigid_body_reproduction && c.rigid_body_reproduction.max_slope_err, 3)} 1/m.</div>`;
    h += `<h3>Capability ladder</h3><table><tr><th>level</th><th>capability</th><th>status</th><th>reasons</th></tr>`;
    for (const l of c.ladder) h += `<tr><td>${l.level}</td><td>${esc(l.name)}</td><td>${lv(l.status)}</td><td>${esc((l.reasons || []).join("; "))}</td></tr>`;
    h += `</table>`;
    if (c.out_of_plane_fraction_per_mode) h += `<h3>Out-of-plane fraction per mode |w| / |u|</h3><div class="notes">${c.mode_id.map((m, i) => `mode ${m}: ${f(c.out_of_plane_fraction_per_mode[i], 3)}`).join(" &middot; ")}</div>`;
    h += `<h3>Warnings</h3>` + (c.warnings.length ? `<ul>${c.warnings.map(w => `<li>${esc(w)}</li>`).join("")}</ul>` : `<div class="muted">none</div>`);
    h += `<div class="notes">${esc(c.disclaimer || "")} The 3-D aerodynamic-node shapes are the coupling spline evaluated at the panel nodes (display only). ` +
      `A coupling quality pass shows interpolation consistency, not validated transfer fidelity; level 8 (flutter executable) is decided per run.</div>`;
    $("#coupling").innerHTML = h;
  }

  // ------------------------------------------------------------------------------------------ provenance tab
  function renderProv() {
    const p = S.project, r = S.res; if (!p) { $("#prov").innerHTML = `<div class="muted">loading ...</div>`; return; }
    const c = p.case;
    let h = `<div class="card"><h3>${esc(c.title || c.id)}</h3><table>` +
      `<tr><td>case</td><td class="mono">${esc(c.path)}</td></tr><tr><td>case id / kind</td><td>${esc(c.id)} / ${esc(c.kind)}</td></tr>` +
      `<tr><td>schema</td><td>${esc(c.schema_version)}</td></tr><tr><td>case sha256</td><td class="mono">${esc(c.sha256.slice(0, 20))}...</td></tr>` +
      `<tr><td>run file</td><td class="mono">${esc(p.run_file)}</td></tr><tr><td>description</td><td>${esc(p.description)}</td></tr></table>` +
      (c.scope_notes ? `<ul>${c.scope_notes.map(n => `<li>${esc(n)}</li>`).join("")}</ul>` : "") + `</div>`;
    if (c.references && c.references.length) h += `<h3>References</h3><table>${c.references.map(x => `<tr><td>${esc(x.id)}</td><td>${esc(x.citation)}</td><td>${esc(x.locator)}</td></tr>`).join("")}</table>`;
    if (c.inputs && c.inputs.length) h += `<h3>Declared inputs</h3><table><tr><th>id</th><th>path</th><th>sha256</th></tr>${c.inputs.map(x => `<tr><td>${esc(x.id)}</td><td class="mono">${esc(x.path)}</td><td class="mono">${esc((x.sha256 || "").slice(0, 12))}...</td></tr>`).join("")}</table>`;
    if (Object.keys(p.acknowledgements || {}).length) h += `<h3>Acknowledgements in the run file</h3><pre class="plan">${esc(JSON.stringify(p.acknowledgements, null, 1))}</pre>`;
    if (r) {
      const ck = r.provenance.checks;
      h += `<h3>Result file</h3><table><tr><td>file</td><td class="mono">${esc(r.file)} (${esc(r.schema)})</td></tr>` +
        `<tr><td>array checksums</td><td>${badge("good", "&#10003;", "verified on load")}</td></tr>` +
        `<tr><td>run file unchanged since the result</td><td>${ck.run_file_sha256_matches ? badge("good", "&#10003;", "yes") : badge("critical", "&#10007;", "NO")}</td></tr>` +
        `<tr><td>case file unchanged since the result</td><td>${ck.case_file_sha256_matches ? badge("good", "&#10003;", "yes") : badge("critical", "&#10007;", "NO")}</td></tr>` +
        `<tr><td>src tree sha256</td><td class="mono">${esc(r.provenance.src_tree_sha256.slice(0, 20))}...</td></tr>` +
        `<tr><td>written at commit</td><td class="mono">${esc(r.provenance.git_commit || "-")}</td></tr>` +
        `<tr><td>aerodynamic matrices</td><td>${esc(r.aero_matrix.provider)} ${esc(r.aero_matrix.path || "")}</td></tr>` +
        `<tr><td>solver</td><td>p-k (tol ${r.solver.tol_abs} / ${r.solver.tol_rel}), ${esc(r.solver.interpolation)} GAF, ${esc(r.solver.kernel)} DLM kernel</td></tr></table>`;
      h += `<h3>Capability (level 8: flutter executable)</h3><table>${r.capability.map(l => `<tr><td>${l.level}</td><td>${esc(l.name)}</td><td>${esc(l.status)}</td></tr>`).join("")}</table>`;
      h += `<h3>Scope</h3><div class="notes">${esc(r.scope.statement)}<br>${esc(r.scope.disclaimer)}</div>`;
      h += `<h3>Not modelled</h3><ul class="notes">${r.unsupported_not_modelled.map(n => `<li>${esc(n)}</li>`).join("")}</ul>`;
      h += `<h3>Convergence</h3><div class="notes">all oscillatory p-k points converged: ${r.convergence.pk_all_converged}; refinements: ${r.convergence.refinements}; ` +
        `non-converged points: ${r.convergence.non_converged_points.length}; non-oscillatory points: ${r.convergence.non_oscillatory.length}; eigenvectors ${esc(JSON.stringify(r.eigensolutions.counts))}</div>`;
    }
    $("#prov").innerHTML = h;
  }

  // ------------------------------------------------------------------------------------------ plan & run tab
  function renderRun(extra) {
    const p = S.project; if (!p) { $("#run").innerHTML = `<div class="muted">loading ...</div>`; return; }
    const j = S.job;
    let h = `<div class="card"><h3>Safe workflow for ${esc(p.run)}</h3>` +
      `<p class="muted">1 Validate the case (no numerics) &rarr; 2 Plan (reused / missing aerodynamic matrices, no numerics) &rarr; 3 Execute (only if no DLM computation is needed; separate process, hard wall-clock limit, cancellable). Output goes to <code>work/gui/jobs/</code>; stored results are never overwritten.</p>` +
      `<div class="row"><button id="btn-validate" class="btn">1 Validate case</button><button id="btn-plan" class="btn">2 Plan</button>` +
      `<label class="ctl">limit [s] <input id="timeout" type="number" min="30" max="1800" step="30" value="300" style="width:80px"></label>` +
      `<button id="btn-exec" class="btn primary" ${S.planOk === p.run ? "" : "disabled"} title="enabled after an accepted plan that needs no DLM computation">3 Execute</button>` +
      `<button id="btn-cancel" class="btn danger" ${j && j.state === "running" ? "" : "disabled"}>Cancel</button></div></div>`;
    if (j) h += jobCard(j);
    h += `<div id="run-out">${extra || S.runOut || ""}</div>`;
    h += `<div class="card"><h3>Why the limit</h3><div class="notes">${esc(S.catalog.status.execution_note)}</div></div>`;
    $("#run").innerHTML = h;
    $("#btn-validate").onclick = doValidate; $("#btn-plan").onclick = doPlan; $("#btn-exec").onclick = doExec; $("#btn-cancel").onclick = doCancel;
  }
  function jobCard(j) {
    // M17 (Codex review C F8): a completed job is "good" only when every sweep outcome is explicitly conclusive
    const allC = !!(j.sweeps && j.sweeps.length && j.sweeps.every(s => s.outcome && s.outcome.conclusive === true));
    const lvl = ({ running: "info", completed: allC ? "good" : "serious", failed: "critical", aborted_timeout: "critical", cancelled: "serious", interrupted: "serious" })[j.state] || "serious";
    let h = `<div class="card"><h3>Job ${esc(j.id)} - ${esc(j.run)}</h3>${badge(lvl, j.state === "completed" ? "&#10003;" : "!", j.state.replace("_", " "))} ` +
      `<span class="num">${f(j.elapsed_s, 3)} s of ${j.timeout_s} s</span><div class="notes">${esc(j.policy)}</div>`;
    if (j.sweeps && j.sweeps.length) {
      h += `<table><tr><th>sweep</th><th>outcome</th><th>V_f</th><th>vs stored result</th></tr>`;
      for (const s of j.sweeps) h += `<tr><td>${esc(s.id)}</td><td data-conclusive="${s.outcome && s.outcome.conclusive === true ? 1 : 0}">${esc(s.status_text)}</td><td class="n">${s.critical ? f(s.critical.V, 7) : "-"}</td>` +
        `<td>${s.compared_with_stored ? esc(s.compared_with_stored.note) : "-"}</td></tr>`;
      h += `</table>`;
    }
    if (j.tree) h += `<div class="notes">process tree terminated: ${j.tree.killed.length} process(es); survivors: ${j.tree.survivors.length ? j.tree.survivors.join(", ") : "none (verified)"}</div>`;
    h += `<pre class="plan">${esc(j.log_tail || "(no output yet)")}</pre></div>`;
    return h;
  }
  // M14.1 (review 2): an answer belongs to the project object that was open when it was asked for; a later one gets nothing of it
  function late(p, run, what) { if (S.project === p) return false; log("info", `${what} ${run}: answer discarded, another run was opened`); return true; }
  async function doValidate() {
    const p = S.project, run = S.runId; if (!p) return;
    try { const v = await api(`/api/validate/${run}`, { method: "POST" });
      if (late(p, run, "validation")) return;
      S.runOut = `<div class="card"><h3>Case validation: ${esc(v.status)}</h3><div class="notes">${esc(v.case)}; canonical checksum ${esc((v.checksum || "").slice(0, 16))}...</div>` +
        (v.errors.length ? `<ul>${v.errors.map(e => `<li>${esc(e.code)} ${esc(e.path)}: ${esc(e.message)}</li>`).join("")}</ul>` : `<div class="muted">no errors</div>`) +
        `<pre class="plan">${esc(JSON.stringify({ capabilities: v.capabilities, readiness: v.readiness }, null, 1))}</pre></div>`;
      log(v.status === "invalid" ? "error" : "ok", `validation ${run}: ${v.status}`); renderRun();
    } catch (e) { log("error", "validation: " + e.message); }
  }
  async function doPlan() {
    const p = S.project, run = S.runId; if (!p) return;
    try { const pl = await api(`/api/plan/${run}`, { method: "POST" });
      if (late(p, run, "plan")) return;
      S.planOk = pl.accepted && pl.executable ? run : null;
      S.runOut = pl.accepted ? `<div class="card"><h3>Plan: ${pl.executable ? "executable without DLM computation" : "NOT executable from the GUI"}</h3><div class="notes">${esc(pl.reason)}</div><pre class="plan">${esc(pl.text)}</pre></div>`
        : `<div class="card"><h3>Plan REJECTED</h3><ul>${pl.problems.map(q => `<li>${esc(q.code)} ${esc(q.where)}: ${esc(q.message)}</li>`).join("")}</ul></div>`;
      log(pl.executable ? "ok" : "warn", `plan ${run}: ${pl.reason}`); renderRun();
    } catch (e) { log("error", "plan: " + e.message); }
  }
  async function doExec() {
    const run = S.runId;
    if (!S.project || S.planOk !== run) { log("warn", "execute: this run has no accepted plan; press Plan first"); renderRun(); return; }
    const t = +$("#timeout").value;
    try { S.job = await api(`/api/jobs`, { method: "POST", body: JSON.stringify({ run, timeout_s: t }) });
      log("info", `job ${S.job.id} started (${run}, limit ${t} s)`); renderRun(); poll();
    } catch (e) { log("error", "execute: " + e.message); }
  }
  async function doCancel() {
    if (!S.job) return;
    try { await api(`/api/jobs/${S.job.id}/cancel`, { method: "POST" }); log("warn", `cancel requested for job ${S.job.id}`); } catch (e) { log("error", e.message); }
  }
  async function poll() {
    if (!S.job) return;
    try { S.job = await api(`/api/jobs/${S.job.id}`); } catch (e) { log("error", e.message); return; }
    if ($('[data-p="run"]').classList.contains("on")) renderRun();
    window.GUI.ui.setJob(`job ${S.job.id} (${S.job.run}): ${S.job.state}${S.job.elapsed_s != null ? ", " + Math.round(S.job.elapsed_s) + " s" : ""}`, S.job.state === "running" ? "info" : S.job.state === "completed" ? "good" : "serious");
    if (S.job.state === "running") { setTimeout(poll, 1000); return; }
    log(S.job.state === "completed" ? "ok" : "error", `job ${S.job.id}: ${S.job.state}` + (S.job.state === "completed" ? "" : " - aborted runs are never a stability result"));
    (S.job.sweeps || []).forEach(s => log(s.outcome && s.outcome.conclusive ? "info" : "warn", `  ${s.id}: ${s.status_text}`));   // M17 OI-86
    renderRun();
  }

  // ------------------------------------------------------------------------------------------ status modal
  // M13.2: what a defect report needs to name this exact program (from /api/version; nothing is typed here)
  function buildIdentity() {
    const v = S.server; if (!v) return `<p class="notes">Version unknown: the server did not identify itself.</p>`;
    const b = v.build || {}, rows = [["Version", v.version], ["Build", b.kind], ["Source commit", b.commit], ["Built (UTC)", b.built_utc],
      ["Quiver.exe SHA-256", b.exe_sha256], ["Build record", b.problem], ["Server API", v.api_version], ["Python", v.python]].filter(r => r[1]);
    return `<h3>Build identity (copy this into a defect report)</h3><table id="build-id">${rows.map(r => `<tr><td>${esc(r[0])}</td><td class="mono">${esc(r[1])}</td></tr>`).join("")}</table>`;
  }
  function showStatus() {
    const st = S.catalog.status;
    let h = `<p>${badge("warning", "!", `Flutter chain: ${st.baseline.status}`)} <span class="muted">record: ${esc(st.baseline.record)}, commit ${esc(st.baseline.commit)}</span></p>`;
    h += `<h3 id="status-scope">Scope rules</h3><ul>${st.scope_rules.map(s => `<li>${esc(s)}</li>`).join("")}</ul>`;
    h += `<h3>Recorded deviations (preregistered criteria not met; not relaxed)</h3><table><tr><th>id</th><th>deviation</th><th>detail</th><th>record</th></tr>` +
      st.deviations.map(d => `<tr><td>${esc(d.id)}</td><td>${esc(d.title)}</td><td>${esc(d.detail)}</td><td class="mono">${esc(d.record)}</td></tr>`).join("") + `</table>`;
    h += `<h3>Open issues relevant to these results (live from docs/open_issues.md)</h3><table><tr><th>id</th><th>P</th><th>area</th><th>issue</th><th>status</th></tr>` +
      st.open_issues.map(o => `<tr><td>${esc(o.id)}</td><td>${esc(o.priority)}</td><td>${esc(o.area)}</td><td>${esc(o.title)}</td><td>${esc(o.status.length > 260 ? o.status.slice(0, 260) + " ..." : o.status)}</td></tr>`).join("") + `</table>`;
    h += `<h3>Evidence classes</h3><div class="notes">EXP measured (TN D-1616 Table II); REF published definition; CAL calculated reference; DIG digitised; DER derived; ASM assumption. ` +
      `All curves in this GUI are computed predictions of the linear DLM / p-k model, not measurements.</div>`;
    // About (M10.3b branding): the identity block heads the existing status dialog - no separate screen
    const about = `<div class="about"><img class="brand-sig brand-on-light" src="brand/signature-light.svg" alt="" onerror="this.onerror=null;this.src='brand/signature-light.png'">` +
      `<img class="brand-sig brand-on-dark" src="brand/signature-dark.svg" alt="" onerror="this.onerror=null;this.src='brand/signature-dark.png'">` +
      `<div class="about-text"><b>Quiver</b> - Computational aeroelasticity<br>Developer: BlueLeaf Dynamics GmbH<br>` +
      `Linear DLM / p-k flutter chain, AGARD 445.6 benchmark</div></div>` + buildIdentity();
    h = about + h;
    $("#modal-title").textContent = "About Quiver - verification status and limitations";
    $("#modal-body").innerHTML = h; $("#modal").hidden = false;
  }

  // ------------------------------------------------------------------------------------------ wiring
  // M14.1: the 3-D view and the result panes are tabs of one work area. Split view shows the 3-D view beside the chosen pane
  // (as before); without it, or in a narrow window, one tab fills the area. Nothing is rebuilt: the views are only hidden.
  // Without a choice by the user the split view is the default of wide windows only (the plots need about 480 px, the view more).
  const MIN_SPLIT = 740, AUTO_SPLIT = 1500;
  let splitChosen = false;
  const paneShown = () => !$("#ws-results").hidden && (S.splitOn || S.active !== "view3d");
  function tab(name) {
    if (!$(`#tabs button[data-t="${name}"]`)) return;
    S.active = name;
    if (name !== "view3d") { S.pane = name; $$("#ws-results .pane").forEach(p => p.classList.toggle("on", p.dataset.p === name)); $("#ws-results .tabbody").scrollTop = 0; }
    layout(); renderPane(S.pane);
  }
  function renderPane(name) {
    if (!S.catalog) return;
    const PO = window.GUI.post;
    ({ results: renderResults, tables: renderResults, mode: renderMode, gaf: renderGaf, compare: renderCompare, run: () => renderRun(), prov: renderProv, coupling: renderCoupling,
       fields: PO.renderFieldsTab, diag: PO.renderDiag, rl: PO.renderRL }[name] || (() => {}))();
  }
  function layout() {
    const w = $("#ws-results"), W = w.clientWidth || window.innerWidth, wide = (q) => { const e = $(q); return e ? e.getBoundingClientRect().width : 0; };
    const free = W - (w.classList.contains("noleft") ? 0 : wide("#ws-results .sidebar") || 230) - (w.classList.contains("insp") ? wide("#inspector") || 290 : 0);
    if (!splitChosen) S.split = W >= AUTO_SPLIT;
    S.splitOn = S.split && free >= MIN_SPLIT;
    w.classList.toggle("noright", !S.splitOn && S.active === "view3d"); w.classList.toggle("noview", !S.splitOn && S.active !== "view3d");
    $$("#tabs button").forEach(b => { const t = b.dataset.t, on = t === S.active || (S.splitOn && (t === "view3d" || t === S.pane));
      b.classList.toggle("on", on); b.setAttribute("aria-selected", String(t === S.active)); b.tabIndex = t === S.active ? 0 : -1; });
    const sb = $("#btn-split"); sb.classList.toggle("on", S.split); sb.setAttribute("aria-pressed", String(S.split));
    sb.title = `Split View (X): 3-D view and the selected tab side by side${S.split && !S.splitOn ? " - the window is too narrow now, one tab is shown" : ""}`;
    animate();
  }
  function setSplit(on) {                       // null: back to the default for this window width
    splitChosen = on != null; S.split = !!on; if (splitChosen) window.GUI.settings.set("aw.split", on ? "1" : "0"); else window.GUI.settings.remove("aw.split");
    layout(); renderPane(S.pane); window.GUI.ui.redraw(); }
  function inspector(on, auto) {
    const w = $("#ws-results"); if (on == null) on = !w.classList.contains("insp");
    w.classList.toggle("insp", on); $("#btn-insp").classList.toggle("on", on); $("#btn-insp").setAttribute("aria-pressed", String(on));
    if (!auto) window.GUI.settings.set("aw.insp", on ? "1" : "0");
    layout(); window.GUI.ui.redraw();
  }
  { // saved layout; the old "results panel hidden" (M10.3) means: no split view
    const LS = window.GUI.settings, v = LS.get("aw.split"); const hid = LS.get("aw.ws-results.noright") === "1"; splitChosen = v != null || hid; S.split = v === "1";
    if (LS.get("aw.insp") === "1") inspector(true, true); else layout();
  }
  $("#btn-split").addEventListener("click", () => setSplit(!S.split));
  // a picture of the 3-D view needs a view of real size: when another tab covers it, it is shown for the capture only
  function withScene(fn) {
    if (sceneShown()) return fn();
    const a = S.active, prep = $("#ws-results").hidden;
    if (prep) window.__prep.workspace("results");
    S.active = "view3d"; layout(); applyField();
    try { return fn(); } finally { S.active = a; layout(); if (prep) window.__prep.workspace("prep"); }
  }
  function syncLayers() { $$("#layers input[data-l]").forEach(i => { i.checked = !!vp.layers[i.dataset.l]; }); vp.draw(); }
  $$("#tabs button").forEach(b => b.addEventListener("click", () => tab(b.dataset.t)));
  $("#tabs").addEventListener("keydown", e => {                                // arrow keys, Home, End
    const L = $$("#tabs button"), i = L.indexOf(document.activeElement), n = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: L.length - 1 }[e.key];
    if (i < 0 || n == null) return;
    e.preventDefault(); const b = L[(n + L.length) % L.length]; tab(b.dataset.t); b.focus();
  });
  $$("#viewmode button").forEach(b => b.addEventListener("click", () => setView(b.dataset.v)));
  // M13 camera: standard views, perspective / orthographic, orbit about the selection, reset (both 3-D views agree)
  function camera(c) {
    if (c === "fit") { Object.assign(vp.cam, { zoom: 1, panX: 0, panY: 0 }); vp.recenter(); vp.draw(); if (fe.fem) fe.fit(); }
    else if (c === "reset") { vp.reset(); if (fe.fem) fe.reset(); }
    else if (c === "persp") { const on = !(reprEff() === "fe" && fe.fem ? fe.cam.persp : vp.cam.persp); vp.cam.persp = on; vp.draw(); fe.cam.persp = on; if (fe.fem) fe.setPerspective(on);
                              log("info", on ? "perspective projection (the scale bar is not exact in perspective)" : "orthographic projection"); }
    else if (c === "orbit") { orbit(); }
    else { vp.preset(c); if (fe.fem) fe.preset(c); }
    const pb = $("#cam-persp"); if (pb) { const on = !!(reprEff() === "fe" && fe.fem ? fe.cam.persp : vp.cam.persp); pb.classList.toggle("on", on); pb.setAttribute("aria-pressed", String(on)); }
    if (S.lockCam) S.camState = { fe: fe.fem ? fe.cameraState() : null };
  }
  function selPosition() {
    // world position of the selected entity as displayed (deformed FE nodes; panels: collocation point)
    const e = S.selEnt, g = S.geom; if (!e || !g) return null;
    const onFe = reprEff() === "fe" && fe.fem;
    if (e.kind === "node" && onFe) { const i = fe.fem.idIndex.get(e.id); return i == null ? null : fe.displayedNode(i); }
    if (e.kind === "element" && onFe) {
      const ix = fe.fem.elemIndex.get(e.id); if (!ix) return null;
      const cn = fe.fem.conn[ix[0]][ix[1]], nc = fe.fem.families[ix[0]] === "hex20" ? 8 : 4, p = [0, 0, 0];
      for (let q = 0; q < nc; q++) { const x = fe.displayedNode(cn[q]); p[0] += x[0] / nc; p[1] += x[1] / nc; p[2] += x[2] / nc; }
      return p;
    }
    if (e.kind === "panel") return g.aero.collocation[e.i];
    if (e.kind === "point") return g.interface.xyz[e.i];
    return null;
  }
  function orbit() {
    const p = selPosition();
    if (!p) { log("info", "orbit: select a node, element, DLM panel or interface point first"); return; }
    if (reprEff() === "fe" && fe.fem) fe.orbitAbout(p); else vp.orbitAbout(p);
    log("info", `rotation centre: the selected ${S.selEnt.kind} at (${p.map(v => f(v, 4)).join(", ")}) m`);
  }
  $$("#camera button").forEach(b => b.addEventListener("click", () => camera(b.dataset.c)));
  $$("#view-pop [data-c]").forEach(b => b.addEventListener("click", () => camera(b.dataset.c)));
  $("#v-axes").addEventListener("change", e => { vp.layers.axes = fe.layers.axes = e.target.checked; vp.draw(); fe.draw(); });
  $("#v-ruler").addEventListener("change", e => { fe.layers.ruler = e.target.checked; fe.draw(); if (reprEff() !== "fe") log("info", "scale bar: shown in the full FE mesh view"); });
  $("#v-lockcam").addEventListener("change", e => { S.lockCam = e.target.checked; S.camState = S.lockCam && fe.fem ? { fe: fe.cameraState() } : null;
    log("info", S.lockCam ? "camera locked: opening another run keeps this view" : "camera unlocked: a new run is fitted to the view"); });
  // M13 visibility: opacity, isolate, restore (display state only, S8)
  $("#fe-opacity").addEventListener("input", e => { fe.opacity = +e.target.value; fe.draw(); });
  function isolate() {
    const e = S.selEnt;
    if (!e) { log("info", "isolate: select an FE element or a DLM panel first"); return; }
    if (e.kind === "element" && fe.fem) {
      fe.hiddenElems = new Set(Array.from(fe.fem.elemIndex.keys()).filter(id => id !== e.id)); fe.selFace = null; fe.draw();
      log("info", `isolated element ${e.id} (display only; Restore all / Shift+H shows everything)`); return;
    }
    if (e.kind === "panel" && fe.aero && reprEff() === "fe") {
      fe.hiddenPanels = new Set(Array.from({ length: fe.aero.panels.length }, (_, i) => i).filter(i => i !== e.i)); fe.draw();
      log("info", `isolated DLM panel ${e.i} (display only)`); return;
    }
    log("info", "isolate: available for FE elements and DLM panels in the full FE mesh view");
  }
  function restoreAll() {
    const n = fe.hiddenElems.size + fe.hiddenPanels.size;
    fe.hiddenElems.clear(); fe.hiddenPanels.clear(); fe.opacity = 1; $("#fe-opacity").value = "1";
    FE.clipN = (FE.clipN || 0) + 1;                // a clip still under way is out of date
    for (const k of ["fem", "aero"]) { fe.layers[k] = true; }
    vp.layers.aero = true; vp.layers.structure = true;
    $$("#layers input[data-fl='fem'], #layers input[data-l='aero'], #layers input[data-l='structure']").forEach(i => { i.checked = true; i.dispatchEvent(new Event("change")); });
    if (FE.model && $("#fe-clip-axis").value !== "none") { $("#fe-clip-axis").value = "none"; fe.setFaces(FE.model.faces); }
    else if (FE.model && fe.fem && fe.fem.faces !== FE.model.faces) fe.setFaces(FE.model.faces);       // axis already set to none, not applied
    fe.draw(); vp.draw();
    log("info", `all visibility restored (${n} hidden element(s) / panel(s) shown, clipping off, opacity 1)`);
  }
  $("#vis-isolate").addEventListener("click", isolate);
  $("#vis-restore").addEventListener("click", restoreAll);
  // typed selection (S7)
  function findEntity() {
    const t = $("#find").value, r = INS.resolve(INS.parse(t)), msg = $("#find-msg");
    if (r.error) { msg.textContent = r.error; msg.className = "small warn"; return; }
    msg.textContent = ""; msg.className = "small muted";
    const e = r.ent;
    if (reprEff() === "fe" && fe.fem) {
      if (e.kind === "point" && !fe.layers.ifacePts) { fe.layers.ifacePts = true; const cb = $("#layers input[data-fl='ifacePts']"); if (cb) cb.checked = true; }
      if (e.kind === "element" && fe.hiddenElems.has(e.id)) { msg.textContent = `element ${e.id} is hidden (Restore all shows it)`; }
      feSelect(e);
    } else {
      if (e.kind === "panel" || e.kind === "point") { vp.selection = { kind: e.kind, i: e.i }; vp.draw(); S.selEnt = e; INS.show(e); selectionChanged(); }
    }
  }
  $("#find-go").addEventListener("click", findEntity);
  $("#find").addEventListener("keydown", e => { if (e.key === "Enter") { e.preventDefault(); findEntity(); } });
  $("#sb-render").addEventListener("click", () => window.GUI.ui.togglePop(document.querySelector("[data-pop='view-pop']"), true));
  $("#sel-clear").addEventListener("click", () => { vp.selection = null; vp.draw(); feSelect(null); $("#find-msg").textContent = ""; });
  // pinned views (side-by-side comparison; images + labels, no field arithmetic)
  S.pins = [];
  function pinView() {
    const cv = reprEff() === "fe" ? fe : vp, PO = window.GUI.post, L = PO && PO.state.last, p = S.catalog.projects.find(x => x.id === S.runId);
    const spec = L && (reprEff() === "fe" ? fe.paint : vp.paint) && L.spec;
    const lab = $("#viewlabel").textContent.trim(), A = PO && PO.state.avail;
    S.pins.push({ img: withScene(() => cv.snapshot().toDataURL("image/png")), run: S.runId, model: p && p.model, sweep: S.sweepId, mach: S.res && S.res.flight_condition.mach, content: lab,
                  field: spec ? `${spec.title}; ${spec.rep}; [${spec.units}]; range ${+spec.r.lo.toPrecision(4)} .. ${+spec.r.hi.toPrecision(4)} (${spec.r.mode})` : "no physical field (geometry colours)",
                  theta: Math.round(S.theta * 180 / Math.PI), scale: S.scale, route: A && A.basis_route ? A.basis_route : (p && p.family === "agard" ? "R: original verified route" : "-"),
                  cls: S.res ? S.res.classification.label : "-", t: new Date().toTimeString().slice(0, 8) });
    if (S.pins.length > 6) S.pins.shift();
    renderPins(); log("info", `view pinned (${S.pins.length} pinned; Compare tab)`);
  }
  function renderPins() {
    const box = $("#pins"); if (!box) return;
    box.innerHTML = S.pins.length ? S.pins.map((q, i) => `<figure class="pin"><img src="${q.img}" alt="pinned 3-D view ${i + 1}"><figcaption class="small">` +
      `<b>${esc(q.model ? "AGARD " + q.model : q.run)} ${q.mach != null ? "M " + q.mach : ""}</b> &middot; ${esc(q.content)}<br>${esc(q.field)}<br>&theta; = ${q.theta}&deg;, Scale ${q.scale} (display only) &middot; ${esc(q.route)}<br>` +
      `<span class="muted">${esc(q.cls)} &middot; pinned ${q.t}</span> <button class="btn small" data-unpin="${i}" title="Remove this pin">&times;</button></figcaption></figure>`).join("") : `<div class="muted small">no pinned views</div>`;
    $$("#pins [data-unpin]").forEach(b => b.addEventListener("click", () => { S.pins.splice(+b.dataset.unpin, 1); renderPins(); }));
  }
  $("#pin-view").addEventListener("click", pinView);
  $("#pins-clear").addEventListener("click", () => { S.pins = []; renderPins(); });
  $("#anim-speed").addEventListener("change", e => { S.speed = +e.target.value || 0.6; });
  $$("#layers input[data-l]").forEach(i => i.addEventListener("change", () => {
    vp.layers[i.dataset.l] = i.checked; vp.draw();
    if (["aero", "loads", "colloc"].includes(i.dataset.l)) { fe.layers[i.dataset.l] = i.checked; fe.draw(); }
  }));
  $$("#layers input[data-fl]").forEach(i => i.addEventListener("change", () => { fe.layers[i.dataset.fl] = i.checked; fe.draw(); }));
  $("#colorw").addEventListener("change", applyField);
  $("#repr-sel").addEventListener("change", e => { S.repr = e.target.value; S.reprDeferred = false; FE.dispKey = null; updateRepr(); applyField(); });
  const segR = (id, fn) => $$(`#${id} button`).forEach(b => b.addEventListener("click", () => { $$(`#${id} button`).forEach(x => x.classList.toggle("on", x === b)); fn(b.dataset.v); }));
  segR("fe-style", v => { fe.style = v; fe.draw(); });
  segR("fe-pick", v => {
    fe.tool = v;
    if (v === "point" && !fe.layers.ifacePts) { fe.layers.ifacePts = true; const cb = $("#layers input[data-fl='ifacePts']"); if (cb) cb.checked = true; fe.draw(); }
  });
  fe.onFaces = () => { if (window.GUI.post) window.GUI.post.refresh(); };      // M14: face values of the new face set, before it is drawn
  $("#fe-clip-apply").addEventListener("click", async () => {
    if (!FE.model) return;
    const ax = $("#fe-clip-axis").value, n = FE.clipN = (FE.clipN || 0) + 1, model = FE.model;
    if (ax === "none") { fe.setFaces(FE.model.faces); log("info", "clipping off"); return; }
    try {
      const r = await api("/api/fem/clip", { method: "POST", body: JSON.stringify({ source: FE.info.source, axis: ax, op: $("#fe-clip-op").value, value: Number($("#fe-clip-val").value) }) });
      if (n !== FE.clipN || model !== FE.model) return;        // M14: a later clip, Restore all or another model came first
      fe.setFaces(r.faces, r.elements_removed);
      log("info", `clip ${ax} ${r.op === "le" ? "<=" : ">="} ${r.value} m (element corner centroids): ${r.elements_kept} elements kept, ${r.faces.ring.length} faces${FE.model.summary.families.hex20 ? " (exposed faces of the kept solid elements: section view)" : ""}`);
      (r.diagnostics || []).forEach(d => log("error", `${d.code}: ${d.message}`));
    } catch (e) { log("error", "clip: " + e.message); }
  });
  $("#mode-sel").addEventListener("change", e => {
    if (!S.geom || e.target.value === "") return;
    S.modeIdx = +e.target.value;
    if (S.view !== "smode") setView("smode"); else applyField();   // a chosen structural mode is shown, in every view
    log("info", `structural mode ${S.geom.modes.mode_id[S.modeIdx]} (${f(S.geom.modes.freq_hz[S.modeIdx], 5)} Hz, in vacuo, Mach-independent)`);
  });
  $("#scale").addEventListener("input", e => { S.scale = +e.target.value; applyField(); });
  $("#phase").addEventListener("input", e => { S.theta = +e.target.value * Math.PI / 180; $("#phase-val").textContent = e.target.value + "°"; applyField(); });
  $("#play").addEventListener("click", () => { S.playing = !S.playing; $("#play").innerHTML = icon(S.playing ? "pause" : "play"); $("#play").classList.toggle("on", S.playing); animate(); });
  $("#sweep-sel").addEventListener("change", e => selectSweep(e.target.value).then(renderTree));
  $("#overlay-sel").addEventListener("change", async e => {
    S.overlay = e.target.value || null; S.overlayRes = null;
    const seq = ++S.overlaySeq, want = S.overlay;
    renderResults();
    if (want) {
      const [r, s] = want.split("|");
      try { const o = await get(`/api/results/${r}/${s}`); if (seq === S.overlaySeq && S.overlay === want) S.overlayRes = o; }
      catch (err) { log("error", err.message); }
    }
    if (seq === S.overlaySeq) renderResults();
  });
  $("#grange").addEventListener("change", e => { S.gRange = e.target.value; renderResults(); });
  $("#damp-sel").value = S.damp;
  $("#damp-sel").addEventListener("change", e => {
    S.damp = e.target.value === "zeta" ? "zeta" : "g";
    window.GUI.settings.set("aw.damp", S.damp);
    log("info", S.damp === "zeta" ? "damping shown as damping ratio zeta = -Re p / |p| (zeta > 0 stable); display only, stored g unchanged"
                                  : "damping shown as stored g = 2 Re p / Im p (g > 0 unstable)");
    renderResults();
  });
  $("#gaf-i").addEventListener("change", renderGaf); $("#gaf-j").addEventListener("change", renderGaf);
  $("#btn-status").addEventListener("click", showStatus);
  $("#modal-close").addEventListener("click", () => { $("#modal").hidden = true; });
  $("#modal").addEventListener("click", e => { if (e.target.id === "modal") $("#modal").hidden = true; });
  $("#btn-theme").addEventListener("click", () => { const d = document.documentElement; d.dataset.theme = d.dataset.theme === "dark" ? "light" : "dark"; applyField(); vp.draw(); fe.draw(); if (S.catalog) renderPane(S.pane); });
  $("#console-clear").addEventListener("click", () => { $("#console").innerHTML = ""; });
  // M14.1: the visible pane is drawn again when ITS size changed (window, split, explorer, inspector, messages); hidden panes when they are shown
  window.addEventListener("resize", layout);
  new ResizeObserver(() => {
    const b = $("#ws-results .tabbody"), k = `${b.clientWidth}x${b.clientHeight}`;
    if (!b.clientWidth || k === S.paneSize) return;
    S.paneSize = k; clearTimeout(S.paneTimer); S.paneTimer = setTimeout(() => { if (paneShown() && !["run", "prov", "coupling", "fields"].includes(S.pane)) renderPane(S.pane); }, 120);
  }).observe($("#ws-results .tabbody"));
  async function reloadCatalog() {               // M10.2: after a GUI-project run was registered
    [...cache.keys()].forEach(k => { if (k.startsWith("/api/catalog")) cache.delete(k); });
    S.catalog = await get("/api/catalog"); renderTree();
    return S.catalog;
  }
  Object.assign(window.GUI.ui.actions.results, {
    fit: () => camera("fit"), iso: () => camera("iso"), top: () => camera("top"), front: () => camera("front"), side: () => camera("side"),
    back: () => camera("back"), right: () => camera("right"), bottom: () => camera("bottom"), persp: () => camera("persp"), orbit: () => camera("orbit"),
    reset: () => camera("reset"), isolate: () => isolate(),
    play: () => $("#play").click(),
    clear: () => { vp.selection = null; vp.draw(); feSelect(null); },
    hide: () => { if (!fe.selElems.size || reprEff() !== "fe") { log("info", "H: select FE elements first (element pick tool, full FE mesh)"); return; }
                  fe.selElems.forEach(id => fe.hiddenElems.add(id)); log("info", `hidden: ${fe.selElems.size} element(s) (display only; Shift+H shows all)`); feSelect(null); },
    unhide: () => { const n = fe.hiddenElems.size + fe.hiddenPanels.size; fe.hiddenElems.clear(); fe.hiddenPanels.clear(); fe.draw(); if (n) log("info", `${n} hidden element(s) / panel(s) shown again`); },
    save: () => log("info", "Ctrl+S: Results has nothing to save (projects are saved in the FEM & Preprocessor workspace)"),
    mesh: () => { if (reprEff() !== "fe") { log("info", "M: the full FE mesh is not shown for this run / view"); return; } $("#layers input[data-fl='fem']").click(); },
  });
  window.__gui = { S, setView, selectProject, selectSweep, currentEigen, tab, vp, fe, FE, reprEff, showStatus, reloadCatalog, applyField,
                   getPost, feSelect, camera, isolate, restoreAll, pinView, selPosition, effScale, layout, setSplit, inspector, withScene, sceneShown, animate, plotH, paneShown, log, selectPoint, renderModelProps, showExample, api };     // for screenshots / tests
  if (window.GUI.post) window.GUI.post.init(window.__gui);
  INS.init(window.__gui); window.GUI.explorer.init(window.__gui);
  boot();
})();
