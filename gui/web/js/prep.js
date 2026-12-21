/* M10.1 FEM & preprocessor workspace controller.
 * The page edits a RECIPE (aerocase-gui-project/1) and displays what the server returns. Every artefact (interface
 * field, geometry, DLM mesh, coupling, case, run) is generated and checked by the existing M9.2-M9.5 tools on the
 * server; the page computes only display transforms: p_aero = R_z p_struct + t (the explicit struct->aero transform of
 * the recipe) and x + s cos(theta) T for the modal display. Node and element identity is always the deck id. */
(function () {
  "use strict";
  const $ = (s) => document.querySelector(s), $$ = (s) => Array.from(document.querySelectorAll(s));
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const f = (v, d = 5) => (v == null || !isFinite(v) ? "-" : (+v).toPrecision(d));
  const badge = (lvl, icon, text, title) => `<span class="badge ${lvl}" ${title ? `title="${esc(title)}"` : ""}><span class="ic">${icon}</span>${esc(text)}</span>`;
  const OK = "&#10003;";

  const S = { sources: null, src: null, fem: null, recipe: null, build: null, modeId: null, mode: null, scale: 1, theta: 0,
              playing: false, sel: { nodes: new Set(), elems: new Set(), panel: null }, nodeInfo: null, elemInfo: null,
              lastSave: null, suggestedFrame: null, busy: false, savedPath: null, iface: null,
              base: null, saving: null, error: "", closing: false };       // M14.2: base = content last loaded or saved
  const sc = new window.GUI.Scene($("#pview"));
  window.GUI.render.attach(sc, window.GUI.glScene.SceneGL);                       // M14

  // ------------------------------------------------------------------------------------------ API + console
  async function api(path, body) {
    const o = { headers: {} };
    if (body !== undefined) { o.method = "POST"; o.headers["X-AGARD-GUI"] = "1"; o.headers["Content-Type"] = "application/json"; o.body = JSON.stringify(body); }
    let r;
    try { r = await fetch(path, o); }
    catch (e) { const err = new Error(`${o.method || "GET"} ${path}: server not reachable (${e.message}); is the GUI server running?`); err.code = "NETWORK"; err.status = 0; throw err; }
    let d; try { d = await r.json(); } catch (e) { d = { error: "BAD_RESPONSE", message: `non-JSON answer (${e.message})` }; }
    if (!r.ok) { const err = new Error(`HTTP ${r.status} ${o.method || "GET"} ${path}: ${d.message || r.statusText}`); err.code = d.error; err.status = r.status; err.detail = d.message; throw err; }
    return d;
  }
  function log(level, msg) {
    const c = $("#pconsole"), ln = document.createElement("div"), t = new Date().toTimeString().slice(0, 8);
    ln.className = "ln " + level;
    ln.innerHTML = `<span class="t">${t}</span><span class="lv">${level.toUpperCase().padEnd(5)}</span> ${esc(msg)}`;
    c.appendChild(ln); c.scrollTop = c.scrollHeight;
  }
  // M17 (OI-88): a refused action is named AT the busy indicator (visible, announced by role=status), not only in the console
  function refuse(label) {
    const msg = `"${label}" not started: "${S.busyLabel}" is still running - try again when it ends`;
    log("warn", `busy: ${msg}`);
    const el = $("#p-busy"); el.textContent = `${S.busyLabel} ... | ${msg}`; el.classList.add("refused");
    clearTimeout(S.refuseTimer);
    S.refuseTimer = setTimeout(() => { el.classList.remove("refused"); if (S.busy) el.textContent = S.busyLabel + " ..."; }, 5000);
    return { refused: true, running: S.busyLabel, requested: label };
  }
  async function busy(label, fn) {
    if (S.busy) { refuse(label); return; }
    S.busy = true; S.busyLabel = label; $("#p-busy").textContent = label + " ..."; $("#p-busy").classList.remove("refused"); document.body.classList.add("busy");
    const t0 = performance.now(); S.error = "";
    try { return await fn(); }
    catch (e) { S.error = (e.detail || e.message).replace(/^[A-Z_]+: /, ""); log("error", `${label}: ${e.code ? e.code + " - " : ""}${e.message}`); }
    finally { S.busy = false; S.busyLabel = ""; clearTimeout(S.refuseTimer); $("#p-busy").textContent = ""; $("#p-busy").classList.remove("refused"); document.body.classList.remove("busy"); log("info", `${label}: ${((performance.now() - t0) / 1000).toFixed(2)} s`); }
  }

  // ------------------------------------------------------------------------------------------ frames (display only)
  function rz() {
    const fr = (S.recipe && S.recipe.frames.struct_in_aero) || { origin_m: [0, 0, 0], angle_z_deg: 0 };
    const a = (+fr.angle_z_deg || 0) * Math.PI / 180, c = a ? Math.cos(a) : 1, s = a ? Math.sin(a) : 0;
    return { R: [[c, -s, 0], [s, c, 0], [0, 0, 1]], t: fr.origin_m.map(Number) };
  }
  const mul = (R, p) => [R[0][0] * p[0] + R[0][1] * p[1] + R[0][2] * p[2], R[1][0] * p[0] + R[1][1] * p[1] + R[1][2] * p[2], R[2][0] * p[0] + R[2][1] * p[1] + R[2][2] * p[2]];
  const toAero = (p) => { const T = rz(), q = mul(T.R, p); return [q[0] + T.t[0], q[1] + T.t[1], q[2] + T.t[2]]; };
  function deckToStruct(p) {                       // p_struct = o + R (L p_deck) (import transform of the model)
    const tr = S.fem.transform, q = mul(tr.rotation, p.map(v => v * tr.length_factor));
    return [q[0] + tr.origin_m[0], q[1] + tr.origin_m[1], q[2] + tr.origin_m[2]];
  }
  const nodeXyz = (id) => { const i = sc.fem && sc.fem.idIndex.get(id); return i == null ? null : S.fem.nodes.xyz[i]; };

  // ------------------------------------------------------------------------------------------ boot + sources
  let booted = null;
  function boot() { if (!booted) booted = boot1(); return booted; }
  // contextual help: terminology, units and allowed values from the backend and docs (no numerical defaults changed)
  const HELP = {
    bref: "Reference semichord b_ref [m] used in the reduced frequency k = omega b_ref / V (positive). AGARD 445.6: b_ref = 0.279349 m = TN D-1616 b_s (register G29), not half the FE root chord (0.278892 m).",
    cls: "Evidence class of the flight-state values (CLAUDE.md section 2): EXP measured, REF published definition, CAL calculated or calibrated, DIG digitised from a graph, DER derived, ASM explicit assumption. Any class other than ASM needs its source.",
    aug: "IPS-R virtual points (docs/coupling_generic.md): offset = delta x spacing, as a fraction of the local chord c(y) for LE / TE points and of the surface span for tip / root points. The configuration of the AGARD reference is delta = 0.25, spacing = 0.1 (offset 0.025). Used only with IPS-R.",
    noff: "Optional tolerance [m] for interface points off the aerodynamic plane. Empty: an offset above 1e-9 x model size is rejected (INTERFACE_NOT_COPLANAR). A value accepts a projection along z up to that distance; it is recorded and warned.",
    iface: "Structural points that carry the modal data to the spline: picked deck nodes, a deck node set, or the nodes on a plane (struct frame). At least 3; ids are deck node ids.",
    slopesurf: "Faces for the surface slopes dw/dx, dw/dy (mesh_surface_gradient). Shell: the element faces. Solid: an explicit face set is required, e.g. the mid-plane z = const through the interface nodes, or a deck node set (SLOPE_SURFACE_REQUIRED).",
    refmode: "How an LE / TE pick becomes a reference point. Shell: the node itself (it lies on the mid-surface). Solid: the through-thickness column of the node along the column normal (struct frame), reduced to its centroid; a single solid node lies on the skin, not on the mean surface (SOLID_SURFACE_NODE).",
    cache: "Reuse the verified AGARD Q_ss caches. They fit only the 32 x 64 R-planform mesh; the operator-equivalence gates decide and reject any mismatch (AERO_MATRIX_INCOMPATIBLE). Never a silent fallback.",
    ack: "States that the DLM geometry of this project is not verified (capability level 5 'available_unverified'), as the gate DLM_GEOMETRY_UNVERIFIED requires. It does NOT authorise any computation and does not validate results.",
    g: "Uniform hysteretic structural damping g [-] (0 = none). A non-zero g is not exercised in a verified 3-D chain and needs its own acknowledgement.",
    budget: "Wall-clock limit [s] of the run process (30-1800). It is also the authorised DLM budget: the run is refused if the cost estimate exceeds it. A timeout terminates the whole process tree; the run is then inconclusive (OI-59 containment, not a correction).",
  };
  function applyHelp() {
    $$("#ws-prep [data-help]").forEach(el => {
      const txt = HELP[el.dataset.help]; if (!txt || el.querySelector(":scope > .help")) return;
      el.title = txt;
      const h = document.createElement("span"); h.className = "help"; h.textContent = "?"; h.title = txt; h.setAttribute("aria-label", txt);
      el.appendChild(h);
    });
  }
  function bindResize() {
    const main = $("#ws-prep"), hd = $("#p-side-resize");
    const w0 = +window.GUI.settings.get("agard-gui-prep-side") || 0;
    if (w0) main.style.setProperty("--prep-side", w0 + "px");
    hd.addEventListener("pointerdown", e => {
      try { hd.setPointerCapture(e.pointerId); } catch (_) { /* window listeners below work without capture */ }
      hd.classList.add("drag");
      const x0 = e.clientX, start = $("#ws-prep .sidebar").getBoundingClientRect().width;
      const move = ev => { const w = Math.max(260, Math.min(720, start + ev.clientX - x0)); main.style.setProperty("--prep-side", w + "px"); sc.draw(); };
      const up = () => { hd.classList.remove("drag"); window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up);
                         window.GUI.settings.set("agard-gui-prep-side", String(Math.round($("#ws-prep .sidebar").getBoundingClientRect().width))); };
      window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
    });
  }
  async function boot1() {
    bindForm(); applyHelp(); bindResize();
    try { S.sources = await api("/api/fem/sources"); } catch (e) { log("error", "sources: " + e.message); return; }
    fillSources();
    log("info", `${S.sources.specs.length} import specifications, ${S.sources.decks.length} decks, ${S.sources.projects.length} saved GUI projects`);
  }
  function fillSources() {
    const sp = S.sources.specs.map(s => `<option value="spec:${esc(s.path)}" ${s.deck_available ? "" : "disabled"}>${esc(s.model || s.id)} - ${esc(s.path)}${s.modes_available ? "" : " (no .frd: mesh only)"}${s.deck_available ? "" : " (deck missing)"}</option>`).join("");
    const dk = S.sources.decks.map(d => `<option value="deck:${esc(d)}">${esc(d)}</option>`).join("");
    $("#p-src").innerHTML = `<optgroup label="Import specifications (mesh + modes)">${sp}</optgroup><optgroup label="deck only (mesh, no modes)">${dk}</optgroup>`;
    $("#p-imp-inp").innerHTML = S.sources.decks.map(d => `<option>${esc(d)}</option>`).join("");
    $("#p-open-list").innerHTML = S.sources.projects.length ? S.sources.projects.map(p => `<option value="${esc(p.path)}">${esc(p.id)} - ${esc(p.title || "")}</option>`).join("") : `<option value="">(no saved GUI project)</option>`;
  }
  function sourceFromSelect() {
    const v = $("#p-src").value;
    if (v.startsWith("spec:")) return { spec: v.slice(5) };
    return { inp: v.slice(5), length_unit: $("#p-deck-unit").value };
  }

  async function loadSource(src, recipe) {
    const pick = (s) => { $("#p-src").value = s.spec ? "spec:" + s.spec : "deck:" + s.inp; };
    if (!await resolve("starting a project on this model")) { if (S.src) pick(S.src); return false; }
    const still = unchanged();
    return busy("load structural model", async () => {                 // M14.2: everything is fetched before anything is replaced
      const m = await api("/api/fem/model", { source: src }), rec = recipe || await api("/api/prep/new", { source: src, id: defaultId(m), title: "" });
      still();
      replaceProject(() => {
      pick(src);
      S.src = src; S.fem = m; S.build = null; S.mode = null; S.modeId = null; S.iface = null;
      S.sel = { nodes: new Set(), elems: new Set(), panel: null };
      if (!recipe) S.savedPath = null;              // a new recipe is not the saved project (stale-state guard)
      S.exec = null; renderExec();
      S.recipe = rec;
      setFemScene(); sc.setAero(null); sc.setCoupling(null); sc.setAeroW(null); sc.setIfacePreview(null);
      $("#p-clip-axis").value = "none";
      fillRecipe(); renderModel(); renderModes(); refreshRefs(); syncSel(); renderSelection(); renderBuild(); updateModeTag();
      sc.preset("iso");
      });
      m.diagnostics.forEach(d => log(d.level === "error" ? "error" : d.level === "info" ? "info" : "warn", `${d.code}: ${d.message}`));
      log("ok", `${m.key}: ${m.summary.nodes} nodes, ${m.summary.faces_drawn} faces, ${m.summary.edges_drawn} quadratic edges (${m.summary.representation})`);
      return true;
    });
  }
  function defaultId(m) {
    const b = (m.source.dataset_id || (m.source.inp || "model").split("/").pop().replace(/\.inp$/, "")).toLowerCase().replace(/[^a-z0-9_-]/g, "_");
    return (b.length < 3 ? b + "_prj" : b) + "_gui";
  }
  function setFemScene() {
    const m = S.fem;
    sc.setFem({ ids: m.nodes.id, xyz: m.nodes.xyz.map(toAero), kind: m.nodes.kind, constrained: m.nodes.constrained, faces: m.faces,
                edges: m.edges, families: m.families, elements: m.elements, label_limit: m.label_limit });
    if (S.mode) sc.setDisp(S.mode.translation.map(v => mul(rz().R, v)));
    applyAeroW();
  }

  // ------------------------------------------------------------------------------------------ recipe <-> form
  function getPath(o, p) { return p.split(".").reduce((a, k) => (a == null ? a : a[k]), o); }
  function setPath(o, p, v) { const ks = p.split("."); let a = o; ks.slice(0, -1).forEach(k => { if (a[k] == null) a[k] = {}; a = a[k]; }); a[ks[ks.length - 1]] = v; }
  function readInput(el) {
    const t = el.dataset.t || "str";
    if (t === "bool") return el.checked;
    const v = el.value.trim();
    if (t === "num") return v === "" ? null : Number(v);
    if (t === "int") return v === "" ? null : parseInt(v, 10);
    if (t === "nums") return v === "" ? [] : v.split(/[,\s]+/).filter(Boolean).map(Number);
    if (t === "ints") return v === "" ? null : v.split(/[,\s]+/).filter(Boolean).map(x => parseInt(x, 10));
    if (t === "vec3") { const a = v.split(/[,\s]+/).filter(Boolean).map(Number); return a; }
    return v;
  }
  function writeInput(el, v) {
    const t = el.dataset.t || "str";
    if (t === "bool") el.checked = !!v;
    else if (Array.isArray(v)) el.value = v.join(", ");
    else el.value = v == null ? "" : v;
  }
  function bindForm() {
    $$("#ws-prep [data-k]").forEach(el => el.addEventListener("change", () => {
      if (!S.recipe) return;
      setPath(S.recipe, el.dataset.k, readInput(el));
      if (el.dataset.k.startsWith("frames.")) {                  // M14: another position of the same model: clipping and hidden elements stay
        const F = sc.fem, hid = sc.hiddenElems, face = sc.selFace; setFemScene();
        if (F) { sc.hiddenElems = hid; if (F.clipped) sc.setFaces(F.faces, Array.from(F.clipped)); sc.selFace = face; }
        refreshRefs(); sc.draw(); renderSelection();
      }
      markDirty();
    }));
  }
  function fillRecipe() {
    $$("#ws-prep [data-k]").forEach(el => writeInput(el, getPath(S.recipe, el.dataset.k)));
    const sel = S.recipe.interface.selection;
    $("#p-if-kind").value = !sel ? "none" : Object.keys(sel)[0];
    if (sel && sel.node_set) $("#p-if-nset").value = sel.node_set;
    if (sel && sel.plane) { $("#p-if-pz").value = sel.plane.point.value.join(", "); $("#p-if-pn").value = sel.plane.normal.join(", "); }
    const ss = S.recipe.interface.slope_surface;
    $("#p-ss-kind").value = !ss ? "none" : Object.keys(ss)[0];
    $("#p-if-nset").innerHTML = $("#p-ss-nset").innerHTML = Object.entries(S.fem.nsets).map(([k, n]) => `<option value="${esc(k)}">${esc(k)} (${n})</option>`).join("") || "<option value=''>(deck has no node sets)</option>";
    if (sel && sel.node_set) $("#p-if-nset").value = sel.node_set;
    if (ss && ss.node_set) $("#p-ss-nset").value = ss.node_set;
    if (ss && ss.plane) $("#p-ss-pz").value = ss.plane.point.value.join(", ");
    const an = S.recipe.analysis;
    $("#p-an-on").checked = !!an;
    renderStations(); renderAnalysis(); renderInterfaceInfo();
    S.base = stable(S.recipe); renderProjectHead();               // what is shown now is the loaded state
  }
  // M14.2: "unsaved" is a comparison with the content last loaded or saved, not a flag (docs/gui/M14_2_CLOSE_PROTECTION.md)
  const stable = (v) => JSON.stringify(v, (k, x) => (x && typeof x === "object" && !Array.isArray(x) ? Object.fromEntries(Object.keys(x).sort().map(q => [q, x[q]])) : x));
  function unchanged() {                           // loading takes seconds: an edit made meanwhile in the present project is not thrown away
    const cur = S.recipe, was = stable(cur);
    return () => { commitField(); if (S.recipe !== cur || stable(cur) !== was) throw new Error("the project was changed while the other one was being loaded: nothing was replaced"); };
  }
  /** Puts another project on the page. If anything fails on the way, the present one comes back with its unsaved changes. */
  function replaceProject(fn) {
    const keep = Object.assign({}, S);
    try { fn(); }
    catch (e) {
      Object.assign(S, keep);
      try {
        if (S.src) $("#p-src").value = S.src.spec ? "spec:" + S.src.spec : "deck:" + S.src.inp;
        if (S.recipe) { setFemScene(); fillRecipe(); renderModel(); renderModes(); refreshRefs(); syncSel(); renderSelection(); if (S.build) sceneFromBuild(S.build); renderBuild(); renderExec(); updateModeTag(); }
      } catch (e2) { log("error", `the display of the present project is incomplete: ${e2.message}`); }
      S.base = keep.base; renderProjectHead();
      throw e;
    }
  }
  const dirty = () => !!S.recipe && stable(S.recipe) !== S.base;
  function markDirty() {
    const d = dirty();
    $("#p-dirty").textContent = d ? "changes not saved" : ""; window.GUI.shell.refresh();
    if (d && S.exec) { S.exec = null; renderExec(); log("warn", "execution plan discarded: the project was modified (save it and show the plan again)"); }
  }

  // ------------------------------------------------------------------------------------------ selection
  sc.onPick = (kind, ids, op) => {
    const set = kind === "elements" ? S.sel.elems : S.sel.nodes;
    if (kind === "none") { if (op === "replace") { S.sel.nodes.clear(); S.sel.elems.clear(); S.sel.panel = null; } }
    else if (kind === "panel") { S.sel.panel = ids[0]; }
    else {
      if (op === "replace") { S.sel.nodes.clear(); S.sel.elems.clear(); S.sel.panel = null; }
      for (const id of ids) { if (op === "remove") set.delete(id); else set.add(id); }
    }
    syncSel(); renderSelection();
    if (kind === "nodes" && ids.length) tab("sel");
  };
  function syncSel() { sc.selNodes = S.sel.nodes; sc.selElems = S.sel.elems; sc.draw(); $("#p-selcount").textContent = `${S.sel.nodes.size} nodes, ${S.sel.elems.size} elements selected`; }
  function selectNodes(ids, op) { sc.onPick("nodes", ids, op || "replace"); }
  function selectElems(ids, op) { sc.onPick("elements", ids, op || "replace"); }

  async function renderSelection() {
    const box = $("#p-selection"), tok = S.selTok = (S.selTok || 0) + 1;      // M14: a late answer never replaces a newer selection
    if (!S.fem) { box.innerHTML = `<p class="muted">No model loaded.</p>`; return; }
    const roles = roleMap();
    let h = `<div class="muted small">Dataset <b>${esc(S.fem.source.dataset_id || S.fem.source.inp)}</b> · ids are deck node / element ids · coordinates [m]: struct = canonical structural frame of the import, aero = struct transformed by R<sub>z</sub>(${esc(S.recipe.frames.struct_in_aero.angle_z_deg)}°) + t</div>`;
    if (S.sel.panel != null && S.build && S.build.stages.geometry && S.build.stages.geometry.mesh) {
      const M = S.build.stages.geometry.mesh, i = S.sel.panel, p = M.collocation[i], l = M.load_points[i];
      h += `<h3>DLM panel ${i}${M.panel_key ? " (" + esc(M.panel_key[i]) + ")" : ""}</h3><table><tr><th></th><th class="n">x</th><th class="n">y</th><th class="n">z</th></tr>
        <tr><td>3/4-chord collocation (aero)</td>${p.map(v => `<td class="n">${f(v)}</td>`).join("")}</tr><tr><td>1/4-chord load point (aero)</td>${l.map(v => `<td class="n">${f(v)}</td>`).join("")}</tr>
        <tr><td>normal</td>${M.normals[i].map(v => `<td class="n">${f(v, 4)}</td>`).join("")}</tr></table>`;
    }
    const ids = Array.from(S.sel.nodes);
    if (ids.length) {
      h += `<h3>${ids.length} selected node${ids.length > 1 ? "s" : ""}${ids.length > 200 ? " (first 200 listed)" : ""}</h3>
        <div class="row"><button class="btn small" id="p-sel-copy">Copy ids</button><button class="btn small" id="p-sel-iface">Use as interface points</button></div>
        <table><tr><th>id</th><th>kind</th><th class="n">x<sub>s</sub></th><th class="n">y<sub>s</sub></th><th class="n">z<sub>s</sub></th><th class="n">x<sub>a</sub></th><th class="n">y<sub>a</sub></th><th class="n">z<sub>a</sub></th><th>role</th></tr>`;
      for (const id of ids.slice(0, 200)) {
        const i = sc.fem.idIndex.get(id), p = S.fem.nodes.xyz[i], a = toAero(p);
        const kind = ["corner", "midside", "corner+midside", "unused"][S.fem.nodes.kind[i]];
        h += `<tr><td class="mono">${id}</td><td>${kind}${S.fem.nodes.constrained[i] ? ", <b>constrained</b>" : ""}</td>${p.map(v => `<td class="n">${f(v)}</td>`).join("")}${a.map(v => `<td class="n">${f(v)}</td>`).join("")}<td>${esc((roles.get(id) || []).join(", "))}</td></tr>`;
      }
      h += `</table>`;
      if (ids.length === 1) {
        try {
          const d = await api("/api/fem/node", { source: S.src, id: ids[0] });
          h += `<div class="card"><b>Node ${d.id}</b> (${esc(d.kind)})<br>deck coordinates: ${d.native.map(v => f(v)).join(", ")} ${esc(d.native_unit || "")}<br>
            elements: ${d.elements.map(e => `<a href="#" data-el="${e.id}">${e.id}</a> (${esc(e.family)}, local node ${e.position + 1})`).join(", ") || "-"}<br>
            node sets: ${esc(d.node_sets.join(", ") || "-")}<br><span class="muted">${esc(d.frame)}</span></div>`;
        } catch (e) { h += `<p class="muted">${esc(e.message)}</p>`; }
      }
    }
    const els = Array.from(S.sel.elems);
    for (const id of els.slice(0, 5)) {
      try {
        const d = await api("/api/fem/element", { source: S.src, id });
        h += `<div class="card"><b>Element ${d.id}</b> - ${esc(d.description)} (${esc(d.family)})<br>corner nodes: <span class="mono">${d.corner_nodes.join(" ")}</span><br>
          midside nodes: <span class="mono">${d.midside_nodes.join(" ")}</span><br>element sets: ${esc(d.elsets.join(", ") || "-")}
          <div class="row"><button class="btn small" data-elnodes="${d.id}">Select its nodes</button></div></div>`;
      } catch (e) { h += `<p class="muted">${esc(e.message)}</p>`; }
    }
    if (els.length > 5) h += `<p class="muted">${els.length - 5} more elements selected (details for the first 5).</p>`;
    if (!ids.length && !els.length && S.sel.panel == null) h += `<p class="muted">Click a node (tool: node) or an element (tool: element); drag a box (tool: box). Shift = extend, Ctrl = remove.</p>`;
    if (tok !== S.selTok) return;
    box.innerHTML = h;
    const cp = $("#p-sel-copy"); if (cp) cp.onclick = () => { navigator.clipboard && navigator.clipboard.writeText(ids.join(", ")); log("info", `${ids.length} node ids copied`); };
    const ui = $("#p-sel-iface"); if (ui) ui.onclick = () => useSelectionAsInterface();
    $$("#p-selection [data-el]").forEach(a => a.onclick = (e) => { e.preventDefault(); selectElems([+a.dataset.el], "replace"); });
    $$("#p-selection [data-elnodes]").forEach(b => b.onclick = async () => { const d = await api("/api/fem/element", { source: S.src, id: +b.dataset.elnodes }); if (tok === S.selTok) selectNodes(d.nodes, "extend"); });
  }
  function roleMap() {
    const m = new Map(), add = (id, r) => { if (!m.has(id)) m.set(id, []); m.get(id).push(r); };
    if (S.iface) S.iface.forEach(id => add(id, "interface"));
    for (const s of (S.recipe ? S.recipe.aerodynamics.stations : [])) for (const e of ["le", "te"]) {
      const r = s[e]; if (!r) continue;
      if (r.node != null) add(r.node, `${s.id} ${e.toUpperCase()}`);
      if (r.node_group) r.node_group.forEach(n => add(n, `${s.id} ${e.toUpperCase()} column`));
    }
    return m;
  }

  // ------------------------------------------------------------------------------------------ model / modes
  function renderModel() {
    const m = S.fem, s = m.summary;
    const fam = Object.entries(s.families).map(([k, v]) => `${v.elements} ${esc(v.types.join("/"))} (${esc(v.description)})`).join("; ");
    const uns = Object.entries(s.unsupported).map(([k, v]) => `${v.count} ${esc(v.types.join("/"))} NOT displayed`).join("; ");
    $("#p-model").innerHTML = `<table>
      <tr><td>source</td><td class="mono">${esc(m.source.spec || m.source.inp)}</td></tr>
      <tr><td>representation</td><td>${esc(s.representation)}</td></tr>
      <tr><td>elements</td><td>${fam || "-"}</td></tr>
      ${uns ? `<tr><td>unsupported</td><td class="warn">${uns}</td></tr>` : ""}
      <tr><td>nodes</td><td>${s.nodes} (${s.corner_nodes} corner, ${s.midside_nodes} midside${s.unused_nodes ? ", " + s.unused_nodes + " unused" : ""})</td></tr>
      <tr><td>drawn</td><td>${s.faces_drawn} ${"hex20" in s.families ? "external " : ""}faces, ${s.edges_drawn} quadratic edges</td></tr>
      <tr><td>constrained</td><td>${s.constrained_nodes} nodes (*BOUNDARY, translations)</td></tr>
      <tr><td>modes</td><td>${s.modes == null ? "none" : s.modes} - ${esc(m.modes_note)}</td></tr>
      <tr><td>import transform</td><td class="mono small">${esc(m.transform.rule)}; L = ${m.transform.length_factor}</td></tr></table>
      <p class="muted small">${esc(m.display_note)}</p>` +
      (m.diagnostics.length ? `<ul class="diag">${m.diagnostics.map(d => `<li class="${esc(d.level)}"><b>${esc(d.code)}</b> ${esc(d.message)}</li>`).join("")}</ul>` : "");
    $("#p-classbar").innerHTML = badge(s.complete_display ? "good" : "serious", s.complete_display ? OK : "!", s.complete_display ? "complete FE display" : "FE display INCOMPLETE", "unsupported element families are listed, never dropped silently") +
      badge("info", "i", s.representation) + (s.modes == null ? badge("warning", "!", "no modal data") : badge("info", "i", `${s.modes} FE modes`)) +
      badge("serious", "!", "preprocessor: NOT validated");
    $("#p-viewlabel").innerHTML = `<b>${esc(m.source.model || m.source.dataset_id || m.source.inp)}</b><span>${esc(s.representation)} · display frame: aero</span>`;
  }
  function renderModes() {
    const ms = S.fem.modes || [];
    $("#p-mode").innerHTML = `<option value="">undeformed</option>` + ms.map(m => `<option value="${m.id}">mode ${m.id} - ${f(m.freq_hz, 4)} Hz</option>`).join("");
    $("#p-mode").disabled = !ms.length;
  }
  async function setMode(id) {
    // M14: the last choice counts; mode number, FE shape and aero displacement change together, when the answer is here
    const n = S.modeSeq = (S.modeSeq || 0) + 1, model = S.fem;
    if (!id) { S.modeId = null; S.mode = null; sc.setDisp(null); applyAeroW(); updateModeTag(); sc.draw(); return; }
    let m = null;
    try { m = await api("/api/fem/mode", { source: S.src, mode: +id }); } catch (e) { log("error", `mode ${id}: ${e.code ? e.code + " - " : ""}${e.message}`); }
    if (n !== S.modeSeq || model !== S.fem) return;
    if (!m) { $("#p-mode").value = S.modeId == null ? "" : S.modeId; return; }
    S.modeId = +id; S.mode = m; sc.setDisp(m.translation.map(v => mul(rz().R, v)));
    applyAeroW(); updateModeTag(); sc.draw(); log("info", `mode ${id} shown`);
  }
  function applyAeroW() {
    const c = S.build && S.build.stages.coupling;
    if (!S.modeId || !c || !c.mode_id || !$("#p-aerodisp").checked) { sc.setAeroW(null, 0); return; }
    const k = c.mode_id.indexOf(S.modeId);
    if (k < 0) { sc.setAeroW(null, 0); return; }
    const w = c.w_aero_nodes[k]; let m = 0; for (const v of w) m = Math.max(m, Math.abs(v));
    sc.setAeroW(w, m);
  }
  function updateModeTag() {
    const c = S.build && S.build.stages.coupling;
    let h = "";
    if (S.mode) h += `<span class="k s">FE MODE ${S.mode.mode} · ${f(S.mode.freq_hz, 4)} Hz</span><br><span class="muted">${esc(S.mode.note)}</span>`;
    if (S.mode && c && c.mode_id && c.mode_id.includes(S.modeId) && $("#p-aerodisp").checked) h += `<br><span class="k a">DLM NODES: w = H φ (spline)</span>`;
    $("#p-modetag").innerHTML = h;
  }

  // ------------------------------------------------------------------------------------------ interface
  function useSelectionAsInterface() {
    if (!S.recipe) return;
    const ids = Array.from(S.sel.nodes).sort((a, b) => a - b);
    if (ids.length < 3) { log("error", "select at least 3 nodes for the interface"); return; }
    S.recipe.interface.selection = { point_ids: ids };
    $("#p-if-kind").value = "point_ids"; S.iface = ids; sc.setIfacePreview(ids.map(id => sc.fem.idIndex.get(id)));
    renderInterfaceInfo(); markDirty(); sc.draw();
    log("info", `interface: ${ids.length} picked deck nodes`);
  }
  function plane(old, value, normal) {              // an unchanged form keeps the saved plane with its unit, normal and tolerance
    const p = old && old.plane, same = (a, b) => JSON.stringify((a || []).map(Number)) === JSON.stringify(b);
    return p && same(p.point.value, value) && (!normal || same(p.normal, normal)) ? old : { plane: { point: { value, unit: "m" }, normal: normal || (p && p.normal) || [0, 0, 1], tol_rel: 1e-6 } };
  }
  function readInterfaceForm() {
    const k = $("#p-if-kind").value, R = S.recipe.interface;
    if (k === "none") R.selection = null;
    else if (k === "node_set") R.selection = { node_set: $("#p-if-nset").value || (R.selection || {}).node_set };
    else if (k === "plane") R.selection = plane(R.selection, readInput($("#p-if-pz")), readInput($("#p-if-pn")));
    else if (k === "point_ids" && !(R.selection && R.selection.point_ids)) R.selection = { point_ids: Array.from(S.sel.nodes).sort((a, b) => a - b) };
    const s = $("#p-ss-kind").value;
    R.slope_surface = s === "none" ? null : s === "node_set" ? { node_set: $("#p-ss-nset").value || (R.slope_surface || {}).node_set } : plane(R.slope_surface, readInput($("#p-ss-pz")), null);
    markDirty(); renderInterfaceInfo();
  }
  function renderInterfaceInfo() {
    if (!S.recipe) return;
    const sel = S.recipe.interface.selection, solid = S.fem && "hex20" in S.fem.summary.families;
    let h = !sel ? "no interface selection" : sel.point_ids ? `${sel.point_ids.length} picked deck nodes` : sel.node_set ? `deck node set ${esc(sel.node_set)}` : `plane through (${sel.plane.point.value.map(v => f(v, 4)).join(", ")}) m, normal (${sel.plane.normal.join(", ")})`;
    if (S.iface) h += ` · extracted: <b>${S.iface.length}</b> points`;
    const ss = S.recipe.interface.slope_surface, slopes = S.recipe.interface.slopes;
    if (solid && slopes === "mesh_surface_gradient" && !ss) h += `<br><span class="warn">solid model: the slopes need an explicit face set (slope surface), e.g. the mid-plane through the interface nodes</span>`;
    else if (solid && ss) h += `<br><span class="muted">slope faces: ${ss.plane ? `plane through (${ss.plane.point.value.map(v => f(v, 4)).join(", ")}) m [struct], normal (${ss.plane.normal.join(", ")})` : `deck node set ${esc(ss.node_set)}`}</span>`;
    $("#p-if-info").innerHTML = h;
  }
  async function extractInterface() {
    readInterfaceForm();
    await busy("extract interface", async () => {
      const r = await api("/api/prep/build", { project: S.recipe, stages: ["structure", "interface"] });
      showProblems(r.problems);
      const it = r.stages.interface;
      if (it) {
        S.iface = it.point_id; sc.setIfacePreview(it.point_id.map(id => sc.fem.idIndex.get(id)));
        log("ok", `interface field: ${it.n_points} points (${it.n_constrained} constrained), slopes: ${JSON.stringify(it.slopes && it.slopes.method || it.slopes)}`);
      }
      renderInterfaceInfo(); sc.draw();
    });
  }

  // ------------------------------------------------------------------------------------------ stations (LE / TE)
  function refMode() {
    const v = $("#p-ref-mode").value;
    if (v !== "auto") return v;
    return S.fem && "hex20" in S.fem.summary.families ? "column" : "node";
  }
  async function refFromSelection() {
    const ids = Array.from(S.sel.nodes);
    if (ids.length !== 1) throw new Error(`select exactly one node (selected: ${ids.length})`);
    const mode = refMode();
    if (mode === "node") return { node: ids[0] };
    const n = readInput($("#p-col-normal"));
    const d = await api("/api/fem/column", { source: S.src, id: ids[0], normal: n.length === 3 ? n : [0, 0, 1] });
    if (d.node_ids.length < 2) log("warn", `node ${ids[0]}: the through-thickness column has only ${d.node_ids.length} node (shell-like); kept as a group`);
    log("info", `column of node ${ids[0]}: ${d.node_ids.length} nodes ${d.node_ids.join(" ")}, centroid (${d.centroid_m.map(v => f(v)).join(", ")}) m [struct], extent ${f(d.extent_along_normal_m, 3)} m`);
    return { node_group: d.node_ids };
  }
  function refPoint(r) {                         // display position (aero frame) of a reference
    if (!r || !S.fem) return null;
    if (r.node != null) { const p = nodeXyz(r.node); return p && toAero(p); }
    if (r.node_group) { const P = r.node_group.map(nodeXyz).filter(Boolean); if (!P.length) return null; return toAero([0, 1, 2].map(i => P.reduce((a, p) => a + p[i], 0) / P.length)); }
    if (r.coordinates) {
      const L = { m: 1, mm: 1e-3, cm: 1e-2, in: 0.0254, ft: 0.3048 }[r.coordinates.unit || "m"];
      if (!L) return null;                       // unknown unit: no preview; the recipe check reports BAD_UNIT
      const p = r.coordinates.value.map(v => +v * L);
      const fr = r.frame || "aero";
      return fr === "aero" ? p : fr === "struct" ? toAero(p) : toAero(deckToStruct(r.coordinates.value.map(v => +v * L / S.fem.transform.length_factor)));
    }
    return null;
  }
  function refText(r) {
    if (!r) return `<span class="warn">not set</span>`;
    if (r.node != null) return `node <span class="mono">${r.node}</span>`;
    if (r.node_group) return `column <span class="mono" title="${r.node_group.join(" ")}">${r.node_group[0]}..(${r.node_group.length})</span>`;
    return `xyz ${r.coordinates.value.map(v => f(v, 4)).join(", ")} ${esc(r.coordinates.unit || "m")} [${esc(r.frame || "aero")}]`;
  }
  function renderStations() {
    const a = S.recipe.aerodynamics, st = a.stations;
    while (a.segments.length < Math.max(0, st.length - 1)) a.segments.push({ n_span: 8, span_spacing: "uniform" });
    a.segments.length = Math.max(0, st.length - 1);
    $("#p-stations").innerHTML = `<table><tr><th>station</th><th>LE</th><th>TE</th><th></th></tr>` + st.map((s, i) => `<tr>
      <td><input class="w5" data-st="${i}" data-f="id" value="${esc(s.id)}"></td>
      <td>${refText(s.le)}<br><button class="btn small" data-set="${i}:le">&#8592; sel</button><button class="btn small" data-xyz="${i}:le">xyz</button></td>
      <td>${refText(s.te)}<br><button class="btn small" data-set="${i}:te">&#8592; sel</button><button class="btn small" data-xyz="${i}:te">xyz</button></td>
      <td><button class="btn small ghost" data-up="${i}" title="move up">&#8593;</button><button class="btn small ghost" data-del="${i}" title="remove">&#215;</button></td></tr>`).join("") + `</table>`;
    $("#p-segments").innerHTML = a.segments.length ? `<table><tr><th>segment</th><th>stations</th><th>n span</th><th>spacing</th></tr>` + a.segments.map((g, k) => `<tr>
      <td><input class="w5" data-sg="${k}" data-f="id" value="${esc(g.id || "s" + (k + 1))}"></td><td>${esc(st[k].id)} &#8594; ${esc(st[k + 1].id)}</td>
      <td><input class="w3" type="number" min="1" data-sg="${k}" data-f="n_span" value="${g.n_span}"></td>
      <td><select data-sg="${k}" data-f="span_spacing">${["uniform", "cosine"].map(o => `<option ${o === g.span_spacing ? "selected" : ""}>${o}</option>`).join("")}</select></td></tr>`).join("") + `</table>` : `<p class="muted">Segments appear between consecutive stations.</p>`;
    $$("#p-stations [data-st]").forEach(el => el.onchange = () => { st[+el.dataset.st].id = el.value.trim(); renderStations(); markDirty(); });
    $$("#p-segments [data-sg]").forEach(el => el.onchange = () => { const g = a.segments[+el.dataset.sg]; g[el.dataset.f] = el.dataset.f === "n_span" ? parseInt(el.value, 10) : el.value.trim(); markDirty(); });
    $$("#p-stations [data-set]").forEach(b => b.onclick = async () => {
      const [i, e] = b.dataset.set.split(":");
      try { st[+i][e] = await refFromSelection(); renderStations(); refreshRefs(); markDirty(); renderSelection(); }
      catch (err) { log("error", `station ${st[+i].id} ${e.toUpperCase()}: ${err.message}`); }
    });
    $$("#p-stations [data-xyz]").forEach(b => b.onclick = async () => {
      const [i, e] = b.dataset.xyz.split(":");
      const cur = st[+i][e] && st[+i][e].coordinates ? st[+i][e].coordinates.value.join(", ") : (refPoint(st[+i][e]) || [0, 0, 0]).map(v => (+v).toPrecision(7)).join(", ");
      const a = await window.GUI.ask({ title: `Station ${st[+i].id}, ${e.toUpperCase()}`, buttons: [{ id: "ok", label: "Apply", kind: "primary" }, { id: "cancel", label: "Cancel" }],
        field: { label: `x, y, z [m] in the frame selected below the table (${$("#p-xyz-frame").value})`, value: cur } });
      if (a.choice !== "ok" || S.recipe.aerodynamics.stations !== st) return;
      const v = a.value;
      const p = v.split(/[,\s]+/).filter(Boolean).map(Number);
      if (p.length !== 3 || p.some(x => !isFinite(x))) { log("error", "coordinates: three numbers x, y, z"); return; }
      setRef(+i, e, { coordinates: { value: p, unit: "m" }, frame: $("#p-xyz-frame").value });
    });
    $$("#p-stations [data-del]").forEach(b => b.onclick = () => { st.splice(+b.dataset.del, 1); renderStations(); refreshRefs(); markDirty(); });
    $$("#p-stations [data-up]").forEach(b => b.onclick = () => { const i = +b.dataset.up; if (i > 0) { [st[i - 1], st[i]] = [st[i], st[i - 1]]; renderStations(); refreshRefs(); markDirty(); } });
  }
  function setRef(i, e, ref) { S.recipe.aerodynamics.stations[i][e] = ref; renderStations(); refreshRefs(); markDirty(); }
  function addStation() {
    const st = S.recipe.aerodynamics.stations, n = st.length;
    let id = n === 0 ? "root" : "tip";
    if (st.some(s => s.id === id)) id = "st" + (n + 1);
    st.push({ id, le: null, te: null }); renderStations(); markDirty();
  }
  function refreshRefs() {
    if (!S.recipe) { sc.setRefs([]); return; }
    sc.setRefs(S.recipe.aerodynamics.stations.map(s => ({ id: s.id, le: refPoint(s.le), te: refPoint(s.te) })));
    sc.draw();
  }

  // ------------------------------------------------------------------------------------------ analysis
  function renderAnalysis() {
    const an = S.recipe.analysis;
    $("#p-analysis").hidden = !an;
    if (!an) return;
    // wrapping cards (M10.2): every field stays reachable in a narrow step panel and at browser zoom
    $("#p-states").innerHTML = an.states.map((s, i) => `<div class="card"><span class="card-h">flight state ${i + 1}</span>
      <label class="ctl">id <input class="w5" data-sx="${i}" data-f="id" value="${esc(s.id)}"></label>
      <label class="ctl">Mach [-] <input class="w4" type="number" step="any" min="0" max="0.999" data-sx="${i}" data-f="mach" value="${s.mach}"></label>
      <label class="ctl">&rho; [kg/m&sup3;] <input class="w5" type="number" step="any" min="0" data-sx="${i}" data-f="density_kg_m3" value="${s.density_kg_m3}"></label>
      <label class="ctl" data-help="cls">class <select data-sx="${i}" data-f="class">${["ASM", "EXP", "REF", "CAL", "DIG", "DER"].map(c => `<option ${c === s.class ? "selected" : ""}>${c}</option>`).join("")}</select></label>
      <label class="ctl blk">source <input data-sx="${i}" data-f="source" value="${esc(s.source || "")}" placeholder="required unless class ASM"></label></div>`).join("");
    $("#p-sweeps").innerHTML = an.sweeps.map((s, i) => `<div class="card"><span class="card-h">velocity sweep ${i + 1} (fixed Mach and density)</span>
      <label class="ctl">id <input class="w5" data-wx="${i}" data-f="id" value="${esc(s.id)}"></label>
      <label class="ctl">state <input class="w5" data-wx="${i}" data-f="state" value="${esc(s.state)}"></label>
      <label class="ctl" title="'auto' = density-continuation start (v_start_margin of the case)">V start [m/s] <input class="w4" data-wx="${i}" data-f="v_start" value="${s.v_start}"></label>
      <label class="ctl">V end [m/s] <input class="w4" type="number" step="any" data-wx="${i}" data-f="v_end" value="${s.v_end}"></label>
      <label class="ctl">&Delta;V [m/s] <input class="w4" type="number" step="any" data-wx="${i}" data-f="v_step" value="${s.v_step}"></label></div>`).join("");
    applyHelp();
    const num = (k, v) => (["mach", "density_kg_m3", "v_end", "v_step"].includes(k) ? Number(v) : k === "v_start" && v !== "auto" ? Number(v) : v);
    $$("#p-states [data-sx]").forEach(el => el.onchange = () => { an.states[+el.dataset.sx][el.dataset.f] = num(el.dataset.f, el.value.trim()); markDirty(); });
    $$("#p-sweeps [data-wx]").forEach(el => el.onchange = () => { an.sweeps[+el.dataset.wx][el.dataset.f] = num(el.dataset.f, el.value.trim()); markDirty(); });
    $("#p-an-g").value = an.damping_g || 0;
    $("#p-ack-geom").checked = !!(an.acknowledge && an.acknowledge.unverified_dlm_geometry);
    $("#p-legacy").checked = !!an.reuse_legacy_agard_cache;
  }
  function toggleAnalysis(on) {
    if (on && !S.recipe.analysis) S.recipe.analysis = { states: [{ id: "state1", mach: 0.5, density_kg_m3: 1.0, class: "ASM", source: "" }],
      sweeps: [{ id: "sweep1", state: "state1", v_start: "auto", v_end: 300, v_step: 5 }], damping_g: 0.0, modes_retained: null, acknowledge: {}, reuse_legacy_agard_cache: false };
    if (!on) S.recipe.analysis = null;
    renderAnalysis(); markDirty();
  }

  // ------------------------------------------------------------------------------------------ build / results
  function showProblems(P) {
    (P || []).forEach(p => log(p.level === "error" ? "error" : "warn", `${p.code} [${p.where}]: ${p.message}`));
  }
  function sceneFromBuild(r) {                   // the 3-D view always shows the build the panels describe
    const g = r.stages.geometry;
    sc.setAero(g && g.mesh ? g.mesh : null);
    const it = r.stages.interface;
    if (it) { S.iface = it.point_id; sc.setIfacePreview(it.point_id.map(id => sc.fem.idIndex.get(id))); }
    const c = r.stages.coupling, z0 = g && g.mesh ? g.mesh.reference_plane.z_m : 0;
    sc.setCoupling(c && c.virtual_xy ? { virtual: c.virtual_xy.map(v => [v[0], v[1], z0]) } : null);
    applyAeroW(); updateModeTag(); renderInterfaceInfo(); refreshRefs();
  }
  async function runBuild(stages, label) {
    if (!S.recipe) { log("error", "load a structural model first"); return; }
    readInterfaceForm();
    await busy(label, async () => {
      const r = await api("/api/prep/build", stages ? { project: S.recipe, stages } : { project: S.recipe });
      S.build = r; showProblems(r.problems);
      const g = r.stages.geometry;
      if (g && g.mesh) log("ok", `DLM mesh: ${g.mesh.n_panels} panels, ${Object.keys(g.array_sha256 || {}).length} arrays with sha256 recorded`);
      if (g && g.schema_errors && g.schema_errors.length) g.schema_errors.forEach(e => log("error", `geometry schema: ${JSON.stringify(e)}`));
      const c = r.stages.coupling;
      if (c) {
        if (c.rejected) c.rejected.forEach(p => log("error", `coupling rejected: ${p.code}: ${p.message}`));
        else log(c.ready_for_gaf ? "ok" : "warn", `coupling ${c.method}: ${c.status_text}`);
      }
      sceneFromBuild(r);
      const cs = r.stages.case;
      if (cs) log(cs.validation.status && cs.validation.status.startsWith("valid") ? "ok" : "error", `case validation: ${cs.validation.status}; plan: ${cs.plan.accepted ? (cs.plan.executable ? "accepted, executable" : "accepted, matrices missing") : "REJECTED"}`);
      Object.entries(r.files).forEach(([k, v]) => log("info", `draft written: work/gui/drafts/${S.recipe.id}/${k} (sha256 ${v.slice(0, 12)}...)`));
      renderBuild(); sc.draw();
      if (stages && stages.includes("coupling") && !stages.includes("case")) tab("coupling"); else if (r.stages.case) tab("case"); else if (g) tab("mesh");
    });
  }
  function kv(o) {
    if (o == null) return "-";
    if (typeof o !== "object") return esc(String(o));
    return `<table>${Object.entries(o).map(([k, v]) => `<tr><td>${esc(k)}</td><td>${typeof v === "object" && v !== null ? `<span class="mono small">${esc(JSON.stringify(v)).slice(0, 400)}</span>` : esc(typeof v === "number" ? f(v, 6) : String(v))}</td></tr>`).join("")}</table>`;
  }
  function ladder(L) {
    if (!L || !L.length) return "";
    return `<table><tr><th>level</th><th>capability</th><th>status</th><th>reasons</th></tr>${L.map(l => `<tr><td>${esc(l.level)}</td><td>${esc(l.name)}</td>
      <td>${l.status && String(l.status).startsWith("pass") ? `<span class="good">${esc(l.status)}</span>` : `<span class="warn">${esc(l.status)}</span>`}</td>
      <td class="small">${esc((l.reasons || []).join("; "))}</td></tr>`).join("")}</table>`;
  }
  function renderBuild() {
    const r = S.build, g = r && r.stages.geometry, c = r && r.stages.coupling, cs = r && r.stages.case;
    const probs = r ? r.problems : [];
    $("#p-problems").innerHTML = probs.length ? `<ul class="diag">${probs.map(p => `<li class="${esc(p.level)}"><b>${esc(p.code)}</b> <span class="mono small">${esc(p.where)}</span> ${esc(p.message)}</li>`).join("")}</ul>` : (r ? `<p class="good">${OK} no recipe problems</p>` : "");
    // mesh
    let h = "";
    if (!g) h = `<p class="muted">Define at least two stations (LE and TE), the segments and b<sub>ref</sub>, then <b>Build mesh</b>. The mesh is generated from the written geometry document; the GUI never edits panels.</p>`;
    else {
      if (g.mesh) {
        const M = g.mesh;
        h += `<div class="row">${badge("info", "i", `${M.n_panels} panels`)}${badge(M.reference_plane.planar ? "good" : "serious", M.reference_plane.planar ? OK : "!", M.reference_plane.planar ? "planar mesh" : "NON-planar mesh")}${g.agard_equivalent ? badge("info", "i", "AGARD-equivalent geometry") : ""}</div>`;
        h += `<h3>Stations (aero frame)</h3><table><tr><th>id</th><th>LE x, y, z [m]</th><th>TE x, y, z [m]</th><th class="n">chord [m]</th></tr>${M.stations.map(s => `<tr><td>${esc(s.id)}</td><td class="mono small">${s.le.map(v => f(v, 6)).join(", ")}</td><td class="mono small">${s.te.map(v => f(v, 6)).join(", ")}</td><td class="n">${f(s.chord_m, 6)}</td></tr>`).join("")}</table>`;
        h += `<h3>Segments</h3><table><tr><th>id</th><th>stations</th><th class="n">n span</th><th>spacing</th><th class="n" title="3-D distance between the two leading-edge points (includes sweep)">LE length [m]</th><th class="n" title="extent normal to the free stream (aero x): sqrt(dy^2 + dz^2)">projected span [m]</th><th>LE direction</th></tr>${M.segments.map(s => `<tr><td>${esc(s.id)}</td><td>${esc(s.stations.join(" → "))}</td><td class="n">${s.n_span}</td><td>${esc(s.span_spacing)}</td><td class="n">${f(s.le_length_m, 5)}</td><td class="n">${f(s.projected_span_m, 5)}</td><td class="mono small">${s.span_dir.map(v => f(v, 4)).join(", ")}</td></tr>`).join("")}</table>`;
        h += `<details class="small muted"><summary>mesh array sha256 (${Object.keys(g.array_sha256 || {}).length})</summary>${Object.entries(g.array_sha256 || {}).map(([k, v]) => `${esc(k)} <span class="mono">${esc(String(v).slice(0, 16))}</span>`).join("<br>")}</details>`;
      }
      if (g.quality) h += `<h3>Mesh quality</h3>${kv(g.quality)}`;
      if (g.dlm_planar) h += `<h3>Planar-DLM suitability</h3>${kv(g.dlm_planar)}`;
      if (g.diagnostics && g.diagnostics.length) h += `<h3>Geometry diagnostics</h3><ul class="diag">${g.diagnostics.map(d => `<li class="${esc(d.level || "")}"><b>${esc(d.code || "")}</b> ${esc(d.message || JSON.stringify(d))}</li>`).join("")}</ul>`;
      if (g.ladder) h += `<h3>Capability ladder: mesh</h3>${ladder(g.ladder)}`;
    }
    $("#p-mesh").innerHTML = h;
    // coupling
    h = "";
    if (!c) h = `<p class="muted">Needs modal data, an extracted interface and a built mesh. <b>Build coupling</b> builds the interpolation with the unchanged thresholds.</p>`;
    else if (c.rejected) h = `<div class="row">${badge("critical", "&#10007;", "coupling REJECTED by its checks - not ready")}</div><ul class="diag">${c.rejected.map(p => `<li class="error"><b>${esc(p.code)}</b> ${esc(p.message)}</li>`).join("")}</ul>`;
    else {
      h += `<div class="row">${badge(c.ready_for_gaf ? "good" : "critical", c.ready_for_gaf ? OK : "&#10007;", c.status_text)}${badge("info", "i", `${c.method}, ${c.n_points} points, ${c.virtual_xy ? c.virtual_xy.length : 0} virtual`)}</div>`;
      if (c.warnings && c.warnings.length) h += `<ul class="diag">${c.warnings.map(w => `<li class="warning">${esc(w)}</li>`).join("")}</ul>`;
      h += `<h3>Checks</h3>${kv(c.checks)}<h3>Conditioning</h3>${kv(c.conditioning)}<h3>Coverage</h3>${kv(c.coverage_geometric)}${kv(c.coverage_spline)}`;
      h += `<h3>Transform (struct &#8594; aero)</h3><p class="mono small">${esc(c.transform.rule)}; R = ${esc(JSON.stringify(c.transform.rotation))}; t = ${esc(JSON.stringify(c.transform.translation_m))}</p>`;
      h += `<h3>Capability ladder: coupling</h3>${ladder(c.ladder)}`;
      h += `<p class="small muted">operator sha256: ${Object.entries(c.operator_sha256 || {}).map(([k, v]) => `${k} <span class="mono">${v.slice(0, 16)}</span>`).join(" · ")}</p><p class="small muted">${esc(c.disclaimer || "")}</p>`;
    }
    $("#p-coupling").innerHTML = h;
    // case
    h = "";
    if (!cs) h = `<p class="muted">Enable <b>Analysis</b>, enter the flight state(s) and sweep(s), then <b>Validate &amp; plan</b>. The case and run files are written to the draft folder, validated and planned. The GUI does not start DLM computations for projects.</p>`;
    else {
      const v = cs.validation, p = cs.plan;
      h += `<div class="row">${badge(String(v.status).startsWith("valid") ? "warning" : "critical", String(v.status).startsWith("valid") ? "i" : "&#10007;", `validation: ${v.status}`)}${badge(p.accepted ? (p.executable ? "good" : "warning") : "critical", p.accepted ? OK : "&#10007;", p.accepted ? (p.executable ? "plan accepted - matrices available" : "plan accepted - DLM matrices missing") : "plan REJECTED")}${badge("serious", "!", "NOT validated")}</div>`;
      h += `<p class="small">${esc(p.reason)}</p>`;
      if (v.diagnostics && v.diagnostics.length) h += `<h3>Validator diagnostics</h3><ul class="diag">${v.diagnostics.map(d => `<li class="${esc(d.level)}"><b>${esc(d.code)}</b> <span class="mono small">${esc(d.path)}</span> ${esc(d.message)}</li>`).join("")}</ul>`;
      if (p.problems) h += `<ul class="diag">${p.problems.map(q => `<li class="error"><b>${esc(q.code)}</b> ${esc(q.message)}</li>`).join("")}</ul>`;
      if (p.text) h += `<pre class="plan">${esc(p.text)}</pre>`;
    }
    $("#p-case").innerHTML = h;
    $("#p-recipe").textContent = S.recipe ? JSON.stringify(S.recipe, null, 1) : "";
  }

  // ------------------------------------------------------------------------------------------ project
  function renderProjectHead() {
    $("#p-prj-status").innerHTML = S.savedPath ? `saved: <span class="mono">${esc(S.savedPath)}</span>` : "not saved";
    markDirty();
  }
  function commitField() {                         // a field that still has the focus: its value is taken over now; returns the field
    const a = document.activeElement;
    if (!a || !a.closest || !a.closest("#ws-prep") || !/^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName)) return null;
    a.blur(); return a;
  }
  const idle = async () => { while (S.busy) await new Promise(r => setTimeout(r, 50)); };
  const isPath = (path, id) => !!path && path.endsWith(`/${id}/${id}.project.json`);
  /** Writes the project. true = the server has confirmed it. Nothing of the page changes before that (M14.2). */
  function save(asNew) {
    if (S.saving) { if (asNew) log("warn", "a save is running: try again when it is finished"); return asNew ? Promise.resolve(false) : S.saving; }
    S.saving = save1(asNew).finally(() => { S.saving = null; });
    return S.saving;
  }
  async function save1(asNew) {
    S.error = "";
    if (!S.recipe) return false;
    commitField(); readInterfaceForm();
    let id = S.recipe.id; const before = id;
    if (asNew) {
      const a = await window.GUI.ask({ title: "Save project as", field: { label: "New project identifier (3-64 characters a-z 0-9 _ -)", value: id + "_2" },
        buttons: [{ id: "ok", label: "Save", kind: "primary" }, { id: "cancel", label: "Cancel" }] });
      id = a.value.trim(); if (a.choice !== "ok" || !id) return false;
    }
    const cur = S.recipe, doc = JSON.parse(JSON.stringify(Object.assign({}, cur, { id }))), sent = stable(doc);       // edits made from here on stay unsaved
    return await busy("save project", async () => {
      const own = isPath(S.savedPath, id), body = { project: doc, confirm_overwrite: own, accept_incomplete: false, base_revision: own ? S.revision : null };         // its own place: no question
      const QUESTIONS = {
        EXISTS: ["confirm_overwrite", "Replace the existing project?", () => `A project "${id}" already exists. It will be replaced. Files that you added to its folder are kept.`, "Replace"],
        CHANGED_ON_DISK: ["accept_changed", "Replace the newer version?", () => `Another Quiver window has saved "${id}" after it was opened here. Saving now replaces that version.\n\nCancel keeps it. "Save as" with another identifier keeps both.`, "Replace"],
        INCOMPLETE_SAVE: ["accept_incomplete", "Save without the coupling?", e => `${e.detail.replace(/^INCOMPLETE_SAVE: t/, "T")}.\n\nCancel keeps the saved version. "Save as" with another identifier keeps it too.`, "Save anyway"] };
      let r = null;
      while (!r) {
        try { r = await api("/api/prep/save", body); }
        catch (e) {
          const q = QUESTIONS[e.code]; if (!q || body[q[0]]) throw e;
          const a = await window.GUI.ask({ title: q[1], text: q[2](e), buttons: [{ id: "ok", label: q[3], kind: "danger" }, { id: "cancel", label: "Cancel" }] });
          if (a.choice !== "ok") { log("warn", "save cancelled: nothing was written"); return false; }
          body[q[0]] = true; if (body.accept_changed) body.base_revision = null;
        }
      }
      if (asNew) { const f = document.activeElement; if (f && f.dataset.k === "id") { commitField(); f.focus({ preventScroll: true }); } }       // typed meanwhile
      if (asNew && cur.id === before) { cur.id = id; $("#ws-prep [data-k='id']").value = id; }
      S.base = sent; S.lastSave = r; S.savedPath = r.path; S.revision = r.revision; window.GUI.shell.openedProject(r.path); S.build = r.build; S.exec = null; renderExec();
      showProblems(r.build.problems);
      log("ok", `saved ${r.path}: mesh ${r.status.mesh_built ? "built" : "not built"}, coupling ${r.status.coupling_ready_for_gaf ? "ready" : "not ready"}, case ${r.status.case_status || "-"}, validated: false`);
      try { sceneFromBuild(r.build); renderProjectHead(); renderBuild(); sc.draw(); S.sources = await api("/api/fem/sources"); fillSources(); }
      catch (e) { log("warn", `the project is saved, but the display was not updated: ${e.message}`); }
      return true;
    }) === true;
  }
  /** M14.2: the one decision before the project is replaced or the window closes. true = go on (nothing unsaved, saved, or
   *  discarded by the user); false = stay. before: text after "... save them before". */
  let deciding = false;
  /** Waits for a running operation: 'done', or after closeGuard.waitMs what the user decides: 'discard' | 'cancel'. */
  async function waitFor(p, what) {
    const over = Promise.resolve(p).then(() => "done", () => "done");
    for (;;) {
      const r = await Promise.race([over, new Promise(f => setTimeout(() => f(""), closeGuard.waitMs))]);
      if (r) return r;
      if (window.GUI.asking()) continue;           // the operation itself asks something
      const a = await window.GUI.ask({ title: "Still working", text: `${what} has not finished yet. The unsaved changes of the project are kept until you decide.`,
        buttons: [{ id: "wait", label: "Keep waiting", kind: "primary" }, { id: "discard", label: "Go on without saving", kind: "danger" }, { id: "cancel", label: "Cancel" }] });
      if (a.choice !== "wait") return a.choice;
    }
  }
  async function resolve(before) {
    if (deciding || window.GUI.asking()) { window.GUI.shell.hint("Answer the open question first"); return false; }
    deciding = true;
    const field = commitField(), stay = () => { if (field && field.isConnected) field.focus({ preventScroll: true }); return false; };
    try {
      for (;;) {
        if (S.saving) {
          window.GUI.shell.hint("Waiting for the running save"); const w = await waitFor(S.saving, "The running save");
          if (w === "discard") return true; if (w === "cancel") return stay();
        }
        commitField();                             // typed while a save was running
        if (!dirty()) return true;
        const a = await window.GUI.ask({ title: "Unsaved changes", text: `The current project contains unsaved changes. Do you want to save them before ${before}?`, back: field,
          buttons: [{ id: "save", label: "Save", kind: "primary" }, { id: "discard", label: "Discard", kind: "danger" }, { id: "cancel", label: "Cancel" }] });
        if (a.choice === "discard") return true;
        if (a.choice !== "save") return stay();
        if (S.busy) {
          window.GUI.shell.hint("Waiting for the running operation, then saving"); const w = await waitFor(idle(), "The running operation");
          if (w === "discard") return true; if (w === "cancel") return stay();
        }
        let saved = false; const w = await waitFor(save(false).then(v => { saved = v; }), "Saving");
        if (w === "discard") return true; if (w === "cancel") return stay();
        if (!saved) {
          if (S.error) await window.GUI.ask({ title: "The project was not saved", text: `${S.error}\n\nThe project stays open with its changes.` });
          return stay();
        }
      }                                            // saved: asked again only if something was changed meanwhile
    } finally { deciding = false; }
  }
  async function openProject(path) {
    if (!path || !await resolve("opening another project")) return false;
    const still = unchanged();
    return await busy("open project", async () => {                      // M14.2: everything is fetched before anything is replaced
      const r = await api("/api/prep/open", { path }), src = r.recipe.structure, m = await api("/api/fem/model", { source: src });
      still();
      replaceProject(() => {
      S.savedPath = null; S.exec = null; renderExec();     // set only after the model and recipe are shown (Vibe r8 F8)
      $("#p-src").value = src.spec ? "spec:" + src.spec : "deck:" + src.inp;
      S.src = src; S.fem = m; S.mode = null; S.modeId = null; S.iface = null; S.sel = { nodes: new Set(), elems: new Set(), panel: null };
      S.recipe = r.recipe; setFemScene(); $("#p-clip-axis").value = "none";
      fillRecipe(); renderModel(); renderModes(); refreshRefs(); syncSel(); renderSelection(); updateModeTag();
      S.build = r.build; S.savedPath = r.path; S.revision = r.revision; sceneFromBuild(r.build);
      renderBuild(); renderProjectHead(); sc.preset("iso");
      });
      window.GUI.shell.openedProject(r.path);
      const rp = r.reproducibility;
      S.reopen = rp;
      const unchecked = rp.coupling === "not checked", kept = Object.values(rp.artefacts).every(a => a.file_unchanged), differs = !rp.mesh_arrays_identical || !kept || rp.coupling === "DIFFERENT";
      log(rp.all_identical ? "ok" : differs || !unchecked ? "error" : "warn", `reopen ${r.path}: mesh arrays ${rp.mesh_arrays_identical ? "identical" : "DIFFERENT"}, coupling operators ${unchecked ? "not checked (the modal results of the model cannot be read here)" : rp.coupling}, saved files ${kept ? "unchanged" : "CHANGED"} -> ${rp.all_identical ? "reproduced" : differs || !unchecked ? "NOT reproduced" : "not fully checked"}`);
      $("#p-repro").innerHTML = `<h3>Reproducibility on reopen</h3>${kv({ mesh_arrays_identical: rp.mesh_arrays_identical, coupling_operators: rp.coupling, all_identical: rp.all_identical })}
        <table><tr><th>artefact</th><th>present</th><th>unchanged</th><th>rebuilt identical</th></tr>${Object.entries(rp.artefacts).map(([k, a]) => `<tr><td class="mono small">${esc(k)}</td><td>${a.file_present}</td><td>${a.file_unchanged}</td><td>${a.rebuilt_identical == null ? "-" : a.rebuilt_identical}</td></tr>`).join("")}</table>`;
      tab("project"); return true;
    }) === true;
  }
  async function newImport() {
    const body = { id: $("#p-imp-id").value.trim(), inp: $("#p-imp-inp").value, frd: $("#p-imp-frd").value.trim() || null, dat: $("#p-imp-dat").value.trim() || null,
                   length_unit: $("#p-imp-lu").value, mass_unit: $("#p-imp-mu").value, frame: $("#p-imp-useframe").checked ? S.suggestedFrame : null };
    await busy("new import specification", async () => {
      const r = await api("/api/prep/import", body);
      log("ok", `import specification written: ${r.spec} (${r.summary.nodes} nodes, ${r.summary.modes == null ? "no" : r.summary.modes} modes)`);
      S.sources = await api("/api/fem/sources"); fillSources();
    });
    const spec = S.sources && S.sources.specs.find(s => s.path === `work/gui/drafts/${body.id}/${body.id}.calculix.json`);
    if (spec) { $("#p-src").value = "spec:" + spec.path; }
  }
  async function suggestFrame() {
    const ids = [$("#p-fr-le").value, $("#p-fr-te").value, $("#p-fr-tip").value].map(v => parseInt(v, 10));
    if (ids.some(v => !isFinite(v))) { log("error", "frame: enter three node ids (root LE, root TE, tip LE)"); return; }
    await busy("suggest frame", async () => {
      const r = await api("/api/prep/frame", { source: S.src || sourceFromSelect(), root_le: ids[0], root_te: ids[1], tip_le: ids[2] });
      S.suggestedFrame = { rotation: r.rotation, origin: r.origin };
      $("#p-fr-out").innerHTML = `<span class="mono small">R = ${esc(JSON.stringify(r.rotation.map(row => row.map(v => +v.toFixed(6)))))}<br>o = ${esc(JSON.stringify(r.origin.value.map(v => +v.toFixed(6))))} m</span><br><span class="muted small">${esc(r.rule)} - proper rotation (det +1) by construction; applied only if "use frame" is ticked</span>`;
    });
  }
  function selToFrameInputs() {
    const ids = Array.from(S.sel.nodes);
    if (ids.length !== 3) { log("error", `select exactly 3 nodes in the order root LE, root TE, tip LE (Shift-click); selected ${ids.length}`); return; }
    [$("#p-fr-le").value, $("#p-fr-te").value, $("#p-fr-tip").value] = ids;
  }

  // ------------------------------------------------------------------------------------------ clipping
  async function applyClip() {
    if (!S.fem) return;
    const ax = $("#p-clip-axis").value, n = S.clipN = (S.clipN || 0) + 1, model = S.fem;
    if (ax === "none") { sc.setFaces(S.fem.faces); log("info", "clipping off"); return; }
    await busy("clip", async () => {
      const r = await api("/api/fem/clip", { source: S.src, axis: ax, op: $("#p-clip-op").value, value: Number($("#p-clip-val").value) });
      if (n !== S.clipN || model !== S.fem) return;            // M14: a later clip or another model came first
      sc.setFaces(r.faces, r.elements_removed);
      log("info", `clip ${ax} ${r.op === "le" ? "≤" : "≥"} ${r.value} m (canonical struct frame, element corner centroids): ${r.elements_kept} elements kept, ${r.faces.ring.length} faces${S.fem.summary.families.hex20 ? " (exposed faces of the kept solid elements)" : ""}`);
      (r.diagnostics || []).forEach(d => log("error", `${d.code}: ${d.message}`));
    });
  }

  // ------------------------------------------------------------------------------------------ execution (M10.2)
  // The server decides everything (tools/gui/execution.py): the page shows the plan, collects the two explicit
  // confirmations and sends the plan hash back; any change upstream makes the server refuse (STALE_AUTHORIZATION).
  async function showExecPlan() {
    if (!S.savedPath) { log("error", "execution needs a SAVED project: save it first"); tab("exec"); renderExec(); return; }
    commitField();
    if (dirty()) { log("error", "the project has unsaved changes: save it before planning the execution"); return; }
    await busy("execution plan (no computation)", async () => {
      const ep = await api("/api/exec/plan", { project: S.savedPath, budget_s: Number($("#p-ex-budget").value) });
      S.exec = ep; renderExec(); tab("exec");
      log(ep.admissible ? "ok" : "error", ep.admissible ? `execution plan ${ep.plan_hash.slice(0, 12)}...: ${ep.confirmation.missing_matrices.length ? "DLM needed for M " + ep.confirmation.missing_matrices.join(", ") : "no DLM needed (verified matrices available)"}` : `not admissible: ${ep.reason}`);
    });
  }
  function renderExec() {
    const ep = S.exec, el = $("#p-exec");
    $("#p-ex-side").innerHTML = ep && ep.admissible ? `plan <span class="mono">${esc(ep.plan_hash.slice(0, 12))}</span> - see the Execute tab` : "";
    if (!ep) { el.innerHTML = `<p class="muted">Save the project, then <b>Show execution plan</b> (step 9). No computation is started before you authorise the displayed plan.</p>`; return; }
    if (!ep.admissible) { el.innerHTML = `<div class="row">${badge("critical", "&#10007;", "not admissible")}</div><p>${esc(ep.reason)}</p><ul class="diag">${(ep.problems || []).map(p => `<li class="error"><b>${esc(p.code)}</b> ${esc(p.where || "")} ${esc(p.message)}</li>`).join("")}</ul>`; return; }
    const c = ep.confirmation, e = c.estimate, need = c.needs_compute_authorization;
    let h = `<div class="row">${badge("good", OK, "admissible")}${badge(c.verification.flutter_executable.status === "verified" ? "info" : "warning", "!", "flutter_executable: " + c.verification.flutter_executable.status)}${badge("serious", "!", "results NOT validated")}</div>`;
    h += `<h3>Case</h3>${kv({ project: c.case.project_file, case: c.case.case_file, case_status: c.case.case_status, saved: c.case.saved_utc, saved_commit: c.case.saved_commit })}`;
    h += `<h3>Solver steps</h3><ol class="small">${c.solver_steps.map(s => `<li>${esc(s)}</li>`).join("")}</ol>`;
    h += `<h3>Aerodynamic matrices</h3>${kv({ missing_M: c.missing_matrices.join(", ") || "none", reused: c.reused_matrices.map(r => `M ${r.mach}: ${r.provider} ${r.path || ""}`).join("; ") || "none" })}`;
    if (need) h += `<h3>Estimate (not a guaranteed runtime)</h3>${kv({ wall_s: e.wall_s, aic_MiB: e.aic_bytes_max / 2 ** 20, peak_MiB_estimate: e.peak_bytes_estimate_max / 2 ** 20, basis: e.basis })}<p class="small">New cache entries (write-once store): ${c.new_cache_entries.map(n => `M ${n.mach} &#8594; <span class="mono">${esc(n.store)}/${esc(n.identifier.slice(0, 16))}...</span>`).join("; ")}</p>`;
    h += `<h3>Limitations</h3><ul class="diag">${c.open_limitations.map(o => `<li class="warning"><b>${esc(o.id)}</b> ${esc(o.title || "")}</li>`).join("")}</ul>`;
    h += `<p class="small">${esc(c.verification.statement)}<br>Output: ${esc(c.output)}</p>`;
    h += `<details><summary class="small">Plan text of the flutter driver</summary><pre class="plan">${esc(ep.plan_text)}</pre></details>`;
    h += `<div class="exec-confirm"><b>Authorisation for plan <span class="mono">${esc(ep.plan_hash.slice(0, 16))}</span> (budget ${f(ep.budget_s, 4)} s)</b>
      <label><input type="checkbox" id="p-ex-ack"> I understand that the results of this run are numerical predictions of an unverified case, NOT validated values.</label>
      ${need ? `<label><input type="checkbox" id="p-ex-auth"> I authorise the DLM computation of ${c.missing_matrices.length} missing matrix set(s) (estimated ${f(e.wall_s, 3)} s, about ${f(e.peak_bytes_estimate_max / 2 ** 20, 3)} MiB peak) and the new cache entries listed above.</label>` : `<p class="small">No DLM computation: every matrix is available from a verified cache.</p>`}
      ${c.over_budget ? `<p class="warn">The estimate exceeds the budget: raise the budget (step 9) and show the plan again.</p>` : ""}
      <div class="row"><button id="p-ex-start" class="btn primary" ${c.over_budget ? "disabled" : ""}>Start authorised run</button></div></div>`;
    el.innerHTML = h;
    const st = $("#p-ex-start"); if (st) st.onclick = startExec;
  }
  async function startExec() {
    const ep = S.exec; if (!ep || !ep.admissible) return;
    const ack = $("#p-ex-ack") && $("#p-ex-ack").checked, auth = !!($("#p-ex-auth") && $("#p-ex-auth").checked);
    if (!ack) { log("error", "confirm that the results are not validated"); return; }
    if (ep.confirmation.needs_compute_authorization && !auth) { log("error", "the DLM computation is not authorised (tick the authorisation)"); return; }
    await busy("start authorised run", async () => {
      S.job = await api("/api/exec/start", { project: ep.project, plan_hash: ep.plan_hash, budget_s: ep.budget_s, authorize_compute: auth, acknowledge_unverified: ack });
      log("ok", `job ${S.job.id} started (run ${S.job.run}, limit ${S.job.timeout_s} s)`);
      S.exec = null; renderExec(); renderJob(); pollJob();
    });
  }
  async function pollJob() {
    if (!S.job) return;
    try { S.job = await api(`/api/jobs/${S.job.id}`); } catch (e) { log("error", e.message); return; }
    renderJob();
    window.GUI.ui.setJob(`job ${S.job.id} (${S.job.run}): ${S.job.state}${S.job.elapsed_s != null ? ", " + Math.round(S.job.elapsed_s) + " s" : ""}${S.job.registered ? ", registered (NOT validated)" : ""}`,
                         S.job.state === "running" ? "info" : S.job.state === "completed" && S.job.registered && S.job.conclusive === true ? "good" : "serious");
    if (S.job.state === "running") { setTimeout(pollJob, 1000); return; }
    log(S.job.state === "completed" && S.job.registered && S.job.conclusive === true ? "ok" : "warn", `job ${S.job.id}: ${S.job.state}; ${S.job.registration_note || ""}`);
    (S.job.sweeps || []).forEach(s => log(s.outcome && s.outcome.conclusive ? "info" : "warn", `  ${s.id}: ${s.outcome ? s.outcome.headline : s.status}`));   // M17 OI-86
  }
  function renderJob() {
    const j = S.job, el = $("#p-job"); if (!j) { el.innerHTML = ""; return; }
    // M17 (OI-86): a completed, registered job is "good" only when every sweep outcome is conclusive
    const lvl = j.state === "running" ? "info" : j.state === "completed" && j.registered && j.conclusive === true ? "good" : "serious";   // review C F8: explicit true
    let h = `<h3>Job ${esc(j.id)}</h3><div class="row">${badge(lvl, j.state === "completed" ? OK : "!", j.state)}${j.registered ? badge("serious", "!", "registered - NOT validated") : ""}${j.state !== "running" && j.conclusive !== true ? badge("serious", "!", "NOT CONCLUSIVE") : ""}</div>`;
    h += kv({ run: j.run, elapsed_s: j.elapsed_s, limit_s: j.timeout_s, output: j.out_dir, registration: j.registration_note || "-" });
    if (j.sweeps && j.sweeps.length) h += `<table><tr><th>sweep</th><th>outcome</th><th>status</th><th>critical V [m/s]</th></tr>${j.sweeps.map(s => `<tr><td>${esc(s.id)}</td><td class="small job-outcome" data-conclusive="${s.outcome && s.outcome.conclusive ? 1 : 0}"><b>${esc(s.outcome ? s.outcome.headline : "-")}</b></td><td class="small">${esc(s.status_text || s.status)}</td><td class="n">${s.critical ? f(s.critical.V, 6) : "-"}</td></tr>`).join("")}</table>`;
    h += `<div class="row">${j.state === "running" ? `<button id="p-job-cancel" class="btn danger small">Cancel</button>` : ""}${j.registered ? `<button id="p-job-open" class="btn primary small">Open in Results</button>` : ""}</div>`;
    h += `<pre class="plan small">${esc(j.log_tail || "")}</pre>`;
    el.innerHTML = h;
    if ($("#p-job-cancel")) $("#p-job-cancel").onclick = async () => { try { await api(`/api/jobs/${j.id}/cancel`, {}); log("warn", `cancel requested for job ${j.id}`); } catch (e) { log("error", e.message); } };
    if ($("#p-job-open")) $("#p-job-open").onclick = () => openResults(j);
  }
  async function openResults(j) {
    workspace("results");
    const cat = await window.__gui.reloadCatalog();
    const p = cat.projects.find(x => x.id === j.run);
    if (!p) { log("error", `run ${j.run} is not in the catalogue`); return; }
    const sw = p.sweeps.find(s => s.available);
    await window.__gui.selectProject(j.run, sw ? sw.id : null);
  }

  // ------------------------------------------------------------------------------------------ UI wiring
  function tab(t) { $$("#p-tabs button").forEach(b => b.classList.toggle("on", b.dataset.t === t)); $$("#ws-prep .pane").forEach(p => p.classList.toggle("on", p.dataset.p === t)); }
  $$("#p-tabs button").forEach(b => b.addEventListener("click", () => tab(b.dataset.t)));
  const seg = (id, fn) => $$(`#${id} button`).forEach(b => b.addEventListener("click", () => { $$(`#${id} button`).forEach(x => x.classList.toggle("on", x === b)); fn(b.dataset.v); }));
  seg("p-tool", v => { sc.tool = v; $("#pview").style.cursor = v === "box" ? "crosshair" : "grab"; });
  seg("p-op", v => { sc.op = v; });
  seg("p-style", v => { sc.style = v; sc.draw(); });
  $$("#p-camera button").forEach(b => b.addEventListener("click", () => (b.dataset.c === "fit" ? sc.fit() : sc.preset(b.dataset.c))));
  $$("#p-layers input[data-l]").forEach(el => el.addEventListener("change", () => { sc.layers[el.dataset.l] = el.checked; sc.draw(); }));
  $("#p-clear").addEventListener("click", () => { S.sel.nodes.clear(); S.sel.elems.clear(); S.sel.panel = null; syncSel(); renderSelection(); });
  $("#p-ids").addEventListener("keydown", e => {
    if (e.key !== "Enter" || !S.fem) return;
    const ids = [];
    for (const tok of e.target.value.split(/[,\s]+/).filter(Boolean)) {
      const m = tok.match(/^(\d+)(?:-(\d+))?$/);
      if (!m) { log("error", `ids: cannot read ${JSON.stringify(tok)} (lists and ranges of integers)`); return; }
      const a = +m[1], b = m[2] ? +m[2] : a;
      if (b < a || b - a > 200000) { log("error", `ids: bad range ${tok}`); return; }
      for (let k = a; k <= b; k++) ids.push(k);
    }
    const kind = $("#p-ids-kind").value;
    const known = kind === "nodes" ? ids.filter(i => sc.fem.idIndex.has(i)) : ids.filter(i => sc.fem.elemIndex.has(i));
    if (known.length < ids.length) log("warn", `${ids.length - known.length} of ${ids.length} ${kind} ids are not in the model (ignored): ${ids.filter(i => kind === "nodes" ? !sc.fem.idIndex.has(i) : !sc.fem.elemIndex.has(i)).slice(0, 10).join(", ")}`);
    sc.onPick(kind, known, sc.op);
  });
  $("#p-load").addEventListener("click", () => loadSource(sourceFromSelect()));
  $("#p-mode").addEventListener("change", e => setMode(e.target.value));
  $("#p-scale").addEventListener("input", e => { sc.scale = +e.target.value; sc.draw(); });
  $("#p-phase").addEventListener("input", e => { sc.theta = +e.target.value * Math.PI / 180; $("#p-phase-val").textContent = e.target.value + "°"; sc.draw(); });
  $("#p-colorw").addEventListener("change", e => { sc.colorByW = e.target.checked; sc.draw(); });
  $("#p-aerodisp").addEventListener("change", () => { applyAeroW(); updateModeTag(); sc.draw(); });
  // M14.1: one loop; it rests while the workspace is hidden
  const step = () => { S.raf = 0; if (!S.playing || $("#ws-prep").hidden) return; sc.theta = (sc.theta + 0.12) % (2 * Math.PI); $("#p-phase").value = Math.round(sc.theta * 180 / Math.PI); $("#p-phase-val").textContent = $("#p-phase").value + "°"; sc.draw(); S.raf = requestAnimationFrame(step); };
  const animate = () => { if (!S.raf && S.playing && !$("#ws-prep").hidden) S.raf = requestAnimationFrame(step); };
  $("#p-play").addEventListener("click", () => {
    S.playing = !S.playing; $("#p-play").innerHTML = window.GUI.ui.icon(S.playing ? "pause" : "play"); $("#p-play").classList.toggle("on", S.playing);
    animate();
  });
  $("#p-clip-apply").addEventListener("click", applyClip);
  $("#p-if-kind").addEventListener("change", () => { if ($("#p-if-kind").value === "point_ids" && S.recipe) S.recipe.interface.selection = null; readInterfaceForm(); });
  ["#p-if-nset", "#p-if-pz", "#p-if-pn", "#p-ss-kind", "#p-ss-nset", "#p-ss-pz"].forEach(s => $(s).addEventListener("change", readInterfaceForm));
  $("#p-if-use").addEventListener("click", useSelectionAsInterface);
  $("#p-if-extract").addEventListener("click", extractInterface);
  $("#p-if-show").addEventListener("click", () => { if (S.iface) selectNodes(S.iface, "replace"); });
  $("#p-st-add").addEventListener("click", () => S.recipe && addStation());
  $("#p-build-mesh").addEventListener("click", () => runBuild(["structure", "interface", "geometry"], "build DLM mesh"));
  $("#p-build-cpl").addEventListener("click", () => runBuild(["structure", "interface", "geometry", "coupling"], "build coupling"));
  $("#p-validate").addEventListener("click", () => runBuild(null, "validate & plan"));
  $("#p-an-on").addEventListener("change", e => S.recipe && toggleAnalysis(e.target.checked));
  $("#p-an-g").addEventListener("change", e => { if (S.recipe && S.recipe.analysis) { S.recipe.analysis.damping_g = Number(e.target.value); markDirty(); } });
  $("#p-ack-geom").addEventListener("change", e => { if (S.recipe && S.recipe.analysis) { S.recipe.analysis.acknowledge = Object.assign(S.recipe.analysis.acknowledge || {}, { unverified_dlm_geometry: e.target.checked }); markDirty(); } });
  $("#p-legacy").addEventListener("change", e => { if (S.recipe && S.recipe.analysis) { S.recipe.analysis.reuse_legacy_agard_cache = e.target.checked; markDirty(); } });
  $("#p-save").addEventListener("click", () => save(false));
  $("#p-saveas").addEventListener("click", () => save(true));
  $("#p-new").addEventListener("click", () => { if (S.src) loadSource(S.src); });
  $("#p-open").addEventListener("click", () => openProject($("#p-open-list").value));
  $("#p-imp-create").addEventListener("click", newImport);
  $("#p-fr-suggest").addEventListener("click", suggestFrame);
  $("#p-fr-fromsel").addEventListener("click", selToFrameInputs);
  $("#btn-theme").addEventListener("click", () => sc.draw());
  $("#p-ex-plan").addEventListener("click", showExecPlan);
  $("#p-ex-budget").addEventListener("change", () => { if (S.exec) { S.exec = null; renderExec(); log("info", "budget changed: show the plan again (the authorisation is bound to the budget)"); } });

  // workspace switch
  function workspace(w) {
    $$("#workspace button").forEach(b => b.classList.toggle("on", b.dataset.w === w));
    $("#ws-results").hidden = w !== "results"; $("#ws-prep").hidden = w !== "prep";
    const st = $("#start"); if (st) st.hidden = true;
    if (w === "prep") { boot(); animate(); requestAnimationFrame(() => sc.draw()); }
    else if (window.__gui && window.__gui.vp) { window.__gui.layout(); requestAnimationFrame(() => { window.__gui.vp.draw(); window.__gui.fe.draw(); }); }
    window.GUI.ui.statusCount(); window.GUI.shell.refresh();
  }
  $$("#workspace button").forEach(b => b.addEventListener("click", () => workspace(b.dataset.w)));
  async function openSpec(path) {                // from the results viewer ("open the full FE model")
    workspace("prep");
    await boot();
    $("#p-src").value = "spec:" + path;
    await loadSource({ spec: path });
  }

  // M10.3: toolbar save + keyboard shortcuts (tools/gui docs: user guide section 10)
  $("#tb-save").addEventListener("click", () => { workspace("prep"); window.GUI.ui.step("project"); save(false); });
  Object.assign(window.GUI.ui.actions.prep, {
    fit: () => sc.fit(), iso: () => sc.preset("iso"), top: () => sc.preset("top"), front: () => sc.preset("front"), side: () => sc.preset("side"),
    play: () => $("#p-play").click(),
    clear: () => $("#p-clear").click(),
    mesh: () => $("#p-layers input[data-l='fem']").click(),
    hide: () => {
      if (!S.sel.elems.size) { log("info", "H: select elements first (Element tool or ids + 'elements')"); return; }
      S.sel.elems.forEach(id => sc.hiddenElems.add(id)); log("info", `hidden: ${S.sel.elems.size} element(s) (display only, not part of the project; Shift+H shows all)`);
      S.sel.elems.clear(); syncSel(); renderSelection();
    },
    unhide: () => { const n = sc.hiddenElems.size; sc.hiddenElems.clear(); sc.draw(); if (n) log("info", `${n} hidden element(s) shown again`); },
    save: () => { if (!S.recipe) { log("info", "Ctrl+S: no project loaded"); return; } const a = document.activeElement; save(false).then(() => { if (a && a.isConnected && document.activeElement === document.body) a.focus({ preventScroll: true }); }); },
  });

  // M14.2: the window program asks before it closes (tools/gui/close_guard.py). n numbers the request; the page only answers.
  let req = { n: 0, answer: "" };
  const closeGuard = {
    poll(n, until) {
      if (req.n !== n) {
        if (Date.now() > until) return "stay";         // the page was stuck: the program has asked the user itself meanwhile
        const me = req = { n, answer: "wait", seen: Date.now() };
        resolve("closing").then(ok => {
          if (Date.now() - me.seen > 4000) ok = false;       // nobody waits for this answer any more
          me.answer = ok ? "close" : "stay";
          if (ok) { S.closing = document.body.inert = true; setTimeout(() => { S.closing = document.body.inert = false; }, 8000); }       // no edit between the answer and the end
        }, e => { me.answer = "stay"; log("error", `close: ${e.message}`); });
      }
      if (Date.now() > until) req.answer = "stay"; else req.seen = Date.now();
      return req.answer;
    },
    dirty, resolve, waitMs: 20000,
  };
  window.GUI.closeGuard = closeGuard;
  // reload, and windows that the program cannot ask (browser, --browser edge / chrome / firefox): the browser's own question
  window.addEventListener("beforeunload", e => { commitField(); if (dirty() && !S.closing) { e.preventDefault(); e.returnValue = ""; } });

  window.__prep = { S, sc, dirty, workspace, loadSource, openSpec, selectNodes, selectElems, setRef, addStation, refFromSelection,
                    runBuild, save, openProject, setMode, applyClip, tab, useSelectionAsInterface, extractInterface,
                    readInterfaceForm, toggleAnalysis, renderStations, fillRecipe, suggestFrame, showExecPlan, startExec, pollJob, HELP, boot, log, busy };
})();
