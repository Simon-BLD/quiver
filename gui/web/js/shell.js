/* M14.1 application shell: commands, menu bar, start page, user guide, status hints.
 * ONE table of commands (C): name, key, action, state, reason when it is not available. Menus, [data-cmd] buttons and tests
 * read this table, so an entry cannot show a key that does not exist or do something else than its button. The actions are the
 * existing functions of app.js / post.js / prep.js; nothing here calculates or asks the server for numbers.
 *   key     text of ui.js SHORTCUTS          ws   workspace the action needs (it is shown first)
 *   on()    check mark                        off() "" or the reason why the entry is grey (tooltip and status bar) */
(function (root) {
  "use strict";
  const $ = (s, r) => (r || document).querySelector(s), $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const ui = root.GUI.ui, LS = root.GUI.settings;
  const G = () => root.__gui, P = () => root.__prep, PO = () => root.GUI.post, S = () => G().S;
  const inPrep = () => ui.activeWs() === "prep";

  // ------------------------------------------------------------------------------------------ commands
  const noRes = () => (S().res ? "" : S().loading ? "The result is loading" : "No stored result is loaded for this Mach case");
  const noFe = () => (inPrep() ? (P().S.fem ? "" : "No structural model is loaded") : G().reprEff() === "fe" ? "" : "The full FE mesh is not shown for this run and view");
  const act = (name) => ({ run: () => ui.actions[ui.activeWs()][name](), off: () => (ui.actions[ui.activeWs()][name] ? "" : "Only in the Results workspace") });
  const tab = (name) => ({ ws: "results", run: () => G().tab(name), kind: "radio", on: () => !inPrep() && $(`#tabs [data-t="${name}"]`).classList.contains("on") });
  const step = (name) => ({ ws: "prep", run: () => showStep(name) });
  const pop = (id, prepId) => ({ run: () => openPop(inPrep() && prepId ? prepId : id, !prepId), off: () => (inPrep() && !prepId ? "Only in the Results workspace" : "") });
  const layer = (sel, prepSel) => ({ run: () => $(inPrep() ? prepSel : sel).click(), kind: "check", on: () => $(inPrep() ? prepSel : sel).checked });
  const need3d = () => { if (!G().sceneShown()) G().tab("view3d"); };
  const view = (v) => ({ ws: "results", run: () => { G().setView(v); need3d(); }, kind: "radio", on: () => S().view === v });
  const field = (x) => ({ ws: "results", run: () => PO().exportField(x), off: noRes });
  function openPop(id) { if (!inPrep()) need3d(); ui.togglePop($(`[data-pop="${id}"]`), true); }
  function showStep(name) {                              // the step panel is opened even when it was hidden
    const lay = $("#ws-prep"); if (lay.classList.contains("noleft")) $("#ws-prep [data-panel=left]").click();
    ui.step(name); const d = $(`#ws-prep .steps > details[data-step="${name}"]`); d.scrollIntoView({ block: "nearest" }); $("summary", d).focus({ preventScroll: true });
  }
  async function figure(id, fmt, pane) {                 // the figure is drawn first when its tab was not open yet
    const key = () => `${S().runId}|${S().sweepId}`, k0 = key(); G().tab(pane); const t0 = performance.now();
    while (!$(`#${id} svg`) && key() === k0 && performance.now() - t0 < 15000) await new Promise(r => setTimeout(r, 50));
    if (key() !== k0) { hint("Export stopped: another case was opened before the figure was drawn"); return false; }
    return PO().exportFigure(id, fmt);
  }
  const fig = (id, fmt, pane) => ({ ws: "results", run: () => figure(id, fmt, pane), off: noRes });
  function crit() { const r = S().res; return r ? r.candidates.findIndex(c => c.relevance.startsWith("critical")) : -1; }
  function showField(f) {
    G().S.sel = { kind: "cand", i: crit() }; G().setView("aemode"); need3d();
    const sel = $("#pf-field"); sel.value = f; sel.dispatchEvent(new Event("change"));
  }
  const fieldOff = (k) => () => { const A = PO().state.avail; return noRes() || (crit() < 0 ? "This Mach case has no critical flutter point" : !A ? "Availability is being checked" : A.fields[k].available ? "" : A.fields[k].reason); };

  const C = {
    // File
    start: { label: "Start Page", run: () => startPage(S().catalog, true) },
    new: { label: "New Project", run: newProject },
    open: { label: "Open Project...", ws: "prep", run: () => { showStep("project"); $("#p-open-list").focus(); } },
    example: { label: "Open Example...", run: () => { startPage(S().catalog, true); const e = $("#examples [data-ex]"); if (e) { e.tabIndex = 0; e.focus(); } } },
    save: { label: "Save Project", key: "Ctrl+S", ws: "prep", run: () => P().save(false), off: () => (P().S.recipe ? "" : "No project is loaded in the preprocessor") },
    saveas: { label: "Save Project As...", ws: "prep", run: () => P().save(true), off: () => (P().S.recipe ? "" : "No project is loaded in the preprocessor") },
    exit: { label: "Exit", run: () => root.pywebview.api.quiver_exit(), off: () => (root.GUI.boot.window === "webview" && root.pywebview && root.pywebview.api && root.pywebview.api.quiver_exit ? "" : "Only in the desktop window; close the browser window instead") },
    import: { label: "Import FE Model...", ws: "prep", run: () => { showStep("structure"); $("#p-imp-id").closest("details").open = true; $("#p-imp-id").focus(); } },
    "x-png3d": { label: "3-D View (PNG)", ...field("png3d") }, "x-csv": { label: "Shown Field (CSV)", ...field("csv") }, "x-vtp": { label: "Shown Field (VTK)", ...field("vtp") },
    "x-fe_csv": { label: "FE Nodes (CSV)", ...field("fe_csv") }, "x-fe_vtu": { label: "FE Mesh with Field (VTK)", ...field("fe_vtu") },
    "x-fe_elem": { label: "FE Elements (CSV)", ...field("fe_elem") }, "x-fe_sel": { label: "Selected Nodes (CSV)", ...field("fe_sel") },
    "x-diagnostics": { label: "Diagnostics Table (CSV)", ws: "results", run: () => PO().exportTable("diagnostics"), off: noRes },
    "x-sweepwork": { label: "Sweep Work Table (CSV)", ws: "results", run: () => PO().exportTable("sweep_work"), off: noRes },
    // Edit
    find: { label: "Select by Identifier...", run: () => { if (inPrep()) $("#p-ids").focus(); else { G().inspector(true); $("#find").focus(); } } },
    clear: { label: "Clear Selection", key: "Esc", ...act("clear") },
    hide: { label: "Hide Selected Elements", key: "H", ...act("hide"), off: noFe },
    isolate: { label: "Isolate Selection", key: "I", ...act("isolate") },
    unhide: { label: "Show All Elements", key: "Shift+H", ...act("unhide") },
    prefs: { label: "Preferences...", run: preferences },
    // View
    geom: { label: "Geometry", ...view("geom") }, smode: { label: "Structural Mode", ...view("smode") }, aemode: { label: "Aeroelastic Mode", ...view("aemode") },
    fit: { label: "Fit Model to View", key: "F", ...act("fit") }, iso: { label: "Isometric", key: "1", ...act("iso") }, top: { label: "Top", key: "2", ...act("top") },
    front: { label: "Front (from upstream)", key: "3", ...act("front") }, side: { label: "Root Side", key: "4", ...act("side") }, back: { label: "Back (from downstream)", key: "5", ...act("back") },
    right: { label: "Tip Side", key: "6", ...act("right") }, bottom: { label: "Bottom", key: "7", ...act("bottom") }, orbit: { label: "Orbit about the Selection", key: "O", ...act("orbit") },
    reset: { label: "Reset View", key: "R", ...act("reset") }, persp: { label: "Perspective", key: "P", ...act("persp"), kind: "check", on: () => $("#cam-persp").classList.contains("on") },
    layers: { label: "Layers...", key: "L", ...pop("layers-pop", "p-layers-pop") },
    clip: { label: "Clipping...", ...pop("fe-clip-pop", "p-clip-pop"), off: noFe },
    colours: { label: "Colour Scale...", key: "C", ws: "results", run: () => root.GUI.legendEdit.open() },
    play: { label: "Play Animation", key: "Space", ...act("play"), kind: "check", on: () => (inPrep() ? P().S.playing : S().playing) },
    pin: { label: "Pin View for Comparison", ws: "results", run: () => G().pinView() },
    // Model
    props: { label: "Model Properties", ws: "results", run: () => { G().inspector(true); $("#model-props").scrollIntoView({ block: "nearest" }); } },
    mesh: { label: "FE Mesh", key: "M", ...layer("#layers input[data-fl='fem']", "#p-layers input[data-l='fem']"), off: noFe },
    panels: { label: "DLM Panels", ...layer("#layers input[data-l='aero']", "#p-layers input[data-l='aero']") },
    "fe-prep": { label: "Open FE Model in Preprocessor", run: () => $("#btn-open-fe").click(), off: () => ($("#btn-open-fe") ? "" : "This model has no FE mesh in the project") },
    "s-structure": { label: "1 Structure", ...step("structure") }, "s-frames": { label: "2 Frames", ...step("frames") }, "s-iface": { label: "3 Interface Points", ...step("iface") },
    "s-stations": { label: "4 Stations (LE / TE)", ...step("stations") }, "s-mesh": { label: "5 DLM Mesh", ...step("mesh") }, "s-coupling": { label: "6 Coupling", ...step("coupling") },
    // Analysis
    "s-analysis": { label: "Project: Flight States, Validate & Plan (7)", ...step("analysis") }, "s-project": { label: "Project Properties (8)", ...step("project") },
    "s-exec": { label: "Project: Execute (9)", ...step("exec") },
    run: { label: "Plan & Run the Stored Case", ...tab("run") }, coupling: { label: "Coupling Check", ...tab("coupling") }, prov: { label: "Provenance", ...tab("prov") },
    // Results
    plots: { label: "Flutter Plots (V-g, V-f)", key: "G", ...tab("results") }, tables: { label: "Results Tables", ...tab("tables") }, locus: { label: "Root Locus", key: "Shift+G", ...tab("rl") },
    part: { label: "Modal Participation", ...tab("mode") }, diag: { label: "Diagnostics", ...tab("diag") }, gaf: { label: "Generalised Aerodynamic Forces (GAF)", ...tab("gaf") },
    compare: { label: "Compare Mach Numbers and Models", ...tab("compare") }, fields: { label: "Fields & Export", ...tab("fields") },
    dcp: { label: "Show Pressure of the Flutter Mode", ws: "results", run: () => showField("dcp"), off: fieldOff("P3") },
    work: { label: "Show Aerodynamic Work", ws: "results", run: () => showField("work"), off: fieldOff("P4a") },
    // Window
    view3d: { label: "3-D View", key: "V", ...tab("view3d") },
    results: { label: "Results Workspace", run: () => P().workspace("results"), kind: "radio", on: () => !inPrep() }, prep: { label: "Preprocessor Workspace", run: () => P().workspace("prep"), kind: "radio", on: inPrep },
    split: { label: "Split View", key: "X", ws: "results", run: () => G().setSplit(!S().split), kind: "check", on: () => S().split },
    explorer: { label: "Explorer", key: "E", run: () => $(`#ws-${ui.activeWs()} [data-panel=left]`).click(), kind: "check", on: () => !$(`#ws-${ui.activeWs()}`).classList.contains("noleft") },
    inspector: { label: "Inspector", key: "N", run: () => (inPrep() ? $("#ws-prep [data-panel=right]").click() : G().inspector()), kind: "check", on: () => (inPrep() ? !$("#ws-prep").classList.contains("noright") : $("#ws-results").classList.contains("insp")) },
    messages: { label: "Messages", run: () => ui.messages(), kind: "check", on: () => !$(`#ws-${ui.activeWs()}`).classList.contains("console-min") },
    layout: { label: "Restore Default Layout", run: defaultLayout },
    // Help
    guide: { label: "User Guide", key: "F1", run: guide }, keys: { label: "Keyboard Shortcuts", key: "?", run: ui.showShortcuts },
    status: { label: "Status & Limitations", run: () => { G().showStatus(); setTimeout(() => { const h = $("#status-scope"); if (h) h.scrollIntoView(); }, 0); }, off: () => (S().catalog ? "" : "The catalogue is not loaded") },
    about: { label: "About Quiver", run: () => G().showStatus(), off: () => (S().catalog ? "" : "The catalogue is not loaded") },
    diagreport: { label: "Diagnostics Report...", run: () => root.GUI.diagnostics.show() },
  };
  for (const [id, n, pane] of [["plot-vg", "Damping Plot", "results"], ["plot-vf", "Frequency Plot V-f", "results"], ["dg-rl", "Root Locus", "rl"],
    ["dg-part", "Participation along V", "diag"], ["dg-pair-plot", "Branch Pair", "diag"], ["dg-work", "Generalised Work along V", "diag"]])
    for (const f of ["svg", "png"]) C[`x-${id}-${f}`] = { label: `${n} (${f.toUpperCase()})`, ...fig(id, f, pane) };

  // ------------------------------------------------------------------------------------------ menus
  const sub = (label, items, off) => ({ label, sub: items, off });
  const radio = (opts, value, set) => opts.map(([v, label, off]) => ({ label, kind: "radio", on: () => value() === v, run: () => set(v), off: off || "" }));
  const pick = (sel) => (v) => { const e = $(sel); e.value = v; e.dispatchEvent(new Event("change")); };
  const segment = (sel) => (v) => $(`${sel} [data-v="${v}"]`).click();
  const MENUS = [
    ["File", () => ["start", "new", "open", "example", sub("Recent", recentItems, () => (recents().length ? "" : "Nothing was opened yet")), "-", "save", "saveas", "import", "-",
      sub("Export", () => ["x-png3d", "-", "x-csv", "x-vtp", "-", "x-fe_csv", "x-fe_elem", "x-fe_sel", "x-fe_vtu", "-", sub("Figures", () => ["plot-vg", "plot-vf", "dg-rl", "dg-part", "dg-pair-plot", "dg-work"].flatMap(i => [`x-${i}-svg`, `x-${i}-png`])), "-", "x-diagnostics", "x-sweepwork"]), "-", "exit"]],
    ["Edit", () => ["find", "clear", "-", "hide", "isolate", "unhide", "-", "prefs"]],
    ["View", () => ["geom", "smode", "aemode", "-",
      sub("Representation", () => radio([["fe", "Full FE Mesh", G().FE.model ? "" : "No FE mesh is linked to this run"], ["iface", "Interface Points + Display Surface"]], () => S().repr, pick("#repr-sel")), () => (inPrep() ? "Only in the Results workspace" : "")),
      sub("Camera", () => ["fit", "iso", "top", "bottom", "front", "back", "side", "right", "-", "orbit", "reset"]), "persp",
      sub("Display Style", () => radio([["surface", "Surface"], ["wireframe", "Wireframe"], ["transparent", "Transparent"]], () => (inPrep() ? P().sc.style : G().fe.style), segment(inPrep() ? "#p-style" : "#fe-style")), noFe),
      "layers", "clip", "colours", "-", "play", "pin", "-",
      sub("Renderer", () => radio([["auto", "Automatic"], ["webgl2", "WebGL2"], ["canvas2d", "Canvas 2D"]], () => root.GUI.render.preference(), pick("#renderer-sel")))]],
    ["Model", () => ["props", sub("Structural Modes", modeItems, () => (inPrep() ? "Only in the Results workspace" : S().geom ? "" : "No model is loaded")), "mesh", "panels", "fe-prep", "-", "s-structure", "s-frames", "s-iface", "s-stations", "s-mesh", "s-coupling"]],
    ["Analysis", () => [sub("Stored Case", caseItems, () => (S().catalog ? "" : "The catalogue is not loaded")), "run", "-", "s-analysis", "s-project", "s-exec", "-", "coupling", "prov"]],
    ["Results", () => ["plots", "locus", "tables", "-", "part", "diag", "gaf", "compare", "-", "dcp", "work", "-", "fields"]],
    ["Window", () => ["view3d", "split", "-", "results", "prep", "-", "explorer", "inspector", "messages", "-", "layout"]],
    ["Help", () => ["guide", "keys", "-", "status", "about", "-", "diagreport"]],
  ];
  const modeItems = () => S().geom.modes.mode_id.map((m, i) => ({ label: `Mode ${m} - ${(+S().geom.modes.freq_hz[i]).toPrecision(4)} Hz`, kind: "radio", on: () => S().view === "smode" && S().modeIdx === i, run: () => { pick("#mode-sel")(String(i)); need3d(); } }));
  const caseName = (p) => (p.model ? "AGARD 445.6 - " + p.model : p.id.replace(/_/g, " "));
  const caseItems = () => S().catalog.projects.map(p => ({ label: caseName(p), sub: () => p.sweeps.map(s => ({ label: s.available ? `M ${s.mach} (${s.classification.class.replace("benchmark_", "").replace(/_/g, " ")})` : s.id, kind: "radio",
    on: () => S().runId === p.id && S().sweepId === s.id, off: s.available ? "" : "No stored result", run: () => openCase(p.id, s.id) })) }));

  const reason = (c) => (typeof c.off === "function" ? c.off() : c.off) || "";
  const get = (x) => (typeof x === "string" ? Object.assign({ id: x }, C[x]) : x);
  async function exec(c) {
    const why = reason(c); if (why) { hint(`${c.label}: ${why}`); return false; }
    if (c.id !== "start" && c.id !== "example" && c.id !== "guide" && c.id !== "keys" && c.id !== "status" && c.id !== "about" && c.id !== "prefs" && c.id !== "exit") $("#start").hidden = true;
    if (c.ws && c.ws !== ui.activeWs()) { P().workspace(c.ws); if (c.ws === "prep") await P().boot(); }
    try { await c.run(); } catch (e) { G().log("error", `${c.label}: ${e.message}`); }
    refresh(); return true;
  }
  const run = (id) => exec(get(id));

  const stack = [];                                      // open menus, outermost first: {el, from}
  let onClose = null, bar = null;                        // bar: the menu-bar button of the open menu
  function closeMenus(refocus) {
    while (stack.length) stack.pop().el.remove();
    if (bar) { bar.setAttribute("aria-expanded", "false"); bar.classList.remove("on"); }
    const f = onClose, b = bar; onClose = null; bar = null; hint("");
    if (refocus) { if (f) f(); else if (b) b.focus(); }
  }
  function closeTo(n) { while (stack.length > n) stack.pop().el.remove(); }
  function show(items, x, y, from, alignRight) {
    const el = document.createElement("div"); el.className = "menu"; el.setAttribute("role", "menu");
    items.map(get).forEach((c, i) => {
      if (c === "-" || items[i] === "-") { const s = document.createElement("div"); s.className = "msep"; s.setAttribute("role", "separator"); el.appendChild(s); return; }
      const b = document.createElement("button"), why = reason(c), on = c.kind ? !!c.on() : null;
      b.className = "mi"; b.tabIndex = -1; b.setAttribute("role", c.kind === "check" ? "menuitemcheckbox" : c.kind === "radio" ? "menuitemradio" : "menuitem");
      if (c.id) b.dataset.item = c.id; if (on != null) b.setAttribute("aria-checked", String(on));
      if (why) { b.setAttribute("aria-disabled", "true"); b.title = why; b.setAttribute("aria-description", why); }
      if (c.sub) { b.setAttribute("aria-haspopup", "true"); b.setAttribute("aria-expanded", "false"); }
      b.innerHTML = `<span class="ck">${on ? "&#10003;" : ""}</span><span class="ml">${esc(c.label)}</span><span class="mk">${c.sub ? "&#9656;" : c.key ? `<kbd>${esc(c.key)}</kbd>` : ""}</span>`;
      const opensub = (focus) => { if (reason(c)) return; const d = depth(el); closeTo(d + 1); b.setAttribute("aria-expanded", "true"); const r = b.getBoundingClientRect(); show(c.sub(), r.right - 2, r.top - 5, b, r.left + 2); if (focus) focusItem(stack[stack.length - 1].el, 0); };
      b._sub = c.sub ? opensub : null;
      b.addEventListener("click", e => { e.stopPropagation(); if (reason(c)) { hint(`${c.label}: ${reason(c)}`); return; } if (c.sub) { opensub(e.detail === 0); return; } closeMenus(true); exec(c); });
      b.addEventListener("pointerenter", () => { b.focus({ preventScroll: true }); const d = depth(el); $$("[aria-expanded=true]", el).forEach(x => x.setAttribute("aria-expanded", "false")); closeTo(d + 1); if (c.sub) opensub(false); });
      b.addEventListener("focus", () => hint(why ? `${c.label}: ${why}` : ""));
      el.appendChild(b);
    });
    document.body.appendChild(el); stack.push({ el, from });
    const w = el.offsetWidth, W = innerWidth - 6, H = innerHeight - 6; if (x + w > W) x = alignRight != null ? alignRight - w : W - w;
    el.style.left = Math.max(6, x) + "px"; const h = Math.min(el.offsetHeight, H - 6); el.style.top = Math.max(6, Math.min(y, H - h)) + "px"; el.style.maxHeight = (H - Math.max(6, Math.min(y, H - h))) + "px";
    el.addEventListener("keydown", menuKey);
    return el;
  }
  const depth = (el) => stack.findIndex(s => s.el === el);
  const rows = (el) => $$(".mi", el);
  function focusItem(el, i) { const L = rows(el); if (L.length) L[(i + L.length) % L.length].focus(); }
  function menuKey(e) {
    const el = e.currentTarget, L = rows(el), i = L.indexOf(document.activeElement), d = depth(el); let used = true;
    const back = () => { const f = stack[d].from; closeTo(d); if (f) { f.setAttribute("aria-expanded", "false"); f.focus(); } };
    if (e.key === "ArrowDown") focusItem(el, i + 1); else if (e.key === "ArrowUp") focusItem(el, i - 1);
    else if (e.key === "Home") focusItem(el, 0); else if (e.key === "End") focusItem(el, L.length - 1);
    else if (e.key === "ArrowRight") { if (i >= 0 && L[i]._sub) L[i]._sub(true); else if (bar) nextMenu(1); }
    else if (e.key === "ArrowLeft") { if (d > 0) back(); else if (bar) nextMenu(-1); }
    else if (e.key === "Escape") { if (d > 0) back(); else closeMenus(true); }
    else if (e.key === "Tab") closeMenus(true);
    else if (e.key.length === 1 && /\S/.test(e.key) && !e.ctrlKey && !e.altKey) { const q = e.key.toLowerCase(), n = L.slice(i + 1).concat(L.slice(0, i + 1)).find(b => $(".ml", b).textContent.toLowerCase().startsWith(q)); if (n) n.focus(); }
    else used = e.key === "F10" ? (closeMenus(true), true) : false;
    if (used) { e.preventDefault(); e.stopPropagation(); }
  }
  function openMenu(b, focus) {
    closeMenus(false); ui.closeAll(); bar = b; b.setAttribute("aria-expanded", "true"); b.classList.add("on");
    const r = b.getBoundingClientRect(), m = show(MENUS[+b.dataset.menu][1](), r.left, r.bottom + 1, null); if (focus) focusItem(m, 0);
  }
  function nextMenu(d) { const L = $$("#menubar button"), i = L.indexOf(bar || document.activeElement), b = L[(i + d + L.length) % L.length], open = !!stack.length; if (open) openMenu(b, true); L.forEach(x => { x.tabIndex = x === b ? 0 : -1; }); if (!open) b.focus(); }
  function popupMenu(items, x, y, done) { closeMenus(false); onClose = done || null; focusItem(show(items, x, y, null), 0); }
  function menubar() {
    const nav = $("#menubar");
    nav.innerHTML = MENUS.map((m, i) => `<button role="menuitem" aria-haspopup="true" aria-expanded="false" data-menu="${i}" tabindex="${i ? -1 : 0}">${m[0]}</button>`).join("");
    nav.addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; e.stopPropagation(); if (bar === b) closeMenus(true); else openMenu(b, e.detail === 0); });
    $$("button", nav).forEach(b => b.addEventListener("pointerenter", () => { if (bar && bar !== b) openMenu(b, false); }));
    nav.addEventListener("keydown", e => {
      const b = e.target.closest("button"); if (!b) return; let used = true;
      if (e.key === "ArrowRight") nextMenu(1); else if (e.key === "ArrowLeft") nextMenu(-1); else if (e.key === "ArrowDown") { if (bar === b && stack.length) focusItem(stack[0].el, 0); else openMenu(b, true); }
      else if (e.key === "Escape" || e.key === "F10") { if (stack.length) closeMenus(true); else { b.blur(); if (before && before.isConnected) before.focus(); } } else used = false;
      if (used) { e.preventDefault(); e.stopPropagation(); }
    });
    document.addEventListener("pointerdown", e => { if (stack.length && !e.target.closest(".menu, #menubar")) closeMenus(false); }, true);
    window.addEventListener("resize", () => { if (stack.length) closeMenus(false); });
    window.addEventListener("blur", () => { if (stack.length) closeMenus(false); });
  }
  let before = null;                                     // F10: where the focus was

  // ------------------------------------------------------------------------------------------ status bar
  let timer = null;
  function hint(t) { const b = $("#sb-hint"); clearTimeout(timer); b.textContent = t || ""; b.title = t || ""; if (t && !stack.length) timer = setTimeout(() => { b.textContent = ""; }, 12000); }
  function refresh() {
    const d = P() && P().dirty(), id = P() && P().S.recipe ? P().S.recipe.id : "", t = d ? `Project ${id}: not saved` : "", b = $("#sb-dirty");
    if (b.textContent !== t) { b.textContent = t; b.title = t ? "The preprocessor project has changes that are not saved (File > Save Project). Quiver asks before they are lost." : ""; }
    const ex = $("#ws-prep [data-panel=left]"); if (ex) ex.setAttribute("aria-pressed", String(!$("#ws-prep").classList.contains("noleft")));
  }
  async function copy(t) { try { await navigator.clipboard.writeText(t); hint(`copied: ${t}`); } catch (e) { hint(`not copied (${e.message}): ${t}`); } }

  // ------------------------------------------------------------------------------------------ start page and recent cases
  function recents() { try { const a = JSON.parse(LS.get("aw.recent") || "[]"); return Array.isArray(a) ? a.filter(x => x && (x.run || x.project)) : []; } catch (e) { return []; } }
  const known = (cat) => recents().filter(x => x.project || (cat && cat.projects.some(p => p.id === x.run && p.sweeps.some(s => s.id === x.sweep && s.available))));
  function remember(x) { const k = JSON.stringify(x), a = recents().filter(y => JSON.stringify(y) !== k); a.unshift(x); LS.set("aw.recent", JSON.stringify(a.slice(0, 8))); }
  function opened(run, sweep) { if ($("#start").hidden) remember({ run, sweep }); }       // the case behind the start page was not chosen by the user
  function openedProject(path) { if (path) remember({ project: path }); }
  const lastCase = (cat) => known(cat).find(x => x.run) || null;
  function openCase(runId, sweep) { $("#start").hidden = true; if (inPrep()) P().workspace("results"); return G().selectProject(runId, sweep); }
  function recentItems() {
    const cat = S().catalog;
    return known(cat).map(x => x.project ? { label: `Project ${x.project.replace(/\/project\.json$/, "").split("/").pop()}`, run: async () => { $("#start").hidden = true; P().workspace("prep"); await P().boot(); P().openProject(x.project); } } :
      { label: `${caseName(cat.projects.find(p => p.id === x.run))} - M ${cat.projects.find(p => p.id === x.run).sweeps.find(s => s.id === x.sweep).mach}`, run: () => openCase(x.run, x.sweep) });
  }
  function startPage(cat, force) {
    const box = $("#start"), L = recentItems2(cat), rec = $("#start-recent");
    $("#start-skip").checked = LS.get("aw.start") === "last";
    rec.innerHTML = L.length ? L.map((x, i) => `<button class="node" data-i="${i}">${ui.icon(x.p ? "open" : "case")}<span class="nm">${esc(x.label)}</span></button>`).join("") : `<div class="muted small">No analysis was opened yet.</div>`;
    $$("button", rec).forEach(b => b.addEventListener("click", () => L[+b.dataset.i].run()));
    if (!force && LS.get("aw.start") === "last") return;
    const lc = force ? { run: S().runId, sweep: S().sweepId } : lastCase(cat), p = cat && cat.projects.find(q => q.id === (lc && lc.run ? lc.run : "agard445_6_R"));
    $("#start-close").textContent = force && inPrep() ? "Back to the Preprocessor" : p ? `Continue with ${caseName(p)}` : "Continue"; box.hidden = false; $("#start-close").focus({ preventScroll: true });
  }
  function recentItems2(cat) { if (!cat) return []; return recentItems().map((x, i) => Object.assign(x, { p: !!known(cat)[i].project })); }

  async function newProject() {
    P().workspace("prep"); await P().boot();
    if (P().S.src) { $("#p-new").click(); return; }
    showStep("structure"); $("#p-src").focus(); hint("New project: choose a structural model and press Load. The project starts on this model.");
  }
  function defaultLayout() {
    ["aw.split", "aw.insp", "aw.ws-results.noleft", "aw.ws-results.noright", "aw.ws-prep.noleft", "aw.ws-prep.noright", "aw.w--side", "aw.w--right", "aw.w--prep-right", "agard-gui-prep-side"].forEach(k => LS.remove(k));
    for (const [id, v] of [["#ws-results", "--side"], ["#ws-results", "--right"], ["#ws-prep", "--prep-right"], ["#ws-prep", "--prep-side"]]) $(id).style.removeProperty(v);
    for (const b of $$("[data-panel]")) if (b.id !== "btn-split") { $(`#${b.dataset.ws}`).classList.remove(b.dataset.panel === "left" ? "noleft" : "noright"); b.classList.add("on"); }
    G().inspector(false, true); ui.messages(false); LS.remove("aw.messages"); G().setSplit(null); hint("default layout restored");
  }
  function preferences() {
    const R = root.GUI.render, dark = document.documentElement.dataset.theme !== "light";
    $("#modal-title").textContent = "Preferences";
    $("#modal-body").innerHTML = `<table class="prefs"><tr><td>Theme</td><td><select id="pr-theme"><option value="dark">dark</option><option value="light">light</option></select></td></tr>
      <tr><td>At the start</td><td><select id="pr-start"><option value="page">show the start page</option><option value="last">open the last analysis directly</option></select></td></tr>
      <tr><td>Damping in the flutter plots</td><td><select id="pr-damp"><option value="g">g (stored value)</option><option value="zeta">damping ratio</option></select></td></tr>
      <tr><td>3-D renderer</td><td><select id="pr-render"><option value="auto">Automatic</option><option value="webgl2">WebGL2</option><option value="canvas2d">Canvas 2D</option></select></td></tr>
      <tr><td>Layout</td><td><button id="pr-layout" class="btn small">Restore default layout</button></td></tr></table>
      <p class="muted small">Display settings only. They change no stored result.</p>`;
    $("#pr-theme").value = dark ? "dark" : "light"; $("#pr-start").value = LS.get("aw.start") === "last" ? "last" : "page"; $("#pr-damp").value = S().damp; $("#pr-render").value = R.preference();
    $("#pr-theme").onchange = () => $("#btn-theme").click(); $("#pr-start").onchange = e => LS.set("aw.start", e.target.value);
    $("#pr-damp").onchange = e => pick("#damp-sel")(e.target.value); $("#pr-render").onchange = e => pick("#renderer-sel")(e.target.value); $("#pr-layout").onclick = defaultLayout;
    $("#modal").hidden = false;
  }

  // ------------------------------------------------------------------------------------------ user guide (docs/gui/user_guide.md, shipped with the program)
  const slug = (t) => t.toLowerCase().replace(/[^\p{L}\p{N}\s_-]/gu, "").trim().replace(/\s/g, "-");
  function inline(t) {
    const code = []; t = t.replace(/`([^`]+)`/g, (_, c) => { code.push(c); return `\u0001${code.length - 1}\u0001`; });
    t = esc(t).replace(/!\[([^\]]*)\]\([^)]*\)/g, "<span class='muted'>[figure: $1]</span>").replace(/\[([^\]]+)\]\((#[^)\s]+)\)/g, '<a href="$2">$1</a>').replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
      .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>").replace(/(^|[\s(])\*([^*\s][^*]*)\*/g, "$1<i>$2</i>");
    return t.replace(/\u0001(\d+)\u0001/g, (_, i) => `<code>${esc(code[+i])}</code>`);
  }
  function markdown(src) {
    const L = src.replace(/\r/g, "").split("\n"), out = []; let i = 0;
    const special = (l) => /^(#{1,6} |```|\||\s*[*-] |\s*\d+\. |>|\s*$)/.test(l);
    while (i < L.length) {
      const l = L[i]; let m;
      if (!l.trim()) { i++; continue; }
      if (l.startsWith("```")) { const b = []; i++; while (i < L.length && !L[i].startsWith("```")) b.push(L[i++]); i++; out.push(`<pre class="plan">${esc(b.join("\n"))}</pre>`); continue; }
      if ((m = l.match(/^(#{1,6}) (.*)/))) { const n = Math.min(4, m[1].length + 1); out.push(`<h${n} id="g-${esc(slug(m[2]))}">${inline(m[2])}</h${n}>`); i++; continue; }
      if (l.startsWith("|")) {
        const t = []; while (i < L.length && L[i].startsWith("|")) t.push(L[i++]);
        const cells = (r) => r.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/).map(c => inline(c.trim().replace(/\\\|/g, "|")));
        out.push(`<table>${t.filter((_, k) => k !== 1).map((r, k) => `<tr>${cells(r).map(c => (k ? `<td>${c}</td>` : `<th>${c}</th>`)).join("")}</tr>`).join("")}</table>`); continue;
      }
      if (/^\s*([*-]|\d+\.) /.test(l)) {
        const tag = /^\s*\d/.test(l) ? "ol" : "ul", it = [];
        while (i < L.length && (/^\s*([*-]|\d+\.) /.test(L[i]) || (/^\s{2,}\S/.test(L[i]) && it.length))) { if (/^\s*([*-]|\d+\.) /.test(L[i])) it.push(L[i].replace(/^\s*([*-]|\d+\.) /, "")); else it[it.length - 1] += " " + L[i].trim(); i++; }
        out.push(`<${tag}>${it.map(x => `<li>${inline(x)}</li>`).join("")}</${tag}>`); continue;
      }
      if (l.startsWith(">")) { out.push(`<blockquote>${inline(l.replace(/^>\s?/, ""))}</blockquote>`); i++; continue; }
      const p = []; while (i < L.length && (!special(L[i]) || !p.length)) p.push(L[i++]); out.push(`<p>${inline(p.join(" "))}</p>`);
    }
    return out.join("\n");
  }
  async function guide() {
    $("#modal-title").textContent = "User Guide"; $("#modal-body").innerHTML = `<p class="muted">loading ...</p>`; $("#modal").hidden = false;
    try {
      const d = await G().api("/api/docs/user_guide"), b = $("#modal-body"); if ($("#modal-title").textContent !== "User Guide") return;
      b.innerHTML = `<div class="guide">${markdown(d.text)}</div>`;
      const heads = $$(".guide h3", b); const toc = document.createElement("nav"); toc.className = "toc"; toc.setAttribute("aria-label", "Contents");
      toc.innerHTML = heads.map(h => `<a href="#${h.id.slice(2)}">${esc(h.textContent)}</a>`).join(""); b.prepend(toc);
      b.onclick = (e) => { const a = e.target.closest("a[href^='#']"); if (!a) return; e.preventDefault(); const h = document.getElementById("g-" + decodeURIComponent(a.getAttribute("href").slice(1))); if (h) h.scrollIntoView(); };
    } catch (e) { $("#modal-body").innerHTML = `<p class="warn">The user guide could not be read: ${esc(e.message)}</p>`; }
  }

  // ------------------------------------------------------------------------------------------ boot
  function init() {
    Object.assign(ui.actions.global, { plots: () => run("plots"), locus: () => run("locus"), view3d: () => run("view3d"), split: () => run("split"), explorer: () => run("explorer"),
      inspector: () => run("inspector"), colours: () => run("colours"), guide: () => run("guide"), menu: () => { before = document.activeElement; $("#menubar button[tabindex='0']").focus(); } });
    document.addEventListener("click", e => { const b = e.target.closest && e.target.closest("[data-cmd]"); if (b) run(b.dataset.cmd); });
    $("#start-close").addEventListener("click", () => { $("#start").hidden = true; const s = S(); if (s.res && !inPrep()) remember({ run: s.runId, sweep: s.sweepId }); });
    $("#start-skip").addEventListener("change", e => LS.set("aw.start", e.target.checked ? "last" : "page"));
    $("#start").addEventListener("keydown", e => { if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); $("#start-close").click(); } });
    $$("button[title]").forEach(b => { if (!b.textContent.trim() && !b.hasAttribute("aria-label")) b.setAttribute("aria-label", b.title.split(/[:(]/)[0].trim()); });
    $$(".toolbar button, .tabrow .ib").forEach(b => { if (b.classList.contains("on") && b.closest(".seg")) b.setAttribute("aria-pressed", "true"); });
    document.addEventListener("click", () => setTimeout(pressed, 0)); pressed();
    refresh(); ui.statusCount();
  }
  function pressed() { $$(".seg:not([role=tablist]) button, [data-panel], [data-pop]").forEach(b => { const v = String(b.classList.contains("on")); if (b.getAttribute("aria-pressed") !== v) b.setAttribute("aria-pressed", v); }); }

  menubar();
  root.GUI.shell = { C, MENUS, get, reason, run, init, hint, refresh, copy, popupMenu, closeMenus, menuOpen: () => stack.length > 0, startPage, opened, openedProject, lastCase, recents, openCase, need3d, markdown };
})(window);
