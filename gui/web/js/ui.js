/* M10.3 application shell (display only; no numbers, no API calls):
 *   icons        GUI.icon(name): the inline SVG sprite of index.html (project-authored, no third-party assets)
 *   popovers     [data-pop] buttons open the element with that id; Esc / outside click closes it
 *   layers       checkboxes inside .pop.layers keep their state in the settings ("aw.layer.<pop id>.<name>")
 *   consoles     level filter (all / warn+error / error), collapse, message counters, job status line
 *   panels       collapse left / right panels; drag the right panel edge; responsive defaults
 *   workflow     preprocessor steps as an exclusive accordion + breadcrumb (progressive disclosure)
 *   shortcuts    a small documented key map, never active while typing in a form field (SHORTCUTS below)
 *   M14.1        menus and commands are in shell.js; popovers and dialogs give the focus back to the control that opened them
 * The workspaces register their actions in GUI.ui.actions.results / .prep (app.js, prep.js). */
(function (root) {
  "use strict";
  const $ = (s, r) => (r || document).querySelector(s), $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
  const LS = root.GUI.settings;                                      // settings.js: workspace file (desktop) or localStorage
  const icon = (name) => `<svg class="ic" aria-hidden="true"><use href="#i-${name}"></use></svg>`;

  // ------------------------------------------------------------------------------------------ shortcuts
  // key -> [description, action name]; actions are looked up in the active workspace (results | prep)
  const SHORTCUTS = [
    ["F", "Fit the model to the viewport", "fit"],
    ["1", "Isometric view", "iso"], ["2", "Top view (x-y plane)", "top"], ["3", "Front view (along x)", "front"],
    ["4", "Root / side view (along y)", "side"],
    ["5", "Back view (from downstream, +x)", "back"], ["6", "Tip view (from +y)", "right"], ["7", "Bottom view (from -z)", "bottom"],
    ["P", "Perspective / orthographic projection", "persp"], ["O", "Orbit about the selected entity", "orbit"], ["R", "Reset the view", "reset"],
    ["I", "Isolate the selected FE element / DLM panel (Shift+H restores)", "isolate"],
    ["Space", "Play / pause the mode animation", "play"],
    ["Esc", "Close a popover or dialog; otherwise clear the selection", "clear"],
    ["H", "Hide the selected elements (FE mesh, display only)", "hide"],
    ["Shift+H", "Show all hidden elements", "unhide"],
    ["L", "Open / close the layer menu", "layers"],
    ["G", "Flutter plots (V-g, V-f)", "plots"], ["Shift+G", "Root locus", "locus"], ["V", "3-D view", "view3d"],
    ["X", "Split view: 3-D view and the selected tab side by side", "split"],
    ["E", "Show / hide the explorer (Preprocessor: the steps)", "explorer"], ["N", "Show / hide the inspector (Preprocessor: the properties)", "inspector"],
    ["C", "Colour scale editor", "colours"], ["M", "FE mesh on / off", "mesh"],
    ["Ctrl+S", "Save the project (Preprocessor; in Results the browser's 'save page' is suppressed)", "save"],
    ["F1", "User guide", "guide"], ["F10", "Main menu (arrow keys, Enter, Esc)", "menu"],
    ["?", "This shortcut reference", "help"],
  ];
  const actions = { results: {}, prep: {}, global: {} };                 // global: both workspaces
  function activeWs() { const p = $("#ws-prep"); return p && !p.hidden ? "prep" : "results"; }
  function typing(t) {
    if (!t || !t.tagName) return false;
    if (t.isContentEditable) return true;
    const tag = t.tagName;
    if (tag === "TEXTAREA" || tag === "SELECT") return true;
    if (tag === "INPUT") return !["checkbox", "radio", "button", "submit", "reset", "range", "color", "file"].includes((t.type || "text").toLowerCase());
    return false;
  }
  function keyName(e) {
    if (e.key === " " || e.code === "Space") return "Space";
    if (e.key === "Escape") return "Esc";
    if ((e.ctrlKey || e.metaKey) && !e.altKey && (e.key === "s" || e.key === "S")) return "Ctrl+S";
    if (e.ctrlKey || e.metaKey || e.altKey) return null;              // browser / OS combinations are never taken
    if (e.key === "?") return "?";
    if (e.key === "F1" || e.key === "F10") return e.shiftKey ? null : e.key;
    const k = e.key.length === 1 ? e.key.toUpperCase() : null;
    return k && e.shiftKey ? (/[A-Z]/.test(k) ? "Shift+" + k : null) : k;
  }
  function onKey(e) {
    if (e.defaultPrevented || e.isComposing) return;
    const k = keyName(e); if (!k) return;
    if (k === "Esc" && e.target.closest && e.target.closest(".pop, .modal") && closeTop()) { e.preventDefault(); return; }       // M14.1: also from a field of it
    if (root.GUI.shell.menuOpen()) {                                 // M14.1: an open menu takes the keys (shell.js); nothing happens behind it
      if (k === "Esc") root.GUI.shell.closeMenus(true);
      if (k === "Esc" || k === "Ctrl+S") e.preventDefault();
      return;
    }
    if (typing(e.target) && k !== "Ctrl+S") return;                  // never while typing (Esc included: the field keeps it); M14.2: Ctrl+S saves from a field too
    if (k === "Space" && e.target && (/^(BUTTON|SUMMARY|A|INPUT)$/.test(e.target.tagName) || e.target.closest("[role=tree], [role=menu]"))) return;   // native activation
    if (k === "Esc") { if (closeTop()) { e.preventDefault(); return; } }
    const def = SHORTCUTS.find(s => s[0] === k); if (!def) return;
    const name = def[2], m = $("#modal"), start = $("#start");
    if (m && !m.hidden || start && !start.hidden && !["help", "guide", "menu"].includes(name)) { if (name === "save") e.preventDefault(); return; }      // a dialog or the start page: nothing happens behind it
    if (name === "help") { e.preventDefault(); showShortcuts(); return; }
    if (name === "layers") { const b = $(`#${activeWs() === "prep" ? "ws-prep" : "ws-results"} [data-pop$="layers-pop"]`); if (b) { e.preventDefault(); togglePop(b); } return; }
    const fn = actions[activeWs()][name] || actions.global[name];
    if (name === "save") e.preventDefault();                         // Ctrl+S: never the browser's "save page"
    if (!fn) return;
    if (name !== "save") e.preventDefault();
    try { fn(); } catch (err) { root.__guiErrors && root.__guiErrors.push("shortcut " + k + ": " + err.message); }
    ui.lastShortcut = { key: k, action: name, ws: activeWs() };
  }
  document.addEventListener("keydown", e => {                        // M14.2: Tab stays inside an open dialog
    const m = $("#modal"); if (e.key !== "Tab" || !m || m.hidden || root.GUI.asking()) return;
    const L = $$("button, input, select, summary, a[href], [tabindex='0']", m).filter(x => !x.disabled && x.offsetParent !== null), i = L.indexOf(document.activeElement), n = i + (e.shiftKey ? -1 : 1);
    if (L.length && (i < 0 || n < 0 || n >= L.length)) { e.preventDefault(); L[i < 0 ? 0 : (n + L.length) % L.length].focus(); }
  }, true);
  function showShortcuts() {
    const m = $("#modal"); if (!m) return;
    $("#modal-title").textContent = "Keyboard shortcuts";
    $("#modal-body").innerHTML = `<p class="muted">Active only when no text, number or list field has the focus (typing is never intercepted); Ctrl+S also saves from a field.
      Browser and operating-system combinations (Ctrl+W, Ctrl+T, Alt+..., F5, F11, ...) are not used.</p>
      <table class="keys"><tr><th>Key</th><th>Action</th><th>Results</th><th>Preprocessor</th></tr>${SHORTCUTS.map(s =>
      `<tr><td><kbd>${s[0]}</kbd></td><td>${s[1]}</td><td>${s[2] === "help" || s[2] === "layers" || actions.results[s[2]] || actions.global[s[2]] ? "yes" : "-"}</td><td>${s[2] === "help" || s[2] === "layers" || actions.prep[s[2]] || actions.global[s[2]] ? "yes" : "-"}</td></tr>`).join("")}</table>
      <p class="muted">Menus: F10 or a click; arrow keys move, Enter starts, Esc closes. Explorer: arrow keys move, open and close; Enter opens; Shift+F10 shows the context menu.</p>
      <p class="muted">Mouse: drag rotates, right-drag (or Shift+drag) pans, wheel zooms, click selects. Preprocessor: Shift+click extends, Ctrl+click removes; the Box tool selects by rectangle.</p>`;
    m.hidden = false;
  }

  // ------------------------------------------------------------------------------------------ popovers
  const openers = new Map();                                           // popover -> control that gets the focus back
  const onOpen = {};                                                   // popover id -> function called after it opened
  function hidePop(p) {
    const back = openers.get(p), inside = p.contains(document.activeElement);
    p.hidden = true; openers.delete(p);
    if (inside && back && back.isConnected) back.focus();
  }
  function closeAll(except) {
    let n = 0;
    $$(".pop:not([hidden])").forEach(p => { if (p !== except) { hidePop(p); n++; } });
    $$("[data-pop].on").forEach(b => { if (!except || b.dataset.pop !== except.id) b.classList.remove("on"); });
    const m = $("#modal"); if (!except && m && !m.hidden) { m.hidden = true; n++; }
    return n > 0;
  }
  function closeTop() { const m = $("#modal"); if (m && !m.hidden) { m.hidden = true; return true; } return closeAll(); }
  function togglePop(btn, force) {
    const p = document.getElementById(btn.dataset.pop); if (!p) return;
    const open = force == null ? p.hidden : force;
    closeAll(p);
    btn.classList.toggle("on", open);
    if (!open) { if (!p.hidden) hidePop(p); return; }
    p.hidden = false; openers.set(p, document.activeElement && document.activeElement !== document.body && !p.contains(document.activeElement) ? document.activeElement : btn);
    const r = btn.getBoundingClientRect(), shown = r.width > 0;         // opened from a menu while its button is not shown: below the top bar
    place(p, shown ? r.left : window.innerWidth / 3, shown ? r.bottom + 4 : 84);
    if (onOpen[p.id]) onOpen[p.id](p);
  }
  function place(p, x, y) {                                            // completely inside the window; long contents scroll
    const H = window.innerHeight - 8;
    p.style.maxHeight = "";
    const h = Math.min(p.offsetHeight, H - 8), top = Math.max(8, Math.min(y, H - h));
    p.style.maxHeight = (H - top) + "px"; p.style.top = top + "px";
    p.style.left = Math.max(4, Math.min(window.innerWidth - p.offsetWidth - 8, x)) + "px";
  }
  document.addEventListener("click", e => {
    const b = e.target.closest && e.target.closest("[data-pop]");
    if (b) { e.preventDefault(); togglePop(b); return; }
    if (e.target.isConnected && !e.target.closest(".pop")) {                                   // outside click closes open popovers (not dialogs)
      const keep = e.target.closest(".viewport-wrap") ? $("#cmap-pop") : null;                 // M14.1: the colour editor stays open while the view is used
      $$(".pop:not([hidden])").forEach(p => { if (p !== keep) { p.hidden = true; openers.delete(p); } });
      $$("[data-pop].on").forEach(x => { if (!keep || keep.hidden || x.dataset.pop !== keep.id) x.classList.remove("on"); });
    }
  });

  // ------------------------------------------------------------------------------------------ layer persistence
  function bindLayerPersistence() {
    $$(".pop.layers").forEach(pop => {
      $$("input[type=checkbox]", pop).forEach(i => {
        const name = i.dataset.l || i.dataset.fl || i.id; if (!name) return;
        const key = `aw.layer.${pop.id}.${i.dataset.fl ? "fe." : ""}${name}`;
        const v = LS.get(key);
        if (v !== null && (v === "1") !== i.checked) { i.checked = v === "1"; i.dispatchEvent(new Event("change", { bubbles: true })); }
        i.addEventListener("change", () => LS.set(key, i.checked ? "1" : "0"));
      });
    });
  }

  // ------------------------------------------------------------------------------------------ consoles
  function bindConsoles() {
    $$(".console").forEach(con => {
      const body = $(".console-body", con), layout = con.closest(".layout");
      const filt = $$("[data-lvl]", con), cnt = $(".console-count", con), col = $("[data-collapse]", con);
      const known = ["all", ...filt.map(b => b.dataset.lvl)], s0 = LS.get("aw.console." + body.id);
      const f0 = known.includes(s0) ? s0 : "all";           // a stale or foreign stored value never hides every line
      const setF = (v, init) => { filt.forEach(b => b.classList.toggle("on", b.dataset.lvl === v)); body.dataset.filter = v; if (!init) LS.set("aw.console." + body.id, v); };
      filt.forEach(b => b.addEventListener("click", () => setF(b.dataset.lvl)));
      setF(f0, true);                                                // a default is not a choice: not saved
      const count = () => {
        const w = body.querySelectorAll(".ln.warn").length, er = body.querySelectorAll(".ln.error").length;
        if (cnt) cnt.innerHTML = `<span class="c-err" title="errors">${er}</span><span class="c-warn" title="warnings">${w}</span>`;
        statusCount();
      };
      new MutationObserver(count).observe(body, { childList: true }); count();
      $$("[data-clear]", con).forEach(b => b.addEventListener("click", () => { body.innerHTML = ""; }));
      if (col) col.addEventListener("click", () => { layout.classList.toggle("console-min"); LS.set("aw.messages", layout.classList.contains("console-min") ? "0" : "1"); statusCount(); redraw(); });
      if (LS.get("aw.messages") !== "1") layout.classList.add("console-min");      // M14.1: closed by default; the status bar shows counters and the last error
    });
  }
  // M14.1 status bar: counters of the active workspace; the last error stays visible until the messages are opened or cleared
  const seen = { results: 0, prep: 0 };
  function statusCount() {
    const ws = activeWs(), lay = $(ws === "prep" ? "#ws-prep" : "#ws-results"), src = $(".console-count", lay), to = $("#sb-count"), box = $("#sb-err"), body = $(".console-body", lay);
    if (!to || !src || !body) return;
    to.innerHTML = src.innerHTML;
    const open = !lay.classList.contains("console-min"), b = $("#sb-msg"); b.classList.toggle("on", open); b.setAttribute("aria-expanded", String(open));
    const er = body.querySelectorAll(".ln.error");
    if (open || er.length < seen[ws]) seen[ws] = er.length;
    const last = er.length > seen[ws] ? er[er.length - 1].textContent.replace(/^\S+\s*ERROR\s*/, "") : "";
    if (box.textContent !== last) { box.textContent = last; box.title = last ? last + " - open Messages for the list" : ""; }
  }
  function messages(open) {                                          // both workspaces use the same choice
    const now = !$(activeWs() === "prep" ? "#ws-prep" : "#ws-results").classList.contains("console-min"), on = open == null ? !now : open;
    $$(".layout").forEach(l => l.classList.toggle("console-min", !on)); LS.set("aw.messages", on ? "1" : "0"); statusCount(); redraw();
  }
  function setJob(text, lvl) {                     // job status line in both console heads
    $$(".jobstat").forEach(s => { s.textContent = text || ""; s.className = "jobstat " + (lvl || ""); });
  }

  // ------------------------------------------------------------------------------------------ panels
  function redraw() {
    requestAnimationFrame(() => { const g = root.__gui, p = root.__prep; if (g && g.vp) g.vp.draw(); if (g && g.fe) g.fe.draw(); if (p && p.sc) p.sc.draw();
      window.dispatchEvent(new Event("resize")); });
  }
  function bindPanels() {
    $$("[data-panel]").forEach(b => {
      if (b.id === "btn-split") return;                                // M14.1: the results pane follows the tabs (app.js layout)
      const lay = document.getElementById(b.dataset.ws), cls = b.dataset.panel === "left" ? "noleft" : "noright", key = `aw.${b.dataset.ws}.${cls}`;
      const set = (on) => { lay.classList.toggle(cls, on); b.classList.toggle("on", !on); LS.set(key, on ? "1" : "0"); };
      b.addEventListener("click", () => { set(!lay.classList.contains(cls)); redraw(); });
      if (LS.get(key) === "1") set(true); else b.classList.add("on");
    });
    $$(".right-resize, .left-resize").forEach(hd => {
      const left = hd.classList.contains("left-resize"), box = left ? ".sidebar" : ".right", min = left ? 170 : 300, max = left ? 520 : hd.closest(".res") ? 1600 : 900;
      const lay = hd.closest(".layout"), v = hd.dataset.var, key = "aw.w" + v;
      const w0 = +LS.get(key) || 0; if (w0) lay.style.setProperty(v, w0 + "px");
      hd.addEventListener("pointerdown", e => {
        try { hd.setPointerCapture(e.pointerId); } catch (_) { /* synthetic events */ }
        hd.classList.add("drag");
        const x0 = e.clientX, start = $(box, lay).getBoundingClientRect().width;
        const move = ev => { const w = Math.max(min, Math.min(max, start + (left ? 1 : -1) * (ev.clientX - x0))); lay.style.setProperty(v, w + "px"); };
        const up = () => { hd.classList.remove("drag"); window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up);
                           LS.set(key, String(Math.round($(box, lay).getBoundingClientRect().width))); redraw(); };
        window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
      });
    });
  }

  // ------------------------------------------------------------------------------------------ preprocessor workflow
  // step -> right-panel tab shown with it (progressive disclosure: one step's settings at a time)
  const STEP_TAB = { structure: "model", frames: "model", iface: "sel", stations: "sel", mesh: "mesh", coupling: "coupling",
                     analysis: "case", project: "project", exec: "exec" };
  function step(name, opts) {
    const steps = $$("#ws-prep .steps > details[data-step]");
    const d = steps.find(s => s.dataset.step === name); if (!d) return;
    steps.forEach(s => { s.open = s === d; });
    $$("#p-crumbs button").forEach(b => { b.classList.toggle("on", b.dataset.step === name); });
    ui.currentStep = name;
    if (!(opts && opts.keepTab) && root.__prep && STEP_TAB[name]) root.__prep.tab(STEP_TAB[name]);
    if (!(opts && opts.init)) LS.set("aw.prep.step", name);
  }
  function bindWorkflow() {
    const steps = $$("#ws-prep .steps > details[data-step]");
    steps.forEach(d => d.querySelector("summary").addEventListener("click", e => { e.preventDefault(); step(d.dataset.step); }));
    $$("#p-crumbs button").forEach(b => b.addEventListener("click", () => step(b.dataset.step)));
    $$("[data-goto]").forEach(b => b.addEventListener("click", () => {
      const [ws, st] = b.dataset.goto.split(":");
      if (root.__prep) root.__prep.workspace(ws);
      if (st) step(st);
    }));
    step(LS.get("aw.prep.step") || "structure", { keepTab: true, init: true });
  }

  // ------------------------------------------------------------------------------------------ dialogs
  function bindModal() {
    const m = $("#modal"); let back = null;
    new MutationObserver(() => {
      if (!m.hidden) { if (!m.contains(document.activeElement)) { back = document.activeElement; $("#modal-close").focus(); } $(".modal-card", m).scrollTop = 0; }
      else if (back) { if (back.isConnected && back !== document.body) back.focus(); back = null; }
    }).observe(m, { attributes: true, attributeFilter: ["hidden"] });
    m.addEventListener("keydown", e => {
      if (e.key !== "Tab") return;
      const f = $$("button, input, select, summary, a[href], [tabindex='0']", m).filter(x => x.offsetParent !== null && !x.disabled); if (!f.length) return;
      const a = f[0], z = f[f.length - 1];
      if (e.shiftKey && document.activeElement === a) { e.preventDefault(); z.focus(); } else if (!e.shiftKey && document.activeElement === z) { e.preventDefault(); a.focus(); }
    });
  }

  // ------------------------------------------------------------------------------------------ boot
  function init() {
    bindModal(); bindPanels(); bindConsoles(); bindWorkflow(); bindLayerPersistence();
    document.addEventListener("keydown", onKey);
    const kb = $("#btn-keys"); if (kb) kb.addEventListener("click", showShortcuts);
    const tb = $("#btn-theme"); if (tb) tb.addEventListener("click", () => LS.set("aw.theme", document.documentElement.dataset.theme));
  }
  const ui = { icon, actions, SHORTCUTS, step, setJob, closeAll, togglePop, place, onOpen, typing, init, activeWs, showShortcuts, messages, statusCount, redraw, lastShortcut: null, STEP_TAB };
  root.GUI = root.GUI || {};
  root.GUI.ui = ui;
})(window);
