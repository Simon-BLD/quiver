/* M14.1 project explorer (before: renderTree in app.js). Shows what the catalogue contains, nothing else:
 *   family (AGARD 445.6, workspace copies of examples, synthetic, own project runs)
 *     model / run            click: open the case (same call as before: selectProject)
 *       Model                FE mesh, structural modes, DLM panels, coupling
 *       Mach case            click: show it; double click: flutter plots; sweeps without a result stay listed as such
 *         views              flutter plots, root locus, mode shape, pressure, GAF
 * Long facts are in the inspector. Keyboard: arrow keys, Home, End, Enter, Space; Shift+F10 or the context key: menu. */
(function (root) {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const GROUPS = [["agard", "AGARD 445.6 weakened model 3", "benchmark, TN D-1616 / TM-100492"],
                  ["example", "Examples (workspace copies)", "library examples, NOT validated"],
                  ["synthetic", "Synthetic (non-AGARD)", "integration demonstration, NOT validated"],
                  ["gui_project", "Project runs", "own cases run from the preprocessor, NOT validated"]];
  const NAMES = { R: "R - NASA TM-100492 FE modes", A: "A - CalculiX S8R shell (A0)", B: "B - CalculiX C3D20R solid (B0)" };
  const MODEL = [["mesh", "mesh", "FE mesh"], ["smode", "mode", "Structural modes"], ["panels", "element", "DLM panels"], ["coupling", "coupling", "Coupling"]];
  const VIEWS = [["results", "plot", "Flutter plots"], ["rl", "locus", "Root locus"], ["aemode", "aemode", "Mode shape"], ["pressure", "press", "Pressure"], ["gaf", "gaf", "GAF"]];
  let G = null, focusKey = null, last = { key: null, t: 0 };
  const open = new Map();                                // node key -> open / closed by the user; else: the shown case is open

  function tags(s) {
    if (!s.available) return `<span class="tag">no result</span>`;
    const c = s.classification, t = (cls, txt, tip) => `<span class="tag ${cls}" title="${esc(tip)}">${esc(txt)}</span>`;
    return c.deviations.map(d => t("syn", d.id, d.title)).join("") + (c.class === "benchmark_validation" ? t("val", "validation", c.label) : c.class === "benchmark_extended" ? t("ext", "extended", c.label) : t("syn", "not validated", c.label));
  }
  const isOpen = (key, dflt) => (open.has(key) ? open.get(key) : dflt);

  function render() {
    if (!G || !G.S.catalog) return;
    const S = G.S, box = $("#tree"), had = box.contains(document.activeElement); let h = "";
    // one row; `data` are the attributes the actions need
    const row = (o) => `<div class="node ${o.cls || ""} ${o.on ? "on" : ""}" role="treeitem" aria-level="${o.lv}" tabindex="-1" data-key="${esc(o.key)}" ${o.on != null ? `aria-selected="${!!o.on}"` : ""} ` +
      `${o.open != null ? `aria-expanded="${o.open}"` : ""} ${Object.entries(o.data || {}).map(([k, v]) => `data-${k}="${esc(v)}"`).join(" ")} title="${esc(o.tip || o.label)}">` +
      `<span class="tw${o.open == null ? " none" : ""}${o.open ? " open" : ""}">${o.open == null ? "" : root.GUI.ui.icon("chev")}</span>${root.GUI.ui.icon(o.icon)}<span class="nm">${esc(o.label)}</span>${o.tags || ""}</div>`;
    for (const [fam, title, sub] of GROUPS) {
      const ps = S.catalog.projects.filter(p => p.family === fam); if (!ps.length) continue;
      const gk = "g:" + fam, go = isOpen(gk, true);
      h += row({ key: gk, lv: 1, cls: "grp", icon: "open", label: title, tip: `${title}: ${sub}`, open: go, tags: fam === "agard" ? "" : `<span class="tag syn" title="${esc(sub)}">not validated</span>` });
      if (go) for (const p of ps) {
        const on = p.id === S.runId, pk = "r:" + p.id, po = isOpen(pk, on);
        h += row({ key: pk, lv: 2, cls: "run", icon: "model", label: p.model ? NAMES[p.model] : p.id.replace(/_/g, " "), tip: p.description, open: po, on, data: { run: p.id } });
        if (!po) continue;
        const mk = pk + ":m", mo = isOpen(mk, false);
        h += row({ key: mk, lv: 3, cls: "leaf", icon: "geom", label: "Model", open: mo, tip: "FE mesh, structural modes, DLM panels, coupling" });
        if (mo) for (const [a, ic, lab] of MODEL) h += row({ key: mk + a, lv: 4, cls: "leaf l4 click", icon: ic, label: lab, data: { act: a, "of": p.id } });
        for (const s of p.sweeps) {
          const son = on && s.id === S.sweepId, sk = pk + ":" + s.id, so = s.available ? isOpen(sk, son) : null;
          h += row({ key: sk, lv: 3, cls: "sub", icon: "case", label: s.available ? `M ${s.mach}` : s.id, tip: s.available ? `${s.id}: ${s.classification.label}` : `${s.id}: no stored result`, open: so, on: son, tags: tags(s), data: { run: p.id, sweep: s.id } });
          if (so) for (const [a, ic, lab] of VIEWS) h += row({ key: sk + ":" + a, lv: 4, cls: "leaf l4 click", icon: ic, label: lab, data: { act: a, "of": p.id, at: s.id } });
        }
      }
    }
    box.innerHTML = h;
    const rows = list(), cur = rows.find(n => n.dataset.key === focusKey) || rows.find(n => n.classList.contains("sub") && n.classList.contains("on")) || rows[0];
    if (cur) { cur.tabIndex = 0; if (had) cur.focus({ preventScroll: true }); }
    G.renderModelProps();
  }
  const list = () => Array.from(document.querySelectorAll("#tree .node"));
  const keyNode = (k) => list().find(n => n.dataset.key === k);
  function toggle(n, on) { const now = n.getAttribute("aria-expanded"); if (now == null) return; focusKey = n.dataset.key; open.set(n.dataset.key, on == null ? now !== "true" : on); render(); }

  async function shown(run, sweep) {                     // the case is the shown one, then the view is opened
    const S = G.S;
    if (S.runId !== run || (sweep && S.sweepId !== sweep) || !S.geom) await G.selectProject(run, sweep || null);
    return S.runId === run && (!sweep || S.sweepId === sweep);
  }
  async function act(n) {
    const d = n.dataset; if (!(await shown(d.of, d.at))) return;
    const sh = root.GUI.shell;
    if (d.act === "mesh") { G.setView("geom"); sh.need3d(); }
    else if (d.act === "smode") { G.setView("smode"); sh.need3d(); }
    else if (d.act === "panels") { G.setView("geom"); for (const c of ["#layers input[data-l='aero']"]) if (!$(c).checked) $(c).click(); sh.need3d(); }
    else if (d.act === "aemode") { G.setView("aemode"); sh.need3d(); }
    else if (d.act === "pressure") {                       // the availability check of a case opened just now may still run
      const run = G.S.runId, sweep = G.S.sweepId, here = () => G.S.runId === run && G.S.sweepId === sweep, t0 = Date.now();
      while (here() && !root.GUI.post.state.avail && Date.now() - t0 < 20000) await new Promise(r => setTimeout(r, 50));
      if (here()) sh.run("dcp");
    }
    else G.tab(d.act);
  }
  function activate(n) {
    focusKey = n.dataset.key;
    if (n.dataset.act) return act(n);
    if (n.dataset.run) {
      const now = Date.now(), twice = last.key === n.dataset.key && now - last.t < 450; last = { key: n.dataset.key, t: now };
      if (twice && n.dataset.sweep) return shown(n.dataset.run, n.dataset.sweep).then(ok => ok && G.tab("results"));
      return G.selectProject(n.dataset.run, n.dataset.sweep || null);
    }
    toggle(n);
  }

  function menu(n) {
    const S = G.S, sh = root.GUI.shell, d = n.dataset, run = d.run || d.of, sweep = d.sweep || d.at, p = S.catalog.projects.find(x => x.id === run), it = [];
    if (!p) return null;
    const s = sweep && p.sweeps.find(x => x.id === sweep), go = (fn) => () => shown(run, sweep).then(ok => ok && fn());
    it.push({ label: "Open", run: go(() => {}) });
    if (!sweep || s.available) it.push({ label: "Flutter Plots", run: go(() => G.tab("results")) }, { label: "Root Locus", run: go(() => G.tab("rl")) }, { label: "Results Tables", run: go(() => G.tab("tables")) });
    if (s && s.available) {
      const v = `${run}|${sweep}`, sel = $("#overlay-sel"), can = Array.from(sel.options).some(o => o.value === v);
      it.push({ label: "Overlay on the Current Plots", off: can ? "" : run === S.runId && sweep === S.sweepId ? "This case is shown already" : "Overlays are offered between AGARD cases, and between other cases, not across",
                run: () => { sel.value = v; sel.dispatchEvent(new Event("change")); G.tab("results"); } });
    }
    if (p.model === "A" || p.model === "B") it.push({ label: "Open FE Model in Preprocessor", run: go(() => sh.run("fe-prep")) });
    it.push("-", { label: "Copy Identifier", run: () => sh.copy(sweep ? `${run} / ${sweep}` : run) });
    return it;
  }

  function init(gui) {
    G = gui; const box = $("#tree");
    box.addEventListener("click", e => {
      const n = e.target.closest(".node"); if (!n) return;
      if (e.target.closest(".tw") && n.hasAttribute("aria-expanded")) { toggle(n); return; }
      activate(n);
    });
    box.addEventListener("focusin", e => { const n = e.target.closest(".node"); if (!n) return; focusKey = n.dataset.key; list().forEach(x => { x.tabIndex = x === n ? 0 : -1; }); });
    box.addEventListener("contextmenu", e => {
      const n = e.target.closest(".node"); if (!n) return; e.preventDefault();
      const it = menu(n); if (!it) return;
      const r = n.getBoundingClientRect(), mouse = e.button === 2 && e.clientX > 0; n.focus({ preventScroll: true });
      root.GUI.shell.popupMenu(it, mouse ? e.clientX : r.left + 30, mouse ? e.clientY : r.bottom, () => { const k = keyNode(n.dataset.key); if (k) k.focus(); });
    });
    box.addEventListener("keydown", e => {
      if (e.ctrlKey || e.altKey || e.metaKey) return;
      const L = list(), i = L.indexOf(document.activeElement.closest ? document.activeElement.closest(".node") : null), n = L[i]; if (!n) return;
      const ex = n.getAttribute("aria-expanded"), lv = +n.getAttribute("aria-level"), go = (x) => { if (x) { x.focus(); x.scrollIntoView({ block: "nearest" }); } };
      if (e.key === "F10" && e.shiftKey || e.key === "ContextMenu") { e.preventDefault(); const it = menu(n), r = n.getBoundingClientRect(); if (it) root.GUI.shell.popupMenu(it, r.left + 30, r.bottom, () => { const k = keyNode(n.dataset.key); if (k) k.focus(); }); return; }
      const K = { ArrowDown: () => go(L[i + 1]), ArrowUp: () => go(L[i - 1]), Home: () => go(L[0]), End: () => go(L[L.length - 1]), Enter: () => activate(n), " ": () => activate(n),
        ArrowRight: () => (ex === "false" ? toggle(n, true) : ex === "true" ? go(L[i + 1]) : null),
        ArrowLeft: () => (ex === "true" ? toggle(n, false) : go(L.slice(0, i).reverse().find(x => +x.getAttribute("aria-level") < lv))) }[e.key];
      if (K) { e.preventDefault(); K(); }
    });
  }
  root.GUI.explorer = { init, render, menu, GROUPS };
})(window);
