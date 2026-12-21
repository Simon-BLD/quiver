/* M14.1 colour-scale editor (before: the editor part of post.js, M12 / M13).
 * A click on the legend in the 3-D view opens it, in both renderers: the legend is drawn on the 2-D canvas in either case,
 * and the views ask onLegend(x, y) before they pick (a drag still rotates the model). The button #legend-hot lies over the
 * legend for the keyboard and for the hover frame; it takes no mouse events.
 * Colour mathematics, states and presets stay in colormap.js (GUI.cmap); values are never changed.
 * The editor belongs to ONE field and representation (`edit`): when the view shows another one, it is loaded again. */
(function (root) {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const CM = root.GUI.cmap;
  let G = null, edit = null, queued = false, hover = false;
  const PO = () => root.GUI.post, st = () => PO().state, num = (v) => +(+v).toPrecision(6);
  const isOpen = () => !$("#cmap-pop").hidden;
  const view = () => (G.reprEff() === "fe" ? G.fe : G.vp);

  // ------------------------------------------------------------------------------------------ where the legend is
  // rectangle in canvas pixels, or null when no legend is drawn
  function region() {
    if (!G || !G.sceneShown()) return null;
    const v = view(), P = v.paint, W = v.c.clientWidth, H = v.c.clientHeight;
    if (P && P.spec) return P.spec.layout || null;
    if (!P && G.S.view !== "geom" && $("#colorw").checked && (G.S.view === "smode" || G.currentEigen())) return { left: W - 156, right: W - 22, top: H - 46, bottom: H - 4, legacy: true };
    return null;
  }
  const inside = (x, y) => { const r = region(); return !!r && x >= r.left && x <= r.right && y >= r.top && y <= r.bottom; };
  function setHover(on) {
    if (on === hover) return;
    hover = on; $("#legend-hot").classList.toggle("hover", on);
    for (const v of [G.vp, G.fe]) { v.c.classList.toggle("on-legend", on); v.c.title = on ? "Edit Colour Scale (C)" : ""; }
  }
  // button, hover frame and the notes the legend has no room for; after the next draw
  function sync() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      const r = region(), b = $("#legend-hot");
      b.hidden = !r;
      const lb = $("#viewlabel"), W = view().c.clientWidth, box0 = r && !r.legacy && !r.off && r.barHeight;       // the text of the view stays beside the legend
      lb.style.maxWidth = box0 ? Math.max(120, W - (r.right - r.left) - 40) + "px" : ""; lb.style.left = box0 && r.left < W / 2 ? r.right + 12 + "px" : "";
      if (r) { const k = [r.left - 2, r.top - 2, r.right - r.left + 4, r.bottom - r.top + 4].map(v => Math.round(v) + "px"), q = k.join(" ");
        if (b.dataset.at !== q) { b.dataset.at = q; [b.style.left, b.style.top, b.style.width, b.style.height] = k; } }
      const cut = r && r.cut ? r.cut : [], box = $("#fieldnotes"), h = cut.map(t => `<span>! ${esc(t)}</span>`).join(" ");
      if (box.dataset.h !== h) { box.dataset.h = h; box.innerHTML = h; }
    });
  }

  // ------------------------------------------------------------------------------------------ open
  function open() {
    if (!G.sceneShown()) { if (root.__prep && $("#ws-results").hidden) root.__prep.workspace("results"); if (!G.sceneShown()) G.tab("view3d"); }
    const b = document.querySelector("[data-pop='cmap-pop']");
    if (!isOpen()) root.GUI.ui.togglePop(b, true); else { load(); beside(); }
  }
  function beside() {                                  // next to the legend, not on it
    const r = region(), p = $("#cmap-pop"), c = view().c.getBoundingClientRect(); if (!r || r.legacy || !c.width) return;
    const left = c.left + r.left - p.offsetWidth - 10, right = c.left + r.right + 10;
    root.GUI.ui.place(p, left >= 8 ? left : right, c.top + r.top);
  }

  // ------------------------------------------------------------------------------------------ editor <-> state
  function load() {
    const q = PO().fieldKey(), cs = CM.getState(q.key, q.kind), L = st().last, sp = L && L.key === q.key ? L.spec : null;
    edit = { key: q.key, kind: q.kind };
    const off = st().field === "legacy" || st().field === "off";
    $("#cm-form").disabled = off;
    $("#cm-quant").innerHTML = off ? `<b>${st().field === "off" ? "No field is shown in colour." : "w, display colour"}</b><br>${st().field === "off" ? "" : "The shape, scaled to its largest value: a fixed blue-grey-red scale without units. "}Choose a physical field in the toolbar to get a scale that can be edited.` :
      sp ? `<b>${esc(sp.title)}</b><br>${esc(sp.rep)}; unit: <b>${esc(sp.units || "-")}</b>${sp.norm ? `<br>normalisation: ${esc(sp.norm)} (the amplitude is a convention, not a measured or predicted vibration level)` : ""}` :
      `<b>${esc(st().unavailable || st().reason || "loading field ...")}</b>`;
    $("#cm-key").textContent = off ? "" : `${st().field} / ${st().rep} (${q.kind})`; $("#cm-unit").textContent = sp ? sp.units : "";
    const groups = { rainbow: "Classic FEM rainbows (legacy, not perceptually uniform)", sequential: "Sequential (magnitudes)", diverging: "Diverging (signed values)", cyclic: "Cyclic (phase)" };
    $("#cm-pal").innerHTML = Object.entries(groups).map(([c, lab]) => `<optgroup label="${esc(lab)}">` +
      CM.list().filter(p => p.class === c).map(p => `<option value="${p.id}">${esc(p.name)}${p.legacy ? " (legacy)" : ""}</option>`).join("") + "</optgroup>").join("");
    $("#cm-pal").value = cs.palette; $("#cm-rev").checked = !!cs.reversed; $("#cm-disc").checked = !!cs.discrete; $("#cm-bands").value = cs.bands;
    $("#cm-oor").checked = !!cs.oor; $("#cm-over").value = cs.overColor || "#ff00ff"; $("#cm-under").value = cs.underColor || "#00c8c8";
    $("#cm-missing-on").checked = !!cs.missingColor; $("#cm-missing").value = cs.missingColor || "#808080"; $("#cm-legend").value = cs.legendPos || "right";
    $("#cm-range").value = cs.range; $("#cm-min").value = cs.min == null ? "" : cs.min; $("#cm-max").value = cs.max == null ? "" : cs.max;
    const pr = CM.presets(); $("#cm-presets").innerHTML = `<option value="">presets ...</option>` + Object.keys(pr).map(n => `<option>${esc(n)}</option>`).join("");
    $("#cm-locked").textContent = cs.locked ? `locked [${cs.locked.map(v => +v.toPrecision(4)).join(", ")}]` : "";
    showRange(); error(""); swatches(); preview();
  }
  function showRange() {                               // the range in use, as hint in empty fields
    const L = st().last, r = L && edit && L.key === edit.key ? L.spec.r : null;
    $("#cm-min").placeholder = r ? num(r.lo) : ""; $("#cm-max").placeholder = r ? num(r.hi) : "";
  }
  function error(t) { $("#cm-err").textContent = t; for (const i of ["#cm-min", "#cm-max"]) { if (t) $(i).setAttribute("aria-invalid", "true"); else $(i).removeAttribute("aria-invalid"); } }
  // the state of the controls, or null when the limits make no range (nothing is stored then)
  function read() {
    const nb = Math.max(2, Math.min(32, Math.round(+$("#cm-bands").value) || 10)); $("#cm-bands").value = nb;            // a whole number, as drawn and as exported
    const q = PO().fieldKey(); if (!edit || edit.key !== q.key) { load(); return null; }            // never into another field
    const cs = CM.getState(edit.key, edit.kind), val = (i) => ($(i).value === "" ? null : +$(i).value);
    Object.assign(cs, { palette: $("#cm-pal").value, reversed: $("#cm-rev").checked, discrete: $("#cm-disc").checked,
                        bands: nb, range: $("#cm-range").value, min: val("#cm-min"), max: val("#cm-max"),
                        oor: $("#cm-oor").checked, overColor: $("#cm-over").value, underColor: $("#cm-under").value,
                        missingColor: $("#cm-missing-on").checked ? $("#cm-missing").value : null, legendPos: $("#cm-legend").value });
    if (cs.range === "manual") {
      const bad = $("#cm-min").validity.badInput || $("#cm-max").validity.badInput || cs.min == null || cs.max == null || !isFinite(cs.min) || !isFinite(cs.max) ? "Enter a number for min and max." : cs.max <= cs.min ? "max must be larger than min." : "";
      error(bad ? bad + " The range is not changed." : "");
      if (bad) return null;
    } else error("");
    const L = st().last;
    if (cs.range === "locked" && !cs.locked && L) cs.locked = [L.spec.r.lo, L.spec.r.hi];
    if (cs.range !== "locked") cs.locked = null;
    return cs;
  }
  function apply() {
    const cs = read(); if (!cs) return;
    CM.setState(edit.key, cs); $("#cm-locked").textContent = cs.locked ? `locked [${cs.locked.map(v => +v.toPrecision(4)).join(", ")}]` : "";
    preview(); G.applyField(); showRange(); sync();
  }
  function limits() {                                  // a typed limit is a manual range; the other limit starts at the value in use
    const L = st().last, r = L && L.key === (edit && edit.key) ? L.spec.r : null;
    if ($("#cm-min").value === "" && r && !$("#cm-min").validity.badInput) $("#cm-min").value = num(r.lo);
    if ($("#cm-max").value === "" && r && !$("#cm-max").validity.badInput) $("#cm-max").value = num(r.hi);
    $("#cm-range").value = "manual"; apply();
  }
  function preview() {
    const c = $("#cm-preview"), ctx = c.getContext("2d"), cs = { palette: $("#cm-pal").value, reversed: $("#cm-rev").checked, discrete: $("#cm-disc").checked, bands: +$("#cm-bands").value || 10 };
    const p = CM.palette(cs.palette), r = { lo: 0, hi: 1 }; if (!p) return;
    for (let x = 0; x < c.width; x++) { const m = CM.mapIndex(x / (c.width - 1), cs, r); ctx.fillStyle = CM.css(p.rgb[m.i]); ctx.fillRect(x, 0, 1, c.height); }
    $("#cm-note").textContent = `${p.class}${p.note ? " - " + p.note : ""}; source: ${p.source}; licence: ${p.licence}`;
  }
  // M13: searchable / class-filtered palette swatches (all 29 palettes; the select stays the accessible control)
  function swatches() {
    const box = $("#cm-swatches"), q = ($("#cm-search").value || "").trim().toLowerCase(), cl = $("#cm-class").value, cur = $("#cm-pal").value;
    const list = CM.list().filter(p => (!cl || p.class === cl) && (!q || (p.name + " " + p.id + " " + p.class + " " + (p.note || "")).toLowerCase().includes(q)));
    box.innerHTML = list.map(p => `<button class="cm-sw${p.id === cur ? " on" : ""}" role="option" aria-selected="${p.id === cur}" data-pal="${esc(p.id)}" title="${esc(p.name)} (${esc(p.class)}${p.legacy ? ", legacy: not perceptually uniform" : ""})">` +
      `<canvas width="96" height="10" aria-hidden="true"></canvas><span>${esc(p.name)}${p.legacy ? " *" : ""}</span></button>`).join("") || `<span class="muted small">no palette matches</span>`;
    box.querySelectorAll("button[data-pal]").forEach(b => {
      const p = CM.palette(b.dataset.pal), c = b.querySelector("canvas"), x = c.getContext("2d");
      for (let i = 0; i < 96; i++) { x.fillStyle = CM.css(p.rgb[Math.round(i / 95 * 255)]); x.fillRect(i, 0, 1, 10); }
      b.addEventListener("click", () => { const id = b.dataset.pal; $("#cm-pal").value = id; apply(); swatches(); const n = box.querySelector(`[data-pal="${id}"]`); if (n) n.focus(); });
    });
  }
  function fieldChanged() {                            // called by post.js after every content change (also per animation frame)
    if (isOpen()) { const q = PO().fieldKey(), L = st().last, ready = L && L.key === q.key ? L.spec.title + L.spec.units : st().unavailable || ""; if (!edit || edit.key !== q.key || edit.ready !== ready) { load(); edit.ready = ready; } }
    sync();
  }

  function init(gui) {
    G = gui;
    const on = (ids, ev, fn) => ids.forEach(i => $(i).addEventListener(ev, fn));
    on(["#cm-pal", "#cm-rev", "#cm-disc", "#cm-bands", "#cm-oor", "#cm-over", "#cm-under", "#cm-missing", "#cm-missing-on", "#cm-legend"], "change", apply);
    $("#cm-pal").addEventListener("change", swatches);
    $("#cm-range").addEventListener("change", () => ($("#cm-range").value === "manual" ? limits() : apply()));
    on(["#cm-min", "#cm-max"], "change", limits);
    $("#cm-search").addEventListener("input", swatches); $("#cm-class").addEventListener("change", swatches);
    $("#cm-lock").addEventListener("click", () => { const L = st().last; if (!L || !edit || L.key !== edit.key) return;
      const cs = CM.getState(edit.key, edit.kind); cs.locked = [L.spec.r.lo, L.spec.r.hi]; cs.range = "locked"; CM.setState(edit.key, cs); load(); G.applyField();
      G.log("info", `colour range locked at [${cs.locked.map(v => +v.toPrecision(4))}] for ${edit.key} (kept across results, phase and cases until unlocked)`); });
    $("#cm-reset").addEventListener("click", () => { if (!edit) return; CM.setState(edit.key, CM.defaultState(edit.kind)); load(); G.applyField(); showRange(); });
    $("#cm-save").addEventListener("click", () => { const n = $("#cm-pname").value.trim(), cs = n && read(); if (!cs) return; CM.savePreset(n, cs); load(); G.log("info", `colour-map preset '${n}' saved`); });
    $("#cm-apply").addEventListener("click", () => { const p = CM.presets()[$("#cm-presets").value]; if (!p || !edit) return;
      CM.setState(edit.key, Object.assign(CM.getState(edit.key, edit.kind), p, { locked: null })); load(); G.applyField(); });
    $("#cm-del").addEventListener("click", () => { const n = $("#cm-presets").value; if (n) { CM.deletePreset(n); load(); } });
    $("#cm-close").addEventListener("click", () => root.GUI.ui.closeAll());
    root.GUI.ui.onOpen["cmap-pop"] = () => { load(); beside(); ($("#cm-form").disabled ? $("#cm-close") : $("#cm-range")).focus({ preventScroll: true }); };
    const hot = $("#legend-hot"); hot.addEventListener("click", open);
    for (const v of [G.vp, G.fe]) {
      v.onLegend = (x, y) => { if (!inside(x, y)) return false; open(); return true; };
      v.c.addEventListener("pointermove", e => { const r = v.c.getBoundingClientRect(); setHover(!e.buttons && inside(e.clientX - r.left, e.clientY - r.top)); });
      v.c.addEventListener("pointerleave", () => setHover(false));
      new ResizeObserver(sync).observe(v.c);
    }
  }
  root.GUI.legendEdit = { init, open, load, read, sync, region, fieldChanged, isOpen, editing: () => edit && edit.key };
})(window);
