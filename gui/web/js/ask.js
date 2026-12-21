/* M14.2 questions inside the page: GUI.ask(...) -> Promise<{choice, value}>.
 * They replace window.confirm / window.prompt: those block the whole page, so the window program could not ask it anything
 * while one is open. One question at a time: a second one is answered "cancel" at once.
 *   title, text, buttons [{id, label, kind}], field {label, value} (a text box; Enter = the first button)
 * The button "cancel" (else the last one) has the focus and answers Esc. Nothing behind the question reacts. */
(function (root) {
  "use strict";
  const $ = (s) => document.querySelector(s), box = $("#ask");
  let done = null, back = null;

  function close(choice) {
    if (!done) return;
    const d = done, b = back, value = $("#ask-input").value; done = back = null; box.hidden = true;
    if (b && b.isConnected && b !== document.body) b.focus({ preventScroll: true });
    d({ choice, value });
  }
  function ask(o) {
    if (done) return Promise.resolve({ choice: "cancel", value: "" });
    root.GUI.shell.closeMenus(false);
    const list = o.buttons || [{ id: "cancel", label: "OK" }], esc = list.find(b => b.id === "cancel") || list[list.length - 1];
    $("#ask-title").textContent = o.title; $("#ask-text").textContent = o.text || "";
    $("#ask-field").hidden = !o.field; $("#ask-label").textContent = o.field ? o.field.label : ""; $("#ask-input").value = o.field ? o.field.value : "";
    const row = $("#ask-buttons"); row.textContent = "";
    for (const b of list) {
      const e = document.createElement("button"); e.className = `btn ${b.kind || ""}`; e.textContent = b.label; e.dataset.a = b.id;
      e.addEventListener("click", () => close(b.id)); row.appendChild(e);
    }
    box.dataset.esc = esc.id; back = o.back || document.activeElement; box.hidden = false;
    if (o.field) { $("#ask-input").focus(); $("#ask-input").select(); } else row.querySelector(`[data-a="${esc.id}"]`).focus();
    return new Promise(r => { done = r; });
  }
  document.addEventListener("keydown", e => {                              // capture: before every other key handler
    if (!done) return;
    e.stopPropagation();
    if (e.key === "Escape") { e.preventDefault(); close(box.dataset.esc); return; }
    const L = [...box.querySelectorAll("input, button")].filter(x => x.offsetParent !== null), i = L.indexOf(document.activeElement);
    if (e.key === "Tab") { e.preventDefault(); L[(i + (e.shiftKey ? -1 : 1) + L.length) % L.length].focus(); }
    else if (i >= 0 && L[i].tagName === "INPUT" && e.ctrlKey && !e.altKey && /^[acvxzy]$/i.test(e.key)) return;       // the usual editing keys of a text box
    else if (i < 0 || e.ctrlKey || e.metaKey || /^F\d+$/.test(e.key)) e.preventDefault();       // Ctrl+S, F1, ... and keys outside the question
    else if (e.key === "Enter" && document.activeElement.id === "ask-input") { e.preventDefault(); $("#ask-buttons button").click(); }
  }, true);
  box.addEventListener("pointerdown", e => { if (!e.target.closest("button, input")) e.preventDefault(); });     // the focus stays inside
  root.GUI.ask = ask;
  root.GUI.asking = () => !!done;
})(window);
