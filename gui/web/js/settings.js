/* M13.2 (OI-71): display settings. Loaded first, in <head>.
 *   desktop window   the server puts the saved settings into the page (#quiver-boot) and stores changes in a workspace file
 *                    (POST /api/settings, tools/gui/settings.py): independent of the port.
 *   browser launch   localStorage, as before (fixed port; the server sends no settings).
 * Settings that an earlier build kept in the web storage of its usual address are offered to the file once; the file wins. */
(function (root) {
  "use strict";
  const KEY = /^(aw\.|agard-gui-)[A-Za-z0-9._:\-]{1,120}$/, DONE = "quiver.settings.taken_over";
  let boot = {};
  try { boot = JSON.parse(document.getElementById("quiver-boot").textContent) || {}; } catch (e) { boot = {}; }
  const cfg = boot.settings || {}, file = cfg.enabled === true;
  const mem = new Map(file ? Object.entries(cfg.values || {}) : []);
  const messages = [];                                  // [level, text]: shown in the console by app.js (onMessage)
  let sink = null, pending = {}, removed = new Set(), legacy = null, busy = false, failed = false;
  const say = (lv, t) => { if (sink) sink(lv, t); else messages.push([lv, t]); };

  function ls(fn) { try { return fn(root.localStorage); } catch (e) { return null; } }       // storage may be unavailable
  if (cfg.message) say("warn", cfg.message);
  if (file && cfg.saved && cfg.legacy_origin === root.location.origin && !ls(s => s.getItem(DONE))) {
    const old = {};
    ls(s => { for (let i = 0; i < s.length; i++) { const k = s.key(i), v = s.getItem(k); if (KEY.test(k) && v.length <= 65536) old[k] = v; } });
    if (Object.keys(old).length) { legacy = old; for (const k in old) if (!mem.has(k)) mem.set(k, old[k]); }
  }

  async function flush() {                              // one request at a time; changes made meanwhile go with the next one
    if (busy || !(legacy || removed.size || Object.keys(pending).length)) return;
    busy = true;
    const body = { set: pending, remove: [...removed] }, wasLegacy = legacy;
    if (legacy) body.legacy = legacy;
    pending = {}; removed = new Set(); legacy = null;
    let ok = false;
    try {
      const text = JSON.stringify(body);
      const r = await fetch("/api/settings", { method: "POST", keepalive: text.length < 60000, body: text,
                                               headers: { "X-AGARD-GUI": "1", "Content-Type": "application/json" } });
      const d = await r.json();
      if (d.error === "BAD_SETTINGS") {                 // refused, not a lost write: kept for this session, not sent again
        say("warn", `display setting not saved: ${d.message}`); busy = false; flush(); return;
      }
      if (!r.ok) throw new Error(d.message || `HTTP ${r.status}`);
      ok = true; failed = false;
      if (wasLegacy) {
        ls(s => s.setItem(DONE, new Date().toISOString()));
        if (d.adopted.length) say("info", `${d.adopted.length} display settings of the earlier Quiver version taken over`);
        if (d.conflicts.length) say("warn", `display settings with two different saved values: the current ones are kept, the old ones are recorded in settings.json (${d.conflicts.join(", ")})`);
      }
    } catch (e) {
      for (const k in body.set) if (!(k in pending) && !removed.has(k)) pending[k] = body.set[k];       // sent again with the next change
      for (const k of body.remove) if (!(k in pending)) removed.add(k);
      legacy = wasLegacy;
      if (!failed) say("warn", `display settings not saved: ${e.message}`);
      failed = true;
    }
    busy = false;
    if (ok) flush();
  }

  const settings = {
    get(k) { return file ? (mem.has(k) ? mem.get(k) : null) : ls(s => s.getItem(k)); },
    set(k, v) {
      v = String(v);
      if (!file) { ls(s => s.setItem(k, v)); return; }
      if (mem.get(k) === v) return;
      mem.set(k, v); pending[k] = v; removed.delete(k); flush();
    },
    remove(k) {
      if (!file) { ls(s => s.removeItem(k)); return; }
      if (mem.delete(k)) { delete pending[k]; removed.add(k); flush(); }
    },
    onMessage(fn) { sink = fn; messages.splice(0).forEach(m => fn(m[0], m[1])); },
    idle: () => !busy && !legacy && !removed.size && !Object.keys(pending).length,       // tests: everything is saved
    inFile: file,
  };
  root.GUI = root.GUI || {};
  root.GUI.settings = settings;
  root.GUI.boot = boot;
  if (legacy) flush();
  const t = settings.get("aw.theme");
  if (t === "light" || t === "dark") document.documentElement.dataset.theme = t;         // before the first paint
})(window);
