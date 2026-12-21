/* M14: which renderer draws a 3-D view, and what happens when the graphics device fails (docs/m14_preregistration.md).
 *   preference   auto | webgl2 | canvas2d, stored as "aw.renderer" with the other display settings (GUI.settings, M13.2)
 *   auto         WebGL2 when the start-up check passes on a hardware device, else Canvas 2D
 *   webgl2       also on a software device; a failure still falls back to Canvas 2D
 * A view (GUI.Scene / GUI.Viewport) asks `use(view)` at every draw. Any failure turns that view to Canvas 2D at once, with
 * the reason; model, mode, camera, selection and colours belong to the view and are not touched. A lost context is taken
 * up again when the browser restores it (at most MAX_LOST times). */
(function (root) {
  "use strict";
  const KEY = "aw.renderer", CHOICES = ["auto", "webgl2", "canvas2d"], MAX_LOST = 3, RETRY_MS = [3000, 20000];
  const NAMES = { webgl2: "WebGL2", canvas2d: "Canvas 2D" };
  const views = new Set(), listeners = [], early = [];
  let pref = null;
  const LS = () => root.GUI.settings;
  function preference() { if (pref == null) { const v = LS() && LS().get(KEY); pref = CHOICES.includes(v) ? v : "auto"; } return pref; }
  const say = (level, text) => (listeners.length ? listeners.forEach(f => f(level, text)) : text && early.push([level, text]));       // level "state": only the status line changed

  function release(view) {
    const q = view.render;
    if (q.backend) { try { q.backend.clear(); q.backend.r.dispose(); } catch (e) { /* a lost context has nothing left to free */ } }
    if (q.canvas) q.canvas.remove();
    q.backend = q.canvas = null; view._gl = null;                     // a hidden view is not drawn: nothing may keep the old renderer
  }
  function fail(view, e, level) {                      // Canvas 2D from now on; the reason stays visible in the View menu
    const q = view.render, retry = e.code === "NO_CONTEXT" && q.tries <= RETRY_MS.length;
    release(view); q.state = "failed"; q.code = e.code || "ERROR"; q.reason = e.message || String(e);
    if (retry && !q.timer) q.timer = setTimeout(() => { q.timer = null; if (q.state === "failed" && preference() !== "canvas2d") { q.state = "new"; view.draw(); } }, RETRY_MS[q.tries - 1]);
    if (q.said !== q.reason) { q.said = q.reason; say(level || "warn", `3-D view: ${q.reason}. Canvas 2D is used; model, results and settings are unchanged.`); }
    say("state");
  }
  function lost(view) {                                // the browser may give the context back (webglcontextrestored)
    const q = view.render; if (q.state !== "ok") return;
    q.lost++; q.backend = null; view._gl = null; q.canvas.hidden = true; q.code = "LOST"; q.state = q.lost > MAX_LOST ? "failed" : "lost";
    q.reason = q.lost > MAX_LOST ? `the graphics context was lost ${q.lost} times` : "the graphics context was lost; waiting for the graphics device";
    say("warn", `3-D view: ${q.reason}. Canvas 2D is used; model, results and settings are unchanged.`); say("state");
  }
  function create(view) {
    const q = view.render, c = q.canvas = document.createElement("canvas"); q.tries++;
    c.className = "gl-under"; c.setAttribute("aria-hidden", "true"); view.c.insertAdjacentElement("afterend", c);
    c.addEventListener("webglcontextlost", (ev) => { ev.preventDefault(); if (q.canvas !== c) return; lost(view); view.draw(); });     // not for our own dispose()
    c.addEventListener("webglcontextrestored", () => {
      if (q.canvas !== c || q.state !== "lost") return;
      try { start(view); c.hidden = false; say("info", "3-D view: the graphics device is available again, WebGL2 is used"); } catch (e) { fail(view, e); }
      view.draw();
    });
    start(view);
  }
  function start(view) {
    const q = view.render;
    let r = null;
    try { r = new root.GUI.GLRenderer(q.canvas); }
    catch (e) { if (e.code !== "NO_CONTEXT") { const g = q.canvas.getContext("webgl2"), x = g && g.getExtension("WEBGL_lose_context"); if (x) x.loseContext(); } throw e; }
    q.info = r.info;
    if (r.info.software && preference() === "auto") { r.dispose(); throw Object.assign(new Error(`the browser offers only software WebGL2 (${r.info.gpu})`), { code: "SOFTWARE" }); }
    q.backend = new view.GLBackend(r); q.state = "ok"; q.tries = 0; q.reason = q.code = q.said = ""; say("state");
  }

  root.GUI = root.GUI || {};
  root.GUI.render = {
    CHOICES, preference,
    // a view that may be drawn with WebGL2; its context is created at its first draw
    attach(view, Backend) {
      view.GLBackend = Backend; view.render = { state: "new", backend: null, canvas: null, tries: 0, lost: 0, reason: "", code: "", said: "", info: null, timer: null };
      views.add(view); view.draw();
    },
    detach(view) { if (view.render) { clearTimeout(view.render.timer); release(view); views.delete(view); view.render = null; } },
    // the WebGL2 backend of this view, or null: draw with Canvas 2D
    use(view) {
      const q = view.render; if (!q || preference() === "canvas2d") return null;
      if (q.state === "new") { try { create(view); } catch (e) { fail(view, e, e.code === "SOFTWARE" ? "info" : "warn"); } }
      return q.state === "ok" ? q.backend : null;
    },
    failed(view, e) { if (e.code === "LOST") lost(view); else fail(view, e); },         // an error while drawing or picking
    setPreference(p) {
      if (!CHOICES.includes(p)) return;
      pref = p; if (LS()) LS().set(KEY, p);
      for (const v of views) {
        const q = v.render; clearTimeout(q.timer); q.timer = null;
        if (p === "canvas2d" || q.state !== "ok" || (p === "auto" && q.info.software)) { release(v); Object.assign(q, { state: "new", tries: 0, lost: 0, reason: "", code: "", said: "" }); }
        v.draw();
      }
      say("state");
    },
    describe(view) {
      const q = view.render, active = q && q.state === "ok" && preference() !== "canvas2d" ? "webgl2" : "canvas2d";
      return { preference: preference(), active, name: NAMES[active], state: q ? q.state : "none", reason: q && preference() !== "canvas2d" ? q.reason : "", code: q ? q.code : "", info: q ? q.info : null };
    },
    memory(view) { const q = view.render; return q && q.backend ? q.backend.r.bytes : 0; },        // bytes of the model: buffers and colour codes (not the picture itself, nor about 1 kB of fixed tables)
    onMessage(f) { listeners.push(f); early.splice(0).forEach(m => f(m[0], m[1])); },
  };
})(window);
