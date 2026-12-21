/* M15: Help > Diagnostics Report. What this window can say about its own build and graphics, for a defect report.
 *   Shown as text in a dialog; the user reads it and copies it if they want to. Nothing is sent, uploaded or written.
 *   Not collected: project contents, file names or paths, the workspace location, user or computer names, serial numbers.
 *   A value the page cannot obtain reliably is written as "unavailable", never estimated.
 *   Hardware outside the browser (CPU, memory, driver, Windows build) is collected by the separate script
 *   Collect-QuiverDiagnostics.ps1 of the acceptance package, which also shows its result before anything is shared. */
(function (root) {
  "use strict";
  const U = "unavailable";
  // Free text (error messages, build problems, renderer reasons) is filtered before it enters the report (Codex review B,
  // finding 7): drive, UNC and file: paths become <path> (up to the next quote or the end: a path may contain spaces), URLs other than the own loopback server become <url>, long
  // identifiers (16+ letters/digits, e.g. serials, tokens) become <id>, and the text is shortened.
  function safe(x, n) {
    if (x === null || x === undefined || x === "") return U;
    return String(x).replace(/(file:\/\/\/?)?(\b[A-Za-z]:[\\/]|\\\\)[^"'<>|\n]*/g, "<path>")
      .replace(/https?:\/\/(?!127\.0\.0\.1[:/])[^\s"'<>]+/g, "<url>")
      .replace(/\b(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{16,}\b/g, "<id>")
      .slice(0, n || 160);
  }
  const val = (x) => (x === null || x === undefined || x === "") ? U : String(x);     // never the text "null"

  function webgl2Probe() {                         // a separate, throw-away context: the drawing views are not touched
    const c = document.createElement("canvas");
    let gl = null;
    try { gl = c.getContext("webgl2"); } catch (e) { return { available: false, reason: safe(e && e.message || e) }; }
    if (!gl) return { available: false, reason: "the browser offers no WebGL2 context" };
    const e = gl.getExtension("WEBGL_debug_renderer_info");
    const gpu = val(gl.getParameter(e ? e.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
    const out = { available: true, gpu, vendor: val(gl.getParameter(e ? e.UNMASKED_VENDOR_WEBGL : gl.VENDOR)), version: val(gl.getParameter(gl.VERSION)),
                  shading_language: val(gl.getParameter(gl.SHADING_LANGUAGE_VERSION)), max_texture_size: val(gl.getParameter(gl.MAX_TEXTURE_SIZE)),
                  software: /swiftshader|llvmpipe|softpipe|basic render|software|warp/i.test(gpu) };
    const x = gl.getExtension("WEBGL_lose_context"); if (x) x.loseContext();
    return out;
  }

  function drawTiming(view) {                      // median time of 10 synchronous redraws of the visible 3-D view, this computer only
    if (!view || typeof view.draw !== "function" || !view.c || !view.c.offsetWidth) return U;
    const t = [];
    for (let i = 0; i < 10; i++) { const t0 = performance.now(); view.draw(); t.push(performance.now() - t0); }
    t.sort((a, b) => a - b);
    return { median_ms: +((t[4] + t[5]) / 2).toFixed(2), max_ms: +t[9].toFixed(2), redraws: 10,
             note: "time to issue one redraw from the page; the graphics device may finish later; no comparison value" };
  }

  async function report() {
    const G = root.__gui, R = root.GUI.render;
    let v = null;
    try { v = await (await fetch("/api/version")).json(); } catch (e) { v = null; }
    const b = v && v.build || {};
    const view = G ? (G.reprEff && G.reprEff() === "fe" ? G.fe : G.vp) : null;
    let rend = U;
    try { const d = R.describe(view); rend = { preference: d.preference, active: d.active, state: d.state, code: d.code || "", reason: d.reason ? safe(d.reason) : "", gpu: d.info ? val(d.info.gpu) : U }; } catch (e) { /* no 3-D view yet */ }
    const ua = navigator.userAgent, edge = /Edg\/([\d.]+)/.exec(ua);
    return {
      schema: "quiver-diagnostics-page/1",
      created_utc: new Date().toISOString().replace(/\.\d+Z$/, "Z"),
      quiver: { version: v ? v.version : U, kind: b.kind || U, commit: b.commit || U, built_utc: b.built_utc || U, exe_sha256: b.exe_sha256 || U,
                api_version: v ? v.api_version : U, packaged: v ? v.packaged : U, build_problem: b.problem ? safe(b.problem, 240) : "" },
      web_engine: { webview2_or_edge_version: edge ? edge[1] : U, user_agent: ua, language: navigator.language || U },
      display: { screen_css_px: [screen.width, screen.height], device_pixel_ratio: root.devicePixelRatio,
                 screen_physical_px_estimate: [Math.round(screen.width * root.devicePixelRatio), Math.round(screen.height * root.devicePixelRatio)],
                 window_css_px: [root.innerWidth, root.innerHeight], colour_depth: screen.colorDepth, theme: document.documentElement.dataset.theme || U },
      webgl2: webgl2Probe(),
      renderer_in_use: rend,
      performance: { current_view_redraw: drawTiming(view), logical_processors_reported_by_browser: navigator.hardwareConcurrency || U },
      page_errors_since_start: Array.isArray(root.__guiErrors) ? root.__guiErrors.length : U,
      privacy: "No project content, file names, user or computer names. Paths, other URLs and long identifiers in error texts are replaced by <path>, <url>, <id>. " +
               "The graphics adapter and web-engine names are included. Read the report before you share it. Nothing was sent anywhere.",
    };
  }

  async function show() {
    const r = await report(), txt = JSON.stringify(r, null, 1);
    const esc = (s) => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
    document.querySelector("#modal-title").textContent = "Diagnostics report";
    document.querySelector("#modal-body").innerHTML =
      `<p>This text describes this Quiver build, the web engine and the graphics of this computer. Read it before you share it. ` +
      `Quiver sends nothing; copy it into your issue report only if you want to.</p>` +
      `<p class="muted small">It contains no project content, file names, user or computer names. Paths and identifiers in error texts are replaced; ` +
      `the names of the graphics adapter and the web engine are included. ` +
      `Values the page cannot read reliably say "unavailable".</p>` +
      `<textarea id="diag-text" class="mono small" rows="22" style="width:100%" readonly aria-label="Diagnostics report">${esc(txt)}</textarea>` +
      `<p><button id="diag-copy">Copy to clipboard</button> <span id="diag-msg" class="muted small" role="status"></span></p>`;
    document.querySelector("#modal").hidden = false;
    document.querySelector("#diag-copy").addEventListener("click", async () => {
      const m = document.querySelector("#diag-msg"), t = document.querySelector("#diag-text");
      try { await navigator.clipboard.writeText(t.value); m.textContent = "copied"; }
      catch (e) { t.focus(); t.select(); m.textContent = "the clipboard is not available here: the text is selected, press Ctrl+C"; }
    });
    return r;
  }

  root.GUI = root.GUI || {};
  root.GUI.diagnostics = { report, show };
})(window);
