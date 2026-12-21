/* Collects uncaught page errors (checked by the browser tests; also shown in the diagnostics console). */
window.__guiErrors = [];
window.addEventListener("error", e => window.__guiErrors.push(String(e.message || e)));
window.addEventListener("unhandledrejection", e => window.__guiErrors.push("promise: " + String(e.reason && e.reason.message || e.reason)));
