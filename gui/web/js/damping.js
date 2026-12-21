/* M10.3a damping presentation - DISPLAY ONLY: the stored g, p and stability record are never changed.
 *
 * Stored convention (tools/aerocase/flutterio.py; CLAUDE.md §3): time dependence e^{+i omega t}, p-k eigenvalue
 * p = omega (gamma + i) with omega = Im p > 0 for an oscillatory root, g = 2 gamma = 2 Re p / Im p (g > 0: growing,
 * unstable; g < 0: decaying, stable). Checked on every stored oscillatory point (tests/unit/test_gui_m10_3a.py).
 *
 * Classical modal damping ratio of the SAME root, written p = -zeta omega_n + i omega_n sqrt(1 - zeta^2), omega_n = |p|:
 *     zeta = -Re p / |p| = -gamma / sqrt(1 + gamma^2) = -g / sqrt(4 + g^2)          (exact; zeta > 0: stable)
 *     g    = -2 zeta / sqrt(1 - zeta^2)                                             (inverse, |zeta| < 1)
 * g = -2 zeta holds only to first order (|g| << 1); it is NOT used. zeta is a strictly decreasing function of g with
 * zeta = 0 <=> g = 0 <=> Re p = 0, so every g = 0 crossing (flutter onset / recovery) is at the same velocity in both
 * presentations. Only oscillatory roots carry g and zeta here; a real root (static divergence) is never drawn as a
 * damping curve and is never classified as oscillatory flutter.
 */
(function () {
  "use strict";
  // zeta from the stored eigenvalue; null for a non-oscillatory root (Im p <= 0) or missing data
  function zetaFromP(re, im) {
    if (re == null || im == null || !(im > 0)) return null;
    return -re / Math.hypot(re, im);
  }
  function zetaFromG(g) { return g == null || !isFinite(g) ? null : -g / Math.sqrt(4 + g * g); }
  function gFromZeta(z) { return z == null || !(Math.abs(z) < 1) ? null : -2 * z / Math.sqrt(1 - z * z); }
  // the value plotted for branch b at sweep point i in presentation mode ("g" | "zeta"); the stored g gates it, so a
  // point without a stored oscillatory g (gap) has no zeta either
  function value(mode, b, i) {
    const g = b.g[i];
    if (g == null) return null;
    return mode === "zeta" ? zetaFromP(b.p.re[i], b.p.im[i]) : g;
  }
  const LABEL = {
    g: { axis: "damping g = 2 Re p / Im p [-]", sym: "g", stable: "stable (g < 0)", unstable: "unstable (g > 0)",
         crossing: "g = 0 crossing", up: "unstable" },
    zeta: { axis: "damping ratio ζ = −Re p / |p| [-]", sym: "ζ", stable: "stable (ζ > 0)",
            unstable: "unstable (ζ < 0)", crossing: "ζ = 0 crossing (= g = 0)", up: "stable" }
  };
  window.GUI = window.GUI || {};
  window.GUI.damping = { zetaFromP, zetaFromG, gFromZeta, value, LABEL };
})();
