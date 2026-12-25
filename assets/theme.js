/* CS336 Companion — colour theme.
   Loaded synchronously in <head>, before the stylesheet, so the page never paints in the
   wrong theme. The choice is "auto" (follow the system), "light" or "dark"; the resolved
   theme goes on <html data-theme>, and "cs-theme" fires on document when it changes. */
(function () {
  "use strict";
  const C = window.CS336 = window.CS336 || {};
  const KEY = "cs336_theme";
  const CHOICES = ["auto", "light", "dark"];
  const LABEL = { auto: "Auto", light: "Light", dark: "Dark" };
  const system = window.matchMedia("(prefers-color-scheme: dark)");

  function stored() {
    try { const t = localStorage.getItem(KEY); return CHOICES.includes(t) ? t : "auto"; }
    catch (e) { return "auto"; }
  }
  let choice = stored();

  function apply() {
    const theme = choice === "auto" ? (system.matches ? "dark" : "light") : choice;
    const root = document.documentElement;
    const changed = root.dataset.theme !== theme;
    root.dataset.theme = theme;
    paint();
    if (changed) document.dispatchEvent(new CustomEvent("cs-theme", { detail: theme }));
  }

  function paint() {
    document.querySelectorAll(".theme-btn").forEach(b => {
      const next = CHOICES[(CHOICES.indexOf(choice) + 1) % CHOICES.length];
      b.dataset.choice = choice;
      b.querySelector(".theme-lbl").textContent = LABEL[choice];
      b.setAttribute("aria-label", `Colour theme: ${LABEL[choice]}. Switch to ${LABEL[next]}.`);
      b.title = `Theme: ${LABEL[choice]}`;
    });
  }

  function setTheme(t) {
    if (!CHOICES.includes(t)) return;
    choice = t;
    try { localStorage.setItem(KEY, t); } catch (e) {}
    apply();
  }

  C.setTheme = setTheme;
  system.addEventListener("change", apply);
  window.addEventListener("storage", e => { if (e.key === KEY) { choice = stored(); apply(); } });
  document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll(".theme-btn").forEach(b => {
      b.onclick = () => setTheme(CHOICES[(CHOICES.indexOf(choice) + 1) % CHOICES.length]);
    });
    paint();
  });
  apply();
})();
