/* CS336 Companion — step-by-step animations: the engine.
   A lecture block { anim: "name" } becomes an empty <figure data-anim="name">; mountAnims(root) turns
   ANIMS[name] into a small slide deck whose shapes glide from one step to the next. Definitions live
   in anims/lecture-NN.js and are checked by scripts/check_anims.js. Each one is:
     title                 plain text
     note                  html under the figure: sources, and where the picture simplifies
     controls: [{ key, label, values, init, fmt }]      optional rows of choice buttons
     size(narrow) -> [w, h]                             the drawing area; w is 680, or 340 when narrow (phones)
     steps(state, narrow) -> [{ say, items: [shape, ...] }]
   say is the caption of the step: html without math. Shapes are matched by id between steps: the same
   id glides and recolors, a new id fades in, a missing one fades out. Later shapes are drawn on top.
   Build them with the helpers (x, y is the top left corner of a box, the middle of a dot or text):
     box(id, x, y, w, h, cls, text, { sub, size, r, from, o })     text may hold "\n"; sub is a small second line
     dot(id, x, y, r, cls, text, { size, from, o })
     text(id, x, y, text, { size, a: "start"|"middle"|"end", cls: "strong"|"mono"|"c1".."c4", from, o })
     line(id, x1, y1, x2, y2, { cls, head: "end"|"both", dash, wide, bend, from, o })   bend bows it sideways by n px
     cells(id, x, y, { cols, w, h, gap, size }, [[cls, text] | null, ...])              a grid with ids id.0, id.1, ...
   from: the id of a shape in the previous step; a new shape then glides out of it instead of fading in.
   o is opacity. cls for a box or dot: c1 c2 c3 c4 (tinted), solid plus one of those (filled), plain, off
   (gray), ghost (dashed outline). Colours are CSS classes, so the theme can change without a redraw. */
(function () {
  "use strict";
  const C = window.CS336;
  const ANIMS = {};

  // ---------- shapes ----------
  const box = (id, x, y, w, h, cls, t, opt) => ({ k: "box", id, x, y, w, h, cls: cls || "plain", t, ...opt });
  const dot = (id, x, y, r, cls, t, opt) => ({ k: "dot", id, x, y, r, cls: cls || "plain", t, ...opt });
  const text = (id, x, y, t, opt) => ({ k: "text", id, x, y, t, cls: "", ...opt });
  const line = (id, x1, y1, x2, y2, opt) => ({ k: "line", id, x1, y1, x2, y2, cls: "", ...opt });
  const cells = (id, x, y, { cols, w, h, gap = 3, size, r }, list) => list.map((c, i) => c && box(`${id}.${i}`,
    x + (i % cols) * (w + gap), y + Math.floor(i / cols) * (h + gap), w, h, c[0], c[1], { size, r })).filter(Boolean);
  C.animKit = { ANIMS, box, dot, text, line, cells };

  // ---------- drawing ----------
  const NS = "http://www.w3.org/2000/svg";
  const svgEl = tag => document.createElementNS(NS, tag);
  const set = (e, attrs) => { for (const k in attrs) e.setAttribute(k, attrs[k]); };
  function html(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  // The numbers that glide between steps.
  const GLIDE = { box: ["x", "y", "w", "h"], dot: ["x", "y", "r"], text: ["x", "y"], line: ["x1", "y1", "x2", "y2", "bend"] };
  const numbers = s => ({ o: s.o == null ? 1 : s.o, ...Object.fromEntries(GLIDE[s.k].map(k => [k, s[k] || 0])) });

  function create(s) {
    const g = svgEl("g");
    if (s.k === "box") g.append(svgEl("rect"));
    if (s.k === "dot") g.append(svgEl("circle"));
    if (s.k === "line") g.append(svgEl("path"), svgEl("path"));
    else g.append(svgEl("text"));
    return g;
  }

  // The parts that change at once: class, text, font size.
  function dress(g, s) {
    g.setAttribute("class", `an-${s.k} ${s.cls}${s.dash ? " dash" : ""}${s.wide ? " wide" : ""}`);
    if (s.k === "line") return;
    const t = g.lastChild, size = s.size || 13, rows = s.t == null || s.t === "" ? [] : String(s.t).split("\n").map(r => [r, size]);
    if (s.sub) rows.push([s.sub, Math.max(11, size - 2)]);
    t.replaceChildren(...rows.map(([r, px], i) => {
      const e = svgEl("tspan");
      set(e, { x: 0, "font-size": px, class: s.sub && i === rows.length - 1 ? "sub" : "" });
      e.textContent = r;
      return e;
    }));
    const heights = rows.map(r => r[1] * 1.25), total = heights.reduce((a, b) => a + b, 0);
    let y = -total / 2;
    rows.forEach((r, i) => { t.children[i].setAttribute("y", (y + heights[i] / 2 + r[1] * 0.36).toFixed(2)); y += heights[i]; });
    t.setAttribute("text-anchor", s.a || "middle");
  }

  function place(g, s, v) {
    g.setAttribute("opacity", v.o);
    const f = n => n.toFixed(2);
    if (s.k === "line") {
      const dx = v.x2 - v.x1, dy = v.y2 - v.y1, len = Math.hypot(dx, dy) || 1;
      const qx = (v.x1 + v.x2) / 2 - dy / len * v.bend * 2, qy = (v.y1 + v.y2) / 2 + dx / len * v.bend * 2;
      const size = s.wide ? 11 : 8;
      // An arrow head at (x, y) coming from (ax, ay), and the point where the shaft should stop.
      const tip = (x, y, ax, ay) => {
        const l = Math.hypot(x - ax, y - ay) || 1, ux = (x - ax) / l, uy = (y - ay) / l, bx = x - ux * size, by = y - uy * size;
        return { d: `M${f(x)} ${f(y)}L${f(bx - uy * size * 0.5)} ${f(by + ux * size * 0.5)}L${f(bx + uy * size * 0.5)} ${f(by - ux * size * 0.5)}Z`, bx, by };
      };
      const end = s.head ? tip(v.x2, v.y2, qx, qy) : null, start = s.head === "both" ? tip(v.x1, v.y1, qx, qy) : null;
      const a = start || { bx: v.x1, by: v.y1 }, b = end || { bx: v.x2, by: v.y2 };
      g.firstChild.setAttribute("d", `M${f(a.bx)} ${f(a.by)}Q${f(qx)} ${f(qy)} ${f(b.bx)} ${f(b.by)}`);
      g.lastChild.setAttribute("d", (start ? start.d : "") + (end ? end.d : ""));
      return;
    }
    g.setAttribute("transform", `translate(${f(v.x)} ${f(v.y)})`);
    if (s.k === "box") {
      set(g.firstChild, { width: f(Math.max(0, v.w)), height: f(Math.max(0, v.h)), rx: s.r == null ? 4 : s.r });
      g.lastChild.setAttribute("transform", `translate(${f(v.w / 2)} ${f(v.h / 2)})`);
    }
    if (s.k === "dot") g.firstChild.setAttribute("r", f(Math.max(0, v.r)));
  }

  // Where a new shape starts when it glides out of an old one.
  function origin(s, now, old) {
    const c = old.s.k === "box" ? [old.v.x + old.v.w / 2, old.v.y + old.v.h / 2]
      : old.s.k === "line" ? [(old.v.x1 + old.v.x2) / 2, (old.v.y1 + old.v.y2) / 2] : [old.v.x, old.v.y];
    if (s.k === "line") return { ...now, o: 0 };
    return { ...now, o: 0.2, x: c[0] - (s.k === "box" ? now.w / 2 : 0), y: c[1] - (s.k === "box" ? now.h / 2 : 0) };
  }

  const MOVE = 650;
  const still = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const ease = t => t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  const plain = h => h.replace(/<[^>]*>/g, "");

  function mount(fig) {
    const def = ANIMS[fig.dataset.anim];
    if (!def) { console.error("unknown animation", fig.dataset.anim); fig.remove(); return; }
    const state = {}, live = new Map(); // id -> { g, s, v }: element, shape and the numbers it shows now
    (def.controls || []).forEach(c => { state[c.key] = c.init; });
    let steps = [], at = 0, narrow = null, frame = 0, timer = 0;

    const controls = html("div", "chart-controls");
    controls.hidden = !(def.controls || []).length;
    (def.controls || []).forEach(c => controls.append(C.choiceGroup(c, v => { state[c.key] = v; pause(); build(); go(at, true); })));

    const svg = svgEl("svg");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", def.title);
    const bar = html("div", "anim-bar");
    const button = (label, fn) => { const b = html("button", "btn", label); b.type = "button"; b.addEventListener("click", fn); return b; };
    const play = button("Play", () => timer ? pause() : start());
    play.classList.add("anim-play");
    const back = button("Back", () => { pause(); go(at - 1, true); }), next = button("Next", () => { pause(); go(at + 1, true); });
    const slider = html("input"), count = html("output", "anim-count");
    Object.assign(slider, { type: "range", min: 1, step: 1 });
    slider.setAttribute("aria-label", "Step");
    slider.addEventListener("input", () => { pause(); go(slider.value - 1, true); });
    bar.append(play, back, next, slider, count);

    // Every caption is laid out in the same cell, so the page doesn't jump when they change.
    const caption = html("div", "anim-say"), said = html("p");
    said.setAttribute("aria-live", "polite");
    const list = html("details", "chart-table");
    list.append(html("summary", "", "Show the steps as text"), html("ol"));
    const note = html("figcaption", "chart-note");
    note.innerHTML = def.note;

    function build() {
      steps = def.steps(state, narrow);
      const [w, h] = def.size(narrow);
      svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
      svg.style.maxWidth = `${narrow ? 430 : 760}px`;
      at = Math.min(at, steps.length - 1);
      slider.max = steps.length;
      caption.replaceChildren(said, ...steps.map(s => {
        const p = html("p", "anim-sizer");
        p.setAttribute("aria-hidden", "true");
        p.innerHTML = s.say;
        return p;
      }));
      list.lastChild.innerHTML = steps.map(s => `<li>${s.say}</li>`).join("");
    }

    function go(i, glide) {
      at = Math.max(0, Math.min(steps.length - 1, i));
      const step = steps[at], moves = [], wanted = new Set(step.items.map(s => s.id));
      const before = new Map([...live].map(([id, e]) => [id, { s: e.s, v: e.v }]));
      live.forEach((e, id) => { if (!wanted.has(id)) moves.push({ e, a: e.v, b: { ...e.v, o: 0 }, gone: id }); });
      step.items.forEach(s => {
        const now = numbers(s);
        let e = live.get(s.id), a;
        if (e && e.s.k === s.k) { a = e.v; e.s = s; }
        else {
          if (e) e.g.remove();
          const old = s.from && before.get(s.from);
          a = old ? origin(s, now, old) : { ...now, o: 0 };
          e = { g: create(s), s, v: a };
          live.set(s.id, e);
        }
        dress(e.g, s);
        svg.append(e.g);
        moves.push({ e, a, b: now });
      });
      said.innerHTML = step.say;
      slider.value = at + 1;
      slider.setAttribute("aria-valuetext", `Step ${at + 1} of ${steps.length}: ${plain(step.say)}`);
      count.textContent = `${at + 1} / ${steps.length}`;
      back.disabled = at === 0;
      next.disabled = at === steps.length - 1;
      label();

      cancelAnimationFrame(frame);
      const paint = t => moves.forEach(m => {
        const v = {};
        for (const k in m.b) v[k] = m.a[k] + (m.b[k] - m.a[k]) * t;
        m.e.v = v;
        place(m.e.g, m.e.s, v);
        if (t === 1 && m.gone && live.get(m.gone) === m.e) { m.e.g.remove(); live.delete(m.gone); }
      });
      if (!glide || still()) return paint(1);
      let t0 = null;
      const tick = now => {
        if (t0 == null) t0 = now;
        const t = Math.min(1, (now - t0) / MOVE);
        paint(t === 1 ? 1 : ease(t));
        if (t < 1) frame = requestAnimationFrame(tick);
      };
      paint(0);
      frame = requestAnimationFrame(tick);
    }

    function label() { play.textContent = timer ? "Pause" : at === steps.length - 1 ? "Replay" : "Play"; }
    function pause() { clearTimeout(timer); timer = 0; said.setAttribute("aria-live", "polite"); label(); }
    function wait() {
      // Time to watch the move and read the caption, at about 16 characters a second.
      timer = setTimeout(() => {
        go(at + 1, true);
        if (at < steps.length - 1) wait(); else pause();
      }, MOVE + Math.max(1400, plain(steps[at].say).length * 62));
    }
    function start() {
      said.setAttribute("aria-live", "off");
      if (at === steps.length - 1) go(0, true); else if (at === 0) go(1, true);
      if (at < steps.length - 1) wait();
      label();
    }

    fig.append(html("div", "chart-title", def.title), controls, svg, bar, caption, list, note);
    const fit = () => {
      const now = fig.clientWidth < 560;
      if (now === narrow) return;
      narrow = now;
      live.forEach(e => e.g.remove());
      live.clear();
      build();
      go(at, false);
    };
    fit();
    new ResizeObserver(fit).observe(fig);
  }

  C.mountAnims = root => root.querySelectorAll("figure[data-anim]").forEach(mount);
})();
