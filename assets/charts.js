/* CS336 Companion — interactive graphs: the drawing engine.
   A lecture block { chart: "name" } becomes an empty <figure data-chart="name">; mountCharts(root)
   draws CHARTS[name] into it. Definitions live in charts/<unit>.js and are checked by
   scripts/check_charts.js. Each one is a function of its control values:
     title, note                                        note is html: sources and assumptions
     controls: [{ key, label, values, init, fmt }]      a slider each; choice: true gives buttons instead
     draw(state) -> { plots, say }                      say is the one-line reading under the graph
   Line plot: { title, x, y, series, dots, mark, extra, sample }
     x, y: { min, max, log, ticks, label, fmt, tick }   see axis(); x also takes name (for the tooltip)
                                                        and step or at: [values], which the crosshair snaps to
     series: { name, cls, f(x), dash?(x), tag?: [x, dx, dy, anchor], hide?, unlisted? }
                                                        f may return null where the line should break
     mark: { x, label }                                 a labelled vertical line
     sample: [x, ...]                                   the rows of the table view
   Row plot: { title, x, rows, mark, stub }             horizontal, one row per item
     rows: [{ label, parts: [{ name, cls, v }], value? }]
                                                        linear x: stacked bars from 0, labelled with the total
                                                        log x: a dot per part, or a span where v is [low, high]
     stub                                               heading for the row labels in the table view
   cls is s1, s2, s3 or ref (gray, for context). Colours are CSS classes, so the theme can change
   without a redraw. */
(function () {
  "use strict";
  const C = window.CS336;

  // ---------- numbers ----------
  const SUP = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
  const pow10 = e => "10" + String(e).split("").map(c => SUP[c]).join("");
  // Three significant figures, with thousands separators and no trailing zeros.
  const num = v => Number(v.toPrecision(v >= 1000 ? 4 : 3)).toLocaleString("en-US", { maximumSignificantDigits: 4 });
  const sci = v => { const e = Math.floor(Math.log10(v) + 1e-9); return `${(v / Math.pow(10, e)).toFixed(1)}×${pow10(e)}`; };
  const pct = v => v >= 0.9995 && v < 1 ? ">99.9%" : v > 0 && v < 0.00001 ? "<0.001%" : v > 0 && v < 0.001 ? `${num(v * 100)}%` : `${(v * 100).toFixed(1).replace(/\.0$/, "")}%`;
  const signed = v => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(2);
  const minus = v => String(v).replace("-", "−");
  const range = (a, b, step) => Array.from({ length: Math.round((b - a) / step) + 1 }, (_, i) => +(a + i * step).toFixed(4));

  // ---------- charts ----------
  const CHARTS = {};
  C.chartKit = { CHARTS, num, sci, pow10, pct, signed, minus, range };

  // ---------- drawing ----------
  const NS = "http://www.w3.org/2000/svg";
  function el(tag, attrs, text) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    return e;
  }
  function html(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  // An axis maps [min, max] to pixels [p0, p1], linearly or by log10.
  function axis(a, p0, p1) {
    const g = a.log ? Math.log10 : v => v, lo = g(a.min), hi = g(a.max);
    return {
      to: v => p0 + (g(Math.max(v, a.log ? 1e-300 : -Infinity)) - lo) / (hi - lo) * (p1 - p0),
      from: p => { const t = lo + clamp((p - p0) / (p1 - p0), 0, 1) * (hi - lo); return a.log ? Math.pow(10, t) : t; },
    };
  }
  function niceTicks(max) {
    const raw = max / 4, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= raw);
    return range(0, Math.floor(max / step), 1).map(i => i * step);
  }

  // Width of a label at the graph's 12px sans, to reserve room for it.
  const pen = document.createElement("canvas").getContext("2d");
  const textW = t => { pen.font = `500 12px ${getComputedStyle(document.documentElement).getPropertyValue("--sans")}`; return pen.measureText(t).width; };

  let uid = 0;
  function drawPlot(box, p, label) {
    const W = Math.max(240, box.clientWidth), H = p.title ? 230 : 300;
    const yTicks = (p.y.ticks || niceTicks(p.y.max)).map(v => [v, (p.y.tick || p.y.fmt)(v)]);
    const m = { l: Math.max(48, ...yTicks.map(t => textW(t[1]) + 10)), r: 14, t: p.mark ? 46 : 30, b: 44 };
    const X = axis(p.x, m.l, W - m.r), Y = axis(p.y, H - m.b, m.t);
    const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, tabindex: 0, role: "img", "aria-label": `${label}. Use the arrow keys to read values.` });
    const id = `chart-clip-${++uid}`;
    const clip = el("clipPath", { id });
    clip.append(el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b }));
    svg.append(clip);

    svg.append(el("text", { x: 0, y: 14, class: "ax-title" }, p.y.label));
    yTicks.forEach(([v, text]) => {
      const y = Y.to(v);
      svg.append(el("line", { x1: m.l, x2: W - m.r, y1: y, y2: y, class: "grid" }));
      svg.append(el("text", { x: m.l - 8, y: y + 4, "text-anchor": "end", class: "tick" }, text));
    });
    p.x.ticks.forEach(v => {
      const text = (p.x.tick || p.x.fmt)(v), half = textW(text) / 2;
      svg.append(el("text", { x: Math.min(X.to(v), W - 2 - half), y: H - m.b + 18, "text-anchor": "middle", class: "tick" }, text));
    });
    svg.append(el("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle", class: "ax-title" }, p.x.label));

    if (p.mark && p.mark.x > p.x.min) {
      const x = X.to(p.mark.x), left = x > W * 0.6;
      svg.append(el("line", { x1: x, x2: x, y1: m.t - 2, y2: H - m.b, class: "mark" }));
      svg.append(el("text", { x: x + (left ? 4 : -4), y: m.t - 5, "text-anchor": left ? "end" : "start", class: "lbl" }, p.mark.label));
    }

    const lines = el("g", { "clip-path": `url(#${id})` });
    p.series.forEach(s => {
      const runs = [];
      const steps = Math.round((W - m.l - m.r) / 2);
      for (let i = 0; i <= steps; i++) {
        const px = m.l + (W - m.l - m.r) * i / steps, v = X.from(px), dashed = !!(s.dash && s.dash(v));
        const val = s.f(v);
        if (val == null) { if (runs.length) runs.push({ dashed: null, pts: [] }); continue; }
        const pt = `${px.toFixed(1)},${clamp(Y.to(val), -500, H + 500).toFixed(1)}`;
        const run = runs[runs.length - 1];
        if (!run || run.dashed !== dashed) { if (run && run.dashed !== null) run.pts.push(pt); runs.push({ dashed, pts: [pt] }); }
        else run.pts.push(pt);
      }
      runs.forEach(r => lines.append(el("polyline", { points: r.pts.join(" "), class: `line ${s.cls}${r.dashed ? " dashed" : ""}` })));
      if (s.tag) svg.append(el("text", { x: X.to(s.tag[0]) + s.tag[1], y: Y.to(s.f(s.tag[0])) + s.tag[2], "text-anchor": s.tag[3], class: "lbl" }, s.name));
    });
    svg.append(lines);
    (p.dots || []).forEach(d => {
      const x = X.to(d.x), y = Y.to(d.y);
      svg.append(el("circle", { cx: x, cy: y, r: 5, class: `dot ${d.cls}` }));
      if (d.label) svg.append(el("text", { x: x + d.dx, y: y + d.dy, "text-anchor": d.anchor, class: "lbl" }, d.label));
    });

    // Crosshair and tooltip, driven by the pointer or the arrow keys.
    const cross = el("line", { y1: m.t, y2: H - m.b, class: "cross", visibility: "hidden" });
    svg.append(cross);
    const tip = html("div", "chart-tip");
    tip.setAttribute("role", "status");
    tip.hidden = true;
    let at = null;
    function show(px) {
      let v = X.from(px);
      if (p.x.at) v = p.x.at.reduce((a, b) => Math.abs(X.to(b) - px) < Math.abs(X.to(a) - px) ? b : a);
      else if (p.x.step) v = clamp(Math.round(v / p.x.step) * p.x.step, p.x.min, p.x.max);
      at = X.to(v);
      cross.setAttribute("x1", at); cross.setAttribute("x2", at); cross.setAttribute("visibility", "visible");
      tip.replaceChildren(html("div", "tip-x", `${p.x.fmt(v)} ${p.x.name}`));
      const row = (cls, value, name) => {
        const r = html("div", "tip-row");
        r.append(html("i", `key ${cls}`), html("b", "", value), html("span", "", name));
        tip.append(r);
      };
      p.series.filter(s => !s.hide).forEach(s => { const y = s.f(v); if (y != null) row(s.cls, p.y.fmt(y), s.name); });
      (p.extra ? p.extra(v) : []).forEach(([name, value]) => row("none", value, name));
      tip.hidden = false;
      const w = tip.offsetWidth;
      tip.style.left = `${clamp(at + 12 + w > W ? at - 12 - w : at + 12, 0, Math.max(0, W - w))}px`;
      tip.style.top = `${m.t + 18}px`;
    }
    function hide() { at = null; tip.hidden = true; cross.setAttribute("visibility", "hidden"); }
    const move = e => show(e.clientX - svg.getBoundingClientRect().left);
    svg.addEventListener("pointermove", move);
    svg.addEventListener("pointerdown", move);
    svg.addEventListener("pointerleave", () => { if (document.activeElement !== svg) hide(); });
    svg.addEventListener("blur", hide);
    svg.addEventListener("keydown", e => {
      if (e.key === "Escape") return hide();
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      e.preventDefault();
      if (p.x.at && at != null) {
        const i = p.x.at.findIndex(v => Math.abs(X.to(v) - at) < 0.5) + (e.key === "ArrowRight" ? 1 : -1);
        return show(X.to(p.x.at[clamp(i, 0, p.x.at.length - 1)]));
      }
      const px = p.x.step ? Math.max(8, X.to(p.x.min + p.x.step) - X.to(p.x.min)) : 8;
      show(at == null ? (m.l + W - m.r) / 2 : at + (e.key === "ArrowRight" ? px : -px));
    });

    box.replaceChildren(svg, tip);
  }

  const rowTotal = r => r.parts.reduce((sum, q) => sum + q.v, 0);
  const partText = (p, v) => Array.isArray(v) ? `${p.x.fmt(v[0])} to ${p.x.fmt(v[1])}` : p.x.fmt(v);
  const rowText = (p, r) => r.value != null ? r.value : p.x.log ? (r.parts.length === 1 ? partText(p, r.parts[0].v) : "") : p.x.fmt(rowTotal(r));

  function drawRows(box, p, label) {
    const W = Math.max(240, box.clientWidth);
    const stub = Math.max(...p.rows.map(r => textW(r.label))) + 12, beside = stub < W * 0.36;
    const step = beside ? 30 : 46, thick = 16;
    const m = { l: beside ? stub : 2, r: Math.max(16, ...p.rows.map(r => textW(rowText(p, r)) + 12)), t: p.mark ? 24 : 4, b: 44 };
    const H = m.t + step * p.rows.length + m.b, base = H - m.b;
    const X = axis(p.x, m.l, W - m.r);
    const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, tabindex: 0, role: "img", "aria-label": `${label}. Use the up and down arrow keys to read values.` });

    (p.x.ticks || niceTicks(p.x.max)).forEach((v, i) => {
      const x = X.to(v);
      svg.append(el("line", { x1: x, x2: x, y1: m.t, y2: base, class: "grid" }));
      svg.append(el("text", { x, y: base + 18, "text-anchor": i === 0 && !beside ? "start" : "middle", class: "tick" }, (p.x.tick || p.x.fmt)(v)));
    });
    svg.append(el("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle", class: "ax-title" }, p.x.label));

    const band = el("rect", { x: 0, width: W, height: step, class: "band", visibility: "hidden" });
    svg.append(band);
    p.rows.forEach((r, i) => {
      const top = m.t + step * i, y = beside ? top + step / 2 : top + step - thick / 2 - 4;
      svg.append(el("text", { x: beside ? m.l - 10 : m.l, y: beside ? y + 4 : top + 14, "text-anchor": beside ? "end" : "start", class: "lbl" }, r.label));
      let end = m.l;
      if (p.x.log) {
        svg.append(el("line", { x1: m.l, x2: W - m.r, y1: y, y2: y, class: "grid" }));
        r.parts.forEach(q => {
          const [a, b] = Array.isArray(q.v) ? q.v.map(X.to) : [X.to(q.v), X.to(q.v)];
          if (b > a) svg.append(el("line", { x1: a, x2: b, y1: y, y2: y, class: `span ${q.cls}` }));
          else svg.append(el("circle", { cx: a, cy: y, r: 6, class: `dot ${q.cls}` }));
          end = Math.max(end, b + 4);
        });
      } else {
        let sum = 0;
        r.parts.filter(q => q.v > 0).forEach(q => {
          const a = X.to(sum), b = X.to(sum += q.v);
          // The 2px gap separates stacked parts; a very thin part keeps at least 1px.
          svg.append(el("rect", { x: a, y: y - thick / 2, width: Math.max(1, b - a - (r.parts.length > 1 ? 2 : 0)), height: thick, rx: 2, class: `bar ${q.cls}` }));
          end = b;
        });
      }
      svg.append(el("text", { x: end + 7, y: y + 4, class: "lbl val" }, rowText(p, r)));
    });
    if (p.mark) {
      const x = X.to(p.mark.x), left = x > W * 0.6;
      svg.append(el("line", { x1: x, x2: x, y1: m.t - 4, y2: base, class: "mark" }));
      svg.append(el("text", { x: x + (left ? 4 : -4), y: m.t - 9, "text-anchor": left ? "end" : "start", class: "lbl" }, p.mark.label));
    }

    const tip = html("div", "chart-tip");
    tip.setAttribute("role", "status");
    tip.hidden = true;
    let at = null;
    function show(i) {
      at = clamp(i, 0, p.rows.length - 1);
      const r = p.rows[at], top = m.t + step * at;
      band.setAttribute("y", top); band.setAttribute("visibility", "visible");
      tip.replaceChildren(html("div", "tip-x", r.label));
      r.parts.forEach(q => {
        const line = html("div", "tip-row");
        line.append(html("i", `key ${p.x.log ? "round" : "box"} ${q.cls}`), html("b", "", partText(p, q.v)), html("span", "", q.name));
        tip.append(line);
      });
      tip.hidden = false;
      tip.style.left = `${Math.max(0, W - tip.offsetWidth)}px`;
      tip.style.top = `${top + step + 4}px`; // below the row, over the axis if need be: rows already read stay visible
    }
    function hide() { at = null; tip.hidden = true; band.setAttribute("visibility", "hidden"); }
    const move = e => {
      const y = e.clientY - svg.getBoundingClientRect().top;
      if (y < m.t || y > base) hide(); else show(Math.floor((y - m.t) / step));
    };
    svg.addEventListener("pointermove", move);
    svg.addEventListener("pointerdown", move);
    svg.addEventListener("pointerleave", () => { if (document.activeElement !== svg) hide(); });
    svg.addEventListener("blur", hide);
    svg.addEventListener("keydown", e => {
      if (e.key === "Escape") return hide();
      if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
      e.preventDefault();
      show(at == null ? 0 : at + (e.key === "ArrowDown" ? 1 : -1));
    });

    box.replaceChildren(svg, tip);
  }

  const asTable = (head, rows) => `<div class="b-table"><table><thead><tr>${head.map(h => `<th>${C.esc(h)}</th>`).join("")}</tr></thead><tbody>${rows.map(r => `<tr>${r.map(c => `<td>${C.esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
  const uniqueNames = list => list.filter((a, i) => list.findIndex(b => b.name === a.name) === i);

  function rowsTable(p) {
    const names = uniqueNames(p.rows.flatMap(r => r.parts)).map(q => q.name);
    const total = !p.x.log && names.length > 1;
    const labelled = p.rows.some(r => r.value);
    const head = [p.stub || ""].concat(names.length === 1 ? p.x.label : names, total ? `Total (${p.x.label})` : [], labelled ? "Note" : []);
    return asTable(head, p.rows.map(r => [r.label].concat(
      names.map(n => { const q = r.parts.find(x => x.name === n); return q ? partText(p, q.v) : "–"; }),
      total ? p.x.fmt(rowTotal(r)) : [], labelled ? (r.value != null ? r.value : "–") : [])));
  }

  function tableHtml(plots) {
    return plots.map(p => {
      if (p.rows) return rowsTable(p);
      const cols = p.series.filter(s => !s.hide), extra = p.extra ? p.extra(p.sample[0]).map(e => e[0]) : [];
      const head = [p.x.label].concat(cols.map(s => p.title ? `${s.name} (${p.y.label})` : s.name), extra);
      const rows = p.sample.map(v => [p.x.fmt(v)].concat(cols.map(s => { const y = s.f(v); return y == null ? "–" : p.y.fmt(y); }), p.extra ? p.extra(v).map(e => e[1]) : []));
      return asTable(head, rows);
    }).join("");
  }

  function mount(fig) {
    const def = CHARTS[fig.dataset.chart];
    if (!def) { console.error("unknown chart", fig.dataset.chart); fig.remove(); return; }
    const state = {};
    def.controls.forEach(c => { state[c.key] = c.init; });

    const title = html("div", "chart-title", def.title);
    const controls = html("div", "chart-controls");
    controls.hidden = !def.controls.length;
    const legend = html("div", "chart-legend");
    const plots = html("div", "chart-plots");
    const say = html("p", "chart-say");
    say.setAttribute("aria-live", "polite");
    const table = html("details", "chart-table");
    table.append(html("summary", "", "Show values as a table"), html("div"));
    const note = html("figcaption", "chart-note");
    note.innerHTML = def.note;

    def.controls.forEach(c => {
      if (c.choice) {
        const group = html("fieldset", "chart-choice");
        const name = `chart-choice-${++uid}`;
        group.append(html("legend", "", c.label));
        c.values.forEach(v => {
          const label = html("label"), input = html("input");
          Object.assign(input, { type: "radio", name, checked: v === c.init });
          input.addEventListener("change", () => { state[c.key] = v; render(); });
          label.append(input, html("span", "", c.fmt ? c.fmt(v) : v));
          group.append(label);
        });
        return controls.append(group);
      }
      const label = html("label"), out = html("output"), input = html("input");
      Object.assign(input, { type: "range", min: 0, max: c.values.length - 1, step: 1 });
      input.value = c.values.indexOf(c.init);
      const paint = () => { out.textContent = c.fmt(state[c.key]); input.setAttribute("aria-valuetext", out.textContent); };
      input.addEventListener("input", () => { state[c.key] = c.values[+input.value]; paint(); render(); });
      const head = html("span", "ctl-head");
      head.append(html("span", "", c.label), out);
      label.append(head, input);
      controls.append(label);
      paint();
    });

    function render() {
      const d = def.draw(state);
      while (plots.children.length < d.plots.length) {
        const cell = html("div", "chart-cell");
        cell.append(html("div", "plot-title"), html("div", "chart-box"));
        plots.append(cell);
      }
      plots.classList.toggle("two", d.plots.length > 1);
      d.plots.forEach((p, i) => {
        const [head, box] = plots.children[i].children;
        head.textContent = p.title || "";
        head.hidden = !p.title;
        (p.rows ? drawRows : drawPlot)(box, p, p.title ? `${def.title}: ${p.title}` : def.title);
      });
      const first = d.plots[0], listed = uniqueNames(first.rows ? first.rows.flatMap(r => r.parts) : first.series.filter(s => !s.unlisted));
      legend.hidden = listed.length < 2;
      legend.replaceChildren(...listed.map(s => {
        const item = html("span");
        item.append(html("i", `key ${s.cls}${first.rows ? first.x.log ? " round" : " box" : ""}`), document.createTextNode(s.name));
        return item;
      }));
      say.innerHTML = d.say;
      table.lastChild.innerHTML = tableHtml(d.plots);
    }

    fig.append(title, controls, legend, plots, say, table, note);
    render();
    let width = plots.clientWidth;
    new ResizeObserver(() => { if (plots.clientWidth !== width) { width = plots.clientWidth; render(); } }).observe(plots);
  }

  C.mountCharts = root => root.querySelectorAll("figure[data-chart]").forEach(mount);
})();
