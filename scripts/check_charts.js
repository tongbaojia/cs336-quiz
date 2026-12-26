#!/usr/bin/env node
/* Check the interactive graphs without a browser.

   node scripts/check_charts.js            every graph; exits 1 on any problem
   node scripts/check_charts.js zeromem    only this graph, printing its reading and values

   Runs draw() for combinations of control values and looks for missing or non-finite numbers,
   dots and ticks outside the axes, and graphs that no lecture uses (or that don't exist). */
"use strict";
const fs = require("fs");
const path = require("path");

const ROOT = path.join(__dirname, "..");
const only = process.argv[2];
const lectures = [];
global.window = { CS336: { esc: String } };
// The engine makes a canvas for measuring labels when it loads; nothing is drawn here.
global.document = { createElement: () => ({ getContext: () => ({}) }) };
global.registerLecture = L => lectures.push(L);
const load = f => (0, eval)(fs.readFileSync(path.join(ROOT, f), "utf8"));
const files = dir => fs.readdirSync(path.join(ROOT, dir)).filter(f => f.endsWith(".js")).sort().map(f => `${dir}/${f}`);

load("assets/charts.js");
const page = fs.readFileSync(path.join(ROOT, "lecture.html"), "utf8");
const problems = [];
files("charts").forEach(f => { load(f); if (!page.includes(`"${f}"`)) problems.push(`${f} is not loaded by lecture.html`); });
files("lectures").forEach(load);
const { CHARTS } = window.CS336.chartKit;

const used = {};
lectures.forEach(L => (L.sections || []).forEach(s => (s.blocks || []).forEach(b => {
  if (!b.chart) return;
  if (!CHARTS[b.chart]) problems.push(`L${L.id} ${s.id}: no graph called "${b.chart}"`);
  if (used[b.chart]) problems.push(`"${b.chart}" is used twice`);
  used[b.chart] = `L${L.id} ${s.id}`;
})));

// Every value for a single control; first, initial, middle and last for several.
function states(controls) {
  const pick = c => controls.length === 1 || c.choice ? c.values : [...new Set([c.values[0], c.init, c.values[c.values.length >> 1], c.values[c.values.length - 1]])];
  return controls.reduce((all, c) => all.flatMap(st => pick(c).map(v => ({ ...st, [c.key]: v }))), [{}]);
}
const finite = v => typeof v === "number" && Number.isFinite(v);
const inside = (a, v) => v >= a.min - 1e-9 * Math.abs(a.min) && v <= a.max * (a.max > 0 ? 1 + 1e-9 : 1) + 1e-12;

function check(name, def) {
  const bad = new Set(), say = (st, msg) => bad.add(`${name} ${JSON.stringify(st)}: ${msg}`);
  if (!def.title || !def.note) say({}, "needs a title and a note");
  def.controls.forEach(c => { if (!c.values.includes(c.init)) say({}, `init of "${c.key}" is not one of its values`); });
  states(def.controls).forEach(st => {
    let d;
    try { d = def.draw(st); } catch (e) { return say(st, e.message); }
    if (!d.say || /NaN|Infinity|undefined|null/.test(d.say)) say(st, `reading is broken: ${d.say}`);
    d.plots.forEach(p => {
      const x = p.x, axes = p.rows ? [x] : [x, p.y];
      axes.forEach(a => {
        if (!finite(a.min) || !finite(a.max) || a.max <= a.min || (a.log && a.min <= 0)) say(st, "bad axis range");
        (a.ticks || []).forEach(t => { if (!inside(a, t)) say(st, `tick ${t} is off the axis`); });
      });
      if (p.rows) return p.rows.forEach(r => {
        const vs = r.parts.flatMap(q => q.v);
        if (!vs.every(finite)) say(st, `row "${r.label}" has a missing value`);
        else if (!inside(x, x.log ? Math.max(...vs) : vs.reduce((a, b) => a + b, 0)) || (x.log && !inside(x, Math.min(...vs)))) say(st, `row "${r.label}" runs off the axis`);
      });
      (p.dots || []).forEach(q => { if (!finite(q.x) || !finite(q.y) || !inside(x, q.x) || !inside(p.y, q.y)) say(st, `dot (${q.x}, ${q.y}) is off the plot`); });
      if (!p.sample) say(st, "no sample values for the table");
      p.series.forEach(s => {
        let seen = 0;
        for (let i = 0; i <= 100; i++) {
          const v = x.log ? x.min * Math.pow(x.max / x.min, i / 100) : x.min + (x.max - x.min) * i / 100, y = s.f(v);
          if (y == null) continue;
          if (!finite(y)) { say(st, `"${s.name}" is ${y} at ${v}`); break; }
          if (inside(p.y, y)) seen++;
        }
        if (!seen) say(st, `"${s.name}" never enters the plot`);
        (p.sample || []).forEach(v => { const y = s.f(v); if (y != null && !finite(y)) say(st, `"${s.name}" is ${y} at sample ${v}`); });
      });
    });
  });
  return [...bad];
}

const names = only ? [only] : Object.keys(CHARTS);
for (const name of names) {
  if (!CHARTS[name]) { problems.push(`no graph called "${name}"`); continue; }
  if (!used[name]) problems.push(`"${name}" is not used by any lecture`);
  problems.push(...check(name, CHARTS[name]));
  console.log(`${name.padEnd(16)} ${used[name] || "-"}`);
  if (only) {
    const def = CHARTS[name], d = def.draw(Object.fromEntries(def.controls.map(c => [c.key, c.init])));
    console.log("\n" + d.say.replace(/<\/?[a-z][^>]*>/gi, "") + "\n");
    d.plots.forEach(p => p.rows
      ? p.rows.forEach(r => console.log(`  ${r.label}: ${r.parts.map(q => `${q.name} ${q.v}`).join(", ")}`))
      : p.series.forEach(s => console.log(`  ${s.name}: ${p.sample.map(v => `${v}→${s.f(v) == null ? "–" : Number(s.f(v).toPrecision(5))}`).join("  ")}`)));
  }
}
if (problems.length) { console.error("\n" + problems.slice(0, 40).join("\n")); process.exit(1); }
console.log(`\n${names.length} graphs ok`);
