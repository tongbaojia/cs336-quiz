#!/usr/bin/env node
/* Check the step-by-step animations without a browser.

   node scripts/check_anims.js               every animation; exits 1 on any problem
   node scripts/check_anims.js ringreduce    only this one, printing its steps

   Builds every step for every choice in both layouts and looks for shapes outside the drawing, labels
   that don't fit or run into each other, lines across text, broken ids, captions that are missing or too
   long, and animations that no lecture uses. Text widths are estimates, so look at the page as well. */
"use strict";
const fs = require("fs");
const path = require("path");

const ROOT = path.join(__dirname, "..");
const only = process.argv[2];
const lectures = [];
global.window = { CS336: {} };
global.registerLecture = L => lectures.push(L);
const load = f => (0, eval)(fs.readFileSync(path.join(ROOT, f), "utf8"));
const files = dir => fs.readdirSync(path.join(ROOT, dir)).filter(f => f.endsWith(".js")).sort().map(f => `${dir}/${f}`);

const problems = [];
const page = fs.readFileSync(path.join(ROOT, "lecture.html"), "utf8");
load("assets/anims.js");
files("anims").forEach(f => {
  try { load(f); } catch (e) { problems.push(`${f}: ${e.message}`); }
  if (!page.includes(`"${f}"`)) problems.push(`${f} is not loaded by lecture.html`);
});
files("lectures").forEach(f => { try { load(f); } catch (e) { problems.push(`${f}: ${e.message}`); } });
const { ANIMS } = window.CS336.animKit;

const used = {};
lectures.forEach(L => (L.sections || []).forEach(s => (s.blocks || []).forEach(b => {
  if (!b.anim) return;
  if (!ANIMS[b.anim]) problems.push(`L${L.id} ${s.id}: no animation called "${b.anim}"`);
  if (used[b.anim]) problems.push(`"${b.anim}" is used twice`);
  used[b.anim] = `L${L.id} ${s.id}`;
})));

// ---------- geometry ----------
const charWidth = ch => /[ilj.,:;|'!()[\]tfrI ·]/.test(ch) ? 0.34 : /[mwMW@%—]/.test(ch) ? 0.9 : /[A-Z+=×≈→←∑]/.test(ch) ? 0.68 : 0.56;
const width = (str, px, mono) => mono ? str.length * px * 0.61 : [...str].reduce((a, ch) => a + charWidth(ch), 0) * px;

// The rectangle taken by a shape's label, or null.
function label(s) {
  if (s.k === "line" || (s.t == null || s.t === "") && !s.sub) return null;
  const px = s.size || 13, small = Math.max(11, px - 2), mono = /\bmono\b/.test(s.cls);
  const rows = s.t == null || s.t === "" ? [] : String(s.t).split("\n").map(r => [r, px]);
  if (s.sub) rows.push([s.sub, small]);
  const w = Math.max(...rows.map(([r, p]) => width(r, p, mono))), h = rows.reduce((a, r) => a + r[1] * 1.25, 0);
  const cx = s.k === "box" ? s.x + s.w / 2 : s.x, cy = s.k === "box" ? s.y + s.h / 2 : s.y;
  const x = s.k === "text" && s.a === "start" ? cx : s.k === "text" && s.a === "end" ? cx - w : cx - w / 2;
  return { x, y: cy - h / 2, w, h };
}
const frame = s => s.k === "box" ? s : s.k === "dot" ? { x: s.x - s.r, y: s.y - s.r, w: 2 * s.r, h: 2 * s.r } : null;
const holds = (a, b, m) => b.x >= a.x - m && b.y >= a.y - m && b.x + b.w <= a.x + a.w + m && b.y + b.h <= a.y + a.h + m;
const meets = (a, b, m) => Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x) > m && Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y) > m;
function along(s) {
  const dx = s.x2 - s.x1, dy = s.y2 - s.y1, l = Math.hypot(dx, dy) || 1, b = (s.bend || 0) * 2;
  const qx = (s.x1 + s.x2) / 2 - dy / l * b, qy = (s.y1 + s.y2) / 2 + dx / l * b, pts = [];
  for (let i = 0; i <= 60; i++) { const t = i / 60, u = 1 - t; pts.push([u * u * s.x1 + 2 * u * t * qx + t * t * s.x2, u * u * s.y1 + 2 * u * t * qy + t * t * s.y2]); }
  return pts;
}

const NUMS = { box: ["x", "y", "w", "h"], dot: ["x", "y", "r"], text: ["x", "y"], line: ["x1", "y1", "x2", "y2"] };
const CLS = /^((solid )?c[1-4]|plain|off|ghost|)$/, TEXT = /^(strong|mono|c[1-4]|\s)*$/;

function check(name, def) {
  const bad = new Set();
  if (!def.title || !def.note || !def.size || !def.steps) return [`${name}: needs title, note, size and steps`];
  if (/\\[([]/.test(def.note)) bad.add(`${name}: no math in the note`);
  (def.controls || []).forEach(c => { if (!c.values.includes(c.init)) bad.add(`${name}: init of "${c.key}" is not one of its values`); });
  const states = (def.controls || []).reduce((all, c) => all.flatMap(st => c.values.map(v => ({ ...st, [c.key]: v }))), [{}]);
  states.forEach(st => [false, true].forEach(narrow => {
    const where = `${name}${Object.keys(st).length ? " " + JSON.stringify(st) : ""}${narrow ? " narrow" : ""}`;
    let steps, W, H;
    try { [W, H] = def.size(narrow); steps = def.steps(st, narrow); } catch (e) { return bad.add(`${where}: ${e.message}`); }
    if (W !== (narrow ? 340 : 680)) bad.add(`${where}: the width should be ${narrow ? 340 : 680}, not ${W}`);
    if (H > (narrow ? 520 : 440)) bad.add(`${where}: ${H} units is too tall`);
    if (steps.length < 3 || steps.length > 14) bad.add(`${where}: ${steps.length} steps (3 to 14)`);
    const kinds = {};
    let before = new Set();
    steps.forEach((step, n) => {
      const say = msg => bad.add(`${where} step ${n + 1}: ${msg}`);
      const cap = (step.say || "").replace(/<[^>]*>/g, "");
      if (!cap || /NaN|Infinity|undefined|null|\\[([]/.test(cap)) say(`broken caption: ${cap}`);
      if (cap.length > 260) say(`caption has ${cap.length} characters (260 at most)`);
      const ids = new Set();
      const at = step.items.map(s => {
        if (!s.id || ids.has(s.id)) say(`id "${s.id}" is missing or used twice`);
        ids.add(s.id);
        if (kinds[s.id] && kinds[s.id] !== s.k) say(`"${s.id}" changes from ${kinds[s.id]} to ${s.k}`);
        kinds[s.id] = s.k;
        if (!NUMS[s.k] || !NUMS[s.k].every(k => Number.isFinite(s[k]))) { say(`"${s.id}" has a missing number`); return {}; }
        if (s.from && !before.has(s.from) && n) say(`"${s.id}" comes from "${s.from}", which the step before doesn't have`);
        if (!(s.k === "text" ? TEXT : CLS).test(s.cls)) say(`"${s.id}" has an unknown class "${s.cls}"`);
        if ((s.size || 13) < 11) say(`"${s.id}" has text smaller than 11`);
        const l = label(s), f = frame(s), page = { x: 0, y: 0, w: W, h: H };
        if (f && !holds(page, f, 0) || l && !holds(page, l, 0) || s.k === "line" && !along(s).every(([x, y]) => x >= 0 && y >= 0 && x <= W && y <= H)) say(`"${s.id}" runs out of the drawing`);
        if (f && l && !holds(f, l, s.k === "dot" ? 3 : -1)) say(`the label of "${s.id}" doesn't fit: ${JSON.stringify(s.t)}`);
        if (/NaN|undefined|Infinity/.test(`${s.t} ${s.sub || ""}`.replace(/^undefined /, ""))) say(`"${s.id}" has a broken label: ${s.t}`);
        return { s, l, f, faint: s.o != null && s.o < 0.15 };
      }).filter(e => e.s && !e.faint);
      at.forEach((a, i) => {
        if (!a.l) return;
        at.forEach((b, j) => {
          if (i === j) return;
          if (b.l && i < j && meets(a.l, b.l, 1)) say(`the text of "${a.s.id}" and "${b.s.id}" overlap`);
          if (b.f && j > i && meets(a.l, b.f, 1)) say(`"${b.s.id}" covers the text of "${a.s.id}"`);
          if (b.f && j < i && a.s.k === "text" && meets(a.l, b.f, 2) && !holds(b.f, a.l, 0)) say(`the text of "${a.s.id}" crosses the edge of "${b.s.id}"`);
          if (b.s.k === "line" && (j > i || a.s.k === "text") && along(b.s).some(([x, y]) => x > a.l.x + 1 && x < a.l.x + a.l.w - 1 && y > a.l.y + 2 && y < a.l.y + a.l.h - 2)) say(`"${b.s.id}" runs through the text of "${a.s.id}"`);
        });
      });
      before = ids;
    });
  }));
  return [...bad];
}

const names = only ? [only] : Object.keys(ANIMS);
for (const name of names) {
  if (!ANIMS[name]) { problems.push(`no animation called "${name}"`); continue; }
  if (!used[name]) problems.push(`"${name}" is not used by any lecture`);
  problems.push(...check(name, ANIMS[name]));
  const def = ANIMS[name], steps = def.steps(Object.fromEntries((def.controls || []).map(c => [c.key, c.init])), false);
  console.log(`${name.padEnd(18)} ${(used[name] || "-").padEnd(28)} ${steps.length} steps`);
  if (only) steps.forEach((s, i) => console.log(`  ${i + 1}. ${s.say.replace(/<[^>]*>/g, "")}`));
}
const mine = only ? problems.filter(p => p.includes(only)) : problems;
if (mine.length) { console.error("\n" + mine.slice(0, 40).join("\n") + (mine.length > 40 ? `\n... and ${mine.length - 40} more` : "")); process.exit(1); }
console.log(`\n${names.length} animation${names.length === 1 ? "" : "s"} ok`);
