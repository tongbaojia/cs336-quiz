#!/usr/bin/env node
/* Check the essays, the cartoon books and what points at them.

   node scripts/check_content.js        exits 1 on any problem

   Looks for essays that are missing in one language or built differently in the two, cartoon pages
   without a picture, text or a real lecture section, pictures nobody uses, notes that don't exist, and
   counts on the home page that no longer hold. */
"use strict";
const fs = require("fs");
const path = require("path");

const ROOT = path.join(__dirname, "..");
global.window = {};
const read = f => fs.readFileSync(path.join(ROOT, f), "utf8");
const has = f => fs.existsSync(path.join(ROOT, f));
const list = (dir, ext) => fs.readdirSync(path.join(ROOT, dir)).filter(f => f.endsWith(ext)).sort();
const problems = [], say = msg => problems.push(msg);
const load = f => { try { (0, eval)(read(f)); } catch (e) { say(`${f}: ${e.message}`); } };

load("assets/core.js");
const C = window.CS336;
Object.assign(global, { registerLecture: C.registerLecture, registerEssay: C.registerEssay, registerEssayZh: C.registerEssayZh });
load("assets/comics-data.js");
const pages = { essays: ["book.html"], lectures: ["lecture.html", "index.html", "daily.html"] };
for (const dir in pages) for (const f of list(dir, ".js")) {
  load(`${dir}/${f}`);
  pages[dir].forEach(p => { if (!read(p).includes(`"${dir}/${f}"`)) say(`${dir}/${f} is not loaded by ${p}`); });
}

// ---------- essays ----------
const KINDS = ["h", "p", "list", "callout", "code", "math", "table", "quote"]; // as in assets/content.js; book.html draws no graphs
// What both languages must share: the kind of a block and its size.
function shape(b) {
  const kinds = KINDS.filter(k => b[k] != null);
  if (kinds.length !== 1) return null;
  const [k] = kinds;
  if (k === "list") return `list of ${b.list.length}${b.ordered ? ", numbered" : ""}`;
  if (k === "table") return `table ${[b.table.head, ...b.table.rows].map(r => r.length).join("/")}`;
  if (k === "callout") return `callout ${b.kind || "key"}`;
  return k;
}
const essayIds = C.BOOK_PARTS.flatMap(p => p.ids);
for (const id of essayIds) {
  const both = { EN: C.getEssay(id), ZH: C.getEssayZh(id) }, shapes = {};
  for (const lang in both) {
    const E = both[lang], where = `essay ${id} ${lang}`;
    if (!E) { say(`${where}: missing`); continue; }
    if (!(E.read > 0)) say(`${where}: no reading time`);
    shapes[lang] = E.blocks.map(shape);
    shapes[lang].forEach((s, i) => { if (!s) say(`${where} block ${i + 1}: unknown kind (${Object.keys(E.blocks[i])})`); });
  }
  if (!C.BOOK_ZH.titles[id] || !C.BOOK_ZH.kickers[id]) say(`essay ${id} ZH: no title or kicker in core.js`);
  if (!shapes.EN || !shapes.ZH) continue;
  const at = Array.from({ length: Math.max(shapes.EN.length, shapes.ZH.length) }).findIndex((_, i) => shapes.EN[i] !== shapes.ZH[i]);
  if (at >= 0) say(`essay ${id}: the languages part at block ${at + 1}: EN ${shapes.EN[at] || "ends"}, ZH ${shapes.ZH[at] || "ends"}`);
}
Object.keys({ ...window.ESSAYS, ...window.ESSAYS_ZH }).forEach(id => { if (!essayIds.includes(+id)) say(`essay ${id} is in no part of the book`); });

// ---------- cartoon books ----------
const names = new Set(), thumbs = new Set();
for (const b of C.COMICS) {
  const L = window.LECTURES[b.id];
  if (!L) { say(`book ${b.id}: no such lecture`); continue; }
  if (!b.title || !b.gist) say(`book ${b.id}: needs a title and a gist`);
  b.pages.forEach((p, i) => {
    const where = `book ${b.id} "${p.name}"`;
    if (names.has(p.name)) say(`${where}: name used twice`);
    names.add(p.name);
    if (!has(`assets/comics/${p.name}.avif`)) say(`${where}: no picture`);
    if (!i) { thumbs.add(p.name); if (!has(`assets/comics/thumb/${p.name}.avif`)) say(`${where}: no thumbnail`); }
    for (const k of ["title", "alt", "caption"]) if (!p[k]) say(`${where}: no ${k}`);
    if (p.section && !L.sections.some(s => s.id === p.section)) say(`${where}: lecture ${b.id} has no section "${p.section}"`);
  });
}
list("assets/comics", ".avif").forEach(f => { if (!names.has(f.slice(0, -5))) say(`assets/comics/${f} is not used`); });
list("assets/comics/thumb", ".avif").forEach(f => { if (!thumbs.has(f.slice(0, -5))) say(`assets/comics/thumb/${f} is not used`); });

// ---------- notes and counts ----------
const notes = C.KB_CATALOG.map(d => d.path);
notes.concat(C.CATALOG.map(c => (C.lectureMeta(c.id) || {}).kb).filter(Boolean)).forEach(p => { if (!has(`kb/${p}`)) say(`kb/${p}: listed in core.js but missing`); });
[].concat(...["kb", "kb/units", "kb/lectures"].map(d => list(d, ".md").map(f => `${d}/${f}`.slice(3)))).forEach(p => { if (!notes.includes(p)) say(`kb/${p} is not listed in core.js`); });
const blocks = Object.values(window.LECTURES).flatMap(L => L.sections.flatMap(s => s.blocks));
const home = read("index.html");
const counts = {
  "quiz questions": Object.keys(window.LECTURES).reduce((n, id) => n + C.quizTotal(+id), 0),
  "animations": blocks.filter(b => b.anim).length,
  "graphs": blocks.filter(b => b.chart).length,
  "essays": essayIds.length,
  "reference notes": notes.length,
  "concepts": (read("kb/concepts.md").match(/^- \*\*/gm) || []).length,
};
for (const what in counts) {
  const m = home.match(new RegExp(`(\\d+) ${what}`));
  if (!m || +m[1] !== counts[what]) say(`index.html says ${m ? m[1] : "nothing"} for ${what}; there are ${counts[what]}`);
}

if (problems.length) { console.error(problems.join("\n")); process.exit(1); }
console.log(`${essayIds.length} essays in two languages, ${C.COMICS.length} cartoon books with ${names.size} pages, ${notes.length} notes ok`);
