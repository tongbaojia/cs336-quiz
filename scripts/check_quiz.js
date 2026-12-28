#!/usr/bin/env node
/* Check the quiz bank for give-away answers and broken questions.

   node scripts/check_quiz.js            all lectures; exits 1 if any limit is broken
   node scripts/check_quiz.js 5 6        only these lectures, listing each offending question
   node scripts/check_quiz.js --blind 5  print lecture 5's questions without the answer key

   Lengths are visible characters: tags, entities and TeX commands are collapsed first. */
"use strict";
const fs = require("fs");
const path = require("path");

const DIR = path.join(__dirname, "..", "lectures");
const LIMITS = {
  longest: 0.35,      // share of questions whose answer is strictly the longest option (chance: 0.25)
  shortest: 0.40,     // ... strictly the shortest
  ratioLo: 0.88,      // mean of answer length / mean distractor length
  ratioHi: 1.12,
  spread: 1.7,        // longest / shortest option within one question (skipped for short options)
  shortOption: 24,    // options all under this many characters are exempt from the spread limit
};
const POSITIONAL = /\b(all|none|both|either|neither) of (the )?(above|these|them)\b|\b(option|answer|choice)s? [A-D]\b|\b[A-D] (and|or) [A-D]\b/;

const args = process.argv.slice(2);
const blind = args.includes("--blind");
const ids = args.filter(a => /^\d+$/.test(a)).map(Number);

const picked = [];
global.registerLecture = L => picked.push(L);
for (const f of fs.readdirSync(DIR).sort()) {
  const m = f.match(/^lecture-(\d+)\.js$/);
  if (m && (!ids.length || ids.includes(+m[1]))) require(path.join(DIR, f));
}
const missing = ids.filter(id => !picked.some(L => L.id === id));
if (missing.length) { console.error(`No lecture ${missing.join(", ")}`); process.exit(1); }

const visible = s => s
  .replace(/<[^>]+>/g, "")
  .replace(/&[a-z#0-9]+;/gi, "x")
  .replace(/\\[()[\]]/g, "")
  .replace(/\\(text|mathrm|mathbf|mathcal|operatorname)\b/g, "")
  .replace(/\\[a-zA-Z]+/g, "x")
  .replace(/[{}\\]/g, "")
  .trim();

if (blind) {
  for (const L of picked) for (const q of L.quiz) {
    // Rotate by a hash of the stem so file order says nothing about the key.
    const by = [...q.q].reduce((h, c) => (h * 31 + c.charCodeAt(0)) >>> 0, 7) % q.options.length;
    console.log(`\nL${L.id} Q${q.id}. ${q.q}`);
    q.options.forEach((_, i) => {
      const j = (i + by) % q.options.length;
      console.log(`  [${j}] ${q.options[j]}`);
    });
  }
  process.exit(0);
}

let failed = false;
const all = { n: 0, longest: 0, shortest: 0, ratio: 0 };
for (const L of picked) {
  const s = { n: L.quiz.length, longest: 0, shortest: 0, ratio: 0 };
  const notes = [], seen = new Set();
  for (const q of L.quiz) {
    const len = q.options.map(o => visible(o).length);
    const right = len[q.answer], rest = len.filter((_, i) => i !== q.answer);
    const ratio = right / (rest.reduce((a, b) => a + b, 0) / rest.length);
    const isLong = right > Math.max(...rest), isShort = right < Math.min(...rest);
    if (isLong) s.longest++;
    if (isShort) s.shortest++;
    s.ratio += ratio;
    const bad = m => { notes.push(`  Q${q.id}: ${m}`); failed = true; };
    if (q.options.length !== 4) bad(`${q.options.length} options`);
    if (!(q.answer >= 0 && q.answer < q.options.length)) bad(`answer index ${q.answer} is out of range`);
    if (new Set(q.options.map(visible)).size !== q.options.length) bad("duplicate options");
    if (!q.explain) bad("no explanation");
    if (seen.has(q.id)) bad("duplicate question id");
    seen.add(q.id);
    // The page shuffles options, so nothing may refer to them by letter or position.
    if ([...q.options, q.explain].some(t => POSITIONAL.test(t))) bad("refers to an option by position");
    if (Math.max(...len) > LIMITS.shortOption && Math.max(...len) / Math.min(...len) > LIMITS.spread) bad(`uneven option lengths ${len.join("/")} (answer ${right})`);
    else if (ids.length && isLong) notes.push(`  Q${q.id}: answer is the longest, ${len.join("/")} (fine if rare)`);
  }
  const share = k => s[k] / s.n, mean = s.ratio / s.n;
  const over = [];
  if (share("longest") > LIMITS.longest) over.push("answer too often longest");
  if (share("shortest") > LIMITS.shortest) over.push("answer too often shortest");
  if (mean < LIMITS.ratioLo || mean > LIMITS.ratioHi) over.push("answer length ratio off");
  if (over.length) failed = true;
  console.log(`L${String(L.id).padStart(2, "0")}  n=${s.n}  longest=${s.longest}  shortest=${s.shortest}  ratio=${mean.toFixed(2)}  ${over.join("; ") || "ok"}`);
  if (notes.length) console.log(notes.join("\n"));
  for (const k of Object.keys(all)) all[k] += s[k];
}
console.log(`\nTotal ${all.n}: answer longest ${(100 * all.longest / all.n).toFixed(0)}%, shortest ${(100 * all.shortest / all.n).toFixed(0)}% (chance 25%), mean length ratio ${(all.ratio / all.n).toFixed(2)}`);
process.exit(failed ? 1 : 0);
