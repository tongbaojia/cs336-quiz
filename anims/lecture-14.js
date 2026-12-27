/* Animations for Lecture 14. See assets/anims.js for how a definition works. */
(function () {
  "use strict";
  const { ANIMS, box, text, line } = window.CS336.animKit;

  // ---------- MinHash and LSH on three one-line documents ----------
  const DOCS = ["A", "B", "C"], COLOR = ["c1", "c2", "c3"];
  const LINES = ["Book cheap flights to Canada", "Book cheap flights to Japan", "Learn to bake rye bread"];
  const SETS = LINES.map(l => l.toLowerCase().split(" "));
  const WORDS = [...new Set(SETS.flat())];
  const ROWS = 2, BANDS = 3, SEED = 1767;  // a seed that shows a typical case

  // A toy hash with values 0 to 99; seed i gives the i-th hash function.
  function toyHash(word, seed) {
    let h = (2166136261 ^ Math.imul(seed + 1, 2654435761)) >>> 0;
    for (const ch of word) h = Math.imul(h ^ ch.charCodeAt(0), 16777619) >>> 0;
    h = Math.imul(h ^ (h >>> 15), 2246822507) >>> 0;
    return ((h ^ (h >>> 13)) >>> 0) % 100;
  }
  const HASHES = Array.from({ length: ROWS * BANDS }, (_, i) => {
    const value = Object.fromEntries(WORDS.map(w => [w, toyHash(w, SEED + i)]));
    const order = WORDS.slice().sort((a, b) => value[a] - value[b]);
    return { value, order, min: SETS.map(s => order.find(w => s.includes(w))) };
  });
  const jaccard = (a, b) => {
    const both = SETS[a].filter(w => SETS[b].includes(w)).length;
    return both / (SETS[a].length + SETS[b].length - both);
  };
  const caught = s => 1 - (1 - s ** ROWS) ** BANDS;
  const pct = p => `${Math.round(100 * p)}%`;
  const NUMBER = ["zero", "one", "two", "three", "four", "five", "six"];

  ANIMS.minhash = {
    title: "MinHash and LSH: near-copies meet in a bucket",
    note: "Real pipelines use word n-grams instead of single words, store the hash value instead of the word, and compute 100 to 9,000 hashes per document.",
    size: narrow => narrow ? [340, 500] : [680, 340],
    steps(_, narrow) {
      const mx = narrow ? 28 : 8, my = 30, rh = narrow ? 24 : 27, cw = 46;             // matrix of words and documents
      const label = 88, mcol = d => mx + label + 38 + d * (cw + 4);
      const matrix = (h, items) => {
        DOCS.forEach((d, i) => items.push(text(`mh${i}`, mcol(i) + cw / 2, 14, d, { cls: "strong" })));
        if (h != null) items.push(text("hname", mx + label + 16, 14, `hash ${h + 1}`, { size: 12 }));
        const order = h == null ? WORDS : HASHES[h].order;
        order.forEach((w, r) => {
          const y = my + r * rh;
          items.push(text(`w.${w}`, mx + label - 8, y + (rh - 4) / 2, w, { a: "end", size: 13 }));
          if (h != null) items.push(text(`v.${w}`, mx + label + 16, y + (rh - 4) / 2, String(HASHES[h].value[w]), { cls: "mono", size: 12 }));
          DOCS.forEach((_, d) => {
            const has = SETS[d].includes(w), first = h != null && HASHES[h].min[d] === w;
            items.push(box(`m.${w}.${d}`, mcol(d), y, cw, rh - 4, has ? (first ? "solid " : "") + COLOR[d] : "ghost", "", { r: 4, o: has ? 1 : 0.5 }));
          });
        });
      };
      // Signatures: one row per hash, one column per document.
      const sw = 62, sh = narrow ? 24 : 32;
      const signature = (n, banded, items, h) => {
        const sx = banded ? (narrow ? 0 : 60) : narrow ? 62 : 400, w = banded && narrow ? 46 : sw;
        const sy = banded || !narrow ? 30 : 308, gap = banded ? 26 : 0, rowH = banded ? 32 : sh;
        const y = i => sy + i * rowH + Math.floor(i / ROWS) * gap;
        DOCS.forEach((d, i) => items.push(text(`sh${i}`, sx + i * (w + 4) + w / 2, sy - 14, d, { cls: "strong" })));
        for (let i = 0; i < HASHES.length; i++) {
          if (!banded) items.push(text(`sn${i}`, sx - 10, y(i) + (rowH - 4) / 2, `hash ${i + 1}`, { a: "end", size: 12 }));
          DOCS.forEach((_, d) => {
            const word = i < n ? HASHES[i].min[d] : "";
            items.push(box(`s.${i}.${d}`, sx + d * (w + 4), y(i), w, rowH - 4, i < n ? COLOR[d] : "ghost", word,
              { size: banded && narrow ? 11 : 12, r: 4, from: i === h ? `m.${word}.${d}` : undefined }));
          });
          if (!banded && i < n && HASHES[i].min[0] === HASHES[i].min[1])
            items.push(text(`eq${i}`, sx + 3 * (w + 4) + 6, y(i) + (rowH - 4) / 2, "A = B", { a: "start", size: 12, cls: "strong" }));
        }
        return { y, right: sx + 3 * (w + 4), rowH };
      };
      const frames = [], agree = HASHES.filter(h => h.min[0] === h.min[1]).length;
      const add = (say, build) => { const items = []; build(items); frames.push({ say, items }); };

      add(`Three documents as sets of words. A and B share ${SETS[0].filter(w => SETS[1].includes(w)).length} of 6 words, so their Jaccard similarity is ${jaccard(0, 1).toFixed(2)}. A and C share 1 of 9: ${jaccard(0, 2).toFixed(2)}. Can we find the close pair without comparing all three?`, items => {
        matrix(null, items);
        LINES.forEach((l, i) => {
          const y = narrow ? 300 + i * 62 : 60 + i * 74, x = narrow ? 28 : 340;
          items.push(box(`doc${i}`, x, y, narrow ? 284 : 300, narrow ? 48 : 54, COLOR[i], `${DOCS[i]}: ${l}`, { size: 14 }));
        });
      });
      [0, 1].forEach(h => {
        const m = HASHES[h].min, same = m[0] === m[1];
        const why = same ? `A and B both start with “${m[0]}”, so they agree.` : `A starts with “${m[0]}” and B with “${m[1]}”, so they differ.`;
        add(h === 0 ? `Hash every word and sort the rows by hash value. Each document keeps the first word it contains, its MinHash. ${why}`
          : `A second hash function gives another random order. ${why} One of the 2 words they don't share came first.`, items => { matrix(h, items); signature(h + 1, false, items, h); });
      });
      add(`After six hashes A and B agree on ${agree} of 6, an estimate of their similarity ${jaccard(0, 1).toFixed(2)}. Six numbers now stand for a document, however long it is.`, items => {
        matrix(HASHES.length - 1, items); signature(HASHES.length, false, items, HASHES.length - 1);
      });

      // Buckets: documents with the same words in a band share one.
      const buckets = b => {
        const map = new Map();
        DOCS.forEach((_, d) => {
          const key = HASHES.slice(b * ROWS, (b + 1) * ROWS).map(h => h.min[d]).join(" + ");
          map.set(key, [...(map.get(key) || []), d]);
        });
        return [...map];
      };
      const bands = (items, stage) => {
        const s = signature(HASHES.length, true, items);
        for (let b = 0; b < BANDS; b++) {
          const y = s.y(b * ROWS), h = ROWS * s.rowH - 4;
          if (narrow) items.push(text(`bn${b}`, 73, y + h + 12, `band ${b + 1}`, { size: 12 }));
          else items.push(text(`bn${b}`, 50, y + h / 2, `band ${b + 1}`, { a: "end", size: 12 }));
          if (!stage) continue;
          const list = buckets(b), slot = narrow ? 52 : 100, x0 = narrow ? 174 : 340;
          items.push(line(`ar${b}`, s.right + 4, y + h / 2, x0 - 10, y + h / 2, { head: "end" }));
          list.forEach(([key, docs], k) => {
            const hit = docs.length > 1, x = x0 + k * (slot + (narrow ? 4 : 8));
            items.push(box(`bk${b}.${k}`, x, y, slot, h, hit ? "c4" : "ghost", ""));
            docs.forEach((d, i) => items.push(box(`chip${b}.${d}`, x + slot / 2 + (i - (docs.length - 1) / 2) * 24 - 11, y + (narrow ? h / 2 - 11 : 7), 22, 22,
              "solid " + COLOR[d], DOCS[d], { size: 12, r: 11, from: `s.${b * ROWS}.${d}` })));
            if (!narrow) items.push(text(`key${b}.${k}`, x + slot / 2, y + h - 14, key, { size: 11 }));
          });
        }
        return s.y(HASHES.length - 1) + s.rowH;
      };
      const hits = Array.from({ length: BANDS }, (_, b) => b).filter(b => buckets(b).some(([, d]) => d.length > 1));
      add(`Now cut the six rows into ${BANDS} bands of ${ROWS}. Two documents become candidates if some band matches in both of its rows.`, items => bands(items, 0));
      add(`Each band has its own hash table, and both words together are the key. In band ${hits.map(b => b + 1).join(" and ")}, A and B have the same two words and land in the same bucket. C is always alone.`, items => bands(items, 1));
      add(`Only pairs that share a bucket are compared: ${NUMBER[1]} pair here instead of three. Over random hashes a pair like A and B is caught ${pct(caught(jaccard(0, 1)))} of the time, a pair like A and C ${pct(caught(jaccard(0, 2)))}.`, items => {
        const y = bands(items, 1) + (narrow ? 36 : 22);
        const rows = [["A and B", 0, 1, "c4"], ["A and C", 0, 2, "plain"]];
        rows.forEach(([n, a, b, cls], i) => {
          const s = jaccard(a, b), w = narrow ? 340 : 330;
          const t = narrow ? `${n}: similarity ${s.toFixed(2)}, caught ${pct(caught(s))}` : `${n}: similarity ${s.toFixed(2)}, caught ${pct(caught(s))}`;
          items.push(box(`pair${i}`, narrow ? 0 : i * 350, y + (narrow ? i * 48 : 0), w, 38, cls, t, { size: 14 }));
        });
      });
      return frames;
    },
  };

  // ---------- Simulated epoching ----------
  const HIGH = 4, LOW = 80, FULL = 40, SMALL = 10, SHRINK = SMALL / FULL;
  // Reads per block after n blocks of a 50/50 run that walks through both pools in order.
  function reads(n, high, low) {
    const h = Array(HIGH).fill(0), l = Array(LOW).fill(0);
    for (let i = 0; i < n; i++) i % 2 ? l[((i - 1) / 2) % low]++ : h[(i / 2) % high]++;
    return { h, l, eh: n / 2 / high, el: n / 2 / low };
  }

  ANIMS.rereads = {
    title: "Simulated epoching: a small run that repeats like the big one",
    note: "A block is a fixed number of tokens, and both runs draw half of their blocks from each pool. Numbers are how often a block has been read.",
    size: narrow => narrow ? [340, 446] : [680, 356],
    steps(_, narrow) {
      const num = x => String(+x.toFixed(2));
      const frames = [
        { say: "Two pools: 4 blocks of high-quality text and 80 of low-quality text. The plan is a full run of 40 blocks, half from each pool. A small run of 10 has to tell us whether that is wise.", run: FULL, n: 0, high: HIGH, low: LOW, done: 0 },
        { say: "After 8 blocks the full run has read every high-quality block once and 4 of the 80 low-quality ones. So far nothing repeats.", run: FULL, n: 8, high: HIGH, low: LOW, done: 0 },
        { say: "At the end every high-quality block has been read 5 times: 20 reads over 4 blocks. Three quarters of the low-quality pool was never touched.", run: FULL, n: FULL, high: HIGH, low: LOW, done: 1 },
        { say: "The small run on the same pools stops after 10 blocks. It hardly repeats anything, so high-quality text looks free, and the run would vote for even more of it.", run: SMALL, n: SMALL, high: HIGH, low: LOW, done: 2 },
        { say: "The run is 1/4 as long, so shrink both pools to 1/4 as well: 1 high-quality block and 20 low-quality ones.", run: SMALL, n: 0, high: HIGH * SHRINK, low: LOW * SHRINK, done: 2 },
        { say: "Now the small run also reads its high-quality text 5 times and a quarter of its low-quality text. Whatever harm the repetition does shows up in a run that costs a quarter as much.", run: SMALL, n: SMALL, high: HIGH * SHRINK, low: LOW * SHRINK, done: 3 },
      ];
      const cls = n => n === 0 ? "plain" : n === 1 ? "c1" : "solid c4";
      const table = [["Full run", reads(FULL, HIGH, LOW)], ["Small run, same pools", reads(SMALL, HIGH, LOW)],
        ["Small run, small pools", reads(SMALL, HIGH * SHRINK, LOW * SHRINK)]];
      return frames.map(f => {
        const items = [], r = reads(f.n, f.high, f.low);
        // The run, as a strip of blocks
        const per = narrow ? 20 : 40, bw = narrow ? 14 : 14;
        items.push(text("run", 0, 10, `${f.run === FULL ? "Full" : "Small"} run: ${f.n} of ${f.run} blocks read`, { a: "start", cls: "strong", size: 14 }));
        for (let i = 0; i < f.run; i++) items.push(box(`t${i}`, (i % per) * (bw + 3), 26 + Math.floor(i / per) * 19, bw, 16,
          i < f.n ? "solid " + (i % 2 ? "c3" : "c2") : "ghost", "", { r: 3 }));
        // The pools
        const top = narrow ? 88 : 74, hs = 46, ls = narrow ? 18 : 24, cols = narrow ? 16 : 16, lx = narrow ? 0 : 248, ly = narrow ? top + 90 : top + 22;
        items.push(text("hl", 0, top + 6, `High quality: ${f.high} block${f.high > 1 ? "s" : ""}`, { a: "start", size: 13, cls: "c2" }));
        items.push(text("ll", lx, ly - 16, `Low quality: ${f.low} blocks`, { a: "start", size: 13, cls: "c3" }));
        r.h.forEach((n, i) => items.push(box(`h${i}`, i * (hs + 4), top + 22, hs, hs - 6, i < f.high ? cls(n) : "ghost", i < f.high && n ? `${n}×` : "", { size: 15, o: i < f.high ? 1 : 0.4 })));
        r.l.forEach((n, i) => items.push(box(`l${i}`, lx + (i % cols) * (ls + 3), ly + Math.floor(i / cols) * (ls + 3), ls, ls, i < f.low ? cls(n) : "ghost",
          i < f.low && n ? `${n}` : "", { size: 11, r: 3, o: i < f.low ? 1 : 0.4 })));
        // Epochs, one row per finished run
        const ty = narrow ? 308 : 248, c1 = narrow ? 226 : 400, c2 = narrow ? 304 : 540;
        items.push(text("th0", 0, ty, narrow ? "Passes over the pool" : "Passes over the pool (epochs)", { a: "start", cls: "strong", size: 13 }));
        items.push(text("th1", c1, ty, narrow ? "high" : "high quality", { size: 13, cls: "c2" }), text("th2", c2, ty, narrow ? "low" : "low quality", { size: 13, cls: "c3" }));
        items.push(line("rule", 0, ty + 14, narrow ? 340 : 680, ty + 14));
        table.slice(0, f.done).forEach(([name, e], i) => {
          const y = ty + 34 + i * 30;
          items.push(text(`r${i}`, 0, y, name, { a: "start", size: 14 }), text(`r${i}h`, c1, y, num(e.eh), { cls: "strong", size: 15 }), text(`r${i}l`, c2, y, num(e.el), { cls: "strong", size: 15 }));
        });
        return { say: f.say, items };
      });
    },
  };
})();
