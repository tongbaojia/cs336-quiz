/* Animations for Lecture 1. See assets/anims.js for how a definition works. */
(function () {
  "use strict";
  const { ANIMS, box, text } = window.CS336.animKit;

  // ---------- byte-level BPE, as in the lecture's code ----------
  // A token is { id, s, at }: its number, what to print, and the position of its first byte.
  const show = (byte, ascii) => !ascii ? byte.toString(16) : byte === 32 ? "␣" : String.fromCharCode(byte);
  function bytes(str) {
    const list = [...new TextEncoder().encode(str)], ascii = list.every(b => b < 128);
    return list.map((b, at) => ({ id: b, s: show(b, ascii), at }));
  }
  const key = (a, b) => `${a.id},${b.id}`;
  function count(seq) {
    const pairs = new Map(); // in order of first appearance, like the dictionary in the lecture
    seq.slice(1).forEach((b, i) => {
      const a = seq[i], p = pairs.get(key(a, b)) || { k: key(a, b), a: a.s, b: b.s, n: 0 };
      p.n++;
      pairs.set(p.k, p);
    });
    return [...pairs.values()];
  }
  function merge(seq, k, id) {
    const out = [];
    for (let i = 0; i < seq.length; i++) {
      if (i + 1 < seq.length && key(seq[i], seq[i + 1]) === k) { out.push({ id, s: seq[i].s + seq[i + 1].s, at: seq[i].at }); i++; }
      else out.push(seq[i]);
    }
    return out;
  }
  function train(str, merges) {
    const rounds = [];
    let seq = bytes(str);
    for (let m = 0; m < merges; m++) {
      const pairs = count(seq), best = pairs.reduce((a, p) => p.n > a.n ? p : a), id = 256 + m, after = merge(seq, best.k, id);
      rounds.push({ before: seq, pairs, best, id, s: best.a + best.b, after });
      seq = after;
    }
    return rounds;
  }

  // ---------- shared drawing ----------
  const color = id => id < 256 ? "plain" : `c${id - 255}`;
  // The positions in seq that the pair k covers.
  function covered(seq, k) {
    const hit = new Set();
    for (let i = 0; i + 1 < seq.length; i++) if (key(seq[i], seq[i + 1]) === k) { hit.add(i); hit.add(i + 1); i++; }
    return hit;
  }
  const row = (seq, x, y, cols, pitch, w, cls) => seq.map((t, i) => box(`t${t.at}`, x + (i % cols) * pitch, y + Math.floor(i / cols) * 46,
    w, 40, cls(t, i), t.s, { sub: String(t.id), size: t.s.length > 3 ? 11 : 13 }));
  const counters = (y, W, list) => list.flatMap(([label, value], i) => {
    const x = W * (2 * i + 1) / (2 * list.length);
    return [text(`n${i}`, x, y, value, { size: 20, cls: "strong" }), text(`nl${i}`, x, y + 20, label, { size: 12 })];
  });

  ANIMS.bpetrain = {
    title: "BPE training: three merges take “the cat in the hat” from 18 tokens to 12",
    note: "The lecture's own string and code. ␣ is a space; the small number is the token id. Ties go to the pair seen first, as in the lecture; Assignment 1 breaks them by comparing the bytes.",
    size: narrow => narrow ? [340, 410] : [680, 330],
    steps(_, narrow) {
      const rounds = train("the cat in the hat", 3), W = narrow ? 340 : 680, n0 = rounds[0].before.length;
      const cols = narrow ? 9 : 18, x0 = narrow ? 5 : 8, yp = narrow ? 170 : 122, yv = narrow ? 306 : 212;
      function frame(seq, cls, pairs, learned, fresh) {
        const items = [text("ls", x0, 16, "Text as tokens", { a: "start", size: 12 }), ...row(seq, x0, 30, cols, 37, 34, cls),
          text("lp", x0, yp - 14, "Adjacent pairs", { a: "start", size: 12 }), text("lv", x0, yv - 14, "Vocabulary", { a: "start", size: 12 })];
        const pw = narrow ? 104 : 124, pp = narrow ? 113 : 135, per = narrow ? 3 : 5;
        pairs.forEach((p, i) => items.push(box(p.id, x0 + (i % per) * pp, yp + Math.floor(i / per) * 46, pw, 40, p.cls, p.t, { sub: p.sub })));
        const vw = narrow ? 76 : 124, vp = narrow ? 85 : 135;
        items.push(box("v", x0, yv, vw, 40, "plain", "0–255", { sub: narrow ? "all bytes" : "every single byte" }));
        learned.forEach((r, i) => items.push(box(`v${r.id}`, x0 + (i + 1) * vp, yv, vw, 40, color(r.id), r.s, {
          sub: String(r.id), from: r === fresh ? `t${r.after.find(t => t.id === r.id).at}` : undefined })));
        items.push(...counters(yv + 72, W, [["tokens", String(seq.length)], ["vocabulary", String(256 + learned.length)], ["bytes per token", (n0 / seq.length).toFixed(2)]]));
        return items;
      }
      const pairBoxes = (r, done) => {
        const often = r.pairs.filter(p => p.n > 1), rest = r.pairs.length - often.length;
        return [...often.map(p => ({ id: `p${p.k}`, t: `${p.a} + ${p.b}`, sub: done && p === r.best ? `now ${r.id}` : `${p.n} times`,
          cls: p === r.best ? `solid ${color(r.id)}` : done ? "off" : "plain" })), { id: "rest", t: `${rest} others`, sub: "once each", cls: "off" }];
      };
      const start = rounds[0].before;
      const say = [
        ["Count neighbors. Four pairs occur twice: t+h, h+e, e+␣ and a+t. The tie goes to the first one seen, t+h.",
          "Merge t+h into a new token, 256, wherever it occurs. Two tokens disappear and the vocabulary gains one entry."],
        ["Count again on the new sequence. The pair h+e is gone, because h is now inside 256. The first of the three leaders is th+e.",
          "Merge it into 257. A merge can build on earlier merges, so tokens grow longer one step at a time: t, th, the."],
        ["Count again. Now the word and the space after it form a pair, and it occurs twice.",
          `Merge it into 258. After three merges, 18 bytes take ${rounds[2].after.length} tokens, 1.5 bytes each, for three extra vocabulary entries. Real tokenizers do this tens of thousands of times.`],
      ];
      return [
        { say: "Start with the UTF-8 bytes. Each of the 18 bytes is one token, so there is 1 byte per token and the vocabulary is the 256 possible bytes.",
          items: frame(start, () => "plain", [{ id: "rest", t: "not counted", sub: "yet", cls: "off" }], []) },
        ...rounds.flatMap((r, i) => {
          const hit = covered(r.before, r.best.k);
          return [
            { say: say[i][0], items: frame(r.before, (t, j) => hit.has(j) ? `solid ${color(r.id)}` : color(t.id), pairBoxes(r), rounds.slice(0, i)) },
            { say: say[i][1], items: frame(r.after, t => color(t.id), pairBoxes(r, true), rounds.slice(0, i + 1), r) },
          ];
        }),
      ];
    },
  };

  ANIMS.bpeencode = {
    title: "BPE encoding: replay the merges in the order they were learned",
    note: "The tokenizer is the one trained above, with three merges. For 你好 the cells show the bytes in hexadecimal. A real tokenizer looks up only the merges that can apply; looping over all of them, as here, is what makes the lecture's version slow.",
    controls: [{ key: "s", label: "New text", values: ["the quick brown fox", "that hat", "你好"], init: "the quick brown fox" }],
    size: narrow => narrow ? [340, 324] : [680, 300],
    steps({ s }, narrow) {
      const rounds = train("the cat in the hat", 3), W = narrow ? 340 : 680, x0 = narrow ? 4 : 9;
      const cols = narrow ? 10 : 19, pitch = narrow ? 33.4 : 35, w = narrow ? 31 : 32, ym = narrow ? 156 : 112;
      const start = bytes(s), n0 = start.length;
      const frame = (seq, at, found, cls, out) => {
        const mw = narrow ? 104 : 212, mp = narrow ? 114 : 225;
        return [text("ls", x0, 16, "Text as tokens", { a: "start", size: 12 }), ...row(seq, x0, 30, cols, pitch, w, cls),
          text("lm", x0, ym - 14, "Learned merges, in order", { a: "start", size: 12 }),
          ...rounds.map((r, i) => box(`m${i}`, x0 + i * mp, ym, mw, 44, i === at ? `solid ${color(r.id)}` : i < at ? (found[i] ? color(r.id) : "off") : "plain",
            `${r.best.a} + ${r.best.b} → ${r.id}`, { sub: found[i] == null ? "waiting" : found[i] ? `${found[i]} found` : "no match" })),
          ...counters(ym + 80, W, [["bytes", String(n0)], ["tokens", String(seq.length)], ["bytes per token", (n0 / seq.length).toFixed(2)]]),
          box("out", x0, ym + 122, W - 2 * x0, 34, out ? "c4" : "ghost", out || "decode: not run yet", { size: 13 })];
      };
      const found = [], items = [], seqs = [start];
      items.push(frame(start, -1, [], () => "plain"));
      rounds.forEach((r, i) => {
        const before = seqs[i], after = merge(before, r.best.k, r.id);
        found.push(before.length - after.length);
        seqs.push(after);
        items.push(frame(after, i, found.slice(), t => t.id === r.id ? `solid ${color(r.id)}` : color(t.id)));
      });
      const last = seqs[3];
      items.push(frame(last, 3, found.slice(), t => color(t.id), narrow ? `decode: join all bytes → ${s}` : `decode: join the bytes of every token → ${s}`));
      const say = {
        "the quick brown fox": ["Encoding starts from the bytes too. This text was never in the training data, and all 19 bytes have a token.",
          "First merge: t+h occurs once, at the start, and becomes 256.",
          "Second merge: 256+e becomes 257. This rule could not have matched before the first one ran, which is why the order matters.",
          "Third merge: 257 and the space become 258. Four bytes are now one token.",
          "The other 15 bytes stay single: 16 tokens, 1.19 bytes each against 1.50 on the training text. Decoding joins the bytes and gives the text back exactly."],
        "that hat": ["Encoding starts from the bytes: 8 of them, so 8 tokens.",
          "First merge: t+h occurs once and becomes 256.",
          "Second merge: it needs an e after 256, and here an a follows. Nothing changes.",
          "Third merge: it needs 257, which never formed. Nothing changes.",
          "The result is 7 tokens for 8 bytes. a+t occurs twice, but training stopped before learning it, so it stays split. Encoding only replays merges; it learns nothing."],
        "你好": ["Each of these characters takes 3 bytes in UTF-8, so encoding starts with 6 tokens.",
          "First merge: no t+h among these bytes. Nothing changes.", "Second merge: no match.", "Third merge: no match.",
          "Text unlike the training data gets no help: 6 tokens for 2 characters. It still encodes and decodes exactly, so no UNK token is needed. OpenAI's o200k_base has 你好 as one token."],
      }[s];
      return items.map((it, i) => ({ say: say[i], items: it }));
    },
  };
})();
