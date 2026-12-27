/* Animations for Lecture 10. See assets/anims.js for how a definition works. */
(function () {
  "use strict";
  const { ANIMS, box, text, line } = window.CS336.animKit;
  const sum = list => list.reduce((a, b) => a + b, 0), upTo = n => Array.from({ length: n }, (_, i) => i);

  // ---------- prefill, then decode: which attention scores each pass computes ----------
  const WORDS = ["The", "cat", "sat", "on", "the", "old", "mat", "and", "ran"], PROMPT = 4, LAST = 8;
  const triangle = n => n * (n + 1) / 2;

  ANIMS.prefilldecode = {
    title: "Prefill, then decode: with a cache, every score is computed once",
    note: "One attention layer and one head, four prompt tokens and five generated ones. A cell is one query (row) scored against one key (column); causal masking leaves the lower triangle. The row of KV boxes is the cache.",
    controls: [{ key: "cache", label: "KV cache", values: [true, false], init: true, fmt: v => v ? "On" : "Off" }],
    size: narrow => [narrow ? 340 : 680, narrow ? 472 : 378],
    steps({ cache }, narrow) {
      const c = narrow ? 27 : 32, gap = 3, left = narrow ? 48 : 62, top = narrow ? 94 : 92;
      const x = j => left + j * (c + gap), y = i => top + i * (c + gap);
      const fed = n => cache && n > PROMPT ? 1 : n, scores = n => cache && n > PROMPT ? n : triangle(n);
      const total = (on, n) => sum(upTo(n + 1).filter(m => m >= PROMPT).map(m => on && m > PROMPT ? m : triangle(m)));
      const most = total(false, LAST), px = narrow ? 11 : 13;
      const frame = (n, before, say, phase) => {
        const items = [text("phase", narrow ? 170 : left + 4.5 * (c + gap), 14, phase, { size: 14 })];
        const known = n ? n + 1 : PROMPT;
        upTo(known).forEach(j => items.push(text(`w${j}`, x(j) + c / 2, 40, WORDS[j],
          { size: px, cls: j >= PROMPT ? "strong c3" : "strong", from: j === n && n ? `s${n - 1}.${n - 1}` : undefined })));
        if (cache) {
          items.push(text("kvl", left - 8, 65, "Cache", { size: 11, a: "end" }));
          upTo(n).forEach(j => items.push(box(`kv${j}`, x(j), 54, c, 22, j < before ? "c2" : "solid c2", "KV", { size: 11 })));
        }
        upTo(LAST).forEach(i => upTo(i + 1).forEach(j => {
          const now = i < n && (i >= before || !cache);
          items.push(box(`s${i}.${j}`, x(j), y(i), c, c, now ? "solid c1" : i < n ? "off" : "ghost"));
        }));
        upTo(n).forEach(i => items.push(text(`r${i}`, left - 8, y(i) + c / 2, WORDS[i], { size: px, a: "end" })));
        const px0 = narrow ? 12 : 400, py = narrow ? 356 : 74, bw = narrow ? 200 : 172;
        const row = (id, k, label, value) => items.push(text(`${id}l`, px0, py + k * 22, label, { a: "start" }),
          text(`${id}v`, narrow ? 326 : 668, py + k * 22, value, { a: "end", cls: "strong" }));
        row("fed", 0, "Tokens fed in this pass", n ? fed(n) : 0);
        row("now", 1, "Scores computed in this pass", n ? scores(n) : 0);
        const by = narrow ? 402 : 156;
        items.push(text("sofar", px0, by, "Scores computed so far", { a: "start" }));
        [[true, "Cache on"], [false, "Cache off"]].forEach(([on, name], k) => {
          const v = n ? total(on, n) : 0, yy = by + 16 + k * 28;
          items.push(text(`b${on}l`, px0, yy + 10, name, { a: "start", size: 12 }),
            box(`b${on}`, px0 + 66, yy, Math.max(1, bw * v / most), 20, on === cache ? "solid c1" : "c1"),
            text(`b${on}v`, narrow ? 326 : 668, yy + 10, v, { a: "end", cls: "strong" }));
        });
        if (!narrow) items.push(box("k1", px0, 262, 16, 16, "solid c1"), text("k1t", px0 + 24, 270, "computed in this pass", { a: "start", size: 12 }),
          box("k2", px0, 286, 16, 16, "off"), text("k2t", px0 + 24, 294, "computed in an earlier pass", { a: "start", size: 12 }));
        return { say, items };
      };
      const phase = n => n === PROMPT ? "Pass 1: prefill" : `Pass ${n - PROMPT + 1}: decode`;
      const on = {
        4: "Prefill: all four prompt tokens go through in one pass, like training. That costs 10 scores, fills four cache entries, and the last row predicts the next token, “the”.",
        5: "Decode: only “the” is fed in. Its row needs the keys and values of all five tokens, and four of them are read from the cache. 5 scores instead of 15.",
        6: "One more token, one more row. The model runs on a single token, but it reads the whole cache, which has grown by one entry.",
        7: "The gray rows are never touched again. A pass now does little arithmetic and a lot of reading: that is why decode waits for memory.",
        8: `After five tokens the triangle is full and every cell was computed once: ${total(true, 8)} scores. Rerunning the history takes ${total(false, 8)}, and the gap widens with length: T² against T³.`,
      }, off = {
        4: "The first pass is the same either way: four tokens, 10 scores, and the last row predicts “the”. Nothing is kept.",
        5: "The model only takes whole sequences, so all five tokens go in again. 15 scores are computed, and 10 of them repeat the pass before.",
        6: "Six tokens in, 21 scores, one new token out. Only the last row is new.",
        7: "Each pass costs as much as a prefill of the whole text so far, and yields a single token.",
        8: `Five tokens took ${total(false, 8)} scores; the cache needs ${total(true, 8)}. That is ${(total(false, 8) / total(true, 8)).toFixed(1)} times the work already, and the gap widens with length: T³ against T².`,
      };
      return [frame(0, 0, "The prompt has four tokens. A token is scored against itself and everything before it, so the full computation is a triangle.", "Prompt")]
        .concat([4, 5, 6, 7, 8].map(n => frame(n, n === PROMPT ? 0 : n - 1, (cache ? on : off)[n], phase(n))));
    },
  };

  // ---------- speculative decoding ----------
  // Each drafted token: word, draft probability p, target probability q, the random number u.
  const COST = 0.11;
  const ROUNDS = [
    { draft: [["sat", 0.5, 0.6, 0.52], ["on", 0.6, 0.48, 0.35], ["a", 0.4, 0.1, 0.71], ["mat", 0.5, null, null]], extra: "the" },
    { draft: [["old", 0.5, 0.7, 0.93], ["red", 0.3, 0.27, 0.42], ["mat", 0.6, 0.9, 0.17], ["and", 0.4, 0.3, 0.08]], extra: "then" },
    { draft: [["slept", 0.5, 0.2, 0.66], ["all", 0.4, null, null], ["day", 0.7, null, null], ["long", 0.2, null, null]], extra: "ran" },
  ].map(r => {
    const no = r.draft.findIndex(([, p, q, u]) => q == null || u >= Math.min(1, q / p));
    const kept = no < 0 ? r.draft.length : no;
    return { ...r, kept, out: r.draft.slice(0, kept).map(d => d[0]).concat(r.extra) };
  });

  ANIMS.specdecode = {
    title: "Speculative decoding: nine tokens from three target passes",
    note: `The probabilities and random numbers <i>u</i> are made up. <i>p</i> is the draft, <i>q</i> the target. A draft step is drawn at ${COST * 100}% of a target pass, about right for an 8B draft and a 70B target limited by memory bandwidth.`,
    size: narrow => [narrow ? 340 : 680, narrow ? 432 : 402],
    steps(_, narrow) {
      const w = narrow ? 52 : 96, g = narrow ? 5 : 8, left = narrow ? 48 : 132, x = i => left + i * (w + g);
      const rowY = narrow ? { d: 112, q: 164, r: 212, u: 238 } : { d: 92, q: 150, r: 204, u: 230 }, h = narrow ? 40 : 42;
      const unit = narrow ? 29 : 56, bx = narrow ? 48 : 90, by = narrow ? 326 : 312, cols = narrow ? 6 : 11, ow = narrow ? 50 : 52;
      const f = v => v.toFixed(2);
      const frame = (r, stage, say) => {
        // stage: 1 drafted, 2 scored, 3 accepted ones are out, 4 the target's own token is out too
        const R = ROUNDS[r], items = [];
        const before = ROUNDS.slice(0, r).flatMap(R => R.out), out = before.concat(stage >= 4 ? R.out : stage === 3 ? R.out.slice(0, R.kept) : []);
        items.push(text("phase", narrow ? 170 : 340, 14, stage === 5 ? "Tally" : `Round ${r + 1}`, { size: 14 }));
        ["The", "cat"].concat(out).forEach((t, i) => {
          const n = i - 2 - before.length, own = i > 1 && ROUNDS.some((R, k) => i - 2 === sum(ROUNDS.slice(0, k + 1).map(R => R.out.length)) - 1);
          items.push(box(`o${i}`, narrow ? 6 + (i % cols) * (ow + 5.5) : 14 + i * (ow + 8), narrow ? 32 + Math.floor(i / cols) * 32 : 34, ow, 27, i < 2 ? "plain" : own ? "solid c2" : "c1", t,
            { size: 12, from: n >= 0 && n < R.kept && stage === 3 ? `d${r}.${n}` : n === R.kept && stage === 4 ? `q${r}.${n}` : undefined }));
        });
        if (stage < 5) {
          const label = (id, y, a) => items.push(text(id, left - (narrow ? 7 : 10), y, a, { a: "end", size: narrow ? 11 : 13 }));
          label("ld", rowY.d + h / 2, narrow ? "Draft" : "Draft proposes");
          R.draft.forEach(([t, p, q], i) => {
            const dead = stage >= 3 && i > R.kept, bad = stage >= 3 && i === R.kept;
            items.push(box(`d${r}.${i}`, x(i), rowY.d, w, h, dead ? "ghost" : bad ? "off" : "c1", t, { sub: `p ${f(p)}`, size: narrow ? 12 : 13 }));
          });
          if (stage >= 2) {
            label("lq", rowY.q + h / 2, narrow ? "Target" : "Target, one pass");
            items.push(box("pass", x(0) - 4, rowY.q - 4, 5 * w + 4 * g + 8, h + 8, "plain", ""));
            upTo(5).forEach(i => {
              const own = i === R.kept, d = R.draft[i], dead = stage >= 3 && i > R.kept;
              const q = d && d[2] != null ? `q ${f(d[2])}` : i === 4 ? "bonus" : "q";
              items.push(box(`q${r}.${i}`, x(i), rowY.q, w, h, dead ? "ghost" : stage >= 4 && own ? "solid c2" : "c2", stage >= 4 && own ? R.extra : dead ? "unused" : q, { size: narrow ? 11 : 13 }));
            });
          }
          if (stage >= 3) {
            label("lr", rowY.r + 4, narrow ? "Accept" : "min(1, q/p)");
            label("lu", rowY.u + 4, narrow ? "u" : "Random u");
            R.draft.forEach(([, p, q, u], i) => {
              if (i > R.kept) return;
              const ok = i < R.kept;
              items.push(text(`r${r}.${i}`, x(i) + w / 2, rowY.r + 4, f(Math.min(1, q / p)), { cls: "mono" }),
                text(`u${r}.${i}`, x(i) + w / 2, rowY.u + 4, f(u), { cls: "mono" }),
                text(`v${r}.${i}`, x(i) + w / 2, rowY.u + 26, ok ? "keep" : "reject", { cls: ok ? "strong c4" : "strong", size: narrow ? 12 : 13 }));
            });
          }
        }
        // the time line
        const n = out.length;
        items.push(text("tl", bx, by - 16, "Time, in target passes", { a: "start", size: 12 }));
        items.push(text("tsl", bx - 8, by + 12, narrow ? "Spec." : "Speculative", { a: "end", size: narrow ? 11 : 12 }), text("tpl", bx - 8, by + 46, "Plain", { a: "end", size: narrow ? 11 : 12 }));
        let at = bx;
        upTo(r + 1).forEach(k => {
          upTo(4).forEach(i => { items.push(box(`td${k}.${i}`, at, by, unit * COST - 1, 24, "solid c1", "", { r: 1 })); at += unit * COST; });
          if (k < r || stage >= 2) { items.push(box(`tt${k}`, at, by, unit - 1, 24, "solid c2", `${k + 1}`, { size: 12, r: 2 })); at += unit; }
        });
        upTo(n).forEach(i => items.push(box(`tp${i}`, bx + i * unit, by + 34, unit - 1, 24, "off", `${i + 1}`, { size: 12, r: 2 })));
        items.push(text("cnt", narrow ? 170 : 340, by + 78, `${n} tokens, ${r + (stage >= 2 ? 1 : 0)} target pass${r + (stage >= 2 ? 1 : 0) === 1 ? "" : "es"}, ${4 * (r + 1)} draft steps`, { cls: "strong" }));
        if (stage === 5) {
          const spent = ROUNDS.length * (1 + 4 * COST), y0 = narrow ? 128 : 104, lines = [["Tokens produced", n], ["Target passes", ROUNDS.length], ["Tokens per target pass", (n / ROUNDS.length).toFixed(1)], ["Time, with the draft's 12 steps", `${spent.toFixed(2)} passes`], ["Speedup over plain decoding", `${(n / spent).toFixed(1)}×`]];
          lines.forEach(([a, b], i) => items.push(text(`s${i}`, narrow ? 24 : 170, y0 + i * 28, a, { a: "start" }), text(`t${i}`, narrow ? 316 : 510, y0 + i * 28, b, { a: "end", cls: "strong" })));
        }
        return { say, items };
      };
      const spent = ROUNDS.length * (1 + 4 * COST), n = sum(ROUNDS.map(R => R.out.length));
      return [
        frame(0, 1, "The small draft model writes four tokens one after another and records the probability p it gave each. Four draft steps take less time than half a target pass."),
        frame(0, 2, "The target reads all four at once. One pass gives its probability q at each position, plus the position after the last one."),
        frame(0, 3, "Go left to right and keep a token when u falls below min(1, q/p). “sat” and “on” stay. “a” has 0.10 / 0.40 = 0.25, and u = 0.71 rejects it. “mat” followed “a”, so it goes too."),
        frame(0, 4, "The rejected position is redrawn from the target's excess over the draft, max(q−p, 0) rescaled to sum to 1. That gives “the” and makes the output an exact sample from the target."),
        frame(1, 2, "Round 2 starts from the longer text. Four more draft steps and one more target pass."),
        frame(1, 4, "All four are kept. The same pass already scored the position after them, so one more token, “then”, is drawn from q for free. Five tokens from one pass."),
        frame(2, 2, "Round 3: this time the draft heads the wrong way with its first word."),
        frame(2, 4, "“slept” is rejected at once and the other three with it. The target still supplies one token, so a bad round costs the draft steps and nothing else."),
        frame(2, 5, `${n} tokens took ${ROUNDS.length} target passes instead of ${n}. With the draft's time included that is ${spent.toFixed(2)} passes, ${(n / spent).toFixed(1)} times faster, and the target's distribution is unchanged.`),
      ];
    },
  };

  // ---------- static and continuous batching ----------
  const REQUESTS = [["A", 2], ["B", 9], ["C", 3], ["D", 4], ["E", 3], ["F", 8], ["G", 2], ["H", 5]], SLOTS = 4;
  function schedule(mode) {
    const free = upTo(SLOTS).map(() => 0); // the step at which each slot is next available
    const runs = REQUESTS.map(([name, len], i) => {
      if (mode === "static" && i % SLOTS === 0) free.fill(Math.max(...free)); // the whole batch waits for its longest member
      const start = mode === "static" ? free[i % SLOTS] : Math.min(...free), slot = mode === "static" ? i % SLOTS : free.indexOf(start);
      free[slot] = start + len;
      return { name, len, slot, start };
    });
    const steps = Math.max(...free), used = sum(runs.map(r => r.len));
    return { runs, steps, used, idle: steps * SLOTS - used };
  }

  ANIMS.contbatch = {
    title: "Static and continuous batching: count the idle slots",
    note: "Eight requests are waiting at the start and four fit in a batch; the number is how many tokens each will generate, which the server doesn't know in advance. Every decode step is drawn equally long, and the prefill of each request is left out.",
    controls: [{ key: "mode", label: "Batching", values: ["static", "continuous"], init: "static", fmt: v => v === "static" ? "Static" : "Continuous" }],
    size: narrow => [narrow ? 340 : 680, narrow ? 462 : 340],
    steps({ mode }, narrow) {
      const S = schedule("static"), K = schedule("continuous"), now = mode === "static" ? S : K;
      const color = i => `c${(i % 4) + 1}`;
      // Time runs to the right, or down on a phone.
      const u = narrow ? 20 : 35, h = narrow ? 68 : 40, t0 = narrow ? 88 : 62, s0 = narrow ? 34 : 98, pad = narrow ? 6 : 8;
      const at = (slot, start, len) => narrow ? [s0 + slot * (h + pad), t0 + start * u, h, len * u - 2] : [t0 + start * u, s0 + slot * (h + pad), len * u - 2, h];
      const frame = (t, say) => {
        const items = [text("phase", narrow ? 170 : 340, 14, t ? `After ${t} decode steps` : "Before the first step", { size: 14 })];
        upTo(SLOTS).forEach(s => { const [bx, by] = at(s, 0, 1); items.push(narrow ? text(`sl${s}`, bx + h / 2, 76, `Slot ${s + 1}`, { size: 12 }) : text(`sl${s}`, 54, by + h / 2, `Slot ${s + 1}`, { a: "end", size: 12 })); });
        const started = r => r.start < t, queue = now.runs.filter(r => !started(r));
        items.push(text("ql", narrow ? 6 : 54, 46, queue.length ? "Queue" : "Queue: empty", { a: narrow || !queue.length ? "start" : "end", size: 12, ...(queue.length || narrow ? {} : { x: 15 }) }));
        let idle = 0;
        upTo(SLOTS).forEach(s => upTo(t).forEach(k => {
          if (now.runs.some(r => r.slot === s && r.start <= k && k < r.start + r.len)) return;
          idle++;
          items.push(box(`i${s}.${k}`, ...at(s, k, 1), "ghost", "", { r: 2 }));
        }));
        now.runs.forEach((r, i) => {
          if (started(r)) items.push(box(`r${r.name}`, ...at(r.slot, r.start, Math.min(r.len, t - r.start)), (r.start + r.len <= t ? "" : "solid ") + color(i), r.name, { size: 12 }));
          else { const q = queue.indexOf(r); items.push(box(`r${r.name}`, narrow ? 48 + q * 36 : 62 + q * 50, 32, narrow ? 32 : 44, 28, color(i), `${r.name} ${r.len}`, { size: 12 })); }
        });
        upTo(4).forEach(k => { const v = k * 5; items.push(narrow ? text(`t${k}`, 28, t0 + v * u + (k ? 0 : 5), v, { a: "end", size: 11 }) : text(`t${k}`, t0 + v * u, 298, v, { size: 11 })); });
        if (t) items.push(narrow ? line("cur", 32, t0 + t * u, 330, t0 + t * u, { dash: true }) : line("cur", t0 + t * u - 1, 90, t0 + t * u - 1, 290, { dash: true }));
        const done = sum(now.runs.map(r => Math.max(0, Math.min(r.len, t - r.start))));
        const yy = narrow ? 446 : 324, stats = [["Tokens", done], ["Idle slot-steps", t ? `${idle} of ${t * SLOTS} (${Math.round(100 * idle / (t * SLOTS))}%)` : 0]];
        items.push(text("st0", narrow ? 12 : 62, yy, `${stats[0][0]}: ${stats[0][1]}`, { a: "start", cls: "strong" }),
          text("st1", narrow ? 328 : 657, yy, `${stats[1][0]}: ${stats[1][1]}`, { a: "end", cls: "strong" }));
        return { say, items };
      };
      const pc = s => Math.round(100 * s.idle / (s.steps * SLOTS)), E = m => m.runs[4].start;
      return mode === "static" ? [
        frame(0, "Eight requests wait for four slots. The server doesn't know how many tokens each will need."),
        frame(2, "The batch A, B, C, D has made two steps. A is done and its answer is complete."),
        frame(4, "C and D are done as well. The batch is fixed until its last member ends, so three of four slots do nothing (dashed)."),
        frame(9, `B needed ${E(S)} steps and held everyone up. E, which wants 3 tokens, has been waiting all this time for its first one.`),
        frame(14, "The second batch repeats the pattern: F is long, and G, E and H finish one after another and leave their slots empty."),
        frame(S.steps, `${S.used} tokens in ${S.steps} steps, with ${pc(S)}% of the slot-steps idle. Continuous batching needs ${K.steps} steps for the same requests.`),
      ] : [
        frame(0, "The same eight requests and four slots. This time the batch is rebuilt after every decode step."),
        frame(2, "A is done after two steps. The scheduler looks at the queue now, without waiting for B."),
        frame(4, "E took A's slot at step 2 and F took C's at step 3. E waited 2 steps for its first token; with static batching it waits 9."),
        frame(6, "G and H are in as well. Members now sit at different positions in their texts, which is why attention runs per sequence while the MLP runs on all of them together."),
        frame(9, "The queue has been empty since step 5, so slots now stay free. A busy server would have the next request ready."),
        frame(K.steps, `${K.used} tokens in ${K.steps} steps instead of ${S.steps}: ${(S.steps / K.steps).toFixed(1)} times the throughput. ${pc(K)}% of the slot-steps are idle against ${pc(S)}%, and only because the queue ran dry.`),
      ];
    },
  };
})();
