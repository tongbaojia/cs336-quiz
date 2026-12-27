/* Animations for Lecture 4. See assets/anims.js for how a definition works. */
(function () {
  "use strict";
  const { ANIMS, box, text, line, cells } = window.CS336.animKit;
  const num = v => v.toLocaleString("en-US"), short = v => String(Math.round(v * 10) / 10).replace("-", "−");

  // ---------- (Q Kᵀ) V against Q (Kᵀ V) ----------
  ANIMS.attnorder = {
    title: "Linear attention: the same three matrices, multiplied in the other order",
    note: "One head with two-dimensional queries, keys and values, counting multiplications only. The two results are equal because no softmax is applied. A softmax acts on the whole n × n grid, so it has to come between the two products and forbids the second order.",
    controls: [{ key: "n", label: "Sequence length n", values: [4, 8, 16], init: 8, fmt: String }],
    size: narrow => narrow ? [340, 396] : [680, 330],
    steps({ n }, narrow) {
      const d = 2, W = narrow ? 340 : 680, c = narrow ? (n === 16 ? 10 : n === 8 ? 17 : 24) : (n === 16 ? 10 : n === 8 ? 19 : 26), g = 1.5, p = c + g;
      const mid = 130, full = 2 * n * n * d, lin = n * d * d + n * d * d;
      const grid = (id, x, rows, cols, cls, from) => cells(id, x, mid - (rows * p - g) / 2, { cols, w: c, h: c, gap: g, r: 2 }, Array.from({ length: rows * cols }, () => [cls, ""]))
        .map(b => from ? { ...b, from } : b);
      // A row of factors, centered: [id, rows, cols, class, name, from]
      const row = list => {
        const sep = narrow ? 24 : 40, wide = list.reduce((a, f) => a + f[2] * p - g, 0) + sep * (list.length - 1), items = [];
        let x = (W - wide) / 2;
        list.forEach(([id, rows, cols, cls, name, from], i) => {
          const w = cols * p - g;
          items.push(...grid(id, x, rows, cols, cls, from),
            text(`${id}.name`, x + w / 2, mid - (rows * p - g) / 2 - 24, name, { cls: "strong", size: 14 }),
            text(`${id}.size`, x + w / 2, mid + (rows * p - g) / 2 + 13, `${rows} × ${cols}`, { size: 11 }));
          if (i) items.push(text(`times${i}`, x - sep / 2, mid, "×", { size: 16 }));
          x += w + sep;
        });
        return items;
      };
      const Q = ["q", n, d, "c1", "Q"], K = ["k", d, n, "c2", "Kᵀ"], V = ["v", n, d, "c3", "V"];
      // Bars that fill as the products are done.
      const bars = (a, b) => {
        const top = narrow ? 274 : 262, x0 = narrow ? 14 : 128, room = narrow ? 312 : 430, items = [];
        [["a", "(Q Kᵀ) V", a, "c4"], ["b", "Q (Kᵀ V)", b, "c2"]].forEach(([id, name, v, cls], i) => {
          const y = top + i * (narrow ? 58 : 32);
          items.push(narrow ? text(`${id}.n`, x0, y, name, { a: "start", cls: "strong" }) : text(`${id}.n`, x0 - 12, y + 11, name, { a: "end", cls: "strong" }));
          const w = Math.max(2, room * v / full), by = narrow ? y + 11 : y;
          if (v) items.push(box(`${id}.bar`, x0, by, w, 22, `solid ${cls}`, ""));
          items.push(narrow ? text(`${id}.v`, x0 + room, y, `${num(v)} multiplications`, { a: "end", size: 12 }) : text(`${id}.v`, v ? x0 + w + 8 : x0, by + 11, num(v), { a: "start", cls: "mono" }));
        });
        return items;
      };
      return [
        { say: `Queries, keys and values for ${n} tokens, each a vector of ${d} numbers. The product Q Kᵀ V can be computed from the left or from the right.`, items: [...row([Q, K, V]), ...bars(0, 0)] },
        { say: `From the left, as softmax attention must. Q Kᵀ scores every token against every token: ${n === 8 ? "an" : "a"} ${n} × ${n} grid that takes ${n} × ${n} × ${d} = ${num(n * n * d)} multiplications.`, items: [...row([["m", n, n, "c4", "Q Kᵀ", "k.0"], V]), ...bars(n * n * d, 0)] },
        { say: `The grid times V costs another ${num(n * n * d)}. The result is one output vector per token, and the total is ${num(2 * n * n * d)}.`, items: [...row([["o", n, d, "solid c1", "output", "m.0"]]), ...bars(2 * n * n * d, 0)] },
        { say: "Back to the start. Without the softmax, matrix multiplication is associative and the bracket can move.", items: [...row([Q, K, V]), ...bars(2 * n * n * d, 0)] },
        { say: `From the right. Kᵀ V has the size of the vectors and not of the sequence: ${d} × ${d}, for ${num(n * d * d)} multiplications. It sums up all ${n} tokens.`, items: [...row([Q, ["s", d, d, "solid c2", "Kᵀ V", "k.0"]]), ...bars(2 * n * n * d, n * d * d)] },
        { say: `Q times that small matrix costs another ${num(n * d * d)}. The output is the same, for ${num(lin)} multiplications in place of ${num(2 * n * n * d)}: ${n / d} times fewer, which is n/d.`, items: [...row([["o", n, d, "solid c1", "output", "s.0"]]), ...bars(2 * n * n * d, lin)] },
        { say: "The ratio n/d grows with the sequence. At n = 128,000 tokens and d = 128 per head it is 1,000. Doubling the text doubles the lower bar and quadruples the upper one.", items: [...row([["o", n, d, "solid c1", "output"]]), ...bars(2 * n * n * d, lin)] },
      ];
    },
  };

  // ---------- A growing cache against three fixed-size states ----------
  const WRITES = [["x", [1, 0], 8], ["y", [0, 1], 10], ["x", [1, 0], 5], ["z", [0.6, 0.8], 6]];
  const KEYS = { x: [1, 0], y: [0, 1], z: [0.6, 0.8] };
  const RULES = {
    sum: { name: "Linear attention", rule: "add", f: (s, k, v) => s.map((e, i) => e + k[i] * v), show: (s, k, v, i) => k[i] ? `+${short(k[i] * v)}` : "" },
    fade: { name: "Mamba-2", rule: "halve, then add", f: (s, k, v) => s.map((e, i) => e / 2 + k[i] * v), show: (s, k, v, i) => (s[i] ? "½ " : "") + (k[i] ? `+${short(k[i] * v)}` : "") },
    delta: {
      name: "Gated DeltaNet", rule: "erase key, then add",
      f(s, k, v) { const old = s[0] * k[0] + s[1] * k[1]; return s.map((e, i) => e + k[i] * (v - old)); },
      show(s, k, v, i) { const old = (s[0] * k[0] + s[1] * k[1]) * k[i]; return (old ? `−${short(old)} ` : "") + (k[i] ? `+${short(k[i] * v)}` : ""); },
    },
  };

  ANIMS.fixedstate = {
    title: "What a fixed-size state remembers: one stream, four memories",
    note: "A toy with two-dimensional keys and one number per value: x has key (1, 0), y has (0, 1) and z has (0.6, 0.8). Mamba-2's decay is held at ½ and Gated DeltaNet's write gate at 1 with no extra decay; in the real models each token sets its own gates. For the cache, the reader is assumed to tell the two writes of x apart by position.",
    size: narrow => narrow ? [340, 512] : [680, 292],
    steps(_, narrow) {
      const pw = narrow ? 162 : 160, X = i => narrow ? 4 + (i % 2) * 170 : 5 + i * 170, Y = i => narrow ? 68 + Math.floor(i / 2) * 226 : 72;
      const kinds = Object.keys(RULES), tw = narrow ? 70 : 92, sx = i => (narrow ? 14 : 124) + i * (tw + (narrow ? 11 : 20));
      const states = [Object.fromEntries(kinds.map(k => [k, [0, 0]]))];
      WRITES.forEach(([, k, v]) => { const s = states[states.length - 1]; states.push(Object.fromEntries(kinds.map(r => [r, RULES[r].f(s[r], k, v)]))); });
      const last = (n, done) => WRITES.slice(0, done).filter(w => w[0] === n).pop()[2];

      const frame = (done, reads, writing) => {
        const items = [];
        WRITES.forEach(([n, k, v], i) => items.push(box(`t${i}`, sx(i), 6, tw, 40, i >= done ? "ghost" : writing && i === done - 1 ? "solid c2" : "c2", `${n} = ${v}`, { sub: narrow ? `(${k.join(", ")})` : `key (${k.join(", ")})`, size: 13 })));
        const head = (i, name, rule) => items.push(text(`p${i}.name`, X(i) + pw / 2, Y(i), name, { cls: "strong", size: 14 }), text(`p${i}.rule`, X(i) + pw / 2, Y(i) + 18, rule, { size: 11 }));
        const foot = (i, hold, get) => {
          reads.forEach((n, j) => {
            const v = get(n), ok = Math.abs(v - last(n, done)) < 1e-9, w = (pw - 16) / 3 - 4;
            items.push(box(`p${i}.r${n}`, X(i) + 8 + (reads.length === 1 ? w + 4 : j * (w + 4)) + 2, Y(i) + 134, w, 36, ok ? "c4" : "c1", `${n}: ${short(v)}`, { size: 12, sub: ok ? "right" : "wrong" }));
          });
          items.push(text(`p${i}.hold`, X(i) + pw / 2, Y(i) + 190, hold, { size: 12 }));
        };
        head(0, "KV cache", "append");
        for (let i = 0; i < 4; i++) items.push(i < done
          ? box(`e${i}`, X(0) + 30, Y(0) + 32 + i * 24, pw - 60, 21, "c2", `${WRITES[i][0]} → ${WRITES[i][2]}`, { size: 12, from: `t${i}` })
          : box(`f${i}`, X(0) + 30, Y(0) + 32 + i * 24, pw - 60, 21, "ghost", ""));
        foot(0, done === 1 ? "holds 1 entry" : `holds ${done} entries`, n => last(n, done));
        kinds.forEach((r, j) => {
          const i = j + 1, s = states[done][r], old = states[Math.max(0, done - 1)][r], w = WRITES[done - 1];
          head(i, RULES[r].name, RULES[r].rule);
          [0, 1].forEach(row => {
            const y = Y(i) + 34 + row * 46, bx = X(i) + 40;
            items.push(text(`p${i}.l${row}`, X(i) + 28, y + 20, "xy"[row], { size: 12 }));
            items.push(box(`p${i}.s${row}`, bx, y, 56, 40, done ? "c3" : "ghost", done ? short(s[row]) : "0", { size: 15 }));
            const t = writing ? RULES[r].show(old, w[1], w[2], row) : "";
            if (t) items.push(text(`p${i}.d${row}.${done}`, bx + 61, y + 20, t, { a: "start", size: 12, cls: "c2", from: `t${done - 1}` }));
          });
          foot(i, "holds 2 numbers", n => KEYS[n][0] * s[0] + KEYS[n][1] * s[1]);
        });
        return items;
      };
      return [
        { say: "Four tokens will each write a value under a key. The cache of softmax attention keeps every write. The other three have a state S of fixed size, here one number for x and one for y.", items: frame(0, [], false) },
        { say: "x = 8. The cache gains an entry. Each state adds key times value, which puts 8 in its x row.", items: frame(1, [], true) },
        { say: "y = 10. The key of y is perpendicular to that of x, so plain linear attention stores both cleanly. Mamba-2's decay shrinks everything older, x included.", items: frame(2, [], true) },
        { say: "x = 5, a new value for an old key. Linear attention can only add. Gated DeltaNet first erases what is stored along this key, then writes.", items: frame(3, [], true) },
        { say: "Read x; the answer should be 5. Linear attention returns 8 + 5 = 13 and Mamba-2 the decayed mix 7. Gated DeltaNet replaced the old value, and it left y alone.", items: frame(3, ["x"], false) },
        { say: "z = 6. A state with two dimensions has no free direction for a third key, so z's key overlaps both x and y, and every write to it touches both rows.", items: frame(4, [], true) },
        { say: "Read all three. Even Gated DeltaNet now gets x and y wrong. Its state is 2 numbers however long the text, while the cache holds one entry per token. Hybrids keep a few softmax layers for this exact recall.", items: frame(4, ["x", "y", "z"], false) },
      ];
    },
  };

  // ---------- Top-2 routing, capacity and a balancing bias ----------
  const WORDS = ["The", "cat", "sat", "on", "a", "mat", "and", "slept"];
  const SCORES = [[0.62, 0.38, 0.58, 0.48], [0.54, 0.68, 0.64, 0.54], [0.48, 0.62, 0.46, 0.4], [0.64, 0.54, 0.32, 0.12],
    [0.54, 0.48, 0.34, 0.6], [0.68, 0.5, 0.66, 0.54], [0.62, 0.7, 0.3, 0.36], [0.78, 0.76, 0.5, 0.52]];
  const EXPERTS = [0, 1, 2, 3], TOPK = 2, SLOTS = 1.25 * TOPK * WORDS.length / EXPERTS.length, GAMMA = 0.05, WATCH = 5;

  ANIMS.moeroute = {
    title: "Top-2 routing: uneven load, dropped tokens and a bias that evens it out",
    note: "Eight tokens, four experts, scores made up. The rule is the one in <a href=\"https://arxiv.org/abs/2412.19437\">DeepSeek-V3</a> with a step γ of 0.05, far larger than a real one. The same eight tokens are routed again after each update to keep the picture simple; in training every step brings a new batch. DeepSeek-V3 itself drops nothing; the capacity limit is the one of GShard and Switch.",
    size: narrow => narrow ? [340, 452] : [680, 394],
    steps(_, narrow) {
      const cw = narrow ? 82 : 150, gx = narrow ? 2 : 16, X = e => (narrow ? 3 : 16) + e * (cw + gx) , bw = narrow ? 64 : 96, bh = 24;
      const base = narrow ? 282 : 246, slotY = i => base - i * (bh + 4);
      // Route with a bias, then update it.
      const rounds = [];
      let bias = [0, 0, 0, 0];
      for (let r = 0; r < 3; r++) {
        const picks = SCORES.map(s => EXPERTS.slice().sort((a, b) => s[b] + bias[b] - s[a] - bias[a]).slice(0, TOPK));
        const load = EXPERTS.map(e => picks.filter(p => p.includes(e)).length);
        rounds.push({ bias, picks, load });
        bias = bias.map((b, e) => b - GAMMA * Math.sign(load[e] - TOPK * WORDS.length / EXPERTS.length));
      }
      // One label per token and slot of its top 2; a token that stays with an expert keeps that shape.
      const seat = [rounds[0].picks.map(p => p.slice())];
      for (let r = 1; r < 3; r++) seat.push(seat[r - 1].map((old, t) => {
        const now = rounds[r].picks[t], fresh = now.filter(e => !old.includes(e));
        return old.map(e => now.includes(e) ? e : fresh.shift());
      }));
      const signed = v => (v < -1e-9 ? "−" : v > 1e-9 ? "+" : "") + Math.abs(v).toFixed(2);

      const frame = (r, { placed = true, drop = false, detail = false, wait = false }) => {
        const { picks, load } = rounds[r], items = [];
        const wx = t => narrow ? 6 + (t % 4) * 83 : 12 + t * 83, wy = t => 8 + (narrow ? Math.floor(t / 4) * 30 : 0);
        WORDS.forEach((w, t) => items.push(box(`w${t}`, wx(t), wy(t), 76, 24, t === WATCH && detail ? "solid c3" : "plain", w, { size: 13 })));
        EXPERTS.forEach(e => {
          const cx = X(e) + cw / 2, over = load[e] > SLOTS;
          for (let i = 0; i < SLOTS; i++) items.push(box(`s${e}.${i}`, cx - bw / 2, slotY(i), bw, bh, "ghost", ""));
          items.push(text(`e${e}`, cx, base + bh + 14, narrow ? `Exp. ${e + 1}` : `Expert ${e + 1}`, { cls: "strong" }));
          items.push(text(`n${e}`, cx, base + bh + 32, !placed ? "—" : over && drop ? `${load[e]} sent, ${load[e] - SLOTS} lost` : `${load[e]} tokens`.replace(/^1 tokens/, "1 token"), { size: narrow ? 11 : 12, cls: placed && over ? "c1" : "" }));
          if (placed) WORDS.map((_, t) => t).filter(t => picks[t].includes(e)).forEach((t, i) => {
            const lost = drop && i >= SLOTS;
            items.push(box(`d${t}.${seat[r][t].indexOf(e)}`, cx - bw / 2, slotY(i) - (i >= SLOTS ? 8 : 0), bw, bh,
              lost ? "off" : t === WATCH && detail ? "solid c3" : i >= SLOTS ? "c1" : "c2", WORDS[t], { size: 12, from: `w${t}` }));
          });
          if (detail) {
            const s = SCORES[WATCH][e], b = rounds[r].bias[e], won = picks[WATCH].includes(e), y = base + bh + 52;
            items.push(box(`q${e}`, X(e) + 2, y, cw - 4, narrow ? 58 : 44, won ? "c3" : "plain", narrow ? `${s.toFixed(2)}\n${signed(b) || "0"}` : `${s.toFixed(2)} ${b < 0 ? "−" : "+"} ${Math.abs(b).toFixed(2)}`, { size: 12, sub: `= ${(s + b).toFixed(2)}` }));
          }
        });
        if (placed) items.push(line("cap", X(0), slotY(SLOTS - 1) - 6, X(3) + cw, slotY(SLOTS - 1) - 6, { dash: true, cls: "c1" }));
        if (detail) items.push(text("q", narrow ? 170 : 340, base + bh + (narrow ? 122 : 108), narrow ? "“mat”: score, then bias, then sum" : "“mat”: its score for each expert, plus that expert’s bias", { size: 12 }));
        return items;
      };
      const [a, b, c] = rounds.map(r => r.load);
      return [
        { say: `Eight tokens and four experts. Each token goes to the ${TOPK} experts that score it highest, so there are 16 visits to share out: 4 per expert if the load were even.`, items: frame(0, { placed: false }) },
        { say: `Every token picks for itself, and nothing makes the picks even. Expert 1 is popular and gets ${a[0]} tokens; expert 4 gets ${a[3]}. If all ran, everyone would wait for expert 1.`, items: frame(0, {}) },
        { say: `A capacity factor of 1.25 gives each expert 1.25 × 4 = ${SLOTS} slots. Two tokens miss out on expert 1 while ${EXPERTS.reduce((n, e) => n + Math.max(0, SLOTS - a[e]), 0)} slots stay empty elsewhere: lost work and wasted work at once.`, items: frame(0, { drop: true }) },
        { say: "Now add a bias to each expert’s score when choosing. It starts at 0. Follow “mat”: its two best scores are 0.68 and 0.66, so it goes to experts 1 and 3.", items: frame(0, { drop: true, detail: true }) },
        { say: `Experts above the average of 4 lose 0.05 of bias, those below gain 0.05. The loads become ${b.join(", ")}: one token moved from expert 1 to expert 3.`, items: frame(1, { drop: true, detail: true }) },
        { say: `The same rule again. For “mat”, expert 4 now beats expert 1, 0.64 to 0.58, and it moves. The loads are ${c.join(", ")}.`, items: frame(2, { drop: true, detail: true }) },
        { say: `Nothing is dropped, and the longest queue went from ${a[0]} tokens to ${c[0]}. The bias only decides who is chosen: the output weights still use the raw scores, so this balancing adds no gradient.`, items: frame(2, { drop: true }) },
      ];
    },
  };
})();
