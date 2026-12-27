/* Animations for Lecture 8. See assets/anims.js for how a definition works. */
(function () {
  "use strict";
  const { ANIMS, box, text, line } = window.CS336.animKit;

  // Who has been added into each cell after t of the 6 ring steps.
  const NAMES = ["A", "B", "C", "D"], mod = n => ((n % 4) + 4) % 4;
  function ring() {
    // has[t][gpu][chunk] = list of GPUs summed so far
    let has = NAMES.map((_, g) => NAMES.map(() => [g]));
    const all = [has], sent = [[]];
    for (let t = 0; t < 6; t++) {
      const now = has.map(g => g.slice()), moves = [];
      NAMES.forEach((_, g) => {
        const chunk = t < 3 ? mod(g - t) : mod(g + 1 - (t - 3)), to = mod(g + 1);
        now[to][chunk] = t < 3 ? [...has[g][chunk], ...has[to][chunk]].sort() : has[g][chunk];
        moves.push([g, to, chunk]);
      });
      has = now;
      all.push(has);
      sent.push(moves);
    }
    return { all, sent };
  }

  ANIMS.ringreduce = {
    title: "Ring all-reduce: every link works at every step",
    note: "Four GPUs, each with a gradient cut into four chunks. Real libraries choose between rings, trees and in-switch reduction by message size.",
    size: narrow => [narrow ? 340 : 680, 284],
    steps(_, narrow) {
      const { all, sent } = ring();
      const w = narrow ? 74 : 124, gap = narrow ? 9 : 40, left = narrow ? 8 : 32, h = 34, top = 66;
      const x = g => left + g * (w + gap), y = c => top + c * (h + 6);
      const say = [
        "Each GPU starts with its own gradient, cut into four chunks. The goal is for all four to end up with the sum A+B+C+D of every chunk.",
        "Reduce-scatter, step 1. Every GPU sends one chunk to its right-hand neighbor, which adds it to its own copy. All four links work at once.",
        "Step 2. Each GPU passes on the chunk it has just added to, so partial sums grow as they travel around the ring.",
        "Step 3. Every chunk has now visited all four GPUs. Each GPU holds one finished chunk, a quarter of the answer.",
        "All-gather, step 1. The finished chunks travel the same ring, and this time they are copied instead of added.",
        "Step 2. Every GPU now has three finished chunks.",
        "Step 3. Everyone has the whole sum. Each GPU sent 6 chunks of a quarter each, 1.5 times its gradient. With N GPUs the volume is 2(N−1)/N, never more than 2, but it takes 2(N−1) steps, and each step has its own delay.",
      ];
      return all.map((has, t) => {
        const items = [];
        NAMES.forEach((n, g) => items.push(text(`gpu${g}`, x(g) + w / 2, 46, `GPU ${n}`, { cls: "strong" })));
        const phase = t === 0 ? "Start" : t < 4 ? `Reduce-scatter ${t} of 3` : `All-gather ${t - 3} of 3`;
        items.push(text("phase", narrow ? 170 : 340, 16, phase, { size: 14 }));
        has.forEach((chunks, g) => chunks.forEach((who, c) => {
          const move = sent[t].find(m => m[1] === g && m[2] === c);
          items.push(box(`c${c}g${g}.${stamp(sent, t, g, c)}`, x(g), y(c), w, h, (who.length === 4 ? "solid " : "") + `c${c + 1}`,
            who.map(i => NAMES[i]).join("+"), { size: narrow ? 12 : 13, from: move && `c${c}g${move[0]}.${stamp(sent, t - 1, move[0], c)}` }));
        }));
        if (t) sent[t].forEach(([g, to]) => {
          const base = y(3) + h + 12;
          items.push(to ? line(`l${g}`, x(g) + w / 2, base, x(to) + w / 2 - 6, base, { head: "end", bend: -7 })
            : line(`l${g}`, x(3) + w / 2, base + 22, x(0) + w / 2, base + 22, { head: "end", bend: -7 }));
        });
        return { say: say[t], items };
      });
    },
  };

  // ---------- ZeRO: who holds what, and when ----------
  const RANKS = [0, 1, 2, 3], LAYERS = [0, 1, 2];
  // GB per quarter of a layer with 1B parameters: fp16-size weights and gradients, 12 bytes of optimizer state.
  const GB = { w: 0.5, g: 0.5, s: 3 };

  // Each frame says what one rank holds. w: "own" | "all"; new: updated quarters "none" | "own" | "all";
  // g: "none" | "local" (its own whole gradient) | "sum" (a quarter, summed) | "both" (sum plus the stale rest).
  function zero(stage) {
    const frames = [], st = { w: LAYERS.map(() => stage === 3 ? "own" : "all"), g: LAYERS.map(() => "none"), fresh: "none", sent: 0 };
    const move = n => { st.sent += n * 3 * GB.w; };
    const shot = (phase, say, act = []) => {
      const quarters = LAYERS.reduce((t, l) => t + (st.w[l] === "all" ? 4 : 1) + ({ none: 0, local: 4, both: 4, sum: 1 })[st.g[l]], 0);
      frames.push({ phase, say, act, w: st.w.slice(), g: st.g.slice(), fresh: st.fresh, sent: st.sent, mem: quarters * GB.w + 3 * GB.s });
    };
    if (stage === 1) {
      shot("Start", "Every rank has all the weights, but the optimizer state is cut in four: 3 GB per layer instead of 12.");
      shot("Forward", "Forward needs only weights, and they are all here. Nothing is sent.", LAYERS);
      st.g.fill("local"); shot("Backward", "Each rank now has a whole gradient from its own examples (gray), so the four ranks disagree. This is the peak: 21 GB, where plain data parallel needs 48.", LAYERS);
      move(3); st.g.fill("both"); shot("Reduce-scatter the gradients", "Rank r receives the sum of quarter r and of nothing else. That is enough, since r will update only that quarter.");
      st.fresh = "own"; shot("Optimizer step", "Each rank updates its quarter of the weights with its quarter of the state. Three quarters of every copy are now out of date.");
      move(3); st.fresh = "all"; shot("All-gather the weights", "The updated quarters go to everyone. Reduce-scatter plus all-gather is exactly one all-reduce, so ZeRO-1 sends what plain data parallel sends: 9 GB.");
    }
    if (stage === 2) {
      shot("Start", "As in ZeRO-1, every rank has all the weights and a quarter of the optimizer state. The change is what happens to gradients.");
      shot("Forward", "Forward needs only weights, and they are all here. Nothing is sent.", LAYERS);
      st.g[2] = "local"; shot("Backward, layer 3", "Backward starts at the last layer and leaves a whole local gradient (gray) on every rank.", [2]);
      move(1); st.g[2] = "sum"; st.g[1] = "local"; shot("Backward, layer 2", "Layer 3's gradient was reduce-scattered at once: each rank keeps one summed quarter and frees the rest while layer 2 runs.", [1]);
      move(1); st.g[1] = "sum"; st.g[0] = "local"; shot("Backward, layer 1", "One whole gradient at a time, however many layers there are. The peak is 18 GB instead of ZeRO-1's 21.", [0]);
      move(1); st.g[0] = "sum"; shot("Gradients done", "Every rank has a quarter of every summed gradient.");
      st.fresh = "own"; shot("Optimizer step", "Each rank updates its own quarter of the weights.");
      move(3); st.fresh = "all"; shot("All-gather the weights", "Everyone has the new weights again. The traffic is 9 GB, the same as ZeRO-1 and plain data parallel: it was only spread over the backward pass.");
    }
    if (stage === 3) {
      shot("Start", "Weights and optimizer state are both cut in four. A rank holds 10.5 GB and cannot run a single layer on its own.");
      move(1); st.w[0] = "all"; shot("Forward, layer 1", "All-gather layer 1: the four quarters meet on every rank, and the layer can run.", [0]);
      move(1); st.w[0] = "own"; st.w[1] = "all"; shot("Forward, layer 2", "Layer 1's borrowed quarters are freed, and layer 2 is gathered. In practice it is fetched while layer 1 computes, which hides the wait.", [1]);
      move(1); st.w[1] = "own"; st.w[2] = "all"; shot("Forward, layer 3", "The same again. Only one layer is ever whole.", [2]);
      move(1); st.g[2] = "local"; shot("Backward, layer 3", "Backward needs the weights too, so layer 3 is gathered a second time. Each rank computes a whole gradient (gray) from its own examples.", [2]);
      move(2); st.w[2] = "own"; st.g[2] = "sum"; st.w[1] = "all"; st.g[1] = "local"; shot("Backward, layer 2", "Reduce-scatter leaves one summed quarter of layer 3's gradient. Its weights are freed, and layer 2 is gathered.", [1]);
      move(2); st.w[1] = "own"; st.g[1] = "sum"; st.w[0] = "all"; st.g[0] = "local"; shot("Backward, layer 1", "The peak: 15 GB, which is the final 12 plus one layer's borrowed weights and gradient.", [0]);
      move(1); st.w[0] = "own"; st.g[0] = "sum"; shot("Gradients done", "Now everything is in quarters: 12 GB per rank against 48 without sharding.");
      st.fresh = "own"; shot("Optimizer step", "Each rank updates its own quarter, and nobody has to be told. Three passes over the model were sent, two for weights and one for gradients: 13.5 GB against 9.");
    }
    return frames;
  }

  ANIMS.zeroshards = {
    title: "ZeRO on four ranks: what each one holds, and when",
    note: "Three layers of 1 billion parameters each, with 2-byte weights, 2-byte gradients and 12 bytes of optimizer state per parameter. Without sharding a rank needs 48 GB. A color is one quarter of a layer; it is filled once it is summed (gradients) or updated (weights). Activations are left out, and ZeRO shards none of them. An implementation can save one transfer by keeping the last layer's weights for the backward pass.",
    controls: [{ key: "stage", label: "Stage", values: [1, 2, 3], init: 3, fmt: s => s === 3 ? "ZeRO-3 / FSDP" : `ZeRO-${s}` }],
    size: narrow => narrow ? [340, 420] : [680, 250],
    steps({ stage }, narrow) {
      const X = r => narrow ? 6 + (r % 2) * 172 : 6 + r * 171, Y = r => 34 + (narrow ? Math.floor(r / 2) * 170 : 0);
      const q = 10, col = { w: 23, g: 23 + 4 * q + 5, s: 23 + 8 * q + 10 }, h = 30, head = { w: "weights", g: "grads", s: "optim." };
      const cx = (r, k) => X(r) + col[k], cy = (r, l) => Y(r) + 36 + l * 36;
      const frames = zero(stage);
      return frames.map((f, t) => {
        const prev = frames[t - 1], items = [text("phase", narrow ? 170 : 340, 13, f.phase, { cls: "strong", size: 14 })];
        RANKS.forEach(r => {
          items.push(text(`rank${r}`, X(r), Y(r) + 8, `Rank ${r}`, { a: "start", cls: `strong c${r + 1}` }));
          Object.keys(col).forEach(k => items.push(text(`h${r}.${k}`, cx(r, k) + 2 * q, Y(r) + 25, head[k], { size: 11 })));
          LAYERS.forEach(l => {
            items.push(text(`l${r}.${l}`, X(r), cy(r, l) + h / 2, `L${l + 1}`, { a: "start", size: 12, cls: f.act.includes(l) ? "strong" : "" }));
            Object.keys(col).forEach(k => items.push(box(`f${r}.${l}.${k}`, cx(r, k), cy(r, l), 4 * q, h, "ghost", "", { r: 2 })));
            // Quarter i of kind k. The id changes when the value does, so that new values arrive from where they were made.
            const put = (k, i, state, cls, from) => {
              const id = `${k}${r}.${l}.${i}.${state}`;
              items.push(box(id, cx(r, k) + i * q, cy(r, l), q, h, cls, "", { r: 1, from }));
            };
            RANKS.forEach(i => {
              const c = `c${i + 1}`, own = i === r;
              if (own) put("s", i, "s", c);
              if (f.w[l] === "all" || own) {
                const fresh = f.fresh === "all" || (f.fresh === "own" && own), had = prev && (prev.w[l] === "all" || own) && (prev.fresh === f.fresh || own);
                put("w", i, fresh ? "new" : "old", (fresh ? "solid " : "") + c, prev && !own && !had ? `w${i}.${l}.${i}.${fresh ? "new" : "old"}` : undefined);
              }
              const g = f.g[l];
              if (g === "local" || (g === "both" && !own)) put("g", i, "local", "off");
              if ((g === "sum" || g === "both") && own) put("g", i, "sum", "solid " + c, prev && prev.g[l] === "local" ? `g${(r + 1) % 4}.${l}.${i}.local` : undefined);
            });
          });
        });
        // Memory of one rank against the 48 GB it would need without sharding.
        const by = narrow ? 368 : 196, bx = 6, bw = narrow ? 328 : 330;
        const gb = n => `${n} GB`;
        items.push(box("all", bx, by, bw, 18, "ghost", "", { r: 2 }), box("mem", bx, by, bw * f.mem / 48, 18, "solid c1", "", { r: 2 }));
        items.push(text("now", bx, by + 34, `One rank holds ${gb(f.mem)} of 48`, { a: "start", cls: "strong" }));
        items.push(narrow ? text("sent", 334, by + 34, `sent ${gb(f.sent)}`, { a: "end" }) : text("sent", bx + bw + 24, by + 9, `One rank has sent ${gb(f.sent)}`, { a: "start" }));
        return { say: f.say, items };
      });
    },
  };

  // ---------- a pipeline schedule ----------
  const STAGES = 4, WORK = 4;   // each stage needs 4 time units for the whole batch, and as many again backward

  function schedule(m) {
    const d = WORK / m, jobs = [];
    for (let s = 0; s < STAGES; s++) for (let i = 0; i < m; i++) {
      jobs.push({ id: `F${s}.${i}`, s, i, slot: s + i, up: s && `F${s - 1}.${i}` });
      jobs.push({ id: `B${s}.${i}`, s, i, back: true, slot: STAGES - 1 + m + (STAGES - 1 - s) + i, up: s < STAGES - 1 ? `B${s + 1}.${i}` : `F${s}.${i}` });
    }
    return { d, jobs, half: m + STAGES - 1, total: 2 * (m + STAGES - 1) };
  }

  ANIMS.pipesched = {
    title: "A pipeline schedule: smaller pieces fill the idle slots",
    note: "Four GPUs, one stage each, and a batch that costs every GPU 4 time units forward and 4 backward. Transfers take no time here, and a backward is as long as a forward; in reality it is about twice as long. This is GPipe's order, all forwards and then all backwards.",
    controls: [{ key: "m", label: "Micro-batches", values: [1, 2, 4], init: 4 }],
    size: narrow => narrow ? [340, 306] : [680, 290],
    steps({ m }, narrow) {
      const { d, jobs, half, total } = schedule(m), left = narrow ? 45 : 60, u = narrow ? 9 : 19, rowH = 42, h = 34, top = 58;
      const x = units => left + units * u, y = s => top + s * rowH, base = y(3) + h;
      const pieces = m === 1 ? "The whole batch" : `Micro-batch 1 of ${m}`, end = total * d, idle = end - 2 * WORK, pct = Math.round(100 * idle / end);
      const plan = [
        [1, `${pieces} enters GPU 1. The other three have nothing to work on yet.`],
        [2, m === 1 ? "GPU 2 takes over. GPU 1 is finished until the gradients come back, so again only one GPU is busy." : "Micro-batch 1 moves on to GPU 2, and GPU 1 already starts on micro-batch 2."],
        ...(m === 1 ? [[3, "GPU 3's turn, with the same picture: one works, three wait."]] : [[4, m === 4 ? "By now all four GPUs are busy, each on a different micro-batch. That is the state you want." : "Two micro-batches can keep at most two of the four GPUs busy."]]),
        [half, m === 1 ? "GPU 4 ends the forward pass." : "The forward pass drains: the early stages run out of micro-batches and wait."],
        [half + 1, "Now the loss is known, and the backward pass starts at the last stage. The others wait for its gradients."],
        [total, "The gradients travel back up to GPU 1, with the same staircase in reverse."],
        [total, `The dashed gaps are the bubble. Each GPU works ${2 * WORK} units and waits ${idle}: ${pct}% idle. Bubble over work is (stages − 1)/micro-batches = 3/${m}. ` +
          ({ 1: "Try 2 and 4.", 2: "One piece gave 75%, four give 43%.", 4: "One piece gave 75% and took 32 units instead of 14." })[m], true],
      ];
      let before = new Set();
      return plan.map(([slots, say, gaps]) => {
        const items = [text("phase", narrow ? 170 : 340, 13, slots <= half ? "Forward" : "Backward", { cls: "strong", size: 14 })], now = new Set();
        for (let i = 0; i < m && m > 1; i++) items.push(box(`k${i}`, left + i * (narrow ? 22 : 24), 28, 18, 18, `c${i + 1}`, String(i + 1), { size: 11.5 }));
        if (m > 1) items.push(text("key", left + m * (narrow ? 22 : 24) + 4, 37, "micro-batch; filled = backward", { a: "start", size: 12 }));
        for (let s = 0; s < STAGES; s++) {
          items.push(text(`s${s}`, 0, y(s) + h / 2, `GPU ${s + 1}`, { a: "start", cls: "strong", size: narrow ? 12 : 13 }));
          if (gaps) [[0, s], [half - (STAGES - 1 - s), 2 * (STAGES - 1 - s)], [total - s, s]].forEach(([at, n], k) =>
            n && items.push(box(`idle${s}.${k}`, x(at * d), y(s), n * d * u, h, "ghost", n * d * u > 17 ? String(n * d) : "", { r: 2, size: 12 })));
        }
        jobs.filter(j => j.slot < slots).forEach(j => {
          now.add(j.id);
          items.push(box(j.id, x(j.slot * d) + 0.5, y(j.s), d * u - 1, h, (j.back ? "solid " : "") + `c${j.i + 1}`, d * u > 16 ? String(j.i + 1) : "",
            { r: 2, size: 12, from: !before.has(j.id) && before.has(j.up) ? j.up : undefined }));
        });
        before = now;
        items.push(line("axis", x(0), base + 12, x(32), base + 12));
        for (let k = 0; k <= 32; k += 8) items.push(text(`t${k}`, x(k), base + 26, String(k), { size: 11.5 }));
        items.push(line("now", x(slots * d), top - 4, x(slots * d), base + 12, { cls: "c1", dash: true }));
        if (gaps) [[2, 20, 60], [1, 32, 75]].filter(o => o[1] > end).forEach(([k, t, share]) => items.push(line(`o${k}`, x(t), top - 4, x(t), base + 12, { dash: true }),
          text(`ot${k}`, x(t) - 6, y(0) + h / 2, narrow ? `in ${k}:\n${share}%` : `in ${k === 1 ? "one piece" : "2 pieces"}:\n${share}% idle`, { a: "end", size: 12 })));
        const line1 = `Time ${slots * d}`, line2 = gaps || slots === total ? `batch done, ${pct}% idle` : `${jobs.filter(j => j.slot < slots).length} of ${jobs.length} jobs done`;
        items.push(text("sum", narrow ? 170 : 340, base + 50, `${line1}: ${line2}`, { cls: "strong" }));
        return { say, items };
      });
    },
  };

  // The last step at which this cell was written, so a new value gets a new id.
  function stamp(sent, t, g, c) {
    while (t > 0 && !sent[t].some(m => m[1] === g && m[2] === c)) t--;
    return t;
  }
})();
