/* Animations for Lecture 7. See assets/anims.js for how a definition works. */
(function () {
  "use strict";
  const { ANIMS, box, text } = window.CS336.animKit;
  const P = 4, R = [0, 1, 2, 3], sum = a => a.reduce((x, y) => x + y, 0);

  // ---------- the eight collectives ----------
  // A piece is { at: rank, slot, v, to: [ranks], slotTo } and a cell of the drawing is a rank (row) and a slot (column).
  const scalars = R.map(r => ({ at: r, slot: r, v: r })), rows = R.flatMap(r => R.map(s => ({ at: r, slot: s, v: r + s })));
  const root = R.map(s => ({ at: 0, slot: s, v: s }));
  const OPS = {
    broadcast: {
      name: "Broadcast", input: root, to: () => R,
      say: ["Only rank 0 has the tensor [0, 1, 2, 3].", "Broadcast copies it to every rank."],
      end: "Typical use: rank 0 loads a checkpoint and everyone starts from the same weights. Sent directly, all 12 numbers leave through rank 0's link, which is why libraries relay them.",
    },
    scatter: {
      name: "Scatter", input: root, to: p => [p.slot],
      say: ["Only rank 0 has the tensor [0, 1, 2, 3].", "Scatter cuts it into pieces and gives piece <i>r</i> to rank <i>r</i>."],
      end: "Every rank holds a different quarter. By itself scatter is rare in training, but reduce-scatter ends this way.",
    },
    gather: {
      name: "Gather", input: scalars, to: () => [0],
      say: ["Every rank has one piece.", "Gather collects the pieces on rank 0. It undoes a scatter."],
      end: "Only rank 0 has the whole tensor, and it had to receive everything through its own link.",
    },
    reduce: {
      name: "Reduce", input: R.map(r => ({ at: r, slot: 0, v: r })), to: () => [0], reduce: true,
      say: ["Every rank has its own value for the same slot.", "All four values go to rank 0, which adds them up. It could also take the minimum or the maximum."],
      end: "Rank 0 has the sum 0+1+2+3 = 6. The other ranks still have only their own value.",
    },
    "all-gather": {
      name: "All-gather", input: scalars, to: () => R,
      say: ["Every rank has one piece, for example its shard of a weight matrix.", "Every rank sends its piece to every other rank. “All” means that every rank gets the result."],
      end: "Everyone has the full tensor, and all four links carried the same load: 3 numbers out, 3 in.",
    },
    "reduce-scatter": {
      name: "Reduce-scatter", input: rows, to: p => [p.slot], reduce: true,
      say: ["Every rank has a full tensor, for example the gradient from its own part of the batch.", "Slot <i>s</i> of every tensor goes to rank <i>s</i>, so rank 1 receives 1, 2, 3 and 4.", "Each rank adds up what arrived. The sum [6, 10, 14, 18] exists, spread over the four ranks."],
      end: "The gradients are combined and stay sharded: a quarter per rank. Each rank sent 3 of its 4 numbers.",
    },
    "all-reduce": {
      name: "All-reduce", input: rows, to: p => [p.slot], reduce: true, again: true,
      say: ["Every rank has a full tensor, for example the gradient from its own part of the batch.", "First half, a reduce-scatter: slot <i>s</i> of every tensor goes to rank <i>s</i>.", "Each rank adds up one slot. The answer exists, but in four places.", "Second half, an all-gather: every rank sends its sum to the others."],
      end: "Everyone has [6, 10, 14, 18]. Each half sent 3 numbers per rank, so all-reduce costs 6: 1.5 times the tensor, and twice a reduce-scatter.",
    },
    "all-to-all": {
      name: "All-to-all", input: R.flatMap(r => R.map(s => ({ at: r, slot: s, v: 4 * r + s }))), to: p => [p.slot], bySource: true,
      say: ["Every rank has a different piece for every other rank, for example tokens that belong to experts on other GPUs.", "Slot <i>s</i> goes to rank <i>s</i>. Nothing is added."],
      end: "The rows became columns: with equal pieces, an all-to-all is a transpose. Each rank sent and received 3 numbers.",
    },
  };

  ANIMS.collectives = {
    title: "Eight collectives: who sends what to whom",
    note: "Four ranks, the numbers of the lecture's script. Each row is one rank and each color is one slot of the tensor; filled boxes are sums. “Sent” counts numbers leaving a rank when every piece goes straight to its destination; libraries may route it differently.",
    controls: [{ key: "op", label: "Collective", values: Object.keys(OPS), init: "all-reduce", fmt: k => OPS[k].name }],
    size: narrow => narrow ? [340, 308] : [680, 262],
    steps({ op }, narrow) {
      const o = OPS[op], w = narrow ? 33 : 58, g = narrow ? 3 : 6, h = narrow ? 32 : 40, pitch = narrow ? 64 : 54, top = 48;
      const left = narrow ? 24 : 66, right = narrow ? 192 : 366, span = 4 * w + 3 * g;
      const y = r => top + r * pitch, x = (side, s) => (side ? right : left) + s * (w + g);
      const sent = [0, 0, 0, 0], got = [0, 0, 0, 0], steps = [];
      const base = (mode) => {
        const items = [
          text("before", left + span / 2, 20, "Before", { cls: "strong" }), text("after", right + span / 2, 20, "After", { cls: "strong" }),
          ...R.map(r => text(`rank${r}`, narrow ? 3 : 8, y(r) + h / 2, narrow ? `R${r}` : `Rank ${r}`, { a: "start" })),
          ...R.map(r => box(`buf${r}`, right - 3, y(r) - 3, span + 6, h + 6, "ghost", "")),
        ];
        o.input.forEach(p => items.push(box(`in${p.at}.${p.slot}`, x(0, p.slot), y(p.at), w, h, `c${p.slot + 1}`, String(p.v), { o: mode === "start" ? 1 : 0.45 })));
        if (mode !== "start") R.forEach(r => items.push(narrow
          ? text(`n${r}`, right + span / 2, y(r) + h + 13, `sent ${sent[r]}, got ${got[r]}`, { size: 11.5 })
          : text(`n${r}`, right + span + 14, y(r) + h / 2, `sent ${sent[r]}\ngot ${got[r]}`, { a: "start", size: 12 })));
        return items;
      };
      const count = (from, to) => { if (from !== to) { sent[from]++; got[to]++; } };
      steps.push({ say: o.say[0], items: base("start") });

      // Every piece goes to its destination; pieces that will be added wait side by side.
      const landed = o.input.flatMap(p => o.to(p).map(t => ({ ...p, t, col: o.reduce || o.bySource ? p.at : p.slot })));
      landed.forEach(p => count(p.at, p.t));
      const arrive = () => landed.map(p => box(`out${p.t}.${p.col}`, x(1, p.col), y(p.t), w, h, `c${p.slot + 1}`, String(p.v), { from: `in${p.at}.${p.slot}` }));
      steps.push({ say: o.say[1], items: [...base(), ...arrive()] });

      if (o.reduce) {
        const at = [...new Set(landed.map(p => p.t))].map(t => {
          const mine = landed.filter(p => p.t === t), slot = mine[0].slot;
          return { t, slot, v: sum(mine.map(p => p.v)) };
        });
        const totals = at.map(a => box(`sum${a.t}.${a.slot}`, x(1, a.slot), y(a.t), w, h, `solid c${a.slot + 1}`, String(a.v), { from: `out${a.t}.${a.slot}` }));
        steps.push({ say: o.say[2] || o.end, items: [...base(), ...totals] });
        if (o.again) {
          at.forEach(a => R.forEach(r => count(a.t, r)));
          const all = at.flatMap(a => R.map(r => box(`sum${r}.${a.slot}`, x(1, a.slot), y(r), w, h, `solid c${a.slot + 1}`, String(a.v), { from: `sum${a.t}.${a.slot}` })));
          steps.push({ say: o.say[3], items: [...base(), ...all] });
        }
      }
      if (op !== "reduce") {
        const last = steps[steps.length - 1];
        steps.push({ say: o.end, items: last.items.map(i => ({ ...i, from: undefined })) });
      }
      return steps;
    },
  };

  // ---------- three cuts of one MLP ----------
  const B = 128, D = 1024, LAYERS = 4, MiB = 1024 * 1024;
  const size = b => b === 0 ? "0" : b < MiB ? `${b / 1024} KiB` : `${b / MiB} MiB`;
  const SAY = {
    batch: [
      "Cut the batch. Every rank stores all four weight matrices and takes 32 of the 128 rows.",
      "Forward: each rank pushes its own rows through all four layers. Nothing crosses the wire.",
      "Backward: each rank gets a gradient for every weight, but from its own rows only, so the four versions differ.",
      "All-reduce with AVG: each gradient is now the mean over all 128 rows, the same on every rank.",
      "Every rank takes the same optimizer step, so the four copies stay equal. One exchange per step, but it moves 1.5 times the model, and every rank stores the whole model.",
    ],
    width: [
      "Cut every layer. Each rank stores a quarter of the columns of every matrix and sees all 128 rows.",
      "Layer 1: with 256 of the 1,024 columns, a rank can compute 256 of the 1,024 outputs.",
      "The next layer needs all 1,024 as its input, so an all-gather completes them on every rank. Meanwhile nobody can go on.",
      n => `Layer ${n}: multiply by a quarter of the matrix, then all-gather again.`,
      "Layer 4 is the fourth exchange. Each rank stores a quarter of the model, and the price is a stop in every layer while all ranks wait for the all-gather. The backward pass pays again.",
    ],
    depth: [
      "Cut between layers. Each rank stores one whole layer, and the batch enters at rank 0.",
      n => `Rank ${n} runs layer ${n + 1} on all 128 rows. The other three have nothing to do.`,
      n => `Rank ${n - 1} sends the activations to rank ${n}, one message between two ranks, and rank ${n} runs layer ${n + 1}.`,
      "Each rank stores a quarter of the model and sends the least. But only one of the four was ever busy, which is why the batch is cut into microbatches.",
    ],
  };

  ANIMS.threecuts = {
    title: "Three cuts of one MLP: what a rank stores and what it sends",
    note: "The lecture's MLP: 4 layers of 1,024 × 1,024 weights, a batch of 128 rows, fp32, 4 ranks (its pipeline script uses 2). In each rank, the left column is its weights and the right column the data it holds at that moment. Colors show which rank a piece belongs to; white means a full copy. Bytes sent count direct or ring transfers; for width and depth only the forward pass runs, as in the lecture.",
    controls: [{ key: "cut", label: "Cut along", values: ["batch", "width", "depth"], init: "batch", fmt: k => ({ batch: "Batch (data)", width: "Width (tensor)", depth: "Depth (pipeline)" })[k] }],
    size: narrow => narrow ? [340, 496] : [680, 330],
    steps({ cut }, narrow) {
      const cw = narrow ? 158 : 156, gapX = narrow ? 16 : 14, rowH = narrow ? 34 : 42, h = narrow ? 28 : 36, w = narrow ? 60 : 56;
      const X = r => (narrow ? 3 : 7) + (narrow ? r % 2 : r) * (cw + gapX), Y = r => 44 + (narrow ? Math.floor(r / 2) * 210 : 0);
      const wx = r => X(r) + 24, ax = r => X(r) + cw - w - 4, yy = (r, l) => Y(r) + 22 + l * rowH;
      const full = LAYERS * D * D, state = { wire: 0, calls: 0, sent: 0 }, steps = [];

      const frame = (phase, extra, say) => {
        const items = [text("phase", narrow ? 170 : 340, 16, phase, { cls: "strong", size: 14 })];
        R.forEach(r => {
          items.push(text(`rank${r}`, X(r) + 24, Y(r) + 6, `Rank ${r}`, { a: "start", cls: "strong" }));
          if (phase === "Start" && (cut !== "depth" || !r)) items.push(text(`lx${r}`, ax(r) - 8, yy(r, 0) + h / 2, "input", { a: "end", size: 12 }));
          for (let l = 1; l <= LAYERS; l++) {
            const mine = cut !== "depth" || l === r + 1;
            items.push(text(`l${r}.${l}`, X(r), yy(r, l) + h / 2, `W${l}`, { a: "start", size: 12 }));
            if (cut === "batch") items.push(box(`w${r}.${l}`, wx(r), yy(r, l), w, h, "plain", state.updated ? "new" : "", { size: 12 }));
            else items.push(box(`w${r}.${l}g`, wx(r), yy(r, l), w, h, "ghost", ""));
            if (cut === "width") items.push(box(`w${r}.${l}`, wx(r) + r * w / 4, yy(r, l), w / 4, h, `c${r + 1}`, "", { r: 2 }));
            if (cut === "depth" && mine) items.push(box(`w${r}.${l}`, wx(r), yy(r, l), w, h, `c${r + 1}`, ""));
          }
        });
        items.push(...extra);
        const stores = cut === "batch" ? full : full / P, m = n => `${(n / 1e6).toFixed(1)}M`;
        const tally = [`Weights per rank: ${m(stores)} of ${m(full)}`, `Exchanges: ${state.calls}`, `Sent per rank: ${cut === "depth" && state.sent ? "up to " : ""}${size(state.sent)}`], base = narrow ? 460 : 306;
        if (narrow) items.push(text("t0", 170, base, tally[0]), text("t1", 85, base + 20, tally[1]), text("t2", 238, base + 20, tally[2], { cls: "strong" }));
        else items.push(text("t0", 24, base, tally[0], { a: "start" }), text("t1", 370, base, tally[1]), text("t2", 656, base, tally[2], { a: "end", cls: "strong" }));
        steps.push({ say, items });
      };
      // Data on rank r at row l: whole, or one strip of it that came from rank s.
      const ghost = (r, l) => box(`a${r}.${l}g`, ax(r), yy(r, l), w, h, "ghost", "");
      const strip = (id, r, l, s, across, from) => across
        ? box(id, ax(r), yy(r, l) + s * h / 4, w, h / 4, `c${s + 1}`, "", { r: 2, from })
        : box(id, ax(r) + s * w / 4, yy(r, l), w / 4, h, `c${s + 1}`, "", { r: 2, from });
      const S = SAY[cut], act = B * D * 4;

      if (cut === "batch") {
        const x = l => R.flatMap(r => [ghost(r, l), strip(`x${r}`, r, l, r, true)]);
        const ls = [1, 2, 3, 4];
        frame("Start", x(0), S[0]);
        frame("Forward through all four layers", x(4), S[1]);
        frame("Backward: gradients", R.flatMap(r => ls.map(l => box(`g${r}.${l}`, ax(r), yy(r, l), w, h, `c${r + 1}`, "grad", { size: 12, from: `x${r}` }))), S[2]);
        state.calls = 1; state.sent = 2 * (P - 1) / P * full * 4;
        const mixed = from => R.flatMap(r => ls.flatMap(l => R.map(s => strip(`m${r}.${l}.${s}`, r, l, s, false, from && `g${s}.${l}`))));
        frame("All-reduce the gradients (AVG)", mixed(true), S[3]);
        state.updated = true;
        frame("Same step everywhere", [], S[4]);
      }
      if (cut === "width") {
        const whole = l => R.map(r => box(`x${r}`, ax(r), yy(r, l), w, h, "plain", "")), own = (l, prev) => R.flatMap(r => [ghost(r, l), strip(`o${l}.${r}.${r}`, r, l, r, false, prev)]);
        const done = l => R.flatMap(r => R.map(s => strip(`o${l}.${r}.${s}`, r, l, s, false, s === r ? undefined : `o${l}.${s}.${s}`)));
        const gather = () => { state.calls++; state.sent += (P - 1) * act / P; };
        frame("Start", whole(0), S[0]);
        frame("Layer 1: compute a quarter", [...whole(0), ...own(1)], S[1]);
        gather();
        frame("Layer 1: all-gather the activations", done(1), S[2]);
        for (let l = 2; l <= LAYERS; l++) { gather(); frame(`Layer ${l}: compute, then all-gather`, done(l).map(b => ({ ...b, from: `o${l - 1}.${b.id.split(".")[1]}.${b.id.split(".")[2]}` })), l < LAYERS ? S[3](l) : S[4]); }
      }
      if (cut === "depth") {
        const at = (r, l) => [box("x", ax(r), yy(r, l), w, h, l ? `c${l}` : "plain", "")];
        frame("Start", at(0, 0), S[0]);
        frame("Rank 0 computes", at(0, 1), S[1](0));
        for (let r = 1; r < P; r++) {
          state.calls++; state.sent = act;
          frame(`Rank ${r - 1} sends, rank ${r} computes`, at(r, r + 1), S[2](r));
        }
        frame("The whole forward pass", at(P - 1, P), S[3]);
      }
      return steps;
    },
  };
})();
