/* Animations for Lecture 2. See assets/anims.js for how a definition works. */
(function () {
  "use strict";
  const { ANIMS, box, text, line } = window.CS336.animKit;
  const sum = a => a.reduce((p, q) => p + q, 0);
  const num = v => String(+v.toFixed(2)).replace("-", "−");

  // ---------- einops: split the hidden axis into heads, then compare every pair of positions ----------
  const X = [[1, 0, 2, 1, 0, 1, 1, 2], [2, 1, 0, 1, 1, 0, 2, 0], [0, 1, 1, 0, 2, 1, 0, 1]];
  const part = (s, h) => X[s].slice(h * 4, h * 4 + 4);
  const score = (h, q, k) => sum(part(q, h).map((v, i) => v * part(k, h)[i]));

  ANIMS.einopsheads = {
    title: "Named axes: every step says what it does to the shape",
    note: "Three positions with 8 numbers each, split into 2 heads of 4. Multi-head attention does this with separate projections for the two sides, which are left out here.",
    size: narrow => narrow ? [340, 420] : [680, 300],
    steps(_, narrow) {
      const w = narrow ? 31 : 36, h = 30, g = 3, S = w + g, mid = narrow ? 170 : 340, gap = narrow ? 5 : 9;
      const left = head => narrow ? 34 : 34 + head * 346, top = head => narrow ? 112 + head * 146 : 122;
      const flat = mid - (8 * S - g) / 2 + (narrow ? 14 : 0);
      const pairs = narrow ? 34 + 4 * S + 24 : 4 * S + 24;
      const sx = head => narrow ? pairs : left(head) + pairs;
      // where the cell for position s, column d sits in each arrangement
      const spots = [
        (s, d) => [flat + d * S, 122 + s * (h + g)],
        (s, d) => [flat + (d < 4 ? -gap : gap) + d * S, 122 + s * (h + g)],
        (s, d) => [left(+(d > 3)) + (d % 4) * S, top(+(d > 3)) + s * (h + g)],
      ];
      const x = (at, cls) => X.flatMap((row, s) => row.map((v, d) => {
        const [a, b] = spots[at](s, d);
        return box(`x${s}.${d}`, a, b, w, h, cls(s, d), String(v));
      }));
      const head = d => d < 4 ? "c1" : "c2";
      const rows = (at, name) => at < 2 ? [text("seq", spots[at](1, 0)[0] - 8, spots[at](1, 0)[1] + h / 2, "seq", { a: "end", size: 12 })]
        : [0, 1].flatMap(n => [text(`seq${n}`, left(n) - 6, top(n) + 1.5 * h + g, name, { a: "end", size: 12 })]);
      const code = (op, pattern, shape) => [
        text("op", mid, 16, op, { cls: "strong", size: 14 }), text("pattern", mid, 40, pattern, { cls: "mono", size: narrow ? 11 : 13 }),
        text("shape", mid, 64, shape, { size: 13 }),
      ];
      const heads = () => [0, 1].map(n => text(`head${n}`, left(n) + 2 * S - g / 2, top(n) - 14, `head ${n + 1}, h = 4`, { size: 12, cls: `c${n + 1}` }));
      const cell = (n, q, k, cls, from) => box(`s${n}.${q}${k}`, sx(n) + k * S, top(n) + q * (h + g), w, h, cls, String(score(n, q, k)), { from });
      const grid = (n, pick) => [0, 1, 2].flatMap(q => [0, 1, 2].map(k => cell(n, q, k, pick && q === 0 && k === 1 ? "solid c3" : "c3", pick ? undefined : `x${q}.${n * 4 + 3}`)));
      const label = n => text(`pairs${n}`, sx(n) + 1.5 * S - g / 2, top(n) - 14, "q × k", { size: 12, cls: "c3" });
      const dotp = part(0, 0).map((v, i) => `${v}·${part(1, 0)[i]}`).join(" + "), one = `${dotp} = ${score(0, 0, 1)}`;
      const foot = narrow ? 398 : 262;
      const pattern = "heads q h, heads k h -> heads q k";
      return [
        { say: "x holds 3 positions with 8 hidden values each. PyTorch only knows the axes as 0 and 1, or −2 and −1. einops gives them names.",
          items: [...code("x", "seq hidden", "shape (3, 8)"), ...rows(0), ...x(0, () => "plain"), text("hid", mid, 106, "hidden = 8", { size: 12 })] },
        { say: "The parentheses say that the hidden axis is really two axes packed together. With heads=2, einops works out h = 8 / 2 = 4.",
          items: [...code("rearrange, heads = 2", "seq (heads h) -> seq heads h", "(3, 8) → (3, 2, 4)"), ...rows(1), ...x(1, (s, d) => head(d)),
            ...[0, 1].map(n => text(`head${n}`, flat + (n ? gap : -gap) + n * 4 * S + 2 * S - g / 2, 106, `head ${n + 1}, h = 4`, { size: 12, cls: `c${n + 1}` }))] },
        { say: "Changing the order of the names on the right moves the axes. Now heads comes first, and each head is its own 3 × 4 matrix. No value has changed.",
          items: [...code("rearrange", "seq heads h -> heads seq h", "(3, 2, 4) → (2, 3, 4)"), ...rows(2, "seq"), ...heads(), ...x(2, (s, d) => head(d))] },
        { say: `einsum multiplies matching entries. The name h is missing from the output, so it is summed: positions 1 and 2 of head 1 give ${one}.`,
          items: [...code("einsum", pattern, "one entry: head 1, q = 1, k = 2"), ...rows(2, "seq"), ...heads(), label(0),
            ...x(2, (s, d) => (d < 4 && s < 2 ? "solid " : "") + head(d)), cell(0, 0, 1, "solid c3", "x0.3"),
            text("sum", mid, foot, one, { size: 14 })] },
        { say: "The other names stay, so every head gets a 3 × 3 table with one entry for each pair of positions. No transpose was needed.",
          items: [...code("einsum", pattern, "(2, 3, 4), (2, 3, 4) → (2, 3, 3)"), ...rows(2, "seq"), ...heads(), label(0), label(1),
            ...x(2, (s, d) => head(d)), ...grid(0).map(c => c.id === "s0.01" ? { ...c, from: undefined } : c), ...grid(1)] },
        { say: "The pattern also gives the cost. Multiply the sizes of all its names, then double it for one multiply and one add each: 2 · (2 · 3 · 3 · 4) = 144 FLOPs.",
          items: [...code("einsum", pattern, "heads 2, q 3, k 3, h 4"), ...rows(2, "seq"), ...heads(), label(0), label(1),
            ...x(2, (s, d) => head(d)), ...grid(0).map(c => ({ ...c, from: undefined })), ...grid(1).map(c => ({ ...c, from: undefined })),
            text("sum", mid, foot, `2 × (2 × 3 × 3 × 4) = ${2 * 2 * 3 * 3 * 4} FLOPs`, { size: 14, cls: "strong" })] },
      ];
    },
  };

  // ---------- gradient accumulation: same gradient, a fraction of the activations ----------
  const G = [4, -2, 6, 2, 1, 3, -2, 4];   // gradient of one weight on each of 8 examples

  ANIMS.gradaccum = {
    title: "Gradient accumulation: the same gradient from smaller bites",
    note: "One weight and 8 examples with made-up gradients. The loss is a mean, so each micro-batch loss is divided by the number of micro-batches. Learning rate 0.1, plain SGD.",
    controls: [{ key: "b", label: "Micro-batch", values: [8, 4, 2], init: 2, fmt: v => v === 8 ? "8 (whole batch)" : String(v) }],
    size: narrow => narrow ? [340, 456] : [680, 296],
    steps({ b }, narrow) {
      const cols = narrow ? 4 : 8, w = 74, g = 8, x0 = narrow ? 10 : 16, n = 8 / b, full = sum(G) / 8;
      const at = (i, y, h) => [x0 + (i % cols) * (w + g), y + Math.floor(i / cols) * (h + 6)];
      const yEx = 34, ySlot = narrow ? 152 : 112;
      const Y = narrow ? { piece: 278, grad: 366, w: 366 } : { piece: 208, grad: 208, w: 208 };
      const scene = (say, { k, phase, grad, piece, w1 }) => {
        const items = [text("batch", x0, 18, "one batch: 8 examples", { a: "start", size: 13 })];
        G.forEach((v, i) => {
          const mb = Math.floor(i / b), done = mb < k || mb === k && phase !== "fwd";
          const [a, y] = at(i, yEx, 34);
          items.push(box(`e${i}`, a, y, w, 34, mb === k && phase === "fwd" ? "solid c1" : done ? "off" : "c1", done ? `grad ${num(v)}` : `ex ${i + 1}`, { size: 12 }));
          const [c, d] = at(i, ySlot, 40), on = mb === k && phase === "fwd";
          items.push(box(`f${i}`, c, d, w, 40, "ghost"));
          if (on) items.push(box(`a${i}`, c, d, w, 40, "solid c2", "activations", { size: 11, from: `e${i}` }));
        });
        items.push(text("held", x0, ySlot - 14, `activations in memory: ${phase === "fwd" ? b : 0} examples (peak ${k < 0 ? 0 : b})`, { a: "start", size: 13, cls: "strong" }));
        const pw = narrow ? 320 : 330;
        items.push(box("piece", x0, Y.piece, pw, 56, piece ? "c4" : "ghost", piece ? piece[0] : "gradient of this micro-batch", { size: 13, ...(piece && { sub: piece[1] }) }));
        const gx = narrow ? x0 : 396, gw = narrow ? 150 : 124, wx = narrow ? 180 : 560, ww = narrow ? 150 : 104;
        items.push(box("grad", gx, Y.grad, gw, 56, grad == null ? "plain" : "solid c4", num(grad || 0), { size: 15, sub: ".grad" }));
        items.push(box("w", wx, Y.w, ww, 56, w1 ? "solid c3" : "plain", w1 ? num(1 - 0.1 * full) : "1", { size: 15, sub: "weight w" }));
        if (piece) items.push(narrow ? line("add", gx + gw / 2, Y.piece + 58, gx + gw / 2, Y.grad - 3, { head: "end" }) : line("add", x0 + pw + 4, Y.grad + 28, gx - 5, Y.grad + 28, { head: "end" }));
        if (w1) items.push(line("step", gx + gw + 3, Y.grad + 28, wx - 4, Y.w + 28, { head: "end" }));
        return { say, items };
      };
      const out = [scene(b === 8 ? "The whole batch goes through the model at once. Every example's activations have to be in memory at the same time."
        : `The optimizer should see the mean gradient of all 8 examples, but only ${b} examples' activations fit in memory. So the batch is cut into ${n} micro-batches.`, { k: -1, phase: "start" })];
      let acc = 0;
      for (let k = 0; k < n; k++) {
        const mine = G.slice(k * b, k * b + b), mean = sum(mine) / b, before = acc;
        const who = b === 8 ? "The batch" : `Micro-batch ${k + 1}`;
        out.push(scene(`${who} runs forward. Backward will need its activations, so ${b} examples' worth are held${k ? `. The sum in .grad stays where it is` : ""}.`, { k, phase: "fwd", grad: k ? acc : null }));
        acc += mean / n;
        out.push(scene(n === 1 ? `Backward averages the 8 gradients to ${num(mean)}, writes it to .grad and frees the activations.`
          : `Backward adds ${num(mean)} ÷ ${n} = ${num(mean / n)} to .grad: ${num(before)} + ${num(mean / n)} = ${num(acc)}. The activations are freed.${k ? "" : " The gradients are not zeroed yet."}`,
          { k, phase: "bwd", grad: acc, piece: [`mean of ${b === 8 ? "all 8" : mine.map(num).join(", ")} = ${num(mean)}`, n === 1 ? "one backward pass" : `÷ ${n} micro-batches = ${num(mean / n)}`] }));
      }
      out.push(scene(n === 1 ? `One step: w = 1 − 0.1 · ${num(full)} = ${num(1 - 0.1 * full)}, then .grad is cleared. The peak was 8 examples of activations.`
        : `Now the optimizer steps once: w = 1 − 0.1 · ${num(full)} = ${num(1 - 0.1 * full)}, the same as with the whole batch. Then .grad is cleared. The FLOPs are the same too, but the peak was ${b} examples of activations, not 8.`, { k: n, phase: "step", grad: acc, w1: true }));
      return out;
    },
  };

  // ---------- activation checkpointing: memory over the course of one training step ----------
  // Backward through layer i reads its input h(i−1) and its output h(i), then frees h(i).
  const L = 9;
  function run(keep) {
    const kept = i => keep === "all" || keep === "some" && i % 3 === 0;
    const held = new Set(), ev = [];
    const add = (kind, i) => ev.push({ kind, i, held: [...held], work: kind === "back" ? 2 : 1 });
    for (let i = 1; i <= L; i++) {
      held.add(i);
      if (i > 1 && !kept(i - 1)) held.delete(i - 1);
      add("fwd", i);
    }
    for (let i = L; i >= 1; i--) {
      if (i > 1 && !held.has(i - 1)) {
        let from = i - 1;
        while (from > 0 && !held.has(from)) from--;
        for (let j = from + 1; j < i; j++) {
          held.add(j);
          // with nothing kept there is only room for the layer in hand
          if (keep === "none" && j > 1) held.delete(j - 1);
          add("re", j);
        }
      }
      held.delete(i);
      add("back", i);
    }
    return ev;
  }
  const last = (ev, kind, i, nth = 0) => ev.map((e, t) => e.kind === kind && e.i === i ? t : -1).filter(t => t >= 0)[nth];

  ANIMS.actckpt = {
    title: "Activation checkpointing: less memory for some extra work",
    note: "Nine equal layers; h1 to h9 are their outputs and the input x is always kept. Backward through a layer reads its input and output and costs two forward passes. Gradients, parameters and activations inside a layer are left out.",
    controls: [{ key: "keep", label: "Keep", values: ["all", "some", "none"], init: "some", fmt: v => ({ all: "Every layer", some: "Every 3rd (√9)", none: "Nothing" })[v] }],
    size: narrow => narrow ? [340, 400] : [680, 352],
    steps({ keep }, narrow) {
      const ev = run(keep), peakAt = t => Math.max(0, ...ev.slice(0, t + 1).map((e, k) => Math.max(e.held.length, k && e.kind === "back" ? ev[k - 1].held.length : 0)));
      const rerunAt = t => ev.slice(0, t + 1).filter(e => e.kind === "re").length, workAt = t => sum(ev.slice(0, t + 1).map(e => e.work));
      const end = ev.length - 1, peak = peakAt(end), rerun = rerunAt(end), base = 3 * L;
      const w = narrow ? 28 : 52, S = narrow ? 33 : 66, x0 = narrow ? 7 : 17, y = 68, mid = narrow ? 170 : 340;
      const cx = i => x0 + i * S + w / 2, u = narrow ? 5 : 10, bx = narrow ? 12 : 25, floor = narrow ? 352 : 312, step = narrow ? 13 : 11;
      const CLS = { fwd: "c1", re: "c2", back: "c4" };
      // [last event shown, first layer, last layer of the arrow, title, caption]
      const plan = {
        all: [
          [-1, 0, 0, "Before the step", "Forward computes h1 to h9 in order. Backward goes from layer 9 to layer 1, and each layer needs its own h's again. This run keeps them all."],
          [last(ev, "fwd", 3), 1, 3, "Forward, layers 1 to 3", "Each layer adds one activation to memory, and nothing is freed."],
          [last(ev, "fwd", 9), 4, 9, "Forward, layers 4 to 9", "Memory peaks at the end of the forward pass, with all 9 activations held. It grows with depth: O(L)."],
          [last(ev, "back", 9), 9, 9, "Backward, layer 9", "Backward through layer 9 reads h8 and h9, then frees h9. Both are in memory, so nothing has to be rerun."],
          [last(ev, "back", 7), 8, 7, "Backward, layers 8 and 7", "Memory drains at the same pace, one activation for each layer that is finished."],
          [end, 6, 1, "Backward, layers 6 to 1", `Done: peak ${peak}, ${rerun} layers rerun, ${workAt(end)} units of work. This is the least work possible and the most memory. Now try every 3rd layer.`],
        ],
        some: [
          [-1, 0, 0, "Before the step", "Forward computes h1 to h9, and backward needs them again in reverse order. This run keeps only every third one: h3, h6 and h9."],
          [last(ev, "fwd", 3), 1, 3, "Forward, layers 1 to 3", "h1 and h2 were dropped as soon as the next layer had used them. h3 is a checkpoint and stays."],
          [last(ev, "fwd", 9), 4, 9, "Forward, layers 4 to 9", "The forward pass ends with 3 activations in memory instead of 9."],
          [last(ev, "re", 8), 7, 8, "Rerun layers 7 and 8", `Backward through layer 9 needs h8, which is gone. Layers 7 and 8 run again from checkpoint h6. This is the peak: 3 checkpoints + 2 rerun = ${peakAt(last(ev, "re", 8))}.`],
          [last(ev, "back", 7), 9, 7, "Backward, layers 9 to 7", "Backward goes through the whole segment and frees h9, h8 and h7."],
          [last(ev, "re", 5), 4, 5, "Rerun layers 4 and 5", "The next segment starts from h3. Reruns never go back further than one checkpoint."],
          [last(ev, "back", 4), 6, 4, "Backward, layers 6 to 4", "Another segment is finished, and only h3 is left."],
          [last(ev, "re", 2), 1, 2, "Rerun layers 1 and 2", "The first segment is rerun from the input x."],
          [end, 3, 1, "Backward, layers 3 to 1", `Done: peak ${peak} instead of 9, for ${rerun} rerun layers. That is ${workAt(end)} units of work instead of ${base}, or ${Math.round((workAt(end) / base - 1) * 100)}% more. With √L checkpoints, memory grows as √L.`],
        ],
        none: [
          [-1, 0, 0, "Before the step", "This run keeps only the activations it is using at the moment. The input x is the only place to restart from."],
          [last(ev, "fwd", 9), 1, 9, "Forward, layers 1 to 9", "Each activation is dropped once the next layer has used it, as in inference. Only h9 is left."],
          [last(ev, "re", 8), 1, 8, "Rerun layers 1 to 8", "Backward through layer 9 needs h8. The only way to get it is to run the first 8 layers again."],
          [last(ev, "back", 9), 9, 9, "Backward, layer 9", "One layer is done, and h9 is freed."],
          [last(ev, "re", 7, 1), 1, 7, "Rerun layers 1 to 7", "Layer 8 needs h7, so 7 of the same layers run for a third time."],
          [last(ev, "back", 8), 8, 8, "Backward, layer 8", "Two layers are done after 15 reruns. The remaining ones need 6 + 5 + 4 + 3 + 2 + 1 more."],
          [end, 7, 1, "And so on, down to layer 1", `Done: peak ${peak}, but ${rerun} layers rerun. That is ${workAt(end)} units of work instead of ${base}. Memory is O(1) and the reruns are O(L²).`],
        ],
      }[keep];
      return plan.map(([t, a, b, title, say]) => {
        const held = new Set(t < 0 ? [] : ev[t].held), kind = t < 0 ? null : ev[t].kind, items = [text("phase", mid, 16, title, { cls: "strong", size: 14 })];
        // arrow over the layers that just ran
        if (a) items.push(line("run", kind === "back" ? cx(a) + 8 : cx(a - 1) + 4, 50, kind === "back" ? cx(b - 1) + 4 : cx(b), 50, { cls: CLS[kind], head: "end", wide: true }));
        items.push(box("h0", x0, y, w, 36, "plain", "x"));
        for (let i = 1; i <= L; i++) {
          const redone = keep === "none" ? kind !== "fwd" && i < 9 : i % 3 && keep === "some";
          items.push(box(`h${i}`, x0 + i * S, y, w, 36, held.has(i) ? `solid ${redone ? "c2" : "c1"}` : "ghost", `h${i}`));
        }
        const bw = narrow ? 104 : 206, stat = (id, k, v, l, cls) => items.push(box(id, x0 + k * (bw + (narrow ? 7 : 14)), 126, bw, 48, cls, String(v), { size: 17, sub: l }));
        stat("now", 0, held.size, narrow ? "held now" : "activations held now", "plain");
        stat("peak", 1, peakAt(t), narrow ? "peak" : "peak so far", "c1");
        stat("rerun", 2, rerunAt(t), "layers rerun", "c2");
        // memory after every layer run, against work
        items.push(text("yl", bx, floor - 9 * step - 11, narrow ? "activations held over time" : "activations held, over the course of the step", { a: "start", size: 12 }));
        items.push(line("nine", bx, floor - 9 * step, bx + 63 * u, floor - 9 * step, { dash: true }));
        items.push(text("ninel", bx + 63 * u, floor - 9 * step - 11, "9 = every layer", { a: "end", size: 11 }));
        items.push(line("floor", bx, floor + 1, bx + 63 * u, floor + 1));
        let pos = 0;
        ev.slice(0, t + 1).forEach((e, k) => {
          // a backward bar shows what is held while the layer runs, so h(i) still counts
          const n = e.held.length + (e.kind === "back" ? 1 : 0), wide = e.work * u;
          items.push(box(`m${k}`, bx + pos * u, floor - n * step, wide - 1, n * step, CLS[e.kind], null, { r: 1 }));
          pos += e.work;
        });
        const ly = floor + 16;
        items.push(text("lf", bx, ly, "forward", { a: "start", size: 12, cls: "c1" }), text("lr", bx + 58, ly, "rerun", { a: "start", size: 12, cls: "c2" }), text("lb", bx + 104, ly, "backward", { a: "start", size: 12, cls: "c4" }));
        items.push(text("work", bx + 63 * u, narrow ? ly + 20 : ly, `work: ${workAt(t)} of ${workAt(end)} layer passes`, { a: "end", size: 12 }));
        return { say, items };
      });
    },
  };
})();
