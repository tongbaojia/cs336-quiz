/* Animations for Lecture 3. See assets/anims.js for how a definition works. */
(function () {
  "use strict";
  const { ANIMS, box, dot, text, line } = window.CS336.animKit;
  const range = n => Array.from({ length: n }, (_, i) => i);

  // ---------- pre-norm and post-norm ----------
  // Variance on the stream after k sublayers, split into [embedding, sublayer 1, ..., sublayer k].
  // Every sublayer writes variance 1; post-norm then rescales the sum of 2 back to 1.
  const preParts = k => Array(k + 1).fill(1);
  const postParts = (k, raw) => {
    let p = [1];
    for (let i = 1; i <= k; i++) { p.push(1); if (i < k || !raw) p = p.map(v => v / 2); }
    return p;
  };
  const share = k => ["1", "1/2", "1/4", "1/8", "1/16"][k];

  ANIMS.prepost = {
    title: "The residual stream: pre-norm keeps a clean path, post-norm rescales it every time",
    note: "Bar height is variance, on the same scale in both rows. The arithmetic assumes that every sublayer writes an output of variance 1 that is unrelated to the stream, roughly what happens at initialization. It follows only the direct path; gradients also flow through the sublayers.",
    size: narrow => narrow ? [340, 412] : [680, 384],
    steps(_, narrow) {
      const u = narrow ? 32 : 30, bw = narrow ? 26 : 46, dx = narrow ? 73 : 138, x0 = narrow ? 24 : 64;
      const cx = k => x0 + k * dx, fs = narrow ? 11 : 12;
      const lanes = [
        { id: "pre", name: narrow ? "Pre-norm: x + F(norm(x))" : "Pre-norm: x + F(norm(x)). The norm sits on the branch.", top: 12, base: narrow ? 194 : 184 },
        { id: "post", name: narrow ? "Post-norm: norm(x + F(x))" : "Post-norm: norm(x + F(x)). The norm sits on the stream.", top: narrow ? 252 : 240, base: narrow ? 374 : 348 },
      ];
      const frame = (n, back, raw) => {
        const items = [];
        lanes.forEach(L => {
          const sy = L.base - u / 2;
          items.push(text(`${L.id}name`, narrow ? 10 : 18, L.top, L.name, { a: "start", cls: "strong", size: narrow ? 13 : 14 }));
          for (let k = 1; k <= 4; k++) {
            const a = cx(k - 1) + bw / 2, b = cx(k) - bw / 2, mid = (a + b) / 2, w = narrow ? 34 : 42, h = 20;
            const on = !back && k === n, fy = L.base - u - (L.id === "pre" ? 58 : 34);
            items.push(line(`${L.id}s${k}`, back ? b - 1 : a + 1, sy, back ? a + 1 : b - 1, sy, { head: "end", wide: true, cls: back ? "c3" : on ? "c1" : "" }));
            if (back) continue;
            if (L.id === "pre") {
              const ny = fy + 28;
              items.push(line(`preup${k}`, mid, sy - 3, mid, ny + h + 1, { head: "end" }));
              items.push(box(`pren${k}`, mid - w / 2, ny, w, h, "plain", "norm", { size: fs }));
              items.push(line(`predn${k}`, mid + w / 2 - 4, fy + h / 2, b - 1, sy - 6, { head: "end", bend: narrow ? -3 : -8 }));
            } else {
              items.push(line(`postup${k}`, a + 2, sy - 3, mid - w / 2 + 3, fy + h / 2 + 4, { head: "end", bend: narrow ? -3 : -7 }));
              items.push(line(`postdn${k}`, mid, fy + h, mid, sy - h / 2 - 1, { head: "end" }));
              items.push(box(`postn${k}`, mid - w / 2, sy - h / 2, w, h, on && !raw ? "c4" : "plain", "norm", { size: fs }));
            }
            items.push(box(`${L.id}f${k}`, mid - w / 2, fy, w, h, on ? "c2" : "plain", "F", { size: fs }));
          }
        });
        return items;
      };
      const stack = (L, k, parts, label) => {
        let y = L.base;
        const out = parts.map((v, i) => {
          y -= v * u;
          return box(`${L.id}b${k}.${i}`, cx(k) - bw / 2, y, bw, v * u, i ? "c2" : "solid c1", "", { r: 1, from: k ? (i < k ? `${L.id}b${k - 1}.${i}` : `${L.id}f${k}`) : undefined });
        });
        return out.concat(text(`${L.id}t${k}`, cx(k), L.base + 14, label, { size: narrow ? 11 : 13 }));
      };
      const forward = (n, raw) => {
        const items = frame(n, false, raw);
        lanes.forEach(L => range(5).forEach(k => { if (k > n) items.push(box(`${L.id}e${k}`, cx(k) - bw / 2, L.base - u, bw, u, "ghost", "", { r: 1 })); }));
        for (let k = 0; k <= n; k++) {
          items.push(...stack(lanes[0], k, preParts(k), k ? `1 of ${k + 1}` : "1"));
          items.push(...stack(lanes[1], k, postParts(k, raw && k === n), raw && k === n ? "1 of 2" : share(k)));
        }
        return items;
      };
      // Backward: bar height is the size of the gradient, 1 at the output; per = sublayers between two columns.
      const backward = per => {
        const items = frame(0, true), H = narrow ? 80 : 74;
        lanes.forEach(L => range(5).forEach(k => {
          const left = (4 - k) * per, g = L.id === "pre" ? 1 : Math.pow(2, -left / 2);
          items.push(box(`${L.id}g${k}`, cx(k) - bw / 2, L.base - H * g, bw, H * g, "solid c3", "", { r: 1 }));
          items.push(text(`${L.id}t${k}`, cx(k), L.base + 14, L.id === "pre" || !left ? "1" : per === 1 ? g.toFixed(2) : `1/${Math.round(1 / g).toLocaleString("en-US")}`, { size: narrow ? 11 : 13 }));
          items.push(text(`${L.id}d${k}`, cx(k), L.base - H - 11, narrow ? `${k * per}` : k ? `after ${k * per}` : "embedding", { size: 11 }));
        }));
        return items;
      };
      return [
        { say: "Both streams start with the token's embedding, at variance 1 (the solid block). F is a sublayer: attention or the feed-forward network. Four of them follow.", items: forward(0) },
        { say: "Sublayer 1 adds its own output, also of variance 1 (the lighter block on top). Both sums now have variance 2, and the embedding is 1 part of 2.", items: forward(1, true) },
        { say: "Post-norm normalizes the sum: everything on the stream, the embedding included, drops to half its variance. Pre-norm leaves the stream alone.", items: forward(1) },
        { say: "Sublayer 2. With pre-norm the stream grows to 3 and the embedding is still there at full size. With post-norm the embedding is halved again, to 1/4.", items: forward(2) },
        { say: "Sublayer 3. The pre-norm stream keeps growing, which is why these models put one last norm before the output layer.", items: forward(3) },
        { say: "After four sublayers, pre-norm still carries an exact copy of the embedding. Post-norm is left with 1/16 of its variance.", items: forward(4) },
        { say: "The gradient returns along the same path and meets the same factors. Pre-norm passes it back at full size. Each post-norm multiplies it by 1/√2 ≈ 0.71, so 0.25 is left after four.", items: backward(1) },
        { say: "A 12-layer model has 24 sublayers. On the direct path, pre-norm still returns the full gradient. Post-norm returns 2⁻¹² = 1/4,096, so early layers hardly hear from the loss when training starts.", items: backward(6) },
      ];
    },
  };

  // ---------- rotary embeddings ----------
  const RAW = { we: 10, know: 40 }, SPEED = [30, 3];
  const rad = a => a * Math.PI / 180;

  ANIMS.ropeturn = {
    title: "RoPE: two words slide along the text, and the angle between them stays",
    note: "Two of a head's coordinate pairs, drawn as arrows of length 1. The starting angles (10° and 40°) and the speeds (30° and 3° per position) are made up so that the numbers are easy to check. The dashed lines show each word before it is turned. The last step uses the real speeds, 10,000<sup>−2<i>k</i>/<i>d</i></sup> radians per position, with <i>d</i> = 16 and two words that start at the same angle.",
    size: narrow => narrow ? [340, 276] : [680, 352],
    steps(_, narrow) {
      const sw = narrow ? 60 : 92, gap = narrow ? 6 : 10, n = 5, left = ((narrow ? 340 : 680) - n * sw - (n - 1) * gap) / 2;
      const r = narrow ? 76 : 116, cxs = narrow ? [84, 256] : [186, 494], cy = narrow ? 188 : 226;
      const frame = (words, placed) => {
        const items = [], at = w => words.indexOf(w), fmt = v => Math.abs(v) < 1e-9 ? "0" : v.toFixed(2);
        words.forEach((w, i) => {
          const cls = w === "we" ? "solid c1" : w === "know" ? "solid c2" : "off";
          items.push(box(`w${w}`, left + i * (sw + gap), 6, sw, 32, cls, w, { size: narrow ? 13 : 15 }));
        });
        if (placed) range(n).forEach(i => items.push(text(`p${i}`, left + i * (sw + gap) + sw / 2, 52, narrow ? `${i}` : `position ${i}`, { size: 12 })));
        cxs.forEach((cx, d) => {
          items.push(dot(`dial${d}`, cx, cy, r, "ghost", ""));
          items.push(text(`name${d}`, cx, cy - r - (narrow ? 18 : 24), narrow ? ["Fast: 30° a step", "Slow: 3° a step"][d] : ["Fast pair: 30° per position", "Slow pair: 3° per position"][d], { cls: "strong", size: narrow ? 13 : 14 }));
          const turn = w => RAW[w] + (placed ? at(w) * SPEED[d] : 0);
          ["we", "know"].forEach((w, i) => {
            const tip = (a, k) => [cx + r * k * Math.cos(rad(a)), cy - r * k * Math.sin(rad(a))];
            if (placed) items.push(line(`${w}raw${d}`, cx, cy, ...tip(RAW[w], 1), { dash: true, cls: `c${i + 1}`, o: 0.55 }));
            items.push(line(`${w}${d}`, cx, cy, ...tip(turn(w), 1), { wide: true, head: "end", cls: `c${i + 1}` }));
            const [tx, ty] = tip(turn(w) + (i ? (narrow ? 24 : 18) : (narrow ? -15 : -16)), narrow ? 0.78 : 0.72);
            items.push(text(`${w}l${d}`, tx, ty, w, { size: narrow ? 12 : 13, cls: `c${i + 1}` }));
          });
          const angle = turn("know") - turn("we");
          items.push(text(`ang${d}`, cx, cy + (narrow ? 26 : 38), `angle ${angle}°`, { cls: "strong", size: narrow ? 13 : 16 }));
          items.push(text(`dp${d}`, cx, cy + (narrow ? 44 : 62), `cos = ${fmt(Math.cos(rad(angle)))}`, { size: narrow ? 12 : 14 }));
        });
        return items;
      };
      // A whole head of 16 dimensions: 8 pairs with speeds 10000^(−2k/16) radians per position, two equal words 100 apart.
      const head = () => {
        const items = [text("head", (narrow ? 340 : 680) / 2, 16, narrow ? "All 8 pairs of a small head, 100 positions apart" : "A head with 16 dimensions has 8 pairs. Two words 100 positions apart:", { cls: "strong", size: narrow ? 12 : 15 })];
        range(8).forEach(k => {
          const R = narrow ? 34 : 52, x = narrow ? 44 + (k % 4) * 84 : 88 + (k % 4) * 168, y = (narrow ? 72 : 98) + Math.floor(k / 4) * (narrow ? 118 : 160);
          const deg = 100 * Math.pow(10, -k / 2) * 180 / Math.PI, end = a => [x + R * Math.cos(rad(a)), y - R * Math.sin(rad(a))];
          items.push(dot(`h${k}`, x, y, R, "ghost", ""), line(`hwe${k}`, x, y, ...end(0), { wide: true, head: "end", cls: "c1" }), line(`hk${k}`, x, y, ...end(deg), { wide: true, head: "end", cls: "c2" }));
          items.push(text(`ht${k}`, x, y + R + 16, deg > 360 ? `${(deg / 360).toFixed(1)} turns` : `${deg.toFixed(deg < 10 ? 1 : 0)}°`, { size: 13 }));
        });
        return items;
      };
      return [
        { say: "Attention compares the vectors of “we” and “know” by their inner product, here the cosine of the angle between them. Without positions, it is 0.87 wherever the words stand.", items: frame(["we", "know"], false) },
        { say: "RoPE turns each vector by its position times the speed of the pair. “we” is at position 0 and stays; “know” is at position 1 and turns by 30° in the fast pair, 3° in the slow one.", items: frame(["we", "know"], true) },
        { say: "Put a word in front, and both move one position. Both arrows turn by the same amount, so the angle between them and the score don't change.", items: frame(["now", "we", "know"], true) },
        { say: "One more word: “we” is at 2 and “know” at 3. The arrows are somewhere else again, but the angles are still 60° and 33°. The score sees the distance, 1, and nothing else.", items: frame(["so", "now", "we", "know"], true) },
        { say: "Now put a word between them. The distance is 2, only “know” turns, and the fast pair's score falls from 0.50 to 0. The slow pair barely reacts: 0.84 to 0.81.", items: frame(["so", "now", "we", "all", "know"], true) },
        { say: "A head mixes speeds. At distance 100 the fast pairs have gone around several times and only the slow ones still show how far it is. At distance 1 it is the other way round. None of this adds a parameter.", items: head() },
      ];
    },
  };

  // ---------- sharing keys and values ----------
  const HEADS = 8, LAYERS = 32, DHEAD = 128, KIB = 1024;
  const perToken = kv => 2 * LAYERS * kv * DHEAD * 2 / KIB; // KiB in fp16: keys and values
  const NAME = { 8: "MHA", 2: "GQA", 1: "MQA" };

  ANIMS.kvshare = {
    title: "Shared keys and values: the same 8 queries, up to 8× less cache to store and read",
    note: "The byte counts are for a small model with 32 layers, 8 query heads of 128 dimensions and fp16 values: 2 · 32 · KV heads · 128 · 2 bytes per token. Real models have more heads: LLaMA-2 70B has 64 query heads and 8 KV heads.",
    controls: [{ key: "kv", label: "KV heads", values: [8, 2, 1], init: 8, fmt: v => `${v} (${NAME[v]})` }],
    size: narrow => narrow ? [340, 366] : [680, 326],
    steps({ kv }, narrow) {
      const rowH = narrow ? 32 : 32, h = 24, top = 30, W = narrow ? 340 : 680;
      const qx = narrow ? 6 : 24, qw = narrow ? 44 : 92, kx = narrow ? 104 : 236, cw = narrow ? 34 : 42, gap = narrow ? 4 : 6;
      const group = HEADS / kv, y = i => top + i * rowH, ky = g => y(g * group + (group - 1) / 2);
      const memory = 4096 * perToken(kv) / KIB, fits = 16 * KIB / memory;
      const many = kv > 1 ? `${kv} KV heads` : "1 KV head";
      const decode = (t, big) => {
        const items = [text("hq", qx + qw / 2, 14, narrow ? "Queries" : "Queries, new token", { size: 12 }),
          text("hk", kx, 14, narrow ? "KV cache, by token" : "KV cache: one key and one value per KV head and token", { size: 12, a: "start" })];
        range(HEADS).forEach(i => items.push(line(`l${i}`, kx - 4, ky(Math.floor(i / group)) + h / 2, qx + qw + 2, y(i) + h / 2, { head: "end", cls: "c1" })));
        range(HEADS).forEach(i => items.push(box(`q${i}`, qx, y(i), qw, h, "c1", narrow ? `Q${i + 1}` : `head ${i + 1}`, { size: 12 })));
        range(kv).forEach(g => range(t).forEach(j => {
          const fresh = j === t - 1 && !big, label = big && j === t - 1 ? "4096" : big && j === t - 2 ? "…" : `${j + 1}`;
          items.push(box(`c${g}.${j}`, kx + j * (cw + gap), ky(g), cw, h, fresh ? "solid c2" : "c2", label, { size: narrow ? 11 : 12, from: fresh && t > 1 ? `c${g}.${t === 6 ? 2 : j - 1}` : undefined }));
        }));
        const sx = narrow ? 6 : 552, sy = narrow ? 306 : 96, a = "start";
        const shown = big ? [`${memory} MiB`, "for 4,096 tokens"] : [`${t * kv} KV pair${t * kv > 1 ? "s" : ""}`, "stored in this layer"];
        const read = big ? [`${memory} MiB`, "read per new token"] : [`${t * kv} KV pair${t * kv > 1 ? "s" : ""}`, "read for this token"];
        [shown, read].forEach((p, i) => {
          const px = narrow ? sx + i * 172 : sx, py = narrow ? sy : sy + i * 74;
          items.push(text(`n${i}`, px, py, p[0], { a, cls: "strong", size: narrow ? 17 : 20 }), text(`m${i}`, px, py + 22, p[1], { a, size: 12 }));
        });
        return items;
      };
      // 16 GiB of memory cut into one tile per conversation of 4,096 tokens.
      const pool = () => {
        const [cols, rows] = narrow ? { 32: [4, 8], 128: [8, 16], 256: [16, 16] }[fits] : { 32: [8, 4], 128: [16, 8], 256: [32, 8] }[fits];
        const x = narrow ? 10 : 24, w = W - 2 * x, ht = narrow ? 286 : 250, g = fits > 32 ? 2 : 3, tw = (w + g) / cols, th = (ht + g) / rows;
        const items = range(fits).map(i => box(`tile${i}`, x + (i % cols) * tw, 40 + Math.floor(i / cols) * th, tw - g, th - g, "c2", fits === 32 ? "512 MiB" : "", { size: 11, r: 2 }));
        items.push(text("pool", W / 2, 16, `16 GiB of cache holds ${fits} conversations of 4,096 tokens`, { cls: "strong", size: narrow ? 12 : 15 }));
        return items;
      };
      const sharing = { 8: "Every query head has its own key and value head.", 2: "Four query heads share each key and value head.", 1: "All eight query heads share one key and value head." }[kv];
      return [
        { say: `${NAME[kv]}, one layer, token 1. ${sharing} The token's keys and values go into the cache: ${kv} KV pair${kv > 1 ? "s" : ""}.`, items: decode(1) },
        { say: `Token 2 has 8 new queries. Each one is compared with every key in its row, so the whole cache is read: ${2 * kv} pairs.`, items: decode(2) },
        { say: `Token 3 adds one column, and all ${3 * kv} pairs are read. What was read for token 2 is read again, because no token can be computed before the last one is known.`, items: decode(3) },
        { say: `By token 6 there are ${6 * kv} pairs. The compute per token hardly grows at this length, while the data to load grows with every token. That makes decoding wait for memory.`, items: decode(6) },
        { say: `At 4,096 tokens, all 32 layers together hold ${memory} MiB with ${many}, and every new token reads all of it.${kv < 8 ? ` MHA would need 512 MiB, ${8 / kv}× as much.` : ""}`, items: decode(6, true) },
        { say: `With 16 GiB set aside for the cache, ${fits} conversations fit at once${kv < 8 ? `, against 32 with MHA` : ". Switch to 2 or 1 KV heads to see the difference"}. A larger batch also spreads the cost of loading the weights.`, items: pool() },
      ];
    },
  };
})();
