/* Animations for Lecture 6. See assets/anims.js for how a definition works. */
(function () {
  "use strict";
  const { ANIMS, box, text, line, cells } = window.CS336.animKit;
  const num = v => String(v).replace("-", "−").replace(/\B(?=(\d{3})+$)/g, ",");

  // ---------- shared-memory banks ----------
  const BANKS = 8, PICK = 2;

  ANIMS.bankconflict = {
    title: "Bank conflicts: the same column read takes 8 cycles or 1",
    note: "A small version: 8 threads, 8 banks and an 8×8 matrix of 4-byte values. Real shared memory has 32 banks, and a warp has 32 threads. Each cell shows its row and column in the matrix.",
    size: narrow => narrow ? [340, 444] : [680, 324],
    steps(_, narrow) {
      const w = narrow ? 36 : 42, h = narrow ? 27 : 31, gap = 3, left = narrow ? 15 : 10, top = narrow ? 48 : 50;
      const plain = (r, c) => c, swizzled = (r, c) => c ^ r;
      const row = Array.from({ length: BANKS }, (_, i) => [PICK, i]), col = row.map(([a, b]) => [b, a]);
      // A bank serves one address per cycle: requests to the same bank queue up.
      const serve = (want, bank) => {
        const next = {};
        return want.map(([r, c]) => (next[bank(r, c)] = (next[bank(r, c)] || 0) + 1));
      };
      const cost = (want, bank) => Math.max(...serve(want, bank));
      const px = narrow ? 15 : 400, bars = [
        ["row", "Read a row", row, plain], ["col", "Read a column", col, plain],
        ["scol", "Column, swizzled", col, swizzled], ["srow", "Row, swizzled", row, swizzled],
      ];
      const barY = k => narrow ? 330 + k * 32 : 62 + k * 66;

      // want: the cells the threads ask for; upto: cycles so far; done: how many finished reads the panel shows.
      const slide = (say, bank, want, upto, done, live) => {
        const items = [text("head", left, 14, "Shared memory", { a: "start", cls: "strong" })];
        for (let b = 0; b < BANKS; b++) items.push(text(`bank${b}`, left + b * (w + gap) + w / 2, 36, narrow ? `B${b}` : `bank ${b}`, { size: 11 }));
        const turn = want ? serve(want, bank) : [];
        for (let r = 0; r < BANKS; r++) for (let c = 0; c < BANKS; c++) {
          const k = want ? want.findIndex(([a, b]) => a === r && b === c) : -1;
          const cls = k >= 0 ? (turn[k] <= upto ? "solid c1" : "c2") : c === PICK && !want ? "c1" : "plain";
          items.push(box(`m${r}.${c}`, left + bank(r, c) * (w + gap), top + r * (h + gap), w, h, cls, `${r},${c}`, { size: 12, r: 4 }));
        }
        items.push(text("ph", px, narrow ? 304 : 36, "Cycles for 8 threads", { a: "start", cls: "strong" }));
        bars.forEach(([id, name, wanted, b], k) => {
          const n = k < done ? cost(wanted, b) : live === k ? upto : 0;
          if (k > done || k === done && live !== k) return;
          const y = barY(k), bx = narrow ? 140 : px, by = narrow ? y - 9 : y + 12, cw = narrow ? 17 : 24;
          items.push(text(`n.${id}`, px, y, name, { a: "start", size: narrow ? 12 : 13 }));
          for (let i = 0; i < n; i++) items.push(box(`c.${id}${i}`, bx + i * (cw + 3), by, cw, 18, "solid c1", "", { r: 3 }));
          items.push(text(`v.${id}`, bx + n * (cw + 3) + 5, by + 9, String(n), { a: "start", cls: "strong" }));
        });
        return { say, items };
      };
      const total = b => cost(row, b) + cost(col, b);
      return [
        slide("Eight rows of a matrix lie in shared memory. A row is as wide as the 8 banks together, so every row starts again at bank 0, and a whole column ends up in one bank: column 2 is all in bank 2.", plain, null, 0, 0),
        slide("Eight threads read row 2, one value each. Every value is in a different bank, and each bank can serve one address per cycle. All eight threads have their value after 1 cycle.", plain, row, 1, 0, 0),
        slide("Now the threads read column 2. All eight want bank 2, which serves one of them. The other seven wait, and seven banks have nothing to do.", plain, col, 1, 1, 1),
        slide("The bank works through the queue one address at a time. The same amount of data now takes 8 cycles.", plain, col, 8, 1, 1),
        slide("Swizzling changes where values are stored: element (r, c) goes to bank r XOR c. Row 0 stays, row 1 swaps neighbors, and so on. Column 2 is now spread over all the banks.", swizzled, null, 0, 2),
        slide("The column read finds each value in its own bank and takes 1 cycle.", swizzled, col, 1, 2, 2),
        slide(`Row reads still hit eight different banks, so nothing was lost. One row plus one column costs ${total(swizzled)} cycles, down from ${total(plain)}. With the real 32 banks it is 2 against 33.`, swizzled, row, 1, 3, 3),
      ];
    },
  };

  // ---------- tiled matmul with a fused ReLU ----------
  const N = 8;
  const gen = (a, b, c) => Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => (a * i * i + b * j * j + c * i * j + i + 2 * j) % 7 - 3));
  const A = gen(3, 5, 1), B = gen(2, 3, 4);
  const range = n => Array.from({ length: n }, (_, i) => i);

  ANIMS.tilematmul = {
    title: "Tiled matmul + ReLU: bigger tiles, fewer trips to HBM",
    note: "An 8×8 product, C = max(A·B, 0), with square tiles. The lecture's kernel uses BLOCK_M = BLOCK_N = 64 and BLOCK_K = 32 and works the same way: one thread block per output tile, a loop over the inner dimension, one store.",
    controls: [{ key: "T", label: "Tile side", values: [2, 4], init: 4, fmt: v => `${v}×${v}` }],
    size: narrow => narrow ? [340, 390] : [680, 438],
    steps({ T }, narrow) {
      const s = narrow ? 11 : 16, g = narrow ? 1 : 2, side = N * (s + g) - g, top = 34;
      const mx = narrow ? [7, 122, 237] : [44, 272, 500];                              // A, B, C in HBM
      const bi = 0, P = N / T, bj = P - 1;                                   // the output tile we follow
      const cell = narrow ? (T === 4 ? 23 : 34) : (T === 4 ? 30 : 42), cg = 2, tw = T * (cell + cg) - cg;
      const smTop = top + side + (narrow ? 44 : 34), smH = narrow ? 156 : 172, ty = smTop + 32 + ((narrow ? 98 : 126) - tw) / 2;
      const cx = narrow ? [57, 170, 283] : [116, 340, 564], tx = cx.map(x => x - tw / 2);
      const count = smTop + smH + 24, perTile = 2 * T * N, all = perTile * P * P;

      const hbm = (at, loaded, stored) => ["A", "B", "C"].flatMap((name, k) => {
        const out = [text(`h${name}`, mx[k] + side / 2, 18, narrow ? name : `${name} (${N}×${N})`, { cls: "strong" })];
        for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
          const R = Math.floor(r / T), K = Math.floor(c / T);
          let cls = "plain";
          if (stored === "all" && k < 2) cls = k ? "c2" : "c1";
          else if (k === 0 && R === bi) cls = K === at ? "solid c1" : K < loaded ? "c1" : "plain";
          else if (k === 1 && K === bj) cls = R === at ? "solid c2" : R < loaded ? "c2" : "plain";
          else if (k === 2) cls = stored === "all" || stored && R === bi && K === bj ? "solid c3" : R === bi && K === bj ? "c3" : "plain";
          out.push(box(`${name}.${r}.${c}`, mx[k] + c * (s + g), top + r * (s + g), s, s, cls, "", { r: 2 }));
        }
        return out;
      });
      const tile = (id, k, cls, value, from) => range(T).flatMap(r => range(T).map(c => box(`${id}.${r}.${c}`, tx[k] + c * (cell + cg), ty + r * (cell + cg), cell, cell,
        typeof cls === "function" ? cls(r, c) : cls, num(value(r, c)), { size: narrow && T === 4 ? 11 : 13, r: 3, from: from && from(r, c) })));
      const acc = upto => range(T).map(r => range(T).map(c => range(upto * T).reduce((a, k) => a + A[bi * T + r][k] * B[k][bj * T + c], 0)));
      const chip = () => [box("sm", narrow ? 2 : 24, smTop, narrow ? 336 : 632, smH, "ghost", "", { r: 8 }),
        text("smt", narrow ? 12 : 36, smTop + 14, "On the chip, in one SM", { a: "start", size: 12 })];
      const labels = () => [text("op1", (cx[0] + cx[1]) / 2, ty + tw / 2, "·", { cls: "strong", size: 20 }), text("op2", (cx[1] + cx[2]) / 2, ty + tw / 2, "→", { cls: "strong", size: 16 })]
        .filter(() => !narrow || T === 2);
      const reads = (n, extra) => [text("reads", narrow ? 170 : 340, count, `Read from HBM for this tile: ${n} values`, { cls: "strong", size: 14 }),
        text("extra", narrow ? 170 : 340, count + 20, extra || "", { size: 12 })];
      const held = `held on the chip: 3 tiles of ${T * T} = ${3 * T * T} values`;

      const loads = p => [...tile(`a${p}`, 0, "c1", (r, c) => A[bi * T + r][p * T + c], (r, c) => `A.${bi * T + r}.${p * T + c}`),
        ...tile(`b${p}`, 1, "c2", (r, c) => B[p * T + r][bj * T + c], (r, c) => `B.${p * T + r}.${bj * T + c}`)];
      const slides = [], per = 2 * T * T;
      slides.push({
        say: `A, B and C live in HBM. We follow the thread block that owns one ${T}×${T} tile of C. It starts with an accumulator of zeros on the chip.`,
        items: [...hbm(-1, 0), ...chip(), ...tile("acc", 2, "c3", () => 0), ...reads(0, "")],
      });
      range(P).forEach(p => {
        const before = acc(p), after = acc(p + 1), split = P === 2 || p === 0;
        if (split) slides.push({
          say: p === 0 ? `It copies one tile of A and one tile of B onto the chip: ${per} values. Each value of the A tile will be used ${T} times, once per column of the output tile.`
            : `Next tiles along the inner dimension: further right in A, further down in B. They replace the previous pair, so the chip never holds more than 3 tiles.`,
          items: [...hbm(p, p), ...chip(), ...loads(p), ...labels(), ...tile("acc", 2, "c3", (r, c) => before[r][c]), ...reads(per * (p + 1), held)],
        });
        slides.push({
          say: p === 0 ? `It multiplies the two tiles and adds the result to the accumulator. That is ${T ** 3} multiply-adds without another trip to HBM.`
            : split ? `Another ${T ** 3} multiply-adds go into the same accumulator. The partial sums were never written to HBM.`
              : `Tile pair ${p + 1} of ${P}: load, multiply, add to the accumulator. The previous pair is overwritten, and the partial sums stay on the chip.`,
          items: [...hbm(p, p), ...chip(), ...(split ? loads(p).map(x => ({ ...x, from: undefined })) : loads(p)), ...labels(), ...tile("acc", 2, "solid c3", (r, c) => after[r][c]), ...reads(per * (p + 1), held)],
        });
      });
      const end = acc(P), neg = end.flat().filter(v => v < 0).length;
      slides.push({
        say: `ReLU is applied while the tile is still on the chip: ${neg} negative sums become 0. As a separate kernel, it would have to read and write all of C again.`,
        items: [...hbm(-1, P), ...chip(), ...tile("acc", 2, (r, c) => end[r][c] < 0 ? "off" : "solid c3", (r, c) => Math.max(0, end[r][c])), ...reads(perTile, "")],
      });
      const bars = [["one value at a time", 2 * N ** 3, false], ["2×2 tiles", N ** 3, T === 2], ["4×4 tiles", N ** 3 / 2, T === 4], ["each input once", 2 * N * N, false]];
      const bx = narrow ? 134 : 200, bw = narrow ? 150 : 380, y0 = smTop + (narrow ? 34 : 36);
      slides.push({
        say: `The finished tile is stored once, and the other ${P * P - 1} blocks do the same. The whole product reads 2N³/T = ${num(all)} values, ${T} times fewer than with no reuse. The price is ${3 * T * T} values of on-chip space.`,
        items: [...hbm(-1, P, "all"), text("bt", narrow ? 12 : 44, smTop + 8, "Values read from HBM for the whole product", { a: "start", cls: "strong" }),
          ...bars.flatMap(([name, v, on], i) => [
            text(`bl${i}`, bx - 8, y0 + i * 34 + 11, name, { a: "end", size: 12, cls: on ? "strong" : "" }),
            box(`bb${i}`, bx, y0 + i * 34, v / 1024 * bw, 22, on ? "solid c1" : "off", "", { r: 3 }),
            text(`bv${i}`, bx + v / 1024 * bw + 7, y0 + i * 34 + 11, num(v), { a: "start", size: 12, cls: on ? "strong" : "" }),
          ])],
      });
      return slides;
    },
  };

  // ---------- FlashAttention for one query ----------
  const Q = [1, 2], KEYS = [[1, 0], [0, 1], [2, 1], [1, 0], [1, 1], [2, 0]], VALS = [[4, 0], [2, 2], [0, 6], [6, 1], [1, 3], [5, 5]], W = 2;
  const S = KEYS.map(k => k[0] * Q[0] + k[1] * Q[1]);
  const f2 = v => v.toFixed(2), sum = l => l.reduce((a, b) => a + b, 0), vec = v => `(${v.map(f2).join(", ")})`;

  ANIMS.flashstream = {
    title: "FlashAttention for one query: score a tile, fold it in, throw it away",
    note: "One query and six keys in tiles of two, with small integers. The division by √d is left out to keep the scores whole. A real kernel does the same for a tile of queries at once, so m and ℓ are vectors and O is a matrix.",
    size: narrow => narrow ? [340, 500] : [680, 380],
    steps(_, narrow) {
      const cw = narrow ? 44 : 76, h = 26, left = narrow ? 32 : 104, gap = narrow ? 3 : 4, tg = narrow ? 10 : 24;
      const kx = i => left + i * (cw + gap) + Math.floor(i / W) * tg, right = kx(5) + cw, mid = (left + right) / 2;
      const chipY = narrow ? 118 : 116, chipH = narrow ? 326 : 214;
      const state = [];
      let m = -Infinity, l = 0, O = [0, 0];
      for (let j = 0; j < S.length; j += W) {
        const s = S.slice(j, j + W), M = Math.max(m, ...s), f = l ? Math.exp(m - M) : 1, e = s.map(x => Math.exp(x - M));
        const L = f * l + sum(e), OO = O.map((o, d) => f * o + sum(e.map((p, i) => p * VALS[j + i][d])));
        state.push({ s, e, f, m: M, l: L, O: OO, old: { m, l, O } });
        [m, l, O] = [M, L, OO];
      }
      const out = O.map(o => o / l), P = S.map(x => Math.exp(x - m) / sum(S.map(y => Math.exp(y - m))));
      const full = [0, 1].map(d => sum(P.map((p, i) => p * VALS[i][d])));
      if (out.some((v, d) => Math.abs(v - full[d]) > 1e-12)) throw new Error("the two results differ");

      const hbm = (at, done) => [
        text("hb", narrow ? 2 : 10, 12, "In HBM", { a: "start", cls: "strong" }), text("kl", left - 8, 26 + h / 2 + 4, narrow ? "K" : "keys K", { a: "end", size: 12 }), text("vl", left - 8, 60 + h / 2 + 4, narrow ? "V" : "values V", { a: "end", size: 12 }),
        ...KEYS.flatMap((k, i) => {
          const t = Math.floor(i / W), on = t === at, seen = t < done;
          return [box(`k${i}`, kx(i), 30, cw, h, on ? "solid c1" : seen ? "c1" : "plain", k.join(", "), { size: 12 }), box(`v${i}`, kx(i), 64, cw, h, on ? "solid c2" : seen ? "c2" : "plain", VALS[i].join(", "), { size: 12 })];
        }),
      ];
      const chip = () => [box("chip", narrow ? 2 : 10, chipY, narrow ? 336 : 660, chipH, "ghost", "", { r: 8 }),
        text("ct", narrow ? 12 : 22, chipY + 16, "On the chip", { a: "start", cls: "strong" }), box("q", narrow ? 232 : 554, chipY + 8, narrow ? 96 : 104, 24, "c1", `query (${Q.join(", ")})`, { size: 12 })];
      const sx = i => (narrow ? 150 : 232) + i * (narrow ? 82 : 116), sw = narrow ? 76 : 110, sy = chipY + 44;
      const tile = (j, raw) => {
        const { s, e, m: M } = state[j];
        const rows = [text("sl", sx(0) - 10, sy + 13, "scores q·k", { a: "end", size: 12 }),
          ...s.map((v, i) => box(`s${j}.${i}`, sx(i), sy, sw, h, "c4", String(v), { from: raw ? `k${j * W + i}` : undefined }))];
        if (!raw) rows.push(text("el", sx(0) - 10, sy + 45, `e^(score − ${M})`, { a: "end", size: 12 }), ...e.map((v, i) => box(`e${j}.${i}`, sx(i), sy + 32, sw, h, "solid c4", f2(v), { from: `s${j}.${i}` })));
        return rows;
      };
      const ry = chipY + (narrow ? 148 : 124);
      const keep = (st, hot) => [["m", "largest score m", Number.isFinite(st.m) ? String(st.m) : "−∞"], ["l", "running sum ℓ", f2(st.l)], ["o", "running output O", vec(st.O)]].flatMap(([id, name, v], i) => {
        const x = narrow ? 150 : [22, 222, 422][i], y = narrow ? ry + i * 32 : ry + 16, w = narrow ? 158 : [190, 190, 236][i];
        return [text(`t${id}`, narrow ? 140 : x + w / 2, narrow ? y + 13 : ry + 2, name, { a: narrow ? "end" : "middle", size: 12 }), box(id, x, y, w, h, hot ? "solid c3" : "c3", v)];
      });
      const math = lines => lines.map((t, i) => text(`f${i}`, narrow ? 170 : 340, narrow ? ry + 112 + i * 21 : ry + 60 + i * 18, t, { size: narrow ? 11 : 12 }));
      const count = (n, t) => text("cnt", narrow ? 170 : 340, narrow ? 474 : 350, t || `scores computed: ${n} of 6, scores stored in HBM: 0`, { cls: "strong", size: narrow ? 12 : 14 });

      const slides = [{
        say: "One query must attend to six keys. Standard attention would store all six scores before normalizing. Here the chip keeps three running values instead: m, ℓ and O.",
        items: [...hbm(-1, 0), ...chip(), ...keep(state[0].old), count(0)],
      }];
      const load = ["Load the first two keys and values and compute two scores. They exist only on the chip.", "The next two keys replace the first two. One of the new scores is larger than any score so far.", "The last tile. Its scores are both below the running maximum."];
      const fold = [
        `Find the maximum, exponentiate relative to it, and add up: ℓ sums the weights, O sums weight × value. The two scores are no longer needed.`,
        `The maximum rises from 2 to 4, so everything added before was measured against the wrong maximum. Multiplying the old ℓ and O by e^(2−4) = 0.135 corrects them exactly, and then the new tile is added.`,
        `The maximum stays at 4, so the correction factor is e^0 = 1 and the new terms are simply added.`,
      ];
      state.forEach((st, j) => {
        const { f, e, old } = st, first = j === 0, vs = VALS.slice(j * W, j * W + W);
        slides.push({ say: load[j], items: [...hbm(j, j), ...chip(), ...tile(j, true), ...keep(old), count((j + 1) * W)] });
        slides.push({
          say: fold[j],
          items: [...hbm(j, j), ...chip(), ...tile(j, false), ...keep(st, true), count((j + 1) * W),
            ...math([`ℓ = ${first ? "" : `${f === 1 ? 1 : f.toFixed(3)} × ${f2(old.l)} + `}${e.map(f2).join(" + ")} = ${f2(st.l)}`,
              ...(narrow && !first ? [`O = ${f === 1 ? 1 : f.toFixed(3)} × ${vec(old.O)}`, `+ ${e.map((p, i) => `${f2(p)} × (${vs[i].join(", ")})`).join(" + ")}`]
                : [`O = ${first ? "" : `${f === 1 ? 1 : f.toFixed(3)} × ${vec(old.O)} + `}${e.map((p, i) => `${f2(p)} × (${vs[i].join(", ")})`).join(" + ")}`])])],
        });
      });
      slides.push({
        say: "After the last tile, one division by ℓ normalizes everything at once. This is the only value written back to HBM.",
        items: [...hbm(-1, 3), ...chip(), ...keep({ m, l, O }), box("res", narrow ? 60 : 210, sy + 8, narrow ? 220 : 260, 34, "solid c3", `O / ℓ = ${vec(out)}`, { from: "o", size: 14 }), count(6)],
      });
      const py = chipY + 50;
      slides.push({
        say: "The check: the full softmax over all six stored scores gives the same output. Nothing was approximated. For N queries and N keys, the N×N matrix never reaches HBM.",
        items: [...hbm(-1, 3), text("ck", narrow ? 2 : 10, chipY + 16, "Full softmax, all six scores stored", { a: "start", cls: "strong" }),
          text("s6", left - 8, py + 13, narrow ? "S" : "scores", { a: "end", size: 12 }), text("p6", left - 8, py + 47, narrow ? "P" : "softmax", { a: "end", size: 12 }),
          ...S.map((v, i) => box(`fs${i}`, kx(i), py, cw, h, "c4", String(v), { from: `k${i}`, size: 12 })), ...P.map((p, i) => box(`fp${i}`, kx(i), py + 34, cw, h, "solid c4", f2(p), { size: 12 })),
          text("fo", mid, py + 88, `softmax × V = ${vec(full)}`, { size: 14, cls: "strong" }),
          box("res", narrow ? 60 : mid - 130, py + 112, narrow ? 220 : 260, 34, "solid c3", `tile by tile: ${vec(out)}`, { size: 14 })],
      });
      return slides;
    },
  };
})();
