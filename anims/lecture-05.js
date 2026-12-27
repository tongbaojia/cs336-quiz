/* Animations for Lecture 5. See assets/anims.js for how a definition works. */
(function () {
  "use strict";
  const { ANIMS, box, dot, text, line } = window.CS336.animKit;

  // ---------- one warp scheduler hiding memory latency ----------
  const WORK = 2, WAIT = 6, CYCLES = 16;

  // Every warp repeats: some cycles of work, then a load that makes it wait. The scheduler
  // keeps issuing from one warp until it stalls, then takes the warp that has been ready longest.
  function schedule(n, work, wait, cycles) {
    const warps = Array.from({ length: n }, () => ({ left: work, readyAt: 0, log: [] })), issue = [];
    let now = null;
    for (let t = 0; t < cycles; t++) {
      if (now == null) {
        const ready = warps.map((w, i) => i).filter(i => warps[i].readyAt <= t);
        ready.sort((a, b) => warps[a].readyAt - warps[b].readyAt || a - b);
        now = ready.length ? ready[0] : null;
      }
      warps.forEach((w, i) => w.log.push(i === now ? "work" : w.readyAt > t ? "wait" : "ready"));
      issue.push(now);
      if (now != null && --warps[now].left === 0) {
        Object.assign(warps[now], { left: work, readyAt: t + 1 + wait });
        now = null;
      }
    }
    return { warps, issue };
  }

  ANIMS.warpswitch = {
    title: "One scheduler, more warps: waiting time turns into work",
    note: "A toy: 2 cycles of work per load and 6 cycles of waiting. The 290-cycle global load is the figure on the lecture's memory slide. The H100 limits (64 warps and 65,536 registers per SM, four schedulers) are from the scaling book.",
    size: narrow => narrow ? [340, 330] : [680, 330],
    steps(_, narrow) {
      const cell = narrow ? 16 : 34, gap = narrow ? 1.5 : 3, left = narrow ? 56 : 84, h = 24;
      const x = t => left + t * (cell + gap), rowY = i => 116 + i * (h + 5), right = x(CYCLES) - gap;
      const legend = [["solid c1", "running"], ["off", "waiting for data"], ["ghost", "ready, not issued"]].flatMap(([cls, name], k) => {
        const lx = narrow ? 10 + [0, 74, 194][k] : left + k * 150;
        return [box(`k${k}`, lx, 304, 12, 12, cls, "", { r: 2 }), text(`kt${k}`, lx + 18, 310, name, { a: "start", size: 11 })];
      });
      const color = i => `c${i % 4 + 1}`;
      const frames = [
        [1, 2, "Warp 1 runs two instructions, then needs a value from global memory. The load is on its way, and the warp can do nothing until it arrives."],
        [1, 8, "With no other warp on the scheduler, the next six cycles are lost. The arithmetic units sit idle through all of them."],
        [1, 16, "The pattern repeats: 4 of 16 cycles do work. A faster arithmetic unit could only shorten those 4, never the 12 spent waiting."],
        [4, 4, "Now four warps are resident. When warp 1 stalls, the scheduler issues from warp 2 in the next cycle. Its registers are already on the chip, so the switch is free."],
        [4, 8, "Warps 3 and 4 fill the rest of the gap. Warp 1's data arrives just as warp 4 stalls, so warp 1 can go again."],
        [4, 16, "Each load is as slow as before, and every warp still waits 6 cycles for it. The scheduler is busy in 16 of 16 cycles: four times the throughput."],
        [6, 16, "Two more warps add nothing here. Ready warps queue for a scheduler that is already full, and each one takes registers that a larger tile could have used."],
      ];
      const slides = frames.map(([n, upto, say]) => {
        const { warps, issue } = schedule(n, WORK, WAIT, CYCLES), items = [];
        const busy = issue.slice(0, upto).filter(i => i != null).length;
        items.push(text("cycles", left, 14, "cycle 1", { a: "start", size: 12 }), text("cyclesend", right, 14, `cycle ${CYCLES}`, { a: "end", size: 12 }));
        items.push(text("sched", left - 8, 45, "Issued", { a: "end", size: narrow ? 12 : 13, cls: "strong" }));
        for (let t = 0; t < CYCLES; t++) {
          const i = t < upto ? issue[t] : undefined;
          items.push(i == null ? box(`s${t}`, x(t), 30, cell, 30, i === null ? "off" : "ghost", "", { r: 3 })
            : box(`s${t}`, x(t), 30, cell, 30, "solid " + color(i), narrow ? "" : `W${i + 1}`, { size: 12, r: 3 }));
        }
        items.push(text("rate", left, 80, `${busy} of ${upto} cycles busy: ${Math.round(busy / upto * 100)}%`, { a: "start", size: 14, cls: "strong" }));
        warps.forEach((w, i) => {
          items.push(text(`w${i}`, left - 8, rowY(i) + h / 2, narrow ? `W${i + 1}` : `Warp ${i + 1}`, { a: "end", size: 12 }));
          // Runs of the same state become one bar.
          for (let t = 0; t < upto;) {
            let e = t;
            const state = w.log[t];
            while (e < upto && w.log[e] === state && !(state === "work" && e - t >= WORK)) e++;
            const wide = x(e) - gap - x(t);
            const label = state === "work" ? "" : wide > 60 ? (state === "wait" ? "waiting" : "ready") : "";
            items.push(box(`b${i}.${t}`, x(t), rowY(i), wide, h, state === "work" ? "solid " + color(i) : state === "wait" ? "off" : "ghost", label, { size: 11, r: 3 }));
            t = e;
          }
        });
        return { say, items: items.concat(legend) };
      });

      // The same schedule with real latencies: 16 warps, two rounds.
      const work = 20, wait = 290, n = 16, total = 640, real = schedule(n, work, wait, total), items = [];
      const px = t => left + t / total * (right - left), busy = real.issue.filter(i => i != null).length;
      items.push(text("cycles", left, 14, "cycle 1", { a: "start", size: 12 }), text("cyclesend", right, 14, `cycle ${total}`, { a: "end", size: 12 }));
      items.push(text("sched", left - 8, 45, "Issued", { a: "end", size: narrow ? 12 : 13, cls: "strong" }));
      const runs = (list, draw) => { for (let t = 0; t < total;) { let e = t; while (e < total && list[e] === list[t]) e++; draw(t, e, list[t]); t = e; } };
      runs(real.issue, (t, e, i) => items.push(box(`r${t}`, px(t), 30, px(e) - px(t) - 1, 30, "solid " + color(i), "", { r: 2 })));
      items.push(text("rate", left, 80, `${busy} of ${total} cycles busy: ${Math.round(busy / total * 100)}%`, { a: "start", size: 14, cls: "strong" }));
      real.warps.forEach((w, i) => {
        const y = 100 + i * 12;
        if (i % 5 === 0) items.push(text(`rw${i}`, left - 8, y + 5, narrow ? `W${i + 1}` : `Warp ${i + 1}`, { a: "end", size: 11 }));
        runs(w.log, (t, e, state) => items.push(box(`r${i}.${t}`, px(t), y, px(e) - px(t) - 1, 10, state === "work" ? "solid " + color(i) : state === "wait" ? "off" : "ghost", "", { r: 2 })));
      });
      slides.push({
        say: "At real scale: with 20 cycles of work per 290-cycle load, one scheduler needs 1 + 290/20 ≈ 16 warps to stay busy. That is the H100's limit, 64 warps per SM over four schedulers.",
        items: items.concat(legend),
      });
      return slides;
    },
  };

  // ---------- a systolic array multiplying X by W ----------
  const X = [[1, 2, 0], [3, 1, 2], [2, 0, 1]], W = [[2, 1, 3], [1, 4, 0], [5, 2, 1]], N = 3;
  const direct = X.map(row => W[0].map((_, j) => row.reduce((s, v, i) => s + v * W[i][j], 0)));

  // Tick t (from 0): X[r][i] sits in cell (i, t−r−i), and so does the partial sum of Y[r][t−r−i], which
  // comes from cell (i−1, same column) one tick earlier. Both arrive together because row i starts i ticks late.
  function run() {
    const ticks = [], Y = X.map(r => r.map(() => null));
    let above = {};
    for (let t = 0; t <= 3 * (N - 1); t++) {
      const now = [], next = {};
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        const r = t - i - j;
        if (r < 0 || r >= N) continue;
        const sum = (i ? above[`${i - 1},${j},${r}`] : 0) + X[r][i] * W[i][j];
        next[`${i},${j},${r}`] = sum;
        now.push({ i, j, r, sum });
        if (i === N - 1) Y[r][j] = sum;
      }
      above = next;
      ticks.push(now);
    }
    if (JSON.stringify(Y) !== JSON.stringify(direct)) throw new Error("systolic: the array disagrees with X·W");
    return ticks;
  }

  ANIMS.systolic = {
    title: "A systolic array: read each number once, use it in every column",
    note: "A 3×3 weight-stationary array. TPU arrays are 128×128, or 256×256 from v6e on. In a TPU the weights are shifted in from above and stay for many input rows; here they are already loaded.",
    size: narrow => narrow ? [340, 420] : [680, 400],
    steps(_, narrow) {
      const ticks = run();
      const c = narrow ? 62 : 78, gap = narrow ? 5 : 10, left = narrow ? 134 : 224, top = narrow ? 92 : 36, lag = narrow ? 24 : 38, rad = narrow ? 11 : 13;
      const cx = j => left + j * (c + gap), cy = i => top + i * (c + gap), low = cy(N) - gap;
      const outH = 26, outY = r => low + 18 + r * (outH + 4);
      const say = [
        "We want Y = X·W. The weights already sit in the cells. The rows of X wait on the left, one color per row of X. Each row of the array starts one tick after the one above it.",
        "Tick 1. X's first number (circle) meets the first weight: 1×2 = 2. Next the number moves right to meet a new weight, and the running sum (box) moves down.",
        "Tick 2. In the cell below, 2×1 is added to the 2 coming from above, which gives 4. The late start of row 2 is what makes the two arrive together.",
        "Tick 3. The first partial sum reaches the bottom cell: 4 + 0×5 = 4, the first finished number of Y. No cell has read memory for it or written anything back.",
        "Tick 4. The array is as full as this small product gets, with 7 of 9 cells busy. Every cell only talks to its left, right, upper and lower neighbors.",
        "Tick 5. The rows of Y leave at the bottom, skewed the same way the rows of X came in.",
        "Tick 6. The first row of X has left the array. With a longer X, new rows would fill these cells, and the array would stay full.",
        "Tick 7. The last multiply-add finishes the bottom right corner of Y.",
        "27 multiplies took 18 reads: 9 weights and 9 inputs. Fetching both operands every time would take 54. A 128×128 array uses each input 128 times, and each weight once per input row.",
      ];
      return say.map((s, k) => {
        const t = k - 1, now = ticks[t] || [], items = [];
        const at = (i, j) => now.find(o => o.i === i && o.j === j);
        for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
          items.push(box(`cell${i}${j}`, cx(j), cy(i), c, c, at(i, j) ? "plain" : "off", "", { r: 6 }));
          items.push(text(`w${i}${j}`, cx(j) + c / 2, cy(i) + (narrow ? 14 : 18), `× ${W[i][j]}`, { size: narrow ? 13 : 15, cls: "strong" }));
        }
        // Inputs: waiting on the left, in the array, or gone.
        X.forEach((row, r) => row.forEach((v, i) => {
          const j = t - r - i;
          if (j >= N) return;
          const px = j >= 0 ? cx(j) + (narrow ? 15 : 19) : left - (narrow ? 14 : 24) - (-j - 1) * lag;
          items.push(dot(`x${r}${i}`, px, cy(i) + c * 0.66, rad, `c${r + 1}`, String(v), { size: narrow ? 12 : 14 }));
        }));
        // Partial sums move down their column, then out at the bottom.
        X.forEach((_, r) => W[0].forEach((__, j) => {
          const i = t - r - j;
          if (i < 0) return;
          const done = i >= N, o = done ? null : at(i, j), w = narrow ? 28 : 34, id = `y${r}${j}`;
          if (done) items.push(box(id, cx(j) + c / 2 - w / 2 - 4, outY(r), w + 8, outH, `solid c${r + 1}`, String(direct[r][j]), { size: narrow ? 12 : 14 }));
          else items.push(box(id, cx(j) + c - w - (narrow ? 5 : 7), cy(i) + c * 0.66 - 12, w, 24, `c${r + 1}`, String(o.sum), { size: narrow ? 12 : 14 }));
        }));
        if (t >= N) items.push(text("ylab", left - 12, outY(1) + outH / 2, "Y", { a: "end", size: 15, cls: "strong" }));
        if (t < 2 * N - 2) items.push(text("xlab", narrow ? 14 : 34, top + (narrow ? 14 : 18), "X", { size: 15, cls: "strong" }));
        const mults = ticks.slice(0, Math.max(0, t + 1)).reduce((n, o) => n + o.length, 0);
        const reads = N * N + X.flatMap((row, r) => row.map((_, i) => r + i)).filter(at => at <= t).length;
        const stats = [["busy", "Busy cells", `${now.length} of ${N * N}`], ["mult", "Multiplies", String(mults)], ["read", "Numbers read", String(reads)]];
        stats.forEach(([id, name, value], q) => {
          const px = narrow ? [56, 170, 284][q] : 594, py = narrow ? 22 : top + 26 + q * 78;
          items.push(text(`${id}n`, px, py, name, { size: 12 }), text(`${id}v`, px, py + (narrow ? 22 : 24), value, { size: narrow ? 17 : 20, cls: "strong" }));
        });
        return { say: s, items };
      });
    },
  };
})();
