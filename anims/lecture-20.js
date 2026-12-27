/* Animations for the extra lecture on policy gradients. See assets/anims.js for how a definition works. */
(function () {
  "use strict";
  const { ANIMS, box, text, line } = window.CS336.animKit;

  const R = [6, 5, 4], NAMES = ["A", "B", "C"], RATE = 0.2, DRAWS = [2, 1, 2];
  const softmax = z => { const e = z.map(Math.exp), s = e.reduce((a, b) => a + b, 0); return e.map(x => x / s); };
  const value = p => p.reduce((s, x, i) => s + x * R[i], 0);
  function update(z, a, base) {
    const p = softmax(z), d = R[a] - (base ? value(p) : 0);
    return { z: z.map((x, i) => x + RATE * d * ((i === a ? 1 : 0) - p[i])), d, b: value(p) };
  }
  // Every sequence of draws, with its probability and the final probability of A.
  function runs(base) {
    let all = [{ z: [0, 0, 0], w: 1 }];
    DRAWS.forEach(() => { all = all.flatMap(({ z, w }) => softmax(z).map((p, a) => ({ z: update(z, a, base).z, w: w * p }))); });
    const v = all.map(r => ({ x: softmax(r.z)[0], w: r.w })), mean = v.reduce((s, r) => s + r.w * r.x, 0);
    const bins = Array(10).fill(0);
    v.forEach(r => { bins[Math.floor(r.x * 10)] += r.w; });
    return { n: v.length, mean, sd: Math.sqrt(v.reduce((s, r) => s + r.w * (r.x - mean) ** 2, 0)), bins, worse: v.reduce((s, r) => s + (r.x < 1 / 3 - 1e-9 ? r.w : 0), 0) };
  }

  ANIMS.pgbaseline = {
    title: "Policy gradient on three actions: a baseline turns luck into comparison",
    note: "One state and a softmax over three actions with fixed rewards 6, 5 and 4, updated after each sample with learning rate 0.2. The baseline is the expected reward of the current policy, V(s). In the histograms each run counts with its probability under its own policy.",
    size: narrow => (narrow ? [340, 500] : [680, 290]),
    steps(_, narrow) {
      const ph = narrow ? 250 : 290, pw = narrow ? 340 : 330, ox = i => (narrow ? 0 : i * 350), oy = i => (narrow ? i * ph : 0);
      const floor = narrow ? 192 : 222, tall = narrow ? 270 : 320, bw = 62, col = a => 40 + a * 94;
      const res = [runs(false), runs(true)], pc = v => `${Math.round(v * 100)}%`;
      const states = [false, true].map(base => {
        const out = [{ p: softmax([0, 0, 0]) }];
        DRAWS.reduce((z, a) => { const u = update(z, a, base); out.push({ p: softmax(u.z), d: u.d, b: u.b }); return u.z; }, [0, 0, 0]);
        return out;
      });
      const p = (i, t, a) => pc(states[i][t].p[a]), f = v => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(1);
      const say = [
        "Three actions with rewards 6, 5 and 4. A is the best, and the policy starts with a third on each. The same three samples will train both copies.",
        `C is drawn, the worst action. Its reward is still positive, so without a baseline C goes up to ${p(0, 1, 2)}. With the baseline it scored ${f(states[1][1].d)} against the average of 5, so it goes down to ${p(1, 1, 2)}.`,
        `B is drawn. Without a baseline, any action goes up when it is drawn. With it, B is ${Math.abs(states[1][2].d) < 0.1 ? "almost exactly average, so nearly nothing moves" : "compared with the average"}.`,
        `C again. After three samples the first copy puts ${p(0, 3, 2)} on the worst action and ${p(0, 3, 0)} on the best. The second has ${p(1, 3, 2)} and ${p(1, 3, 0)}.`,
        `Was that bad luck? Here are all 3³ = ${res[0].n} possible runs, sorted by the final probability of A. Without a baseline they scatter, and with probability ${pc(res[0].worse)} a run ends below the starting 33%.`,
        `The averages are close, ${pc(res[0].mean)} and ${pc(res[1].mean)}: a baseline leaves the expected gradient of a step unchanged. The spread is what differs, ${pc(res[0].sd)} against ${pc(res[1].sd)}, about ${Math.round(res[0].sd / res[1].sd)} times smaller.`,
      ];
      return say.map((s, t) => {
        const items = [];
        ["No baseline", "Baseline b = V(s)"].forEach((name, i) => {
          const X = ox(i), Y = oy(i), hist = t > 3;
          items.push(text(`t${i}`, X + 8, Y + 14, name, { a: "start", cls: "strong", size: 14 }), line(`f${i}`, X + 8, Y + floor, X + pw - 8, Y + floor));
          if (!hist) {
            const st = states[i][t];
            NAMES.forEach((n, a) => {
              const h = st.p[a] * tall, hit = t && DRAWS[t - 1] === a;
              items.push(box(`b${i}${a}`, X + col(a), Y + floor - h, bw, h, (hit ? "solid " : "") + ["c3", "c1", "c2"][a]),
                text(`v${i}${a}`, X + col(a) + bw / 2, Y + floor - h - 11, pc(st.p[a]), { cls: hit ? "strong" : "" }),
                text(`n${i}${a}`, X + col(a) + bw / 2, Y + floor + 14, `${n}: reward ${R[a]}`, { size: 12 }));
            });
            if (t) items.push(text(`d${i}`, X + pw - 8, Y + 14, `${NAMES[DRAWS[t - 1]]} drawn, push ${i ? `${R[DRAWS[t - 1]]} − ${st.b.toFixed(1)} = ${f(st.d)}` : f(st.d)}`, { a: "end", size: 12 }));
          } else {
            const w = (pw - 40) / 10, r = res[i], top = (floor - 58) / Math.max(...res.flatMap(q => q.bins));
            r.bins.forEach((v, k) => { if (v > 0.002) items.push(box(`h${i}${k}`, X + 20 + k * w + 1, Y + floor - v * top, w - 2, v * top, k < 3 ? "c2" : k > 3 ? "c3" : "off", "", { r: 2 })); if (v > 0.2) items.push(text(`p${i}${k}`, X + 20 + (k + 0.5) * w, Y + floor - v * top - 10, pc(v), { size: 12 })); });
            [0, 50, 100].forEach(v => items.push(text(`x${i}${v}`, X + 20 + v / 100 * w * 10, Y + floor + 14, `${v}%`, { size: 11, a: v === 0 ? "start" : v === 100 ? "end" : "middle" })));
            items.push(text(`xl${i}`, X + pw / 2, Y + floor + 32, "final probability of A", { size: 12 }));
            if (t === 5) items.push(text(`m${i}`, X + pw - 8, Y + 14, `mean ${pc(r.mean)}, std ${pc(r.sd)}`, { a: "end", cls: "strong" }));
          }
        });
        return { say: s, items };
      });
    },
  };
})();
