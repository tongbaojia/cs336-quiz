/* Animations for Lecture 11. See assets/anims.js for how a definition works. */
(function () {
  "use strict";
  const { ANIMS, box, dot, text, line } = window.CS336.animKit;

  // ---------- Muon: Newton-Schulz on the singular values of an update ----------
  const RAW = [1, 0.4, 0.15, 0.05, 0.015], ITER = 5, A = 3.4445, B = -4.775, D = 2.0315;
  const norm = v => Math.hypot(...v), f2 = v => v.toFixed(2);
  const sig = [RAW.map(s => s / norm(RAW))];
  for (let i = 0; i < ITER; i++) sig.push(sig[i].map(s => A * s + B * s ** 3 + D * s ** 5));

  ANIMS.muon = {
    title: "Muon's orthogonalization: every direction gets a step of similar size",
    note: "An example matrix with five singular values. The polynomial and its coefficients (3.4445, −4.7750, 2.0315) are from Keller Jordan's Muon post. They are tuned for speed, so the values end up scattered around 1 and never settle exactly on it. The right-hand picture uses directions 1 and 4. Times per step are from the NanoGPT speedrun figure on the slides (8 H100s).",
    size: narrow => (narrow ? [340, 516] : [680, 316]),
    steps(_, narrow) {
      const base = narrow ? 206 : 254, k = narrow ? 98 : 118, x0 = narrow ? 34 : 40, pitch = narrow ? 61 : 62, bw = 40;
      const cx = narrow ? 170 : 525, cy = narrow ? 396 : 158, r = narrow ? 60 : 70, tilt = -Math.PI / 6;
      const last = sig[ITER], plain = sig[0].map(s => s * norm(last)), col = i => (i === 0 ? "c1" : i === 3 ? "c2" : "c3");
      const lo = v => f2(Math.min(...v)), hi = v => f2(Math.max(...v)), ratio = v => Math.max(...v) / Math.min(...v);
      const say = [
        `A momentum update, split into its singular values and divided by its norm. The strongest direction is ${Math.round(ratio(sig[0]))} times the weakest. On the right, the update turns a circle into a thin ellipse: nearly all movement goes one way.`,
        `One Newton–Schulz step uses only matrix products. It sends each singular value s to 3.44s − 4.78s³ + 2.03s⁵. Small values grow about 3.4 times: direction 4 goes from ${f2(sig[0][3])} to ${f2(sig[1][3])}.`,
        `Again. Large values are held near 1 by the s³ and s⁵ terms, while small ones keep growing. The directions themselves never change; the ellipse only gets wider.`,
        `Third iteration: direction 4 has caught up at ${f2(sig[3][3])}. Only the weakest direction still lags, at ${f2(sig[3][4])}.`,
        `Fourth iteration: all five lie between ${lo(sig[4])} and ${hi(sig[4])}. They bounce around 1, since the coefficients were chosen for fast growth and not for exact convergence.`,
        `After five iterations the largest is ${ratio(last).toFixed(1)} times the smallest, down from ${Math.round(ratio(sig[0]))}. This is close to UVᵀ, the update with all singular values set to 1, and no SVD was computed.`,
        `Gray is a plain momentum step of the same total size. It moves direction 5 by ${f2(plain[4])}, Muon by ${f2(last[4])}: ${Math.round(last[4] / plain[4])} times more. In the NanoGPT speedrun this costs 142 ms per step against 139 ms for Adam.`,
      ];
      const ring = (id, v, cls, rad) => Array.from({ length: 24 }, (_, j) => {
        const t = j * Math.PI / 12, a = v[0] * Math.cos(t) * r, b = v[3] * Math.sin(t) * r;
        return dot(`${id}${j}`, cx + a * Math.cos(tilt) - b * Math.sin(tilt), cy + a * Math.sin(tilt) + b * Math.cos(tilt), rad, cls);
      });
      return say.map((s, t) => {
        const v = sig[Math.min(t, ITER)], cmp = t > ITER, items = [];
        items.push(text("h1", narrow ? 8 : 18, 14, cmp ? "Singular values: plain and Muon" : t ? `Singular values, iteration ${t}` : "Singular values of the update", { a: "start", cls: "strong", size: 14 }));
        items.push(text("h2", narrow ? 8 : 400, narrow ? 278 : 14, "What it does to a unit circle", { a: "start", cls: "strong", size: 14 }));
        items.push(line("one", x0 - 8, base - k, x0 + 4 * pitch + bw + 8, base - k, { dash: true }), text("onet", x0 - 14, base - k, "1", { a: "end", size: 12 }));
        items.push(line("floor", x0 - 8, base, x0 + 4 * pitch + bw + 8, base));
        v.forEach((s1, i) => {
          const x = x0 + i * pitch, w = cmp ? bw / 2 : bw, mx = cmp ? x + bw / 2 : x;
          if (cmp) items.push(box(`p${i}`, x, base - plain[i] * k, w, Math.max(1.5, plain[i] * k), "off", "", { r: 2, from: `b${i}` }), text(`pv${i}`, x + bw / 2, base + 48, f2(plain[i]), { size: 12 }));
          items.push(box(`b${i}`, mx, base - s1 * k, w, Math.max(1.5, s1 * k), "solid " + col(i), "", { r: 2 }));
          items.push(text(`v${i}`, x + bw / 2, base + 32, f2(s1), { size: 13, cls: "strong" }), text(`n${i}`, x + bw / 2, base + 14, `dir. ${i + 1}`, { size: 12 }));
        });
        const ax = (id, len, ang, cls) => line(id, cx, cy, cx + len * r * Math.cos(ang), cy + len * r * Math.sin(ang), { cls, head: "end" });
        if (cmp) items.push(...ring("q", plain, "off", 3));
        items.push(...ring("c", v, "c3", 4), ax("a1", v[0], tilt, "c1"), ax("a4", v[3], tilt + Math.PI / 2, "c2"));
        const lx = narrow ? 60 : 440, ly = narrow ? 506 : 285;
        items.push(text("k1", lx, ly, "direction 1", { size: 12, cls: "c1" }), text("k4", lx + 90, ly, "direction 4", { size: 12, cls: "c2" }));
        if (cmp) items.push(text("k5", lx + 185, ly, "gray: plain step", { size: 12 }));
        return { say: s, items };
      });
    },
  };

  // ---------- muP: many small aligned moves add up over the width ----------
  const WIDTHS = [4, 16, 64], ETA = 0.05, REAL = [128, 512, 2048];

  ANIMS.mupwidth = {
    title: "One Adam step at three widths: small moves add up over the fan-in",
    note: "One output coordinate h = Σ wᵢxᵢ with n inputs of size 1 and initial weights of size 1/√n. An Adam step moves every weight by about η toward the sign of its input's contribution, the aligned worst case. The learning rates in the last step are the best of five values tried in Lingle 2024 (24-layer transformers), Tables 3 and 4 of the slides' replication study.",
    size: narrow => (narrow ? [340, 370] : [680, 360]),
    steps(_, narrow) {
      const cx = i => (narrow ? 62 + i * 108 : 150 + i * 200), unit = 60, zero = 262, bw = narrow ? 44 : 60, band = narrow ? 88 : 130;
      const lrs = { sp: WIDTHS.map(() => ETA), low: WIDTHS.map(() => ETA * WIDTHS[0] / WIDTHS[2]), mup: WIDTHS.map(n => ETA * WIDTHS[0] / n) };
      const move = (rule, i) => lrs[rule][i] * WIDTHS[i], num = v => String(Number(v.toPrecision(3)));
      const frames = [
        [null, 0, "Three layers, 4, 16 and 64 wide, each with one output h drawn as a dashed band. At initialization h sums n random terms of size 1/√n. Their signs mostly cancel, so h is about ±1 at every width."],
        ["sp", 1, `Now one Adam step with learning rate ${ETA}. Every weight moves by about ${ETA}, all in the direction that pushes h the same way. With 4 inputs the pushes add up to ${num(move("sp", 0))}.`],
        ["sp", 2, `With 16 inputs, 16 pushes of the same size add up to ${num(move("sp", 1))}. Aligned moves do not cancel the way random ones do.`],
        ["sp", 3, `With 64 inputs h moves by ${num(move("sp", 2))}, three times its typical starting size. The same learning rate is gentle for the narrow layer and destructive for the wide one.`],
        ["low", 3, `Dividing the rate by 16 for all three saves the wide layer, but the narrow one now moves by only ${num(move("low", 0))}. With one rate for every width, the best value depends on the width.`],
        ["mup", 3, `μP makes the rate proportional to 1/n: ${lrs.mup.map(num).join(", ")}. More pushes, each smaller, and h moves by ${num(move("mup", 2))} at every width. One base learning rate fits all three.`],
        ["table", 3, "Measured on real transformers: from width 128 to 2,048 the best standard rate falls 16-fold, exactly 1/width. Under μP the best base rate is 2⁻⁶ at all three, so it can be tuned on the smallest."],
      ];
      return frames.map(([rule, shown, say]) => {
        const items = [];
        if (rule === "table") {
          const left = narrow ? 8 : 60;
          items.push(text("h", left, 14, "Best learning rate, Lingle 2024", { a: "start", cls: "strong", size: 14 }));
          [["Standard", ["2⁻⁶", "2⁻⁸", "2⁻¹⁰"], "c2"], ["μP (base rate)", ["2⁻⁶", "2⁻⁶", "2⁻⁶"], "c1"]].forEach(([name, vals, cls], r) => {
            const y = 98 + r * 104;
            items.push(text(`r${r}`, left, y - 14, name, { a: "start", size: 13 }));
            vals.forEach((v, i) => items.push(box(`t${r}${i}`, cx(i) - band / 2, y, band, 50, "solid " + cls, v, { size: 17 })));
          });
          WIDTHS.forEach((_, i) => items.push(text(`w${i}`, cx(i), 52, `Width ${REAL[i].toLocaleString("en-US")}`, { cls: "strong", size: 13 })));
          return { say, items };
        }
        if (!narrow) [-1, 0, 1, 2, 3].forEach(v => items.push(text(`y${v}`, 50, zero - v * unit, String(v).replace("-", "−"), { size: 12, a: "end" })));
        items.push(line("zero", narrow ? 8 : 62, zero, narrow ? 332 : 640, zero));
        WIDTHS.forEach((n, i) => {
          items.push(text(`w${i}`, cx(i), 14, `Width ${n}`, { cls: "strong", size: 14 }));
          items.push(box(`i${i}`, cx(i) - band / 2, zero - unit, band, 2 * unit, "ghost", "", { r: 4 }));
          if (!rule) items.push(text(`it${i}`, cx(i), zero - 20, "h ≈ ±1", { size: 13 }));
          if (rule && i < shown) {
            const eta = lrs[rule][i], h = eta * unit, sum = move(rule, i), cls = rule === "mup" ? "c1" : "c2";
            for (let j = 0; j < n; j++) items.push(box(`s${i}.${j}`, cx(i) - bw / 2, zero - (j + 1) * h, bw, Math.max(0.15, h - (h > 1.5 ? 0.8 : 0)), "solid " + cls, "", { r: 0 }));
            items.push(text(`m${i}`, cx(i), zero - (Math.abs(sum - 1) < 0.35 ? unit : sum * unit) - 12, `+${num(sum)}`, { cls: "strong", size: 14 }));
            items.push(text(`e${i}`, cx(i), zero + unit + 18, narrow ? `${n} × ${num(eta)}` : `${n} moves of ${num(eta)}`, { size: 12 }));
          }
        });
        return { say, items };
      });
    },
  };
})();
