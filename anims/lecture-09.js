/* Animations for Lecture 9. See assets/anims.js for how a definition works. */
(function () {
  "use strict";
  const { ANIMS, box, dot, text, line } = window.CS336.animKit;

  // ---------- formatting helpers ----------
  const fmtN = n => {
    if (n >= 1e12) {
      const t = n / 1e12;
      return `${t >= 2 ? t.toFixed(0) : t.toFixed(2)}T`;
    }
    if (n >= 1e9) {
      const b = n / 1e9;
      return `${b >= 100 ? Math.round(b) : b >= 10 ? b.toFixed(0) : b.toFixed(1)}B`;
    }
    return `${Math.round(n / 1e6)}M`;
  };
  const fmtRatio = r => r >= 10 ? `${Math.round(r)}` : r >= 1 ? r.toFixed(1) : r.toFixed(2);

  // ---------- 1. Kaplan vs Chinchilla: Porian et al. (2024) confounder walk ----------
  const C_CHIN = 5.88e23; // Chinchilla's budget as Porian et al. count it, 6 × 70B × 1.4T (FLOPs)
  const C_TARGET = 5.76e23; // Gopher's budget, the target in Hoffmann et al. (FLOPs)
  // Exponents and N*(C_CHIN) from Porian et al. (2024), Fig. 1. Their runs span 1.25e16 to 2.56e19 FLOPs.
  const PORIAN = [
    {
      key: "kaplan", phase: "1. Reproducing Kaplan et al.", a: 0.835, N: 3000e9,
      fixes: [0, 0, 0, 0],
      say: "Kaplan's setup gives slope a = 0.835 on runs of 10¹⁶ to 2.6 × 10¹⁹ FLOPs. Extended to Chinchilla's 5.88 × 10²³ FLOPs, the line asks for 3T parameters on 33B tokens (0.01 tokens per parameter).",
    },
    {
      key: "head", phase: "2. Count last-layer FLOPs", a: 0.706, N: 787e9,
      fixes: [1, 0, 0, 0],
      say: "The output layer is a large share of a small model's compute, so leaving it out distorts the small end of the line. Counting it lowers the slope from 0.835 to 0.706 and N* from 3T to 787B.",
    },
    {
      key: "warmup", phase: "3. Shorten small-run warmup", a: 0.602, N: 292e9,
      fixes: [1, 1, 0, 0],
      say: "A fixed 1.6B-token warmup used up most of the smallest runs, so small budgets favored tiny models that could get past it. Scaling warmup with model size lowers a to 0.602 and N* to 292B.",
    },
    {
      key: "decay", phase: "4. Cosine decay alone (no tuning)", a: 0.571, N: 183e9,
      fixes: [1, 1, 2, 0],
      say: "Cosine decay matched to each run's length was the Chinchilla paper's explanation. Alone it moves the slope only from 0.602 to 0.571, which still gives 183B parameters at 2.9 tokens each.",
    },
    {
      key: "tuned", phase: "5. Tune batch, LR & β₂ (no decay)", a: 0.497, N: 77e9,
      fixes: [1, 1, 0, 1],
      say: "Take decay out again and tune batch size, learning rate and Adam β₂ at each scale. The slope drops to 0.497, next to Chinchilla's 0.50: 77B parameters on 1.27T tokens (17 tokens per parameter).",
    },
    {
      key: "summary", phase: "6. Small tilts, large errors", a: 0.497, N: 77e9,
      fixes: [1, 1, 0, 1], compare: true,
      say: "The line is extended more than 4 decades past the runs, so a tilt from 0.497 to 0.835 changes the predicted size 39× (77B to 3T) and tokens per parameter about 1,500×.",
    },
  ];
  const FIX_LABELS = [
    ["Last-layer FLOPs", "Head FLOPs"],
    ["Scaled warmup", "Scaled warmup"],
    ["Cosine LR decay", "Cosine decay"],
    ["Per-scale B, LR, β₂", "Per-scale B/LR/β₂"],
  ];

  ANIMS.kaplanfix = {
    title: "Kaplan vs. Chinchilla: removing small-scale confounders one by one",
    note: "Values from Porian et al. (2024), Figure 1, at Chinchilla's budget of 5.88 × 10²³ FLOPs; D* = C / (6 N*). The dashed reference has slope 0.50 through Chinchilla's own 67B estimate for 5.76 × 10²³ FLOPs. The first slope is above Kaplan's published 0.73 because it matches their fit before a batch-size correction.",
    size: narrow => narrow ? [340, 494] : [680, 340],
    steps(_, narrow) {
      // Log-log plot bounds: log10(C) in [16, 24.1], log10(N) in [5.9, 12.8]
      const cMin = 16, cMax = 24.1, nMin = 5.9, nMax = 12.8;
      const pL = narrow ? 46 : 56, pR = narrow ? 326 : 396;
      const pT = narrow ? 50 : 48, pB = narrow ? 220 : 272;
      const px = logC => pL + (logC - cMin) / (cMax - cMin) * (pR - pL);
      const py = logN => pB - (logN - nMin) / (nMax - nMin) * (pB - pT);
      const logCT = Math.log10(C_CHIN);
      const lineY = (a, Ntarget, logC) => Math.log10(Ntarget) + a * (logC - logCT);
      const chinN = 67e9, chinA = 0.50;
      const decayStep = PORIAN[3];

      return PORIAN.map((st, idx) => {
        const D = C_CHIN / (6 * st.N);
        const ratio = D / st.N;
        const items = [
          text("phase", narrow ? 170 : 340, 14, st.phase, { cls: "strong", size: narrow ? 13 : 14 }),
        ];

        // Shaded measured band 1.25×10^16 .. 2.56×10^19
        items.push(box("band", px(16.1), pT, px(19.41) - px(16.1), pB - pT, "off", "", { r: 2, o: 0.45 }));
        items.push(text("bandlbl", (px(16.1) + px(19.41)) / 2, pT + 12, "measured", { size: 11 }));

        // Axes & target budget line
        items.push(line("xaxis", pL, pB, pR, pB));
        items.push(line("yaxis", pL, pT, pL, pB));
        items.push(line("tline", px(logCT), pT, px(logCT), pB, { dash: true, o: 0.55 }));
        items.push(text("tlbl", px(logCT), pT - 11, "5.88×10²³", { a: "end", size: 11 }));

        // X ticks
        [17, 19, 21, 23].forEach(e => {
          const sup = String(e).split("").map(d => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]).join("");
          items.push(text(`xt${e}`, px(e), pB + 14, `10${sup}`, { size: 11 }));
        });
        items.push(text("xlabel", (pL + pR) / 2, pB + 30, "Compute C (FLOPs, log)", { size: 11.5 }));

        // Y ticks
        [[8, "100M"], [10, "10B"], [12, "1T"]].forEach(([e, lbl]) => {
          items.push(text(`yt${e}`, pL - 6, py(e), lbl, { a: "end", size: 11 }));
        });
        items.push(text("ylabel", pL, pT - 11, "Optimal params N*", { a: "start", size: 11.5 }));

        // Chinchilla reference line (a = 0.50)
        items.push(line("chinref", px(16.1), py(lineY(chinA, chinN, 16.1)), px(logCT), py(Math.log10(chinN)), { cls: "c2", dash: true }));
        items.push(dot("chindot", px(logCT), py(Math.log10(chinN)), 4.5, "c2", ""));
        items.push(text("chinlbl", px(logCT) - 6, pB - 12, "Chinchilla ref (a = 0.50)", { a: "end", cls: "c2", size: 11 }));

        // Show decay-only comparison line on steps 4 and 5
        if (idx >= 4) {
          items.push(line("decayref", px(16.1), py(lineY(decayStep.a, decayStep.N, 16.1)), px(logCT), py(Math.log10(decayStep.N)), { cls: "c3", dash: true, o: 0.75 }));
          items.push(dot("decaydot", px(logCT), py(Math.log10(decayStep.N)), 4.5, "c3", ""));
          if (st.compare) {
            items.push(text("decaylbl", px(logCT) - 8, py(11.75), "decay only (0.57)", { a: "end", cls: "c3", size: 11 }));
          }
        }

        // Active fitted line + target prediction dot
        const yStart = py(lineY(st.a, st.N, 16.1));
        const yEnd = py(Math.log10(st.N));
        const activeCls = idx === 3 ? "c3" : "c1";
        items.push(line("fitline", px(16.1), yStart, px(logCT), yEnd, { cls: activeCls, wide: true }));
        items.push(dot("pred", px(logCT), yEnd, 6.5, `solid ${activeCls}`, ""));

        // Active slope badge inside upper-left of plot
        items.push(box("abadge", pL + 6, pT + 26, narrow ? 98 : 114, 24, activeCls, `slope a = ${st.a.toFixed(3)}`, { size: 11.5, r: 3 }));

        // Fix checklist + readout panel
        if (!narrow) {
          const rx = 420, rw = 252;
          items.push(text("fhead", rx, 48, "Experimental setup fixes", { a: "start", cls: "strong", size: 12.5 }));
          FIX_LABELS.forEach(([lbl], k) => {
            const fy = 60 + k * 32;
            const flag = st.fixes[k];
            const cls = flag === 1 ? "solid c1" : flag === 2 ? "solid c3" : "ghost";
            const mark = flag ? "✓  " : "○  ";
            items.push(box(`fix${k}`, rx, fy, rw, 26, cls, `${mark}${lbl}`, { size: 12, r: 4 }));
          });

          // Target readout card
          const cy = 196;
          items.push(box("card", rx, cy, rw, 134, "plain", "", { r: 5 }));
          items.push(text("chead", rx + 12, cy + 16, "Extrapolated at 5.88 × 10²³ FLOPs", { a: "start", cls: "strong", size: 12 }));
          items.push(text("cn", rx + 12, cy + 38, `N* = ${fmtN(st.N)} params`, { a: "start", cls: `strong ${activeCls}`, size: 13 }));
          items.push(text("cd", rx + 12, cy + 56, `D* = ${fmtN(D)} tokens`, { a: "start", cls: "c2", size: 12.5 }));
          items.push(text("cr", rx + 12, cy + 74, `D*/N* = ${fmtRatio(ratio)} tok/param`, { a: "start", cls: "strong", size: 12.5 }));

          // Log-scale ratio meter: log10(D/N) from -2 to +1.5
          const mx = rx + 12, mw = rw - 24, my = cy + 90;
          const pos = r => Math.max(0.03, Math.min(0.98, (Math.log10(r) + 2) / 3.5));
          const chPos = pos(20);
          items.push(box("mbg", mx, my, mw, 14, "ghost", "", { r: 2 }));
          items.push(box("mfill", mx, my, mw * pos(ratio), 14, `solid ${activeCls}`, "", { r: 2 }));
          items.push(line("mchin", mx + mw * chPos, my - 3, mx + mw * chPos, my + 17, { cls: "c2", wide: true }));
          items.push(text("ml0", mx, my + 28, "0.01", { a: "start", size: 11 }));
          items.push(text("mlc", mx + mw * chPos, my + 28, "20 (Chinchilla)", { a: "end", cls: "c2", size: 11 }));
        } else {
          // Narrow layout: 2x2 fix grid + readout card below plot
          items.push(text("fhead", 8, 270, "Setup fixes", { a: "start", cls: "strong", size: 12 }));
          FIX_LABELS.forEach(([, shortLbl], k) => {
            const fx = 8 + (k % 2) * 166, fy = 282 + Math.floor(k / 2) * 32;
            const flag = st.fixes[k];
            const cls = flag === 1 ? "solid c1" : flag === 2 ? "solid c3" : "ghost";
            const mark = flag ? "✓ " : "○ ";
            items.push(box(`fix${k}`, fx, fy, 158, 26, cls, `${mark}${shortLbl}`, { size: 11.5, r: 4 }));
          });

          const cy = 354;
          items.push(box("card", 8, cy, 324, 130, "plain", "", { r: 5 }));
          items.push(text("chead", 18, cy + 16, "At 5.88 × 10²³ FLOPs", { a: "start", cls: "strong", size: 12 }));
          items.push(text("cn", 18, cy + 38, `N* = ${fmtN(st.N)}`, { a: "start", cls: `strong ${activeCls}`, size: 13 }));
          items.push(text("cd", 174, cy + 38, `D* = ${fmtN(D)}`, { a: "start", cls: "c2", size: 12.5 }));
          items.push(text("cr", 18, cy + 58, `Ratio D*/N* = ${fmtRatio(ratio)} tok/param`, { a: "start", cls: "strong", size: 12 }));

          const mx = 18, mw = 304, my = cy + 78;
          const pos = r => Math.max(0.03, Math.min(0.98, (Math.log10(r) + 2) / 3.5));
          const chPos = pos(20);
          items.push(box("mbg", mx, my, mw, 14, "ghost", "", { r: 2 }));
          items.push(box("mfill", mx, my, mw * pos(ratio), 14, `solid ${activeCls}`, "", { r: 2 }));
          items.push(line("mchin", mx + mw * chPos, my - 3, mx + mw * chPos, my + 17, { cls: "c2", wide: true }));
          items.push(text("ml0", mx, my + 28, "0.01", { a: "start", size: 11 }));
          items.push(text("mlc", mx + mw * chPos, my + 28, "20 (Chinchilla)", { a: "end", cls: "c2", size: 11 }));
        }

        return { say: st.say, items };
      });
    },
  };

  // ---------- 2. IsoFLOP fitting: Chinchilla Method 2 step-by-step ----------
  // Besiroglu et al. (2024) Chinchilla surface used to generate concrete synthetic runs.
  const FIT = { E: 1.8172, A: 482.01, B: 2085.43, a: 0.3478, b: 0.3658 };
  const lossND = (N, D) => FIT.E + FIT.A * Math.pow(N, -FIT.a) + FIT.B * Math.pow(D, -FIT.b);

  // Exact least-squares quadratic y = p2*x^2 + p1*x + p0 via 3x3 normal equations.
  function fitQuad(xs, ys) {
    let s0 = xs.length, s1 = 0, s2 = 0, s3 = 0, s4 = 0, t0 = 0, t1 = 0, t2 = 0;
    for (let i = 0; i < xs.length; i++) {
      const x = xs[i], y = ys[i], x2 = x * x;
      s1 += x; s2 += x2; s3 += x2 * x; s4 += x2 * x2;
      t0 += y; t1 += x * y; t2 += x2 * y;
    }
    const M = [[s0, s1, s2, t0], [s1, s2, s3, t1], [s2, s3, s4, t2]];
    for (let c = 0; c < 3; c++) {
      for (let r = c + 1; r < 3; r++) {
        const f = M[r][c] / M[c][c];
        for (let k = c; k < 4; k++) M[r][k] -= f * M[c][k];
      }
    }
    const p2 = M[2][3] / M[2][2];
    const p1 = (M[1][3] - M[1][2] * p2) / M[1][1];
    const p0 = (M[0][3] - M[0][1] * p1 - M[0][2] * p2) / M[0][0];
    return { p0, p1, p2, xOpt: -p1 / (2 * p2), y: x => p0 + p1 * x + p2 * x * x };
  }

  // Exact OLS line y = m*x + b.
  function fitLine(xs, ys) {
    const n = xs.length;
    const mx = xs.reduce((a, b) => a + b, 0) / n, my = ys.reduce((a, b) => a + b, 0) / n;
    let num = 0, den = 0;
    for (let i = 0; i < n; i++) { num += (xs[i] - mx) * (ys[i] - my); den += (xs[i] - mx) * (xs[i] - mx); }
    const m = num / den;
    return { m, b: my - m * mx, y: x => my + m * (x - mx) };
  }

  function computeIsoflopData() {
    const specs = [
      { C: 1e19, lbl: "10¹⁹", cls: "c2" },
      { C: 1e20, lbl: "10²⁰", cls: "c3" },
      { C: 1e21, lbl: "10²¹", cls: "c1" },
    ];
    const mults = [0.22, 0.47, 1.0, 2.15, 4.6];
    const slices = specs.map(sp => {
      const n0 = Math.sqrt(sp.C / 120);
      const runs = mults.map(m => {
        const N = n0 * m, D = sp.C / (6 * N);
        return { N, D, logN: Math.log10(N), L: lossND(N, D) };
      });
      const q = fitQuad(runs.map(r => r.logN), runs.map(r => r.L));
      const nOpt = Math.pow(10, q.xOpt), dOpt = sp.C / (6 * nOpt), lOpt = q.y(q.xOpt);
      return { ...sp, logC: Math.log10(sp.C), runs, q, nOpt, dOpt, lOpt };
    });
    const frontier = fitLine(slices.map(s => s.logC), slices.map(s => s.q.xOpt));
    const logCT = Math.log10(C_TARGET);
    const predLogN = frontier.y(logCT);
    const predN = Math.pow(10, predLogN), predD = C_TARGET / (6 * predN);
    const sweepFlops = slices.reduce((sum, s) => sum + s.runs.length * s.C, 0);
    return { slices, frontier, logCT, predLogN, predN, predD, sweepFlops, sweepPct: 100 * sweepFlops / C_TARGET };
  }

  ANIMS.isoflopfit = {
    title: "IsoFLOP fitting: from three cheap U-curves to a frontier target",
    note: "These runs are computed, not trained: losses come from the Besiroglu et al. (2024) Chinchilla surface (E = 1.8172, A = 482.01, B = 2085.43, α = 0.3478, β = 0.3658). Each budget trains 5 models with D = C / (6 N), fits a parabola in (log₁₀ N, loss) to locate N*, then fits log₁₀ N* vs. log₁₀ C to extrapolate to 5.76 × 10²³ FLOPs.",
    size: narrow => narrow ? [340, 508] : [680, 344],
    steps(_, narrow) {
      const data = computeIsoflopData();
      const { slices, frontier, logCT, predLogN, predN, predD, sweepPct } = data;
      const aExp = frontier.m, bExp = 1 - aExp;

      // Left (or top) plot: IsoFLOP U-curves (log10 N in [7.6, 10.4], Loss in [2.15, 3.65])
      const uL = narrow ? 44 : 46, uR = narrow ? 326 : 326;
      const uT = narrow ? 50 : 48, uB = narrow ? 196 : 254;
      const ux = logN => uL + (logN - 7.6) / (10.4 - 7.6) * (uR - uL);
      const uy = L => uB - (L - 2.15) / (3.65 - 2.15) * (uB - uT);

      // Right (or bottom) plot: Frontier (log10 C in [18.5, 24.3], log10 N* in [8.0, 11.4])
      const fL = narrow ? 48 : 396, fR = narrow ? 326 : 668;
      const fT = narrow ? 262 : 48, fB = narrow ? 412 : 254;
      const fx = logC => fL + (logC - 18.5) / (24.3 - 18.5) * (fR - fL);
      const fy = logN => fB - (logN - 8.0) / (11.4 - 8.0) * (fB - fT);

      const s0 = slices[0], s1 = slices[1], s2 = slices[2];
      const plan = [
        {
          phase: "1. Sweep 5 models at C₁ = 10¹⁹ FLOPs", shown: 1, fitted: 0, line: false, extrap: false,
          say: `Fix C₁ = 10¹⁹ FLOPs and train 5 models from ${fmtN(s0.runs[0].N)} to ${fmtN(s0.runs[4].N)} with D = C₁/(6N). Too-small models underfit; too-large models starve on tokens, forming a U-curve.`,
        },
        {
          phase: "2. Fit C₁ parabola → extract N₁*", shown: 1, fitted: 1, line: false, extrap: false,
          say: `Fit a parabola in (log N, loss) to smooth noise and locate the valley: N₁* = ${fmtN(s0.nOpt)} on ${fmtN(s0.dOpt)} tokens (loss ${s0.lOpt.toFixed(2)}). Copy that minimum onto the frontier plot.`,
        },
        {
          phase: "3. Sweep 5 models at C₂ = 10²⁰ FLOPs", shown: 2, fitted: 1, line: false, extrap: false,
          say: `Raise the budget 10× to 10²⁰ FLOPs and train 5 larger models (${fmtN(s1.runs[0].N)}–${fmtN(s1.runs[4].N)}). The whole U moves down (lower loss) and right (larger best size).`,
        },
        {
          phase: "4. Fit C₂ parabola & sweep C₃ = 10²¹", shown: 3, fitted: 2, line: false, extrap: false,
          say: `The 10²⁰ parabola locates N₂* = ${fmtN(s1.nOpt)} on ${fmtN(s1.dOpt)} tokens, about 3.2× more of each than at 10¹⁹. Five runs at 10²¹ FLOPs form the third U-curve.`,
        },
        {
          phase: "5. Fit C₃ & frontier line N* ∝ Cᵃ", shown: 3, fitted: 3, line: true, extrap: false,
          say: `The 10²¹ valley sits at N₃* = ${fmtN(s2.nOpt)}. Regressing log N* on log C across all 3 minima gives slope a = ${aExp.toFixed(2)} and b = 1 − a = ${bExp.toFixed(2)}.`,
        },
        {
          phase: "6. Extrapolate to 5.76 × 10²³ FLOPs", shown: 3, fitted: 3, line: true, extrap: true,
          say: `Extend the line 2.8 decades to Gopher's 5.76 × 10²³ FLOPs: predict N* = ${fmtN(predN)} on ${fmtN(predD)} tokens (${Math.round(predD / predN)} tok/param). All 15 small runs cost ${sweepPct.toFixed(1)}% of the target.`,
        },
      ];

      return plan.map((st, stepIdx) => {
        const prev = plan[stepIdx - 1];
        const items = [
          text("phase", narrow ? 170 : 340, 14, st.phase, { cls: "strong", size: narrow ? 13 : 14 }),
        ];

        // --- U-curve axes ---
        items.push(line("uxaxis", uL, uB, uR, uB));
        items.push(line("uyaxis", uL, uT, uL, uB));
        items.push(text("utitle", (uL + uR) / 2, uT - 12, "IsoFLOP slices (loss vs. N)", { cls: "strong", size: 11.5 }));
        [[8, "100M"], [9, "1B"], [10, "10B"]].forEach(([e, lbl]) => {
          items.push(text(`uxt${e}`, ux(e), uB + 14, lbl, { size: 11 }));
        });
        items.push(text("uxlbl", (uL + uR) / 2, uB + 28, "Parameters N (log)", { size: 11 }));
        [2.4, 3.0, 3.5].forEach(v => {
          items.push(text(`uyt${v}`, uL - 6, uy(v), v.toFixed(1), { a: "end", size: 11 }));
        });

        // Draw U-curves & points
        for (let k = 0; k < st.shown; k++) {
          const sl = slices[k];
          if (k < st.fitted) {
            const lo = sl.runs[0].logN, hi = sl.runs[4].logN, segs = 6;
            for (let j = 0; j < segs; j++) {
              const x1 = lo + (hi - lo) * j / segs, x2 = lo + (hi - lo) * (j + 1) / segs;
              items.push(line(`p${k}.${j}`, ux(x1), uy(sl.q.y(x1)), ux(x2), uy(sl.q.y(x2)), { cls: sl.cls }));
            }
          }
          sl.runs.forEach((r, i) => {
            items.push(dot(`r${k}.${i}`, ux(r.logN), uy(r.L), 4, sl.cls, ""));
          });
          const last = sl.runs[4];
          items.push(text(`slbl${k}`, Math.min(uR - 4, ux(last.logN) + 6), uy(last.L) - 10, sl.lbl, { a: k === 2 ? "end" : "start", cls: sl.cls, size: 11 }));
          if (k < st.fitted) {
            items.push(dot(`umin${k}`, ux(sl.q.xOpt), uy(sl.lOpt), 5.5, `solid ${sl.cls}`, ""));
          }
        }

        // --- Frontier axes ---
        items.push(line("fxaxis", fL, fB, fR, fB));
        items.push(line("fyaxis", fL, fT, fL, fB));
        items.push(text("ftitle", (fL + fR) / 2, fT - 12, "Compute-optimal frontier (log–log)", { cls: "strong", size: 11.5 }));
        [19, 21, 23].forEach(e => {
          const sup = String(e).split("").map(d => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]).join("");
          items.push(text(`fxt${e}`, fx(e), fB + 14, `10${sup}`, { size: 11 }));
        });
        items.push(text("fxlbl", (fL + fR) / 2, fB + 28, "Compute C (FLOPs, log)", { size: 11 }));
        [[8, "100M"], [9, "1B"], [10, "10B"], [11, "100B"]].forEach(([e, lbl]) => {
          items.push(text(`fyt${e}`, fL - 6, fy(e), lbl, { a: "end", size: 11 }));
        });

        // Target budget guide
        items.push(line("ftarg", fx(logCT), fT, fx(logCT), fB, { dash: true, o: 0.45 }));
        items.push(text("ftarglbl", fx(logCT) - 4, fB - 10, "5.76×10²³", { a: "end", size: 11 }));

        // Fitted frontier line (measured span 10^19..10^21)
        if (st.line) {
          items.push(line("ffit", fx(19), fy(frontier.y(19)), fx(21), fy(frontier.y(21)), { cls: "c1", wide: true }));
          items.push(box("fslope", fL + 8, fT + 8, 128, 24, "c1", `a = ${aExp.toFixed(2)},  b = ${bExp.toFixed(2)}`, { size: 11.5, r: 3 }));
        }
        // Extrapolated dashed line to target
        if (st.extrap) {
          items.push(line("fext", fx(21), fy(frontier.y(21)), fx(logCT), fy(predLogN), { cls: "c4", dash: true, wide: true }));
          items.push(dot("fpred", fx(logCT), fy(predLogN), 6.5, "solid c4", "", { from: "fmin2" }));
          items.push(text("fpredlbl", fx(logCT) - 10, fy(predLogN) - 13, `N* = ${fmtN(predN)}`, { a: "end", cls: "strong c4", size: 12 }));
        }

        // Frontier minima dots (glide from the center run r{k}.2 of that slice in the previous step!)
        for (let k = 0; k < st.fitted; k++) {
          const sl = slices[k];
          const isNew = prev && k >= prev.fitted;
          items.push(dot(`fmin${k}`, fx(sl.logC), fy(sl.q.xOpt), 5.5, `solid ${sl.cls}`, "", { from: isNew ? `r${k}.2` : undefined }));
        }

        // --- Bottom summary strip ---
        const sy = narrow ? 458 : 298;
        if (!narrow) {
          const cw = 158, gap = 10, sx0 = 12;
          slices.forEach((sl, k) => {
            const active = k < st.fitted;
            const txt = active ? `${sl.lbl}: ${fmtN(sl.nOpt)} / ${fmtN(sl.dOpt)}` : `${sl.lbl}: —`;
            items.push(box(`sum${k}`, sx0 + k * (cw + gap), sy, cw, 34, active ? sl.cls : "ghost", txt, { size: 11.5, r: 4 }));
          });
          const tx = sx0 + 3 * (cw + gap);
          const tTxt = st.extrap ? `Target: ${fmtN(predN)} / ${fmtN(predD)}` : st.line ? `Sweep: ${sweepPct.toFixed(1)}% of target` : "Target: 5.76×10²³";
          items.push(box("sumT", tx, sy, 668 - tx, 34, st.extrap ? "solid c4" : "ghost", tTxt, { size: 11.5, r: 4 }));
        } else {
          const msg = st.extrap
            ? `Target: N* = ${fmtN(predN)}, D* = ${fmtN(predD)} (sweep = ${sweepPct.toFixed(1)}%)`
            : st.line
              ? `Fitted: a = ${aExp.toFixed(2)}, b = ${bExp.toFixed(2)} (15 runs = 5.55×10²¹)`
              : st.fitted === 0
                ? "5 runs at 10¹⁹ FLOPs ready for parabola fit"
                : `Fitted: ${slices.slice(0, st.fitted).map(s => `${s.lbl}→${fmtN(s.nOpt)}`).join(", ")}`;
          items.push(box("sumN", 8, sy, 324, 38, st.extrap ? "solid c4" : "plain", msg, { size: 11.5, r: 4 }));
        }

        return { say: st.say, items };
      });
    },
  };
})();
