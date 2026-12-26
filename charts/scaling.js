/* CS336 Companion — graphs for Scaling laws (lectures 9, 11). Format: assets/charts.js. */
(function () {
  "use strict";
  const { CHARTS, num, sci, pow10, minus, range } = window.CS336.chartKit;

  // Chinchilla's form with the Besiroglu+ 2024 refit, which agrees with Methods 1 and 2.
  const FIT = { E: 1.8172, A: 482.01, B: 2085.43, a: 0.3478, b: 0.3658 };
  const chinLoss = (N, D) => FIT.E + FIT.A * Math.pow(N, -FIT.a) + FIT.B * Math.pow(D, -FIT.b);
  const bestN = c => Math.pow(FIT.a * FIT.A / (FIT.b * FIT.B) * Math.pow(c / 6, FIT.b), 1 / (FIT.a + FIT.b));
  const costOfBestN = N => 6 * Math.pow(Math.pow(N, FIT.a + FIT.b) * FIT.b * FIT.B / (FIT.a * FIT.A), 1 / FIT.b);

  const decade = v => pow10(Math.round(Math.log10(v)));

  CHARTS.lossfloor = {
    title: "A power-law fit without the floor extrapolates too low",
    note: "The loss is the data term of the Besiroglu+ 2024 refit with unlimited parameters: 1.8172 + 2085.43 <i>D</i><sup>−0.3658</sup>, in nats per token. The fit is a straight line through the two marked runs, a decade apart. This is an illustration, not measured data: Chinchilla's runs used 5B to 500B tokens, so the curve outside that range is the refit extrapolated. Both axes are logarithmic.",
    controls: [{ key: "e", label: "Largest run measured", values: range(8, 12, 0.5), init: 9, fmt: e => `${sci(Math.pow(10, e))} tokens` }],
    draw({ e }) {
      const loss = D => chinLoss(Infinity, D), hi = Math.pow(10, e), lo = hi / 10, far = 1e13;
      const slope = Math.log10(loss(hi) / loss(lo)), fit = D => loss(hi) * Math.pow(D / hi, slope);
      return {
        plots: [{
          x: { log: true, min: 1e7, max: 1e14, ticks: [1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14], label: "Training tokens D", name: "tokens", tick: decade, fmt: sci },
          y: { log: true, min: 1, max: 10, ticks: [1, 2, 5, 10], label: "Loss (nats per token)", fmt: v => v.toFixed(2), tick: String },
          series: [
            { name: "Floor", cls: "ref", f: () => FIT.E, tag: [1e7, 6, 16, "start"] },
            { name: "Loss", cls: "s1", f: loss },
            { name: "Pure power law fitted to the two runs", cls: "s2", f: fit, dash: D => D < lo || D > hi },
          ],
          dots: [lo, hi].map(D => ({ x: D, y: loss(D), cls: "s1" })),
          sample: [1e8, 1e9, 1e10, 1e11, 1e12, 1e13],
        }],
        say: `Fitted on runs up to ${sci(hi)} tokens, the slope is <b>${minus(slope.toFixed(2))}</b>, though the loss above the floor falls with slope −0.37. `
          + `At 10¹³ tokens the fit predicts a loss of <b>${fit(far).toFixed(2)}</b>; the true curve gives <b>${loss(far).toFixed(2)}</b>.`,
      };
    },
  };

  // Chinchilla appendix D.4: at 1e21 FLOPs, Kaplan's rule picks 4.68B parameters and Approach 1 picks 2.86B.
  const kaplanN = c => 4.68e9 * Math.pow(c / 1e21, 0.73), hoffmannN = c => 2.86e9 * Math.pow(c / 1e21, 0.5);
  const ratio = (c, N) => c / 6 / N / N;

  CHARTS.recipes = {
    title: "Kaplan's rule starves large models of tokens",
    note: "Each line is <i>N</i>* ∝ <i>C</i><sup>a</sup>, with a = 0.73 or 0.50, through the size it picks at 10²¹ FLOPs: 4.68B parameters for Kaplan and 2.86B for Chinchilla (Hoffmann+ 2022, appendix D.4). Tokens are <i>C</i>/6<i>N</i>, so Kaplan's ratio falls as <i>C</i><sup>−0.46</sup>. The right side extrapolates past the runs either paper fitted. GPT-3 is 175B parameters on 300B tokens; Chinchilla is 70B on 1.4T. Both axes are logarithmic.",
    controls: [],
    draw() {
      const c = 6 * 175e9 * 300e9, big = kaplanN(c), small = hoffmannN(c), B = N => `${num(Number((N / 1e9).toPrecision(2)))}B`;
      return {
        plots: [{
          x: { log: true, min: 1e19, max: 1e25, ticks: [1e19, 1e20, 1e21, 1e22, 1e23, 1e24, 1e25], label: "Training compute C (FLOPs)", name: "FLOPs", tick: decade, fmt: sci },
          y: { log: true, min: 0.1, max: 100, ticks: [0.1, 1, 10, 100], label: "Training tokens per parameter", fmt: num, tick: String },
          series: [
            { name: "Kaplan 2020", cls: "s2", f: x => ratio(x, kaplanN(x)) },
            { name: "Chinchilla 2022", cls: "s1", f: x => ratio(x, hoffmannN(x)) },
          ],
          extra: x => [["Kaplan parameters", sci(kaplanN(x))], ["Chinchilla parameters", sci(hoffmannN(x))]],
          dots: [
            { x: c, y: 300 / 175, cls: "ref", label: "GPT-3", dx: 9, dy: 4, anchor: "start" },
            { x: 6 * 70e9 * 1.4e12, y: 20, cls: "s1", label: "Chinchilla 70B", dx: 0, dy: -11, anchor: "middle" },
          ],
          sample: [1e19, 1e20, 1e21, 1e22, 1e23, 1e24, 1e25],
        }],
        say: `With GPT-3's compute, Kaplan's rule picks <b>${B(big)} parameters</b> at ${ratio(c, big).toFixed(1)} tokens each. `
          + `Chinchilla's picks <b>${B(small)}</b> at ${ratio(c, small).toFixed(0)}, and it keeps that ratio at every budget.`,
      };
    },
  };

  CHARTS.isoflop = {
    title: "One compute budget, every way to spend it",
    note: "Loss from Method 3's formula with the Besiroglu+ 2024 refit: <i>E</i> = 1.8172, <i>A</i> = 482.01, <i>B</i> = 2085.43, α = 0.3478, β = 0.3658. Each point on the U spends the whole budget, so <i>D</i> = <i>C</i>/6<i>N</i>. Chinchilla's runs stopped near 16B parameters and 500B tokens; larger values extrapolate. The <i>N</i> axis is logarithmic.",
    controls: [{ key: "e", label: "Training compute C", values: range(19, 25, 0.5), init: 22, fmt: e => `${sci(Math.pow(10, e))} FLOPs` }],
    draw({ e }) {
      const c = Math.pow(10, e), N = bestN(c), D = c / 6 / N, big = 10 * N;
      return {
        plots: [{
          x: { log: true, min: 1e7, max: 1e13, ticks: [1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13], label: "Parameters N", name: "parameters", tick: decade, fmt: sci },
          y: { min: 1.8, max: 4.2, ticks: [2, 2.5, 3, 3.5, 4], label: "Final loss (nats per token)", fmt: v => v.toFixed(3), tick: v => v.toFixed(1) },
          series: [
            { name: "Loss at this budget", cls: "s1", f: x => chinLoss(x, c / 6 / x) },
            { name: "Optimum for each budget", cls: "s2", f: x => chinLoss(x, costOfBestN(x) / 6 / x) },
          ],
          extra: x => [["Tokens per parameter", num(c / 6 / x / x)]],
          dots: [{ x: N, y: chinLoss(N, D), cls: "s1", label: "optimum", dx: -7, dy: 13, anchor: "end" }],
          sample: [1e8, 1e9, 1e10, 1e11, 1e12],
        }],
        say: `The optimum is <b>${sci(N)} parameters on ${sci(D)} tokens</b>, or ${num(D / N)} tokens per parameter, for a loss of ${chinLoss(N, D).toFixed(2)}. `
          + `A model 10× larger gets only ${num(c / 6 / big / big)} tokens per parameter and ends at ${chinLoss(big, c / 6 / big).toFixed(2)}.`,
      };
    },
  };

  CHARTS.wsdsweep = {
    title: "WSD shares one run across every token budget",
    note: "Evenly spaced budgets for one model size, up to the longest run. Schematic schedules: 2% warmup, cosine decay to zero, and WSD with a linear decay over the last 10% of each budget. The saving counts only if WSD ends at the same loss as cosine for every budget.",
    controls: [{ key: "n", label: "Token budgets in the sweep", values: [2, 4, 6, 8], init: 4, fmt: String }],
    draw({ n }) {
      const budgets = range(1, n, 1).map(i => i / n), sum = (n + 1) / 2, warm = 0.02, rise = x => x / warm;
      const cosine = b => x => x > b ? null : x < warm ? rise(x) : (1 + Math.cos(Math.PI * (x - warm) / (b - warm))) / 2;
      // Drawn slightly past both ends, because the engine samples every 2px and would cut a steep line short; the plot clips what falls below 0.
      const branch = b => x => x > b + 0.01 || x < 0.9 * b - 0.01 ? null : Math.min(1, (b - x) / (0.1 * b));
      const shared = x => x > 0.9 ? null : Math.min(1, rise(x)), wsd = 0.9 + 0.1 * sum;
      const x = { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], label: "Tokens, as a share of the longest run", name: "of the longest run", fmt: v => `${Math.round(v * 100)}%`, step: 0.01 };
      const y = { min: 0, max: 1.05, ticks: [0, 0.5, 1], label: "Learning rate / peak", fmt: v => v.toFixed(2), tick: String };
      const sample = [0.1, 0.25, 0.5, 0.75, 0.9, 1], live = (from, v) => budgets.filter(b => v >= from * b && v <= b).length;
      return {
        plots: [{
          title: `Cosine: ${n} separate runs`, x, y, sample,
          series: budgets.map(b => ({ name: "Longest run", cls: "s1", f: cosine(b), hide: b < 1, unlisted: true })),
          extra: v => [["Runs training at this point", String(live(0, v))]],
        }, {
          title: `WSD: one shared run, ${n} decays`, x, y, sample,
          series: [{ name: "Shared run", cls: "s1", f: shared, tag: [0.9, 0, -7, "end"] }, ...budgets.map(b => ({ name: "Decay", cls: "s2", f: branch(b), hide: true }))],
          extra: v => [["Decays training at this point", String(live(0.9, v))]],
        }],
        say: `For <b>${n} budgets</b>, separate cosine runs train <b>${num(sum)}×</b> the tokens of the longest run. WSD trains <b>${num(wsd)}×</b>: 0.9× in the shared run and ${num(0.1 * sum)}× in the decays.`,
      };
    },
  };

  CHARTS.effdata = {
    title: "Each repeat of the data is worth less",
    note: "The formula above with <i>R</i><sub>D</sub>* = 15.4 and <i>R</i><sub>D</sub> = epochs − 1. <i>U</i> is the number of unique tokens. The value of one more pass is the slope of the curve, e<sup>−R<sub>D</sub>/R<sub>D</sub>*</sup>.",
    controls: [],
    draw() {
      const R = 15.4, eff = x => 1 + R * (1 - Math.exp(-(x - 1) / R));
      return {
        plots: [{
          x: { min: 1, max: 60, ticks: [1, 4, 16, 28, 40, 60], label: "Training length (epochs)", name: "epochs", fmt: v => String(Math.round(v)), step: 1 },
          y: { min: 0, max: 20, ticks: [0, 5, 10, 15, 20], label: "Data (multiples of the unique tokens U)", fmt: v => `${v.toFixed(1)} U`, tick: String },
          series: [
            { name: "Ceiling, 16.4 U", cls: "ref", f: () => 1 + R, hide: true, unlisted: true, tag: [60, 0, -7, "end"] },
            { name: "Same volume of fresh tokens", cls: "s2", f: x => x },
            { name: "Effective data", cls: "s1", f: eff },
          ],
          extra: x => [["Share of fresh data", `${Math.round(eff(x) / x * 100)}%`], ["Value of one more pass", `${Math.round(Math.exp(-(x - 1) / R) * 100)}%`]],
          sample: [1, 2, 4, 8, 16, 40, 60],
        }],
        say: `Four epochs keep <b>${Math.round(eff(4) / 4 * 100)}%</b> of the value of fresh data and 16 epochs keep <b>${Math.round(eff(16) / 16 * 100)}%</b>. By 40 epochs the total is ${eff(40).toFixed(1)} <i>U</i>, close to the most this corpus can give.`,
      };
    },
  };

  CHARTS.lifetime = {
    title: "The more you serve, the smaller the cheapest model",
    note: "The dot marks the cheapest model. Every point reaches the same loss, the best that Chinchilla's own 5.9×10²³ training FLOPs buy under the Besiroglu+ 2024 refit (constants in Lecture 9's IsoFLOP graph). For each <i>N</i>, <i>D</i> is solved from that fit; cost is 6<i>ND</i> + 2<i>ND</i><sub>inf</sub>. It counts FLOPs, not dollars or latency. High ratios extrapolate the fit, although Sardana &amp; Frankle 2023 find a 150M model still improving at 10,000 tokens per parameter. The <i>N</i> axis is logarithmic.",
    controls: [{ key: "T", label: "Tokens served over the model's life", values: [1, 3, 10, 30, 100, 300, 1000], init: 10, fmt: T => `${num(T)}T` }],
    draw({ T: served }) {
      const inf = served * 1e12, c = 6 * 70e9 * 1.4e12, N0 = bestN(c), target = chinLoss(N0, c / 6 / N0);
      // Tokens a model of size N needs to reach the target; none are enough below about 11B.
      const tokens = N => { const gap = target - FIT.E - FIT.A * Math.pow(N, -FIT.a); return gap > 0 ? Math.pow(FIT.B / gap, 1 / FIT.b) : null; };
      const whole = c + 2 * N0 * inf, part = g => N => { const D = tokens(N); return D == null ? null : g(N, D) / whole; };
      const total = part((N, D) => 6 * N * D + 2 * N * inf);
      const N = range(10.05, 11, 0.001).map(k => Math.pow(10, k)).reduce((a, b) => total(b) != null && total(b) < (total(a) ?? Infinity) ? b : a);
      const B = v => `${num(Number((v / 1e9).toPrecision(2)))}B`, T = v => `${num(Number((v / 1e12).toPrecision(2)))}T`;
      return {
        plots: [{
          x: { log: true, min: 1e10, max: 2e11, ticks: [1e10, 2e10, 5e10, 1e11, 2e11], label: "Parameters N", name: "parameters", fmt: B },
          y: { min: 0, max: 1.6, ticks: [0, 0.5, 1, 1.5], label: "Compute (training-optimal design's total = 1)", fmt: v => v.toFixed(2), tick: String },
          series: [
            { name: "Training", cls: "s2", f: part((N, D) => 6 * N * D) },
            { name: "Serving", cls: "s3", f: part(N => 2 * N * inf) },
            { name: "Total", cls: "s1", f: total },
          ],
          extra: N => { const D = tokens(N); return [["Tokens per parameter", D == null ? "–" : num(D / N)]]; },
          mark: { x: N0, label: `Training-optimal, ${B(N0)}` },
          dots: [{ x: N, y: total(N), cls: "s1" }],
          sample: [1.5e10, 2e10, 3e10, 5e10, 7e10, 1e11, 2e11],
        }],
        say: `Serving ${num(served)}T tokens, the cheapest model has <b>${B(N)} parameters</b> and trains on ${T(tokens(N))} tokens, or <b>${num(Number((tokens(N) / N).toPrecision(2)))} per parameter</b>. `
          + `Over its life it uses ${Math.round((1 - total(N)) * 100)}% less compute than the training-optimal ${B(N0)} model at ${Math.round(c / 6 / N0 / N0)} per parameter.`,
      };
    },
  };
})();
