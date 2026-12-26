/* CS336 Companion — graphs for Evaluation and data (lectures 12–14). Format: assets/charts.js. */
(function () {
  "use strict";
  const { CHARTS, num, pow10, pct, range } = window.CS336.chartKit;

  CHARTS.elovotes = {
    title: "Small Elo gaps are nearly coin flips",
    note: "Win probability is the Elo formula above. Votes needed is the number of head-to-head votes <i>n</i> at which the expected win rate <i>p</i> clears the 95% margin around a tie, <i>p</i> − 0.5 = 0.98/√<i>n</i>. At that count a real gap still tests as significant only about half the time. Votes are treated as independent, ties are ignored, and the result is rough above 200 points, where a handful of votes is enough. The Arena also learns from each model's votes against others, so it can need fewer.",
    controls: [],
    draw() {
      const win = g => 1 / (1 + Math.pow(10, -g / 400)), votes = g => Math.pow(0.98 / (win(g) - 0.5), 2);
      const x = { min: 0, max: 400, ticks: [0, 100, 200, 300, 400], label: "Rating gap (Elo points)", name: "points", fmt: num, tick: String, step: 5 };
      const sample = [10, 20, 50, 100, 200, 400];
      const about = g => num(Number(votes(g).toPrecision(2)));
      return {
        plots: [
          { title: "How often the stronger model wins", x, sample,
            y: { min: 0.5, max: 1, ticks: [0.5, 0.6, 0.7, 0.8, 0.9, 1], label: "Win probability", fmt: pct },
            series: [{ name: "Win probability", cls: "s1", f: win }] },
          { title: "Votes needed to rule out a tie", x, sample,
            y: { log: true, min: 1, max: 1e5, ticks: [1, 10, 100, 1e3, 1e4, 1e5], label: "Head-to-head votes (log scale)", fmt: v => num(Math.ceil(v)), tick: v => v >= 1000 ? `${v / 1000}k` : String(v) },
            series: [{ name: "Votes", cls: "s2", f: g => g < 2.2 ? null : votes(g) }],
            dots: [10, 100].map(g => ({ x: g, y: votes(g), cls: "s2", label: `${about(g)} votes at ${g} points`, dx: 9, dy: -7, anchor: "start" })) },
        ],
        say: `A 100-point gap reaches the edge of the 95% margin at about <b>${about(100)} votes</b>. At 10 points the stronger model wins only ${pct(win(10))} of the time, and the same test takes about <b>${about(10)}</b>. A gap ten times smaller needs about a hundred times the votes.`,
      };
    },
  };

  CHARTS.evalmargin = {
    title: "How much of a benchmark score is sampling noise?",
    note: "The normal approximation above, treating the questions as independent draws, each answered once. Test-set sizes: GSM8K as given in this lecture; <a href='https://arxiv.org/abs/2601.11868'>Terminal-Bench 2.0</a> (89 tasks); MMLU from <a href='https://arxiv.org/abs/2009.03300'>Hendrycks et al. (2021)</a>. The accuracy is the slider's, not a reported result.",
    controls: [{ key: "a", label: "Accuracy", values: [50, 60, 70, 80, 90, 95], init: 70, fmt: v => `${v}%` }],
    draw({ a }) {
      const p = a / 100, margin = n => 196 * Math.sqrt(p * (1 - p) / n), pts = v => v.toFixed(1);
      const dot = (n, label, dx, dy, anchor) => ({ x: n, y: margin(n), cls: "s1", label, dx, dy, anchor });
      return {
        plots: [{
          x: { log: true, min: 50, max: 1e5, ticks: [100, 1000, 1e4, 1e5], label: "Questions in the test set (log scale)", name: "questions", fmt: v => num(Math.round(v)), tick: num },
          y: { min: 0, max: 15, ticks: [0, 5, 10, 15], label: "95% margin (± percentage points)", fmt: v => `±${pts(v)}`, tick: String },
          series: [{ name: "Margin", cls: "s1", f: margin }],
          dots: [dot(89, "Terminal-Bench 2.0", 10, -4, "start"), dot(1319, "GSM8K", 4, -11, "start"), dot(14079, "MMLU", 0, -12, "middle")],
          sample: [89, 200, 500, 1319, 5000, 14079],
        }],
        say: `At ${a}% accuracy the margin is <b>±${pts(margin(89))} points</b> on Terminal-Bench 2.0's 89 tasks, <b>±${pts(margin(1319))}</b> on GSM8K's 1,319 problems and <b>±${pts(margin(14079))}</b> on MMLU's 14,079 questions. Halving any of them takes four times as many questions.`,
      };
    },
  };

  CHARTS.voting = {
    title: "When does voting over samples help?",
    note: "A toy problem with one right answer and independent samples that are each right with probability <i>p</i>. Pass@<i>k</i> is 1 − (1 − <i>p</i>)<sup><i>k</i></sup>, which is also best-of-<i>k</i> with a perfect verifier. If all wrong samples give the same answer, the vote needs a majority; if every wrong sample gives a different answer, two right ones win it, and ties are broken at random. Real errors fall between the two. Odd <i>k</i> only.",
    controls: [
      { key: "a", label: "Chance one sample is right", values: range(10, 90, 10), init: 30, fmt: v => `${v}%` },
      { key: "wrong", label: "Wrong samples", choice: true, values: ["same", "scatter"], init: "scatter", fmt: v => v === "same" ? "All give one wrong answer" : "All give different answers" },
    ],
    draw({ a, wrong }) {
      const p = a / 100, any = k => 1 - Math.pow(1 - p, k);
      const majority = k => {
        let term = Math.pow(1 - p, k), sum = 0;
        for (let i = 0; i <= k; i++) { if (i > k / 2) sum += term; term *= (k - i) / (i + 1) * p / (1 - p); }
        return sum;
      };
      // With one right sample among k distinct answers, the vote is a k-way tie broken at random.
      const plurality = k => any(k) - (k - 1) * p * Math.pow(1 - p, k - 1);
      const vote = wrong === "same" ? majority : plurality;
      const joined = f => x => { const k = Math.min(19, 2 * Math.floor((x - 1) / 2) + 1), t = (x - k) / 2; return f(k) + t * (f(k + 2) - f(k)); };
      const at = vote(11), effect = wrong === "same" && a === 50 ? "leaves that at" : at > p ? "raises that to" : "lowers that to";
      return {
        plots: [{
          x: { min: 1, max: 21, ticks: [1, 5, 9, 13, 17, 21], label: "Samples per problem k", name: "samples", fmt: String, at: range(1, 21, 2) },
          y: { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], label: "Chance the problem counts as solved", fmt: pct },
          series: [
            { name: "One sample (pass@1)", cls: "ref", f: () => p },
            { name: "Any sample correct (pass@k)", cls: "s1", f: joined(any) },
            { name: "Most common answer (vote)", cls: "s2", f: joined(vote) },
          ],
          sample: [1, 3, 5, 11, 21],
        }],
        say: `One sample is right <b>${a}%</b> of the time. Voting over 11 samples ${effect} <b>${pct(at)}</b>, while pass@11 is ${pct(any(11))}. `
          + (wrong === "scatter" ? "Scattered errors never outvote the right answer once it appears twice."
            : a > 50 ? "The right answer is the most common one, so voting helps." : a === 50 ? "Right and wrong are equally common, so voting settles nothing." : "The wrong answer is the most common one, so more votes only confirm it."),
      };
    },
  };

  // Token counts in billions.
  CHARTS.corpora = {
    title: "Open corpora, and what they were cut from",
    note: "Log scale: each gridline is 10×. Token counts from each corpus's paper, with two exceptions. C4's are from <a href='https://arxiv.org/abs/2104.08758'>Dodge et al. (2021)</a>; its raw size counts only the pages identified as English. The Pile's 275B is the course lecture's estimate from 825 GB; the Dolma paper counts 387B. Raw sizes are drawn only for C4 and DCLM. The last two corpora are described at the end of this section; 1.9T of Nemotron-CC is synthetic. Tokenizers differ, so small ratios mean little.",
    controls: [],
    draw() {
      const size = b => b >= 1000 ? `${num(b / 1000)}T` : `${num(b)}B`;
      const out = v => ({ name: "Released", cls: "s1", v }), raw = v => ({ name: "Raw text before filtering", cls: "ref", v });
      return {
        plots: [{
          x: { log: true, min: 100, max: 1e6, ticks: [100, 1e3, 1e4, 1e5, 1e6], label: "Tokens (log scale)", fmt: size },
          stub: "Corpus",
          rows: [
            { label: "C4, 2019", parts: [out(156), raw(1400)], value: "156B of 1.4T" },
            { label: "The Pile, 2021", parts: [out(275)] },
            { label: "RefinedWeb, 2023", parts: [out(600), { name: "Full set, not released", cls: "s2", v: 5000 }], value: "600B of 5T" },
            { label: "Dolma, 2024", parts: [out(3000)] },
            { label: "FineWeb, 2024", parts: [out(15000)] },
            { label: "DCLM-baseline, 2024", parts: [out(3800), raw(240000)], value: "3.8T of 240T" },
            { label: "Nemotron-CC, 2024", parts: [out(6300)] },
          ],
        }],
        say: `C4 kept about <b>${Math.round(156 / 14)}%</b> of the English text in its snapshot; DCLM kept <b>${pct(3.8 / 240)}</b> of its pool. The two are not directly comparable: DCLM's pool holds every language, and its English filter alone removes about half of the documents.`,
      };
    },
  };

  CHARTS.stackfunnel = {
    title: "What survives in The Stack",
    note: "Counts from <a href='https://arxiv.org/abs/2211.15533'>Kocetkov et al. (2022)</a>. The file counts cover everything cloned; the sizes cover the 30 languages in the paper's Table 3, already without exact duplicates.",
    controls: [],
    draw() {
      const row = (label, v) => ({ label, parts: [{ name: "Kept", cls: "s1", v }] });
      return {
        plots: [
          { title: "Exact duplicates, all files", stub: "Stage",
            x: { min: 0, max: 60, ticks: [0, 20, 40, 60], label: "Files (billions)", fmt: v => `${v}B`, tick: String },
            rows: [row("Cloned", 51.76), row("Unique", 5.28)] },
          { title: "License and near-duplicates, 30 languages", stub: "Stage",
            x: { min: 0, max: 30, ticks: [0, 10, 20, 30], label: "Code (TB)", fmt: v => `${v} TB`, tick: String },
            rows: [row("Any license", 29.6), row("Permissive", 3.1), row("Near-dedup", 1.45)] },
        ],
        say: `About <b>nine tenths</b> of the files are exact copies. The license filter then removes about <b>nine tenths</b> of the bytes, and near-dedup takes out more than half of what is left.`,
      };
    },
  };

  CHARTS.bloom = {
    title: "Too many hashes fill the filter",
    note: "The asymptotic formulas above, for whole numbers of hash functions: false positives (1 − e<sup>−<i>kn</i>/<i>m</i></sup>)<sup><i>k</i></sup>, bits set 1 − e<sup>−<i>kn</i>/<i>m</i></sup>.",
    controls: [{ key: "c", label: "Bits per item m/n", values: [4, 6, 8, 10, 12, 16, 20, 24], init: 16, fmt: String }],
    draw({ c }) {
      const fill = k => 1 - Math.exp(-k / c), f = k => Math.pow(fill(k), k);
      const rate = v => `${num(Number((v * 100).toPrecision(2)))}%`;
      const ks = range(1, 40, 1), best = ks.reduce((a, k) => f(k) < f(a) ? k : a);
      const x = { min: 1, max: 40, ticks: [1, 10, 20, 30, 40], label: "Hash functions k", name: "hashes", fmt: String, at: ks };
      const sample = [...new Set([1, 5, best, 10, 20, 40])].sort((a, b) => a - b);
      return {
        plots: [
          { title: "False-positive rate", x, sample,
            y: { log: true, min: 1e-6, max: 1, ticks: [1e-6, 1e-4, 1e-2, 1], label: "Chance a new item looks seen (log scale)", fmt: rate, tick: v => v === 1 ? "1" : pow10(Math.round(Math.log10(v))) },
            series: [{ name: "False positives", cls: "s1", f }],
            dots: [{ x: best, y: f(best), cls: "s1", label: `best k = ${best}`, dx: 0, dy: 20, anchor: "middle" }] },
          { title: "How full the array is", x, sample,
            y: { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], label: "Share of bits set", fmt: pct },
            series: [{ name: "Bits set", cls: "s2", f: fill }],
            dots: [{ x: best, y: fill(best), cls: "s2", label: `${pct(fill(best))} at best k`, dx: 9, dy: 14, anchor: "start" }] },
        ],
        say: `With ${c} bits per item the best choice is <b>${best} hashes</b>, for a false-positive rate of <b>${rate(f(best))}</b>. Doubling to ${2 * best} sets ${pct(fill(2 * best))} of the bits and raises the rate to ${rate(f(2 * best))}.`,
      };
    },
  };

  CHARTS.mixing = {
    title: "Flatter mixtures reread the small sources",
    note: "A toy pool of four sources. Weights follow the temperature formula above; τ = 3.33 is the value mT5 and XLM-R used, and τ = ∞ is an even split. UniMax follows Algorithm 1 of <a href='https://arxiv.org/abs/2304.09151'>Chung et al. (2023)</a>, with its cap set to one epoch. The epoch axis is logarithmic.",
    controls: [
      { key: "rule", label: "Mixing rule", choice: true, values: ["size", "temp", "even", "unimax"], init: "temp", fmt: v => ({ size: "By size (τ = 1)", temp: "τ = 3.33", even: "Even (τ = ∞)", unimax: "UniMax, 1 epoch" })[v] },
      { key: "T", label: "Training tokens", values: [100, 300, 1000, 3000, 10000], init: 3000, fmt: b => b >= 1000 ? `${b / 1000}T` : `${b}B` },
    ],
    draw({ rule, T }) {
      const N = [10, 100, 1000, 10000], names = ["10B source", "100B source", "1T source", "10T source"];
      const power = { size: 1, temp: 1 / 3.33, even: 0 }[rule];
      let share;
      if (rule === "unimax") {
        let left = T;
        share = N.map((n, i) => { const got = Math.min(n, left / (N.length - i)); left -= got; return got / T; });
      } else {
        const w = N.map(n => Math.pow(n, power)), sum = w.reduce((a, b) => a + b);
        share = w.map(v => v / sum);
      }
      const epochs = share.map((s, i) => s * T / N[i]), times = v => { const t = num(Number(v.toPrecision(2))); return `${t} ${t === "1" ? "epoch" : "epochs"}`; };
      return {
        plots: [
          { title: "Share of training", stub: "Source",
            x: { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], label: "Share of training tokens", fmt: pct },
            rows: names.map((label, i) => ({ label, parts: [{ name: "Share", cls: "s1", v: share[i] }] })) },
          { title: "Times each source is read", stub: "Source",
            x: { log: true, min: 0.001, max: 1000, ticks: [0.001, 0.01, 0.1, 1, 10, 100, 1000], label: "Epochs (log scale)", fmt: v => num(Number(v.toPrecision(2))), tick: String },
            mark: { x: 1, label: "one full pass" },
            rows: names.map((label, i) => ({ label, parts: [{ name: "Epochs", cls: "s2", v: epochs[i] }] })) },
        ],
        say: rule === "size" ? `Every source gets the same <b>${times(epochs[0])}</b>, but the 10B source is only <b>${pct(share[0])}</b> of training and the 10T source is ${pct(share[3])}.`
          : `The 10B source gets <b>${pct(share[0])}</b> of training, enough for <b>${times(epochs[0])}</b>; the 10T source gets ${pct(share[3])}, or ${times(epochs[3])}.`
            + (rule === "unimax" ? " The cap stops small sources from repeating; the tokens it saves go to the larger ones." : ""),
      };
    },
  };

  CHARTS.lsh = {
    title: "Bands and rows turn similarity into a threshold",
    note: "The collision formula above. The gray curve is the setting from Lee et al. (2021), <i>b</i> = 450 and <i>r</i> = 20.",
    controls: [
      { key: "b", label: "Bands b", values: [1, 2, 5, 10, 20, 50, 100, 200, 450, 1000], init: 20, fmt: num },
      { key: "r", label: "Rows per band r", values: range(1, 40, 1), init: 5, fmt: num },
    ],
    draw({ b, r }) {
      const P = (s, bb, rr) => 1 - Math.pow(1 - Math.pow(s, rr), bb), t = Math.pow(1 / b, 1 / r);
      return {
        plots: [{
          x: { min: 0, max: 1, ticks: [0, 0.2, 0.4, 0.6, 0.8, 1], label: "Jaccard similarity s", name: "similarity", fmt: v => v.toFixed(2), tick: String, step: 0.01 },
          y: { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], label: "Chance the pair is flagged", fmt: pct },
          series: [
            { name: "Lee et al. (2021)", cls: "ref", f: s => P(s, 450, 20) },
            { name: "Your setting", cls: "s1", f: s => P(s, b, r) },
          ],
          mark: { x: t, label: `(1/b)^(1/r) = ${t.toFixed(2)}` },
          sample: [0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        }],
        say: `<b>${num(b * r)} ${b * r === 1 ? "hash" : "hashes"}</b> per document, with the threshold near <b>s = ${t.toFixed(2)}</b>. A pair at 0.8 is flagged ${pct(P(0.8, b, r))} of the time; a pair at 0.5, ${pct(P(0.5, b, r))}.`,
      };
    },
  };
})();
