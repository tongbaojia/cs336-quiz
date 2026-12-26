/* CS336 Companion — graphs for Basics (lectures 1–4). Format: assets/charts.js. */
(function () {
  "use strict";
  const { CHARTS, num, sci, pow10, pct, minus, range } = window.CS336.chartKit;

  // Lecture 1's BPE loop, run on the Gettysburg Address (Bliss copy) after a GPT-2-style split into words.
  const TEXT = "Four score and seven years ago our fathers brought forth on this continent, a new nation, conceived in Liberty, and dedicated to the proposition that "
    + "all men are created equal. Now we are engaged in a great civil war, testing whether that nation, or any nation so conceived and so dedicated, can "
    + "long endure. We are met on a great battle-field of that war. We have come to dedicate a portion of that field, as a final resting place for those who "
    + "here gave their lives that that nation might live. It is altogether fitting and proper that we should do this. But, in a larger sense, we can not "
    + "dedicate -- we can not consecrate -- we can not hallow -- this ground. The brave men, living and dead, who struggled here, have consecrated it, far "
    + "above our poor power to add or detract. The world will little note, nor long remember what we say here, but it can never forget what they did here. "
    + "It is for us the living, rather, to be dedicated here to the unfinished work which they who fought here have thus far so nobly advanced. It is rather "
    + "for us to be here dedicated to the great task remaining before us -- that from these honored dead we take increased devotion to that cause for which "
    + "they gave the last full measure of devotion -- that we here highly resolve that these dead shall not have died in vain -- that this nation, under "
    + "God, shall have a new birth of freedom -- and that government of the people, by the people, for the people, shall not perish from the earth.";
  function trainBpe() {
    let words = TEXT.match(/ ?[A-Za-z]+| ?[^A-Za-z\s]+/g).map(w => [...w]);
    const steps = [];
    for (let pair = "", saved = 0; ;) {
      steps.push({ pair, saved, tokens: words.flat().length, open: words.slice(0, 6).flat().join("|") });
      const counts = new Map();
      words.forEach(w => w.slice(1).forEach((c, i) => { const k = w[i] + "\n" + c; counts.set(k, (counts.get(k) || 0) + 1); }));
      const [best, n] = [...counts].reduce((a, b) => b[1] > a[1] ? b : a);
      if (n < 2) return steps;
      const [x, y] = best.split("\n");
      words = words.map(w => {
        const out = [];
        for (let i = 0; i < w.length; i++) out.push(w[i] === x && w[i + 1] === y ? x + w[++i] : w[i]);
        return out;
      });
      pair = x + y; saved = steps[steps.length - 1].tokens - words.flat().length;
    }
  }
  let bpe = null;

  CHARTS.bpemerges = {
    title: "BPE merges bring diminishing returns",
    note: "The loop above, run in your browser on the Gettysburg Address (1,473 bytes), after first splitting it into words much as GPT-2 does. The text is tiny and the ratio is measured on the training text itself, so read the shape, not the values: real vocabularies learn tens of thousands of merges from far more text.",
    controls: [{ key: "m", label: "Merges learned", values: range(0, 150, 5), init: 50, fmt: num }],
    draw({ m }) {
      bpe = bpe || trainBpe();
      const at = v => bpe[Math.round(v)], s = at(m), quote = p => `“${p.replace(" ", "␣")}”`;
      return {
        plots: [{
          x: { min: 0, max: 150, ticks: [0, 50, 100, 150], label: "Merges learned", name: "merges", fmt: v => num(Math.round(v)), step: 1 },
          y: { min: 0, max: 1600, ticks: [0, 500, 1000, 1500], label: "Tokens in the text", fmt: num },
          series: [{ name: "Tokens", cls: "s1", f: v => at(v).tokens }],
          extra: v => [["Vocabulary", num(256 + Math.round(v))], ["Bytes per token", (TEXT.length / at(v).tokens).toFixed(2)], ["Tokens saved by this merge", String(at(v).saved)]],
          dots: [{ x: m, y: s.tokens, cls: "s1" }],
          sample: [0, 1, 10, 25, 50, 100, 150],
        }],
        say: (m ? `After <b>${m} merges</b> the text is <b>${num(s.tokens)} tokens</b>, ${(TEXT.length / s.tokens).toFixed(2)} bytes each. The latest merge made ${quote(s.pair)} and saved ${s.saved} tokens; the first saved ${bpe[1].saved}. The opening is now `
          : `With <b>no merges</b> every byte is a token: <b>${num(s.tokens)} tokens</b> for ${num(TEXT.length)} bytes. The opening is `) + `<code>${s.open}</code>`,
      };
    },
  };

  // Smallest subnormal, smallest normal and largest value. fp8: Micikevicius et al. 2022, Table 1.
  const FORMATS = [
    ["float32", 2 ** -149, 2 ** -126, 2 ** 128 * (1 - 2 ** -24)], ["bfloat16", 2 ** -133, 2 ** -126, 2 ** 128 * (1 - 2 ** -8)],
    ["float16", 2 ** -24, 2 ** -14, 65504], ["E5M2", 2 ** -16, 2 ** -14, 57344], ["E4M3", 2 ** -9, 2 ** -6, 448],
  ];

  const power = e => e === 0 || e === 1 ? String(10 ** e) : pow10(e);

  CHARTS.dtyperange = {
    title: "Which formats can hold this number?",
    note: "Positive values, log scale. Gray: subnormals, which reach closer to zero but lose precision on the way. A value under half the smallest subnormal rounds to 0. E5M2 and E4M3 are the fp8 formats; limits from Micikevicius et al. 2022, Table 1.",
    controls: [{ key: "e", label: "Value", values: range(-12, 6, 1), init: -5, fmt: power }],
    draw({ e }) {
      const v = Math.pow(10, e), names = test => FORMATS.filter(test).map(r => `<b>${r[0]}</b>`);
      const list = a => a.length < 3 ? a.join(" and ") : `${a.slice(0, -1).join(", ")} and ${a[a.length - 1]}`;
      const zero = names(r => v < r[1] / 2), sub = names(r => v >= r[1] / 2 && v < r[2]), big = names(r => v > r[3]);
      const show = x => x < 0.001 || x >= 1e5 ? sci(x) : x.toLocaleString("en-US", { maximumSignificantDigits: 5 });
      const out = [
        zero.length && `rounds to zero in ${list(zero)}`, big.length && `is too large for ${list(big)}`,
        sub.length && `survives only as a low-precision subnormal in ${list(sub)}`,
      ].filter(Boolean);
      return {
        plots: [{
          x: { log: true, min: 1e-46, max: 1e40, ticks: [1e-40, 1e-20, 1, 1e20, 1e40], label: "Magnitude (log scale)", fmt: show, tick: x => x === 1 ? "1" : pow10(Math.round(Math.log10(x))) },
          stub: "dtype", mark: { x: v, label: power(e) },
          rows: FORMATS.map(([label, low, normal, max]) => ({
            label, value: `max ${show(max)}`,
            parts: [{ name: "Subnormal", cls: "ref", v: [low, normal] }, { name: "Normal", cls: "s1", v: [normal, max] }],
          })),
        }],
        say: out.length ? `${power(e)} ${out.join("; it ")}. float32 and bfloat16 hold it with room to spare on both sides.`
          : `${power(e)} is inside the normal range of <b>all five</b> formats.`,
      };
    },
  };

  CHARTS.traintime = {
    title: "How many H100s to finish on time?",
    note: "Time = 6<i>ND</i> / (GPUs × 989.5 TFLOP/s × MFU). Assumes MFU stays the same as GPUs are added, which is optimistic. Both axes are logarithmic.",
    controls: [
      { key: "N", label: "Parameters N", values: [1, 3, 8, 13, 34, 70, 175, 405], init: 70, fmt: v => `${v}B` },
      { key: "D", label: "Training tokens D", values: [1, 2, 5, 10, 15, 30], init: 15, fmt: v => `${v}T` },
      { key: "T", label: "Deadline", values: [7, 14, 30, 60, 90, 180, 365], init: 90, fmt: v => `${v} days` },
    ],
    draw({ N, D, T }) {
      const flops = 6 * N * 1e9 * D * 1e12, days = (g, mfu) => flops / (g * 989.5e12 * mfu) / 86400;
      const need = mfu => Math.ceil(days(T, mfu)), G = need(0.5), low = need(0.25), gpus = g => `${g.toLocaleString("en-US")} ${g === 1 ? "GPU" : "GPUs"}`;
      return {
        plots: [{
          x: { log: true, min: 1, max: 1e6, ticks: [1, 10, 100, 1000, 1e4, 1e5, 1e6], label: "H100 GPUs", name: "GPUs", fmt: v => num(Math.round(v)), tick: v => v < 1e4 ? num(v) : pow10(Math.round(Math.log10(v))) },
          y: { log: true, min: 1, max: 1000, ticks: [1, 7, 30, 90, 365], label: "Training time (days)", fmt: v => `${num(v)} days`, tick: String },
          series: [{ name: "MFU 0.5", cls: "s1", f: g => days(g, 0.5) }, { name: "MFU 0.25", cls: "s2", f: g => days(g, 0.25) }],
          mark: { x: G, label: gpus(G) },
          dots: [{ x: G, y: days(G, 0.5), cls: "s1" }],
          sample: [8, 64, 512, 1024, 4096, 16384, 131072],
        }],
        say: `${N}B parameters on ${D}T tokens take <b>${sci(flops)} FLOPs</b>. Finishing within ${T} days needs <b>${gpus(G)}</b> at MFU 0.5, or ${gpus(low)} at MFU 0.25.`,
      };
    },
  };

  CHARTS.trainmem = {
    title: "Where the training bytes go",
    note: "Adam, before activations. The two moments take 4 bytes each. The 12-byte version is the Spring 2026 count, which has no master copy. Inference also needs a KV cache, not shown.",
    controls: [],
    draw() {
      const row = (label, w, g, adam, master) => ({ label, parts: [
        { name: "Weights", cls: "s1", v: w }, { name: "Gradients", cls: "s2", v: g }, { name: "Adam m + v", cls: "s3", v: adam }, { name: "fp32 master copy", cls: "ref", v: master },
      ].filter(q => q.v) });
      return {
        plots: [{
          x: { min: 0, max: 16, ticks: [0, 4, 8, 12, 16], label: "Bytes per parameter", fmt: v => `${num(v)} B`, tick: String },
          stub: "Setup",
          rows: [row("All fp32", 4, 4, 8, 0), row("Mixed precision", 2, 2, 8, 4), row("No master copy", 2, 2, 8, 0), row("Inference, bf16", 2, 0, 0, 0)],
        }],
        say: "Mixed precision saves 4 bytes on weights and gradients, then spends them on the fp32 master copy. Adam's moments are <b>half of the 16 bytes</b> either way. Serving the same model in bf16 needs only the <b>2-byte</b> weights.",
      };
    },
  };

  // Gaussian CDF, by the Abramowitz and Stegun 7.1.26 approximation (error below 1.5e-7).
  const phi = x => {
    const z = Math.abs(x) / Math.SQRT2, t = 1 / (1 + 0.3275911 * z);
    const erf = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-z * z);
    return (1 + Math.sign(x) * erf) / 2;
  };
  const sigmoid = x => 1 / (1 + Math.exp(-x));

  CHARTS.activations = {
    title: "Three activations, nearly one shape",
    note: "Exact definitions: ReLU is max(0, <i>z</i>), GELU is <i>z</i> Φ(<i>z</i>), SiLU (Swish) is <i>z</i> σ(<i>z</i>).",
    controls: [{ key: "show", label: "Show", choice: true, values: ["value", "slope"], init: "value", fmt: v => v === "value" ? "Output" : "Gradient" }],
    draw({ show }) {
      const slope = show === "slope";
      const relu = z => slope ? +(z > 0) : Math.max(0, z);
      const gelu = z => slope ? phi(z) + z * Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI) : z * phi(z);
      const silu = z => slope ? sigmoid(z) * (1 + z * (1 - sigmoid(z))) : z * sigmoid(z);
      return {
        plots: [{
          x: { min: -5, max: 3, ticks: range(-5, 3, 1), label: "Input z", name: "input", fmt: v => minus(v.toFixed(2)), tick: minus, step: 0.05 },
          y: slope ? { min: -0.25, max: 1.25, ticks: [0, 0.5, 1], label: "Gradient with respect to z", fmt: v => minus(v.toFixed(3)), tick: String }
            : { min: -0.5, max: 3, ticks: [0, 1, 2, 3], label: "Output", fmt: v => minus(v.toFixed(3)), tick: String },
          series: [{ name: "ReLU", cls: "ref", f: relu }, { name: "GELU", cls: "s1", f: gelu }, { name: "SiLU / Swish", cls: "s2", f: silu }],
          sample: [-4, -2, -1, -0.5, 0.5, 1, 2],
        }],
        say: slope
          ? "ReLU passes <b>no gradient</b> for any negative input. GELU and SiLU still pass some just below zero, so a unit that is slightly off can recover."
          : "GELU and SiLU approach ReLU at both ends. In between they <b>dip below it</b>, reaching −0.17 near z = −0.75 for GELU and −0.28 near z = −1.28 for SiLU.",
      };
    },
  };

  CHARTS.ropefix = {
    title: "What each long-context fix does to RoPE's rotations",
    note: "<i>d</i><sub>head</sub> = 128, base 10⁴, trained on 4,096 tokens; log scale. Formulas from <a href=\"https://arxiv.org/abs/2309.00071\">Peng et al. 2023</a>, where <i>s</i> is the stretch: NTK-aware uses base · <i>s</i><sup><i>d</i>/(<i>d</i>−2)</sup>; YaRN is drawn as its NTK-by-parts step with α = 1, β = 32, without the extra softmax temperature.",
    controls: [
      { key: "s", label: "Context", values: [2, 4, 8, 16, 32], init: 8, fmt: s => `${(4096 * s).toLocaleString("en-US")} tokens` },
      { key: "fix", label: "Fix", choice: true, values: ["pi", "ntk", "yarn"], init: "yarn", fmt: v => ({ pi: "Interpolate positions", ntk: "NTK-aware base", yarn: "YaRN" })[v] },
    ],
    draw({ s, fix }) {
      const T0 = 4096, turns = (T, base, k) => T * Math.pow(base, -k / 64) / (2 * Math.PI), old = k => turns(T0, 1e4, k);
      const raised = 1e4 * Math.pow(s, 128 / 126), keep = k => Math.min(1, Math.max(0, (old(k) - 1) / 31));
      const fixed = {
        pi: old, ntk: k => turns(T0 * s, raised, k), yarn: k => old(k) * (1 - keep(k) + keep(k) * s),
      }[fix];
      const pairs = range(0, 63, 1), partial = pairs.filter(k => old(k) < 1).length, same = pairs.filter(k => old(k) > 32).length;
      const name = { pi: "Interpolated", ntk: "NTK-aware", yarn: "YaRN" }[fix];
      const say = {
        pi: `<b>Position interpolation</b> puts every pair back on its trained range, but it also slows the fast pairs ${s}×, which blurs the order of neighboring tokens.`,
        ntk: `<b>NTK-aware scaling</b> raises the base to about ${num(Math.round(raised))}: the fastest pair is untouched, the slowest is slowed ${s}×, and the pairs between are slowed partway, so some still overshoot.`,
        yarn: `<b>YaRN</b> leaves the ${same} fastest pairs alone, slows those ${partial} by the full ${s}×, and blends in between.`,
      }[fix];
      return {
        plots: [{
          x: { min: 0, max: 63, ticks: [0, 16, 32, 48, 63], label: "Coordinate pair k (fast to slow)", name: "", fmt: v => `Pair ${Math.round(v)}`, tick: String, step: 1 },
          y: { log: true, min: 0.05, max: 1e5, ticks: [0.1, 1, 10, 100, 1000, 1e4], label: "Full turns by the last position", fmt: num, tick: v => v < 1e4 ? num(v) : "10⁴" },
          series: [
            { name: "Trained context", cls: "ref", f: old }, { name: "Longer, no fix", cls: "s1", f: k => old(k) * s }, { name, cls: "s2", f: fixed },
          ],
          mark: { x: 64 * Math.log10(T0 / (2 * Math.PI)) / 4, label: "under one turn in training →" },
          sample: [0, 8, 16, 24, 32, 40, 48, 56, 63],
        }],
        say: `In training, the slowest <b>${partial} of 64 pairs</b> never finish a turn, so ${s === 8 ? "an" : "a"} ${s}× longer context sends them to angles they never saw. ${say}`,
      };
    },
  };

  // Total and active parameters, in billions.
  const MOES = [
    ["OLMoE", 6.9, 1.3], ["Qwen1.5-MoE", 14.3, 2.7], ["DeepSeekMoE", 16, 2.8], ["Mixtral 8×7B", 47, 13],
    ["DBRX", 132, 36], ["DeepSeek-V2", 236, 21], ["Llama 4 Maverick", 400, 17], ["DeepSeek-V3", 671, 37],
  ];

  CHARTS.moeactive = {
    title: "MoE models store far more than each token uses",
    note: "Log scale, so equal gaps are equal ratios. Whole-model counts as published by each team: <a href=\"https://arxiv.org/abs/2409.02060\">OLMoE</a>, <a href=\"https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B\">Qwen</a>, <a href=\"https://arxiv.org/abs/2401.06066\">DeepSeekMoE</a>, <a href=\"https://www.databricks.com/blog/introducing-dbrx-new-state-art-open-llm\">DBRX</a>, <a href=\"https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md\">Llama 4</a>; the rest as in this lecture.",
    controls: [],
    draw: () => ({
      plots: [{
        x: { log: true, min: 1, max: 1000, ticks: [1, 10, 100, 1000], label: "Parameters (billions)", fmt: v => `${num(v)}B`, tick: num },
        stub: "Model",
        rows: MOES.map(([label, total, active]) => ({
          label, value: `${Math.round(active / total * 100)}% active`,
          parts: [{ name: "Active per token", cls: "s1", v: active }, { name: "Total stored", cls: "s2", v: total }],
        })),
      }],
      say: "The five smaller models use <b>18–28%</b> of their weights on each token; the three largest use <b>under 10%</b>. DeepSeek-V3 stores 14× as many parameters as Mixtral but runs only 2.8× as many per token.",
    }),
  };

  CHARTS.capacity = {
    title: "Even an unbiased router drops tokens",
    note: "A toy model: every token picks experts independently, at random and with equal odds, so with many experts the load on each is close to Poisson. A token sent to two experts counts twice. Real routers favor some experts and send similar tokens to the same ones, so they drop more. Capacity factor 1 means exactly enough slots in total.",
    controls: [{ key: "mean", label: "Average tokens per expert", values: [4, 8, 16, 32, 64, 128, 256, 512, 1024], init: 32, fmt: num }],
    draw({ mean }) {
      // tail[m] = P(load >= m); the expected overflow past capacity c is E[max(0, load - c)].
      const p = [], tail = [], top = mean * 2 + 60;
      for (let i = 0, log = -mean; i <= top; i++, log += Math.log(mean / i)) p[i] = Math.exp(log);
      for (let i = top, sum = 0; i >= 0; i--) tail[i] = sum += p[i];
      const over = c => mean * tail[Math.floor(c)] - c * tail[Math.floor(c) + 1];
      const drop = f => over(f * mean) / mean, idle = f => 1 - (1 - drop(f)) / f;
      const small = v => v < 0.0005 ? "under 0.1%" : pct(v);
      return {
        plots: [{
          x: { min: 0.5, max: 2, ticks: [0.5, 1, 1.5, 2], label: "Capacity factor", name: "capacity factor", fmt: v => v.toFixed(2), tick: String, step: 0.05 },
          y: { min: 0, max: 0.6, ticks: [0, 0.2, 0.4, 0.6], label: "Share", fmt: small, tick: v => `${Math.round(v * 100)}%` },
          series: [{ name: "Tokens dropped", cls: "s1", f: drop }, { name: "Expert slots left empty", cls: "s2", f: idle }],
          sample: [0.5, 0.75, 1, 1.25, 1.5, 2],
        }],
        say: `With ${num(mean)} tokens per expert on average, capacity factor 1 drops <b>${small(drop(1))}</b> of tokens through chance alone. Raising it to 1.25 cuts that to <b>${small(drop(1.25))}</b> and leaves <b>${small(idle(1.25))}</b> of the slots empty.`,
      };
    },
  };
})();
