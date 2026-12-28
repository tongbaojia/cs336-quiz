/* CS336 Companion — graphs for Alignment & Multimodality (lectures 15–17, 20). Format: assets/charts.js. */
(function () {
  "use strict";
  const { CHARTS, pct, signed, minus, range } = window.CS336.chartKit;
  const sigmoid = x => 1 / (1 + Math.exp(-x));

  CHARTS.leash = {
    title: "Loosen the leash and the reward model's mistake wins",
    note: "Toy prompt with three kinds of answer: typical (79% of reference samples, score 0), good (20%, score 1) and flawed (1%, score set by the slider). Probabilities are the exact optimum of the objective above, π<sub>ref</sub> × exp(<i>r</i>/β), normalized; the DPO section uses the same formula. Log scale for β.",
    controls: [{ key: "s", label: "Reward model's score for the flawed answer", values: range(0, 3, 0.5), init: 2, fmt: String }],
    draw({ s }) {
      const REF = { typical: 0.79, good: 0.2, flawed: 0.01 }, score = { typical: 0, good: 1, flawed: s };
      const p = (kind, b) => {
        const w = k => REF[k] * Math.exp(score[k] / b);
        return w(kind) / (w("typical") + w("good") + w("flawed"));
      };
      // The good answer is likeliest where its score equals the policy's mean reward.
      const best = s > 1 ? s / Math.log(REF.typical / (REF.flawed * (s - 1))) : null;
      const say = s > 1
        ? `The reward model scores the flawed answer ${s}, above the good answer's 1. The good answer peaks at <b>${pct(p("good", best))}</b> when β = ${best.toFixed(2)}. Below <b>β = ${((s - 1) / Math.log(REF.good / REF.flawed)).toFixed(2)}</b> the flawed one is more likely than the good one, although the reference produces it 1% of the time.`
        : s === 1 ? "The reward model scores the two answers the same, so β cannot separate them: the good answer stays <b>20 times</b> as likely as the flawed one, as in the reference policy."
          : `The reward model scores the flawed answer ${s}, below the good answer's 1. With the ranking right, a smaller β only helps: the good answer reaches <b>${pct(p("good", 0.1))}</b> at β = 0.1.`;
      return {
        plots: [{
          x: { log: true, min: 0.1, max: 10, ticks: [0.1, 0.3, 1, 3, 10], label: "β (smaller = looser leash)", name: "", fmt: v => `β = ${v.toFixed(2)}`, tick: String },
          y: { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], label: "Probability under the optimal policy", fmt: pct },
          series: [
            { name: "Typical answer", cls: "ref", f: b => p("typical", b) },
            { name: "Good answer", cls: "s1", f: b => p("good", b) },
            { name: "Flawed answer", cls: "s2", f: b => p("flawed", b) },
          ],
          mark: best && { x: best, label: "good answer peaks" },
          sample: [0.1, 0.2, 0.3, 0.5, 1, 3, 10],
        }],
        say,
      };
    },
  };

  CHARTS.dpopush = {
    title: "A small β keeps a pair pushing for longer",
    note: "The weight σ(<i>r̂<sub>l</sub></i> − <i>r̂<sub>w</sub></i>) from the gradient above; the gap on the axis is the code's <code>logr_w - logr_l</code>. The β in front of the gradient is left out, since it scales every pair alike. The DPO paper uses β = 0.1 by default and 0.5 for summarization, and includes 1 in a sweep.",
    controls: [],
    draw() {
      const line = (beta, cls) => ({ name: `β = ${beta}`, cls, f: gap => sigmoid(-beta * gap) });
      const done = beta => (Math.log(19) / beta).toFixed(0);
      return {
        plots: [{
          x: { min: -20, max: 40, ticks: [-20, -10, 0, 10, 20, 30, 40], label: "Log-ratio gap, chosen − rejected (nats)", name: "nats", fmt: v => minus(v.toFixed(0)), step: 1 },
          y: { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], label: "Gradient weight of the pair", fmt: v => v < 0.001 ? "<0.1%" : pct(v), tick: pct },
          series: [line(0.1, "s1"), line(0.5, "s2"), line(1, "s3")],
          sample: [-20, -10, 0, 5, 10, 20, 30, 40],
        }],
        say: `Before the weight falls to 5%, the policy must favor the chosen answer over the rejected one, relative to the reference, by <b>${done(1)} nats</b> at β = 1, ${done(0.5)} at β = 0.5 and <b>${done(0.1)} nats</b> at β = 0.1. It never reaches zero, so a pair always asks for a little more.`,
      };
    },
  };

  // Gao et al. 2023: gold score d(α − βd) for best-of-n and d(α − β log d) for RL, with d = √KL.
  // Dividing by the peak score and by d at the peak cancels both coefficients.
  // Best-of-n stops at 2.5: in their Figure 1a the earliest peak is at KL ≈ 4 and the data end at 10.
  const BON_END = 2.5;
  const goldBon = k => k > BON_END + 1e-9 ? null : 2 * Math.sqrt(k) - k;
  const goldRl = k => Math.sqrt(k) * (1 - Math.log(k) / 2);

  CHARTS.goodhart = {
    title: "Overshooting the peak costs more than stopping short",
    note: "Gao et al. (2023) fit the gold score as <i>d</i>(α − β log <i>d</i>) for RL and <i>d</i>(α − β<i>d</i>) for best-of-<i>n</i> (sample <i>n</i> answers, keep the one the reward model likes most), with <i>d</i> = √KL. Measured relative to its own peak, each curve loses its coefficients, so none are assumed here. The two peaks sit at different KLs: RL spends far more. The best-of-<i>n</i> line ends about where their data do. Log scale for KL, so equal factors are equal distances.",
    controls: [{ key: "k", label: "KL spent, relative to the peak", values: [0.2, 0.25, 0.4, 0.5, 1, 2, 2.5, 4, 5], init: 2.5, fmt: v => `${v}×` }],
    draw({ k }) {
      const share = v => `${Math.round(v * 100)}%`, bon = goldBon(Math.max(k, 1 / k)) != null;
      const at = (x, b) => `${b ? "<b>" : ""}${share(goldRl(x))}${b ? "</b>" : ""} of the best true gain with RL${bon ? ` and ${b ? "<b>" : ""}${share(goldBon(x))}${b ? "</b>" : ""} with best-of-n` : ""}`;
      return {
        plots: [{
          x: { log: true, min: 0.2, max: 5, ticks: [0.2, 0.5, 1, 2, 5], label: "KL from the initial policy ÷ KL at the peak", name: "the peak's KL", fmt: v => `${v.toFixed(2)}×`, tick: v => `${v}×` },
          y: { min: 0, max: 1.1, ticks: [0, 0.25, 0.5, 0.75, 1], label: "True (gold) gain, as a share of the best", fmt: share },
          series: [{ name: "RL", cls: "s1", f: goldRl }, { name: "Best-of-n sampling", cls: "s2", f: goldBon }],
          dots: [{ x: k, y: goldRl(k), cls: "s1" }, { x: k, y: goldBon(k), cls: "s2" }].filter(d => d.y != null),
          sample: [0.2, 0.4, 0.5, 1, 2, 2.5, 4, 5],
        }],
        say: k === 1 ? "At the peak both methods have <b>100%</b> of the true gain the reward model can deliver. The top is flat, so small misses on either side cost little."
          : k > 1 ? `Overshooting to <b>${k}×</b> the peak's KL leaves ${at(k, true)}. Stopping short by the same factor, at ${1 / k}×, leaves ${at(1 / k).replace(" of the best true gain", "")}.`
            : `Stopping short at <b>${k}×</b> the peak's KL leaves ${at(k, true)}. Overshooting by the same factor, to ${1 / k}×, leaves ${at(1 / k).replace(" of the best true gain", "")}.`,
      };
    },
  };

  CHARTS.grpostd = {
    title: "Dividing by the std favors lopsided prompts",
    note: "One prompt, 16 samples, reward 1 if correct and 0 if not. Height is the mean |advantage| over the group, scaled so that a half-solved prompt is 1 in both versions, which removes the overall scale that a learning rate would absorb. The std is the population std, as in the lecture's code.",
    controls: [{ key: "k", label: "Correct answers out of 16", values: range(0, 16, 1), init: 1, fmt: String }],
    draw({ k }) {
      const withStd = p => 2 * Math.sqrt(p * (1 - p)), meanOnly = p => 4 * p * (1 - p), p = k / 16;
      const std = Math.sqrt(p * (1 - p));
      const say = k === 0 || k === 16
        ? `With ${k === 0 ? "no" : "every"} answer correct, all rewards are equal, every advantage is 0 and the prompt teaches <b>nothing</b> in either version.`
        : `With <b>${k} of 16</b> correct, a right answer gets advantage ${signed((1 - p) / std)} with the std and ${signed(1 - p)} without it; a wrong one gets ${signed(-p / std)} and ${signed(-p)}. `
          + (k === 8 ? "This is the reference prompt, so both versions weigh it at 1." : `Relative to a half-solved prompt, dividing by the std gives this one <b>${(withStd(p) / meanOnly(p)).toFixed(2)}×</b> the weight it would otherwise have.`);
      return {
        plots: [{
          x: { min: 0, max: 16, ticks: [0, 4, 8, 12, 16], label: "Correct answers in the group of 16", name: "of 16 correct", fmt: String, step: 1 },
          y: { min: 0, max: 1.1, ticks: [0, 0.25, 0.5, 0.75, 1], label: "Weight relative to a half-solved prompt", fmt: v => v.toFixed(2) },
          series: [
            { name: "GRPO (divide by std)", cls: "s1", f: x => withStd(x / 16) },
            { name: "Dr. GRPO (mean only)", cls: "s2", f: x => meanOnly(x / 16) },
          ],
          dots: [{ x: k, y: withStd(p), cls: "s1" }, { x: k, y: meanOnly(p), cls: "s2" }],
          sample: [1, 2, 4, 8, 12, 14, 15],
        }],
        say,
      };
    },
  };

  CHARTS.kimilen = {
    title: "Past the midpoint, right and wrong pay the same for length",
    note: "Kimi k1.5's length reward (section 2.3.3 of the report). It is added to the accuracy reward with a weighting parameter, so this is one term of the total. If all lengths in a group are equal, it is 0.",
    controls: [],
    draw() {
      const right = x => 0.5 - x, wrong = x => Math.min(0, 0.5 - x);
      return {
        plots: [{
          x: { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], label: "Position in the group's length range", name: "of the range", fmt: v => `${Math.round(v * 100)}%`, tick: v => ({ 0: "shortest", 0.5: "midpoint", 1: "longest" })[v] || "", step: 0.05 },
          y: { min: -0.5, max: 0.5, ticks: [-0.5, -0.25, 0, 0.25, 0.5], label: "Length reward", fmt: signed, tick: v => v === 0 ? "0" : signed(v) },
          series: [{ name: "Correct answer", cls: "s1", f: right }, { name: "Incorrect answer", cls: "s2", f: wrong, dash: x => x > 0.5 }],
          sample: [0, 0.25, 0.5, 0.75, 1],
        }],
        say: "Only a <b>correct</b> answer earns a bonus for being short, up to +0.50. In the longer half the two lines <b>coincide</b>, so length costs both the same and only the accuracy reward still tells them apart.",
      };
    },
  };

  CHARTS.baselines = {
    title: "One baseline cannot fit both states",
    note: "The two states above, one logit each and both actions at probability ½, so ∇log π is ±½. The true gradient is then ½ in size for any <i>b</i>, and the noise is exactly |E[<i>R</i>] − <i>b</i>|/2. With unequal probabilities the best <i>b</i> is no longer E[<i>R</i>], and with more actions even the best one usually leaves some noise.",
    controls: [{ key: "b", label: "Baseline b, shared by both states", values: range(0, 12, 0.5), init: 0, fmt: String }],
    draw({ b }) {
      const sd = mean => x => Math.abs(mean - x) / 2;
      const noise = mean => b === mean ? "<b>zero</b>" : `<b>${sd(mean)(b) / 0.5}×</b> the true gradient`;
      return {
        plots: [{
          x: { min: 0, max: 12, ticks: [0, 2, 4, 6, 8, 10, 12], label: "Baseline b", name: "", fmt: v => `b = ${v}`, tick: String, step: 0.5 },
          y: { min: 0, max: 6, ticks: [0, 1, 2, 3, 4, 5, 6], label: "Noise (std) of a one-sample gradient", fmt: v => v.toFixed(2), tick: String },
          series: [
            { name: "Size of the true gradient", cls: "ref", f: () => 0.5 },
            { name: "s₁ (rewards 11 and 9)", cls: "s1", f: sd(10) },
            { name: "s₂ (rewards 0 and 2)", cls: "s2", f: sd(1) },
          ],
          dots: [{ x: b, y: sd(10)(b), cls: "s1" }, { x: b, y: sd(1)(b), cls: "s2" }],
          sample: [0, 1, 4, 5.5, 8, 10, 12],
        }],
        say: `${b === 0 ? "With no baseline" : `With b = ${b} everywhere`}, one sample's noise is ${sd(10)(b) === sd(1)(b) ? `${noise(1)} in both states` : `${noise(10)} in s<sub>1</sub> and ${noise(1)} in s<sub>2</sub>`}. No single value silences both; a baseline that depends on the state, 10 in s<sub>1</sub> and 1 in s<sub>2</sub>, does.`,
      };
    },
  };

  CHARTS.ppoclip = {
    title: "Where the clip stops the push",
    note: "The objective for a single token. Gray lines show the unclipped <i>r</i> × <i>Â</i>.",
    controls: [
      { key: "r", label: "Probability ratio r", values: range(0.05, 2, 0.05), init: 1.35, fmt: v => v.toFixed(2) },
      { key: "eps", label: "Clip range ε", values: [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3], init: 0.2, fmt: v => v.toFixed(2) },
    ],
    draw({ r, eps }) {
      const good = x => Math.min(x, 1 + eps), bad = x => Math.min(-x, -(1 - eps));
      const goodFlat = r > 1 + eps + 1e-9, badFlat = r < 1 - eps - 1e-9;
      return {
        plots: [{
          x: { min: 0, max: 2, ticks: [0, 0.5, 1, 1.5, 2], label: "Probability ratio r (new policy ÷ old)", name: "ratio", fmt: v => v.toFixed(2), tick: String, step: 0.01 },
          y: { min: -2, max: 2, ticks: [-2, -1, 0, 1, 2], label: "Objective (higher is better)", fmt: v => minus(v.toFixed(2)), tick: minus },
          series: [
            { name: "Unclipped", cls: "ref", f: x => x, hide: true },
            { name: "Unclipped", cls: "ref", f: x => -x, hide: true, unlisted: true },
            { name: "Good action (Â = +1)", cls: "s1", f: good },
            { name: "Bad action (Â = −1)", cls: "s2", f: bad },
          ],
          dots: [{ x: r, y: good(r), cls: "s1" }, { x: r, y: bad(r), cls: "s2" }],
          sample: [0.5, 0.7, 0.8, 1, 1.2, 1.3, 1.5],
        }],
        say: `At <b>r = ${r.toFixed(2)}</b>, the good action ${goodFlat ? "is past 1 + ε: its gradient is <b>zero</b>" : "still has a gradient <b>raising</b> its probability"}, and the bad action ${badFlat ? "is below 1 − ε: its gradient is <b>zero</b>" : "still has a gradient <b>lowering</b> its probability"}.`,
      };
    },
  };

  CHARTS.klest = {
    title: "k₃ keeps k₁'s average with far less spread",
    note: "Curves are the value from one sampled token. The dots are a toy with two tokens, A and B, where π<sub>θ</sub> gives each probability ½, so an estimator's average is the plain mean of its two dots, and its spread (std) is half the distance between their heights. For <i>r</i> ≫ 1, k<sub>3</sub> grows like <i>r</i>, so its advantage fades once the policies are far apart.",
    controls: [{ key: "q", label: "Reference probability of token A", values: range(0.1, 0.5, 0.1), init: 0.2, fmt: v => v.toFixed(2) }],
    draw({ q }) {
      const k1 = r => -Math.log(r), k2 = r => Math.log(r) ** 2 / 2, k3 = r => r - 1 - Math.log(r);
      const ra = q / 0.5, rb = (1 - q) / 0.5, mean = k => (k(ra) + k(rb)) / 2, sd = k => Math.abs(k(ra) - k(rb)) / 2, f3 = v => v.toFixed(3);
      const list = [["k₁ = −log r", "s1", k1], ["k₂ = ½(log r)²", "s2", k2], ["k₃ = r − 1 − log r", "s3", k3]];
      return {
        plots: [{
          x: { min: 0, max: 2, ticks: [0, 0.5, 1, 1.5, 2], label: "r = reference ÷ policy probability of the token", name: "", fmt: v => `r = ${v.toFixed(2)}`, tick: String, step: 0.05 },
          y: { min: -1, max: 3, ticks: [-1, 0, 1, 2, 3], label: "KL estimate from one token", fmt: v => minus(f3(v)), tick: minus },
          series: list.map(([name, cls, k]) => ({ name, cls, f: r => r > 0 ? k(r) : null })),
          dots: list.flatMap(([, cls, k]) => [{ x: ra, y: k(ra), cls }, { x: rb, y: k(rb), cls }]),
          sample: [0.2, 0.4, 0.7, 1, 1.3, 1.6, 1.8],
        }],
        say: q === 0.5 ? "The two policies agree, so the true KL is <b>0</b> and all three estimators return 0 on every token."
          : `The true KL is <b>${f3(mean(k1))}</b>. k<sub>1</sub> and k<sub>3</sub> both average exactly that, while k<sub>2</sub> averages ${f3(mean(k2))}. The spread of a single sample is ${f3(sd(k1))} for k<sub>1</sub> and <b>${f3(sd(k3))}</b> for k<sub>3</sub>.`,
      };
    },
  };

  CHARTS.visiontokens = {
    title: "Native resolution with 2×2 merge scales smoothly; AnyRes jumps in 729-token steps",
    note: "Square images from 224×224 to 1536×1536 px. AnyRes (LLaVA-OneVision) cuts into 384×384 crops of 729 tokens each plus one overview. Beyond 9 crops it shrinks the feature grids to stay at 7,290 tokens. Qwen2-VL (P = 14) and Qwen3-VL (P = 16) round each side to the nearest multiple of 28 or 32 pixels, merge 2×2 patches and add 2 boundary tokens. Qwen3-VL first enlarges images under 256×256.",
    controls: [{ key: "s", label: "Square image size (pixels)", values: [224, 336, 384, 512, 768, 1024, 1152, 1536], init: 768, fmt: v => `${v}×${v}` }],
    draw({ s }) {
      const crops = Math.ceil(s / 384) ** 2;
      const anyres = x => 729 * Math.min(10, 1 + Math.ceil(x / 384) ** 2);
      const even = x => { const f = Math.floor(x), d = x - f; return d > 0.5 || (d === 0.5 && f % 2) ? f + 1 : f; }; // the Qwen processors round half to even
      const qwen2 = x => even(x / 28) ** 2 + 2;
      const qwen3 = x => Math.max(8, even(x / 32)) ** 2 + 2;
      const fmt = v => Math.round(v).toLocaleString("en-US");
      const a = anyres(s), q2 = qwen2(s), q3 = qwen3(s);
      const ratio = (a / q3).toFixed(1);
      return {
        plots: [{
          x: { min: 224, max: 1536, ticks: [224, 384, 768, 1152, 1536], label: "Square image side (pixels)", name: "px", fmt: v => `${Math.round(v)}×${Math.round(v)}`, tick: v => `${v}`, step: 32 },
          y: { min: 0, max: 8000, ticks: [0, 2000, 4000, 6000, 8000], label: "Visual tokens sent to the LM", fmt, tick: fmt },
          series: [
            { name: "Fixed 336×336 (P = 14)", cls: "ref", f: () => 576 },
            { name: "AnyRes (384 px crops + overview)", cls: "s1", f: anyres },
            { name: "Qwen2-VL native (P = 14, 2×2 merge)", cls: "s3", f: qwen2 },
            { name: "Qwen3-VL native (P = 16, 2×2 merge)", cls: "s2", f: qwen3 },
          ],
          dots: [
            { x: s, y: a, cls: "s1" },
            { x: s, y: q2, cls: "s3" },
            { x: s, y: q3, cls: "s2" },
          ],
          sample: [224, 384, 512, 768, 1024, 1152, 1536],
        }],
        say: `At <b>${s}×${s}</b>, AnyRes uses ${crops} crop${crops === 1 ? "" : "s"} plus an overview${crops > 9 ? ", shrunk to fit" : ""}: <b>${fmt(a)} tokens</b>. Reading the image at its own size and merging 2×2 takes Qwen3-VL <b>${fmt(q3)}</b>, ${ratio}× fewer, and Qwen2-VL ${fmt(q2)}. A fixed 336×336 input always takes 576${s > 336 ? " and loses detail" : ""}.`,
      };
    },
  };
})();
