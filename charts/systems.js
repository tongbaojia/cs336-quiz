/* CS336 Companion — graphs for Systems (lectures 5, 6, 10). Format: assets/charts.js. */
(function () {
  "use strict";
  const { CHARTS, num, pct, range } = window.CS336.chartKit;

  CHARTS.roofline = {
    title: "How big must a matmul be to keep the GPU busy?",
    note: "Peak bf16 compute and memory bandwidth as quoted above. The matmul dot uses the best case, <i>n</i>/3 FLOP per byte; both axes are logarithmic.",
    controls: [{ key: "n", label: "Matrix side n", values: [1, 4, 16, 32, 64, 128, 256, 512, 768, 900, 1024, 2048, 4096, 8192], init: 256, fmt: num }],
    draw({ n }) {
      const h100 = i => Math.min(990, 3.35 * i), a100 = i => Math.min(312, 2 * i), I = n / 3;
      const share = h100(I) / 990;
      return {
        plots: [{
          x: { log: true, min: 0.1, max: 10000, ticks: [0.1, 1, 10, 100, 1000, 10000], label: "Arithmetic intensity (FLOP per byte)", name: "FLOP/byte", fmt: num },
          y: { log: true, min: 0.1, max: 3000, ticks: [0.1, 1, 10, 100, 1000], label: "Attainable TFLOP/s", fmt: num },
          series: [
            { name: "H100", cls: "s1", f: h100, tag: [10000, 0, -9, "end"] },
            { name: "A100", cls: "s2", f: a100, tag: [10000, 0, 18, "end"] },
          ],
          dots: [
            { x: 0.25, y: h100(0.25), cls: "ref", label: "ReLU, fp16", dx: 12, dy: 26, anchor: "start" },
            { x: 1, y: h100(1), cls: "ref", label: "GEMV", dx: -10, dy: -8, anchor: "end" },
            { x: I, y: h100(I), cls: "s1", label: `n = ${num(n)}`, dx: I > 250 ? 0 : I < 4 ? 10 : -10, dy: I > 250 || I < 4 ? 17 : -8, anchor: I > 250 ? "middle" : I < 4 ? "start" : "end" },
          ],
          sample: [0.25, 1, 10, 100, 156, 295, 1000],
        }],
        say: `At <b>n = ${num(n)}</b> a matmul does ${num(I)} FLOPs per byte, so an H100 can reach <b>${num(h100(I))} of 990 TFLOP/s</b> (${pct(share)}). `
          + (I < 990 / 3.35 ? "It is memory-bound: a larger matrix would run at a higher rate." : "It is compute-bound: more reuse no longer helps."),
      };
    },
  };

  CHARTS.dtypes = {
    title: "Fewer bits, more FLOPs",
    note: "Peak matmul rates of an H100 SXM. The sparse figures are the starred ones in <a href=\"https://www.nvidia.com/en-us/data-center/h100/\">NVIDIA's datasheet</a>; dense is half of each. Ratios are dense, against FP32.",
    controls: [],
    draw() {
      const row = (label, dense, star) => ({
        label, value: `${num(dense)} dense, ${Math.round(dense / 67)}×`,
        parts: [{ name: "Dense", cls: "s1", v: dense }].concat(star ? { name: "Extra claimed for 2:4 sparsity", cls: "ref", v: star - dense } : []),
      });
      return {
        plots: [{
          x: { min: 0, max: 4000, ticks: [0, 1000, 2000, 3000, 4000], label: "Peak TFLOP/s", fmt: num, tick: v => v ? `${v / 1000}k` : "0" },
          stub: "Format",
          rows: [row("FP32", 67), row("TF32", 495, 989), row("BF16 / FP16", 990, 1979), row("FP8", 1979, 3958)],
        }],
        say: "FP32 runs on the ordinary CUDA cores. The other formats run on tensor cores, where <b>each step from TF32 to FP8 doubles the rate</b>, ending at <b>30×</b> FP32. The full BF16 bar ends where the dense FP8 part does, so the same 1,979 can mean either.",
      };
    },
  };

  CHARTS.waves = {
    title: "One extra row can halve your throughput",
    note: "A toy model of the example above: each 256×128 output tile occupies one SM for one wave, all waves take equally long, and nothing else costs time. The tile size is the A100's; the H100 and B200 reuse it to show the effect of more SMs. 100% means every SM works on a full tile in every wave.",
    controls: [
      { key: "gpu", label: "GPU", choice: true, values: ["A100", "H100", "B200"], init: "A100", fmt: g => `${g} (${g === "A100" ? 108 : g === "H100" ? 132 : 148} SMs)` },
      { key: "n", label: "Matrix side n", values: [512, 1024, 1536, 1792, 1793, 2048, 2049, 2560, 2561, 3072, 3584, 4096], init: 1793, fmt: num },
    ],
    draw({ gpu, n }) {
      const sms = gpu === "A100" ? 108 : gpu === "H100" ? 132 : 148;
      const tiles = m => Math.ceil(m / 256) * Math.ceil(m / 128), waves = m => Math.ceil(tiles(m) / sms);
      const share = m => m * m / (256 * 128 * sms * waves(m));
      const T = tiles(n), W = waves(n), last = T - (W - 1) * sms;
      return {
        plots: [{
          x: { min: 256, max: 4096, ticks: [256, 1024, 2048, 3072, 4096], label: "Matrix side n", name: "rows and columns", fmt: v => num(Math.round(v)), step: 1 },
          y: { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], label: "SM capacity doing useful work", fmt: pct },
          series: [{ name: "Useful share", cls: "s1", f: m => share(Math.round(m)) }],
          extra: m => [["Tiles", num(tiles(Math.round(m)))], ["Waves", num(waves(Math.round(m)))]],
          dots: [{ x: n, y: share(n), cls: "s1" }],
          sample: [1024, 1792, 1793, 2048, 2049, 4096],
        }],
        say: `At <b>n = ${num(n)}</b> the product has ${T} tiles, so the ${gpu} needs <b>${W} ${W === 1 ? "wave" : "waves"}</b>, ${W > 1 ? "the last " : ""}with ${last} of ${sms} SMs busy. <b>${pct(share(n))}</b> of its capacity does useful work. `
          + (waves(n + 1) > W ? `One more row and column drops that to ${pct(share(n + 1))}.` : waves(n - 1) < W ? `One row and column fewer would raise that to ${pct(share(n - 1))}.` : ""),
      };
    },
  };

  CHARTS.bertprofile = {
    title: "Where the FLOPs are is not where the time goes",
    note: "Training one BERT-large encoder layer in PyTorch on a V100, from Table 1 of <a href=\"https://arxiv.org/abs/2007.00072\">Ivanov et al. 2020</a>. Elementwise covers biases, dropout, activations and residual additions.",
    controls: [],
    draw() {
      const row = (label, value, m, s, e) => ({
        label, value, parts: [{ name: "Matmul", cls: "s1", v: m }, { name: "Softmax and normalization", cls: "s2", v: s }, { name: "Elementwise", cls: "s3", v: e }],
      });
      return {
        plots: [{
          x: { min: 0, max: 100, ticks: [0, 25, 50, 75, 100], label: "Share of the total", fmt: v => `${+v.toFixed(2)}%` },
          stub: "Share of",
          rows: [row("FLOPs", "0.2% non-matmul", 99.8, 0.17, 0.03), row("Runtime", "39% non-matmul", 61, 25.5, 13.5)],
        }],
        say: "Everything except matmul adds up to <b>0.2% of the FLOPs</b> but <b>39% of the runtime</b>.",
      };
    },
  };

  CHARTS.kerneltimes = {
    title: "One fused kernel beats nine small ones",
    note: "Time spent in GPU kernels for GeLU on a 16384×16384 fp32 input, from the profiler output in the Spring 2026 lecture trace (Blackwell GPU). The line is the bandwidth floor: one read and one write of 1.07 GB each at 8 TB/s.",
    controls: [],
    draw() {
      return {
        plots: [{
          x: { min: 0, max: 4, ticks: [0, 1, 2, 3, 4], label: "Milliseconds in kernels", fmt: v => `${v.toFixed(2)} ms`, tick: String },
          stub: "Version", mark: { x: 0.268, label: "floor: 0.27 ms" },
          rows: [
            { label: "Naive", parts: [{ name: "Five kernels with one input tensor", cls: "s1", v: 1.543 }, { name: "Four kernels with two input tensors", cls: "s2", v: 1.842 }] },
            { label: "torch.compile", parts: [{ name: "One fused kernel", cls: "s3", v: 0.343 }] },
            { label: "Built-in", parts: [{ name: "One fused kernel", cls: "s3", v: 0.305 }] },
          ],
        }],
        say: "The nine separate kernels move <b>11 times</b> as many bytes as one fused kernel and take <b>11 times</b> as long. Both fused versions are close to the time it takes just to read the input and write the output.",
      };
    },
  };

  CHARTS.flashcost = {
    title: "FlashAttention: more FLOPs, less time",
    note: "Forward and backward pass of GPT-2 medium's attention on an A100 (sequence length 1024, 16 heads of dimension 64, batch 64), from Figure 2 of <a href=\"https://arxiv.org/abs/2205.14135\">Dao et al. 2022</a>.",
    controls: [],
    draw() {
      const row = (what, unit, std, flash) => ({ label: `${what}: ${std} → ${flash} ${unit}`, parts: [{ name: "of standard attention", cls: "s1", v: flash / std }] });
      return {
        plots: [{
          x: { min: 0, max: 1.25, ticks: [0, 0.25, 0.5, 0.75, 1, 1.25], label: "FlashAttention ÷ standard attention", fmt: v => `${v.toFixed(2)}×`, tick: String },
          stub: "Standard → FlashAttention", mark: { x: 1, label: "standard attention" },
          rows: [row("Compute", "GFLOPs", 66.6, 75.2), row("HBM traffic", "GB", 40.3, 4.4), row("Runtime", "ms", 41.7, 7.3)],
        }],
        say: "FlashAttention does <b>13% more arithmetic</b> but moves <b>9.2× fewer bytes</b> to and from HBM, and it runs <b>5.7× faster</b>. Runtime follows the bytes, not the FLOPs.",
      };
    },
  };

  CHARTS.serving = {
    title: "What a bigger batch buys, and what it costs",
    note: "Llama-2-13B on one H100 (80 GB of memory, 3.35 TB/s), using the two formulas above. Dashed: the batch no longer fits in memory. The model has 40 KV heads and 26 GB of weights; lower settings show the arithmetic, not a trained model.",
    controls: [
      { key: "B", label: "Batch size B", values: [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256], init: 64, fmt: num },
      { key: "S", label: "Sequence length S", values: [256, 512, 1024, 2048, 4096, 8192], init: 1024, fmt: v => `${num(v)} tokens` },
      { key: "K", label: "KV heads", values: [1, 2, 4, 8, 20, 40], init: 40, fmt: k => k === 40 ? "40 (MHA)" : k === 1 ? "1 (MQA)" : `${k} (GQA)` },
    ],
    draw({ B, S, K }) {
      const wts = 26.0309 - (40 - K) * 2 * 40 * 5120 * 128 * 2 / 1e9;
      const kv = 2 * 40 * K * 128 * 2 * S / 1e9, mem = b => wts + b * kv;
      const ms = b => mem(b) / 3.35, tps = b => b / ms(b) * 1000, cap = Math.floor((80 - wts) / kv);
      const x = { min: 1, max: 256, ticks: [1, 64, 128, 192, 256], label: "Batch size B", name: "sequences", fmt: v => num(Math.round(v)), step: 1 };
      const fit = cap < 256 ? { x: cap, label: cap > 0 ? `fits up to B = ${cap}` : "nothing fits" } : null;
      const plot = (title, f, unit) => ({
        title, x, y: { min: 0, max: f(256) * 1.08, label: unit, fmt: num, tick: v => v >= 10000 ? `${num(v / 1000)}k` : num(v) }, mark: fit,
        series: [{ name: title, cls: "s1", f, dash: b => b > cap }],
        extra: b => [["Memory", `${num(mem(Math.round(b)))} GB`]],
        dots: [{ x: B, y: f(B), cls: "s1" }], sample: [1, 16, 64, 128, 256],
      });
      return {
        plots: [plot("Latency", ms, "ms per token"), plot("Throughput", tps, "tokens per second")],
        say: `At <b>B = ${B}</b>, each token takes <b>${ms(B).toFixed(1)} ms</b> and the GPU produces <b>${num(Math.round(tps(B)))} tokens/s</b>. `
          + (B > 1 ? `That is ${num(ms(B) / ms(1))}× the latency of B = 1 for ${num(tps(B) / tps(1))}× the throughput. ` : "")
          + `Memory: ${num(mem(B))} GB, which ${mem(B) <= 80 ? "fits" : "<b>does not fit</b>"} in 80 GB.`,
      };
    },
  };

  CHARTS.kvvariants = {
    title: "How much each variant caches per token",
    note: "Per layer, at DeepSeek-V2's dimensions: 128 heads of 128, and an MLA latent of 512 plus 64 for RoPE. The model itself uses MLA; the other rows apply the formula above to the same shape, with 8 KV heads chosen for GQA. Logarithmic axis.",
    controls: [],
    draw() {
      const full = v => v.toLocaleString("en-US"); // num() would round 32,768
      const row = (label, v) => ({ label, value: v === 32768 ? full(v) : `${full(v)} (÷${Math.round(32768 / v)})`, parts: [{ name: "values", cls: "s1", v }] });
      return {
        plots: [{
          x: { log: true, min: 100, max: 100000, ticks: [100, 1000, 10000, 100000], label: "Cached values per token per layer", fmt: full },
          stub: "Variant",
          rows: [row("MHA, 128 heads", 32768), row("GQA, 8 KV heads", 2048), row("MLA", 576), row("MQA, 1 KV head", 256)],
        }],
        say: "MLA caches <b>576 values</b> where MHA caches <b>32,768</b>. GQA with 8 KV heads still caches 3.6× as many as MLA; only MQA, with its single head, caches fewer.",
      };
    },
  };

  CHARTS.speculation = {
    title: "How many tokens should the draft propose?",
    note: "The formula above, which assumes that every token is accepted independently at the same rate and that verifying <i>k</i> tokens costs one normal target step. Dots mark the best <i>k</i>. If both models are bandwidth-bound, an 8B draft for a 70B target has <i>c</i> ≈ 8/70 ≈ 11%.",
    controls: [{ key: "c", label: "Cost c of a draft step", values: [0.05, 0.08, 0.11, 0.15, 0.2, 0.3], init: 0.11, fmt: c => `${pct(c)} of a target step` }],
    draw({ c }) {
      const speed = (a, k) => (1 - Math.pow(a, k + 1)) / (1 - a) / (1 + c * k);
      const best = a => range(1, 16, 1).reduce((x, k) => speed(a, k) > speed(a, x) ? k : x);
      const rates = [[0.9, "s1"], [0.7, "s2"], [0.5, "s3"]], [k9, k7, k5] = rates.map(r => best(r[0]));
      const x2 = v => `${v.toFixed(2)}×`, long = speed(0.5, 16);
      return {
        plots: [{
          x: { min: 0, max: 16, ticks: [0, 4, 8, 12, 16], label: "Drafted tokens per round, k", name: "drafted", fmt: num, step: 1 },
          y: { min: 0, max: 5, ticks: [0, 1, 2, 3, 4, 5], label: "Speedup over plain decoding", fmt: x2, tick: v => `${v}×` },
          series: [{ name: "No speculation", cls: "ref", f: () => 1, hide: true }]
            .concat(rates.map(([a, cls]) => ({ name: `${a * 100}% accepted`, cls, f: k => speed(a, k) }))),
          dots: rates.map(([a, cls]) => ({ x: best(a), y: speed(a, best(a)), cls })),
          sample: [1, 2, 4, 8, 16],
        }],
        say: `If <b>90%</b> of drafted tokens are accepted, the best choice is <b>k = ${k9}</b>, for a <b>${x2(speed(0.9, k9))}</b> speedup. At 70% it is k = ${k7} (${x2(speed(0.7, k7))}) and at 50% k = ${k5} (${x2(speed(0.5, k5))}). `
          + `Drafting 16 tokens at 50% acceptance gives ${x2(long)}, ${long < 1 ? "slower than not speculating at all" : "well short of that best case"}.`,
      };
    },
  };
})();
