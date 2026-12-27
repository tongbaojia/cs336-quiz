/* CS336 Companion — graphs for Parallelism (lectures 7–8). Format: assets/charts.js. */
(function () {
  "use strict";
  const { CHARTS, num, pct } = window.CS336.chartKit;

  CHARTS.zeromem = {
    title: "What each ZeRO stage leaves on every GPU",
    note: "Static state per parameter on one rank, bf16 weights and gradients (2 bytes each). Each bar's label gives its total and, in parentheses, how many parameters fit in 80 GB before activations and communication buffers.",
    controls: [
      { key: "N", label: "GPUs N", values: [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024], init: 8, fmt: num },
      { key: "K", label: "Adam moments", choice: true, values: ["bf16", "fp32"], init: "bf16", fmt: v => `${v} (K = ${v === "bf16" ? 8 : 12})` },
    ],
    draw({ N, K }) {
      const k = K === "bf16" ? 8 : 12, fits = b => 80 / b;
      const size = b => b >= 1000 ? `${num(b / 1000)}T` : `${num(b)}B`;
      const row = (label, w, g, o) => ({
        label, value: `${(w + g + o).toFixed(w + g + o < 1 ? 3 : 2)} (fits ${size(fits(w + g + o))})`,
        parts: [{ name: "Weights", cls: "s1", v: w }, { name: "Gradients", cls: "s2", v: g }, { name: "Optimizer state", cls: "s3", v: o }],
      });
      return {
        plots: [{
          x: { min: 0, max: 4 + k, ticks: k === 8 ? [0, 4, 8, 12] : [0, 4, 8, 12, 16], label: "Bytes per parameter on each GPU", fmt: v => `${num(v)} B`, tick: String },
          stub: "Scheme",
          rows: [row("DDP", 2, 2, k), row("ZeRO-1", 2, 2, k / N), row("ZeRO-2", 2, 2 / N, k / N), row("ZeRO-3 / FSDP", 2 / N, 2 / N, k / N)],
        }],
        say: N === 1 ? "On <b>one GPU</b> there is nothing to shard, so every scheme stores the same state."
          : `Across <b>${num(N)} GPUs</b>, ZeRO-1 fits <b>${size(fits(4 + k / N))} parameters</b> against ${size(fits(4 + k))} for DDP. `
            + `Full weights and gradients on every GPU cap ZeRO-1 at 20B, and full weights alone cap ZeRO-2 at 40B; ZeRO-3 reaches <b>${size(fits((4 + k) / N))}</b> and keeps growing with N.`,
      };
    },
  };

  CHARTS.bubble = {
    title: "Microbatches shrink the bubble, and GPipe pays in memory",
    note: "Idle share (<i>p</i>−1)/(<i>m</i>+<i>p</i>−1), the same for both schedules, so the lines coincide. Activations are the most microbatches a GPU holds at once, as described by <a href=\"https://arxiv.org/abs/2104.04473\">Narayanan et al. 2021</a> (Section 2.2): all <i>m</i> for GPipe, at most <i>p</i> for 1F1B. Microbatch size is fixed, so the batch grows with <i>m</i>. Equal stages, no transfer time. Microbatch axes are logarithmic.",
    controls: [{ key: "p", label: "Pipeline stages p", values: [2, 4, 8, 16, 32], init: 8, fmt: num }],
    draw({ p }) {
      const m = 9 * (p - 1); // (p-1)/(m+p-1) = 1/10
      const x = { log: true, min: 1, max: 512, ticks: [1, 4, 16, 64, 256], at: [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512], label: "Microbatches m", name: "microbatches", fmt: num };
      const mark = { x: m, label: "10% idle" }, sample = [1, 4, 8, 16, 32, 64, 128, 256];
      const idle = v => (p - 1) / (v + p - 1);
      return {
        plots: [{
          title: "Idle share of each GPU", x, mark, sample,
          y: { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], label: "Share of total time", fmt: pct },
          series: [{ name: "GPipe", cls: "s1", f: idle }, { name: "1F1B", cls: "s2", f: idle, dash: () => true }],
        }, {
          title: "Activations held per GPU", x, mark, sample,
          y: { log: true, min: 1, max: 512, ticks: [1, 4, 16, 64, 256], label: "Microbatches in memory", fmt: num },
          series: [{ name: "GPipe", cls: "s1", f: v => v }, { name: "1F1B", cls: "s2", f: v => Math.min(v, p), dash: v => v < p }],
        }],
        say: `With <b>${p} stages</b>, getting idle time down to 10% takes <b>${m} microbatches</b>. GPipe then holds activations for all ${m} on each GPU; 1F1B holds at most <b>${p}</b>.`,
      };
    },
  };

  const thousands = v => v >= 1000 ? `${num(v / 1000)}k` : num(v);

  // Korthikanti et al. 2022, Table 2, in bytes per layer divided by sbh. GPT-3 has 5as/h = 5·96·2048/12288 = 80.
  CHARTS.actmem = {
    title: "Tensor parallelism alone hits an activation floor",
    note: "The formulas above, with GPT-3's shape: 96 heads, 96 layers, <i>h</i> = 12,288 and <i>s</i> = 2,048, so 5<i>as</i>/<i>h</i> = 80 (<a href=\"https://arxiv.org/abs/2205.05198\">Korthikanti et al. 2022</a>, Table 2 and Section 5). Both axes are logarithmic.",
    controls: [{ key: "scores", label: "Attention scores (5as/h)", choice: true, values: ["recomputed", "stored"], init: "recomputed", fmt: v => v === "stored" ? "Stored" : "Recomputed" }],
    draw({ scores }) {
      const a = scores === "stored" ? 80 : 0, tp = t => 10 + (24 + a) / t, sp = t => (34 + a) / t;
      const gb = v => `${num(v * 2048 * 12288 * 96 / 1e9)} GB`;
      return {
        plots: [{
          x: { log: true, min: 1, max: 64, ticks: [1, 2, 4, 8, 16, 32, 64], at: [1, 2, 4, 8, 16, 32, 64], label: "Tensor-parallel GPUs t", name: "GPUs", fmt: num },
          y: { log: true, min: 0.5, max: 125, ticks: [1, 3, 10, 30, 100], label: "Activation bytes per layer on each GPU (× sbh)", fmt: num },
          series: [
            { name: "Replicated part", cls: "ref", f: () => 10 },
            { name: "Tensor parallel", cls: "s1", f: tp },
            { name: "Tensor + sequence parallel", cls: "s2", f: sp },
          ],
          mark: { x: 8, label: "one 8-GPU node" },
          sample: [1, 2, 4, 8, 16, 32, 64],
        }],
        say: `On 8 GPUs, tensor parallelism leaves <b>${num(tp(8))}</b>·<i>sbh</i> bytes per layer on each GPU and adding sequence parallelism leaves <b>${num(sp(8))}</b>·<i>sbh</i>. `
          + `For one 2,048-token sequence through all of GPT-3, that is <b>${gb(tp(8))}</b> against <b>${gb(sp(8))}</b> per GPU.`
          + (a ? " Storing the scores hides much of the floor, because that term is the largest and does shrink with t." : ""),
      };
    },
  };

  CHARTS.links = {
    title: "Each step away from the GPU costs bandwidth",
    note: "One GPU in an 8-GPU B200 node (<a href=\"https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html\">NVIDIA's DGX B200 guide</a>). Log scale. Links are per direction; HBM is reads and writes combined, so its fair comparison is NVLink's 1,800 GB/s with both directions summed. InfiniBand is one 400 Gb/s port. Ethernet is the lecture's figure for the classic setup, where every byte passes through the CPU.",
    controls: [],
    draw() {
      const row = (label, name, cls, v) => ({ label, parts: [{ name, cls, v }] });
      return {
        plots: [{
          x: { log: true, min: 0.1, max: 10000, ticks: [0.1, 1, 10, 100, 1000, 10000], label: "Bandwidth (GB/s)", fmt: v => `${num(v)} GB/s`, tick: thousands },
          stub: "Link",
          rows: [
            row("HBM (B200)", "The GPU's own memory", "s1", 8000),
            row("NVLink 5.0", "Within a node", "s2", 900),
            row("PCIe 5.0 x16", "Within a node", "s2", 64),
            row("InfiniBand NDR", "Across nodes", "s3", 50),
            row("Classic Ethernet", "Across nodes", "s3", 0.2),
          ],
        }],
        say: "Moving the bf16 weights of a 10B model (20 GB) takes <b>2.5 ms</b> from HBM, <b>22 ms</b> over NVLink, <b>0.4 s</b> over one InfiniBand port and <b>100 s</b> over classic Ethernet.",
      };
    },
  };

  CHARTS.traffic = {
    title: "What each strategy sends as the batch grows",
    note: "A preview of Lecture 8's cost formulas for a full training step, one strategy at a time, on GPT-3's shape (175B parameters, 96 layers, <i>h</i> = 12,288, <i>s</i> = 2,048; <a href=\"https://arxiv.org/abs/2205.05198\">Korthikanti et al. 2022</a>, Table 3). This compares costs only: the model does not fit on one GPU, so data parallelism alone could not run it. 2 bytes per element: 2 × #params for data parallel on many ranks, 8<i>bsh</i>(<i>t</i>−1)/<i>t</i> per layer with <i>t</i> = 8 for tensor, and <i>bsh</i> each way for a middle pipeline stage. FSDP would sit at 1.5× the data-parallel line. Both axes are logarithmic.",
    controls: [],
    draw() {
      const bsh = b => b * 2048 * 12288 * 2 / 1e9; // GB
      const dp = 2 * 175 * 2, tp = b => 8 * bsh(b) * 7 / 8 * 96, pp = b => 2 * bsh(b), even = dp / tp(1);
      const size = v => v >= 1000 ? `${num(v / 1000)} TB` : v < 1 ? `${num(v * 1000)} MB` : `${num(v)} GB`;
      const grid = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512];
      return {
        plots: [{
          x: { log: true, min: 1, max: 512, ticks: [1, 4, 16, 64, 256], at: grid, label: "Sequences per step in one model replica (b)", name: "sequences", fmt: num },
          y: { log: true, min: 0.05, max: 50000, ticks: [0.1, 1, 10, 100, 1000, 10000], label: "Sent per GPU per step (GB)", fmt: size, tick: thousands },
          series: [
            { name: "Data parallel", cls: "s1", f: () => dp },
            { name: "Tensor parallel", cls: "s2", f: tp },
            { name: "Pipeline", cls: "s3", f: pp },
          ],
          sample: [1, 4, 16, 64, 256],
        }],
        say: `Data parallel sends <b>${size(dp)}</b> whatever the batch; tensor parallel passes it at about <b>${Math.round(even)} sequences</b>, and the pipeline always sends <b>1/${num(tp(1) / pp(1))}</b> as much as tensor parallel. `
          + "Volume is not the whole cost: gradients can travel during the backward pass, while tensor parallelism makes every layer wait.",
      };
    },
  };
})();
