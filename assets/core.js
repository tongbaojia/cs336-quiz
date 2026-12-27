/* CS336 Companion — core: catalog, registry, progress storage */
(function () {
  "use strict";

  // Static catalog: source of truth for the homepage listing and lecture headers, in reading order.
  // Numbers and titles follow Spring 2026. Content (overview/sections/quiz) is registered separately
  // by lectures/lecture-XX.js. Lecture 20 is not on the 2026 schedule: `extra` marks it.
  const CATALOG = [
    { id: 1,  unit: "Basics",       type: "exec",   title: "Overview & Tokenization",            by: "Percy Liang",      topics: ["BPE", "accuracy = efficiency × resources", "6ND"], kicker: "Efficiency is the whole game; the problem of the alphabet." },
    { id: 2,  unit: "Basics",       type: "exec",   title: "PyTorch & Resource Accounting",      by: "Percy Liang",      topics: ["einops", "FLOPs", "memory", "arithmetic intensity"], kicker: "Get your napkins out: the rule of six." },
    { id: 3,  unit: "Basics",       type: "slides", title: "Architectures & Hyperparameters",    by: "Tatsu Hashimoto",  topics: ["pre-norm", "RoPE", "SwiGLU", "GQA"], kicker: "The convergent evolution of the Transformer." },
    { id: 4,  unit: "Basics",       type: "slides", title: "Attention Alternatives & Mixture of Experts", by: "Tatsu Hashimoto", topics: ["linear attention", "Mamba-2", "sparse attention", "MoE routing"], kicker: "Spend less on every token: cheaper attention, and experts that sleep." },
    { id: 5,  unit: "Systems",      type: "slides", title: "GPUs & TPUs",                        by: "Tatsu Hashimoto",  topics: ["memory hierarchy", "roofline", "systolic arrays"], kicker: "The warehouse and the factory." },
    { id: 6,  unit: "Systems",      type: "exec",   title: "Kernels & Triton",                   by: "Percy Liang",      topics: ["profiling", "tiling", "fusion", "FlashAttention"], kicker: "Making the magic less magic." },
    { id: 7,  unit: "Systems",      type: "exec",   title: "Parallelism in Code",                by: "Percy Liang",      topics: ["collectives", "torch.distributed", "data/tensor/pipeline"], kicker: "Same script, different slice." },
    { id: 8,  unit: "Systems",      type: "slides", title: "Parallelism at Scale",               by: "Tatsu Hashimoto",  topics: ["ZeRO & FSDP", "network topology", "3D parallelism"], kicker: "The datacenter as one computer." },
    { id: 9,  unit: "Scaling laws", type: "slides", title: "Scaling Laws (Basics)",              by: "Tatsu Hashimoto",  topics: ["power laws", "Chinchilla", "IsoFLOP"], kicker: "Learning small to predict large." },
    { id: 10, unit: "Systems",      type: "exec",   title: "Inference",                          by: "Percy Liang",      topics: ["prefill/decode", "KV cache", "speculative decoding"], kicker: "It's all about the memory." },
    { id: 11, unit: "Scaling laws", type: "slides", title: "Scaling Laws (Details)",             by: "Tatsu Hashimoto",  topics: ["WSD", "μP", "Muon", "data-constrained"], kicker: "The recipes the labs actually use." },
    { id: 12, unit: "Data",         type: "exec",   title: "Evaluation",                         by: "Percy Liang",      topics: ["perplexity", "MMLU", "arenas", "agent benchmarks"], kicker: "There is no one true number." },
    { id: 13, unit: "Data",         type: "exec",   title: "Data I — Sources & Datasets",        by: "Percy Liang",      topics: ["Common Crawl", "copyright", "corpora"], kicker: "Data does not fall from the sky." },
    { id: 14, unit: "Data",         type: "exec",   title: "Data II — Filtering, Dedup & Mixing", by: "Percy Liang",     topics: ["quality classifiers", "MinHash", "mixing", "synthetic data"], kicker: "Estimate, score, keep." },
    { id: 15, unit: "Alignment",    type: "slides", title: "Mid- & Post-Training: SFT and RLHF", by: "Tatsu Hashimoto",  topics: ["mid-training", "SFT", "reward models", "DPO"], kicker: "From raw potential to a useful assistant." },
    { id: 16, unit: "Alignment",    type: "slides", title: "RL with Verifiable Rewards",         by: "Tatsu Hashimoto",  topics: ["RLVR", "GRPO", "reasoning"], kicker: "When you can check the answer." },
    { id: 17, unit: "Alignment",    type: "exec",   title: "Multimodal Models",                  by: "Percy Liang",      topics: ["CLIP", "SigLIP", "LLaVA", "Qwen-VL", "Chameleon"], kicker: "Teaching a language model to see." },
    { id: 20, unit: "Alignment",    type: "exec",   extra: true, title: "Policy Gradients from Scratch", by: "Percy Liang", topics: ["REINFORCE", "baselines", "PPO", "GRPO"], kicker: "Upweight the good, downweight the bad." },
    { id: 18, unit: "Guest",        type: "guest",  title: "Full-Stack Inference Innovation", by: "Dan Fu", topics: ["megakernels", "Parcae", "serving", "H100/B200"], kicker: "Electricity in, intelligence out — optimize the whole stack.", kbHref: "kb.html#doc=lectures%2F18-guest-dan-fu-inference-2026.md" },
    { id: 19, unit: "Guest",        type: "guest",  title: "Guest Lecture (no public recording)", by: "Daniel Selsam", topics: ["schedule entry only"], kbHref: "kb.html#doc=lectures%2F19-guests-without-recordings.md" },
  ];

  const UNIT_KB = {
    "Basics": "units/01-basics.md",
    "Systems": "units/02-systems.md",
    "Scaling laws": "units/03-scaling-laws.md",
    "Data": "units/04-data.md",
    "Alignment": "units/05-alignment.md",
  };

  // Lecture links and prerequisites; prerequisites mirror kb/dependency-graph.md
  const LECTURE_META = {
    1: { kb: "lectures/01-overview-tokenization.md", v26: "https://www.youtube.com/watch?v=JuoVZkPBiKk&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=1", v25: "https://www.youtube.com/watch?v=SQ3fZ1sAqXI", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_01.py", asn: "Assignment 1: Basics", asnUrl: "https://github.com/stanford-cs336/assignment1-basics/tree/main", prereqs: [], next: [2, 3, 10, 12, 14, 17] },
    2: { kb: "lectures/02-pytorch-resource-accounting.md", v26: "https://www.youtube.com/watch?v=kuYAsz7zspQ&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=2", v25: "https://www.youtube.com/watch?v=msHyYioAyNE", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_02.py", asn: "Assignment 1: Basics", asnUrl: "https://github.com/stanford-cs336/assignment1-basics/tree/main", prereqs: [1], next: [3, 5, 6, 7, 9, 10] },
    3: { kb: "lectures/03-architectures-hyperparameters.md", v26: "https://www.youtube.com/watch?v=lVynu4bo1rY&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=3", v25: "https://www.youtube.com/watch?v=ptFiH_bHnJw", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_03.pdf", asn: "Assignment 1: Basics", asnUrl: "https://github.com/stanford-cs336/assignment1-basics/tree/main", prereqs: [1, 2], next: [4, 6, 10, 11, 17] },
    4: { kb: "lectures/04-attention-alternatives-moe.md", v26: "https://www.youtube.com/watch?v=cKSwj_qZ8Jg&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=4", v25: "https://www.youtube.com/watch?v=LPv1KfUXLCo", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_04.pdf", asn: "", asnUrl: "", prereqs: [2, 3], next: [8, 10, 11, 18] },
    5: { kb: "lectures/05-gpus.md", v26: "https://www.youtube.com/watch?v=izZba4UA7iY&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=5", v25: "https://www.youtube.com/watch?v=6OBtO9niT00", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_05.pdf", asn: "Assignment 2: Systems", asnUrl: "https://github.com/stanford-cs336/assignment2-systems/tree/main", prereqs: [2], next: [6, 7, 8, 10, 18] },
    6: { kb: "lectures/06-kernels-triton.md", v26: "https://www.youtube.com/watch?v=xnDHaNUvHBg&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=6", v25: "https://www.youtube.com/watch?v=E8Mju53VB00", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_06.py", asn: "Assignment 2: Systems", asnUrl: "https://github.com/stanford-cs336/assignment2-systems/tree/main", prereqs: [2, 5], next: [7, 10, 18] },
    7: { kb: "lectures/07-parallelism-in-code.md", v26: "https://www.youtube.com/watch?v=SzpOcwdIL0Y&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=7", v25: "https://www.youtube.com/watch?v=LHpr5ytssLo", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_07.py", asn: "Assignment 2: Systems", asnUrl: "https://github.com/stanford-cs336/assignment2-systems/tree/main", prereqs: [2, 5, 6], next: [8, 10] },
    8: { kb: "lectures/08-parallelism-at-scale.md", v26: "https://www.youtube.com/watch?v=6-cXp-aOmdg&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=8", v25: "https://www.youtube.com/watch?v=l1RJcDjzK8M", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_08.pdf", asn: "Assignment 2: Systems", asnUrl: "https://github.com/stanford-cs336/assignment2-systems/tree/main", prereqs: [4, 5, 7], next: [10, 16, 18] },
    9: { kb: "lectures/09-scaling-laws-basics.md", v26: "https://www.youtube.com/watch?v=Q15rhEWZPQ4&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=9", v25: "https://www.youtube.com/watch?v=6Q-ESEmDf4Q", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_09.pdf", asn: "Assignment 3: Scaling", asnUrl: "https://github.com/stanford-cs336/assignment3-scaling/tree/main", prereqs: [1, 2, 3], next: [11, 13, 14] },
    10: { kb: "lectures/10-inference.md", v26: "https://www.youtube.com/watch?v=EfM546A79aM&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=10", v25: "https://www.youtube.com/watch?v=fcgPYo3OtV0", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_10.py", asn: "", asnUrl: "", prereqs: [1, 3, 5, 6], next: [16, 18, 20] },
    11: { kb: "lectures/11-scaling-laws-details.md", v26: "https://www.youtube.com/watch?v=vTfEyOyzV9E&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=11", v25: "https://www.youtube.com/watch?v=OSYuUqGBQxw", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_11.pdf", asn: "Assignment 3: Scaling", asnUrl: "https://github.com/stanford-cs336/assignment3-scaling/tree/main", prereqs: [2, 3, 4, 9], next: [13, 14] },
    12: { kb: "lectures/12-evaluation.md", v26: "https://www.youtube.com/watch?v=JpAxdTWQJxM&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=12", v25: "https://www.youtube.com/watch?v=x-R5l2HsXqM", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_12.py", asn: "", asnUrl: "", prereqs: [1, 9], next: [13, 14, 15, 16] },
    13: { kb: "lectures/13-data-curation.md", v26: "https://www.youtube.com/watch?v=-qm0ln33G24&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=13", v25: "https://www.youtube.com/watch?v=WePxmeXU1xg", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_13.py", asn: "Assignment 4: Data", asnUrl: "https://github.com/stanford-cs336/assignment4-data/tree/main", prereqs: [1, 9, 12], next: [14, 15, 16] },
    14: { kb: "lectures/14-data-processing.md", v26: "https://www.youtube.com/watch?v=5sxHosTLPF8&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=14", v25: "https://www.youtube.com/watch?v=9Cd0THLS1t0", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_14.py", asn: "Assignment 4: Data", asnUrl: "https://github.com/stanford-cs336/assignment4-data/tree/main", prereqs: [1, 12, 13], next: [15, 16, 17] },
    15: { kb: "lectures/15-alignment-sft-rlhf.md", v26: "https://www.youtube.com/watch?v=2oH6PWPrYFo&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=15", v25: "https://www.youtube.com/watch?v=Dfu7vC9jo4w", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_15.pdf", asn: "Assignment 5: Alignment & Reasoning RL", asnUrl: "https://github.com/stanford-cs336/assignment5-alignment/tree/main", prereqs: [12, 13, 14], next: [16, 17, 20] },
    16: { kb: "lectures/16-alignment-rlvr.md", v26: "https://www.youtube.com/watch?v=dIFAi87Ws4E&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=16", v25: "https://www.youtube.com/watch?v=46f2QTDB08Q", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_16.pdf", asn: "Assignment 5: Alignment & Reasoning RL", asnUrl: "https://github.com/stanford-cs336/assignment5-alignment/tree/main", prereqs: [10, 12, 15], next: [20] },
    17: { kb: "lectures/17-multimodal.md", v26: "https://www.youtube.com/watch?v=26FtD08ZpOU&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=17", v25: "", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_17.py", asn: "", asnUrl: "", prereqs: [1, 3, 14, 15], next: [] },
    20: { kb: "lectures/20-policy-gradients-2025.md", v26: "", v25: "https://www.youtube.com/watch?v=JdGFdViaOJk", src: "https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_17.py", asn: "Assignment 5: Alignment & Reasoning RL", asnUrl: "https://github.com/stanford-cs336/assignment5-alignment/tree/main", prereqs: [10, 15, 16], next: [] },
    18: { kb: "lectures/18-guest-dan-fu-inference-2026.md", v26: "https://www.youtube.com/watch?v=9EEm4iMAF5s&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=18", v25: "", src: "", asn: "", asnUrl: "", prereqs: [4, 5, 6, 8, 10], next: [] },
  };
  function lectureMeta(id) { return LECTURE_META[id] || null; }

  // Lightweight index of all Knowledge Base documents so Command Palette (⌘K)
  // works across every page even when assets/kb-data.js is not loaded.
  const KB_CATALOG = [
    { path: "big-picture.md",                         label: "Big Picture",                  group: "Overview & Maps", keywords: "whole stack map themes overview architecture" },
    { path: "dependency-graph.md",                    label: "Dependency Graph",             group: "Overview & Maps", keywords: "dag prerequisites connections graph" },
    { path: "concepts.md",                            label: "Concepts A–Z",                 group: "Overview & Maps", keywords: "glossary definitions terms index parcae megakernel muon dr grpo" },
    { path: "formulas.md",                            label: "Formulas & Constants",         group: "Overview & Maps", keywords: "equations 6nd flops memory roofline kv cache chinchilla mup" },
    { path: "assignments.md",                         label: "Assignments 1–5",              group: "Overview & Maps", keywords: "homework a1 a2 a3 a4 a5 basics systems scaling data alignment" },
    { path: "editions-2025-vs-2026.md",               label: "2025 vs 2026 Delta",           group: "Overview & Maps", keywords: "spring 2025 2026 diff changes updates" },
    { path: "README.md",                              label: "KB README",                    group: "Overview & Maps", keywords: "structure guide index readme" },
    { path: "units/01-basics.md",                     label: "Unit 1 · Basics",              group: "Unit Syntheses",  keywords: "tokenization bpe accounting transformer moe" },
    { path: "units/02-systems.md",                    label: "Unit 2 · Systems",             group: "Unit Syntheses",  keywords: "gpu triton kernels flashattention parallelism fsdp inference" },
    { path: "units/03-scaling-laws.md",               label: "Unit 3 · Scaling Laws",        group: "Unit Syntheses",  keywords: "chinchilla isoflop mup wsd overtraining" },
    { path: "units/04-data.md",                       label: "Unit 4 · Eval & Data",         group: "Unit Syntheses",  keywords: "evaluation bpb elo curation common crawl minhash dedup" },
    { path: "units/05-alignment.md",                  label: "Unit 5 · Alignment",           group: "Unit Syntheses",  keywords: "sft rlhf dpo ppo rlvr grpo policy gradients" },
    { path: "lectures/01-overview-tokenization.md",   label: "L01 · Overview & Tokenization",group: "KB Lectures",     keywords: "bpe tokenization bytes vocabulary" },
    { path: "lectures/02-pytorch-resource-accounting.md", label: "L02 · PyTorch & Resource Acct.", group: "KB Lectures", keywords: "flops 6nd memory bf16 adamw mfu" },
    { path: "lectures/03-architectures-hyperparameters.md", label: "L03 · Architectures & HPs", group: "KB Lectures",  keywords: "prenorm rmsnorm swiglu rope gqa" },
    { path: "lectures/04-attention-alternatives-moe.md", label: "L04 · Attention Alternatives & MoE", group: "KB Lectures", keywords: "linear attention mamba gated deltanet sparse moe routing sparsity load balancing" },
    { path: "lectures/05-gpus.md",                    label: "L05 · GPUs & TPUs",            group: "KB Lectures",     keywords: "hbm sram roofline flashattention occupancy tpu" },
    { path: "lectures/06-kernels-triton.md",          label: "L06 · Kernels & Triton",       group: "KB Lectures",     keywords: "fusion triton cuda softmax tiled matmul bank conflict occupancy" },
    { path: "lectures/07-parallelism-in-code.md",     label: "L07 · Parallelism in Code",    group: "KB Lectures",     keywords: "nccl allreduce sharding distributed collectives" },
    { path: "lectures/08-parallelism-at-scale.md",    label: "L08 · Parallelism at Scale",   group: "KB Lectures",     keywords: "zero fsdp dp tp pp expert context topology" },
    { path: "lectures/09-scaling-laws-basics.md",     label: "L09 · Scaling Laws Basics",    group: "KB Lectures",     keywords: "power laws chinchilla isoflop compute optimal" },
    { path: "lectures/10-inference.md",               label: "L10 · Inference",              group: "KB Lectures",     keywords: "prefill decode kv cache pagedattention speculative" },
    { path: "lectures/11-scaling-laws-details.md",    label: "L11 · Scaling Laws Details",   group: "KB Lectures",     keywords: "mup wsd data constrained overtraining" },
    { path: "lectures/12-evaluation.md",              label: "L12 · Evaluation",             group: "KB Lectures",     keywords: "perplexity bpb mmlu elo judge" },
    { path: "lectures/13-data-curation.md",           label: "L13 · Data I — Sources",       group: "KB Lectures",     keywords: "common crawl warc dclm nemotron copyright" },
    { path: "lectures/14-data-processing.md",         label: "L14 · Data II — Filtering",    group: "KB Lectures",     keywords: "dedup minhash lsh bloom fasttext quality" },
    { path: "lectures/15-alignment-sft-rlhf.md",      label: "L15 · SFT & RLHF",             group: "KB Lectures",     keywords: "sft reward model bradley terry ppo dpo" },
    { path: "lectures/16-alignment-rlvr.md",          label: "L16 · RLVR & Reasoning",       group: "KB Lectures",     keywords: "rlvr grpo dr grpo reasoning verifier" },
    { path: "lectures/17-multimodal.md",              label: "L17 · Multimodal Models",      group: "KB Lectures",     keywords: "clip siglip llava qwen-vl chameleon vit vision images" },
    { path: "lectures/20-policy-gradients-2025.md",   label: "Extra · Policy Gradients (2025)", group: "KB Lectures",  keywords: "reinforce ppo grpo kl baseline" },
    { path: "lectures/18-guest-dan-fu-inference-2026.md", label: "L18 · Guest: Dan Fu", group: "KB Lectures",  keywords: "dan fu megakernel thunderkittens parcae disaggregation" },
    { path: "lectures/19-guests-without-recordings.md", label: "Guests Without Recordings",  group: "KB Lectures",     keywords: "daniel selsam qwen llama junyang lin mike lewis" },
  ];

  const UNITS = ["Basics", "Systems", "Scaling laws", "Data", "Alignment", "Guest"];
  const UNIT_CLASS = { "Basics": "basics", "Systems": "systems", "Scaling laws": "scaling", "Data": "data", "Alignment": "alignment", "Guest": "guest" };

  // "The Why" narrative companion — parts mirror the source study book.
  const BOOK_PARTS = [
    { part: "I",   name: "Foundations",            blurb: "Why we tokenize, and why one number governs the cost of everything.", ids: [1, 2, 3] },
    { part: "II",  name: "The Machine",            blurb: "More parameters per FLOP, and the hardware that actually runs them.", ids: [4, 5, 6] },
    { part: "III", name: "Scale",                  blurb: "One computer made of thousands, and the laws that let you bet on it.", ids: [7, 8, 9, 10, 11] },
    { part: "IV",  name: "Knowing Whether It Works", blurb: "There is no one true number.", ids: [12] },
    { part: "V",   name: "Data",                   blurb: "The wasteland, and how to mine it.", ids: [13, 14] },
    { part: "VI",  name: "Alignment & Multimodality", blurb: "Turning raw next-token potential into something useful — and teaching it to see.", ids: [15, 16, 17, 20] },
    { part: "VII", name: "The Frontier",           blurb: "Where inference engineering meets model architecture.", ids: [18] },
  ];

  // Simplified-Chinese strings for the book view (信达雅 translation; technical terms kept in English).
  const BOOK_ZH = {
    titles: {
      1: "概览与分词", 2: "PyTorch 与资源核算", 3: "架构与超参数", 4: "注意力替代方案与混合专家 (MoE)",
      5: "GPU 与 TPU", 6: "Kernel 与 Triton", 7: "并行 · 代码篇", 8: "并行 · 规模篇",
      9: "Scaling Laws · 基础", 10: "推理", 11: "Scaling Laws · 细节", 12: "评估",
      13: "数据 I · 来源与数据集", 14: "数据 II · 过滤、去重与混合", 15: "中期训练与后训练 · SFT 与 RLHF",
      16: "可验证奖励的强化学习", 17: "多模态模型", 20: "从零实现策略梯度", 18: "全栈推理创新（Dan Fu 特邀）",
    },
    kickers: {
      1: "效率即一切；字母表的难题。", 2: "拿出草稿纸：六倍定律。", 3: "Transformer 的趋同进化。",
      4: "每个 token 少花一点：更便宜的注意力，和会睡觉的专家。", 5: "仓库与工厂。", 6: "让魔法不再神秘。",
      7: "同一份脚本，各算一片。", 8: "把数据中心当作一台计算机。", 9: "以小见大，预测大模型。",
      10: "一切都关乎内存。", 11: "实验室真正使用的配方。", 12: "没有唯一正确的数字。",
      13: "数据不会从天而降。", 14: "估计、打分、保留。", 15: "从原始潜能到得力助手。",
      16: "当你能验证答案时。", 17: "教语言模型看见世界。", 20: "奖优罚劣。", 18: "输入电力，输出智能——打通整个技术栈。",
    },
    parts: {
      "I":   { name: "基础",            blurb: "为何要分词，以及为何单单一个数字就决定了一切的成本。" },
      "II":  { name: "机器",            blurb: "用同等算力换来更多参数，以及真正运行它们的硬件。" },
      "III": { name: "规模",            blurb: "由千卡汇成的一台计算机，以及让你敢于下注的定律。" },
      "IV":  { name: "如何判断它是否奏效", blurb: "没有唯一正确的数字。" },
      "V":   { name: "数据",            blurb: "荒原，以及如何从中开采。" },
      "VI":  { name: "对齐与多模态",    blurb: "把原始的下一词预测潜能，化为真正有用的助手——并教它看见世界。" },
      "VII": { name: "前沿",            blurb: "当推理系统工程与模型架构深度融合。" },
    },
    ui: {
      h1a: "语言模型，", h1b: "讲透",
      intro: "讲义页面讲「是什么」和「怎么做」，这里讲另一半：「为什么」。为什么要分词，为什么矩阵乘法是唯一要紧的运算，为什么千亿参数的模型归根结底是个搬运内存的问题，以及全栈推理创新会把我们带向何方。公式才是点睛之笔。",
      credit: "改写自 <a href='https://platers.github.io/cs336-feynman/index.html' target='_blank' rel='noopener'><b>The CS336 Lectures — A Study Book in the Feynman Tradition</b></a>（platers.github.io），谨此致谢。章节脉络沿用原书，文字重写，力求凝练。内容基于斯坦福 CS336（Hashimoto 与 Liang 主讲，另含 2026 年春季 Dan Fu 的特邀讲座）。",
      openLecture: "讲义与测验",
      kbDeepDive: "知识库笔记",
      watchGuest: "观看讲座视频",
      minRead: "分钟",
      tocLabel: "导读", back: "返回", backTtl: "全部讲义与测验",
      wholeStackTitle: "把所有讲次串成一个完整的技术栈",
      wholeStackDesc: "架构全景、讲次依赖图、公式速查表、作业 1–5，以及 2025 到 2026 课程有哪些变化。",
      wholeStackCta: "打开全景图",
    },
  };

  window.CS336 = window.CS336 || {};
  window.LECTURES = window.LECTURES || {};
  window.ESSAYS = window.ESSAYS || {};
  window.ESSAYS_ZH = window.ESSAYS_ZH || {};

  function registerLecture(L) {
    if (!L || typeof L.id !== "number") { console.warn("registerLecture: bad lecture", L); return; }
    window.LECTURES[L.id] = L;
  }
  function registerEssay(id, E) {
    if (typeof id !== "number" || !E) { console.warn("registerEssay: bad essay", id); return; }
    window.ESSAYS[id] = E;
  }
  function registerEssayZh(id, E) {
    if (typeof id !== "number" || !E) { console.warn("registerEssayZh: bad essay", id); return; }
    window.ESSAYS_ZH[id] = E;
  }
  function getEssay(id) { return window.ESSAYS[id] || null; }
  function getEssayZh(id) { return window.ESSAYS_ZH[id] || null; }
  function hasEssay(id) { return !!window.ESSAYS[id]; }

  function catalogEntry(id) { return CATALOG.find(c => c.id === id) || null; }
  function hasContent(id) { return !!window.LECTURES[id]; }
  // What a lecture is called: "Lecture 7", "L07" and "07", or "Extra" for one outside the 2026 schedule.
  const isExtra = id => !!(catalogEntry(id) || {}).extra;
  const lecNum = id => isExtra(id) ? "+" : String(id).padStart(2, "0");
  const lecCode = id => isExtra(id) ? "Extra" : "L" + lecNum(id);
  const lecName = id => isExtra(id) ? "Extra lecture" : "Lecture " + id;
  // The lecture before or after this one in reading order, or null.
  function lecStep(id, by) {
    const ids = CATALOG.filter(c => c.type !== "guest" && hasContent(c.id)).map(c => c.id);
    return ids[ids.indexOf(id) + by] || null;
  }

  // ---- progress (localStorage) ----
  const PKEY = "cs336_companion_v1";
  const LEC_2025 = { 7: 8, 8: 7, 17: 20 };
  function loadProgress() {
    let p = null;
    try { p = JSON.parse(localStorage.getItem(PKEY)); } catch (e) {}
    if (!p || !p.lectures) return { lectures: {}, edition: 2026 };
    // Saves from before the site moved to 2026 numbering: carry each record to the lecture's new number.
    if (p.edition !== 2026) {
      p.lectures = Object.fromEntries(Object.entries(p.lectures).map(([id, rec]) => [LEC_2025[id] || id, rec]));
      p.edition = 2026;
      saveProgress(p);
    }
    return p;
  }
  function saveProgress(p) { try { localStorage.setItem(PKEY, JSON.stringify(p)); } catch (e) {} }
  function getLec(id) {
    const p = loadProgress();
    return p.lectures[id] || { read: false, quiz: null };
  }
  function setLec(id, patch) {
    const p = loadProgress();
    p.lectures[id] = Object.assign({ read: false, quiz: null }, p.lectures[id] || {}, patch);
    saveProgress(p);
    return p.lectures[id];
  }
  function resetProgress() { saveProgress({ lectures: {}, edition: 2026 }); }

  // ---- quiz scores ----
  function hash(str, h) {
    h = h === undefined ? 2166136261 : h;
    for (let i = 0; i < str.length; i++) h = Math.imul(h ^ str.charCodeAt(i), 16777619);
    return h >>> 0;
  }
  // Saved answers are option indices, so they only mean anything against the same questions.
  function quizSig(questions) {
    return questions.reduce((h, q) => hash([q.id, q.q, q.answer].concat(q.options).join("\u0001"), h), undefined);
  }
  // Score of the most recent finished attempt as { score, total }, or null. It carries its own
  // total because a quiz can gain or lose questions after it was taken.
  function quizLast(id) {
    const quiz = getLec(id).quiz, questions = (window.LECTURES[id] || {}).quiz;
    if (!quiz) return null;
    if (quiz.last && typeof quiz.last.score === "number") return quiz.last;
    // Saves from before `last` existed: re-mark the finished attempt if it is still there,
    // otherwise the old best score is the only one on record.
    if (quiz.submitted && questions && quiz.sig === quizSig(questions)) {
      return { score: questions.filter(q => (quiz.answers || {})[q.id] === q.answer).length, total: questions.length };
    }
    return typeof quiz.best === "number" ? { score: quiz.best, total: quiz.total || quizTotal(id) } : null;
  }
  function quizTotal(id) {
    return (window.LECTURES[id] && window.LECTURES[id].quiz) ? window.LECTURES[id].quiz.length : 0;
  }

  // small util: escape + math render hook
  function esc(s) { return String(s == null ? "" : s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }
  function renderMath(el) {
    if (window.renderMathInElement) {
      try {
        // NOTE: "$" is intentionally NOT a delimiter — literal dollar amounts ($100M) must
        // not be parsed as math. Inline math uses \( \), display uses \[ \].
        window.renderMathInElement(el, {
          delimiters: [
            { left: "\\[", right: "\\]", display: true },
            { left: "\\(", right: "\\)", display: false },
          ],
          throwOnError: false,
        });
      } catch (e) {}
    }
  }

  Object.assign(window.CS336, {
    CATALOG, UNITS, UNIT_CLASS, UNIT_KB, LECTURE_META, KB_CATALOG, BOOK_PARTS, BOOK_ZH,
    registerLecture, registerEssay, registerEssayZh, getEssay, getEssayZh, hasEssay, catalogEntry, lectureMeta, hasContent,
    lecNum, lecCode, lecName, lecStep,
    loadProgress, saveProgress, getLec, setLec, resetProgress,
    hash, quizSig, quizLast, quizTotal, esc, renderMath,
  });
  // convenience globals for data files
  window.registerLecture = registerLecture;
  window.registerEssay = registerEssay;
  window.registerEssayZh = registerEssayZh;
})();
