/* CS336 Companion — core: catalog, registry, progress storage */
(function () {
  "use strict";

  // Static catalog: source of truth for the homepage listing and lecture headers.
  // Content (overview/sections/quiz) is registered separately by lectures/lecture-XX.js.
  const CATALOG = [
    { id: 1,  unit: "Basics",       type: "exec",   title: "Overview & Tokenization",            by: "Percy Liang",      topics: ["BPE", "accuracy = efficiency × resources", "6ND"], kicker: "Efficiency is the whole game; the problem of the alphabet." },
    { id: 2,  unit: "Basics",       type: "exec",   title: "PyTorch & Resource Accounting",      by: "Percy Liang",      topics: ["FLOPs", "memory", "bf16/fp32", "MFU"], kicker: "Get your napkins out: the rule of six." },
    { id: 3,  unit: "Basics",       type: "slides", title: "Architectures & Hyperparameters",    by: "Tatsu Hashimoto",  topics: ["pre-norm", "RoPE", "SwiGLU", "GQA"], kicker: "The convergent evolution of the Transformer." },
    { id: 4,  unit: "Basics",       type: "slides", title: "Mixture of Experts",                 by: "Tatsu Hashimoto",  topics: ["routing", "sparsity", "load balancing"], kicker: "How to add parameters without paying dense FLOPs for them." },
    { id: 5,  unit: "Systems",      type: "slides", title: "GPUs",                               by: "Tatsu Hashimoto",  topics: ["memory hierarchy", "roofline", "occupancy"], kicker: "The warehouse and the factory." },
    { id: 6,  unit: "Systems",      type: "exec",   title: "Kernels & Triton",                   by: "Tatsu Hashimoto",  topics: ["fusion", "FlashAttention", "Triton"], kicker: "Making the magic less magic." },
    { id: 7,  unit: "Systems",      type: "slides", title: "Parallelism (Basics)",               by: "Tatsu Hashimoto",  topics: ["data/tensor/pipeline", "collectives"], kicker: "The datacenter as one computer." },
    { id: 8,  unit: "Systems",      type: "exec",   title: "Parallelism (Implementation)",       by: "Percy Liang",      topics: ["all-reduce", "FSDP", "sharding"], kicker: "The same lessons, written in code." },
    { id: 9,  unit: "Scaling laws", type: "slides", title: "Scaling Laws (Basics)",              by: "Tatsu Hashimoto",  topics: ["power laws", "Chinchilla", "IsoFLOP"], kicker: "Learning small to predict large." },
    { id: 10, unit: "Systems",      type: "exec",   title: "Inference",                          by: "Percy Liang",      topics: ["prefill/decode", "KV cache", "speculative"], kicker: "It's all about the memory." },
    { id: 11, unit: "Scaling laws", type: "slides", title: "Scaling Laws (Details)",             by: "Tatsu Hashimoto",  topics: ["hyperparam transfer", "μP", "data-constrained"], kicker: "The recipes the labs actually use." },
    { id: 12, unit: "Data",         type: "exec",   title: "Evaluation",                         by: "Percy Liang",      topics: ["perplexity", "MMLU", "LM-as-judge"], kicker: "There is no one true number." },
    { id: 13, unit: "Data",         type: "exec",   title: "Data I — Curation",                  by: "Percy Liang",      topics: ["Common Crawl", "HTML→text", "filtering"], kicker: "Data does not fall from the sky." },
    { id: 14, unit: "Data",         type: "exec",   title: "Data II — Processing",               by: "Percy Liang",      topics: ["dedup", "MinHash", "quality classifiers"], kicker: "Estimate, score, keep." },
    { id: 15, unit: "Alignment",    type: "slides", title: "Alignment — SFT & RLHF",             by: "Tatsu Hashimoto",  topics: ["SFT", "reward models", "PPO"], kicker: "From raw potential to a useful assistant." },
    { id: 16, unit: "Alignment",    type: "slides", title: "Alignment — RL & Verifiable Rewards",by: "Tatsu Hashimoto",  topics: ["RLVR", "GRPO", "reasoning"], kicker: "When you can check the answer." },
    { id: 17, unit: "Alignment",    type: "exec",   title: "Alignment — Policy Gradients",       by: "Percy Liang",      topics: ["REINFORCE", "DPO", "GRPO"], kicker: "Upweight the good, downweight the bad." },
    { id: 18, unit: "Guest",        type: "guest",  editionTag: "S2026 Guest", label: "S2026 Guest · L18", badgeText: "Transcript + KB notes", title: "Full-Stack Inference Innovation", by: "Dan Fu", topics: ["megakernels", "Parcae", "serving", "H100/B200"], kicker: "Electricity in, intelligence out — optimize the whole stack.", kbHref: "kb.html#doc=lectures%2F18-guest-dan-fu-inference-2026.md" },
    { id: 19, unit: "Guest",        type: "guest",  editionTag: "S2025 Status", label: "S2025 L18–L19", badgeText: "No public transcript/slides", title: "Guest Lectures — Qwen & Llama", by: "Junyang Lin & Mike Lewis", topics: ["open models", "status stub"], kbHref: "kb.html#doc=lectures%2F19-guest-qwen-llama-status.md" },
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
    1:  { kb: "lectures/01-overview-tokenization.md",          v25: "https://www.youtube.com/watch?v=SQ3fZ1sAqXI", v26: "https://www.youtube.com/watch?v=JuoVZkPBiKk&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=1", src: "https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_01.py",                   asn: "Assignment 1: Basics",                   asnUrl: "https://github.com/stanford-cs336/assignment1-basics/tree/spring2025",  prereqs: [],       next: [2,3,10,12,14] },
    2:  { kb: "lectures/02-pytorch-resource-accounting.md",    v25: "https://www.youtube.com/watch?v=msHyYioAyNE", v26: "https://www.youtube.com/watch?v=kuYAsz7zspQ&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=2", src: "https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_02.py",                   asn: "Assignment 1: Basics",                   asnUrl: "https://github.com/stanford-cs336/assignment1-basics/tree/spring2025",  prereqs: [1],      next: [3,5,6,7,9,10] },
    3:  { kb: "lectures/03-architectures-hyperparameters.md",  v25: "https://www.youtube.com/watch?v=ptFiH_bHnJw", v26: "https://www.youtube.com/watch?v=lVynu4bo1rY&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=3", src: "https://github.com/stanford-cs336/spring2025-lectures/blob/main/nonexecutable/2025%20Lecture%203%20-%20architecture.pdf", asn: "Assignment 1: Basics",              asnUrl: "https://github.com/stanford-cs336/assignment1-basics/tree/spring2025",  prereqs: [1,2],    next: [4,6,10,11] },
    4:  { kb: "lectures/04-mixture-of-experts.md",             v25: "https://www.youtube.com/watch?v=LPv1KfUXLCo", v26: "https://www.youtube.com/watch?v=cKSwj_qZ8Jg&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=4", src: "https://github.com/stanford-cs336/spring2025-lectures/blob/main/nonexecutable/2025%20Lecture%204%20-%20MoEs.pdf", asn: "",                                  asnUrl: "",                                                                 prereqs: [2,3],    next: [7,8,10,11,18] },
    5:  { kb: "lectures/05-gpus.md",                           v25: "https://www.youtube.com/watch?v=6OBtO9niT00", v26: "https://www.youtube.com/watch?v=izZba4UA7iY&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=5", src: "https://github.com/stanford-cs336/spring2025-lectures/blob/main/nonexecutable/2025%20Lecture%205%20-%20GPUs.pdf", asn: "Assignment 2: Systems",             asnUrl: "https://github.com/stanford-cs336/assignment2-systems/tree/spring2025", prereqs: [2],      next: [6,7,10,18] },
    6:  { kb: "lectures/06-kernels-triton.md",                 v25: "https://www.youtube.com/watch?v=E8Mju53VB00", v26: "https://www.youtube.com/watch?v=xnDHaNUvHBg&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=6", src: "https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_06.py",                   asn: "Assignment 2: Systems",                  asnUrl: "https://github.com/stanford-cs336/assignment2-systems/tree/spring2025", prereqs: [2,5],    next: [8,10,18] },
    7:  { kb: "lectures/07-parallelism-basics.md",             v25: "https://www.youtube.com/watch?v=l1RJcDjzK8M", v26: "https://www.youtube.com/watch?v=SzpOcwdIL0Y&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=7", src: "https://github.com/stanford-cs336/spring2025-lectures/blob/main/nonexecutable/2025%20Lecture%207%20-%20Parallelism%20basics.pdf", asn: "Assignment 2: Systems",             asnUrl: "https://github.com/stanford-cs336/assignment2-systems/tree/spring2025", prereqs: [2,4,5],  next: [8,10,16,17] },
    8:  { kb: "lectures/08-parallelism-implementation.md",     v25: "https://www.youtube.com/watch?v=LHpr5ytssLo", v26: "https://www.youtube.com/watch?v=6-cXp-aOmdg&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=8", src: "https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_08.py",                   asn: "Assignment 2: Systems",                  asnUrl: "https://github.com/stanford-cs336/assignment2-systems/tree/spring2025", prereqs: [6,7],    next: [10,17,18] },
    9:  { kb: "lectures/09-scaling-laws-basics.md",            v25: "https://www.youtube.com/watch?v=6Q-ESEmDf4Q", v26: "https://www.youtube.com/watch?v=Q15rhEWZPQ4&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=9", src: "https://github.com/stanford-cs336/spring2025-lectures/blob/main/nonexecutable/2025%20Lecture%209%20-%20Scaling%20laws%20basics.pdf", asn: "Assignment 3: Scaling",             asnUrl: "https://github.com/stanford-cs336/assignment3-scaling/tree/spring2025", prereqs: [1,2,3],  next: [11,13,14] },
    10: { kb: "lectures/10-inference.md",                      v25: "https://www.youtube.com/watch?v=fcgPYo3OtV0", v26: "https://www.youtube.com/watch?v=EfM546A79aM&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=10", src: "https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_10.py",                  asn: "",                                       asnUrl: "",                                                                 prereqs: [1,3,5,6],next: [16,17,18] },
    11: { kb: "lectures/11-scaling-laws-details.md",           v25: "https://www.youtube.com/watch?v=OSYuUqGBQxw", v26: "https://www.youtube.com/watch?v=vTfEyOyzV9E&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=11", src: "https://github.com/stanford-cs336/spring2025-lectures/blob/main/nonexecutable/2025%20Lecture%2011%20-%20Scaling%20details.pdf", asn: "Assignment 3: Scaling",            asnUrl: "https://github.com/stanford-cs336/assignment3-scaling/tree/spring2025", prereqs: [2,3,4,9],next: [13,14] },
    12: { kb: "lectures/12-evaluation.md",                     v25: "https://www.youtube.com/watch?v=x-R5l2HsXqM", v26: "https://www.youtube.com/watch?v=JpAxdTWQJxM&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=12", src: "https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_12.py",                  asn: "",                                       asnUrl: "",                                                                 prereqs: [1,9],    next: [13,14,15,16] },
    13: { kb: "lectures/13-data-curation.md",                  v25: "https://www.youtube.com/watch?v=WePxmeXU1xg", v26: "https://www.youtube.com/watch?v=-qm0ln33G24&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=13", src: "https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_13.py",                  asn: "Assignment 4: Data",                     asnUrl: "https://github.com/stanford-cs336/assignment4-data/tree/spring2025",    prereqs: [1,9,12], next: [14,15,16] },
    14: { kb: "lectures/14-data-processing.md",                v25: "https://www.youtube.com/watch?v=9Cd0THLS1t0", v26: "https://www.youtube.com/watch?v=5sxHosTLPF8&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=14", src: "https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_14.py",                  asn: "Assignment 4: Data",                     asnUrl: "https://github.com/stanford-cs336/assignment4-data/tree/spring2025",    prereqs: [1,12,13],next: [15,16,17] },
    15: { kb: "lectures/15-alignment-sft-rlhf.md",             v25: "https://www.youtube.com/watch?v=Dfu7vC9jo4w", v26: "https://www.youtube.com/watch?v=2oH6PWPrYFo&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=15", src: "https://github.com/stanford-cs336/spring2025-lectures/blob/main/nonexecutable/2025%20Lecture%2015%20-%20RLHF%20Alignment.pdf", asn: "Assignment 5: Alignment & Reasoning RL", asnUrl: "https://github.com/stanford-cs336/assignment5-alignment/tree/spring2025",      prereqs: [12,13,14],next: [16,17] },
    16: { kb: "lectures/16-alignment-rlvr.md",                 v25: "https://www.youtube.com/watch?v=46f2QTDB08Q", v26: "https://www.youtube.com/watch?v=dIFAi87Ws4E&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=16", src: "https://github.com/stanford-cs336/spring2025-lectures/blob/main/nonexecutable/2025%20Lecture%2016%20-%20RLVR.pdf", asn: "Assignment 5: Alignment & Reasoning RL", asnUrl: "https://github.com/stanford-cs336/assignment5-alignment/tree/spring2025",      prereqs: [10,12,15],next: [17] },
    17: { kb: "lectures/17-alignment-policy-gradients.md",     v25: "https://www.youtube.com/watch?v=JdGFdViaOJk", v26: "https://www.youtube.com/watch?v=26FtD08ZpOU&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=17", src: "https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_17.py",                  asn: "Assignment 5: Alignment & Reasoning RL", asnUrl: "https://github.com/stanford-cs336/assignment5-alignment/tree/spring2025",      prereqs: [7,10,15,16],next: [] },
    18: { kb: "lectures/18-guest-dan-fu-inference-2026.md",    v25: "",                                             v26: "https://www.youtube.com/watch?v=9EEm4iMAF5s&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=18", src: "",                                                                                              asn: "",                                       asnUrl: "",                                                             prereqs: [4,5,6,8,10],next: [] },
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
    { path: "lectures/04-mixture-of-experts.md",      label: "L04 · Mixture of Experts",     group: "KB Lectures",     keywords: "moe routing sparsity load balancing" },
    { path: "lectures/05-gpus.md",                    label: "L05 · GPUs",                   group: "KB Lectures",     keywords: "hbm sram roofline flashattention occupancy tpu" },
    { path: "lectures/06-kernels-triton.md",          label: "L06 · Kernels & Triton",       group: "KB Lectures",     keywords: "fusion triton cuda xla softmax" },
    { path: "lectures/07-parallelism-basics.md",      label: "L07 · Parallelism Basics",     group: "KB Lectures",     keywords: "zero fsdp dp tp pp collectives" },
    { path: "lectures/08-parallelism-implementation.md", label: "L08 · Parallelism Impl.",   group: "KB Lectures",     keywords: "nccl allreduce sharding distributed" },
    { path: "lectures/09-scaling-laws-basics.md",     label: "L09 · Scaling Laws Basics",    group: "KB Lectures",     keywords: "power laws chinchilla isoflop compute optimal" },
    { path: "lectures/10-inference.md",               label: "L10 · Inference",              group: "KB Lectures",     keywords: "prefill decode kv cache pagedattention speculative" },
    { path: "lectures/11-scaling-laws-details.md",    label: "L11 · Scaling Laws Details",   group: "KB Lectures",     keywords: "mup wsd data constrained overtraining" },
    { path: "lectures/12-evaluation.md",              label: "L12 · Evaluation",             group: "KB Lectures",     keywords: "perplexity bpb mmlu elo judge" },
    { path: "lectures/13-data-curation.md",           label: "L13 · Data I — Curation",      group: "KB Lectures",     keywords: "common crawl warc dclm nemotron copyright" },
    { path: "lectures/14-data-processing.md",         label: "L14 · Data II — Processing",   group: "KB Lectures",     keywords: "dedup minhash lsh bloom fasttext quality" },
    { path: "lectures/15-alignment-sft-rlhf.md",      label: "L15 · SFT & RLHF",             group: "KB Lectures",     keywords: "sft reward model bradley terry ppo dpo" },
    { path: "lectures/16-alignment-rlvr.md",          label: "L16 · RLVR & Reasoning",       group: "KB Lectures",     keywords: "rlvr grpo dr grpo reasoning verifier" },
    { path: "lectures/17-alignment-policy-gradients.md", label: "L17 · Policy Gradients",    group: "KB Lectures",     keywords: "reinforce ppo grpo kl multimodal" },
    { path: "lectures/18-guest-dan-fu-inference-2026.md", label: "L18 · Guest: Dan Fu (S2026)", group: "KB Lectures",  keywords: "dan fu megakernel thunderkittens parcae disaggregation" },
    { path: "lectures/19-guest-qwen-llama-status.md", label: "L19 · Qwen/Llama (Status)",    group: "KB Lectures",     keywords: "qwen llama junyang lin mike lewis status" },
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
    { part: "VI",  name: "Alignment",              blurb: "Turning raw next-token potential into something useful.", ids: [15, 16, 17] },
    { part: "VII", name: "The Frontier",           blurb: "Where inference engineering meets model architecture.", ids: [18] },
  ];

  // Simplified-Chinese strings for the book view (信达雅 translation; technical terms kept in English).
  const BOOK_ZH = {
    titles: {
      1: "概览与分词", 2: "PyTorch 与资源核算", 3: "架构与超参数", 4: "混合专家 (MoE)",
      5: "GPU", 6: "Kernel 与 Triton", 7: "并行 · 基础", 8: "并行 · 实现",
      9: "Scaling Laws · 基础", 10: "推理", 11: "Scaling Laws · 细节", 12: "评估",
      13: "数据 I · 采集", 14: "数据 II · 处理", 15: "对齐 · SFT 与 RLHF",
      16: "对齐 · RL 与可验证奖励", 17: "对齐 · 策略梯度", 18: "全栈推理创新（Dan Fu · S2026 特邀）",
    },
    kickers: {
      1: "效率即一切；字母表的难题。", 2: "拿出草稿纸：六倍定律。", 3: "Transformer 的趋同进化。",
      4: "如何在不增加稠密算力的前提下扩展参数。", 5: "仓库与工厂。", 6: "让魔法不再神秘。",
      7: "把数据中心当作一台计算机。", 8: "同样的道理，再用代码写一遍。", 9: "以小见大，预测大模型。",
      10: "一切都关乎内存。", 11: "实验室真正使用的配方。", 12: "没有唯一正确的数字。",
      13: "数据不会从天而降。", 14: "估计、打分、保留。", 15: "从原始潜能到得力助手。",
      16: "当你能验证答案时。", 17: "奖优罚劣。", 18: "输入电力，输出智能——打通整个技术栈。",
    },
    parts: {
      "I":   { name: "基础",            blurb: "为何要分词，以及为何单单一个数字就决定了一切的成本。" },
      "II":  { name: "机器",            blurb: "用同等算力换来更多参数，以及真正运行它们的硬件。" },
      "III": { name: "规模",            blurb: "由千卡汇成的一台计算机，以及让你敢于下注的定律。" },
      "IV":  { name: "如何判断它是否奏效", blurb: "没有唯一正确的数字。" },
      "V":   { name: "数据",            blurb: "荒原，以及如何从中开采。" },
      "VI":  { name: "对齐",            blurb: "把原始的下一词预测潜能，化为真正有用的东西。" },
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
      wholeStackTitle: "把 18 讲串成一个完整的技术栈",
      wholeStackDesc: "架构全景、讲次依赖图、公式速查表、作业 1–5，以及 2025 与 2026 两届课程的变化。",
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

  // ---- progress (localStorage) ----
  const PKEY = "cs336_companion_v1";
  function loadProgress() {
    try { return JSON.parse(localStorage.getItem(PKEY)) || { lectures: {} }; }
    catch (e) { return { lectures: {} }; }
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
  function resetProgress() { saveProgress({ lectures: {} }); }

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
    loadProgress, saveProgress, getLec, setLec, resetProgress,
    hash, quizSig, quizLast, quizTotal, esc, renderMath,
  });
  // convenience globals for data files
  window.registerLecture = registerLecture;
  window.registerEssay = registerEssay;
  window.registerEssayZh = registerEssayZh;
})();
