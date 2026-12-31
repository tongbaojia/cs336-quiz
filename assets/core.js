/* CS336 Companion — core: catalog, registry, progress storage */
(function () {
  "use strict";

  // Static catalog: source of truth for the homepage listing and lecture headers, in reading order.
  // Numbers and titles follow Spring 2026. Content (overview/sections/quiz) is registered separately
  // by lectures/lecture-XX.js. Lecture 20 is not on the 2026 schedule: `extra` marks it.
  const CATALOG = [
    { id: 1,  unit: "Basics",       type: "exec",   title: "Overview & Tokenization",            by: "Percy Liang",      topics: ["BPE", "accuracy = efficiency × resources", "6ND"], kicker: "A machine reads only numbers. What should get one?" },
    { id: 2,  unit: "Basics",       type: "exec",   title: "PyTorch & Resource Accounting",      by: "Percy Liang",      topics: ["einops", "FLOPs", "memory", "arithmetic intensity"], kicker: "Six operations per parameter per token, and a napkin." },
    { id: 3,  unit: "Basics",       type: "slides", title: "Architectures & Hyperparameters",    by: "Tatsu Hashimoto",  topics: ["pre-norm", "RoPE", "SwiGLU", "GQA"], kicker: "How a signal survives eighty layers." },
    { id: 4,  unit: "Basics",       type: "slides", title: "Attention Alternatives & Mixture of Experts", by: "Tatsu Hashimoto", topics: ["linear attention", "Mamba-2", "sparse attention", "MoE routing"], kicker: "Take notes or keep an index, and ask only a few of the clerks." },
    { id: 5,  unit: "Systems",      type: "slides", title: "GPUs & TPUs",                        by: "Tatsu Hashimoto",  topics: ["memory hierarchy", "roofline", "systolic arrays"], kicker: "The fastest cook in the world, with a very slow assistant." },
    { id: 6,  unit: "Systems",      type: "exec",   title: "Kernels & Triton",                   by: "Percy Liang",      topics: ["profiling", "tiling", "fusion", "FlashAttention"], kicker: "The same arithmetic, eleven times slower. Where did the time go?" },
    { id: 7,  unit: "Systems",      type: "exec",   title: "Parallelism in Code",                by: "Percy Liang",      topics: ["collectives", "torch.distributed", "data/tensor/pipeline"], kicker: "Four people, four cards, and only notes to pass." },
    { id: 8,  unit: "Systems",      type: "slides", title: "Parallelism at Scale",               by: "Tatsu Hashimoto",  topics: ["ZeRO & FSDP", "network topology", "3D parallelism"], kicker: "Stop keeping copies that nobody needs." },
    { id: 9,  unit: "Scaling laws", type: "slides", title: "Scaling Laws (Basics)",              by: "Tatsu Hashimoto",  topics: ["power laws", "Chinchilla", "IsoFLOP"], kicker: "10,000 GPUs, one month, one try. How big a model?" },
    { id: 10, unit: "Systems",      type: "exec",   title: "Inference",                          by: "Percy Liang",      topics: ["prefill/decode", "KV cache", "speculative decoding"], kicker: "First you carry the weights, then you carry the luggage." },
    { id: 11, unit: "Scaling laws", type: "slides", title: "Scaling Laws (Details)",             by: "Tatsu Hashimoto",  topics: ["WSD", "μP", "Muon", "data-constrained"], kicker: "Which way each knob turns, and whether the comparison was fair." },
    { id: 12, unit: "Data",         type: "exec",   title: "Evaluation",                         by: "Percy Liang",      topics: ["perplexity", "MMLU", "arenas", "agent benchmarks"], kicker: "One model, one exam, three different scores." },
    { id: 13, unit: "Data",         type: "exec",   title: "Data I — Sources & Datasets",        by: "Percy Liang",      topics: ["Common Crawl", "copyright", "corpora"], kicker: "Follow one recipe from the web into a model." },
    { id: 14, unit: "Data",         type: "exec",   title: "Data II — Filtering, Dedup & Mixing", by: "Percy Liang",     topics: ["quality classifiers", "MinHash", "mixing", "synthetic data"], kicker: "Write down what “good” means. You'll find you can't." },
    { id: 15, unit: "Alignment",    type: "slides", title: "Mid- & Post-Training: SFT and RLHF", by: "Tatsu Hashimoto",  topics: ["mid-training", "SFT", "reward models", "DPO"], kicker: "It knows about Paris. It doesn't know you're asking." },
    { id: 16, unit: "Alignment",    type: "slides", title: "RL with Verifiable Rewards",         by: "Tatsu Hashimoto",  topics: ["RLVR", "GRPO", "reasoning"], kicker: "Looking for a judge who can't be flattered." },
    { id: 17, unit: "Alignment",    type: "exec",   title: "Multimodal Models",                  by: "Percy Liang",      topics: ["CLIP", "SigLIP", "LLaVA", "Qwen-VL", "Chameleon"], kicker: "How to describe a photograph in 576 cards." },
    { id: 20, unit: "Alignment",    type: "exec",   extra: true, title: "Policy Gradients from Scratch", by: "Percy Liang", topics: ["REINFORCE", "baselines", "PPO", "GRPO"], kicker: "A unit test has no slope. What do you differentiate?" },
    { id: 18, unit: "Guest",        type: "guest",  title: "Full-Stack Inference Innovation", by: "Dan Fu", topics: ["megakernels", "Parcae", "serving", "H100/B200"], kicker: "Fix the slowest part, and something else becomes the slowest part.", kbHref: "kb.html#doc=lectures%2F18-guest-dan-fu-inference-2026.md" },
    { id: 19, unit: "Guest",        type: "guest",  title: "Guest Lecture (no public recording)", by: "Daniel Selsam", topics: ["schedule entry only"], kbHref: "kb.html#doc=lectures%2F19-guests-without-recordings.md" },
  ];

  const UNIT_KB = {
    "Basics": "units/01-basics.md",
    "Systems": "units/02-systems.md",
    "Scaling laws": "units/03-scaling-laws.md",
    "Data": "units/04-data.md",
    "Alignment": "units/05-alignment.md",
  };

  // Lecture links and direct prerequisites. Keep the prerequisites equal to the table in
  // kb/dependency-graph.md; "next" is derived from them below.
  const LECTURE_META = {
    1: { kb: "lectures/01-overview-tokenization.md", v26: "https://www.youtube.com/watch?v=JuoVZkPBiKk&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=1", v25: "https://www.youtube.com/watch?v=SQ3fZ1sAqXI", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_01.py", asn: "Assignment 1: Basics", asnUrl: "https://github.com/stanford-cs336/assignment1-basics/tree/main", prereqs: [] },
    2: { kb: "lectures/02-pytorch-resource-accounting.md", v26: "https://www.youtube.com/watch?v=kuYAsz7zspQ&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=2", v25: "https://www.youtube.com/watch?v=msHyYioAyNE", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_02.py", asn: "Assignment 1: Basics", asnUrl: "https://github.com/stanford-cs336/assignment1-basics/tree/main", prereqs: [1] },
    3: { kb: "lectures/03-architectures-hyperparameters.md", v26: "https://www.youtube.com/watch?v=lVynu4bo1rY&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=3", v25: "https://www.youtube.com/watch?v=ptFiH_bHnJw", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_03.pdf", asn: "Assignment 1: Basics", asnUrl: "https://github.com/stanford-cs336/assignment1-basics/tree/main", prereqs: [1, 2] },
    4: { kb: "lectures/04-attention-alternatives-moe.md", v26: "https://www.youtube.com/watch?v=cKSwj_qZ8Jg&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=4", v25: "https://www.youtube.com/watch?v=LPv1KfUXLCo", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_04.pdf", asn: "", asnUrl: "", prereqs: [3] },
    5: { kb: "lectures/05-gpus.md", v26: "https://www.youtube.com/watch?v=izZba4UA7iY&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=5", v25: "https://www.youtube.com/watch?v=6OBtO9niT00", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_05.pdf", asn: "Assignment 2: Systems", asnUrl: "https://github.com/stanford-cs336/assignment2-systems/tree/main", prereqs: [2, 3] },
    6: { kb: "lectures/06-kernels-triton.md", v26: "https://www.youtube.com/watch?v=xnDHaNUvHBg&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=6", v25: "https://www.youtube.com/watch?v=E8Mju53VB00", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_06.py", asn: "Assignment 2: Systems", asnUrl: "https://github.com/stanford-cs336/assignment2-systems/tree/main", prereqs: [5] },
    7: { kb: "lectures/07-parallelism-in-code.md", v26: "https://www.youtube.com/watch?v=SzpOcwdIL0Y&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=7", v25: "https://www.youtube.com/watch?v=LHpr5ytssLo", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_07.py", asn: "Assignment 2: Systems", asnUrl: "https://github.com/stanford-cs336/assignment2-systems/tree/main", prereqs: [2, 5, 6] },
    8: { kb: "lectures/08-parallelism-at-scale.md", v26: "https://www.youtube.com/watch?v=6-cXp-aOmdg&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=8", v25: "https://www.youtube.com/watch?v=l1RJcDjzK8M", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_08.pdf", asn: "Assignment 2: Systems", asnUrl: "https://github.com/stanford-cs336/assignment2-systems/tree/main", prereqs: [4, 5, 7] },
    9: { kb: "lectures/09-scaling-laws-basics.md", v26: "https://www.youtube.com/watch?v=Q15rhEWZPQ4&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=9", v25: "https://www.youtube.com/watch?v=6Q-ESEmDf4Q", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_09.pdf", asn: "Assignment 3: Scaling", asnUrl: "https://github.com/stanford-cs336/assignment3-scaling/tree/main", prereqs: [2, 3] },
    10: { kb: "lectures/10-inference.md", v26: "https://www.youtube.com/watch?v=EfM546A79aM&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=10", v25: "https://www.youtube.com/watch?v=fcgPYo3OtV0", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_10.py", asn: "", asnUrl: "", prereqs: [3, 4, 5] },
    11: { kb: "lectures/11-scaling-laws-details.md", v26: "https://www.youtube.com/watch?v=vTfEyOyzV9E&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=11", v25: "https://www.youtube.com/watch?v=OSYuUqGBQxw", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_11.pdf", asn: "Assignment 3: Scaling", asnUrl: "https://github.com/stanford-cs336/assignment3-scaling/tree/main", prereqs: [3, 9, 10] },
    12: { kb: "lectures/12-evaluation.md", v26: "https://www.youtube.com/watch?v=JpAxdTWQJxM&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=12", v25: "https://www.youtube.com/watch?v=x-R5l2HsXqM", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_12.py", asn: "", asnUrl: "", prereqs: [1] },
    13: { kb: "lectures/13-data-curation.md", v26: "https://www.youtube.com/watch?v=-qm0ln33G24&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=13", v25: "https://www.youtube.com/watch?v=WePxmeXU1xg", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_13.py", asn: "Assignment 4: Data", asnUrl: "https://github.com/stanford-cs336/assignment4-data/tree/main", prereqs: [12] },
    14: { kb: "lectures/14-data-processing.md", v26: "https://www.youtube.com/watch?v=5sxHosTLPF8&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=14", v25: "https://www.youtube.com/watch?v=9Cd0THLS1t0", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_14.py", asn: "Assignment 4: Data", asnUrl: "https://github.com/stanford-cs336/assignment4-data/tree/main", prereqs: [11, 12, 13] },
    15: { kb: "lectures/15-alignment-sft-rlhf.md", v26: "https://www.youtube.com/watch?v=2oH6PWPrYFo&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=15", v25: "https://www.youtube.com/watch?v=Dfu7vC9jo4w", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_15.pdf", asn: "Assignment 5: Alignment & Reasoning RL", asnUrl: "https://github.com/stanford-cs336/assignment5-alignment/tree/main", prereqs: [12, 14] },
    16: { kb: "lectures/16-alignment-rlvr.md", v26: "https://www.youtube.com/watch?v=dIFAi87Ws4E&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=16", v25: "https://www.youtube.com/watch?v=46f2QTDB08Q", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_16.pdf", asn: "Assignment 5: Alignment & Reasoning RL", asnUrl: "https://github.com/stanford-cs336/assignment5-alignment/tree/main", prereqs: [10, 14, 15] },
    17: { kb: "lectures/17-multimodal.md", v26: "https://www.youtube.com/watch?v=26FtD08ZpOU&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=17", v25: "", src: "https://github.com/stanford-cs336/lectures/blob/main/lecture_17.py", asn: "", asnUrl: "", prereqs: [1, 3, 15] },
    20: { kb: "lectures/20-policy-gradients-2025.md", v26: "", v25: "https://www.youtube.com/watch?v=JdGFdViaOJk", src: "https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_17.py", asn: "Assignment 5: Alignment & Reasoning RL", asnUrl: "https://github.com/stanford-cs336/assignment5-alignment/tree/main", prereqs: [15, 16] },
    18: { kb: "lectures/18-guest-dan-fu-inference-2026.md", v26: "https://www.youtube.com/watch?v=9EEm4iMAF5s&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=18", v25: "", src: "", asn: "", asnUrl: "", prereqs: [4, 6, 8, 10, 11] },
  };
  Object.values(LECTURE_META).forEach(m => { m.next = []; });
  Object.keys(LECTURE_META).map(Number).forEach(id =>
    LECTURE_META[id].prereqs.forEach(p => LECTURE_META[p].next.push(id)));

  function lectureMeta(id) { return LECTURE_META[id] || null; }

  // Every Knowledge Base document, in reading order: the notes page builds its sidebar from this, and the
  // command palette searches it on pages that don't load assets/kb-data.js.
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

  // "The Why" narrative companion — parts group the chapters in reading order.
  const BOOK_PARTS = [
    { part: "I",   name: "Foundations",            blurb: "What a model reads, what it costs to train, and how the block is put together.", ids: [1, 2, 3] },
    { part: "II",  name: "The Machine",            blurb: "Spending work only where it matters, and the chip that has to do it.", ids: [4, 5, 6] },
    { part: "III", name: "Scale",                  blurb: "Splitting a job over thousands of chips, choosing a size you can train only once, and serving the result.", ids: [7, 8, 9, 10, 11] },
    { part: "IV",  name: "Knowing Whether It Works", blurb: "What a score measures, and what it misses.", ids: [12] },
    { part: "V",   name: "Data",                   blurb: "Where the text comes from, and how someone decides which of it to keep.", ids: [13, 14] },
    { part: "VI",  name: "Alignment & Multimodality", blurb: "Getting a model to answer you, to solve problems a program can check, and to look at pictures.", ids: [15, 16, 17, 20] },
    { part: "VII", name: "The Frontier",           blurb: "What happens when a great many people use the model at once.", ids: [18] },
  ];

  // Simplified-Chinese strings for the book view (technical terms kept in English).
  const BOOK_ZH = {
    titles: {
      1: "概览与分词", 2: "PyTorch 与资源核算", 3: "架构与超参数", 4: "注意力替代方案与混合专家（MoE）",
      5: "GPU 与 TPU", 6: "Kernel 与 Triton", 7: "并行 · 代码篇", 8: "并行 · 规模篇",
      9: "Scaling Laws · 基础", 10: "推理服务", 11: "Scaling Laws · 细节", 12: "评估",
      13: "数据 I · 来源与数据集", 14: "数据 II · 过滤、去重与混合", 15: "中期训练与后训练 · SFT 与 RLHF",
      16: "可验证奖励的强化学习", 17: "多模态模型", 20: "从零实现策略梯度", 18: "全栈推理创新（Dan Fu 特邀）",
    },
    kickers: {
      1: "机器只认数字。什么东西配得上一个编号？", 2: "每个参数、每个 token 六次运算，再加一张餐巾纸。", 3: "信号怎样活着穿过八十层。",
      4: "记笔记，或者查索引；馆员也只问几位。", 5: "世界上最快的厨师，配一个慢吞吞的帮工。", 6: "同样的算术，十一倍的时间。时间花到哪儿去了？",
      7: "四个人，四张卡片，只能传纸条。", 8: "没人需要的抄本，就别留了。", 9: "一万块 GPU，一个月，一次机会。模型该做多大？",
      10: "先搬权重，再搬行李。", 11: "旋钮往哪边拧，比较又公不公平。", 12: "一个模型，一份试卷，三个分数。",
      13: "跟着一份菜谱，从网上走进模型。", 14: "把「好」是什么写下来。你会发现写不出来。", 15: "它知道巴黎，却不知道你在问它。",
      16: "找一位讨好不了的裁判。", 17: "怎样用 576 张卡片描述一张照片。", 20: "单元测试没有斜率，那对什么求导？", 18: "修好最慢的地方，慢的地方就搬家。",
    },
    parts: {
      "I":   { name: "基础",            blurb: "模型读的是什么，训练要花多少，一个 block 是怎么搭起来的。" },
      "II":  { name: "机器",            blurb: "把力气花在用得着的地方，再看看干活的芯片。" },
      "III": { name: "规模",            blurb: "把一件活分给几千块芯片，为只能训练一次的模型定尺寸，再把它拿出来给人用。" },
      "IV":  { name: "怎么知道它管不管用", blurb: "一个分数量到了什么，又漏掉了什么。" },
      "V":   { name: "数据",            blurb: "文本从哪儿来，又凭什么决定留下哪些。" },
      "VI":  { name: "对齐与多模态",    blurb: "让模型回答你，让它去解程序能检查的题，再让它看图。" },
      "VII": { name: "前沿",            blurb: "许许多多人同时来用这个模型，会发生什么。" },
    },
    ui: {
      h1a: "语言模型", h1b: "为什么是这样",
      intro: "讲义页面讲的是「是什么」和「怎么做」，这里讲「为什么」。每一章从一个你自己就能琢磨的小情境开始：一位厨师和一间很慢的储藏室，四个传纸条的人，一份从网上走进模型的菜谱。然后跟着它往下走，走到今天的模型怎么做、从前的做法为什么也有道理，以及哪些地方至今没有人知道答案。",
      credit: "内容依据斯坦福 CS336 2026 年春季学期的讲座（Percy Liang 与 Tatsu Hashimoto 主讲，另有 Dan Fu 的特邀讲座），附加的策略梯度一章依据 2025 年的一讲。文中提到的近期模型与研究，截至 2026 年 12 月。用小情境讲道理的写法，以及本书最初的一稿，得益于 <a href='https://platers.github.io/cs336-feynman/index.html' target='_blank' rel='noopener'><b>The CS336 Lectures — A Study Book in the Feynman Tradition</b></a>（platers.github.io），谨此致谢；现在的各章已全部重写。",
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
  let unsaved = null; // progress that storage refused, kept until the page closes
  function loadProgress() {
    let p = unsaved;
    try { p = p || JSON.parse(localStorage.getItem(PKEY)); } catch (e) {}
    if (!p || !p.lectures) return { lectures: {}, edition: 2026 };
    // Saves from before the site moved to 2026 numbering: carry each record to the lecture's new number.
    if (p.edition !== 2026) {
      p.lectures = Object.fromEntries(Object.entries(p.lectures).map(([id, rec]) => [LEC_2025[id] || id, rec]));
      p.edition = 2026;
      saveProgress(p);
    }
    // Saves from when answers were only counted: { question: [right, wrong] } becomes undated log entries.
    if (p.tally) {
      const from = `0-${Math.random().toString(36).slice(2, 8)}-`, old = [];
      Object.entries(p.tally).forEach(([q, n]) => [1, 0].forEach(right => {
        for (let i = n[right ? 0 : 1]; i > 0; i--) old.push([from + old.length, q, right]);
      }));
      p.log = old.concat(p.log || []);
      delete p.tally;
      saveProgress(p);
    }
    return p;
  }
  function saveProgress(p) {
    try { localStorage.setItem(PKEY, JSON.stringify(p)); unsaved = null; } catch (e) { unsaved = p; }
    document.dispatchEvent(new Event("cs336:saved"));
  }
  function getLec(id) {
    const p = loadProgress();
    return p.lectures[id] || { read: false, quiz: null };
  }
  // "at" and "readAt" say when a record changed, so that syncing can keep the newer one.
  function setLec(id, patch) {
    const p = loadProgress(), stamp = { ["read" in patch ? "readAt" : "at"]: new Date().toISOString() };
    p.lectures[id] = Object.assign({ read: false, quiz: null }, p.lectures[id] || {}, stamp, patch);
    saveProgress(p);
    return p.lectures[id];
  }
  function resetProgress() { saveProgress({ lectures: {}, edition: 2026, reset: new Date().toISOString() }); }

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

  // Every marked answer, from lecture quizzes and the daily quiz, is logged as [when, "lecture-question", 1 or 0].
  // The daily quiz already uses such ids.
  const tallyKey = (id, q) => id === "daily" ? q.id : `${id}-${q.id}`;
  // How often each question was answered right and wrong: { "lecture-question": [right, wrong] }.
  function getTally() {
    const tally = {};
    (loadProgress().log || []).forEach(([, q, right]) => { (tally[q] = tally[q] || [0, 0])[right ? 0 : 1]++; });
    return tally;
  }
  // Log the answers that have been marked: all of them in a finished quiz, each one at once in practice.
  // An answer is logged once per attempt, and a skipped question not at all.
  function countAnswers(id, questions) {
    const p = loadProgress(), quiz = (p.lectures[id] || {}).quiz;
    if (!quiz || !quiz.answers || quiz.sig !== quizSig(questions)) return;
    const answered = questions.filter(q => quiz.answers[q.id] !== undefined);
    const counted = (quiz.counted || []).filter(qid => answered.some(q => q.id === qid)); // a retry starts over
    const now = new Date().toISOString();
    p.log = p.log || [];
    if (quiz.submitted || quiz.mode === "practice") {
      answered.filter(q => !counted.includes(q.id)).forEach(q => {
        p.log.push([now, tallyKey(id, q), quiz.answers[q.id] === q.answer ? 1 : 0]);
        counted.push(q.id);
      });
    }
    quiz.counted = counted;
    saveProgress(p);
  }

  // small util: escape + math render hook
  function esc(s) { return String(s == null ? "" : s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;"); }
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
    CATALOG, UNITS, UNIT_CLASS, UNIT_KB, KB_CATALOG, BOOK_PARTS, BOOK_ZH,
    registerLecture, registerEssay, registerEssayZh, getEssay, getEssayZh, catalogEntry, lectureMeta, hasContent,
    lecNum, lecCode, lecName, lecStep,
    loadProgress, saveProgress, getLec, setLec, resetProgress,
    hash, quizSig, quizLast, quizTotal, tallyKey, getTally, countAnswers, esc, renderMath,
  });
  // convenience globals for data files
  window.registerLecture = registerLecture;
  window.registerEssay = registerEssay;
  window.registerEssayZh = registerEssayZh;
})();
