/* "The Why" essay — 简体中文 (Lecture 8, parallelism at scale). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(8, {
  "read": 3,
  "blocks": [
    {
      "p": "用混合精度 Adam 训练 70B 模型，<strong>每个参数需要 16 bytes</strong>：还没算任何 activation，静态状态就已经超过 1.1&nbsp;TB，而一块 H100 只有 80&nbsp;GB。计算的基本单位从此变成整个<strong>数据中心</strong>，所有并行方案说的都是同一套 collective 语言，根基是一条恒等式：<strong><code>all_reduce = reduce_scatter + all_gather</code></strong>。在 \\(N\\) 卡环形拓扑上，做一次 \\(P\\) bytes 的 all-reduce 耗时 \\(2(N-1)\\alpha + \\frac{2(N-1)}{N}P/\\beta\\)：无论卡数多大，通信量都逼近 \\(2P\\)，但延迟项随 \\(N\\) 线性增长，主宰小消息。底层连线决定了哪些通信模式能跑满带宽：TPU 的环面网格（torus）跑环形通信很划算；GPU 的交换网络（switched fabric）多花光模块和功耗，换来任意两卡直达，正好承接 MoE 所需的 <code>all_to_all</code> 路由（这也促使 TPU 8i/8t 转向交换域，而 GB200 NVL72 则把 NVLink 的边界从 8 卡推到了 72 卡）。"
    },
    {
      "p": "先看<strong>数据并行（DDP）</strong>和 <strong>ZeRO</strong>。DDP 切分 batch，每步对梯度做一次 <code>all_reduce</code>（\\(2\\times\\) #params）：在到达 critical batch size 之前算力线性扩展，显存却<em>一点没省</em>。把 <code>all_reduce</code> 拆成 <code>reduce_scatter</code> 加 <code>all_gather</code> 之后，<strong>ZeRO-1</strong> 把优化器状态分片到 \\(N\\) 个 rank（\\(4 + K/N\\) B/param，其中 4 是 BF16 权重加梯度，\\(K = 12\\) 是 FP32 主权重加 Adam 一、二阶矩），<strong>ZeRO-2</strong> 再把梯度分片（\\(2 + (2+K)/N\\)），通信量<em>完全不变</em>，仍是 \\(2\\times\\) #params。<strong>ZeRO-3 / FSDP</strong> 连权重也分片（\\((4+K)/N\\)），通信量升到 \\(3\\times\\) #params（两次 all-gather 加一次 reduce-scatter），边算当前层 matmul 边预取下一层权重。不过，ZeRO 1–3 都动不了 <strong>activation 显存</strong>，也照样消耗 batch size。"
    },
    {
      "p": "想压低 activation 显存，或者跨过节点内 NVLink（H100 单向 450&nbsp;GB/s）与节点间 InfiniBand（400&nbsp;Gb/s 端口单向 50&nbsp;GB/s）之间的带宽悬崖，就得切模型本身。<strong>Tensor Parallelism（TP）</strong>沿宽度切开每层：没有 bubble，也不依赖大 batch，但前向、反向各两次阻塞式 all-reduce（每层每卡传 \\(8\\,b\\,s\\,h\\frac{t-1}{t}\\) 个值）把它牢牢钉在高速域内（8 卡机上通常 \\(\\text{TP} \\le 8\\)）。<strong>Pipeline Parallelism（PP）</strong>按层跨节点切分，只需点对点传 \\(bsh\\) 大小的 activation，代价是 \\(p\\) 个 stage、\\(m\\) 个 micro-batch 时产生占有效计算 <strong>\\((p-1)/m\\) 的 bubble</strong>（1F1B 把 activation 缓存压到 \\(O(p)\\)，zero-bubble 调度则把权重梯度计算填进空闲缝隙）。"
    },
    {
      "p": "只用 TP 时，每层仍有 \\(10\\,sbh\\) bytes 的逐点 activation（norm、dropout mask、block 输入）在每个 rank 上各存一份。搭配 <strong>Sequence Parallelism（SP）</strong>沿序列维切分这些逐点操作，把原来的 all-reduce 拆成 all-gather 和 reduce-scatter，通信量零增加；再结合 FlashAttention 或对平方级 attention 项做选择性重算，每层 activation 显存终于按 \\(1/t\\) 线性下降到 <strong>\\(34\\,sbh/t\\) bytes</strong>。前沿训练还多了两条新轴：<strong>Expert Parallelism（EP）</strong>把完整 expert 放到不同卡上，用 <code>all_to_all</code> 路由 token，保住大矩阵乘法效率（并通过 grid folding 把 attention 和 MoE 的并行网格解耦）；<strong>Context Parallelism（CP / Ring Attention）</strong>让 KV block 绕环流转，使百万级长序列装得下，且平方级 attention 计算正好盖住线性传输开销。"
    },
    {
      "math": "\\mathrm{AllReduce} = \\mathrm{AllGather}\\!\\circ\\!\\mathrm{ReduceScatter}, \\qquad \\frac{T_{\\text{bubble}}}{T_{\\text{useful}}} = \\frac{p-1}{m}, \\qquad \\text{Act}_{\\text{TP+SP}} = \\frac{34\\,sbh}{t}\\;\\text{bytes}"
    },
    {
      "p": "<strong>3D 与 4D 并行</strong>遵循一套由「单卡全局 batch（global batch per chip）」主导的清晰配法：先在高速域内用 TP+SP 或 EP，放不下再跨节点加 PP，剩余卡全部交给 DP，到了长上下文阶段再把部分 DP 换成 CP。从 32 卡到数万卡，从 Llama 3 405B 到 DeepSeek-V3 和 Qwen3，这套层级让单卡利用率始终大致持平。"
    },
    {
      "callout": "整套并行方案其实只用两种货币计价：数据并行一族按 <strong>#params</strong> 算（DDP / ZeRO-1 / 2 是 \\(2\\times\\)，FSDP 是 \\(3\\times\\)），模型、expert 和 context 并行按 <strong>activation</strong>（\\(bsh\\)）算，一切都受同一道带宽悬崖支配。选并行布局，归根结底是在显存、带宽和 batch size 这三样稀缺资源里，挑你最花得起的那一项。",
      "kind": "insight"
    }
  ]
});
