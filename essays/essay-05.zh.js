/* "The Why" essay — 简体中文 (Lecture 5). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(5, {
  "read": 3,
  "blocks": [
    {
      "p": "一块 GPU，是一座飞快的工厂，硬拴在一座缓慢而庞大的仓库上。工厂是 tensor cores 加上极小却极快的片上 SRAM；仓库是 80&nbsp;GB 的 HBM，中间只有一条窄路相连。一块 H100 提供 <strong>约 990 TFLOP/s</strong> 的稠密 bf16 算力（只有宣传页 1,979 TFLOP/s 2:4 稀疏峰值的一半），HBM 带宽则是 <strong>3.35 TB/s</strong>。两者一除：<strong>每搬进 1 个 byte，就得配上约 295 次 FLOPs</strong>，仅仅是为了不让工厂空转。TPU 遵循完全相同的物理法则，只是把 GPU 的 tensor cores 换成了脉动阵列 MXU。"
    },
    {
      "p": "这个比值划出了 <strong>roofline</strong>：可达吞吐为 \\(\\min(P_{\\max},\\, B \\cdot I)\\)，其中 \\(I\\) 是算术强度（每搬运 1 byte 完成的 FLOPs）。在 ~295 FLOP/byte 脊点之上，你处于 compute-bound，硅片物尽其用；在它之下，你跌入 memory-bound，窄路堵死、工厂空转。几乎一切都活在这条线之下：bf16 ReLU 只有 0.25 FLOP/byte（比脊点低上千倍），softmax 和 RMSNorm 也好不到哪去。只有大块 matmul 越得过去——一个 \\(n \\times n\\) 的 bf16 matmul 强度约 \\(n/3\\)，在 \\(n \\gtrsim 900\\) 附近跨过 H100 的脊点。"
    },
    {
      "p": "即便大块 matmul 也会撞上离散的硬件悬崖。DRAM 以连续 128-byte 突发块传输（要求 32 线程的 warp 做到 <strong>memory coalescing</strong>），而 GPU 会把 thread block 一波一波地调度到固定数量的 SM 上（A100 为 108 个，H100 为 132 个）。这便引发了 <strong>wave quantization</strong>：在 108 个 SM 的 A100 上用 \\(256\\times 128\\) 的 tile，\\(N=1792\\) 恰好是 98 个 tile（1 波跑完）；而 \\(N=1793\\) 会溢出成 120 个 tile（2 波——第二波尾部整整 96 个 SM 干坐着）。Karpathy 把 GPT-2 词表从 50,257 补齐到 50,304（64 的倍数），白捡了约 25% 的提速。"
    },
    {
      "p": "所以真正要紧的优化不是少算，而是少搬：低精度（bf16/FP8）、算子融合、重算与分块 tiling（让每次 HBM 读取在 SRAM 里复用 \\(T\\) 次）。<strong>FlashAttention</strong> 把它们全装进了一个精确 kernel：把 \\(Q, K, V\\) 分块装入 SRAM，借滚动最大值 \\(m\\) 与分母 \\(\\ell\\) 跨块接力完成 <strong>online softmax</strong>（每块落位时乘以 \\(e^{m-m'}\\) 重新缩放），backward 时则重算分数块而非存盘。那张 \\(N \\times N\\) 分数矩阵自始至终不沾 HBM——把 HBM <strong>显存占用</strong>从 \\(O(N^2)\\) 压到 <strong>\\(O(N)\\)</strong>，并把 HBM <strong>IO 流量</strong>从 \\(O(Nd + N^2)\\) 砍到 <strong>\\(O(N^2 d^2 / M)\\)</strong>，其中 \\(M\\) 是 SRAM 容量（虽凭 \\(M/d\\) 缩小了几个量级，但对 \\(N\\) 仍是二次而非 \\(O(N)\\) 流量）。"
    },
    {
      "math": "I_{\\text{ridge}} = \\frac{P_{\\max}}{B} \\approx 295\\text{ FLOP/byte}, \\qquad \\text{FlashAttention: } O(N)\\text{ HBM mem},\\; O\\!\\left(\\frac{N^2 d^2}{M}\\right)\\text{ HBM IO}"
    },
    {
      "callout": "当一个 kernel 慢下来，别去数 FLOPs——去数 byte。二十年间硬件算力涨了约 60,000×，DRAM 带宽却只涨了约 100×，所以每过一代 GPU，都有更多工作负载滑到 roofline 之下。这活儿从来不是要少算，而是要停下奔向仓库的脚步。",
      "kind": "key"
    }
  ]
});
