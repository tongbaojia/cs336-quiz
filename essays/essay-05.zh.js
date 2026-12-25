/* "The Why" essay — 简体中文 (Lecture 5). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(5, {
  "read": 3,
  "blocks": [
    {
      "p": "GPU 就像一座飞快的工厂，旁边连着一座又大又慢的仓库。工厂是 tensor core，加上容量很小但极快的片上 SRAM；仓库是 80&nbsp;GB 的 HBM，两者之间只有一条窄路。一块 H100 的稠密 bf16 算力是 <strong>约 990 TFLOP/s</strong>（宣传用的 2:4 稀疏峰值 1,979 TFLOP/s 的一半），HBM 带宽是 <strong>3.35 TB/s</strong>。两者相除：<strong>每搬进 1 byte，就得做约 295 次 FLOP</strong>，工厂才不会闲着。TPU 遵循同样的规律，只是把 GPU 的 tensor core 换成了 systolic array 结构的 MXU。"
    },
    {
      "p": "这个比值决定了 <strong>roofline</strong>：可达吞吐是 \\(\\min(P_{\\max},\\, B \\cdot I)\\)，其中 \\(I\\) 是 arithmetic intensity（每搬运 1 byte 做多少 FLOP）。高于约 295 FLOP/byte 的脊点，就是 compute-bound，芯片物尽其用；低于它，就是 memory-bound，路上堵着，工厂闲着。几乎所有运算都在脊点以下：bf16 的 ReLU 只有 0.25 FLOP/byte（约为脊点的 1/1,200），softmax 和 RMSNorm 也好不了多少。只有大的 matmul 过得去：假设每个元素只过一次 HBM，\\(n \\times n\\) 的 bf16 matmul 理论上限为 \\(n/3\\)，在 \\(n \\gtrsim 900\\) 附近越过 H100 的脊点。"
    },
    {
      "p": "就算是大 matmul，也会撞上硬件的离散台阶。DRAM 按连续的 128 byte 做 burst 读取（因此要求一个 warp 的 32 个线程做到 <strong>memory coalescing</strong>），而 GPU 把 thread block 一整波一整波地调度到数量固定的 SM 上（A100 有 108 个，H100 有 132 个）。这就产生了 <strong>wave quantization</strong>：在有 108 个 SM 的 A100 上用 \\(256\\times 128\\) 的 tile，\\(N=1792\\) 正好是 98 个 tile（1 波），\\(N=1793\\) 就变成 120 个 tile（2 波，最后一波有 96 个 SM 闲着）。Karpathy 把 nanoGPT 的词表从 50,257 补齐到 50,304（64 的倍数），白捡了约 25% 的提速，也是这类形状效应：更大且维度对齐的 matmul 走上了更快的 tensor-core kernel 路径。"
    },
    {
      "p": "所以真正重要的优化不是少算，而是少搬：低精度（bf16/FP8）、算子融合、重算，以及 tiling（每次从 HBM 读进来的数据，在 SRAM 里复用 \\(T\\) 次）。<strong>FlashAttention</strong> 把后三样装进了同一个 kernel，而且结果是精确的：把 \\(Q, K, V\\) 切成 tile 放进 SRAM，用 <strong>online softmax</strong> 逐块推进，一路维护当前最大值 \\(m\\) 和归一化项 \\(\\ell\\)（最大值更新时乘 \\(e^{m-m'}\\) 重新缩放），backward 时重算分数 tile，而不是存下来。\\(N \\times N\\) 的分数矩阵从头到尾不碰 HBM，于是额外 HBM <strong>显存占用</strong>从 \\(O(N^2)\\) 降到 <strong>\\(O(N)\\)</strong>，HBM <strong>IO</strong> 从 \\(O(Nd + N^2)\\) 降到 <strong>\\(O(N^2 d^2 / M)\\)</strong>，其中 \\(M\\) 是 SRAM 容量（大约缩小 \\(M/d^2\\) 倍，Dao et al. 2022 在 GPT-2 medium 上实测约 9 倍，但对 \\(N\\) 仍是平方关系，IO 并不是 \\(O(N)\\)）。"
    },
    {
      "math": "I_{\\text{ridge}} = \\frac{P_{\\max}}{B} \\approx 295\\text{ FLOP/byte}, \\qquad \\text{FlashAttention: } O(N)\\text{ extra HBM mem},\\; O\\!\\left(\\frac{N^2 d^2}{M}\\right)\\text{ HBM IO}"
    },
    {
      "callout": "kernel 慢的时候，别数 FLOPs，去数 byte。二十年里，硬件的峰值 FLOP/s 涨了约 60,000×，DRAM 带宽只涨了约 100×，所以随着时间推移，越来越多的工作负载落到了脊点的 memory-bound 一侧。要做的从来不是少算，而是别再往仓库跑。",
      "kind": "key"
    }
  ]
});
