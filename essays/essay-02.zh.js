/* "The Why" essay — 简体中文 (Lecture 2). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(2, {
  "read": 3,
  "blocks": [
    {
      "p": "预估一次前沿训练的成本，听上去得用超级计算机，其实一张餐巾纸就够了。决定所有开销的不过是几个常数，而对 FLOPs 来说，唯一要紧的运算是 matmul。\\(A_{m\\times k}\\) 乘 \\(B_{k\\times n}\\) 需要 \\(2mnk\\) FLOPs（一次乘、一次加）。推广到 \\(N\\) 个参数的网络，处理 \\(D\\) 个 token：forward 是 \\(2ND\\)；backward 对每个权重要做<em>两次</em> matmul，一次算权重的梯度，一次算继续往回传的输入梯度，所以是 \\(4ND\\)。"
    },
    {
      "math": "C_{\\text{train}} \\approx 6ND, \\qquad C_{\\text{infer}} \\approx 2N\\text{ FLOPs/token}"
    },
    {
      "p": "加起来就是 <strong>6ND 法则</strong>（rule of six）：训练要 \\(6ND\\)，推理每个 token 要 \\(2N\\)（只有 forward，成本是训练的三分之一）。把 FLOPs 换算成实际耗时只要一次除法：\\(6ND / (n_{\\text{gpu}} \\times \\text{peak} \\times \\text{MFU})\\)，但有两个坑。第一，要看稠密规格：H100 的稠密 bf16 峰值是 <strong>989.5 TFLOP/s</strong>，只有宣传用的 2:4 稀疏峰值 1,979 TFLOP/s 的一半。第二，显存带宽给 MFU 设了上限。硬件的 roofline 脊点在 \\(989.5\\text{ TFLOP/s} / 3.35\\text{ TB/s} \\approx \\mathbf{295\\text{ FLOP/byte}}\\)，如果一个 kernel 每搬运 1 byte 只做 \\(I\\) 次 FLOP，它最多只能跑到峰值的 \\(I/295\\)。逐元素运算（ReLU 为 0.25）和矩阵-向量乘（1.0）都卡在显存带宽上，只有大的 matmul（\\(n=1024\\) 时 \\(\\approx 341\\) FLOP/byte）才能喂饱 tensor core。所以 MFU 能到 0.5 就算不错了。"
    },
    {
      "p": "显存是第二笔同样刚性的开销。混合精度用 bf16 跑 matmul（bf16 保留了 fp32 的 8 位指数，\\(10^{-8}\\) 这样的小梯度不会像在 fp16 里那样下溢），换来的是约 15 倍于 fp32 的峰值吞吐（989.5 对 67 TFLOP/s）和减半的 activation 显存，而不是更小的权重与优化器状态。算上 fp32 主副本，混合精度 AdamW 仍然要占 <strong>16 bytes/param</strong>（bf16 权重 2 + bf16 梯度 2 + fp32 主副本 4 + fp32 一阶和二阶矩 8），与朴素的 fp32 Adam 相同；去掉主副本，可以降到 <strong>12 bytes/param</strong>。因此，八张 80&nbsp;GB 的 H100，在这些状态均匀分片到各卡的前提下，按 16 B/param 最多放下 <strong>40B 参数</strong>（按 12 B/param 约 53B），这时一个 activation 都还没存。"
    },
    {
      "p": "activation 的显存则随 batch size、序列长度和深度 \\(L\\) 增长。有两个办法可以不撞显存上限。<strong>Gradient accumulation</strong> 依次跑多个 micro-batch，再对梯度取平均，既降低了 activation 的峰值显存，又不改变全局 batch 的数学结果。<strong>Activation checkpointing</strong> 在 forward 时丢掉中间的 activation，backward 时再重算：每隔 \\(\\sqrt{L}\\) 层存一个 checkpoint，activation 显存就从 \\(O(L)\\) 降到 <strong>\\(O(\\sqrt{L})\\)</strong>，代价最多是多跑一遍 forward，也就是把实际训练算力从 \\(6ND\\) 推向 \\(8ND\\)。"
    },
    {
      "callout": "现在餐巾纸派上用场了：70B 的模型训练 15T token，需要 \\(6\\cdot 70\\text{e}9\\cdot 15\\text{e}12 = 6.3\\times 10^{24}\\) FLOPs，用 1,024 张 H100、按 0.5 MFU（稠密 989.5 TFLOP/s）算，大约 <strong>144 天</strong>。你刚在一张餐巾纸上估完了一次前沿训练：两条定律、一个 295 FLOP/byte 的脊点、两次除法。",
      "kind": "insight"
    }
  ]
});
