/* "The Why" essay — 简体中文 (Lecture 2). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(2, {
  "read": 3,
  "blocks": [
    {
      "p": "一次前沿训练的成本，听上去得靠超级计算机才能预估。其实，一张餐巾纸就够了。区区几个常数，便主宰了一切的开销——而在 FLOPs 上唯一要紧的运算，只有 matmul。用 \\(A_{m\\times k}\\) 乘 \\(B_{k\\times n}\\) 要花 \\(2mnk\\) FLOPs（一次乘、一次加）。把它沿 \\(N\\) 个参数、\\(D\\) 个 token 的网络层层串起来：forward 是 \\(2ND\\)，backward 对每个权重要做<em>两次</em> matmul——一次算权重梯度，一次回传输入梯度——正好是 \\(4ND\\)。"
    },
    {
      "math": "C_{\\text{train}} \\approx 6ND, \\qquad C_{\\text{infer}} \\approx 2N\\text{ FLOPs/token}"
    },
    {
      "p": "两者相加，就是<strong>六倍定律</strong>（rule of six）：训练 \\(6ND\\)，推理每个 token \\(2N\\)（只做 forward，仅为训练的三分之一）。把 FLOPs 换算成墙钟时间，只需一道除法——\\(6ND / (n_{\\text{gpu}} \\times \\text{peak} \\times \\text{MFU})\\)——但藏着两个坑。第一，认准稠密峰值：H100 的 dense bf16 峰值是 <strong>989.5 TFLOP/s</strong>，只有宣传页上 1,979 TFLOP/s（2:4 稀疏）的一半。第二，哪怕想稳住 0.3–0.5 的 MFU，也得越过硬件的 roofline 脊点：\\(989.5\\text{ TFLOP/s} / 3.35\\text{ TB/s} \\approx \\mathbf{295\\text{ FLOP/byte}}\\)。逐元素运算（ReLU 仅 0.25）与矩阵向量乘（1.0）都会卡死在显存带宽上；只有大块 matmul（\\(n=1024\\) 时约 \\(341\\) FLOP/byte）才能喂饱 tensor cores。"
    },
    {
      "p": "显存是第二笔同样固定的税。Mixed precision 用 bf16 跑 matmul（保留 fp32 的 8 位指数，避免 \\(10^{-8}\\) 这样的小梯度像 fp16 那样下溢归零），换来的是约 15× 的 tensor core 吞吐——而不是免费的显存缩水。带上 fp32 master copy，mixed-precision AdamW 照样每个参数拖着 <strong>16 bytes/param</strong>（2 bf16 权重 + 2 bf16 梯度 + 4 fp32 master + 8 fp32 一二阶矩），与朴素 fp32 Adam 一模一样；省去 master copy 才降到 <strong>12 bytes/param</strong>。因此，八张 80&nbsp;GB H100 按 16 B/param 算最多塞下 <strong>40B 参数</strong>（12 B/param 约 53B）——而这还没算进任何一个 activation。"
    },
    {
      "p": "而 activation 随 batch size 和深度 \\(L\\) 膨胀。两条出路能把你拉回显存天花板之下。<strong>Gradient accumulation</strong> 把大 batch 拆成串行 micro-batch 再累加梯度，不改全局 batch 的数学语义就能压低峰值显存。<strong>Activation checkpointing</strong> 在 forward 时丢弃中间激活、backward 时重算：每隔 \\(\\sqrt{L}\\) 层存一个检查点，就能把激活显存从 \\(O(L)\\) 砍到 <strong>\\(O(\\sqrt{L})\\)</strong>，代价至多多跑一遍 forward——把有效训练算力从 \\(6ND\\) 轻轻推向 \\(8ND\\)。"
    },
    {
      "callout": "现在餐巾纸回本了：70B 模型训 15T tokens 是 \\(6\\cdot 70\\text{e}9\\cdot 15\\text{e}12 = 6.3\\times 10^{24}\\) FLOPs——在 1,024 张 H100、0.5 MFU（按 dense 989.5 TFLOP/s 计）下，约需 <strong>144 天</strong>。你刚用一张餐巾纸框定了一次前沿训练：两条定律、一道 295 FLOP/byte 的脊点、两道除法。",
      "kind": "insight"
    }
  ]
});
