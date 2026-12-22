/* "The Why" essay — 简体中文 (Lecture 6). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(6, {
  "read": 3,
  "blocks": [
    {
      "p": "正确性来自编程模型，而速度藏在编程模型与有限硅片之间的裂缝里。参数表只是宣传——库版本、张量形状与隐蔽的 kernel 启动才决定真实耗时。因此<strong>实测永远胜过直觉</strong>：先做 warmup（跳过 JIT 编译与缓存冷启动），调用 <code>torch.cuda.synchronize()</code> 或用 CUDA Events 计时（因为 GPU 启动是异步的），多次取均值，改动一行代码前先看 <code>torch.profiler</code> 或 Nsight。哪怕在课上，一个朴素的内联 CUDA GeLU 也跑赢了工整的 Triton GeLU——现实永远拥有最终解释权。"
    },
    {
      "p": "第一把杠杆是 <strong>fusion（融合）</strong>，算一笔字节账便一目了然。用 eager PyTorch 对 \\(M \\times N\\) 矩阵写 <code>manual_softmax</code>，会触发五个独立 kernel——求行最大值、相减、指数、行求和、相除——累计 \\(5MN + M\\) 次读取与 \\(3MN + 2M\\) 次写入（总计 <strong>\\(\\approx 8MN\\)</strong> 次 HBM 搬运）。把整行融合进单个 kernel，所有中间结果留在片上，流量立刻坍缩到 \\(MN\\) 读加 \\(MN\\) 写（<strong>\\(2MN\\)</strong>）——算术分毫不差，显存流量却<strong>砍掉约 4×</strong>。"
    },
    {
      "math": "\\text{Naive softmax HBM IO} \\approx 8MN \\;\\longrightarrow\\; \\text{Fused} = 2MN \\quad (\\approx 4\\times\\text{ cut})"
    },
    {
      "p": "在 CUDA 里手写融合，得亲自照看线程、coalescing、shared memory 与 <code>__syncthreads()</code>。<strong>Triton</strong> 把抽象从 thread 抬升到 <strong>block</strong>——你只管指定 tile 与 mask（比如给 softmax 越界通道填 <code>-inf</code>，让 \\(e^{-\\infty} = 0\\)），coalescing、shared memory 与 SM 内部调度全由 Triton 接管，留给你的只有跨 SM 的 grid（通常取 \\(\\ge 4\\times\\) SM 数以掩盖尾波效应）。对逐元素链，<code>torch.compile</code> 与 XLA 能自动融合；一旦需要定制分块 tiling——如融合 matmul+ReLU 或 Assignment 2 的 FlashAttention-2——Triton 便把方向盘交到你手里。"
    },
    {
      "p": "拆开 Triton 生成的 <strong>PTX</strong> 汇编，还能看见两层更隐蔽的硬件真相。其一是 <strong>thread coarsening（线程粗化）</strong>：哪怕 <code>BLOCK_SIZE = 1024</code>，Triton 也未必开满 1,024 个细线程，而是用更少的物理线程（例如 128 个线程，借助向量加载每人处理 8 个元素）来摊薄索引开销。其二是 <strong>occupancy 与 register pressure 的博弈</strong>：每个 SM 仅有 65,536 个 32-bit 寄存器，128 线程 × 每线程 160 个寄存器最多只能驻留 3 个 block——即 64 个 warp 里占 12 个，<strong>occupancy 仅 18.75%</strong>。可高 occupancy 本身并不是目标：吃寄存器的分块 kernel 往往在低 occupancy 下跑得更快，因为片上复用胜过延迟隐藏。（同时别忘了 32-bank 的 <strong>SRAM bank conflicts</strong>——靠 swizzling 化解——它与 HBM coalescing 是两码事。）"
    },
    {
      "callout": "快的 kernel 不靠奇异的算术，而靠对「每个 byte 究竟待在哪里」的严密记账，并用时钟亲手验明正身。先预热、再同步、看 profiler、读 PTX，然后拒绝搬运任何一个本不必动的 byte。",
      "kind": "insight"
    }
  ]
});
