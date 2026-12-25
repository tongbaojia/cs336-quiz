/* "The Why" essay — 简体中文 (Lecture 6). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(6, {
  "read": 3,
  "blocks": [
    {
      "p": "正确性由编程模型保证，速度则藏在编程模型与有限硅片之间的缝隙里。规格表是营销材料，真正决定实际耗时的是库版本、张量形状和你没注意到的 kernel 启动。所以<strong>实测胜过直觉</strong>：先 warmup（跳过 JIT 编译和冷缓存），调用 <code>torch.cuda.synchronize()</code> 或使用 CUDA Events（因为 GPU 上的启动是异步的），多跑几次取平均，动代码之前先看 <code>torch.profiler</code> 或 Nsight。就连在课上，一个朴素的内联 CUDA GeLU 也能持平甚至略快于写得很干净的手写 Triton GeLU，而 PyTorch 内置算子又快过两者：最后说了算的永远是现实。"
    },
    {
      "p": "第一个抓手是 <strong>fusion</strong>，这笔账一算就很惊人。在 eager 模式的 PyTorch 里对 \\(M \\times N\\) 矩阵写一个 <code>manual_softmax</code>，会启动五个独立的 kernel：按行求 max、相减、取 exp、按行求和、相除。总共要读 \\(5MN + 2M\\) 次、写 \\(3MN + 2M\\) 次（<strong>\\(\\approx 8MN\\)</strong> 个元素进出 HBM）。如果把整行的计算融合进一个 kernel，所有中间结果都留在片上，流量就只剩 \\(MN\\) 次读加 \\(MN\\) 次写（<strong>\\(2MN\\)</strong>）：数学完全一样，<strong>显存流量降到约 1/4</strong>。"
    },
    {
      "math": "\\text{Naive softmax HBM IO} \\approx 8MN \\;\\longrightarrow\\; \\text{Fused} = 2MN \\quad (\\approx 4\\times\\text{ cut})"
    },
    {
      "p": "用 CUDA 手写这些，线程、coalescing、shared memory 和 <code>__syncthreads()</code> 全得自己操心。<strong>Triton</strong> 把抽象从线程提升到 <strong>block</strong>：你来定义 tile 和 mask（比如给 softmax 越界的位置填 <code>-inf</code>，这样既不会改变行最大值，也不会拉高分母，因为 \\(e^{-\\infty} = 0\\)），coalescing、shared memory 和 SM 内部的调度由 Triton 自动处理，留给你的只有跨 SM 的 grid（block 数最好 \\(\\ge 4\\times\\) SM 数，好摊薄最后一波的浪费）。如果只是一串逐元素运算，<code>torch.compile</code> 和 XLA 会自动融合；需要自定义 tiling 的时候，比如融合 matmul 和 ReLU，或者 Assignment 2 里的 FlashAttention-2，Triton 就把控制权交给你。"
    },
    {
      "p": "再往下还有两个更隐蔽的硬件现实。第一个在 Triton 生成的 <strong>PTX</strong> 汇编里就能看到，叫 <strong>thread coarsening</strong>：即使 <code>BLOCK_SIZE = 1024</code>，Triton 也会把工作映射到更少的物理线程上（比如 128 个线程，每个线程通过向量 load 处理 8 个元素），以摊薄索引计算的开销。第二个在 PTX 里看不到，因为那里的寄存器还是虚拟的：<strong>occupancy 与 register pressure 的取舍</strong>。每个 SM 有 65,536 个 32-bit 寄存器，128 个线程 × 每线程 160 个寄存器，只放得下 3 个 block，也就是 64 个 warp 里的 12 个，<strong>occupancy 为 18.75%</strong>。不过 occupancy 本身不是目标：高寄存器占用的 tiled kernel 往往在 occupancy 较低时反而更快，因为片上复用比掩盖延迟更划算。（另外要留意 shared memory 的 32 个 bank 上的 <strong>SRAM bank conflict</strong>，用 swizzling 解决；它和 HBM 的 coalescing 是两回事。）"
    },
    {
      "callout": "快的 kernel 靠的不是奇巧的算术，而是对每个 byte 驻留位置的一丝不苟，再用实测计时验证。先 warmup，再同步，做 profile，看 PTX，一个多余的 byte 都不搬。",
      "kind": "insight"
    }
  ]
});
