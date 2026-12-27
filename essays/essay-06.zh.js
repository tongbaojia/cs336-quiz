/* "The Why" essay — 简体中文 (Lecture 6). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(6, {
  "read": 3,
  "blocks": [
    {
      "p": "正确性由编程模型保证，速度则取决于编程模型与有限硅片之间的落差。库版本、张量形状和隐式启动都会左右实际耗时，所以动代码之前必须<strong>先做 benchmark 和 profile</strong>：先 warmup 跳过编译与冷缓存，用 <strong>CUDA Events</strong> 配合 <code>torch.cuda.synchronize()</code> 测量 GPU 时间（因为 kernel 启动是异步的），多次取平均，再用 <code>torch.profiler</code> 或 Nsight 看清究竟跑了什么。哪怕是最普通的 matmul，profiler 也会显示底层随维度切换不同的 CUTLASS kernel 和 tile 形状，而小矩阵的时间则完全被固定开销垫平。"
    },
    {
      "p": "第一个抓手是 <strong>kernel fusion</strong>，把搬运的字节一算便知高低。对 \\(16{,}384 \\times 16{,}384\\) 的 fp32 张量（1.07 GB），eager 模式下的 <code>naive_gelu</code> 会启动 9 个 kernel，总共搬运 22 个完整张量（23.6 GB），kernel 耗时 3.39 ms；融合成一个 kernel 后只搬运 2 个张量（2.15 GB），流量和 kernel 耗时双双缩减 11 倍，内置算子降到 0.31 ms，<code>torch.compile</code> 生成的 Triton kernel 降到 0.34 ms，已经逼近 8 TB/s 带宽下 0.27 ms 的理论下限。按行 softmax 同理：五个独立 kernel 要读 \\(5MN + 2M\\)、写 \\(3MN + 2M\\)（共<strong>\\(\\approx 8MN\\)</strong>），融合后降到 <strong>\\(2MN\\)</strong>。"
    },
    {
      "math": "\\text{Naive GeLU: } 22\\text{ tensors} \\to 2\\ (11\\times) \\qquad \\text{Naive softmax: } {\\approx}8MN \\to 2MN\\ (4\\times)"
    },
    {
      "p": "用 CUDA 手写融合 kernel，线程划分、coalescing、shared memory 和同步全得自己操心。<strong>Triton</strong> 把思考单位抬高到 <strong>thread block</strong>：你决定 grid、tile 尺寸和 mask（softmax 越界处填 <code>-inf</code> 使 \\(e^{-\\infty}=0\\)，row sum 填 <code>0.0</code>），编译器自动处理 coalescing 和片上布局。数据超过单个 block 容量时，靠 <strong>tiling</strong> 在片上反复复用读入的数据：\\(64 \\times 64\\) 输出 tile 的 matmul 比无复用少读 64 倍 HBM，而在写回前顺手融合 ReLU，又省掉对 \\(C\\) 的一次额外读写。把 tiling、fusion 和 online softmax 拼在一起，便是 Assignment 2 中的 FlashAttention。"
    },
    {
      "p": "更底层的硬件效应依然决定着速度上限。查看 Triton 生成的 <strong>PTX</strong> 汇编，可以看到编译器自动做了 <strong>thread coarsening</strong>：<code>BLOCK_SIZE = 1024</code> 的 GeLU 编译为 128 个线程，每个线程通过向量指令一次处理 8 个浮点数。寄存器用量则会限制 <strong>occupancy</strong>：每个 SM 有 65,536 个寄存器，128 线程 × 每线程 160 个寄存器只放得下 3 个 block，即 64 个 warp 中的 12 个（<strong>18.75%</strong>）；但只要单线程在片上复用足够多的数据，低 occupancy 依然可以跑得更快。两个容易混淆的访存陷阱方向正好相反：<strong>bank conflict</strong> 发生在 32 个 bank 的 SRAM 中，靠 swizzling 把访问打散；<strong>coalescing</strong> 面向 HBM 的 128-byte cache line，靠让相邻线程访问连续地址。最后，当 block 总数略高于 SM 数量的整数倍（例如在 148 个 SM 的 B200 上启动 160 个 block），<strong>wave quantization</strong> 会让最后一波中大量 SM 空转。"
    },
    {
      "callout": "高效的 GPU kernel 靠的是对每个 byte 驻留位置的一丝不苟，再用实测计时验证。先 warmup，再同步，做 profile，读 PTX，一个多余的 byte 都不搬。",
      "kind": "insight"
    }
  ]
});
