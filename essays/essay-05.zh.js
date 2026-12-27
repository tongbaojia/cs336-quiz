/* "The Why" essay — 简体中文 (Lecture 5). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(5, {
  "read": 3,
  "blocks": [
    {
      "p": "GPU 好比一座飞快的工厂，旁边连着一座庞大却缓慢的仓库。工厂是 tensor core 和极小但极快的片上 SRAM，仓库是 80&nbsp;GB 的 HBM，中间只通一条窄路。一块 H100 SXM 有 132 个 SM（B200 为 148 个），稠密 bf16 算力约 <strong>990 TFLOP/s</strong>（2:4 稀疏标称值 1,979 TFLOP/s 的一半），HBM 带宽 <strong>3.35 TB/s</strong>。两数相除：<strong>每从 HBM 搬进 1 byte，就得做约 295 次 FLOP</strong>，tensor core 才不会闲着。<strong>TPU</strong> 的核心蓝图相同，只是把单元做得更少更大：TPU v5p 用 2 个 TensorCore、8 个 systolic array 结构的 MXU（128&times;128 乘加阵列，v6e 起升至 256&times;256）提供 459 TFLOP/s bf16 算力与 2.8 TB/s 带宽（约 164 FLOP/byte），省去 GPU 的 warp 切换硬件，把数据调度交给编译器。"
    },
    {
      "p": "这个比值划出了 <strong>roofline</strong>：可达吞吐为 \\(\\min(P_{\\max},\\, B \\cdot I)\\)，\\(I\\) 是 arithmetic intensity（每搬运 1 byte 对应的 FLOP 数）。越过脊点就受算力限制，落在下方就只能等显存。几乎所有非 matmul 算子都在脊点之下：bf16 ReLU 只有 0.25 FLOP/byte（不到 H100 脊点的 1/1,100），norm 与 softmax 也差不多。只有大尺寸 matmul 能翻过去：假设每个元素只过一次 HBM，\\(n \\times n\\) 的 bf16 matmul 理想强度为 \\(n/3\\)，在 \\(n \\approx 900\\) 附近跨过 H100 脊点；\\(b\\) 个 token 乘大权重矩阵的强度约为 \\(b\\)，单用户 decode（\\(b = 1\\)）只能用到峰值算力的 0.3%。"
    },
    {
      "p": "即便大 matmul 也会撞上离散的硬件台阶。DRAM 按连续 128 byte 做 burst 读取，要求一个 32 线程 warp 做到 <strong>memory coalescing</strong>（相邻线程读相邻地址）；GPU 又按整波把 thread block 派发到固定数量的 SM 上。在 108 SM 的 A100 上用 \\(256\\times 128\\) tile 时，\\(N = 1792\\) 刚好是 98 个 tile（1 波），\\(N = 1793\\) 便涨到 120 个 tile（2 波，尾波有 96 个 SM 空转）。Karpathy 把 nanoGPT 词表从 50,257 补齐到 50,304（64 的倍数）后提速约 25%，正是因为对齐后的形状命中了更快的 tensor-core kernel 路径。"
    },
    {
      "p": "提速依赖六根杠杆。避开 <strong>warp control divergence</strong> 是唯一与显存无关的一项，其余五项都直指数据搬运。<strong>低精度</strong>既砍字节数又拉高 tensor core 吞吐：Blackwell 引入了硬件微缩放格式，如 <strong>MXFP8</strong>（E4M3 数值，每 32 个元素配 1 个 E8M0 缩放因子）和 <strong>NVFP4</strong>（4-bit E2M1，每 16 个元素配 1 个 E4M3 缩放因子）。一维分组缩放一转置就失效，因此训练需从 BF16 原张量按行、列各量化一次；由于 attention、norm 与激活仍留在 BF16，FP8 端到端通常节省 20–30% 的训练步时。<strong>算子融合</strong>（简单逐点链可由 <code>torch.compile</code> 自动完成）、<strong>重算</strong>（三层叠加 sigmoid 的数组搬运从 8 次降到 5 次）与 <strong>tiling</strong>（每次 HBM 读取在 SRAM 内复用 \\(T\\) 次）则直接削减传输量。"
    },
    {
      "p": "<strong>FlashAttention</strong> 把 tiling、融合与反向重算合进同一个精确 kernel：将 \\(Q, K, V\\) 切块放进 SRAM，借助 <strong>online softmax</strong> 维护当前最大值 \\(m\\) 与归一化项 \\(\\ell\\)（最大值更新时乘 \\(e^{m-m'}\\) 修正），反向时逐块重算分数。在 A100 上跑 GPT-2 medium，它<em>多算了</em> 13% 的 FLOPs（75.2 对 66.6 GFLOPs），HBM 流量却骤降 9 倍（40.3 降到 4.4&nbsp;GB），耗时缩短 5.7 倍。额外 HBM 显存从 \\(O(N^2)\\) 降至 <strong>\\(O(N)\\)</strong>，HBM IO 从 \\(\\Theta(Nd + N^2)\\) 降至 <strong>\\(\\Theta(N^2 d^2 / M)\\)</strong>（\\(M\\) 为 SRAM 容量）。"
    },
    {
      "math": "I_{\\text{ridge}} = \\frac{P_{\\max}}{B} \\approx 295\\text{ FLOP/byte (H100)}, \\qquad \\text{FlashAttention: } O(N)\\text{ extra mem},\\; \\Theta\\!\\left(\\frac{N^2 d^2}{M}\\right)\\text{ HBM IO}"
    },
    {
      "callout": "kernel 跑得慢时，先数 byte，再数 FLOPs。二十年间服务器峰值算力涨了约 60,000&times;，DRAM 带宽只涨了约 100&times;，越来越多算子被推到了 roofline 的带宽斜坡上。写快 GPU 和 TPU 代码的要领，就是把活留在工厂车间里做完，少往仓库跑。",
      "kind": "key"
    }
  ]
});
