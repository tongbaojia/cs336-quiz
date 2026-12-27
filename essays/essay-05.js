/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(5, {
  "read": 3,
  "blocks": [
    {
      "p": "A GPU is a fast factory bolted to a slow, enormous warehouse. The factory is the tensor cores plus tiny, fast on-chip SRAM; the warehouse is 80&nbsp;GB of HBM connected by a narrow road. An H100 SXM packs 132 SMs (148 on a B200) delivering <strong>~990 TFLOP/s</strong> of dense bf16 compute (half the 1,979 TFLOP/s 2:4 sparse headline) against <strong>3.35 TB/s</strong> of HBM bandwidth. Divide the two: <strong>~295 FLOPs for every byte pulled from HBM</strong> just to keep the tensor cores busy. <strong>TPUs</strong> follow the same blueprint with fewer, much larger parts: a TPU v5p pairs 2 TensorCores and 8 systolic-array MXUs (128&times;128 multiply-add grids, 256&times;256 from v6e on) for 459 TFLOP/s bf16 over 2.8 TB/s HBM (~164 FLOP/byte), dropping GPU warp switching in favor of compiler-scheduled block execution."
    },
    {
      "p": "That ratio sets the <strong>roofline</strong>: attainable throughput is \\(\\min(P_{\\max},\\, B \\cdot I)\\), where \\(I\\) is arithmetic intensity (FLOPs per byte moved). Above the ridge point a kernel is compute-bound; below it, the chip waits on memory. Almost every non-matmul op sits far below the ridge: bf16 ReLU runs at 0.25 FLOP/byte (~1,200&times; under the H100 ridge), and norms or softmax fare similarly. Only large matmuls clear it: an \\(n \\times n\\) bf16 matmul has ideal intensity \\(n/3\\) (assuming each element crosses HBM once), reaching the H100 ridge near \\(n \\approx 900\\). Multiplying \\(b\\) token vectors by large bf16 weights gives \\(I \\approx b\\), so single-user decoding (\\(b = 1\\)) uses 0.3% of peak compute."
    },
    {
      "p": "Even big matmuls hit discrete hardware cliffs. DRAM serves contiguous 128-byte bursts, requiring <strong>memory coalescing</strong> (consecutive threads in a 32-thread warp reading consecutive addresses), while GPUs dispatch thread blocks onto SMs in whole waves. With \\(256\\times 128\\) tiles on a 108-SM A100, \\(N = 1792\\) packs into 98 tiles (1 wave), whereas \\(N = 1793\\) spills to 120 tiles (2 waves, leaving 96 SMs idle on the tail). Shape alignment like this is why padding nanoGPT's vocabulary from 50,257 to 50,304 (a multiple of 64) gave Karpathy a ~25% speedup by hitting a faster tensor-core kernel path."
    },
    {
      "p": "Six levers make kernels fast. Avoiding <strong>warp control divergence</strong> is the only non-memory one; the other five shrink or align data traffic. <strong>Low precision</strong> halves bytes and speeds up tensor cores: Blackwell adds hardware microscaling formats such as <strong>MXFP8</strong> (E4M3 values with one E8M0 scale per 32 elements) and <strong>NVFP4</strong> (4-bit E2M1 with one E4M3 scale per 16 elements). Because 1-D block scales break on a transpose, training quantizes weights twice from BF16 along rows and columns, and because attention, norms, and activations stay in BF16, FP8 typically cuts total step time by 20–30%. <strong>Fusion</strong> (automated for pointwise chains by <code>torch.compile</code>), <strong>recomputation</strong> (3 stacked sigmoids drop from 8 to 5 array transfers), and <strong>tiling</strong> (reusing each HBM load \\(T\\) times in SRAM) attack traffic directly."
    },
    {
      "p": "<strong>FlashAttention</strong> combines tiling, fusion, and backward recomputation into one exact kernel: tile \\(Q, K, V\\) in SRAM, stream <strong>online softmax</strong> across tiles with a running max \\(m\\) and normalizer \\(\\ell\\) (rescaling by \\(e^{m-m'}\\)), and recompute score tiles in backward. On GPT-2 medium on an A100, it executes 13% <em>more</em> FLOPs (75.2 vs. 66.6 GFLOPs) yet cuts HBM traffic 9&times; (40.3 down to 4.4&nbsp;GB) and runs 5.7&times; faster. Extra HBM memory drops from \\(O(N^2)\\) to <strong>\\(O(N)\\)</strong>, while HBM IO drops from \\(\\Theta(Nd + N^2)\\) to <strong>\\(\\Theta(N^2 d^2 / M)\\)</strong> for SRAM capacity \\(M\\)."
    },
    {
      "math": "I_{\\text{ridge}} = \\frac{P_{\\max}}{B} \\approx 295\\text{ FLOP/byte (H100)}, \\qquad \\text{FlashAttention: } O(N)\\text{ extra mem},\\; \\Theta\\!\\left(\\frac{N^2 d^2}{M}\\right)\\text{ HBM IO}"
    },
    {
      "callout": "When a kernel is slow, count bytes before counting FLOPs. Over twenty years peak server FLOP/s scaled ~60,000&times; while DRAM bandwidth grew ~100&times;, pushing more workloads onto the memory-bound slope. Fast GPU and TPU code keeps work on the factory floor and stops walking back to the warehouse.",
      "kind": "key"
    }
  ]
});
