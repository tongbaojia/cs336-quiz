/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(5, {
  "read": 3,
  "blocks": [
    {
      "p": "A GPU is a blazing-fast factory bolted to a slow, enormous warehouse. The factory is the tensor cores plus tiny, ultra-fast on-chip SRAM; the warehouse is 80&nbsp;GB of HBM, linked by a narrow road. An H100 delivers <strong>~990 TFLOP/s</strong> of dense bf16 compute (half the 1,979 TFLOP/s 2:4 sparse headline) against <strong>3.35 TB/s</strong> of HBM bandwidth. Divide the two: <strong>~295 FLOPs for every byte you haul in</strong> just to keep the factory busy. TPUs obey the exact same physics, swapping GPU tensor cores for a systolic-array MXU."
    },
    {
      "p": "That ratio defines the <strong>roofline</strong>: attainable throughput is \\(\\min(P_{\\max},\\, B \\cdot I)\\), where \\(I\\) is arithmetic intensity (FLOPs per byte moved). Above the ~295 FLOP/byte ridge you are compute-bound and the silicon earns its keep; below it you are memory-bound and the factory idles while the road jams. Almost everything lives below the line: bf16 ReLU does 0.25 FLOP/byte (~1,200× under the ridge), and softmax or RMSNorm fare little better. Only large matmuls clear it — an \\(n \\times n\\) bf16 matmul has ceiling intensity \\(n/3\\) (assuming each element crosses HBM once), crossing the H100 ridge near \\(n \\gtrsim 900\\)."
    },
    {
      "p": "Even big matmuls hit discrete hardware cliffs. DRAM serves contiguous 128-byte bursts (demanding <strong>memory coalescing</strong> across a 32-thread warp), and GPUs schedule thread blocks onto a fixed pool of SMs (108 on A100, 132 on H100) in whole waves. That produces <strong>wave quantization</strong>: with \\(256\\times 128\\) tiles on a 108-SM A100, \\(N=1792\\) packs into 98 tiles (1 wave), while \\(N=1793\\) spills to 120 tiles (2 waves — leaving 96 SMs idle on the tail). Shape effects like this are why padding nanoGPT's vocabulary from 50,257 to 50,304 (a multiple of 64) bought Karpathy a ~25% speedup for free: the larger, aligned matmul dispatches a faster tensor-core kernel path."
    },
    {
      "p": "So the optimizations that matter don't do less math — they move less data: low precision (bf16/FP8), operator fusion, recomputation, and tiling (reusing each HBM load \\(T\\) times in SRAM). <strong>FlashAttention</strong> packs the last three into one kernel, with exact results: tile \\(Q, K, V\\) in SRAM, stream <strong>online softmax</strong> across blocks with a running max \\(m\\) and normalizer \\(\\ell\\) (rescaling by \\(e^{m-m'}\\)), and recompute score tiles in backward instead of saving them. The \\(N \\times N\\) score matrix never touches HBM — slashing extra HBM <strong>memory</strong> from \\(O(N^2)\\) to <strong>\\(O(N)\\)</strong> and cutting HBM <strong>IO</strong> from \\(O(Nd + N^2)\\) to <strong>\\(O(N^2 d^2 / M)\\)</strong>, where \\(M\\) is SRAM capacity (smaller by about \\(M/d^2\\), ~9× on GPT-2 medium in Dao et al. 2022, though still quadratic in \\(N\\), not \\(O(N)\\) traffic)."
    },
    {
      "math": "I_{\\text{ridge}} = \\frac{P_{\\max}}{B} \\approx 295\\text{ FLOP/byte}, \\qquad \\text{FlashAttention: } O(N)\\text{ extra HBM mem},\\; O\\!\\left(\\frac{N^2 d^2}{M}\\right)\\text{ HBM IO}"
    },
    {
      "callout": "When a kernel is slow, don't count FLOPs — count bytes. Over twenty years peak hardware FLOP/s scaled ~60,000× while DRAM bandwidth grew only ~100×, so over time more of your workload lands on the memory-bound side of the ridge. The job was never to do less math. It is to stop walking to the warehouse.",
      "kind": "key"
    }
  ]
});
