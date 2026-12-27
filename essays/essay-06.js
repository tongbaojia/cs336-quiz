/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(6, {
  "read": 3,
  "blocks": [
    {
      "p": "Correctness comes from the programming model; speed lives in the gap between that model and finite silicon. Because library versions, tensor shapes, and hidden launches decide wall-clock time, <strong>benchmarking and profiling come first</strong>. Warm up past compilation and cold caches, record GPU timestamps with <strong>CUDA Events</strong> and <code>torch.cuda.synchronize()</code> (since launches are asynchronous), average across trials, and inspect <code>torch.profiler</code> or Nsight before editing code. Even for a plain matmul, the profiler shows the library swapping CUTLASS kernels and tile shapes as dimensions change, while small shapes sit on a flat overhead floor."
    },
    {
      "p": "The first lever is <strong>kernel fusion</strong>, and the byte accounting is stark. On a \\(16{,}384 \\times 16{,}384\\) fp32 tensor (1.07 GB), eager <code>naive_gelu</code> fires nine kernels that move 22 full tensors (23.6 GB) in 3.39 ms of kernel time. Fusing into one kernel cuts traffic to 2 tensors (2.15 GB), dropping kernel time 11× to 0.31 ms (built-in) or 0.34 ms (<code>torch.compile</code>, which emits Triton), near the 0.27 ms HBM floor at 8 TB/s. Row-wise softmax tells the same story: five eager kernels move \\(5MN + 2M\\) reads and \\(3MN + 2M\\) writes (<strong>\\(\\approx 8MN\\)</strong>), while one fused kernel moves <strong>\\(2MN\\)</strong>."
    },
    {
      "math": "\\text{Naive GeLU: } 22\\text{ tensors} \\to 2\\ (11\\times) \\qquad \\text{Naive softmax: } {\\approx}8MN \\to 2MN\\ (4\\times)"
    },
    {
      "p": "Writing fused kernels in CUDA means managing threads, coalescing, shared memory, and synchronization by hand. <strong>Triton</strong> raises the unit of thought to a <strong>thread block</strong>: you pick the grid, tile sizes, and masks (padding softmax with <code>-inf</code> so \\(e^{-\\infty}=0\\), and row sums with <code>0.0</code>), while the compiler handles coalescing and on-chip placement. When data outgrows one block, <strong>tiling</strong> reuses loaded chunks on chip: a matmul with \\(64 \\times 64\\) output tiles reads HBM 64× less than no reuse, and fusing ReLU before the single store saves an extra pass over \\(C\\). Pair tiling and fusion with online softmax and you get Assignment 2's FlashAttention."
    },
    {
      "p": "Hardware effects underneath still decide the ceiling. Triton's generated <strong>PTX</strong> reveals <strong>thread coarsening</strong>: a <code>BLOCK_SIZE = 1024</code> GeLU kernel compiles to 128 threads loading 8 floats each via vector instructions. Registers bound <strong>occupancy</strong>: with 65,536 registers per SM, 128 threads using 160 registers each fit 3 blocks, or 12 of 64 warps (<strong>18.75%</strong>), yet low occupancy can still win when each thread reuses more data on chip. Keep the two memory traps separate: <strong>bank conflicts</strong> serialize 32-bank SRAM reads (fixed by spreading accesses via swizzling), while <strong>coalescing</strong> packs warp HBM reads into 128-byte cache lines (fixed by keeping accesses adjacent). Finally, <strong>wave quantization</strong> idles SMs when a grid slightly exceeds a multiple of the SM count (such as 160 blocks on a 148-SM B200)."
    },
    {
      "callout": "Fast GPU kernels come from disciplined bookkeeping over where bytes sit, verified by the clock. Warm up, synchronize, profile, read the PTX, and refuse to move a single byte you didn't have to.",
      "kind": "insight"
    }
  ]
});
