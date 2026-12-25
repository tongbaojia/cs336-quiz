/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(6, {
  "read": 3,
  "blocks": [
    {
      "p": "Correctness comes from the programming model; speed lives in the gap between that model and finite silicon. Spec sheets are marketing — library versions, tensor shapes, and hidden kernel launches decide real wall-clock time. That is why <strong>benchmarking beats intuition</strong>: warm up first (to get past JIT compilation and cold caches), call <code>torch.cuda.synchronize()</code> or use CUDA Events (because GPU launches are asynchronous), average across trials, and inspect <code>torch.profiler</code> or Nsight before touching a line of code. Even in class, a naive inline CUDA GeLU matched or edged out a clean hand-written Triton GeLU, while PyTorch's built-in op beat both — reality always gets the last word."
    },
    {
      "p": "The first lever is <strong>fusion</strong>, and the accounting is brutal. Write <code>manual_softmax</code> in eager PyTorch over an \\(M \\times N\\) matrix and five separate kernels fire — row max, subtract, exp, row sum, divide — incurring \\(5MN + 2M\\) reads and \\(3MN + 2M\\) writes (<strong>\\(\\approx 8MN\\)</strong> elements moved to or from HBM). Fuse the row into one kernel so every intermediate stays on-chip, and traffic collapses to \\(MN\\) reads plus \\(MN\\) writes (<strong>\\(2MN\\)</strong>) — a <strong>~4× memory-traffic cut</strong> with identical math."
    },
    {
      "math": "\\text{Naive softmax HBM IO} \\approx 8MN \\;\\longrightarrow\\; \\text{Fused} = 2MN \\quad (\\approx 4\\times\\text{ cut})"
    },
    {
      "p": "Hand-writing that in CUDA means juggling threads, coalescing, shared memory, and <code>__syncthreads()</code> yourself. <strong>Triton</strong> lifts the abstraction from threads to <strong>blocks</strong> — you define the tiles and masks (like padding out-of-bounds softmax lanes with <code>-inf</code> so they shift neither the row max nor the sum, since \\(e^{-\\infty} = 0\\)), and Triton automates coalescing, shared memory, and intra-SM scheduling, leaving only the cross-SM grid (aiming for \\(\\ge 4\\times\\) the SM count to hide wave tails) to you. For pointwise chains, <code>torch.compile</code> and XLA fuse automatically; when you need custom tiling — like a fused matmul-plus-ReLU or Assignment 2's FlashAttention-2 — Triton puts you in control."
    },
    {
      "p": "Two subtler hardware realities sit further down. The first is visible in Triton's generated <strong>PTX</strong> assembly, <strong>thread coarsening</strong>: even with <code>BLOCK_SIZE = 1024</code>, Triton maps work onto fewer physical threads (such as 128 threads processing 8 elements each via vector loads) to amortize indexing. The second is not, because PTX registers are still virtual: <strong>occupancy versus register pressure</strong>. Each SM holds 65,536 32-bit registers, so 128 threads × 160 registers/thread fits just 3 blocks — 12 of 64 warps, or <strong>18.75% occupancy</strong>. Yet occupancy is not the goal: register-hungry tiled kernels often run faster at lower occupancy because on-chip reuse beats latency hiding. (Just watch for 32-bank <strong>SRAM bank conflicts</strong> — solved by swizzling — a separate beast from HBM coalescing.)"
    },
    {
      "callout": "A fast kernel isn't exotic arithmetic — it is disciplined bookkeeping over where bytes sit, verified by the clock. Warm up, synchronize, profile, inspect the PTX, and refuse to move a single byte you didn't have to.",
      "kind": "insight"
    }
  ]
});
