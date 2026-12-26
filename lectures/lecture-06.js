/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 6,
  "estMinutes": 20,
  "topics": [
    "Triton",
    "kernel fusion",
    "FlashAttention",
    "online softmax",
    "memory-bound"
  ],
  "overview": "In a Transformer, nearly every non-matmul op (GeLU, softmax, LayerNorm) is <strong>memory-bound</strong>: in one BERT training profile those ops accounted for ~0.2% of FLOPs but ~39% of wall-clock time (Ivanov et al. 2020). This lecture bridges the programming model and silicon: benchmark with warmup and CUDA synchronization, profile to inspect dispatched kernels, write fused block-level kernels in <strong>Triton</strong> (and CUDA), and synthesize tiling with online softmax into <strong>FlashAttention</strong> so the \\(N \\times N\\) score matrix never touches HBM.",
  "sections": [
    {
      "id": "why-kernels",
      "title": "Why write kernels at all",
      "blocks": [
        {
          "p": "A GPU is a warehouse of slow-but-huge memory (HBM/DRAM) feeding a tiny-but-fast factory floor (registers + SRAM). A kernel's cost is dominated by how many times data crosses that gap, not by the arithmetic itself. The diagnostic is <strong>arithmetic intensity</strong>:"
        },
        {
          "p": "\\(\\text{intensity} = \\dfrac{\\#\\text{FLOPs}}{\\#\\text{bytes moved}}\\). High intensity ⇒ the op keeps the ALUs busy per byte fetched (<em>compute-bound</em>, good). Low intensity ⇒ the op starves waiting on bandwidth (<em>memory-bound</em>, bad)."
        },
        {
          "callout": "<strong>The one rule:</strong> matrix multiply at useful sizes is compute-bound (it has \\(O(N)\\) reuse per element and hits the tensor cores); essentially <em>everything else</em> — elementwise activations, softmax, normalization, dropout — is memory-bound. So for non-matmul ops the lever is <strong>data movement</strong>, not FLOP count.",
          "kind": "key"
        },
        {
          "chart": "bertprofile"
        },
        {
          "table": {
            "head": [
              "Level",
              "A100 size",
              "Role / speed"
            ],
            "rows": [
              [
                "Registers",
                "per-thread",
                "fastest, private to a thread"
              ],
              [
                "L1 / shared memory",
                "192KB per SM (≈164KB shared)",
                "on-chip SRAM, ~10× faster than DRAM"
              ],
              [
                "L2 cache",
                "40MB",
                "on-chip, shared across the 108 SMs"
              ],
              [
                "DRAM (HBM)",
                "80GB",
                "huge but slow — the usual bottleneck"
              ]
            ]
          }
        },
        {
          "h": "Fusion: read once, compute, write once"
        },
        {
          "p": "If you compute an activation as a chain of PyTorch ops, each op is its own CUDA kernel that reads its input from HBM and writes its output back — one round-trip per op. <strong>Fusing</strong> the chain into a single kernel keeps every intermediate on-chip and pays just one read and one write. (Horace He's warehouse/factory analogy.)"
        },
        {
          "code": "def manual_gelu(x):\n    # 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))\n    return 0.5 * x * (1 + torch.tanh(0.79788456 * (x + 0.044715 * x * x * x)))\n\n# Each *, +, tanh is a separate CUDA kernel: 9 kernels, 9 HBM round-trips for one activation.",
          "lang": "python"
        },
        {
          "callout": "Fusion changes <em>zero</em> FLOPs yet wins big: the built-in <code>F.gelu(x, approximate=\"tanh\")</code> runs one kernel, while <code>manual_gelu</code> dispatches a separate elementwise kernel for every operator. On a 16384×16384 input the Spring 2025 trace records about 1.1 ms against 8.1 ms. Same math, a fraction of the memory traffic. (Plain <code>F.gelu(x)</code> computes the exact erf form instead.)",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "benchmark-profile",
      "title": "Benchmark, then profile",
      "blocks": [
        {
          "p": "Spec sheets are marketing; real performance depends on your library version, hardware, and workload. There is no substitute for measuring. <strong>Benchmarking</strong> answers <em>how long?</em> (and how it scales); <strong>profiling</strong> answers <em>where did the time go?</em>"
        },
        {
          "h": "Benchmarking"
        },
        {
          "code": "def benchmark(description, run, num_warmups=1, num_trials=3):\n    for _ in range(num_warmups):      # pay one-time JIT / caching / autotune costs\n        run()\n    if torch.cuda.is_available():\n        torch.cuda.synchronize()      # CUDA is async -- wait for the GPU\n    times = []\n    for trial in range(num_trials):   # repeat to capture variance\n        start = time.time()\n        run()\n        if torch.cuda.is_available():\n            torch.cuda.synchronize()  # do NOT time just the kernel launch\n        times.append((time.time() - start) * 1000)\n    return mean(times)",
          "lang": "python"
        },
        {
          "callout": "Kernel launches are <strong>asynchronous</strong>: the CPU enqueues work and returns immediately. Omit <code>torch.cuda.synchronize()</code> and you time the launch, not the execution — getting absurdly fast, meaningless numbers. Always warm up first (the first call pays JIT/caching/autotune costs) and synchronize before reading the clock.",
          "kind": "pitfall"
        },
        {
          "h": "Profiling"
        },
        {
          "p": "PyTorch's profiler shows which CUDA kernels actually fire. The names are informative: <code>cutlass_80_simt_sgemm_256x128_8x4_nn_align1</code> tells you it dispatched a CUTLASS SGEMM with a 256×128 tile. Different input shapes route to different kernels; <code>manual_gelu</code> shows many tiny elementwise kernels while <code>F.gelu</code> shows one."
        },
        {
          "callout": "Compute-bound vs memory-bound is the lens for reading a profile: a matmul that lands on a well-tiled CUTLASS/tensor-core kernel is near peak FLOPs; a fused-vs-unfused activation differs only in kernel <em>count</em> (HBM traffic). Optimize the bound that actually binds.",
          "kind": "note"
        }
      ]
    },
    {
      "id": "options",
      "title": "Five ways to write a kernel",
      "blocks": [
        {
          "p": "There is a spectrum from \"write nothing\" to \"write everything,\" trading control for effort. The lecture writes the same GeLU five ways: by hand in PyTorch, with the built-in op, with <code>torch.compile</code>, in CUDA, and in Triton. The right choice depends on whether you need fusion the compiler won't find. The table adds CUTLASS and ThunderKittens, two C++ libraries for tensor-core kernels that the lecture does not write code in."
        },
        {
          "table": {
            "head": [
              "Approach",
              "Level",
              "You control",
              "Automated for you"
            ],
            "rows": [
              [
                "PyTorch eager",
                "Python op dispatch",
                "which ops you call",
                "everything — but each op is its own kernel"
              ],
              [
                "torch.compile",
                "Python → Triton",
                "graph capture",
                "fusion + codegen"
              ],
              [
                "Triton",
                "Python, block-level JIT",
                "grid, BLOCK, tiles, masks",
                "coalescing, shared mem, intra-SM sched"
              ],
              [
                "CUDA / C++",
                "C++ ext (load_inline)",
                "threads, shared mem, sync — all of it",
                "almost nothing"
              ],
              [
                "CUTLASS",
                "C++ templates",
                "GEMM/conv tiling primitives",
                "tuned tensor-core MMA pipelines"
              ],
              [
                "ThunderKittens",
                "C++/CUDA tile DSL",
                "tile ops (multiples of 16×16), warp/block",
                "tensor-core pipelining"
              ]
            ]
          }
        },
        {
          "p": "<strong>CUDA</strong> is C/C++ plus GPU APIs; <code>load_inline</code> compiles a kernel string and binds it to Python. You write code for one thread using <code>(blockIdx, blockDim, threadIdx)</code>. Elementwise ops are easy; anything that reads multiple values (matmul, softmax, RMSNorm) forces you to manage shared memory and synchronization by hand."
        },
        {
          "p": "<strong>Triton</strong> (OpenAI, 2021) raises the abstraction from threads to <em>blocks</em>: you think in tiles, write Python, and can step through the kernel in a Python interpreter for debugging. The lecture notes that Triton can outperform PyTorch's own kernels, but its simple examples do not: in the Spring 2025 trace GeLU took about 1.8 ms in Triton, 1.8 ms in naive CUDA, 1.5 ms with <code>torch.compile</code> and 1.1 ms built in."
        },
        {
          "table": {
            "head": [
              "Task",
              "CUDA",
              "Triton"
            ],
            "rows": [
              [
                "Memory coalescing (DRAM transfer)",
                "manual",
                "automatic"
              ],
              [
                "Shared-memory management",
                "manual",
                "automatic"
              ],
              [
                "Scheduling within SMs",
                "manual",
                "automatic"
              ],
              [
                "Scheduling across SMs (the grid)",
                "manual",
                "manual"
              ]
            ]
          }
        },
        {
          "callout": "These collapse into each other: <code>torch.compile</code> codegens <em>Triton</em>; PyTorch's matmuls often run CUTLASS kernels, as the profiler names show; tile-DSLs like ThunderKittens target the tensor cores directly. Triton sits in the sweet spot — Python ergonomics, block-level control, but you still choose the grid (how blocks map across SMs).",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "triton-model",
      "title": "The Triton programming model",
      "blocks": [
        {
          "p": "A Triton kernel is launched over a <strong>grid</strong> of programs; each program (≈ a thread block) gets its <code>program_id</code>, computes a vector of <code>offsets</code> into the tensor, builds a <code>mask</code> for the ragged tail, then <code>tl.load</code> → compute → <code>tl.store</code>. You never touch individual threads."
        },
        {
          "code": "def triton_gelu(x):\n    y = torch.empty_like(x)\n    n = x.numel()\n    block_size = 1024                                  # elements per program\n    num_blocks = triton.cdiv(n, block_size)            # the GRID\n    triton_gelu_kernel[(num_blocks,)](x, y, n, BLOCK_SIZE=block_size)\n    return y\n\n@triton.jit\ndef triton_gelu_kernel(x_ptr, y_ptr, num_elements, BLOCK_SIZE: tl.constexpr):\n    pid = tl.program_id(axis=0)                        # which block am I?\n    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n    mask = offsets < num_elements                      # guard ragged last block\n    x = tl.load(x_ptr + offsets, mask=mask)            # HBM -> registers (once)\n    a = 0.79788456 * (x + 0.044715 * x * x * x)\n    exp = tl.exp(2 * a)\n    tanh = (exp - 1) / (exp + 1)                       # tl.tanh didn't exist\n    y = 0.5 * x * (1 + tanh)\n    tl.store(y_ptr + offsets, y, mask=mask)            # registers -> HBM (once)",
          "lang": "python"
        },
        {
          "list": [
            "<strong>grid</strong> <code>(num_blocks,)</code>: how many programs to launch — you size it via <code>triton.cdiv</code>.",
            "<strong>program_id</strong>: this block's index in the grid; the basis for its slice.",
            "<strong>offsets</strong> = <code>pid*BLOCK + tl.arange(0, BLOCK)</code>: the vector of elements this block owns.",
            "<strong>mask</strong>: disables out-of-bounds lanes when size isn't a multiple of <code>BLOCK_SIZE</code>.",
            "<strong>tl.load / tl.store</strong>: the <em>only</em> HBM traffic — everything between them lives on-chip."
          ],
          "ordered": true
        },
        {
          "h": "From elementwise to reductions: fused softmax"
        },
        {
          "p": "Softmax normalizes each row, so it must read the whole row to get the max and the sum. The naive PyTorch version pays for that in memory traffic — count the reads/writes:"
        },
        {
          "code": "def manual_softmax(x):                 # x: (M rows, N cols)\n    M, N = x.shape\n    x_max = x.max(dim=1)[0]            # MN reads,  M writes\n    x = x - x_max[:, None]            # MN+M reads, MN writes\n    numerator = torch.exp(x)          # MN reads,  MN writes\n    denom = numerator.sum(dim=1)      # MN reads,  M writes\n    y = numerator / denom[:, None]    # MN+M reads, MN writes\n    return y\n    # total: 5MN+2M reads, 3MN+2M writes -- ideal is MN/MN (~4x too much traffic)",
          "lang": "python"
        },
        {
          "p": "The fix: launch <strong>one program per row</strong> with <code>BLOCK_SIZE = next_power_of_2(N)</code> so the entire row fits in SRAM. Max, exponentiate, sum, and normalize all happen on-chip — one HBM read in, one write out."
        },
        {
          "code": "@triton.jit\ndef triton_softmax_kernel(x_ptr, y_ptr, x_row_stride, y_row_stride,\n                          num_cols, BLOCK_SIZE: tl.constexpr):\n    row = tl.program_id(0)                              # one program == one row\n    col = tl.arange(0, BLOCK_SIZE)                      # BLOCK_SIZE >= N\n    x_ptrs = x_ptr + row * x_row_stride + col\n    x_row = tl.load(x_ptrs, mask=col < num_cols, other=float(\"-inf\"))\n    x_row = x_row - tl.max(x_row, axis=0)              # safe softmax (subtract max)\n    num = tl.exp(x_row)\n    y_row = num / tl.sum(num, axis=0)                  # whole row stays in SRAM\n    y_ptrs = y_ptr + row * y_row_stride + col\n    tl.store(y_ptrs, y_row, mask=col < num_cols)",
          "lang": "python"
        },
        {
          "callout": "Keeping the row on-chip collapses the naive 5MN+2M reads / 3MN+2M writes to the ideal MN/MN — roughly a <strong>4× cut in memory traffic</strong>. (The lecture's tally says 5MN+M; it leaves out the M reads of the denominator.) Measured gains are smaller: in the Spring 2025 trace this kernel is about 1.9× faster than the manual version, not 4×.",
          "kind": "insight"
        },
        {
          "chart": "kerneltimes"
        }
      ]
    },
    {
      "id": "tiling",
      "title": "Tiling and shared memory",
      "blocks": [
        {
          "p": "Softmax worked because a row fits in SRAM. Matmul and attention don't — the operands are too big — so you need <strong>tiling</strong>: chop the problem into blocks small enough to stage in shared memory, reuse them, and accumulate partial results."
        },
        {
          "p": "Shared memory is ~10× faster than DRAM but tiny (≈164KB per block) and shared by all threads in a block. The payoff is <strong>data reuse</strong>: in \\(C = A B\\), output elements \\(C_{i,j}\\) and \\(C_{i,j+1}\\) both need the same row of \\(A\\), so loading it once into SRAM amortizes the cost across the whole tile."
        },
        {
          "h": "Tiled matmul"
        },
        {
          "list": [
            "Partition \\(A\\), \\(B\\), \\(C\\) into blocks.",
            "For each pair of blocks: load the \\(A\\)-block and \\(B\\)-block from HBM into shared memory.",
            "Do the mini matrix-multiply on-chip and accumulate into the running partial sum.",
            "Write the finished \\(C\\)-block out once."
          ],
          "ordered": true
        },
        {
          "p": "With no reuse, a matmul costs \\(2MKN\\) reads, one per operand per multiply-add (the lecture writes \\(MKN\\)). Tiles of side \\(T\\) cut that by about \\(T\\times\\). The floor is \\(MK + KN\\), each input read once, and it is reached only when the operands fit on-chip. Going further, the <em>order</em> in which you walk the output blocks affects L2 reuse — a grouped (L2-aware) ordering can load 54 blocks where a row-major sweep loads 90."
        },
        {
          "callout": "<strong>Tiling = stage-in-SRAM-and-reuse.</strong> It is one of the two ingredients (the other is the online softmax in the next section) that combine to give FlashAttention. Hold this idea: never re-read from HBM what you can keep on-chip.",
          "kind": "key"
        }
      ]
    },
    {
      "id": "online-softmax",
      "title": "Online (streaming) softmax",
      "blocks": [
        {
          "p": "A numerically safe softmax takes three passes over the row: find the max, sum the shifted exponentials, normalize. For attention that row is a length-\\(N\\) score vector you'd rather never store. Can we get the max and the sum in a <strong>single streaming pass</strong>, updating as each new value arrives?"
        },
        {
          "p": "Yes — the <em>online</em> softmax (Milakov &amp; Gimelshein 2018) keeps two running scalars per row: the max \\(m\\) and the denominator \\(d = \\sum e^{x - m}\\). As each new \\(x_i\\) arrives:"
        },
        {
          "math": "m_i = \\max\\!\\left(m_{i-1},\\ x_i\\right), \\qquad d_i = d_{i-1}\\, e^{\\,m_{i-1} - m_i} \\,+\\, e^{\\,x_i - m_i}"
        },
        {
          "callout": "<strong>The online softmax is the key trick.</strong> The max and the sum, which normally need the whole row twice, fold into a single left-to-right pass — so you can tile the row, process one block at a time, and still get the exact normalizer. This is precisely what makes streaming attention possible.",
          "kind": "insight"
        },
        {
          "p": "After the last element the softmax is exact: \\(y_i = e^{\\,x_i - m_N} / d_N\\). Writing out every \\(y_i\\) still takes a second pass over the row, so a full softmax goes from three passes to two. Attention avoids even that one: it needs only the sum \\(\\sum_i y_i v_i\\), and a running weighted sum can be rescaled along with \\(d\\) and divided by \\(d_N\\) at the end."
        },
        {
          "callout": "The rescaling factor \\(e^{\\,m_{i-1}-m_i}\\) is not optional. Every earlier term was exponentiated against the <em>old</em> max; when a new value raises the max to \\(m_i\\) you must multiply the running denominator (and, in attention, the running output) by \\(e^{\\,m_{i-1}-m_i}\\) to rebase them. Skip it and the normalization is wrong; drop the max-subtraction entirely and logits above about 11.1 overflow \\(e^{x}\\) in fp16 (max 65,504), giving inf and then NaN. Softmax is shift-invariant, so subtracting the max is exact — and mandatory for stability.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "flashattention",
      "title": "FlashAttention: attention without the N×N",
      "blocks": [
        {
          "p": "Standard attention computes \\(S = QK^\\top\\) (an \\(N \\times N\\) matrix), softmaxes it, then multiplies by \\(V\\). Materializing \\(S\\) and the probabilities in HBM costs \\(O(N^2)\\) memory and \\(O(N^2)\\) HBM reads and writes. For long sequences that traffic, not the multiplies, dominates the runtime."
        },
        {
          "p": "<strong>FlashAttention</strong> (Dao et al., 2022) fuses attention into a single kernel. Tile \\(Q\\), \\(K\\), \\(V\\) into blocks; for each \\(Q\\)-block, loop over \\(K/V\\)-blocks, computing one score tile \\(S_j\\) at a time in SRAM and accumulating an unnormalized running output \\(\\tilde{O}\\) via online softmax stats \\((m, \\ell)\\), then divide by \\(\\ell\\) once at the end. The \\(N \\times N\\) matrix is never written to HBM:"
        },
        {
          "math": "m^{\\text{new}} = \\max\\!\\big(m,\\ \\mathrm{rowmax}(S_j)\\big), \\qquad \\ell^{\\text{new}} = e^{\\,m - m^{\\text{new}}}\\,\\ell \\,+\\, \\mathrm{rowsum}\\!\\big(e^{\\,S_j - m^{\\text{new}}}\\big)"
        },
        {
          "math": "\\tilde{O}^{\\text{new}} = e^{\\,m - m^{\\text{new}}}\\,\\tilde{O} \\;+\\; e^{\\,S_j - m^{\\text{new}}}\\, V_j, \\qquad S_j = \\frac{Q\\,K_j^{\\top}}{\\sqrt{d}}, \\qquad O = \\mathrm{diag}(\\ell)^{-1}\\tilde{O}"
        },
        {
          "table": {
            "head": [
              "",
              "Standard attention",
              "FlashAttention"
            ],
            "rows": [
              [
                "N×N scores in HBM",
                "materialized",
                "never (tiles live in SRAM)"
              ],
              [
                "Extra memory",
                "O(N²)",
                "O(N)"
              ],
              [
                "HBM accesses",
                "Θ(N² + Nd)",
                "Θ(N²d²/M) — still quadratic, far fewer"
              ],
              [
                "Backward pass",
                "reuse stored N×N",
                "recompute from Q,K,V + (m, ℓ)"
              ],
              [
                "Exact?",
                "yes",
                "yes — not an approximation"
              ]
            ]
          }
        },
        {
          "p": "The backward pass would normally need the saved \\(N \\times N\\) probabilities. FlashAttention instead stores only \\(O\\) and the per-row stats \\((m, \\ell)\\) (FlashAttention-2 merges the two into one logsumexp per row), then <strong>recomputes</strong> the score and probability tiles on the fly from \\(Q, K, V\\). That trades extra matmul FLOPs for memory — a good deal because reading the \\(N\\times N\\) matrix from HBM would take longer than recomputing its tiles in SRAM."
        },
        {
          "chart": "flashcost"
        },
        {
          "callout": "FlashAttention is both <strong>faster and more memory-efficient</strong> precisely because it is <em>IO-aware</em>: it does <em>more</em> FLOPs (recomputation) yet fewer HBM accesses, and HBM is the bottleneck. FlashAttention-2 (2023) rebalanced the work partitioning for ~2× more throughput (50–73% of A100 fp16 peak); FlashAttention-3 (2024) exploits Hopper async + FP8. This kernel is what makes long-context training/inference (Llama, etc.) practical.",
          "kind": "connection"
        },
        {
          "callout": "<strong>Syllabus scope note:</strong> In the official Spring 2025 course materials, FlashAttention is introduced conceptually in the <strong>Lecture 5</strong> slides, while the <strong>Lecture 6</strong> executable (<code>lecture_06.py</code>) focuses on benchmarking/profiling, inline CUDA (<code>gelu.cu</code>), and Triton kernels (GeLU, fused softmax, and matmul — with Triton FlashAttention-2 implemented in Assignment 2). The matmul section is written in that file but not called from its <code>main()</code>. In Spring 2026, Lecture 6 (Percy Liang) adds B200 specs, occupancy, shared-memory bank conflicts, CUDA event timing, a tiled row sum and a tiled matmul fused with ReLU. The video title mentions XLA, but the lecture code does not cover it.",
          "kind": "note"
        }
      ]
    }
  ],
  "takeaways": [
    "Large matmuls are compute-bound; nearly all other Transformer ops (GeLU, softmax, normalization) are memory-bound, so HBM traffic—not FLOP count—sets runtime.",
    "Operator fusion leaves FLOPs unchanged while keeping intermediates in registers/SRAM, collapsing per-op HBM round-trips to one read and one write.",
    "CUDA kernel launches are asynchronous: always warm up and call <code>torch.cuda.synchronize()</code> (or use CUDA events) when benchmarking, then profile to inspect dispatched kernels.",
    "Triton programs at block granularity (grid, <code>BLOCK_SIZE</code>, offsets, masks, <code>tl.load</code>/<code>tl.store</code>), automating coalescing, shared-memory layout, and intra-SM scheduling while leaving cross-SM grid mapping manual.",
    "Online softmax tracks running \\((m, \\ell)\\) and rescales by \\(e^{m - m'}\\), fusing max and sum into one stable pass (two passes total to emit probabilities; one pass for attention's weighted value sum).",
    "FlashAttention pairs tiling with online softmax to avoid materializing \\(N \\times N\\) scores (\\(O(N)\\) extra memory) and recomputes score tiles in SRAM during backward—faster despite higher FLOPs because HBM is the bottleneck.",
    "<code>torch.compile</code> emits fused Triton kernels automatically; write custom Triton/CUDA kernels when the compiler misses cross-op fusions like FlashAttention."
  ],
  "references": [
    {
      "label": "CS336 Lecture 6 trace — Kernels, Triton (Spring 2025)",
      "url": "https://cs336.stanford.edu/spring2025-lectures/?trace=var/traces/lecture_06.json"
    },
    {
      "label": "Tillet et al. 2019 — Triton: an IR & compiler for tiled neural-net kernels",
      "url": "https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf"
    },
    {
      "label": "Triton tutorial — fused softmax",
      "url": "https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html"
    },
    {
      "label": "Dao et al. 2022 — FlashAttention: fast & memory-efficient exact attention",
      "url": "https://arxiv.org/abs/2205.14135"
    },
    {
      "label": "Dao 2023 — FlashAttention-2: better parallelism & work partitioning",
      "url": "https://arxiv.org/abs/2307.08691"
    },
    {
      "label": "Shah et al. 2024 — FlashAttention-3 (Hopper, async, FP8)",
      "url": "https://arxiv.org/abs/2407.08608"
    },
    {
      "label": "Milakov & Gimelshein 2018 — Online normalizer calculation for softmax",
      "url": "https://arxiv.org/abs/1805.02867"
    },
    {
      "label": "Horace He — Making Deep Learning Go Brrrr From First Principles",
      "url": "https://horace.io/brrr_intro.html"
    },
    {
      "label": "Ivanov et al. 2020 — Data Movement Is All You Need (BERT op breakdown)",
      "url": "https://arxiv.org/abs/2007.00072"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Why kernels",
      "q": "In a BERT training profile, non-matmul ops account for about 0.2% of the FLOPs but about 39% of the runtime. What explains the gap?",
      "options": [
        "They run at higher precision, so each FLOP takes far more cycles",
        "They branch on the data, so half of each warp's lanes sit masked",
        "They run on the CPU, so tensors must cross PCIe before each op",
        "They move many bytes per FLOP, so HBM bandwidth sets their time"
      ],
      "answer": 3,
      "explain": "Normalization, softmax and elementwise ops read and write whole tensors for a handful of FLOPs per element. They run on the GPU like everything else, but they are memory-bound."
    },
    {
      "id": 2,
      "section": "Why kernels",
      "q": "You fuse a chain of elementwise PyTorch ops into one kernel. Which quantity stays the same?",
      "options": [
        "The number of bytes read from HBM",
        "The number of FLOPs executed",
        "The number of kernels launched",
        "The arithmetic intensity of the work"
      ],
      "answer": 1,
      "explain": "Fusion does the same arithmetic but keeps intermediates in registers, so launches and HBM traffic fall. FLOPs per byte therefore goes up."
    },
    {
      "id": 3,
      "section": "Why kernels",
      "q": "Your matmul kernel is memory-bound. Which change raises its arithmetic intensity?",
      "options": [
        "Reusing each loaded tile for more output elements",
        "Running the same kernel on a GPU with faster HBM",
        "Launching the same kernel with more thread blocks",
        "Splitting it into a multiply kernel and an add kernel"
      ],
      "answer": 0,
      "explain": "Intensity is FLOPs per byte moved, a property of the algorithm. Faster HBM lowers the ridge point, which helps, but the kernel's own intensity is unchanged. Splitting it adds traffic."
    },
    {
      "id": 4,
      "section": "Benchmarking",
      "q": "You time a GPU matmul without <code>torch.cuda.synchronize()</code> and get about 20 µs for both \\(4096\\times4096\\) and \\(8192\\times8192\\) inputs. What did you measure?",
      "options": [
        "The time for the CPU to compile the kernel",
        "The time for the GPU to load the first tiles",
        "The time for the CPU to enqueue the kernel",
        "The time for the GPU to reach peak clock speed"
      ],
      "answer": 2,
      "explain": "CUDA launches return before the work finishes. Real execution would take about 8× longer at twice the side, so a time that ignores size is launch overhead."
    },
    {
      "id": 5,
      "section": "Profiling",
      "q": "Eager PyTorch runs <code>0.5 * x * (1 + torch.tanh(c * (x + a * x * x * x)))</code>, where <code>a</code> and <code>c</code> are Python floats. How many elementwise kernels does the profiler show?",
      "options": [
        "9",
        "3",
        "5",
        "7"
      ],
      "answer": 0,
      "explain": "Count one kernel per operator: six multiplies, two adds and one tanh. Each reads its input from HBM and writes its output back, which is why the fused version is several times faster."
    },
    {
      "id": 6,
      "section": "Options",
      "q": "How does the unit you program differ between Triton and CUDA?",
      "options": [
        "Triton code describes one thread; CUDA code describes a block of elements",
        "Triton code describes one warp; CUDA code describes a full grid of blocks",
        "Triton code describes a whole tensor; CUDA code describes one tensor tile",
        "Triton code describes a block of elements; CUDA code describes one thread"
      ],
      "answer": 3,
      "explain": "A Triton program works on vectors of offsets and the compiler splits them over threads. In CUDA you write what a single thread does, using its block and thread indices."
    },
    {
      "id": 7,
      "section": "Options",
      "q": "What does <code>torch.compile</code> do with a pure-Python <code>manual_gelu</code> on the GPU?",
      "options": [
        "Recognizes the formula and calls PyTorch's built-in GELU",
        "Captures the graph and generates one fused Triton kernel",
        "Instantiates a CUTLASS template with a matching tile size",
        "Launches the same kernels but removes the Python overhead"
      ],
      "answer": 1,
      "explain": "The default backend traces the ops and emits a single Triton kernel for the pointwise chain. In the lecture's run that took 1.5 ms, against 8.1 ms eager and 1.1 ms for the built-in op."
    },
    {
      "id": 8,
      "section": "Options",
      "q": "Moving a kernel from CUDA to Triton automates several decisions. Which one do you still make yourself?",
      "options": [
        "How a block's loads are merged into bursts",
        "How many programs to launch over the data",
        "When threads in a block synchronize",
        "Which values are placed in shared memory"
      ],
      "answer": 1,
      "explain": "You still choose the grid, which is the scheduling across SMs. Coalescing, shared-memory management and scheduling inside an SM move to the compiler."
    },
    {
      "id": 9,
      "section": "Triton",
      "q": "A Triton kernel processes a tensor of 5,000 elements with <code>BLOCK_SIZE = 1024</code> and sizes its grid with <code>triton.cdiv</code>. How many programs run, and how many positions of the last one are masked off?",
      "options": [
        "5 programs, 904 masked",
        "4 programs, 904 masked",
        "5 programs, 120 masked",
        "4 programs, 120 masked"
      ],
      "answer": 2,
      "explain": "\\(\\lceil 5000/1024\\rceil = 5\\) programs cover 5,120 positions, so 120 fall past the end. The last program does have 904 real elements, which is the number not masked."
    },
    {
      "id": 10,
      "section": "Triton",
      "q": "A fused softmax pads each row to <code>BLOCK_SIZE</code>. By mistake the padding is loaded as 0.0 instead of \\(-\\infty\\), and every real logit is negative. What happens to the real probabilities?",
      "options": [
        "They shrink, since padding adds to the denominator",
        "They grow, since padding raises the max of the row",
        "They become NaN, since padding makes the sum infinite",
        "They stay correct, since the store mask hides padding"
      ],
      "answer": 0,
      "explain": "Each padded position acts like an extra logit of 0, which outweighs every negative one. The larger max is harmless because softmax is shift-invariant, but the inflated sum is not."
    },
    {
      "id": 11,
      "section": "Triton",
      "q": "A manual softmax over an \\(M\\times N\\) matrix makes about \\(5MN\\) reads and \\(3MN\\) writes. A fused kernel keeps each row on-chip. By about what factor does HBM traffic fall?",
      "options": [
        "5×",
        "8×",
        "3×",
        "4×"
      ],
      "answer": 3,
      "explain": "The fused kernel reads \\(MN\\) and writes \\(MN\\), so traffic goes from \\(8MN\\) to \\(2MN\\). Comparing reads alone gives 5×, and forgetting the final write gives 8×."
    },
    {
      "id": 12,
      "section": "Tiling",
      "q": "You keep enlarging the tiles of a matmul kernel, and HBM reads fall each time. What eventually stops this from working?",
      "options": [
        "The tiles no longer fit in the chip's L2 cache",
        "The tiles hold more rows than a warp has threads",
        "The tiles no longer fit in an SM's shared memory",
        "The tiles need more FLOPs than the untiled version"
      ],
      "answer": 2,
      "explain": "A tile of side \\(T\\) is reused about \\(T\\) times, but it has to be staged in one SM's roughly 200 KB of shared memory. L2 is hundreds of times larger, and tiling leaves the FLOP count alone."
    },
    {
      "id": 13,
      "section": "Online softmax",
      "q": "You must write out every probability of a very long row. How many passes over the row does online softmax need, compared with standard safe softmax?",
      "options": [
        "One instead of two",
        "Two instead of three",
        "One instead of three",
        "Two instead of four"
      ],
      "answer": 1,
      "explain": "Safe softmax finds the max, sums, then normalizes. The online version merges the first two, but the final max and sum are known only at the end, so writing each probability takes another pass."
    },
    {
      "id": 14,
      "section": "Online softmax",
      "q": "Softmax is computed in fp16 (largest finite value 65,504) without subtracting the max first. Which set of logits breaks it?",
      "options": [
        "\\([10, 9, 8]\\)",
        "\\([5, 5, 5]\\)",
        "\\([-3, -8, -9]\\)",
        "\\([12, 0, -5]\\)"
      ],
      "answer": 3,
      "explain": "\\(e^{12}\\approx 162{,}755\\) overflows to infinity, and infinity over infinity is NaN. \\(e^{10}+e^{9}+e^{8}\\approx 33{,}000\\) still fits. Subtracting the max keeps every exponential at or below 1."
    },
    {
      "id": 15,
      "section": "FlashAttention",
      "q": "FlashAttention computes each output row in one pass over the key and value tiles, without knowing the row's final max in advance. Why does that work?",
      "options": [
        "The partial weighted sum of \\(V\\) can be rescaled when the max changes",
        "The row max can be bounded beforehand from the norms of \\(Q\\) and \\(K\\)",
        "The raw scores are kept in HBM and are normalized after the last tile",
        "Each tile gets its own softmax and the tile outputs are then averaged"
      ],
      "answer": 0,
      "explain": "Attention needs \\(\\sum_j p_j v_j\\), not the individual \\(p_j\\). Multiplying the running output and sum by \\(e^{m_{\\text{old}}-m_{\\text{new}}}\\) rebases them exactly. Averaging per-tile softmaxes would give a different, wrong answer."
    },
    {
      "id": 16,
      "section": "FlashAttention",
      "q": "In its backward pass FlashAttention recomputes attention scores, so it does more FLOPs than standard attention. Why is it still faster?",
      "options": [
        "Rebuilding the scores in fp8 costs less than reading them in fp16 from HBM",
        "Rebuilding only the largest scores costs less than using every stored entry",
        "Rebuilding score tiles in SRAM costs less than reading \\(N\\times N\\) from HBM",
        "Rebuilding the scores on idle SMs costs less than waiting for the next wave"
      ],
      "answer": 2,
      "explain": "The stored matrix would have to be fetched from slow memory, while the tiles come from \\(Q\\), \\(K\\) and \\(V\\) with fast matmuls. The result is exact: nothing is quantized or pruned."
    }
  ]
});
