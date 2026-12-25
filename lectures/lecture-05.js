/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 5,
  "estMinutes": 20,
  "topics": [
    "roofline",
    "memory hierarchy",
    "tensor cores",
    "tiling",
    "FlashAttention"
  ],
  "overview": "LLM scaling tracks GPU throughput scaling, yet compute has outpaced memory bandwidth by orders of magnitude. This lecture maps the GPU <strong>execution model</strong> (SMs, 32-thread SIMT warps, thread blocks), the <strong>memory hierarchy</strong> (registers → SRAM → L2 → HBM), and the <strong>roofline model</strong> (arithmetic intensity vs. H100's ~295 FLOP/byte dense bf16 ridge), showing how fusion, recomputation, coalescing, tiling, and <strong>FlashAttention</strong> minimize HBM traffic.",
  "sections": [
    {
      "id": "why-gpus",
      "title": "Why GPUs run the show",
      "blocks": [
        {
          "p": "Compute buys predictable capability gains (Kaplan et al. scaling laws), so the cheapest path to a better model is often more/better-utilized FLOPs. The catch: classic single-thread <em>Dennard scaling</em> (frequency × density at constant power) tapped out in the mid-2000s. What kept compute doubling is <strong>parallel</strong> scaling — single-chip inference throughput has grown &gt;1000× in ~10 years by Bill Dally's HotChips figure, part of it from lower-precision number formats. The course's blunt framing: <strong>no LLM scaling without GPU scaling</strong>."
        },
        {
          "p": "The goal is to ground CUDA performance in hardware mechanics: diagnose <em>why</em> a kernel stalls and design algorithms that stay near peak hardware throughput. That rests on two architectural facts — massive SIMT thread parallelism and a steep memory hierarchy."
        },
        {
          "h": "CPU vs GPU: latency vs throughput"
        },
        {
          "p": "A CPU spends its transistor budget making a <em>few</em> threads finish fast: deep caches, branch predictors, out-of-order execution. A GPU spends the same budget on <em>many</em> tiny ALUs and almost no per-lane control, hiding latency not with caches but by having thousands of threads ready to swap in. CPUs optimize <strong>latency</strong>; GPUs optimize <strong>throughput</strong>."
        },
        {
          "table": {
            "head": [
              "",
              "CPU",
              "GPU"
            ],
            "rows": [
              [
                "Optimize for",
                "latency — finish one thread fast",
                "throughput — total work per second"
              ],
              [
                "Cores",
                "few, fat (OoO, big caches, branch pred.)",
                "thousands of tiny ALUs (SPs) + tensor cores"
              ],
              [
                "Hides latency by",
                "caches + speculation",
                "swapping among many resident warps"
              ],
              [
                "Best at",
                "branchy serial code",
                "regular, data-parallel matmul"
              ]
            ]
          }
        },
        {
          "callout": "The whole lecture in one sentence: <strong>compute (especially matmul) has scaled far faster than memory bandwidth</strong>, so making GPUs fast is mostly about respecting the memory hierarchy and <em>minimizing data movement</em>.",
          "kind": "key"
        }
      ]
    },
    {
      "id": "execution-model",
      "title": "Execution model: SMs, warps, threads",
      "blocks": [
        {
          "p": "A GPU is an array of <strong>Streaming Multiprocessors</strong> (SMs) — an H100 SXM has 132 — that execute independently. Each SM packs many CUDA cores / streaming processors (SPs), tensor cores, a large register file, and on-chip shared memory / L1. Programming is <strong>SIMT</strong> (single-instruction, multiple-thread): all threads in a group run the same instruction on different data."
        },
        {
          "h": "The CUDA hierarchy"
        },
        {
          "table": {
            "head": [
              "Software",
              "Hardware",
              "Memory it sees"
            ],
            "rows": [
              [
                "thread",
                "one lane / SP",
                "private registers"
              ],
              [
                "warp (32 threads)",
                "executes in lockstep on an SM",
                "registers (+ warp shuffles)"
              ],
              [
                "block (group of warps)",
                "pinned entirely to one SM",
                "that SM's shared memory; can sync"
              ],
              [
                "grid (all blocks)",
                "spread across all SMs",
                "global memory (HBM)"
              ]
            ]
          }
        },
        {
          "p": "Two facts drive everything downstream. (1) A <strong>warp</strong> is 32 consecutively-numbered threads that issue the <em>same</em> instruction together. (2) A <strong>block</strong> is scheduled as a unit onto one SM, so its threads share that SM's fast shared memory and can synchronize cheaply — but anything that must cross blocks has to round-trip through slow global memory."
        },
        {
          "callout": "<strong>Control divergence.</strong> Because a warp is SIMT, an <code>if/else</code> whose threads disagree doesn't branch — the warp executes <em>both</em> paths with inactive lanes masked off, serializing the work (up to #paths slowdown). Conditionals are legal but cost throughput; keep branches warp-aligned.",
          "kind": "pitfall"
        },
        {
          "p": "<strong>Occupancy</strong> = resident warps ÷ the SM's max warps, capped by registers/thread, shared-memory/block, and block size. More resident warps means more latency to hide behind (something to run while others wait on HBM). But occupancy is <em>not</em> a target to maximize: register- and shared-memory-hungry kernels (FlashAttention, CUTLASS GEMMs) often run faster at <em>low</em> occupancy because data reuse beats latency hiding."
        },
        {
          "callout": "TPUs and most accelerators share the GPU's shape — lightweight control, a big fast matmul unit, fast on-chip memory — but drop the warp abstraction (everything is block/tile granularity). The differences that matter at scale are mostly <em>networking</em> (the parallelism lecture), not the core compute model.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "memory-hierarchy",
      "title": "The memory hierarchy: registers → SRAM → L2 → HBM",
      "blocks": [
        {
          "p": "Closer to the SM means faster, smaller, and far more expensive per byte. Registers and L1/shared memory live <em>inside</em> the SM; the L2 cache is shared on-die across SMs; HBM/DRAM is the stack of memory chips next to the die. Representative H100-class numbers (orders of magnitude matter more than exact digits):"
        },
        {
          "table": {
            "head": [
              "Level",
              "Scope",
              "Size",
              "Bandwidth",
              "Latency"
            ],
            "rows": [
              [
                "Registers",
                "per-thread",
                "256 KB / SM",
                "~100s TB/s (aggregate)",
                "~1 cycle"
              ],
              [
                "Shared mem / L1 (SRAM)",
                "per-block",
                "up to 228 KB / SM",
                "~33 TB/s aggregate (2026 lecture estimate)",
                "~20–30 cyc"
              ],
              [
                "L2 cache",
                "whole GPU",
                "~50 MB",
                "~12 TB/s (2026 lecture estimate)",
                "~150–250 cyc"
              ],
              [
                "HBM / DRAM (global)",
                "whole GPU",
                "80 GB",
                "3.35 TB/s",
                "~400–800 cyc"
              ]
            ]
          }
        },
        {
          "callout": "Think of it as <strong>warehouse : DRAM :: factory : SRAM</strong>. The warehouse (HBM) holds everything but is far and slow; the factory floor (SRAM) is blazing fast but tiny. The lecture's rule of thumb: SRAM is ~8× faster than DRAM and ~100× more expensive per byte. <em>Fast kernels minimize trips to the warehouse</em> — stage data into SRAM, do all the work there, write back once.",
          "kind": "insight"
        },
        {
          "p": "The memory <em>model</em> mirrors the hardware: a thread's registers are private, a block's shared memory is shared among its warps, and anything global lives in HBM. The art of a GPU kernel is choosing what to hoist into registers/SRAM and how long to keep it there."
        },
        {
          "h": "Coalescing and DRAM bursts"
        },
        {
          "p": "DRAM is read in <strong>bursts</strong>: a whole row is copied to the sense amplifiers, so each access returns a fixed-size chunk (a 32-/128-byte transaction). A warp's 32 loads are <em>coalesced</em> if their addresses fall in the same burst → one transaction serves all 32. If threads stride apart (e.g. walking down columns of a row-major matrix), you pay up to 32 separate transactions. With 32-byte sectors and fp32 values, each fetch uses 4 of its 32 bytes, so about 8× the needed bandwidth is spent."
        },
        {
          "callout": "Same FLOPs, wrong layout, very different speed. An uncoalesced access pattern can turn a compute-bound matmul into a memory-bound crawl. The fix — tiling — happens to also <em>coalesce</em> the loads, which is part of why it wins twice.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "roofline",
      "title": "Compute-bound vs memory-bound: the roofline",
      "blocks": [
        {
          "p": "Every kernel is limited by either compute (peak FLOP/s) or memory (peak bytes/s) — never both at once. Which one is set by <strong>arithmetic intensity</strong> \\(I = \\text{FLOPs} / \\text{bytes moved}\\) (bytes to/from HBM). The roofline model makes this exact:"
        },
        {
          "math": "\\text{attainable FLOP/s} \\;=\\; \\min\\!\\big(\\pi_{\\text{peak}},\\; I \\cdot \\beta\\big), \\qquad I_{\\text{ridge}} \\;=\\; \\frac{\\pi_{\\text{peak}}}{\\beta}"
        },
        {
          "p": "Below the <strong>ridge point</strong> \\(I_{\\text{ridge}}\\) you are memory-bound (the \\(I\\cdot\\beta\\) slope); above it, compute-bound (the flat \\(\\pi_{\\text{peak}}\\) roof). Plug in an H100: \\(\\pi_{\\text{peak}} \\approx 990\\,\\text{TFLOP/s}\\) (dense bf16), \\(\\beta = 3.35\\,\\text{TB/s}\\), so \\(I_{\\text{ridge}} \\approx 295\\) FLOP/byte. (A100 bf16: \\(312/2.0 \\approx 156\\).)"
        },
        {
          "callout": "On an H100 you must do <strong>~300 bf16 FLOPs for every byte you pull from HBM</strong> just to keep the tensor cores busy. Anything less and the matmul units idle, waiting on memory. That single ratio — compute ÷ bandwidth — is the design constraint behind fusion, tiling, and FlashAttention.",
          "kind": "insight"
        },
        {
          "h": "Do the arithmetic"
        },
        {
          "p": "<strong>Elementwise ReLU</strong> (read \\(x\\), write \\(x\\), 1 FLOP): in fp32 you move 8 bytes/element → \\(I = 1/8 = 0.125\\); in fp16, 4 bytes → \\(I = 0.25\\) FLOP/byte. Those are about 2,400× and 1,200× below the ridge → hopelessly <em>memory-bound</em>. Runtime is set by bytes moved, so halving precision ~halves the time. Normalization, softmax, and activations all live here."
        },
        {
          "math": "I_{\\text{matmul}}(n) \\;=\\; \\frac{2n^3}{2\\,(3n^2)} \\;=\\; \\frac{n}{3}\\ \\text{FLOP/byte} \\quad(\\text{square } n\\times n,\\ \\text{fp16, each element crosses HBM once})"
        },
        {
          "p": "<strong>Matmul</strong> is the opposite: it touches \\(3n^2\\) elements but does \\(2n^3\\) FLOPs, so intensity <em>can</em> grow with \\(n\\). The \\(n/3\\) figure is the best case, where on-chip memory reuses every element perfectly; it clears the H100 ridge once \\(n \\gtrsim 900\\). With no reuse, both operands are fetched for every multiply-add and \\(I \\approx 0.5\\) FLOP/byte at any size. Tiles of side \\(T\\) land in between, near \\(T/2\\) for large \\(n\\), which is why tiling matters. A GEMV (batch-1 decode) has nothing to reuse in the matrix: \\(I \\approx 1\\), badly memory-bound. Same op, different regime, decided by shape."
        },
        {
          "callout": "Compute has outrun bandwidth for decades — the <em>AI memory wall</em> (Gholami et al.). Over 20 years, peak server FLOP/s grew ~3.0× every two years, DRAM bandwidth ~1.6× and interconnect ~1.4×. From A100 to H100 the bf16 ridge rose from 156 to 295 FLOP/byte, so more workloads slid onto the memory-bound side.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "tensor-cores",
      "title": "Tensor cores, precision, and throughput",
      "blocks": [
        {
          "p": "Since Volta, GPUs have <strong>tensor cores</strong> — dedicated matrix-multiply-accumulate units that do a small tile MMA (e.g. a 16×16 block) per instruction. They make matmul <strong>&gt;10× faster</strong> than generic floating-point ops on the same chip, which is why the single most important move in GPU programming is casting your computation as matmul."
        },
        {
          "table": {
            "head": [
              "dtype",
              "H100 dense throughput",
              "vs FP32"
            ],
            "rows": [
              [
                "FP32 (CUDA cores)",
                "~67 TFLOP/s",
                "1×"
              ],
              [
                "TF32 (tensor core)",
                "~495 TFLOP/s",
                "~7×"
              ],
              [
                "BF16 / FP16 (tensor core)",
                "~990 TFLOP/s ≈ 1e15",
                "~15×"
              ],
              [
                "FP8 (tensor core)",
                "~1,979 TFLOP/s ≈ 2e15",
                "~30×"
              ]
            ]
          }
        },
        {
          "p": "Low precision wins twice. (1) Tensor-core throughput roughly <em>doubles</em> each time you halve the bits (bf16 → fp8). (2) Fewer bits = fewer bytes to move = higher arithmetic intensity and less memory pressure. Mixed precision keeps a higher-precision accumulator (fp32) so the matmul stays numerically stable while inputs ride in bf16/fp8."
        },
        {
          "callout": "Watch the asterisk. NVIDIA's headline <strong>1,979 bf16 TFLOP/s</strong> for the H100 is <em>with 2:4 structured sparsity</em>; the <strong>dense</strong> figure is ~990 TFLOP/s ≈ 1e15 FLOP/s. Always check dense-vs-sparse and the accumulation dtype before quoting a peak.",
          "kind": "key"
        },
        {
          "p": "Occupancy interacts here: low-precision tiles use fewer registers and less shared memory, so you can fit larger tiles. But tensor cores are so fast that matmul kernels are usually bound by <em>feeding</em> them (shared-memory bandwidth, async copies), not by occupancy. The job is keeping the matmul unit fed, not maximizing resident warps."
        }
      ]
    },
    {
      "id": "kernel-tricks",
      "title": "Making kernels fast: fusion, recomputation, tiling",
      "blocks": [
        {
          "p": "Given the roofline, the playbook is mechanical: <strong>cut bytes moved</strong> and <strong>reuse data in SRAM</strong>. The lecture lists six levers (control divergence, low precision, fusion, recomputation, coalescing, tiling); the three that dominate ML kernels are fusion, recomputation, and tiling."
        },
        {
          "h": "Fusion — stop shipping to the warehouse"
        },
        {
          "p": "Treat the GPU as a factory and HBM as a warehouse. Each unfused op ships its inputs in from the warehouse and writes results back out — pure overhead if the next op needs them immediately. Computing \\(\\sin^2 x + \\cos^2 x\\) naively launches <strong>5 kernels</strong> (5 HBM round-trips); fused, it is <strong>one</strong> kernel that reads \\(x\\) once and writes the result once. <code>torch.compile</code> finds these pointwise fusions automatically."
        },
        {
          "code": "import torch\n\ndef f(x):\n    return torch.sin(x) ** 2 + torch.cos(x) ** 2\n\ny = f(x)                 # eager: ~5 pointwise kernels, 5 HBM round-trips\n\nfast = torch.compile(f)  # fused: ONE kernel, read x once, write y once\ny = fast(x)",
          "lang": "python"
        },
        {
          "h": "Recomputation — trade FLOPs for bytes"
        },
        {
          "p": "Backprop must keep activations around for the backward Jacobians. Stacking three sigmoids and saving every activation costs ~8 HBM read/writes at terrible intensity. <strong>Throw the activations away and recompute</strong> them in the backward pass: ~5/8 of the memory traffic, spending cheap FLOPs to save scarce bandwidth — a clear win on memory-bound ops. This is activation checkpointing (min-cut recomputation), and it is exactly what FlashAttention does in its backward pass."
        },
        {
          "h": "Tiling — the big one"
        },
        {
          "p": "Split the matmul into tiles: load an \\(A\\)-tile and \\(B\\)-tile into shared memory, compute every partial product that uses them, then advance. Each input is read from HBM \\(N/T\\) times instead of \\(N\\) times (and \\(T\\) times from fast SRAM) — a factor-\\(T\\) cut in global reads, and the tile loads come out coalesced."
        },
        {
          "math": "\\text{global reads per element:}\\quad N \\;\\longrightarrow\\; N/T \\qquad(\\text{a } T\\times \\text{ reduction})"
        },
        {
          "callout": "Tiling has two quantization cliffs. <strong>Tile quantization:</strong> if a matrix dim isn't a multiple of the tile, edge tiles are padded → wasted compute. <strong>Wave quantization:</strong> a 256×128 tile on a 1792² matmul makes \\(7\\times14 = 98\\) tiles, which fit an A100's 108 SMs → one clean wave; bump to 1793² and it's \\(8\\times15 = 120\\) tiles &gt; 108, so a <em>second</em> wave runs just 12 tiles while 96 SMs sit idle. A 0.06% bigger side can cost up to ~2× the time. \"Bigger is faster\" is really \"aligned to the hardware is faster.\"",
          "kind": "pitfall"
        },
        {
          "callout": "All three tricks are the same idea read through the roofline: the ~300 FLOP/byte compute:bandwidth ratio is the enemy. Fusion and recomputation <em>cut the bytes</em>; tiling <em>raises reuse</em> so each HBM byte feeds ~\\(T\\times\\) more FLOPs. Kernel design is bandwidth accounting.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "flashattention",
      "title": "Putting it together: FlashAttention",
      "blocks": [
        {
          "p": "Attention is \\(\\text{softmax}(QK^\\top/\\sqrt{d})\\,V\\) — two matmuls, \\(QK^\\top\\) and then \\(PV\\) with \\(P\\) the softmax output. The naive implementation materializes \\(N\\times N\\) matrices in HBM: write the scores \\(S\\), read them back for the softmax, write \\(P\\), read it again for the \\(V\\) matmul. That is \\(O(N^2)\\) memory and \\(O(Nd + N^2)\\) HBM traffic — memory-bound, and a big part of why long context is expensive."
        },
        {
          "p": "<strong>FlashAttention</strong> (Dao et al. 2022) is this entire lecture applied to attention: <em>tile</em> the \\(Q/K/V\\) matmuls so blocks of \\(S\\) live only in SRAM, <em>fuse</em> the exponential/softmax into the same kernel, and never write the full \\(S\\) to HBM. The result is \\(O(N)\\) extra memory and \\(O(N^2 d^2 / M)\\) HBM accesses for an SRAM of size \\(M\\). Traffic is still quadratic in \\(N\\); it shrinks by a factor of about \\(M/d^2\\), which is large for typical head dimensions. The result is <strong>exact</strong>, not an approximation."
        },
        {
          "h": "The one hard part — online softmax"
        },
        {
          "p": "Softmax needs a row max and a row sum, but tiling only ever sees one block of the row at a time. <strong>Online softmax</strong> (Milakov &amp; Gimelshein 2018) keeps a running max \\(m\\) and running denominator \\(\\ell\\), and on each new tile rescales the accumulator by \\(e^{\\,m_{\\text{old}} - m_{\\text{new}}}\\) — a telescoping update that produces the <em>exact</em> softmax tile-by-tile, never needing the whole row in memory."
        },
        {
          "math": "m_i = \\max\\!\\big(m_{i-1},\\, \\tilde m_i\\big), \\qquad \\ell_i = e^{\\,m_{i-1}-m_i}\\,\\ell_{i-1} \\;+\\; \\textstyle\\sum_j e^{\\,x_{ij}-m_i}"
        },
        {
          "code": "m, l, acc = -inf, 0.0, 0.0          # running max, denom, output accumulator\nfor S_blk, V_blk in tiles_of_the_row:   # one K/V tile at a time, kept in SRAM\n    m_new = max(m, S_blk.max())\n    scale = exp(m - m_new)              # rescale the old partial results\n    p     = exp(S_blk - m_new)\n    l     = l * scale + p.sum()\n    acc   = acc * scale + p @ V_blk\n    m     = m_new\nout = acc / l                           # == exact softmax(S) @ V",
          "lang": "python"
        },
        {
          "callout": "FlashAttention is the canonical proof that <strong>GPU performance = matmul + data movement</strong>: tiling, fusion, online recurrence, and backward recomputation, all aimed at the memory hierarchy. Lecture 6 generalizes this to writing your own CUDA/Triton kernels — the same four tricks reappear there.",
          "kind": "connection"
        },
        {
          "callout": "<strong>Spring 2026 evolution:</strong> Retitled <em>GPUs, TPUs</em> — adding <strong>TPU systolic-array MXUs</strong> vs. GPU Tensor Cores, explicit roofline equations, and low-precision <strong>FP8</strong> (E4M3/E5M2) plus microscaling formats: <strong>MXFP8</strong> (one power-of-two scale per 32 elements, so transposing changes the scale groups) and what the slide calls <strong>MXFP4</strong> with one E4M3 scale per 16 values. The latter matches NVIDIA's NVFP4; the OCP MXFP4 format uses 32-element blocks with a power-of-two scale. The lecture estimates ~20–30% training savings from FP8, not the full 2×.",
          "kind": "note",
          "title": "Spring 2026 update"
        }
      ]
    }
  ],
  "takeaways": [
    "GPUs optimize throughput over latency: thousands of ALUs across SMs execute 32-wide SIMT warps, with thread blocks pinned to one SM sharing fast on-chip SRAM.",
    "The memory hierarchy (registers → SRAM → L2 → HBM) spans orders of magnitude in capacity, bandwidth, and latency; fast kernels stage working sets in SRAM to minimize HBM trips.",
    "Arithmetic intensity (FLOP/byte) against the hardware ridge (~295 on H100 dense bf16, ~156 on A100) separates memory-bound ops (elementwise, softmax, norm, GEMV) from compute-bound ops (large well-tiled matmuls).",
    "Tensor cores accelerate matmul by &gt;10× and reward lower precision (H100 dense bf16 ~990 TFLOP/s, fp8 ~1,979 TFLOP/s); always verify dense vs. 2:4 sparse specs and accumulator dtype.",
    "Fusion and recomputation reduce HBM transfers; tiling with tile width \\(T\\) raises SRAM reuse for a \\(T\\times\\) cut in global reads, subject to tile-alignment and SM wave-quantization cliffs.",
    "FlashAttention combines tiling, online softmax, fusion, and backward recomputation to compute exact attention in \\(O(N)\\) extra memory and \\(\\Theta(N^2 d^2 / M)\\) HBM accesses."
  ],
  "references": [
    {
      "label": "CS336 Lecture 5 slides — GPUs (Tatsu Hashimoto)",
      "url": "https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%205%20-%20GPUs.pdf"
    },
    {
      "label": "Dao et al. 2022 — FlashAttention",
      "url": "https://arxiv.org/abs/2205.14135"
    },
    {
      "label": "Milakov & Gimelshein 2018 — Online softmax",
      "url": "https://arxiv.org/abs/1805.02867"
    },
    {
      "label": "Horace He — Making Deep Learning Go Brrrr",
      "url": "https://horace.io/brrr_intro.html"
    },
    {
      "label": "Horace He — What Shapes Do Matrix Multiplications Like?",
      "url": "https://www.thonking.ai/p/what-shapes-do-matrix-multiplications"
    },
    {
      "label": "Gholami et al. 2024 — AI and Memory Wall",
      "url": "https://arxiv.org/abs/2403.14123"
    },
    {
      "label": "NVIDIA H100 Tensor Core GPU datasheet",
      "url": "https://www.nvidia.com/en-us/data-center/h100/"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Execution model",
      "q": "In a 32-thread warp, half the threads take the <code>if</code> branch and half take the <code>else</code>. Each path alone costs \\(c\\) cycles. How long does the warp take?",
      "options": [
        "About \\(c\\): the two paths run side by side on different lanes",
        "About \\(2c\\): the two paths run in turn, with idle lanes masked",
        "About \\(c\\): the scheduler regroups threads into uniform warps",
        "About \\(c/2\\): each path needs only half of the warp's threads"
      ],
      "answer": 1,
      "explain": "A warp issues one instruction at a time, so divergent paths are serialized. Threads are not re-sorted into new warps, which is why branches should be warp-aligned."
    },
    {
      "id": 2,
      "section": "Execution model",
      "q": "A thread needs a value computed by a thread in a different block, on another SM. Which path does the CUDA model in the lecture provide?",
      "options": [
        "Writing it to shared memory and reading it back",
        "Passing it through registers with a warp shuffle",
        "Reading it from the other SM's coherent L1 cache",
        "Writing it to global memory and reading it back"
      ],
      "answer": 3,
      "explain": "Shared memory belongs to one block and shuffles work inside one warp, so anything that crosses blocks goes through global memory."
    },
    {
      "id": 3,
      "section": "Memory hierarchy",
      "q": "On an H100, all the threads of a block reuse the same 128 KB tile many times. Which is the fastest level that can hold it for them?",
      "options": [
        "Shared memory of one SM",
        "Registers of one thread",
        "The L2 cache of the chip",
        "The HBM next to the die"
      ],
      "answer": 0,
      "explain": "An SM offers up to 228 KB of shared memory that every thread in the block can read. One thread's registers hold only about 1 KB and are private; L2 and HBM fit the tile but are slower."
    },
    {
      "id": 4,
      "section": "Memory hierarchy",
      "q": "SRAM is much faster than DRAM. By the lecture's account, why isn't all of a GPU's memory SRAM?",
      "options": [
        "It draws roughly 100× more power per read",
        "It delivers less bandwidth as it gets larger",
        "It costs roughly 100× more per byte",
        "It can be written by only one SM at a time"
      ],
      "answer": 2,
      "explain": "The lecture puts SRAM at about 8× faster but about 100× more expensive than DRAM, so it is kept small and close to the compute."
    },
    {
      "id": 5,
      "section": "Memory hierarchy",
      "q": "A matrix is stored row-major with 4,096 fp32 columns. Each of a warp's 32 threads loads one element. Which pattern is coalesced?",
      "options": [
        "Thread \\(i\\) reads row \\(i\\) of one shared column",
        "Thread \\(i\\) reads the diagonal element \\((i, i)\\)",
        "Thread \\(i\\) reads column \\(i\\) of one shared row",
        "Thread \\(i\\) reads column \\(32i\\) of one shared row"
      ],
      "answer": 2,
      "explain": "Neighbouring columns of a row are adjacent in memory, so 32 fp32 loads fit in one 128-byte burst. Going down a column strides by 16 KB per thread, and a stride of 32 columns is already 128 bytes."
    },
    {
      "id": 6,
      "section": "Roofline",
      "q": "A kernel does \\(10^{12}\\) FLOPs and moves \\(10^{11}\\) bytes to and from HBM. The GPU peaks at \\(10^{15}\\) FLOP/s and \\(2\\times10^{12}\\) bytes/s. What is the best possible runtime under the roofline model?",
      "options": [
        "50 ms",
        "1 ms",
        "51 ms",
        "0.5 ms"
      ],
      "answer": 0,
      "explain": "Compute needs 1 ms and memory needs \\(10^{11}/(2\\times10^{12}) = 50\\) ms. The roofline model overlaps the two, so the larger one sets the time rather than their sum."
    },
    {
      "id": 7,
      "section": "Roofline",
      "q": "An H100 has a bf16 ridge point near 295 FLOP/byte. Suppose HBM bandwidth doubled and peak FLOP/s stayed the same. Where would the ridge move?",
      "options": [
        "To about 590 FLOP/byte",
        "To about 150 FLOP/byte",
        "To about 210 FLOP/byte",
        "To about 75 FLOP/byte"
      ],
      "answer": 1,
      "explain": "The ridge is peak FLOP/s divided by bandwidth, so doubling bandwidth halves it. More kernels then count as compute-bound."
    },
    {
      "id": 8,
      "section": "Roofline",
      "q": "You convert an elementwise ReLU over a large tensor from fp32 to fp16 on an H100. What should happen to its runtime?",
      "options": [
        "It drops about 4×, since bytes halve and FLOP/s doubles",
        "It drops about 15×, since tensor cores now do the work",
        "It stays the same, since the FLOP count has not changed",
        "It drops about 2×, since half as many bytes move"
      ],
      "answer": 3,
      "explain": "At 0.125–0.25 FLOP/byte, ReLU sits more than 1,000× below the ridge, so runtime follows bytes moved. Faster arithmetic is irrelevant, and tensor cores do matmuls anyway."
    },
    {
      "id": 9,
      "section": "Roofline",
      "q": "With perfect on-chip reuse, a square fp16 matmul has intensity \\(n/3\\) FLOP/byte. An A100 has a ridge near 156. From about what \\(n\\) is the matmul compute-bound?",
      "options": [
        "52",
        "470",
        "156",
        "940"
      ],
      "answer": 1,
      "explain": "Solve \\(n/3 \\ge 156\\), giving \\(n \\approx 468\\). Dividing by 3 instead of multiplying gives 52. The same calculation on an H100 gives about 890."
    },
    {
      "id": 10,
      "section": "Tensor cores",
      "q": "NVIDIA lists 1,979 bf16 TFLOP/s for the H100, yet dense training kernels top out at half of that. Why?",
      "options": [
        "The figure assumes 2:4 structured sparsity",
        "The figure assumes fp8 rather than bf16 inputs",
        "The figure counts each multiply-add as 4 FLOPs",
        "The figure assumes operands already in registers"
      ],
      "answer": 0,
      "explain": "With 2:4 sparsity, two of every four weights are zero and are skipped, which doubles the nominal rate. The dense bf16 peak is about 990 TFLOP/s; 1,979 is also the dense fp8 peak, which is why the two get confused."
    },
    {
      "id": 11,
      "section": "Kernel tricks",
      "q": "PyTorch computes <code>sin(x)**2 + cos(x)**2</code> on the GPU. Count full-array HBM transfers, reads plus writes. How many are there in eager mode, and how many after fusion into one kernel?",
      "options": [
        "10 eager, 2 fused",
        "5 eager, 1 fused",
        "11 eager, 5 fused",
        "11 eager, 2 fused"
      ],
      "answer": 3,
      "explain": "Four unary kernels do one read and one write each, and the add does two reads and one write: \\(4\\times2+3=11\\). Fused, the kernel reads \\(x\\) once and writes the result once. Five and one are the kernel counts."
    },
    {
      "id": 12,
      "section": "Kernel tricks",
      "q": "Backprop through three stacked sigmoids takes 8 HBM transfers if activations are stored and 5 if they are recomputed. Why is the extra arithmetic worth it?",
      "options": [
        "The kernels are compute-bound, so fewer transfers free up ALUs",
        "The recomputed values are exact, so training needs fewer steps",
        "The kernels are memory-bound, so extra FLOPs cost little time",
        "The backward pass skips the Jacobians, so total FLOPs go down"
      ],
      "answer": 2,
      "explain": "For elementwise ops the ALUs mostly wait on HBM, so trading FLOPs for bytes is a good deal. Total FLOPs go up, not down."
    },
    {
      "id": 13,
      "section": "Tiling",
      "q": "A \\(4096\\times4096\\) matmul uses \\(128\\times128\\) tiles held in shared memory. How many times is each input element read from HBM?",
      "options": [
        "128",
        "4,096",
        "1",
        "32"
      ],
      "answer": 3,
      "explain": "Untiled, each element is read \\(N = 4096\\) times. A loaded tile is reused 128 times, which leaves \\(4096/128 = 32\\) HBM reads. A single read would need the whole operand to fit on-chip."
    },
    {
      "id": 14,
      "section": "Tiling",
      "q": "A matmul kernel runs at most one tile per SM at a time on a 108-SM A100. Growing the matrix slightly raises the tile count from 108 to 109. What happens to its runtime?",
      "options": [
        "It about doubles, since a second wave runs one tile",
        "It rises about 1%, since SMs share the one extra tile",
        "It rises about 50%, since half the SMs idle on average",
        "It stays the same, since one SM runs two tiles at once"
      ],
      "answer": 0,
      "explain": "Tiles are scheduled in waves of up to 108. The 109th tile needs its own wave of similar length while 107 SMs sit idle."
    },
    {
      "id": 15,
      "section": "FlashAttention",
      "q": "Sequence length \\(N\\) doubles while head dimension \\(d\\) and SRAM size \\(M\\) stay fixed. How do FlashAttention's costs scale?",
      "options": [
        "Extra memory doubles; HBM accesses double",
        "Extra memory doubles; HBM accesses quadruple",
        "Extra memory quadruples; HBM accesses double",
        "Extra memory quadruples; HBM accesses quadruple"
      ],
      "answer": 1,
      "explain": "Extra memory is \\(O(N)\\) because \\(S\\) and \\(P\\) are never stored, but HBM accesses are \\(\\Theta(N^2d^2/M)\\). FlashAttention shrinks the constant on the traffic, not its quadratic growth."
    },
    {
      "id": 16,
      "section": "FlashAttention",
      "q": "An online softmax has running max \\(m=2\\) and running sum \\(\\ell=1.5\\), stored relative to \\(m\\). The next tile holds a single score, 3. What is the new \\(\\ell\\)?",
      "options": [
        "\\(1.5+1\\)",
        "\\(1.5e+1\\)",
        "\\(1.5e^{-1}+1\\)",
        "\\(1.5e^{-1}+e^{3}\\)"
      ],
      "answer": 2,
      "explain": "The max becomes 3, so the old sum is rescaled by \\(e^{2-3}\\) and the new score adds \\(e^{3-3}=1\\). Adding \\(e^3\\) would mix a raw exponential into a sum stored relative to the max."
    }
  ]
});
