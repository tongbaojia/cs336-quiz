/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 6,
  "estMinutes": 22,
  "topics": [
    "Triton",
    "kernel fusion",
    "tiling",
    "occupancy",
    "FlashAttention"
  ],
  "overview": "A kernel can be correct and still ten times slower than it should be. The programming model (threads, blocks, grids) makes it correct, and the hardware (warps, registers, memory banks, HBM) decides how fast it is. This lecture covers the hardware effects that matter, shows how to <strong>benchmark and profile</strong> a kernel, and then writes four in <strong>Triton</strong>: GeLU, softmax, a row sum, and a matmul with a fused ReLU. Two ideas do most of the work: <strong>fusion</strong> and <strong>tiling</strong>. Together with online softmax they give FlashAttention.",
  "sections": [
    {
      "id": "why-kernels",
      "title": "The programming model and the hardware",
      "blocks": [
        {
          "p": "PyTorch, Triton and CUDA describe <em>what</em> to compute. That is the programming model, and knowing it is enough to write a correct kernel. How fast the kernel runs depends on the hardware underneath, and small choices that the programming model hides can cost a factor of ten. This lecture goes back and forth between the two: hardware effects, measuring them, and then kernels written in Triton."
        },
        {
          "h": "What the hardware offers"
        },
        {
          "table": {
            "head": [
              "",
              "A100",
              "H100",
              "B200"
            ],
            "rows": [
              [
                "Streaming multiprocessors (SMs)",
                "108",
                "132",
                "148"
              ],
              [
                "Registers per SM",
                "256 KB, ~116 TB/s",
                "256 KB, ~401 TB/s",
                "256 KB, ~447 TB/s"
              ],
              [
                "L1 + shared memory per SM",
                "192 KB, ~19 TB/s",
                "256 KB, ~33 TB/s",
                "256 KB, ~40 TB/s"
              ],
              [
                "L2 cache",
                "40 MB, ~5–8 TB/s",
                "50 MB, ~12 TB/s",
                "96–126 MB, ~17 TB/s"
              ],
              [
                "HBM",
                "80 GB, 2 TB/s",
                "80 GB, 3.35 TB/s",
                "192 GB, 8 TB/s"
              ]
            ]
          }
        },
        {
          "p": "Sizes and bandwidths are the lecture's. NVIDIA's own specs list less usable HBM: 180 GB per GPU in a DGX B200 and 186 GB in a GB200 rack. Bandwidths are for the whole chip, and those of the on-chip levels are rough estimates. Read the B200 column from the bottom up: each step toward the arithmetic units is faster and smaller. All 148 shared memories together hold about 38 MB, against 192 GB of HBM. The B200 also has a small tensor memory (TMEM) that feeds its tensor cores. Triton doesn't show it to you."
        },
        {
          "h": "What the programmer sees"
        },
        {
          "list": [
            "A <strong>thread</strong> runs the code on a small part of the data and keeps its values in registers.",
            "A <strong>thread block</strong> is a group of threads that can use the same shared memory. Shared memory belongs to one SM, so a block is always scheduled on one SM.",
            "A <strong>grid</strong> is all the blocks of one launch. Blocks exchange data only through HBM."
          ]
        },
        {
          "p": "For an elementwise function such as GeLU, threads would be enough: each one computes \\(f(x_i)\\) and is done. Softmax and matmul need threads to combine their values. Doing that through HBM would be far too slow, so they do it in shared memory, and that is why blocks exist."
        },
        {
          "h": "Why bytes matter more than FLOPs"
        },
        {
          "p": "<strong>Arithmetic intensity</strong> is FLOPs per byte moved to or from HBM. A B200 can do about 75 TFLOP/s in fp32 and move 8 TB/s, so a kernel needs about 9.4 FLOPs per byte to keep the arithmetic units busy. GeLU does about 9 operations per element (counting tanh as one) and moves 8 bytes, 4 in and 4 out. That is 1.1 FLOPs per byte: even a perfect GeLU kernel uses about 12% of the chip's arithmetic. It is <strong>memory-bound</strong>."
        },
        {
          "p": "Large matmuls are the exception. They do \\(O(N^3)\\) work on \\(O(N^2)\\) data, so one loaded value can be used many times. Nearly everything else in a Transformer is memory-bound, and it adds up:"
        },
        {
          "chart": "bertprofile"
        },
        {
          "callout": "For memory-bound work, the way to go faster is to move fewer bytes. Both main techniques in this lecture do that: <strong>fusion</strong> keeps intermediate results on the chip, and <strong>tiling</strong> reuses what has been loaded.",
          "kind": "key"
        }
      ]
    },
    {
      "id": "hardware-effects",
      "title": "Four hardware effects behind slow kernels",
      "blocks": [
        {
          "p": "None of the following changes a kernel's result. All of it changes the runtime."
        },
        {
          "h": "Warps and occupancy"
        },
        {
          "p": "Threads run in groups of 32 called <strong>warps</strong>, in lockstep: one instruction for all 32. If a branch sends 9 threads one way and 23 the other, the warp runs both paths one after the other, with the idle lanes switched off. This is <strong>control divergence</strong>. In exchange, an SM can keep up to 64 warps resident and switch between them at no cost, so while one warp waits for HBM, another one works."
        },
        {
          "p": "<strong>Occupancy</strong> is the share of those 64 slots that are filled. Registers are often what limits it, because every resident thread holds its registers the whole time. The lecture's example, with blocks of 128 threads that use 160 registers each:"
        },
        {
          "math": "128 \\times 160 = 20{,}480 \\text{ registers per block}, \\qquad \\left\\lfloor \\frac{65{,}536}{20{,}480} \\right\\rfloor = 3 \\text{ blocks} = 12 \\text{ warps}, \\qquad \\frac{12}{64} = 18.75\\%"
        },
        {
          "p": "An SM's 65,536 registers of 4 bytes are the 256 KB in the table. Filling all 64 slots (2,048 threads) leaves 32 registers per thread, while the hardware allows up to 255."
        },
        {
          "callout": "Low occupancy is a symptom to check, and it isn't always a problem. With <strong>thread coarsening</strong>, each thread handles several elements. It needs more registers, so fewer warps fit, but each warp does more work per instruction. Occupancy is worth raising only when the SM really runs out of ready warps.",
          "kind": "pitfall"
        },
        {
          "h": "Bank conflicts in shared memory"
        },
        {
          "p": "Shared memory is divided into 32 <strong>banks</strong>, each 4 bytes wide. In one cycle a bank serves one address (several threads may read the same address). If a warp's 32 threads want 32 different banks, one cycle is enough. If they all want different addresses in the same bank, it takes 32. Matmul can't avoid the bad case by choosing one layout, because it reads one matrix by rows and the other by columns. The fix is <strong>swizzling</strong>: store the values in a permuted order, such as row XOR column."
        },
        {
          "anim": "bankconflict"
        },
        {
          "h": "Coalescing in HBM"
        },
        {
          "p": "HBM is read in cache lines of 128 bytes, and the requests of a warp are combined when they fall into the same line. If 32 threads read 32 neighboring fp32 values, that is \\(32 \\times 4 = 128\\) bytes and one transaction. If the values are 128 bytes apart, as in a column of a wide row-major matrix, the warp needs 32 lines: 4,096 bytes moved for 128 bytes used."
        },
        {
          "callout": "The two effects look alike but want opposite things. Bank conflicts happen in on-chip shared memory, and the fix is to <em>spread</em> a warp's accesses. Coalescing concerns HBM, and the fix is to keep them <em>together</em>.",
          "kind": "note"
        },
        {
          "h": "Waves of blocks"
        },
        {
          "p": "Blocks are assigned to SMs in waves. If each of a B200's 148 SMs takes one block at a time and you launch 160 equal blocks, the first wave has 148 and the second has 12, while 136 SMs do nothing. The work of 1.08 waves takes the time of 2. The best block count is a multiple of the number of SMs. (The lecture's slide says it should \"divide\" that number, but it is the other way round.) With many small blocks, one uneven last wave hardly matters: 1,024 blocks are 6.9 waves of work done in 7."
        }
      ]
    },
    {
      "id": "benchmark-profile",
      "title": "Benchmark, then profile",
      "blocks": [
        {
          "p": "Since so much of this is hidden, the recipe is to measure, change something, and measure again. <strong>Benchmarking</strong> gives the end-to-end time, which is good for comparing versions and seeing how time scales. <strong>Profiling</strong> shows which kernels ran and how long each one took."
        },
        {
          "h": "A benchmark that measures the right thing"
        },
        {
          "code": "def benchmark(run, num_warmups=1, num_trials=3):\n    for _ in range(num_warmups):\n        run()                                  # compilation and caches: not what we want to time\n    torch.cuda.synchronize()                   # wait until the GPU has finished\n    times = []\n    for _ in range(num_trials):\n        start = torch.cuda.Event(enable_timing=True)\n        end = torch.cuda.Event(enable_timing=True)\n        start.record()                         # put a timestamp into the GPU's queue\n        run()\n        end.record()\n        torch.cuda.synchronize()               # the timestamps exist only once the GPU is done\n        times.append(start.elapsed_time(end))  # milliseconds\n    return sum(times) / len(times)",
          "lang": "python"
        },
        {
          "callout": "Kernel launches are <strong>asynchronous</strong>: the CPU puts work into a queue and moves on. Read a CPU clock without <code>torch.cuda.synchronize()</code> and you have timed the queueing. <strong>CUDA Events</strong> are recorded by the GPU itself, in order with the kernels, so they leave out most of the time the CPU spends in Python.",
          "kind": "pitfall"
        },
        {
          "p": "The lecture multiplies two square fp32 matrices on a B200-class GPU (the kernel names in its trace say Blackwell):"
        },
        {
          "table": {
            "head": [
              "Side",
              "256",
              "512",
              "1024",
              "2048",
              "4096",
              "8192"
            ],
            "rows": [
              [
                "Time",
                "0.62 ms",
                "0.59 ms",
                "0.59 ms",
                "0.70 ms",
                "2.56 ms",
                "17.6 ms"
              ]
            ]
          }
        },
        {
          "p": "From 256 to 1024 the work grows 64-fold and the time doesn't move. Only from 4096 to 8192 does it approach the expected \\(2^3 = 8\\): it grows 6.9-fold. At 8192 the rate is \\(2 \\cdot 8192^3 / 17.6\\,\\text{ms} \\approx 62\\) TFLOP/s. At 256 you are timing a fixed cost."
        },
        {
          "h": "What the profiler adds"
        },
        {
          "p": "<code>torch.profiler</code> lists the kernels that ran. For the 2048 matmul it shows one kernel of 0.33 ms, against 0.70 ms in the benchmark. For a 128 matmul the kernel takes 0.0045 ms, less than 1% of what the benchmark measures at small sizes. The rest is the fixed cost of getting a kernel launched. The kernel names are informative too:"
        },
        {
          "code": "cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_64x64x16_1x1x1_3_nnn_align1_…",
          "lang": "text"
        },
        {
          "list": [
            "<code>cutlass</code>: NVIDIA's library of matmul building blocks, <code>sm100</code>: the Blackwell architecture (B200).",
            "<code>simt</code>: ordinary fp32 units. CUTLASS calls kernels for the tensor cores <code>tensorop</code>.",
            "<code>64x64x16</code>: the tile shape, explained below. The 128 matmul gets a different kernel with 32×32×16 tiles, so the library chooses by shape."
          ]
        },
        {
          "p": "In Assignment 2 you use NVIDIA's Nsight Systems, which puts the same information on a timeline together with the CPU."
        }
      ]
    },
    {
      "id": "options",
      "title": "GeLU three ways: what fusion buys",
      "blocks": [
        {
          "code": "def naive_gelu(x):\n    return 0.5 * x * (1 + torch.tanh(0.79788456 * (x + 0.044715 * x * x * x)))\n\ndef builtin_gelu(x):\n    return torch.nn.functional.gelu(x, approximate=\"tanh\")\n\ncompiled_gelu = torch.compile(naive_gelu)",
          "lang": "python"
        },
        {
          "p": "All three compute the same function. In eager mode, every operator in <code>naive_gelu</code> is its own kernel: six multiplications, two additions and one tanh. Each one reads its inputs from HBM and writes its result back, only for the next kernel to load it again. The other two run a single <strong>fused</strong> kernel: read \\(x\\) once, keep everything in registers, write \\(y\\) once."
        },
        {
          "table": {
            "head": [
              "16384×16384, fp32",
              "Kernels",
              "Time in kernels",
              "Benchmark"
            ],
            "rows": [
              [
                "Naive",
                "9",
                "3.39 ms",
                "3.76 ms"
              ],
              [
                "torch.compile",
                "1",
                "0.34 ms",
                "0.94 ms"
              ],
              [
                "Built-in",
                "1",
                "0.31 ms",
                "0.67 ms"
              ]
            ]
          }
        },
        {
          "p": "The benchmark says fusion is 4 to 5.6 times faster, and the profiler says 10 to 11 times. They differ by 0.4 to 0.6 ms in every row, a cost around the kernels that fusion doesn't remove."
        },
        {
          "h": "Count the bytes"
        },
        {
          "p": "One such tensor has 268 million elements, or 1.07 GB. Of the nine kernels, five read one tensor and write one (scalar multiplications, <code>1 +</code>, tanh), and four read two and write one:"
        },
        {
          "math": "5 \\times 2 + 4 \\times 3 = 22 \\text{ tensors} = 23.6 \\text{ GB} \\quad\\longrightarrow\\quad 2 \\text{ tensors} = 2.15 \\text{ GB}"
        },
        {
          "p": "That is 11 times less traffic, and the kernels are 11 times faster. The number of FLOPs didn't change. At 8 TB/s, moving 2.15 GB takes 0.27 ms, so the built-in kernel at 0.31 ms is already close to the limit."
        },
        {
          "chart": "kerneltimes"
        },
        {
          "h": "Which tool to reach for"
        },
        {
          "p": "You don't have to write every kernel by hand. There are four levels, and each one down gives more control for more work. Start at the top and go down only when the profiler shows a kernel worth the effort:"
        },
        {
          "table": {
            "head": [
              "Tool",
              "What it gives you",
              "What it can't do"
            ],
            "rows": [
              [
                "<strong>1. A built-in op</strong><br><code>F.gelu</code>, scaled dot-product attention",
                "A fused, hand-tuned kernel for one line of code",
                "Only the combinations someone has already written"
              ],
              [
                "<strong>2. <code>torch.compile</code></strong>",
                "Your own chains of elementwise ops and reductions, fused automatically. For GeLU its kernel came within 10% of the built-in",
                "Invent a new algorithm. It won't turn softmax into online softmax"
              ],
              [
                "<strong>3. Triton</strong>",
                "New tiled and fused algorithms in Python. You write what one block does, and the compiler handles its threads",
                "Control what single warps do, or overlap loading with computing by hand"
              ],
              [
                "<strong>4. CUDA</strong><br>often with NVIDIA's CUTLASS templates",
                "Full control over warps, shared memory and new hardware features",
                "Come cheap. It is the most code, and it is tuned again for each GPU generation"
              ]
            ]
          }
        },
        {
          "p": "FlashAttention shows when the last level pays. Version 2 reached only 35% of an H100's peak. Version 3 was rewritten in CUDA so that some warps load the next tile while others multiply the current one, and it reaches up to 75%. Attention runs in every layer of a Transformer, so that was worth the work. For most kernels it isn't."
        }
      ]
    },
    {
      "id": "triton-model",
      "title": "Writing Triton: GeLU and softmax",
      "blocks": [
        {
          "p": "In <strong>CUDA</strong> you write what one thread does. You control everything, and you manage shared memory and synchronization yourself. In <strong>Triton</strong>, a Python-based language from OpenAI, you write what one <em>block</em> does: load a tile, compute on it, store the result."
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
                "Splitting a block's work over threads",
                "you",
                "compiler"
              ],
              [
                "Coalescing HBM accesses",
                "you",
                "compiler"
              ],
              [
                "Placing data in shared memory",
                "you",
                "compiler"
              ],
              [
                "Choosing the grid and the tile sizes",
                "you",
                "you"
              ]
            ]
          }
        },
        {
          "h": "GeLU"
        },
        {
          "code": "BLOCK_SIZE = 1024\nnum_blocks = triton.cdiv(num_elements, BLOCK_SIZE)        # division, rounded up\ntriton_gelu_kernel[(num_blocks,)](x, y, num_elements, BLOCK_SIZE=BLOCK_SIZE)\n\n@triton.jit\ndef triton_gelu_kernel(x_ptr, y_ptr, num_elements, BLOCK_SIZE: tl.constexpr):\n    pid = tl.program_id(axis=0)                           # which block am I?\n    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE) # my 1,024 indices, as a vector\n    mask = offsets < num_elements                         # don't run past the end\n\n    x = tl.load(x_ptr + offsets, mask=mask)               # the only read from HBM\n    a = 0.79788456 * (x + 0.044715 * x * x * x)\n    exp = tl.exp(2 * a)\n    tanh = (exp - 1) / (exp + 1)                          # Triton has no tl.tanh\n    y = 0.5 * x * (1 + tanh)\n    tl.store(y_ptr + offsets, y, mask=mask)               # the only write",
          "lang": "python"
        },
        {
          "p": "Nearly every Triton kernel has this shape. <code>program_id</code> says which part of the problem belongs to the block, <code>offsets</code> are its indices, and <code>mask</code> switches off positions past the end. A tensor of 8,192 elements, as in the lecture, needs exactly 8 blocks. With 8,200 elements there would be a ninth block with 1,016 of its 1,024 positions masked."
        },
        {
          "h": "What the compiler makes of it"
        },
        {
          "p": "Triton compiles to <strong>PTX</strong>, NVIDIA's assembly-like language. The PTX of this kernel is worth a look:"
        },
        {
          "list": [
            "<code>.reqntid 128</code>: a block has 128 threads. <code>BLOCK_SIZE</code> counts elements, and the compiler decides on the threads.",
            "Two instructions <code>ld.global.v4.b32</code>: each thread loads two vectors of four floats, \\(128 \\times 8 = 1{,}024\\). This is thread coarsening.",
            "<code>%ctaid.x</code> and <code>%tid.x</code> are the block and thread index. The loads and stores carry a predicate, which is the mask.",
            "Shared memory doesn't appear at all. Elements are independent, so registers are enough."
          ]
        },
        {
          "h": "Softmax: combining values within a block"
        },
        {
          "p": "Softmax normalizes each row, so the values in a row depend on each other. In eager PyTorch it takes five kernels. For \\(M\\) rows and \\(N\\) columns:"
        },
        {
          "table": {
            "head": [
              "Kernel",
              "Reads",
              "Writes"
            ],
            "rows": [
              [
                "row max",
                "\\(MN\\)",
                "\\(M\\)"
              ],
              [
                "subtract the max",
                "\\(MN + M\\)",
                "\\(MN\\)"
              ],
              [
                "exp",
                "\\(MN\\)",
                "\\(MN\\)"
              ],
              [
                "row sum",
                "\\(MN\\)",
                "\\(M\\)"
              ],
              [
                "divide",
                "\\(MN + M\\)",
                "\\(MN\\)"
              ],
              [
                "<strong>Total</strong>",
                "\\(5MN + 2M\\)",
                "\\(3MN + 2M\\)"
              ],
              [
                "<strong>One fused kernel</strong>",
                "\\(MN\\)",
                "\\(MN\\)"
              ]
            ]
          }
        },
        {
          "p": "The fused version gives each row its own block, with <code>BLOCK_SIZE</code> rounded up to a power of two so that the whole row fits. (The lecture's code counts \\(5MN + M\\) reads; it leaves out the denominators read in the last step.)"
        },
        {
          "code": "row = tl.program_id(0)                                   # one block per row: grid (M,)\ncols = tl.arange(0, BLOCK_SIZE)\nx_ptrs = x_ptr + row * x_row_stride + cols\nx = tl.load(x_ptrs, mask=cols < num_cols, other=float(\"-inf\"))\n\nx = x - tl.max(x, axis=0)                                # reductions across the block:\nnumerator = tl.exp(x)                                    # Triton arranges the communication\ny = numerator / tl.sum(numerator, axis=0)\n\ntl.store(y_ptr + row * y_row_stride + cols, y, mask=cols < num_cols)",
          "lang": "python"
        },
        {
          "callout": "Look at <code>other=float(\"-inf\")</code>. Padded positions take part in the max and the sum, so they need a value that changes neither, and \\(e^{-\\infty} = 0\\) does it. With zeros, a row of negative logits would get a wrong denominator. Traffic falls from about \\(8MN\\) to \\(2MN\\), or 4×.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "tiling",
      "title": "Tiling: from a row sum to a matmul",
      "blocks": [
        {
          "p": "One block per row works as long as the row fits. If a row has 4,096 columns and the block size is 1,024, the kernel has to walk over the row in <strong>tiles</strong>. A row sum is the simplest case:"
        },
        {
          "code": "acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)           # one accumulator per position in the tile\nfor start in range(0, N, BLOCK_SIZE):\n    cols = start + tl.arange(0, BLOCK_SIZE)\n    x = tl.load(x_ptr + row * N + cols, mask=cols < N, other=0.0)\n    acc += x                                             # no communication between threads\ntl.store(out_ptr + row, tl.sum(acc, axis=0))             # combine once, at the end",
          "lang": "python"
        },
        {
          "p": "Take the row [3, 1, 4, 1, 5, 9, 2, 6, 5, 3] and tiles of 4. The accumulator goes from [3, 1, 4, 1] to [8, 10, 6, 7] to [13, 13, 6, 7], where the last tile has only two real values and two zeros. The final sum is 39. Here the padding is 0, which is neutral for a sum, just as \\(-\\infty\\) was for softmax."
        },
        {
          "h": "Matmul: tiles that are used more than once"
        },
        {
          "p": "For \\(C = AB\\) with \\(A\\) of size \\(M \\times K\\) and \\(B\\) of size \\(K \\times N\\), compare three ways to read the inputs:"
        },
        {
          "list": [
            "<strong>No reuse.</strong> Read two values for each multiply-add: \\(2MKN\\) reads (the lecture writes \\(MKN\\), which leaves out the constant). Intensity is \\(O(1)\\), as bad as GeLU.",
            "<strong>Everything on the chip.</strong> Read each input once: \\(MK + KN\\) reads, the best possible. But \\(A\\) and \\(B\\) are usually too large for shared memory.",
            "<strong>Tiles.</strong> Each block computes one tile of \\(C\\). It walks along the matching rows of \\(A\\) and columns of \\(B\\) one tile pair at a time and adds the products to an accumulator that stays on the chip. Intensity is \\(O(\\text{tile size})\\)."
          ]
        },
        {
          "anim": "tilematmul"
        },
        {
          "p": "An elementwise activation after the matmul comes almost for free, because the finished tile is still on the chip. The lecture fuses a ReLU:"
        },
        {
          "code": "# grid = (cdiv(M, BLOCK_M), cdiv(N, BLOCK_N));  BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32\nrows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)\ncols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)\nks = tl.arange(0, BLOCK_K)\na_ptrs = a_ptr + rows[:, None] * stride_am + ks[None, :] * stride_ak   # BLOCK_M × BLOCK_K\nb_ptrs = b_ptr + ks[:, None] * stride_bk + cols[None, :] * stride_bn   # BLOCK_K × BLOCK_N\n\nacc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)\nfor k in range(0, K, BLOCK_K):\n    a = tl.load(a_ptrs, mask=(rows[:, None] < M) & (ks[None, :] + k < K), other=0.0)\n    b = tl.load(b_ptrs, mask=(ks[:, None] + k < K) & (cols[None, :] < N), other=0.0)\n    acc += tl.dot(a, b)\n    a_ptrs += BLOCK_K * stride_ak                                      # next tile of A\n    b_ptrs += BLOCK_K * stride_bk                                      # next tile of B\n\nacc = tl.maximum(acc, 0.0)                                             # the fused ReLU\nc_ptrs = c_ptr + rows[:, None] * stride_cm + cols[None, :] * stride_cn\ntl.store(c_ptrs, acc, mask=(rows[:, None] < M) & (cols[None, :] < N))",
          "lang": "python"
        },
        {
          "p": "The pointer arithmetic uses <strong>strides</strong>, because memory is one long line. A 2×4 row-major matrix has strides (4, 1): one row down is 4 positions, one column right is 1. Element (1, 2) is at \\(1 \\cdot 4 + 2 \\cdot 1 = 6\\)."
        },
        {
          "h": "The numbers for 1024×1024"
        },
        {
          "table": {
            "head": [
              "fp32, M = N = K = 1024",
              "Values read",
              "Bytes"
            ],
            "rows": [
              [
                "No reuse",
                "2.1 billion",
                "8.6 GB"
              ],
              [
                "Tiles of 64×64",
                "34 million",
                "134 MB"
              ],
              [
                "Each input once",
                "2.1 million",
                "8.4 MB"
              ]
            ]
          }
        },
        {
          "math": "\\text{reads} = MKN\\left(\\frac{1}{\\texttt{BLOCK\\_N}} + \\frac{1}{\\texttt{BLOCK\\_M}}\\right) = 2^{30} \\cdot \\frac{2}{64} \\approx 34 \\text{ million}"
        },
        {
          "p": "Tiles of 64 read 64 times less than no reuse. <code>BLOCK_K</code> isn't in the formula: it only sets how much of the inputs is on the chip at once. Here that is 8 KB for each input tile plus 16 KB for the accumulator, 32 KB in total. The accumulator is why tiles can't grow forever: at 256×256 it alone would take 256 KB. The grid has \\(16 \\times 16 = 256\\) blocks."
        },
        {
          "callout": "Fusion and tiling answer the same question: how can a value that is already on the chip save a trip to HBM? Fusion passes it on to the next operation. Tiling uses it again in the same one.",
          "kind": "key"
        }
      ]
    },
    {
      "id": "flashattention",
      "title": "FlashAttention: the same tools applied to attention",
      "blocks": [
        {
          "p": "Attention is a matmul, a softmax and another matmul, so a fused kernel should pay off. Lecture 5 explains the algorithm, and Assignment 2 asks you to write it in Triton. This section connects it to the kernels above."
        },
        {
          "p": "The obstacle is the softmax. It needs the max and the sum of a whole row of \\(S = QK^\\top/\\sqrt{d}\\), and a row has as many entries as there are keys. The naive way stores the \\(N \\times N\\) matrices \\(S\\) and \\(P = \\mathrm{softmax}(S)\\) in HBM. With \\(N = 16{,}384\\), one of them takes 1.07 GB in fp32, per head and per sequence."
        },
        {
          "p": "<strong>Online softmax</strong> removes the obstacle. It is the row sum again: loop over tiles of the row and keep an accumulator. Three values per query are enough: the largest score so far \\(m\\), the sum of exponentials \\(\\ell\\), and the weighted sum of values \\(O\\). For each new tile \\(S_j\\) with values \\(V_j\\):"
        },
        {
          "math": "m' = \\max(m, \\max S_j), \\qquad \\ell' = e^{m - m'}\\,\\ell + \\textstyle\\sum e^{S_j - m'}, \\qquad O' = e^{m - m'}\\,O + e^{S_j - m'}\\,V_j"
        },
        {
          "p": "The factor \\(e^{m - m'}\\) corrects everything added so far whenever the maximum rises. At the end, \\(O / \\ell\\) is the exact attention output."
        },
        {
          "anim": "flashstream"
        },
        {
          "p": "Subtracting the maximum is also what keeps the numbers in range. In fp16 the largest value is 65,504, so \\(e^x\\) overflows above \\(x \\approx 11.1\\). After the subtraction, no exponential is larger than 1."
        },
        {
          "h": "In Triton terms"
        },
        {
          "list": [
            "<strong>Grid:</strong> one block per tile of queries (and per batch element and head).",
            "<strong>Loop:</strong> over tiles of \\(K\\) and \\(V\\), with <code>tl.dot</code> for the scores and again for the weighted sum.",
            "<strong>Accumulators:</strong> \\(m\\), \\(\\ell\\) and \\(O\\). Padding is \\(-\\infty\\), as in softmax. One division and one store at the end.",
            "<strong>Extra memory:</strong> \\(O(N)\\) in place of \\(O(N^2)\\). The work is still quadratic."
          ]
        },
        {
          "p": "Training needs a backward pass, which would normally read \\(P\\) back from HBM. FlashAttention computes its tiles again from \\(Q\\), \\(K\\) and \\(V\\) instead. That costs extra FLOPs, but FLOPs on the chip are cheaper than the bytes they save:"
        },
        {
          "chart": "flashcost"
        }
      ]
    }
  ],
  "takeaways": [
    "The programming model gives you correctness. Performance depends on hardware details it hides: warps, registers, banks, cache lines and waves of blocks.",
    "Occupancy is limited by registers: 128 threads × 160 registers fills an SM with 12 of 64 warps. Low occupancy is fine if each thread does more work.",
    "Bank conflicts are an SRAM problem, solved by spreading accesses out (swizzling). Coalescing is an HBM matter, solved by keeping accesses together.",
    "Benchmark with a warmup, CUDA Events and <code>torch.cuda.synchronize()</code>, then profile to see which kernels ran. At small sizes you mostly time a fixed cost.",
    "Fusion does the same FLOPs with less traffic. Naive GeLU moves 22 tensors in 9 kernels, the fused kernel moves 2, and the kernel time falls 11×.",
    "Use a built-in or <code>torch.compile</code> first. Write Triton when you need a new tiled algorithm, and CUDA only for a kernel so important that control over single warps is worth the work.",
    "Tiling reuses loaded data. A matmul with 64×64 output tiles reads HBM 64 times less than one with no reuse, limited by the on-chip memory for the accumulator.",
    "FlashAttention is a tiled, fused kernel with online softmax. It never stores the \\(N \\times N\\) scores and gives the exact result."
  ],
  "references": [
    {
      "label": "CS336 Lecture 6 source: Kernels, Triton (Spring 2026)",
      "url": "https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_06.py"
    },
    {
      "label": "CS336 Lecture 6 video (Spring 2026)",
      "url": "https://www.youtube.com/watch?v=xnDHaNUvHBg"
    },
    {
      "label": "CS336 Assignment 2: Systems and Parallelism",
      "url": "https://github.com/stanford-cs336/assignment2-systems"
    },
    {
      "label": "Tillet et al. 2019, Triton: an IR and compiler for tiled neural-net kernels",
      "url": "https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf"
    },
    {
      "label": "Triton tutorials: fused softmax, matrix multiplication",
      "url": "https://triton-lang.org/main/getting-started/tutorials/index.html"
    },
    {
      "label": "Dao et al. 2022, FlashAttention: fast and memory-efficient exact attention",
      "url": "https://arxiv.org/abs/2205.14135"
    },
    {
      "label": "Dao 2023, FlashAttention-2: better parallelism and work partitioning",
      "url": "https://arxiv.org/abs/2307.08691"
    },
    {
      "label": "Shah et al. 2024, FlashAttention-3: fast attention with asynchrony and low precision",
      "url": "https://arxiv.org/abs/2407.08608"
    },
    {
      "label": "Milakov & Gimelshein 2018, Online normalizer calculation for softmax",
      "url": "https://arxiv.org/abs/1805.02867"
    },
    {
      "label": "Horace He, Making Deep Learning Go Brrrr From First Principles",
      "url": "https://horace.io/brrr_intro.html"
    },
    {
      "label": "Ivanov et al. 2020, Data Movement Is All You Need (BERT op breakdown)",
      "url": "https://arxiv.org/abs/2007.00072"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Programming model",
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
      "section": "Programming model",
      "q": "Why does the hardware always run all threads of one block on the same SM?",
      "options": [
        "They work through one shared memory, which belongs to a single SM",
        "They execute one instruction in lockstep, which needs a single SM",
        "They read one cache line of HBM, which goes to a single SM",
        "They form one warp, which is the largest unit an SM can hold"
      ],
      "answer": 0,
      "explain": "A block is defined as threads that can use the same shared memory. Lockstep applies to the 32 threads of a warp, and a block usually has several warps."
    },
    {
      "id": 3,
      "section": "Hardware effects",
      "q": "A kernel uses blocks of 256 threads and 64 registers per thread. An SM has 65,536 registers and room for 64 warps of 32 threads. What is the occupancy?",
      "options": [
        "25%",
        "50%",
        "75%",
        "100%"
      ],
      "answer": 1,
      "explain": "One block needs \\(256 \\times 64 = 16{,}384\\) registers, so 4 blocks fit. Each has 8 warps, which gives 32 of 64."
    },
    {
      "id": 4,
      "section": "Hardware effects",
      "q": "How does swizzling speed up a kernel that reads both rows and columns of a tile in shared memory?",
      "options": [
        "It places a column in one bank, so its reads merge into one request",
        "It widens each bank, so more threads can read from it in one cycle",
        "It spreads a column over the banks, so its reads don't have to queue",
        "It copies the tile twice, so rows and columns have their own banks"
      ],
      "answer": 2,
      "explain": "A bank serves one address per cycle. Storing element (r, c) in bank r XOR c puts a column's values in different banks and keeps a row's values in different banks too."
    },
    {
      "id": 5,
      "section": "Hardware effects",
      "q": "The 32 threads of a warp each load one fp32 value from HBM, and the values are 128 bytes apart. With 128-byte cache lines, how much data is moved for the 128 bytes the warp uses?",
      "options": [
        "128 bytes",
        "512 bytes",
        "1,024 bytes",
        "4,096 bytes"
      ],
      "answer": 3,
      "explain": "Every value is in a different line, so nothing coalesces: \\(32 \\times 128 = 4{,}096\\) bytes. If the values were neighbors, one 128-byte line would do."
    },
    {
      "id": 6,
      "section": "Hardware effects",
      "q": "On a B200 with 148 SMs, each SM runs one block at a time and all blocks take equally long. Which launch takes as long as one with 300 blocks?",
      "options": [
        "148 blocks",
        "296 blocks",
        "440 blocks",
        "450 blocks"
      ],
      "answer": 2,
      "explain": "Time goes by waves: \\(\\lceil 300/148 \\rceil = 3\\) and \\(\\lceil 440/148 \\rceil = 3\\). 296 blocks fill exactly 2 waves, and 450 need a fourth."
    },
    {
      "id": 7,
      "section": "Benchmarking",
      "q": "You time a GPU matmul with <code>time.time()</code> and no <code>torch.cuda.synchronize()</code>. Inputs of side 4096 and 8192 both take about 20 µs. What did you measure?",
      "options": [
        "The time for the CPU to put the kernel into the queue",
        "The time for the GPU to load the first tiles of data",
        "The time for the GPU to reach its peak clock speed",
        "The time for the CPU to compile the kernel's code"
      ],
      "answer": 0,
      "explain": "Launches return before the work is done. The real matmuls take milliseconds and differ by almost 8×, so a time that ignores the size is launch overhead."
    },
    {
      "id": 8,
      "section": "Benchmarking",
      "q": "Correctly timed, a matmul of side 256 and one of side 1024 both take about 0.6 ms, though the second does 64 times the work. What is the best explanation?",
      "options": [
        "The larger one gets 64 times as many SMs",
        "A fixed cost around the kernel dominates both",
        "Both of them are limited by HBM bandwidth",
        "The smaller one runs without a warmup step"
      ],
      "answer": 1,
      "explain": "The profiler shows kernels that take microseconds at this size, so launch and dispatch overhead dominates until roughly side 2048. If HBM bandwidth were the limit, the 1024 matmul would still take much longer because it moves 16× as many bytes."
    },
    {
      "id": 9,
      "section": "Fusion",
      "q": "Eager PyTorch runs <code>x * torch.sigmoid(b * x) + c</code> with scalars <code>b</code> and <code>c</code>. Counting reads and writes, how many full tensors cross HBM? (A fused kernel needs 2.)",
      "options": [
        "4",
        "6",
        "8",
        "9"
      ],
      "answer": 3,
      "explain": "Four kernels run. <code>b * x</code>, the sigmoid and <code>+ c</code> each read one tensor and write one, which makes 6. The product with <code>x</code> reads two and writes one, so the total is 9."
    },
    {
      "id": 10,
      "section": "Fusion",
      "q": "For GeLU, the profiler shows that fusion makes the kernels 11× faster, but the benchmark shows only 5.6×. Why do the two numbers differ?",
      "options": [
        "The benchmark includes a cost outside the kernels, which fusion keeps",
        "The benchmark includes the warmup run, which compiles the fused kernel",
        "The profiler leaves out the time to write the result, which fusion keeps",
        "The profiler leaves out the slowest trial, which hits the naive version"
      ],
      "answer": 0,
      "explain": "Both versions carry roughly 0.4 ms around the kernels: \\(3.76/0.67 = 5.6\\), while the kernels alone give \\(3.39/0.31 \\approx 11\\). The larger the tensor, the closer the two ratios get."
    },
    {
      "id": 11,
      "section": "Triton",
      "q": "A Triton kernel processes 5,000 elements with <code>BLOCK_SIZE = 1024</code> and a grid from <code>triton.cdiv</code>. How many blocks run, and how many positions of the last one are masked off?",
      "options": [
        "5 blocks, 904 masked",
        "4 blocks, 904 masked",
        "5 blocks, 120 masked",
        "4 blocks, 120 masked"
      ],
      "answer": 2,
      "explain": "\\(\\lceil 5000/1024\\rceil = 5\\) blocks cover 5,120 positions, so 120 fall past the end. The last block has 904 real elements, which is the number <em>not</em> masked."
    },
    {
      "id": 12,
      "section": "Triton",
      "q": "A Triton kernel uses <code>BLOCK_SIZE = 1024</code>, but its PTX says that a block has 128 threads. What does that mean?",
      "options": [
        "Each block covers only 128 of its elements",
        "Each thread handles 8 elements of the block",
        "Each group of 8 blocks shares 1,024 elements",
        "Each thread waits for 7 others at every load"
      ],
      "answer": 1,
      "explain": "<code>BLOCK_SIZE</code> counts elements. The compiler coarsens the threads: here each one issues two vector loads of 4 floats, and \\(128 \\times 8 = 1{,}024\\)."
    },
    {
      "id": 13,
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
      "id": 14,
      "section": "Tiling",
      "q": "A tiled matmul uses <code>BLOCK_M = BLOCK_N = 64</code>. You change both to 128 and leave <code>BLOCK_K</code> alone. What happens to the HBM reads and to the accumulator?",
      "options": [
        "Reads fall 4×, and the accumulator grows 4×",
        "Reads fall 4×, and the accumulator grows 2×",
        "Reads fall 2×, and the accumulator grows 4×",
        "Reads fall 2×, and the accumulator grows 2×"
      ],
      "answer": 2,
      "explain": "Reads are \\(MKN(1/\\texttt{BLOCK\\_N} + 1/\\texttt{BLOCK\\_M})\\), so they halve. The accumulator holds \\(\\texttt{BLOCK\\_M} \\times \\texttt{BLOCK\\_N}\\) values and quadruples, which is what limits the tile size."
    },
    {
      "id": 15,
      "section": "Tiling",
      "q": "What does a matmul kernel save by applying ReLU before it stores each tile, compared with a separate ReLU kernel?",
      "options": [
        "One write of A and one of B",
        "One read and one write of C",
        "One read of A and one of B",
        "One extra accumulator for C"
      ],
      "answer": 1,
      "explain": "The separate kernel would load \\(C\\) from HBM and store it again. In the fused version, the values are still on the chip and are written once, already activated."
    },
    {
      "id": 16,
      "section": "FlashAttention",
      "q": "While streaming over the keys, a query has running maximum \\(m = 3\\) and running sum \\(\\ell = 2\\). The next tile contains a single score of 5. What is the new \\(\\ell\\)?",
      "options": [
        "15.78",
        "3.00",
        "2.14",
        "1.27"
      ],
      "answer": 3,
      "explain": "The maximum rises to 5, so the old sum is multiplied by \\(e^{3-5} \\approx 0.135\\), and the new score adds \\(e^{0} = 1\\): \\(0.27 + 1 = 1.27\\). Without the correction you would get 3.00."
    }
  ]
});
