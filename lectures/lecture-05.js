/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 5,
  "estMinutes": 23,
  "topics": [
    "GPUs and TPUs",
    "memory hierarchy",
    "roofline",
    "low precision",
    "tiling",
    "FlashAttention"
  ],
  "overview": "The goal of this lecture is to make CUDA and GPUs less magic: to know why a GPU gets slow, and how a fast algorithm is put together. It covers the <strong>execution model</strong> (SMs, 32-thread warps, blocks), the <strong>memory hierarchy</strong>, and the matmul units of GPUs and <strong>TPUs</strong>. The <strong>roofline</strong> then says what limits a kernel, and six levers (divergence, low precision, fusion, recomputation, coalescing, tiling) say what to do about it. <strong>FlashAttention</strong> uses most of them at once.",
  "sections": [
    {
      "id": "why-gpus",
      "title": "Why GPUs run the show",
      "blocks": [
        {
          "p": "Compute buys predictable gains. In the scaling-law fit of Kaplan et al., test loss falls as \\(L = 2.57\\,C^{-0.048}\\), so ten times the compute multiplies the loss by \\(10^{-0.048} \\approx 0.9\\). The question is where the compute comes from. Single-thread speed used to rise with every chip generation because smaller transistors ran faster at the same power density (<em>Dennard scaling</em>). That ended in the 2000s, and growth since then has come from doing more work <strong>in parallel</strong>."
        },
        {
          "p": "Bill Dally's HotChips chart shows how well that went: more than 1,000× in single-chip inference throughput over about ten years, from the K20X at 3.94 TOPS to the H100 at 4,000 INT8 TOPS. Most of the gain came from design choices, and only about 2.5× from smaller transistors:"
        },
        {
          "table": {
            "head": [
              "Source of the gain",
              "Factor",
              "Example"
            ],
            "rows": [
              [
                "Number representation",
                "~16×",
                "FP32 → INT8"
              ],
              [
                "Complex instructions",
                "~12.5×",
                "one instruction multiplies small matrices"
              ],
              [
                "Process",
                "~2.5×",
                "28 nm → 5 nm"
              ],
              [
                "Sparsity",
                "~2×",
                "skip half of the weights"
              ]
            ]
          }
        },
        {
          "p": "The product is \\(16 \\times 12.5 \\times 2.5 \\times 2 = 1000\\). The first two rows come back in this lecture as low precision and tensor cores. The slides put it bluntly: <strong>there is no LLM scaling without GPU scaling</strong>."
        },
        {
          "h": "CPU vs. GPU: latency vs. throughput"
        },
        {
          "p": "A CPU spends its transistors on making a <em>few</em> threads finish fast: deep caches, branch prediction, out-of-order execution. A GPU started life as a graphics processor built to shade millions of independent screen pixels at once, so it spends its silicon on <em>many</em> small arithmetic units with little control logic each. A single GPU thread is slow, and thousands of them together are fast."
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
                "Optimizes",
                "latency: finish one thread soon",
                "throughput: total work per second"
              ],
              [
                "Cores",
                "few and large, much control logic",
                "thousands of small ALUs, plus tensor cores"
              ],
              [
                "Hides memory latency by",
                "caches and speculation",
                "switching to another group of threads"
              ],
              [
                "Best at",
                "serial code with many branches",
                "the same operation on a lot of data"
              ]
            ]
          }
        },
        {
          "callout": "The lecture in one sentence: <strong>compute, and matmul above all, has grown much faster than memory bandwidth</strong>, so making a GPU fast is mostly a matter of moving less data.",
          "kind": "key"
        }
      ]
    },
    {
      "id": "execution-model",
      "title": "Execution model: SMs, blocks, warps, threads",
      "blocks": [
        {
          "p": "A GPU is an array of <strong>streaming multiprocessors</strong> (SMs) that run independently: 108 on an A100, 132 on an H100 SXM, 148 on a B200. Each SM holds many <strong>streaming processors</strong> (SPs, NVIDIA's \"CUDA cores\") that execute threads in parallel, plus tensor cores, registers and its own fast memory. You scale the chip up by adding SMs. The software side has a matching hierarchy:"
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
                "Thread",
                "one streaming processor (CUDA core)",
                "its own registers"
              ],
              [
                "Warp: 32 consecutive threads",
                "issued as one instruction on an SM",
                "registers, exchanged by warp shuffles"
              ],
              [
                "Block: a group of warps",
                "runs on one SM from start to finish",
                "that SM's shared memory"
              ],
              [
                "Grid: all blocks",
                "spread over all SMs",
                "global memory (HBM)"
              ]
            ]
          }
        },
        {
          "p": "In the slide's example a block has 256 threads, which makes 8 warps, and the SM has 4 warp schedulers, so each scheduler looks after 2 of them. Threads in a block can share data and synchronize cheaply. Anything that crosses from one block to another goes through slow global memory."
        },
        {
          "h": "Switching warps hides latency"
        },
        {
          "p": "GPU threads are lightweight: they can be stopped and started again at almost no cost, because a resident warp keeps its registers on the chip. When one warp waits for data, its scheduler issues from another one in the next cycle. A CPU would try to avoid the wait with a cache; a GPU fills it with other work."
        },
        {
          "anim": "warpswitch"
        },
        {
          "p": "The price is register space. An H100 SM has 65,536 32-bit registers and room for 64 warps, or 2,048 threads. All 64 fit only if each thread uses at most 32 registers. At 256 registers per thread, 8 warps fit. <strong>Occupancy</strong> is the number of resident warps divided by that maximum."
        },
        {
          "callout": "High occupancy is not a goal in itself. Kernels that hold large tiles in registers and shared memory, such as matmul and FlashAttention, are often fastest at <em>low</em> occupancy, because a value that is reused on the chip never has to be waited for.",
          "kind": "pitfall"
        },
        {
          "h": "Lever 1: avoid control divergence"
        },
        {
          "p": "GPUs are programmed as <strong>SIMT</strong> (single instruction, multiple threads): you write code for one thread, and the 32 threads of a warp execute the same instruction on different data. An <code>if</code> that sends threads of one warp to different sides breaks this. The warp has to run <em>both</em> sides, one after the other, with the lanes that don't belong masked off."
        },
        {
          "code": "// 8 threads for illustration; a real warp has 32\nif (thread < 4) { A; B; }   // threads 0-3 work, 4-7 are masked\nelse            { X; Y; }   // threads 4-7 work, 0-3 are masked\nZ;                          // everyone again, if the warp has rejoined",
          "lang": "cpp"
        },
        {
          "p": "Every thread has 3 instructions to run. The warp issues 5 (A, B, X, Y, Z), so 24 of \\(5 \\times 8 = 40\\) lane slots do useful work: 60%. Since the Volta generation each thread has its own program counter, so the hardware may interleave the two sides and even run Z once for each half. In the slide's timeline that makes 6 issues and 50%. Branches that split <em>between</em> warps cost nothing extra, so sort or pad the data to make each warp agree, or replace small branches by masked arithmetic."
        }
      ]
    },
    {
      "id": "memory-hierarchy",
      "title": "The memory hierarchy: registers → SRAM → L2 → HBM",
      "blocks": [
        {
          "p": "The closer memory is to the SM, the faster, smaller and more expensive it is. Registers and shared memory (which doubles as L1 cache) sit <em>inside</em> each SM. The L2 cache is on the die and serves all SMs. Global memory is HBM: stacks of DRAM next to the die. For an H100:"
        },
        {
          "table": {
            "head": [
              "Level",
              "Visible to",
              "Size",
              "Bandwidth, whole chip",
              "Latency (slides, GPU not named)"
            ],
            "rows": [
              [
                "Registers",
                "one thread",
                "256 KB per SM",
                "~400 TB/s",
                "~1 cycle"
              ],
              [
                "Shared memory / L1 (SRAM)",
                "one block",
                "256 KB per SM",
                "~33 TB/s",
                "~19–33 cycles"
              ],
              [
                "L2 cache (SRAM)",
                "all blocks",
                "50 MB",
                "~5.5 TB/s measured",
                "~200 cycles"
              ],
              [
                "Global memory (HBM)",
                "all blocks",
                "80 GB",
                "3.35 TB/s",
                "~290 cycles"
              ]
            ]
          }
        },
        {
          "p": "NVIDIA doesn't publish the on-chip bandwidths. The first two are the rough estimates used in Lecture 6, and the L2 figure is a measurement quoted in the scaling book; other sources go up to about 12 TB/s. The latencies come from a table on the slides that doesn't name its GPU. What matters is the drop from top to bottom: bandwidth falls more than 100×, from registers to HBM. By the lecture's rule of thumb, SRAM is about 8× faster than DRAM and about 100× more expensive per byte, which is why it stays small."
        },
        {
          "callout": "Horace He's picture: <strong>the chip is a factory and DRAM is the warehouse</strong>. The factory is fast, its floor is tiny, and the road to the warehouse is narrow. Fast kernels bring materials in once, do as much work as they can on the floor, and ship the result once.",
          "kind": "insight"
        },
        {
          "h": "Lever 5: coalesce memory accesses"
        },
        {
          "p": "DRAM isn't read one number at a time. The slow step copies a row of cells to the sense amplifiers; after that, neighboring bytes are nearly free. So every read returns a whole <strong>burst</strong>: 4 bytes in the lecture's toy example with 16 bytes of memory, at least 128 bytes in practice. That is room for 32 fp32 values, one for each thread of a warp."
        },
        {
          "p": "The accesses of a warp are <strong>coalesced</strong> if they all fall in the same burst. One transaction then serves 32 threads. For a row-major matrix of fp32 values with 4,096 columns:"
        },
        {
          "ul": [
            "<strong>Thread \\(i\\) reads column \\(i\\) of the same row.</strong> The addresses are 4 bytes apart, so one 128-byte burst serves the warp.",
            "<strong>Thread \\(i\\) reads row \\(i\\) of the same column.</strong> The addresses are 16 KB apart, so it takes 32 bursts, and 31 of 32 values in each are thrown away unless something else needs them soon."
          ]
        },
        {
          "p": "The slide says that threads \"moving along rows\" are not coalesced. That describes thread \\(i\\) walking along <em>its own</em> row \\(i\\): at any moment the 32 threads are in 32 different rows. If the threads walk down the matrix side by side instead, they read one stretch of a row together at every step. A rule that is hard to misread: <strong>consecutive threads should touch consecutive addresses</strong>."
        }
      ]
    },
    {
      "id": "tensor-cores",
      "title": "Matmul hardware: tensor cores and TPUs",
      "blocks": [
        {
          "p": "The first people to use GPUs for linear algebra encoded matrices as textures and had the pixel-shader hardware multiply them (Larsen &amp; McAllister, 2001). Neural networks made matmul worth its own circuit. Since the V100, NVIDIA's SMs contain <strong>tensor cores</strong>, which multiply small matrices in one instruction. On an H100 they reach about 990 TFLOP/s in bf16, while the ordinary CUDA cores reach 67 in fp32. A model runs fast only if nearly all its FLOPs are matmuls that can use them."
        },
        {
          "h": "TPUs: the same core, fewer and larger units"
        },
        {
          "p": "GPUs grew out of graphics chips. Google designed TPUs for neural networks from the start, and still arrived at the same core: <strong>light control, a big and fast matmul unit, and fast memory</strong> close by. Watch one naming trap: NVIDIA's \"tensor core\" is a single matmul circuit inside an SM, while Google's \"TensorCore\" is the whole processor core."
        },
        {
          "table": {
            "head": [
              "GPU",
              "TPU",
              "H100",
              "TPU v5p"
            ],
            "rows": [
              [
                "SM",
                "TensorCore",
                "132",
                "2"
              ],
              [
                "Warp scheduler",
                "VPU slot",
                "528",
                "8"
              ],
              [
                "Tensor core",
                "MXU (matrix unit)",
                "528",
                "8"
              ],
              [
                "Shared memory / L1",
                "VMEM",
                "~33 MB (256 KB × 132)",
                "128 MB"
              ],
              [
                "Registers",
                "vector registers",
                "~33 MB (256 KB × 132)",
                "256 KB"
              ],
              [
                "Peak bf16",
                "",
                "990 TFLOP/s",
                "459 TFLOP/s"
              ],
              [
                "HBM bandwidth",
                "",
                "3.35 TB/s",
                "2.8 TB/s"
              ]
            ]
          }
        },
        {
          "p": "The difference is in the size of the pieces. Divide peak by the number of matmul units: an H100 tensor core does about 1.9 TFLOP/s and a TPU MXU about 57, 30 times as much. A TPU also has <strong>no warps, only blocks</strong>. Each choice buys something and costs something:"
        },
        {
          "table": {
            "head": [
              "Question",
              "GPU",
              "TPU"
            ],
            "rows": [
              [
                "Who hides memory latency?",
                "The hardware: it switches warps. Most programs run without planning, but their speed is hard to predict.",
                "The compiler: it schedules every load ahead of time. The chip is simpler, and a poor plan means idle units."
              ],
              [
                "How big is a matmul unit?",
                "Small, 528 of them. Odd shapes waste little.",
                "Large, 8 of them. They need less control per FLOP, but small matrices are padded up to the full size."
              ],
              [
                "How are chips connected? (Lecture 8)",
                "Through switches. Any GPU can reach any other, and the switches cost money.",
                "By direct links to neighbors in a 2D or 3D torus. Cheaper, and best when every chip talks in the same regular pattern."
              ]
            ]
          }
        },
        {
          "h": "Inside the MXU: a systolic array"
        },
        {
          "p": "The MXU is a grid of multiply-add cells, 128×128 up to TPU v5 and 256×256 from v6e on. The weights sit still in the cells. Inputs move one cell to the right per tick, partial sums move one cell down, and no cell ever addresses memory."
        },
        {
          "anim": "systolic"
        },
        {
          "p": "The large grid has a cost: it only comes in one size. Matrices smaller than the array are padded up to it. A \\(128 \\times 130\\) weight matrix on a 128×128 array takes two loads, and the second one uses 2 of its 128 columns. The GPU version of this problem appears below under tiling."
        },
        {
          "callout": "Peak FLOP/s has a fine print too. NVIDIA's headline of <strong>1,979 bf16 TFLOP/s</strong> for the H100 assumes 2:4 sparsity, where two of every four weights are zero and skipped. For the dense matmuls in this course the number is about 990.",
          "kind": "pitfall"
        },
        {
          "h": "The memory wall"
        },
        {
          "p": "Matmul units made compute grow faster than anything that feeds it. Over 20 years (Gholami et al.):"
        },
        {
          "table": {
            "head": [
              "",
              "Growth in 20 years",
              "Every 2 years"
            ],
            "rows": [
              [
                "Peak server FLOP/s",
                "60,000×",
                "3.0×"
              ],
              [
                "DRAM bandwidth",
                "100×",
                "1.6×"
              ],
              [
                "Interconnect bandwidth",
                "30×",
                "1.4×"
              ]
            ]
          }
        },
        {
          "p": "Compute gained a factor of 600 on DRAM. So the first question about a slow kernel is whether memory can keep up. The next section makes that question precise."
        }
      ]
    },
    {
      "id": "roofline",
      "title": "Compute-bound or memory-bound: the roofline",
      "blocks": [
        {
          "p": "Measure the throughput of square matmuls on an A100, from tiny up to 4,096 on a side, and you get a curve that climbs, bends, and then jumps up and down in a plateau near 250 TFLOP/s. The climb is explained by the <strong>roofline</strong>. The jumps are explained by tiles and waves, two sections further on."
        },
        {
          "p": "Say a kernel needs 3 ms of arithmetic and 10 ms to move its data. Even if the two overlap completely, it takes 10 ms: the slower one sets the time. In general a kernel needs \\(\\text{FLOPs}/P_{\\max}\\) seconds of arithmetic and \\(\\text{bytes}/B\\) seconds of memory traffic. Define its <strong>arithmetic intensity</strong> as \\(I = \\text{FLOPs}/\\text{bytes moved}\\), and the best speed it can reach is:"
        },
        {
          "math": "\\text{attainable FLOP/s} \\;=\\; \\min\\!\\big(P_{\\max},\\; B \\cdot I\\big), \\qquad I_{\\text{ridge}} \\;=\\; \\frac{P_{\\max}}{B}"
        },
        {
          "p": "Below the <strong>ridge point</strong> a kernel is memory-bound, on the slope \\(B \\cdot I\\). Above it, it is compute-bound, under the flat roof \\(P_{\\max}\\). For bf16:"
        },
        {
          "table": {
            "head": [
              "Chip",
              "Peak bf16",
              "HBM bandwidth",
              "Ridge (FLOP/byte)"
            ],
            "rows": [
              [
                "A100",
                "312 TFLOP/s",
                "2.0 TB/s",
                "~156"
              ],
              [
                "TPU v5p",
                "459 TFLOP/s",
                "2.8 TB/s",
                "~164"
              ],
              [
                "TPU v5e",
                "197 TFLOP/s",
                "0.82 TB/s",
                "~240"
              ],
              [
                "H100 SXM",
                "990 TFLOP/s",
                "3.35 TB/s",
                "~295"
              ]
            ]
          }
        },
        {
          "callout": "An H100 has to do <strong>about 300 bf16 FLOPs for every byte it pulls from HBM</strong>, or its tensor cores wait. Each memory level has a roof of its own: a kernel that works from shared memory meets a much higher bandwidth line and needs far less reuse.",
          "kind": "insight"
        },
        {
          "h": "Do the arithmetic"
        },
        {
          "p": "<strong>Elementwise ReLU</strong> reads \\(x\\), does one operation and writes the result. In fp32 that is 8 bytes per FLOP, so \\(I = 0.125\\) FLOP/byte; in fp16 it is 4 bytes and \\(I = 0.25\\). (The slides count bytes per FLOP, the inverse.) That is more than 1,000 times below the ridge. The run time is the time to move the bytes, so fp16 halves it. Normalization, softmax and additions are in the same region."
        },
        {
          "math": "I_{\\text{matmul}}(n) \\;=\\; \\frac{2n^3}{2\\,(3n^2)} \\;=\\; \\frac{n}{3}\\ \\text{FLOP/byte} \\quad(n\\times n,\\ \\text{bf16, each element crosses HBM once})"
        },
        {
          "p": "<strong>Matmul</strong> does \\(2n^3\\) FLOPs on only \\(3n^2\\) numbers, so its intensity can grow with size. With perfect reuse on the chip it passes the H100 ridge at \\(n \\approx 900\\). Without reuse, every multiply-add fetches two operands, and \\(I = 0.5\\) at any size."
        },
        {
          "p": "<strong>A batch of \\(b\\) tokens times a large weight matrix</strong> moves mostly weights: \\(2bDF\\) FLOPs for \\(2DF\\) bytes, so \\(I \\approx b\\). An H100 needs about 300 tokens at a time to keep busy, and a TPU v5e needs about 240. With \\(b = 1\\), one decoding step for one user, \\(I \\approx 1\\) and the chip runs at 0.3% of its peak. This is the starting point of Lecture 10 on inference."
        },
        {
          "chart": "roofline"
        },
        {
          "h": "Six levers"
        },
        {
          "p": "The lecture organizes performance work into six levers. Four of them change the bytes: <strong>low precision</strong>, <strong>fusion</strong>, <strong>recomputation</strong> and <strong>tiling</strong> all raise the intensity. <strong>Coalescing</strong> gets the full bandwidth \\(B\\) out of the memory. Avoiding <strong>control divergence</strong> is the only one that has nothing to do with memory. Divergence and coalescing are covered above; the other four follow."
        }
      ]
    },
    {
      "id": "precision",
      "title": "Low precision: fewer bits to move",
      "blocks": [
        {
          "p": "Halving the bits wins twice. There are half as many bytes to move, and tensor cores do about twice as many operations per second."
        },
        {
          "chart": "dtypes"
        },
        {
          "p": "Training started in <strong>FP32</strong>. <strong>FP16</strong> halved the bytes but overflows above 65,504 and turns small gradients into zero, so the loss had to be scaled up and the scale adjusted during training. <strong>BF16</strong> keeps the 8 exponent bits of FP32 and gives up mantissa bits instead. Neural networks tolerate the coarser steps, the scaling is no longer needed, and BF16 became the default. In every format, a tensor core multiplies low-bit inputs and adds the products into an <strong>fp32 accumulator</strong>, so that small terms don't vanish in a long sum. Which operations can use 16 bits?"
        },
        {
          "table": {
            "head": [
              "Operations",
              "Format",
              "Why"
            ],
            "rows": [
              [
                "Matmul; most pointwise ops (relu, tanh, add, multiply)",
                "16 bits are fine",
                "errors stay small, relative to the value"
              ],
              [
                "Sums, softmax, normalization; adding small updates to large weights",
                "FP32 for the running value",
                "needs <strong>precision</strong>: small terms vanish next to large ones"
              ],
              [
                "exp, log, pow, loss functions",
                "FP32 or BF16",
                "needs <strong>range</strong>: FP16 overflows above 65,504"
              ]
            ]
          }
        },
        {
          "h": "FP8: precision vs. range"
        },
        {
          "p": "With 8 bits, every exponent bit is taken from the mantissa. <strong>E4M3</strong> (4 exponent bits, 3 mantissa bits) has finer steps and ends at 448. <strong>E5M2</strong> has coarser steps and reaches 57,344. The slide's 0.395 becomes 0.40625 in E4M3 and 0.375 in E5M2. The first FP8 recipes used E4M3 for weights and activations and E5M2 for gradients, which vary more in size. Each tensor got one scale factor that fits it into the format's range."
        },
        {
          "h": "Microscaling: why MXFP8 and NVFP4 replaced per-tensor scaling"
        },
        {
          "p": "One scale per tensor has a weakness: the largest value sets it for everyone. A single outlier pushes the scale up, and ordinary values are rounded coarsely or to zero. In the 4-bit format below, anything smaller than 1/24 of the largest value becomes zero. <strong>Microscaling</strong> gives each run of 16 or 32 neighboring values its own scale, so an outlier only hurts its neighbors. Blackwell tensor cores support this in hardware, and MXFP8 can then use E4M3 everywhere, gradients included:"
        },
        {
          "table": {
            "head": [
              "Format",
              "Element",
              "Scale",
              "Bits per value"
            ],
            "rows": [
              [
                "MXFP8",
                "E4M3",
                "one power of two (E8M0) per 32 values",
                "8.25"
              ],
              [
                "MXFP4",
                "E2M1",
                "one power of two (E8M0) per 32 values",
                "4.25"
              ],
              [
                "NVFP4",
                "E2M1",
                "one E4M3 number per 16 values",
                "4.5"
              ]
            ]
          }
        },
        {
          "p": "Four bits leave 16 codes: \\(\\pm\\{0, 0.5, 1, 1.5, 2, 3, 4, 6\\}\\). With so few codes the scale matters more, so NVFP4 stores it more precisely and twice as often. (The slide titled MXFP4 describes one E4M3 scale per 16 values, which is what NVIDIA calls NVFP4.)"
        },
        {
          "p": "Block scales make a <strong>transpose</strong> awkward. The scales belong to groups of 32 neighbors along one axis, and after a transpose those neighbors are no longer together. Training needs both directions, since the backward pass multiplies by the transposed weights and activations. The MXFP8 recipe from NVIDIA therefore quantizes each tensor twice from the BF16 original, once along the rows and once along the columns."
        },
        {
          "callout": "FP8 doesn't make training twice as fast. In the MXFP8 recipe only the large matmuls (the Q/K/V and output projections and the MLP) run in 8 bits; attention's own matmuls, softmax, norms, activations and additions stay in BF16. If those matmuls take half of a step and run twice as fast, the step gets 25% shorter. The lecture puts the saving at roughly 20–30%.",
          "kind": "pitfall"
        },
        {
          "p": "The quality holds up so far. The MXFP8 paper trained an 8B model on 15T tokens and ended within 0.5% of BF16 in validation perplexity. The NVFP4 paper trained a 12B hybrid Mamba-Transformer on 10T tokens. Its loss stayed within 1% of an FP8 run for most of training and ended about 1.5% higher, with the first 2 and last 8 blocks kept in BF16."
        }
      ]
    },
    {
      "id": "kernel-tricks",
      "title": "Making kernels fast: fusion, recomputation, tiling",
      "blocks": [
        {
          "h": "Fusion: stop shipping to the warehouse"
        },
        {
          "p": "In eager PyTorch every operation is its own kernel: it reads its inputs from HBM and writes its output back, even if the next kernel needs that output right away. Computing \\(\\sin^2 x + \\cos^2 x\\) launches <strong>5 kernels</strong> (sin, square, cos, square, add). Between them they move the full array 11 times: 2 transfers for each of the four unary kernels and 3 for the add. Fused into <strong>one kernel</strong>, the same math reads \\(x\\) once and writes once."
        },
        {
          "code": "import torch\n\ndef f(x):\n    return torch.sin(x) ** 2 + torch.cos(x) ** 2\n\ny = f(x)                 # eager: 5 kernels, 11 array transfers\n\nfast = torch.compile(f)  # fused: 1 kernel, 2 array transfers\ny = fast(x)",
          "lang": "python"
        },
        {
          "p": "Simple fusions like this are found by a compiler, so <code>torch.compile</code> is close to free speed. Fusing across a softmax or a matmul takes a person who knows the math, as FlashAttention shows."
        },
        {
          "h": "Recomputation: spend FLOPs, save bytes"
        },
        {
          "p": "Backprop stores activations in the forward pass and reads them again in the backward pass. If the kernel is memory-bound, it can be faster to throw them away and compute them a second time. Take three sigmoids in a row, each fused as well as possible:"
        },
        {
          "table": {
            "head": [
              "Array transfers",
              "Store activations",
              "Recompute them"
            ],
            "rows": [
              [
                "Forward",
                "1 read, 3 writes",
                "1 read, 1 write"
              ],
              [
                "Backward",
                "3 reads, 1 write",
                "2 reads, 1 write"
              ],
              [
                "Total",
                "8",
                "5"
              ]
            ]
          }
        },
        {
          "p": "The recomputed version does more arithmetic and moves 5/8 of the bytes. On an operation 1,000 times below the ridge, the extra arithmetic costs next to nothing. Lecture 2 used the same idea, under the name activation checkpointing, to save memory <em>capacity</em>. Here it saves memory <em>bandwidth</em>."
        },
        {
          "h": "Tiling: the big one"
        },
        {
          "p": "A naive \\(N \\times N\\) matmul reads every input element from HBM \\(N\\) times. Tiling cuts the matrices into blocks that fit in shared memory. To compute one output tile, load a tile of \\(A\\) and a tile of \\(B\\), multiply them and add to the partial result, then load the next pair:"
        },
        {
          "math": "C_{00} \\;=\\; A_{00}B_{00} + A_{01}B_{10} + A_{02}B_{20} + \\dots"
        },
        {
          "p": "With tiles \\(T\\) wide, each element comes from HBM \\(N/T\\) times and is then used \\(T\\) times from shared memory: <strong>\\(T\\) times less global traffic</strong>. With \\(N = 4096\\) and \\(T = 256\\) that is 16 reads instead of 4,096. In roofline terms the intensity rises from 0.5 to about \\(T/2 = 128\\) FLOP/byte. A tile also loads as contiguous stretches of rows, so the reads are coalesced."
        },
        {
          "h": "Why the throughput curve is jagged"
        },
        {
          "p": "Tile size is a compromise between shared memory (tiles must fit), coalescing (loads should be whole bursts) and divisibility (tiles should fill the matrix). When the last one fails, throughput drops sharply:"
        },
        {
          "ul": [
            "<strong>Partial tiles.</strong> With 128-wide tiles, a \\(256 \\times 256\\) output takes 4 tiles. Add one row, and it takes 6, two of which do almost nothing but cost nearly as much.",
            "<strong>Misaligned bursts.</strong> If the row length isn't a multiple of the burst, tiles start in the middle of one, and a row of a tile that fit in one burst now needs two. Padding the matrix fixes it.",
            "<strong>Extra waves.</strong> The GPU hands tiles to SMs in rounds. On an A100 with 108 SMs and \\(256 \\times 128\\) tiles, \\(N = 1792\\) gives \\(7 \\times 14 = 98\\) tiles, which fit in one wave. \\(N = 1793\\) gives \\(8 \\times 15 = 120\\): a second wave runs 12 tiles while 96 SMs sit idle."
          ]
        },
        {
          "chart": "waves"
        },
        {
          "p": "Real matmuls are a little more forgiving than this model. In Horace He's measurements the same step takes an A100 from above 60 TFLOP/s at \\(N = 1791\\) to 43 at \\(N = 1793\\)."
        },
        {
          "callout": "Andrej Karpathy's \"most dramatic optimization\" for nanoGPT was raising the vocabulary size from 50,257 to 50,304, the next multiple of 64. The matrix got larger, the added rows were useless, and training ran about <strong>25% faster</strong>, because the aligned shape goes down a better kernel path. Make dimensions multiples of 64 or 128 unless you have a reason not to.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "flashattention",
      "title": "Putting it together: FlashAttention",
      "blocks": [
        {
          "p": "Given \\(Q\\), \\(K\\) and \\(V\\), attention runs two matmuls with a softmax between them: \\(S = QK^\\top/\\sqrt{d}\\), \\(P = \\text{softmax}(S)\\), \\(O = PV\\). As separate kernels, they write the \\(N \\times N\\) matrix \\(S\\) to HBM, read it back for the softmax, write \\(P\\), and read \\(P\\) again. At \\(N = 1024\\) tokens and \\(d = 64\\) per head, \\(S\\) has 16× as many entries as \\(Q\\); at \\(N = 32{,}768\\) it has 512×. Most of the traffic is \\(S\\) and \\(P\\), which nobody needs once \\(O\\) is done."
        },
        {
          "p": "<strong>FlashAttention</strong> (Dao et al. 2022) keeps them on the chip. It <em>tiles</em> \\(Q\\), \\(K\\) and \\(V\\), <em>fuses</em> the matmuls and the softmax into one kernel, and in the backward pass <em>recomputes</em> \\(S\\) and \\(P\\) tile by tile. The result is the same as standard attention, and on GPT-2 medium on an A100 the paper measured:"
        },
        {
          "table": {
            "head": [
              "",
              "Standard",
              "FlashAttention",
              "Change"
            ],
            "rows": [
              [
                "GFLOPs",
                "66.6",
                "75.2",
                "13% more"
              ],
              [
                "HBM reads and writes",
                "40.3 GB",
                "4.4 GB",
                "9× less"
              ],
              [
                "Run time",
                "41.7 ms",
                "7.3 ms",
                "5.7× less"
              ]
            ]
          }
        },
        {
          "p": "It does <em>more</em> arithmetic and takes a sixth of the time. The run time follows the bytes, as the roofline says it should for a memory-bound kernel."
        },
        {
          "h": "The hard part: online softmax"
        },
        {
          "p": "The matmuls tile as before. Softmax is the obstacle, since dividing by the row sum seems to need the whole row, and a tile holds only a piece of it. A numerically safe softmax also subtracts the row maximum first, so it needs that too. <strong>Online softmax</strong> (Milakov &amp; Gimelshein 2018) keeps a running maximum \\(m\\) and a running sum \\(\\ell\\), stored relative to \\(m\\). When a new tile raises the maximum, the old sum is rescaled:"
        },
        {
          "math": "m_{\\text{new}} = \\max\\!\\big(m,\\; \\textstyle\\max_j x_j\\big), \\qquad \\ell_{\\text{new}} = e^{\\,m-m_{\\text{new}}}\\,\\ell \\;+\\; \\textstyle\\sum_j e^{\\,x_j-m_{\\text{new}}}"
        },
        {
          "p": "Check it on the scores \\((0, 1 \\mid 3, 2)\\) in two tiles. The first gives \\(m = 1\\) and \\(\\ell = e^{-1} + 1 = 1.368\\). The second raises the maximum to 3, so \\(\\ell = 1.368\\,e^{-2} + 1 + e^{-1} = 1.553\\). The whole row at once gives \\(e^{-3} + e^{-2} + 1 + e^{-1} = 1.553\\), the same. The output is accumulated and rescaled the same way:"
        },
        {
          "code": "m, l, acc = -inf, 0.0, 0.0          # running max, sum, output\nfor S_blk, V_blk in tiles_of_the_row:   # one K/V tile at a time, in SRAM\n    m_new = max(m, S_blk.max())\n    scale = exp(m - m_new)              # correct the old partial results\n    p     = exp(S_blk - m_new)\n    l     = l * scale + p.sum()\n    acc   = acc * scale + p @ V_blk\n    m     = m_new\nout = acc / l                           # equals softmax(S) @ V",
          "lang": "python"
        },
        {
          "h": "What it saves, and what it doesn't"
        },
        {
          "p": "Extra memory drops from \\(O(N^2)\\) to \\(O(N)\\), because \\(S\\) and \\(P\\) are never stored. HBM traffic drops from \\(\\Theta(Nd + N^2)\\) to \\(\\Theta(N^2d^2/M)\\) for an on-chip memory of size \\(M\\). That is smaller by about \\(M/d^2\\), and still quadratic in \\(N\\): doubling the context still quadruples the traffic. Larger tiles mean fewer HBM accesses, until the tiles no longer fit in SRAM."
        },
        {
          "callout": "FlashAttention shows the lecture's summary at work: <strong>GPU performance is matmul plus data movement</strong>. Access less (coalescing, fusion), work from shared memory (tiling), and trade arithmetic or accuracy for bytes (recomputation, quantization). Lecture 6 writes such kernels in Triton.",
          "kind": "connection"
        }
      ]
    }
  ],
  "takeaways": [
    "A GPU trades latency for throughput: 100+ SMs run blocks of 32-thread warps, and a scheduler hides slow loads by switching to another resident warp. Threads of one warp that branch differently run both sides in turn.",
    "Registers, shared memory, L2 and HBM differ by orders of magnitude in size and speed. HBM is read in bursts of at least 128 bytes, so consecutive threads should read consecutive addresses.",
    "GPUs and TPUs share a core: light control, fast matmul, fast local memory. A GPU has hundreds of small matmul units and hides latency by switching warps. A TPU has a few large systolic arrays and no warps, so its compiler has to plan every load.",
    "Attainable FLOP/s is \\(\\min(P_{\\max}, B \\cdot I)\\). The bf16 ridge is ~295 FLOP/byte on an H100, ~156 on an A100 and ~164 on a TPU v5p. Elementwise ops sit far below it; large matmuls with enough reuse sit above.",
    "Fewer bits mean fewer bytes and faster tensor cores. MXFP8 and NVFP4 add a scale per 32 or 16 values, which makes transposes awkward; since only the matmuls run in FP8, it saves about 20–30% of training time.",
    "Fusion and recomputation cut HBM transfers, and tiles of width \\(T\\) cut global reads by \\(T\\). Partial tiles, misaligned bursts and extra waves explain why one more row can cost a large part of the throughput.",
    "FlashAttention combines tiling, fusion, online softmax and recomputation: exact attention with 13% more FLOPs, 9× less HBM traffic and 5.7× less time on GPT-2 medium."
  ],
  "references": [
    {
      "label": "CS336 Lecture 5 slides: GPUs, TPUs (Tatsu Hashimoto)",
      "url": "https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_05.pdf"
    },
    {
      "label": "How to Scale Your Model: TPUs",
      "url": "https://jax-ml.github.io/scaling-book/tpus/"
    },
    {
      "label": "How to Scale Your Model: GPUs",
      "url": "https://jax-ml.github.io/scaling-book/gpus/"
    },
    {
      "label": "Horace He: Making Deep Learning Go Brrrr",
      "url": "https://horace.io/brrr_intro.html"
    },
    {
      "label": "Horace He: What Shapes Do Matrix Multiplications Like?",
      "url": "https://www.thonking.ai/p/what-shapes-do-matrix-multiplications"
    },
    {
      "label": "NVIDIA: Matrix multiplication performance (tiles and waves)",
      "url": "https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html"
    },
    {
      "label": "Gholami et al. 2024: AI and Memory Wall",
      "url": "https://arxiv.org/abs/2403.14123"
    },
    {
      "label": "Mishra et al. 2025: Recipes for Pre-training LLMs with MXFP8",
      "url": "https://arxiv.org/abs/2506.08027"
    },
    {
      "label": "NVIDIA 2025: Pretraining LLMs with NVFP4",
      "url": "https://arxiv.org/abs/2509.25149"
    },
    {
      "label": "Dao et al. 2022: FlashAttention",
      "url": "https://arxiv.org/abs/2205.14135"
    },
    {
      "label": "Milakov & Gimelshein 2018: Online softmax",
      "url": "https://arxiv.org/abs/1805.02867"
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
      "q": "In a 32-thread warp, 8 threads run <code>A; B; C;</code> and the other 24 run <code>X;</code>. Every instruction takes one issue slot. What share of the lane slots does useful work?",
      "options": [
        "62.5%",
        "37.5%",
        "50%",
        "25%"
      ],
      "answer": 1,
      "explain": "The warp issues A, B, C and X in turn, which is \\(4 \\times 32 = 128\\) lane slots. Useful are \\(8 \\times 3 + 24 \\times 1 = 48\\), or 37.5% (leaving 62.5% masked). The two sides don't run side by side, because a warp issues one instruction at a time."
    },
    {
      "id": 2,
      "section": "Execution model",
      "q": "Every warp of a kernel repeats 5 cycles of work and then a 45-cycle wait for memory. How many resident warps does one scheduler need to be busy in every cycle?",
      "options": [
        "9",
        "5",
        "45",
        "10"
      ],
      "answer": 3,
      "explain": "One warp has a period of 50 cycles and fills 5 of them, so \\(50/5 = 10\\) warps fill them all. Nine cover the wait but leave out the first warp's own work, and one slot in ten stays empty."
    },
    {
      "id": 3,
      "section": "Memory hierarchy",
      "q": "A matrix is stored row-major with 4,096 fp32 columns. Each of a warp's 32 threads loads one element. Which pattern is coalesced?",
      "options": [
        "Thread \\(i\\) reads row \\(i\\) of one shared column",
        "Thread \\(i\\) reads the diagonal element \\((i, i)\\)",
        "Thread \\(i\\) reads column \\(i\\) of one shared row",
        "Thread \\(i\\) reads column \\(32i\\) of one shared row"
      ],
      "answer": 2,
      "explain": "Neighboring columns of a row are adjacent in memory, so 32 fp32 loads fit in one 128-byte burst. Going down a column strides by 16 KB per thread, and a stride of 32 columns is already 128 bytes."
    },
    {
      "id": 4,
      "section": "TPUs",
      "q": "A weight-stationary systolic array holds a \\(64 \\times 64\\) weight matrix and processes 100 input rows of length 64. How many multiplies does it do per number read from memory, counting weights and inputs once each?",
      "options": [
        "About 39",
        "About 64",
        "About 100",
        "About 0.5"
      ],
      "answer": 0,
      "explain": "There are \\(100 \\times 64 \\times 64 = 409{,}600\\) multiplies and \\(64 \\times 64 + 100 \\times 64 = 10{,}496\\) reads, so about 39. Each input is used 64 times and each weight 100 times. Fetching both operands every time would give 0.5."
    },
    {
      "id": 5,
      "section": "TPUs",
      "q": "A TPU core and a GPU's SM both pair light control with a fast matmul unit. What does the TPU do without, and what does that shift elsewhere?",
      "options": [
        "On-chip SRAM; every operand streams in from HBM",
        "Warps; the compiler must plan around memory latency",
        "A vector unit; softmax and norms run on the host",
        "Large tiles; a matmul is split over many small units"
      ],
      "answer": 1,
      "explain": "TPUs have blocks but no warps, so there is no hardware that switches to other threads during a load. The compiler has to schedule data movement ahead of time. They do have large on-chip memory and a vector unit, and their matmul units are larger than a GPU's."
    },
    {
      "id": 6,
      "section": "Roofline",
      "q": "A kernel does \\(10^{12}\\) FLOPs and moves \\(10^{11}\\) bytes to and from HBM. The GPU peaks at \\(10^{15}\\) FLOP/s and \\(2\\times10^{12}\\) bytes/s. What is the best possible run time under the roofline model?",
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
      "q": "A serving system multiplies a batch of 32 token vectors by large bf16 weight matrices that are read from HBM each time. The chip's ridge point is 256 FLOP/byte. What share of peak FLOP/s can it reach?",
      "options": [
        "100%",
        "6.25%",
        "25%",
        "12.5%"
      ],
      "answer": 3,
      "explain": "The weights dominate the traffic: \\(2bDF\\) FLOPs for \\(2DF\\) bytes, so the intensity is about \\(b = 32\\) FLOP/byte, which is \\(32/256 = 12.5\\%\\) of the ridge (the weight matrix size cancels). Dropping the factor of 2 in multiply-add FLOPs gives 6.25%; treating bf16 as 1 byte gives 25%."
    },
    {
      "id": 8,
      "section": "Roofline",
      "q": "You convert an elementwise ReLU over a large tensor from fp32 to fp16 on an H100. What should happen to its run time?",
      "options": [
        "It drops about 4×, since bytes halve and FLOP/s doubles",
        "It drops about 15×, since tensor cores now do the work",
        "It stays the same, since the FLOP count has not changed",
        "It drops about 2×, since only half as many bytes move"
      ],
      "answer": 3,
      "explain": "At 0.125–0.25 FLOP/byte, ReLU sits more than 1,000× below the ridge, so run time follows the bytes moved. Faster arithmetic is irrelevant, and tensor cores do matmuls anyway."
    },
    {
      "id": 9,
      "section": "Low precision",
      "q": "Why does the MXFP8 training recipe keep two separately quantized copies of a weight matrix, one for the forward and one for the backward pass?",
      "options": [
        "The backward pass needs E5M2 elements, with a wider range",
        "The copies average out the rounding errors of 8-bit storage",
        "Its scales cover runs along one axis, which a transpose breaks up",
        "The optimizer updates one copy while the other one is being read"
      ],
      "answer": 2,
      "explain": "MXFP8 stores one scale per 32 neighbors along an axis. The backward pass uses the transposed matrix, where those values are no longer neighbors, so the BF16 original is quantized again along the other axis. The recipe uses E4M3 for gradients too."
    },
    {
      "id": 10,
      "section": "Low precision",
      "q": "Matmuls that can run in FP8 take 60% of a BF16 training step. FP8 doubles their speed, and everything else stays in BF16. How much shorter does the step get?",
      "options": [
        "50%",
        "30%",
        "60%",
        "20%"
      ],
      "answer": 1,
      "explain": "The 60% shrinks to 30% and the other 40% stays, so the new step takes 70% of the old time. The part that isn't converted is the reason FP8 training is far from twice as fast."
    },
    {
      "id": 11,
      "section": "Fusion",
      "q": "PyTorch computes <code>relu(x * 2 + 1)</code> in eager mode, one kernel per operation. Count full-array HBM transfers, reads plus writes. How many are there now, and how many after fusion into one kernel?",
      "options": [
        "3 eager, 1 fused",
        "6 eager, 1 fused",
        "6 eager, 2 fused",
        "4 eager, 2 fused"
      ],
      "answer": 2,
      "explain": "Multiply, add and relu each read one array and write one, which makes 6 transfers. The fused kernel still has to read \\(x\\) and write the result: 2. Three and one are the kernel counts."
    },
    {
      "id": 12,
      "section": "Recomputation",
      "q": "Backprop through three stacked sigmoids takes 8 array transfers if activations are stored and 5 if they are recomputed. Why is the extra arithmetic worth it?",
      "options": [
        "The kernels are compute-bound, so fewer transfers free up ALUs",
        "The recomputed values are exact, so training needs fewer steps",
        "The backward pass skips the Jacobians, so total FLOPs go down",
        "The kernels are memory-bound, so extra FLOPs cost little time"
      ],
      "answer": 3,
      "explain": "For elementwise ops the ALUs mostly wait for HBM, so trading FLOPs for bytes is a good deal. Total FLOPs go up, not down."
    },
    {
      "id": 13,
      "section": "Tiling",
      "q": "A \\(4096\\times4096\\) matmul uses \\(128\\times128\\) tiles held in shared memory. How many times is each input element read from HBM?",
      "options": [
        "32",
        "4,096",
        "1",
        "128"
      ],
      "answer": 0,
      "explain": "Untiled, each element is read \\(N = 4096\\) times. A loaded tile is reused 128 times, which leaves \\(4096/128 = 32\\) HBM reads. A single read would need the whole operand to fit on the chip."
    },
    {
      "id": 14,
      "section": "Tiling",
      "q": "A matmul kernel makes \\(256\\times128\\) output tiles, and each of 108 SMs runs one tile at a time. The output grows from \\(2304\\times1536\\) to \\(2304\\times1537\\). What does the wave model predict for the run time?",
      "options": [
        "It about doubles, since 9 extra tiles need a second wave",
        "It rises about 8%, since 9 tiles are added to the first 108",
        "It rises about 0.1%, in line with the added output elements",
        "It stays the same, since the last tiles are nearly empty"
      ],
      "answer": 0,
      "explain": "\\(9 \\times 12 = 108\\) tiles fill exactly one wave. One more column gives \\(9 \\times 13 = 117\\), and the 9 extra tiles need a wave of their own while 99 SMs idle. Partial tiles take about as long as full ones."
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
