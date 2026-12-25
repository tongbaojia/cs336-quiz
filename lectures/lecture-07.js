/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 7,
  "estMinutes": 20,
  "topics": [
    "data parallel",
    "tensor parallel",
    "pipeline",
    "ZeRO/FSDP",
    "3D parallelism"
  ],
  "overview": "Once a model or its optimizer state exceeds a single GPU's HBM, training becomes a <strong>communication</strong> problem governed by the interconnect hierarchy. This lecture builds the parallelism taxonomy &mdash; <em>data (DDP/ZeRO/FSDP)</em>, <em>pipeline</em>, <em>tensor</em>, <em>sequence</em>, <em>context</em>, and <em>expert</em> parallelism &mdash; from collective primitives up, prices each in memory and bytes moved, and stacks them into <em>3D/ND parallelism</em>.",
  "sections": [
    {
      "id": "why-parallel",
      "title": "Why go multi-GPU at all",
      "blocks": [
        {
          "p": "Single-GPU scaling hits two walls. <strong>Compute</strong>: a \\(10^{26}\\)-FLOP frontier run would take about 6,000 years on one device sustaining 500&nbsp;TFLOP/s. <strong>Memory</strong>: an H100 holds 80&nbsp;GB, but a 70B model in mixed-precision Adam needs <em>~16 bytes/param</em> &mdash; about 1.1&nbsp;TB just for weights, gradients, and optimizer state. The model literally does not fit."
        },
        {
          "p": "So the unit of compute becomes the <strong>datacenter</strong>, and we split memory and compute across many GPUs and machines. The whole game is doing that split while paying as little communication as possible."
        },
        {
          "h": "What we want from multi-machine scaling"
        },
        {
          "list": [
            "<strong>Linear memory scaling</strong> &mdash; max model size should grow with the number of GPUs.",
            "<strong>Linear compute scaling</strong> &mdash; aggregate FLOP/s should grow with the number of GPUs.",
            "<strong>Simple primitives</strong> &mdash; express it all with a handful of collective communication ops."
          ]
        },
        {
          "callout": "The recurring tension: <strong>compute (ALUs) is far from data</strong>. On one GPU that means HBM round-trips (Lecture 6); across GPUs it means cross-device transfers. Every parallelism scheme is a different answer to <em>recompute vs. store-locally vs. communicate</em>.",
          "kind": "key"
        },
        {
          "h": "The communication hierarchy (fast &rarr; slow)"
        },
        {
          "list": [
            "On-chip SRAM / shared memory &mdash; tiny, blazing fast.",
            "HBM &mdash; the GPU's own DRAM (single device).",
            "<strong>NVLink / NVSwitch</strong> &mdash; direct GPU&harr;GPU <em>within</em> a node, bypassing the CPU; 900&nbsp;GB/s bidirectional (450&nbsp;GB/s each way) per H100. NVSwitch connects NVLinks all-to-all.",
            "<strong>InfiniBand / Ethernet</strong> &mdash; <em>across</em> nodes; 50&nbsp;GB/s each way per 400&nbsp;Gb/s NDR InfiniBand port (~9&times; slower than H100 NVLink per port)."
          ]
        },
        {
          "callout": "The bandwidth cliff between intra-node (NVLink) and inter-node (Ethernet/IB) is the single most important fact for choosing a parallelism layout: chatty schemes go inside a node, quiet ones span nodes.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "collectives",
      "title": "Collective communication & its cost",
      "blocks": [
        {
          "p": "<strong>Collective operations</strong> are the 1980s-vintage primitives of parallel programming: you declare a communication <em>pattern</em> over all devices instead of hand-rolling point-to-point sends. Two terms: <strong>world size</strong> (number of devices) and <strong>rank</strong> (a device's id, \\(0 \\ldots n-1\\))."
        },
        {
          "table": {
            "head": [
              "Primitive",
              "What it does"
            ],
            "rows": [
              [
                "Broadcast",
                "one rank's tensor copied to all ranks"
              ],
              [
                "Reduce",
                "sum/min/max across ranks &rarr; result on one rank"
              ],
              [
                "All-gather",
                "each rank's shard collected so all ranks hold the full tensor"
              ],
              [
                "Reduce-scatter",
                "reduce across ranks, but each rank keeps only its slice of the result"
              ],
              [
                "All-reduce",
                "reduce across ranks &rarr; result on <em>all</em> ranks"
              ]
            ]
          }
        },
        {
          "p": "Mnemonic: <em>reduce</em> = an associative/commutative op (sum, min, max); <em>scatter</em> (one rank hands each rank a different slice) is the inverse of <em>gather</em>; the <em>all-</em> prefix means the result lands on every device."
        },
        {
          "h": "All-reduce = reduce-scatter + all-gather"
        },
        {
          "p": "The key identity for cost accounting: an all-reduce decomposes into a reduce-scatter followed by an all-gather. The <strong>ring</strong> implementation makes each of those two phases move \\(\\frac{n-1}{n}\\) of the message past each GPU, so each GPU sends (and receives) in total:"
        },
        {
          "math": "\\text{bytes per GPU} \\;\\approx\\; \\frac{2(n-1)}{n}\\,\\cdot\\,(\\text{message bytes}) \\;\\xrightarrow{\\;n\\,\\text{large}\\;}\\; 2 \\times \\text{message bytes}"
        },
        {
          "callout": "In the <strong>bandwidth-limited regime this is optimal</strong> &mdash; if the GPUs themselves do the reducing, none can send less (switches that reduce in the network can beat it). That is why every later cost is quoted relative to &ldquo;\\(2\\times\\) #params&rdquo;: one all-reduce of the gradients. Latency is a separate cost that dominates for small messages: the ring takes \\(2(n-1)\\) steps, each paying a fixed delay.",
          "kind": "insight"
        },
        {
          "callout": "Topology matters: GPUs use all-to-all switched fabric (NVSwitch, up to 256 endpoints), whereas TPUs wire a toroidal mesh. Same collectives, very different constants &mdash; don't port a TPU sharding layout to GPUs unchanged.",
          "kind": "note"
        }
      ]
    },
    {
      "id": "data-parallel",
      "title": "Data parallelism (and its memory tax)",
      "blocks": [
        {
          "p": "Start with plain SGD on a batch of size \\(B\\), then split the batch across \\(M\\) machines and synchronize gradients each step:"
        },
        {
          "math": "\\theta_{t+1} \\;=\\; \\theta_t \\;-\\; \\frac{\\eta}{B} \\sum_{i=1}^{B} \\nabla f(x_i)"
        },
        {
          "p": "Each GPU runs forward/backward on \\(B/M\\) local examples, then an <strong>all-reduce</strong> averages the gradients so every replica steps identically."
        },
        {
          "list": [
            "<strong>Compute</strong>: scales &mdash; each GPU does \\(B/M\\) examples' worth of work.",
            "<strong>Communication</strong>: \\(\\approx 2\\times\\) #params per step (one gradient all-reduce), independent of batch size &mdash; cheap if batches are large.",
            "<strong>Memory</strong>: <em>no</em> scaling &mdash; every GPU still stores the full model, gradients, and optimizer state."
          ]
        },
        {
          "h": "Why the memory is actually terrible"
        },
        {
          "p": "Mixed-precision Adam keeps five weight-sized tensors, totaling <strong>~16 bytes/param</strong>:"
        },
        {
          "list": [
            "2 bytes &mdash; BF16 parameters",
            "2 bytes &mdash; BF16 gradients",
            "4 bytes &mdash; FP32 master weights",
            "4 bytes &mdash; FP32 Adam first moment (\\(m\\))",
            "4 bytes &mdash; FP32 Adam second moment (\\(v\\))"
          ],
          "ordered": false
        },
        {
          "callout": "Naive data parallel <em>replicates</em> all 16 bytes/param on every GPU, so adding GPUs buys throughput but <strong>zero</strong> memory headroom. Worse, you need #machines&nbsp;&le;&nbsp;batch size, and batch size has diminishing returns &mdash; so you can't just scale data parallel forever. Memory, not compute, is the wall.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "zero-fsdp",
      "title": "ZeRO & FSDP: shard the redundant state",
      "blocks": [
        {
          "p": "<strong>ZeRO</strong> (Rajbhandari et al. 2020) eliminates redundant state across \\(N\\) data-parallel ranks using the reduce-scatter / all-gather equivalence. Write static memory per parameter as \\(4 + K\\) bytes, where \\(4\\)&nbsp;B = 2&nbsp;B BF16 weights + 2&nbsp;B BF16 gradients, and \\(K\\) = optimizer state (\\(K = 12\\)&nbsp;B/param for FP32 master weights + FP32 Adam \\(m, v\\), or \\(K = 8\\)&nbsp;B/param with BF16 moments). Communication costs below are in parameter-sized units (\\(\\times 2\\)&nbsp;B in BF16):"
        },
        {
          "table": {
            "head": [
              "Stage",
              "Sharded",
              "Memory / param",
              "Communication",
              "Cost"
            ],
            "rows": [
              [
                "DDP",
                "none",
                "\\(4 + K\\)",
                "1 all-reduce (grads)",
                "2&times; #params"
              ],
              [
                "ZeRO-1",
                "optimizer state (\\(K\\))",
                "\\(4 + K/N\\)",
                "reduce-scatter grads + all-gather params",
                "2&times; #params"
              ],
              [
                "ZeRO-2",
                "+ gradients",
                "\\(2 + (2+K)/N\\)",
                "incremental reduce-scatter + all-gather",
                "2&times; #params"
              ],
              [
                "ZeRO-3 / FSDP",
                "+ parameters",
                "\\((4 + K)/N\\)",
                "2 all-gathers (params) + 1 reduce-scatter (grads)",
                "3&times; #params"
              ]
            ]
          }
        },
        {
          "callout": "ZeRO-1 is essentially <strong>free</strong>: same \\(2\\times\\) #params traffic as plain DDP, but optimizer memory drops by a factor of \\(N\\). There is almost never a reason <em>not</em> to turn it on. ZeRO-2 is nearly free too.",
          "kind": "insight"
        },
        {
          "p": "<strong>FSDP</strong> (Fully Sharded Data Parallel = ZeRO-3) shards <em>everything</em>, including parameters. The trick that makes it fast is <strong>incremental, overlapped</strong> communication: all-gather a layer's params just before you need them, free them right after, and reduce-scatter its gradients in the backward pass &mdash; while the all-gather of the <em>next</em> layer runs concurrently with the current layer's compute, hiding the comm cost behind the matmul."
        },
        {
          "h": "Will it fit? (8&times;A100-80G, 12 bytes/param: 4 + K with K = 8)"
        },
        {
          "p": "The slides use 12 bytes/param here rather than 16: BF16 weights (2&nbsp;B) + BF16 grads (2&nbsp;B) + \\(K = 8\\)&nbsp;B optimizer state (FP32 master 4&nbsp;B + BF16 Adam moments 2+2&nbsp;B). Limits count static state only, excluding activations and comm buffers."
        },
        {
          "table": {
            "head": [
              "Scheme",
              "Bytes / param",
              "Max model size"
            ],
            "rows": [
              [
                "Baseline DDP",
                "12.00",
                "6.67B params"
              ],
              [
                "ZeRO-1",
                "5.00",
                "16.00B"
              ],
              [
                "ZeRO-2",
                "3.25",
                "24.62B"
              ],
              [
                "ZeRO-3 / FSDP",
                "1.50",
                "53.33B"
              ]
            ]
          }
        },
        {
          "callout": "ZeRO-3 costs \\(3\\times\\) #params (1.5&times; DDP) and &mdash; crucially &mdash; <strong>does not reduce activation memory</strong>, only parameter/optimizer memory. It can also become latency-bound from many small all-gathers. Sharding state is not the same as sharding the <em>model</em>.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "model-parallel",
      "title": "Model parallelism: cut along depth & width",
      "blocks": [
        {
          "p": "Data parallel can't shrink a too-big <em>model</em>. <strong>Model parallelism</strong> splits the parameters across GPUs (like ZeRO-3) but, instead of communicating params, it <strong>communicates activations</strong>. Two ways to cut a Transformer: along depth (pipeline) or along width (tensor)."
        },
        {
          "h": "Pipeline parallel (depth, GPipe)"
        },
        {
          "p": "Assign contiguous layers to each GPU. Naively, a GPU is busy only \\(1/n\\) of the time &mdash; the rest is the &ldquo;<strong>bubble</strong>&rdquo;, spent waiting on neighbors. Split the batch into \\(n_{\\text{micro}}\\) microbatches and stream them so stages overlap. The ratio of bubble time to useful compute becomes:"
        },
        {
          "math": "\\frac{T_{\\text{bubble}}}{T_{\\text{useful}}} \\;=\\; \\frac{n_{\\text{stages}} - 1}{n_{\\text{micro}}}"
        },
        {
          "p": "As a share of <em>total</em> time, the bubble fraction is \\((p-1)/(m+p-1)\\) for \\(p = n_{\\text{stages}}\\) stages and \\(m = n_{\\text{micro}}\\) microbatches. With 4 stages and 4 microbatches, bubble-to-useful is 3/4 and idle share is 3/7 &asymp; 43%; 32 microbatches cut idle share to 3/35 &asymp; 9%. Scheduling refinements attack memory and bubbles:"
        },
        {
          "list": [
            "<strong>GPipe</strong>: runs all \\(m\\) forwards then all \\(m\\) backwards; peak activation memory scales as \\(O(m)\\) microbatches.",
            "<strong>1F1B</strong> (Narayanan et al. 2021): interleaves one forward and one backward per stage in steady state; <em>same</em> bubble fraction \\((p-1)/(m+p-1)\\), but caps peak activations at \\(O(p)\\) microbatches regardless of \\(m\\).",
            "<strong>Interleaved 1F1B</strong>: assigns \\(v\\) non-contiguous virtual stages per GPU, cutting bubble-to-useful to \\((p-1)/(vm)\\) at \\(v\\times\\) point-to-point communication.",
            "<strong>Zero-Bubble PP</strong> (Qi et al. 2024): splits backward into activation gradients (\\(B\\), critical path) and weight gradients (\\(W\\), no stage dependency), scheduling \\(W\\) into idle bubble slots."
          ]
        },
        {
          "callout": "Pipeline's payoff: communication is <strong>point-to-point</strong> and scales only with boundary activations (\\(b\\,s\\,h\\) per direction per microbatch), not params &mdash; cheap enough to span nodes. Its cost: you need many microbatches (large global batch) to shrink the bubble.",
          "kind": "key"
        },
        {
          "h": "Tensor parallel (width, Megatron)"
        },
        {
          "p": "Megatron-LM pairs a <strong>column-parallel</strong> linear layer (\\(W_{Q,K,V}\\) in attention; up-projection in MLP) with a <strong>row-parallel</strong> linear layer (\\(W_O\\) in attention; down-projection in MLP), summing partial outputs via one all-reduce. In each block, forward has \\(f =\\) identity and \\(g =\\) <strong>all-reduce</strong>; backward swaps them (\\(f =\\) all-reduce, \\(g =\\) identity). That yields <strong>2 all-reduces per Transformer layer in forward + 2 in backward = 4 per layer per step</strong>, moving \\(4 \\times 2\\frac{t-1}{t}\\,b\\,s\\,h = 8\\,b\\,s\\,h\\frac{t-1}{t}\\) activation elements per GPU per layer."
        },
        {
          "callout": "Because those 4 per-layer all-reduces (\\(8\\,b\\,s\\,h\\frac{t-1}{t}\\) elements/GPU) sit on the <em>critical path</em>, tensor parallel only pays off over NVLink: keep it <strong>within a node (\\(\\le 8\\) GPUs)</strong>. Cross-node TP stalls on inter-node bandwidth. Upside: zero pipeline bubble and no large-batch requirement.",
          "kind": "pitfall"
        },
        {
          "h": "Sequence parallel (the activation leftovers)"
        },
        {
          "p": "With BF16 activations and 1-byte dropout masks (Korthikanti et al. 2022), full per-layer activation memory is \\(sbh(34 + 5as/h)\\) <strong>bytes</strong>. TP shards the matmul terms to \\(sbh(10 + 24/t + 5as/(ht))\\) bytes, leaving \\(10\\,sbh\\) bytes replicated across ranks: LayerNorm (4), dropout masks (2), and attention/MLP inputs (4). Because those ops are pointwise over tokens, <strong>sequence parallelism</strong> shards them along the sequence axis &mdash; replacing each TP all-reduce with an <strong>all-gather</strong> (\\(g\\)) before the block and a <strong>reduce-scatter</strong> (\\(\\bar g\\)) after it (reversed in backward) at <em>identical</em> total communication volume. Combined with FlashAttention / selective recomputation (dropping \\(5as/h\\)), per-GPU activation memory falls cleanly to \\(34\\,sbh/t\\) bytes."
        },
        {
          "h": "Context parallel &amp; expert parallel"
        },
        {
          "list": [
            "<strong>Context Parallelism (CP / Ring Attention)</strong>: shards long sequences and KV state across ranks; blocks of keys and values circulate in a ring while each rank accumulates online softmax for its local queries. Unlike SP (which only shards pointwise ops around TP), CP distributes the attention computation itself.",
            "<strong>Expert Parallelism (EP)</strong>: assigns whole MoE experts to distinct ranks and routes tokens via two <code>all-to-all</code> collectives per MoE layer (dispatch to experts, combine back). Preserves large expert GEMMs without slicing them via TP, but requires load balancing and overlap."
          ]
        }
      ]
    },
    {
      "id": "putting-together",
      "title": "3D parallelism & what real models do",
      "blocks": [
        {
          "p": "There is no single winner &mdash; frontier runs <strong>compose</strong> all of these into <em>3D parallelism</em> (data &times; pipeline &times; tensor, plus sequence/expert). Each axis spends a different limited resource: memory, bandwidth, or batch size."
        },
        {
          "table": {
            "head": [
              "Type",
              "What's split",
              "Comm pattern",
              "When to use"
            ],
            "rows": [
              [
                "Data (DDP / ZeRO-1)",
                "the batch",
                "grad all-reduce, 2&times; #params/step",
                "always &mdash; scale throughput; model already fits"
              ],
              [
                "FSDP (ZeRO-3)",
                "batch + params + state",
                "all-gather + reduce-scatter, 3&times; #params",
                "model barely fits; decent bandwidth, no infra change"
              ],
              [
                "Pipeline",
                "layers (depth)",
                "point-to-point activations (b&middot;s&middot;h)",
                "span slow inter-node links; large batch available"
              ],
              [
                "Tensor (+sequence)",
                "matmuls (width)",
                "all-reduce per block (~8&middot;b&middot;s&middot;h)",
                "inside a node over NVLink; small batches OK"
              ]
            ]
          }
        },
        {
          "h": "Rules of thumb (Narayanan et al. 2021)"
        },
        {
          "list": [
            "Tensor-parallel <em>up to</em> the GPUs in a node (typically 8) &mdash; this stays on NVLink.",
            "Pipeline-parallel <em>across</em> nodes to make the model fit (or use ZeRO-3 if bandwidth allows).",
            "Spend remaining GPUs on data parallel.",
            "If the batch is small, gradient-accumulate to trade batch size for communication efficiency."
          ],
          "ordered": true
        },
        {
          "callout": "\\(\\text{TP}=8\\) (exactly one node) is usually optimal; e.g., 64 GPUs &rarr; an \\(8\\times 8\\) tensor&times;pipeline grid. Done carefully, 3D parallelism keeps per-GPU utilization roughly <em>flat</em> as you add machines &mdash; the linear compute scaling we asked for at the start.",
          "kind": "insight"
        },
        {
          "h": "Production configs"
        },
        {
          "table": {
            "head": [
              "Model",
              "Parallelism stack"
            ],
            "rows": [
              [
                "OLMo / Dolma 7B",
                "FSDP only (fits intra-node)"
              ],
              [
                "DeepSeek-V3",
                "ZeRO-1 + pipeline (16) + expert (64-way, across 8 nodes); no tensor parallelism. The earlier DeepSeek LLM used ZeRO-1 + tensor + sequence + pipeline"
              ],
              [
                "Llama 3 405B",
                "staged tensor + pipeline + data (+ context parallel for long ctx)"
              ],
              [
                "Gemma 2 (2/9/27B)",
                "ZeRO-3 + model parallel (TP+SP) + data"
              ]
            ]
          }
        },
        {
          "callout": "At 405B scale, hardware <strong>failures are routine</strong>: Llama 3's report counts 419 unexpected interruptions in a 54-day window, almost 8 a day, with about 78% traced to confirmed or suspected hardware faults. Beyond a point, fault tolerance and checkpointing are as much a part of &ldquo;parallelism&rdquo; as the collectives themselves.",
          "kind": "note"
        },
        {
          "callout": "<strong>Spring 2026 evolution:</strong> Lectures 7 and 8 <strong>swapped formats</strong> — Spring 2026 Lecture 7 became the executable <code>torch.distributed</code> walkthrough (<code>lecture_07.py</code>) while Lecture 8 became the theory slides. Hardware topology also scaled up with <strong>GB200 NVL72</strong>, expanding a single NVLink domain from 8 GPUs to 72 GPUs (NVLink 5.0, 1.8 TB/s per GPU) and shifting the intra-node vs. inter-node cliff.",
          "kind": "connection",
          "title": "Spring 2026 update"
        }
      ]
    }
  ],
  "takeaways": [
    "Multi-GPU training is constrained by the interconnect cliff: H100 NVLink 4.0 delivers 450&nbsp;GB/s unidirectional (900&nbsp;GB/s bidirectional) intra-node vs. 50&nbsp;GB/s per 400&nbsp;Gb/s NDR InfiniBand port inter-node (~9&times; slower).",
    "\\(\\mathrm{AllReduce} = \\mathrm{AllGather} \\circ \\mathrm{ReduceScatter}\\); a ring moves \\(2(n-1)/n \\cdot M\\) bytes per rank in \\(2(n-1)\\) steps, bandwidth-optimal without in-network reduction.",
    "Mixed-precision Adam requires \\(4 + K = 16\\)&nbsp;B/param (2&nbsp;B weights + 2&nbsp;B grads + \\(K = 12\\)&nbsp;B FP32 optimizer state; or \\(K = 8\\)&nbsp;B with BF16 moments). Plain DDP replicates all of it at \\(2\\times\\) #params traffic/step.",
    "ZeRO-1 (\\(4 + K/N\\)) and ZeRO-2 (\\(2 + (2+K)/N\\)) keep traffic at \\(2\\times\\) #params; ZeRO-3 / FSDP (\\((4+K)/N\\)) pays \\(3\\times\\) #params (2 all-gathers + 1 reduce-scatter) and still leaves activations unsharded.",
    "Pipeline cuts depth (point-to-point \\(bsh\\) activations; bubble fraction \\((p-1)/(m+p-1)\\); 1F1B caps activations at \\(O(p)\\); interleaved cuts bubble by \\(v\\) at \\(v\\times\\) comm). Megatron TP cuts width (column then row parallel; 2 all-reduces fwd + 2 bwd = \\(8bsh(t-1)/t\\) elements/layer &rarr; keep intra-node on NVLink).",
    "Sequence parallel replaces each TP all-reduce with all-gather + reduce-scatter at zero extra comm, cutting per-layer activations (with FlashAttention) from \\(sbh(10 + 24/t)\\) to \\(34sbh/t\\) bytes; CP shards long-context attention and EP shards MoE experts via all-to-all.",
    "3D/ND rule of thumb: TP&le;8 intra-node (or EP for MoE), PP across nodes until the model fits, DP for the rest, and CP when sequence length dominates memory."
  ],
  "references": [
    {
      "label": "CS336 Lecture 7 slides — Parallelism Basics (Hashimoto)",
      "url": "https://github.com/stanford-cs336/spring2025-lectures/blob/4eff81bee0a853217209e163936b264f03572b66/nonexecutable/2025%20Lecture%207%20-%20Parallelism%20basics.pdf"
    },
    {
      "label": "Rajbhandari et al. 2020 — ZeRO",
      "url": "https://arxiv.org/abs/1910.02054"
    },
    {
      "label": "Shoeybi et al. 2019 — Megatron-LM (tensor parallel)",
      "url": "https://arxiv.org/abs/1909.08053"
    },
    {
      "label": "Huang et al. 2019 — GPipe (pipeline)",
      "url": "https://arxiv.org/abs/1811.06965"
    },
    {
      "label": "Narayanan et al. 2021 — Efficient large-scale training (PTD-P)",
      "url": "https://arxiv.org/abs/2104.04473"
    },
    {
      "label": "Korthikanti et al. 2022 — Sequence parallelism & activation recomputation",
      "url": "https://arxiv.org/abs/2205.05198"
    },
    {
      "label": "Zhao et al. 2023 — PyTorch FSDP",
      "url": "https://arxiv.org/abs/2304.11277"
    },
    {
      "label": "Llama Team 2024 — The Llama 3 Herd of Models (failure counts, Section 3.3.4)",
      "url": "https://arxiv.org/abs/2407.21783"
    },
    {
      "label": "DeepSeek-AI 2024 — DeepSeek-V3 Technical Report (parallelism, Section 3.2)",
      "url": "https://arxiv.org/abs/2412.19437"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Collectives",
      "q": "Which two collectives, run in order, leave every rank with what an all-reduce would produce?",
      "options": [
        "all-gather, then reduce-scatter",
        "scatter from one rank, then all-gather",
        "reduce-scatter, then all-gather",
        "gather to one rank, then broadcast"
      ],
      "answer": 2,
      "explain": "Reduce-scatter leaves each rank with one reduced slice, and all-gather then gives every rank all the slices. Running all-gather first undoes the idea: the final reduce-scatter leaves each rank with only its own slice. Gather then broadcast copies data without ever reducing it."
    },
    {
      "id": 2,
      "section": "Collectives",
      "q": "A ring all-reduce runs over 8 GPUs on a 4&nbsp;GB gradient buffer. How much data does each GPU send?",
      "options": [
        "3.5 GB",
        "7 GB",
        "8 GB",
        "28 GB"
      ],
      "answer": 1,
      "explain": "Each GPU sends \\(2(n-1)/n\\) times the message: \\(2 \\cdot 7/8 \\cdot 4 = 7\\) GB. One phase alone is 3.5&nbsp;GB, and 8&nbsp;GB is the large-\\(n\\) limit."
    },
    {
      "id": 3,
      "section": "Collectives",
      "q": "Four ranks each hold one shard of a tensor. What does an all-gather leave behind that a plain gather does not?",
      "options": [
        "The four shards summed into one tensor on rank 0",
        "A different one of the four shards on each rank",
        "The four shards summed into one tensor on every rank",
        "The four shards concatenated on every rank"
      ],
      "answer": 3,
      "explain": "The &ldquo;all-&rdquo; prefix means the result lands on every rank; a plain gather leaves it on one. Neither version applies a reduction, so nothing is summed."
    },
    {
      "id": 4,
      "section": "Data parallel",
      "q": "A data-parallel run doubles its per-GPU batch size. What happens to the gradient traffic per step?",
      "options": [
        "It is unchanged, since gradients are parameter-sized.",
        "It doubles, since twice as many examples are averaged.",
        "It halves, since an epoch now takes half as many steps.",
        "It doubles, since the activations are twice as large."
      ],
      "answer": 0,
      "explain": "The all-reduce moves about \\(2\\times\\) #params per step whatever the batch size. Halving the steps per epoch does cut traffic per <em>epoch</em>, which is why large batches amortize communication, but not per step."
    },
    {
      "id": 5,
      "section": "Data parallel",
      "q": "A 10B-parameter model needs 16 bytes/param of training state. Under plain data parallelism on 8 GPUs, how much state sits on each GPU?",
      "options": [
        "20 GB",
        "55 GB",
        "160 GB",
        "1,280 GB"
      ],
      "answer": 2,
      "explain": "Data parallelism replicates everything, so each GPU holds the full \\(10^{10} \\times 16\\) bytes = 160&nbsp;GB. Dividing by 8 (20&nbsp;GB) is what ZeRO-3 achieves; 55&nbsp;GB is ZeRO-1, which shards only 12 of the 16 bytes."
    },
    {
      "id": 6,
      "section": "Data parallel",
      "q": "Parameters and gradients are BF16; the master weights and both Adam moments are FP32. How many bytes of state does each parameter need?",
      "options": [
        "8 bytes",
        "12 bytes",
        "20 bytes",
        "16 bytes"
      ],
      "answer": 3,
      "explain": "\\(2 + 2 + 4 + 4 + 4 = 16\\). Forgetting the master copy gives 12, and counting all five tensors as FP32 gives 20."
    },
    {
      "id": 7,
      "section": "ZeRO",
      "q": "A run on \\(N\\) ranks switches from plain data parallelism to ZeRO-1. What changes?",
      "options": [
        "Per-rank gradients fall to \\(1/N\\); traffic rises to about 3&times; #params.",
        "Per-rank optimizer state falls to \\(1/N\\); traffic stays at about 2&times; #params.",
        "Per-rank optimizer state falls to \\(1/N\\); traffic rises to about 3&times; #params.",
        "Per-rank parameters fall to \\(1/N\\); traffic stays at about 2&times; #params."
      ],
      "answer": 1,
      "explain": "ZeRO-1 replaces the all-reduce with a reduce-scatter of gradients and an all-gather of updated parameters, which is the same traffic. The third parameter-sized transfer appears only in ZeRO-3, where parameters are sharded too."
    },
    {
      "id": 8,
      "section": "ZeRO",
      "q": "A 7B-parameter model trains with ZeRO-3 on many ranks. Roughly how many elements does each rank send per step?",
      "options": [
        "7 billion",
        "14 billion",
        "21 billion",
        "28 billion"
      ],
      "answer": 2,
      "explain": "Parameters are all-gathered twice (forward and backward) and gradients reduce-scattered once: \\(3 \\times 7 = 21\\) billion. Plain data parallelism and ZeRO-1 move 14 billion."
    },
    {
      "id": 9,
      "section": "ZeRO",
      "q": "A ZeRO-3 run fits in memory until the sequence length is doubled. Which tensors does ZeRO-3 leave unsharded on each rank?",
      "options": [
        "Adam moments",
        "master weights",
        "gradient buffers",
        "saved activations"
      ],
      "answer": 3,
      "explain": "ZeRO-3 shards parameters, gradients and optimizer state, none of which depend on sequence length. Activations do, and reducing them takes tensor/sequence parallelism or recomputation."
    },
    {
      "id": 10,
      "section": "Pipeline",
      "q": "A 4-stage pipeline processes 12 equal microbatches. Ignoring communication, what share of the total time is each GPU idle?",
      "options": [
        "20%",
        "25%",
        "33%",
        "75%"
      ],
      "answer": 0,
      "explain": "The run lasts \\(m + p - 1 = 15\\) slots and each GPU works in 12, so 3/15 = 20% is idle. The usual \\((p-1)/m = 25\\%\\) is bubble time relative to useful compute, not to total time; 75% is the figure without microbatches."
    },
    {
      "id": 11,
      "section": "Pipeline",
      "q": "Why does pipeline parallelism tolerate slow inter-node links better than tensor parallelism does?",
      "options": [
        "Stages exchange gradients just once, at the end of each step.",
        "Adjacent stages exchange just their boundary activations.",
        "Each stage holds full parameters, so nothing is all-gathered.",
        "The bubble leaves idle time in which transfers can finish."
      ],
      "answer": 1,
      "explain": "A stage sends one \\(b\\,s\\,h\\) activation tensor point to point per microbatch, while tensor parallelism all-reduces inside every layer. The bubble is idle time caused by waiting for the neighbor; it does not absorb transfer cost."
    },
    {
      "id": 12,
      "section": "Tensor",
      "q": "In a Megatron parallel block, the forward pass has \\(f\\) = identity at the input and \\(g\\) = all-reduce at the output. What are they in the backward pass?",
      "options": [
        "\\(f\\) = all-reduce, \\(g\\) = identity",
        "\\(f\\) = identity, \\(g\\) = all-reduce",
        "\\(f\\) = all-gather, \\(g\\) = identity",
        "\\(f\\) = identity, \\(g\\) = reduce-scatter"
      ],
      "answer": 0,
      "explain": "The input is copied to all ranks in the forward pass, so its gradient is the sum of the ranks' contributions: \\(f\\) becomes an all-reduce. The gradient of a sum passes through unchanged, so \\(g\\) becomes the identity."
    },
    {
      "id": 13,
      "section": "Tensor",
      "q": "Raising tensor parallelism from 8 GPUs in one node to 32 GPUs across four nodes cuts throughput per GPU sharply. What is the main cause?",
      "options": [
        "The pipeline bubble grows with the number of ranks.",
        "Each GPU's share of the batch becomes too small.",
        "Full parameters are now all-gathered at every layer.",
        "All-reduces in every layer now cross slow links."
      ],
      "answer": 3,
      "explain": "Tensor parallelism puts about \\(8\\,b\\,s\\,h\\) of all-reduce traffic per layer on the critical path, so it needs NVLink bandwidth. It splits matrices rather than the batch, and it has no bubble."
    },
    {
      "id": 14,
      "section": "Sequence",
      "q": "Tensor parallelism alone leaves some activations replicated on every rank. Which ones does sequence parallelism then split?",
      "options": [
        "attention scores and softmax outputs",
        "LayerNorm, dropout and block-input activations",
        "hidden activations inside the MLP",
        "query, key and value projections"
      ],
      "answer": 1,
      "explain": "About \\(10\\,b\\,s\\,h\\) bytes per layer stays replicated: LayerNorm (4), dropout masks (2) and the inputs to attention and MLP (4). These operations act on each position independently, so they can be split along the sequence axis. The other activations are already split by tensor parallelism."
    },
    {
      "id": 15,
      "section": "3D",
      "q": "You have 512 GPUs in 8-GPU nodes, and the model needs 16 GPUs' worth of memory. Which layout follows the Narayanan et al. rule of thumb (TP = tensor, PP = pipeline, DP = data)?",
      "options": [
        "TP 8, PP 2, DP 32",
        "TP 16, PP 1, DP 32",
        "TP 2, PP 8, DP 32",
        "TP 8, PP 64, DP 1"
      ],
      "answer": 0,
      "explain": "Use tensor parallelism up to the node size (8), pipeline across nodes until the model fits (\\(8 \\times 2 = 16\\) GPUs), then data parallelism for the remaining factor of 32. TP 16 would push per-layer all-reduces across nodes."
    },
    {
      "id": 16,
      "section": "3D",
      "q": "Which combination does the DeepSeek-V3 report describe for its training run?",
      "options": [
        "8-way tensor, 16-way pipeline and ZeRO-1 data parallelism",
        "64-way expert, 8-way tensor and ZeRO-3 data parallelism",
        "16-way pipeline, 64-way expert and ZeRO-1 data parallelism",
        "16-way tensor, 8-way context and ZeRO-2 data parallelism"
      ],
      "answer": 2,
      "explain": "V3 spreads its experts across 64 ranks on 8 nodes and avoids tensor parallelism, which the report calls costly. Tensor plus sequence, pipeline and ZeRO-1 was the setup of the earlier DeepSeek LLM."
    }
  ]
});
