/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 2,
  "estMinutes": 19,
  "topics": [
    "dtypes",
    "FLOPs",
    "6ND",
    "MFU",
    "memory"
  ],
  "overview": "Lecture 2 builds the core PyTorch training primitives — tensors, dtypes, storage views, FLOPs, autograd, and optimizers — through one discipline: <strong>resource accounting</strong>. Two hard budgets govern every downstream choice: <em>memory</em> (bytes = <code>numel × bytes/element</code>) and <em>compute</em> (the <strong>6ND</strong> training law, MFU, and roofline arithmetic intensity).",
  "sections": [
    {
      "id": "dtypes",
      "title": "Numeric precision: the dtype zoo",
      "blocks": [
        {
          "p": "Everything — parameters, gradients, activations, optimizer state — is stored as floating point, so both memory and speed fall out of the dtype you pick. <code>float32</code> is the scientific-computing default; deep learning tolerates far less precision, and exploiting that is most of the efficiency game."
        },
        {
          "h": "What the bits buy you"
        },
        {
          "p": "A float splits its bits between an <strong>exponent</strong> (dynamic range) and a <strong>mantissa</strong> (precision). fp32 = 1 sign + 8 exponent + 23 mantissa. The two 16-bit formats spend their bits differently, and that single choice is the whole story."
        },
        {
          "table": {
            "head": [
              "dtype",
              "exp / mant",
              "bytes",
              "dynamic range",
              "role"
            ],
            "rows": [
              [
                "float32",
                "8 / 23",
                "4",
                "~1e±38",
                "master copy, default, stable"
              ],
              [
                "float16",
                "5 / 10",
                "2",
                "~6e-5 … 65504 (subnorm ~6e-8)",
                "precise but narrow range → underflow"
              ],
              [
                "bfloat16",
                "8 / 7",
                "2",
                "~1e±38 (= fp32)",
                "training default; range over precision"
              ],
              [
                "fp8 E4M3",
                "4 / 3",
                "1",
                "[-448, 448]",
                "weights / activations matmuls"
              ],
              [
                "fp8 E5M2",
                "5 / 2",
                "1",
                "[-57344, 57344]",
                "gradients (needs more range)"
              ]
            ]
          }
        },
        {
          "callout": "bf16 keeps fp32's <strong>8 exponent bits</strong> (identical dynamic range) and sacrifices mantissa (7 vs fp32's 23). fp16 keeps more mantissa (10) but only 5 exponent bits, so its range is much narrower. For training, range matters more than the last few bits of precision, which is why bf16 displaced fp16 as the default for most large runs.",
          "kind": "insight"
        },
        {
          "code": "x = torch.zeros(4, 8)              # default dtype\nassert x.dtype == torch.float32\nassert x.element_size() == 4       # float32 -> 4 bytes\nassert x.numel() == 4 * 8\nmemory_bytes = x.numel() * x.element_size()   # 128 bytes\n\n# fp16 underflows on tiny magnitudes; bf16 keeps fp32's range\nassert torch.tensor([1e-8], dtype=torch.float16) == 0    # underflow!\nassert torch.tensor([1e-8], dtype=torch.bfloat16) != 0   # survives",
          "lang": "python"
        },
        {
          "callout": "fp16's smallest subnormal is ≈6e-8, so a value like 1e-8 silently rounds to 0. Small gradients vanish and training can become unstable. The classic 2017 mixed-precision recipe fought this with loss scaling; bf16's fp32-like range removes most of that need. The catch: bf16's coarse mantissa means you still keep an fp32 master copy for the optimizer.",
          "kind": "pitfall"
        },
        {
          "p": "<strong>fp8</strong> (Micikevicius et al. 2022) packs into 1 byte in two flavors: E4M3 (range \\([-448, 448]\\), weights/activations) and E5M2 (range \\([-57344, 57344]\\), gradients). H100-class hardware runs fp8 matmuls natively; DeepSeek-V3 trained most GEMMs in fp8. Spring 2026 also notes <strong>nvfp4</strong> (4-bit E2M1 values \\(\\{0, \\pm 0.5, \\pm 1, \\pm 1.5, \\pm 2, \\pm 3, \\pm 4, \\pm 6\\}\\) with per-block scale factors, used in Nemotron 3 Super). Lower precision cuts memory and accelerates matmuls at the cost of numerical stability — managed via mixed precision."
        }
      ]
    },
    {
      "id": "memory-views",
      "title": "What a tensor is, and what it costs",
      "blocks": [
        {
          "p": "Memory accounting is mechanical: a tensor's footprint is its element count times its dtype size. The autograd graph adds to the total only through the activation tensors it keeps alive for the backward pass, and those are counted the same way."
        },
        {
          "math": "\\text{bytes} = \\text{numel} \\times \\text{(bytes/element)}"
        },
        {
          "p": "Scale intuition: one feed-forward matrix in GPT-3 is \\((4 \\cdot 12288,\\, 12288)\\) — about \\(6.0\\times10^{8}\\) params, so <strong>2.25 GiB</strong> (<strong>2.42 GB</strong> decimal) in fp32. <em>One</em> matrix. This is why dtype choice and sharding aren't optional at scale."
        },
        {
          "h": "Views are free; copies are not"
        },
        {
          "p": "A PyTorch tensor is a pointer into a flat storage buffer plus metadata — <code>shape</code> and <code>stride</code> — describing how to index it. Many ops (slicing, <code>transpose</code>, <code>view</code>) just hand back a new view over the <em>same</em> storage, so there's no copy and mutations alias. But <code>transpose</code> yields non-contiguous strides, and a later <code>.view()</code> then fails until you call <code>.contiguous()</code> — which finally copies."
        },
        {
          "code": "x = torch.tensor([[1., 2, 3], [4, 5, 6]])\ny = x.transpose(1, 0)            # a VIEW: shares storage, no copy\nx[0, 0] = 100                    # mutating x also mutates y (aliasing)\nassert y[0, 0] == 100\nassert not y.is_contiguous()     # transpose breaks contiguity\ny.view(2, 3)                     # RuntimeError: size / stride incompatible\ny = x.transpose(1, 0).contiguous().view(2, 3)   # force a copy first",
          "lang": "python"
        },
        {
          "callout": "This is why <code>.contiguous()</code>, <code>reshape</code> vs <code>view</code>, and memory-format choices show up in profilers: a stray copy of a big activation tensor is real bytes and real bandwidth. Views cost nothing; copies cost both memory <em>and</em> compute.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "flops",
      "title": "Counting compute: FLOPs",
      "blocks": [
        {
          "p": "<strong>FLOPs</strong> (floating-point operations — a count of work done) and <strong>FLOP/s</strong> (operations per second — hardware speed) are pronounced the same and constantly confused. Anchor your intuition: GPT-3 took ≈\\(3.14\\times10^{23}\\) FLOPs, GPT-4 is speculated at ≈\\(2\\times10^{25}\\), and the (now-revoked) US reporting threshold was \\(10^{26}\\)."
        },
        {
          "h": "Matmul dominates"
        },
        {
          "p": "For \\(A_{m\\times k} B_{k\\times n}\\), each of the \\(m\\cdot n\\) outputs is a length-\\(k\\) dot product = \\(k\\) multiplies + \\(k\\) adds. Everything else (elementwise ops, adds, norms) is \\(O(\\text{numel})\\) and asymptotically free next to matmul on large matrices."
        },
        {
          "math": "\\text{FLOPs}\\big(A_{m\\times k}\\,B_{k\\times n}\\big) = 2\\,m\\,n\\,k"
        },
        {
          "code": "B, D, K = 16384, 32768, 8192     # tokens, in-dim, out-dim\nx = torch.ones(B, D, device='cuda')\nw = torch.randn(D, K, device='cuda')\ny = x @ w                        # one multiply + one add per (i, j, k)\nnum_flops = 2 * B * D * K        # = 2 * tokens * params\nmfu = (num_flops / elapsed_s) / promised_flop_per_sec",
          "lang": "python"
        },
        {
          "callout": "For a linear layer \\(y = xW\\) with \\(x\\) of shape (tokens, \\(D\\)) and \\(W\\) of shape \\((D, K)\\): FLOPs \\(= 2 \\cdot \\text{tokens} \\cdot (D K) = 2 \\cdot (\\#\\text{tokens}) \\cdot (\\#\\text{params})\\). So the forward pass is ≈\\(2ND\\) — the seed of the entire 6ND law, and it generalizes to Transformers to first order.",
          "kind": "key"
        },
        {
          "callout": "That first-order story is exactly why \\(6ND\\) omits attention's \\(QK^\\top\\) and (softmax)\\(\\cdot V\\) — those scale with sequence length <em>squared</em>, not with params. Fine for modest context, an undercount for long context. (FlashAttention does not remove these FLOPs; it cuts the memory traffic they cause.)",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "six-nd",
      "title": "Forward, backward, and the 6ND rule",
      "blocks": [
        {
          "p": "The forward pass is one matmul per weight; the backward pass is two. That asymmetry is the whole derivation of \\(6ND\\) — no magic constant."
        },
        {
          "p": "For a hidden layer \\(h_{\\text{out}} = h_{\\text{in}} W\\), backprop needs two matmuls of the same size as the forward: \\(\\partial L/\\partial W = h_{\\text{in}}^\\top (\\partial L/\\partial h_{\\text{out}})\\) to <em>update the weight</em>, and \\(\\partial L/\\partial h_{\\text{in}} = (\\partial L/\\partial h_{\\text{out}}) W^\\top\\) to <em>relay the gradient</em> to the previous layer. Two matmuls vs the forward's one → \\(4ND\\) vs \\(2ND\\)."
        },
        {
          "code": "# x --w1--> h1 --w2--> h2 -> loss      (params = D*D + D*K)\nfwd = 2*B*D*D + 2*B*D*K                  # = 2 * tokens * params\n\n# backward needs TWO matmuls per weight matrix:\n#   w2.grad = h1.T @ h2.grad    -> 2*B*D*K   (gradient wrt the weight)\n#   h1.grad = h2.grad @ w2.T    -> 2*B*D*K   (gradient relayed to input)\nbwd = (2+2)*B*D*K + (2+2)*B*D*D           # = 4 * tokens * params\n\ntotal = fwd + bwd                        # = 6 * tokens * params  (6ND)",
          "lang": "python"
        },
        {
          "table": {
            "head": [
              "Pass",
              "matmuls / weight",
              "FLOPs"
            ],
            "rows": [
              [
                "Forward",
                "1",
                "\\(2ND\\)"
              ],
              [
                "Backward",
                "2 (weight grad + input grad)",
                "\\(4ND\\)"
              ],
              [
                "Total",
                "3",
                "\\(6ND\\)"
              ]
            ]
          }
        },
        {
          "math": "C_{\\text{train}} \\approx 6ND \\qquad\\qquad C_{\\text{infer}} \\approx 2N \\;\\text{ per token}"
        },
        {
          "callout": "Inference is forward-only — no backward, no optimizer — so ≈\\(2N\\) FLOPs per token. Training a token (~\\(6N\\)) costs ~3× an inference forward. Yet globally, aggregate inference can still dwarf the one-time training cost because it runs forever (the Lecture 1 point).",
          "kind": "insight"
        },
        {
          "callout": "\\(6ND\\) counts parameter matmuls only. It omits attention's quadratic \\(QK^\\top\\) and softmax\\(\\cdot V\\) terms, norms, and activation recomputation (full activation checkpointing adds ~\\(2ND\\), pushing training toward \\(8ND\\)), while also not strictly being a lower bound because \\(N\\) includes input embeddings (lookups, not matmuls). Treat \\(6ND\\) as a first-order estimate that typically undercounts long-context Transformers.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "mfu",
      "title": "MFU and wall-clock estimates",
      "blocks": [
        {
          "p": "Peak FLOP/s depends on both hardware <em>and</em> dtype, and real kernels never reach peak. The ratio of what you actually sustain to that peak is <strong>Model FLOPs Utilization (MFU)</strong> — the single number that converts a FLOP count into a calendar."
        },
        {
          "table": {
            "head": [
              "Hardware",
              "float32",
              "bf16/fp16 (dense)",
              "vendor headline"
            ],
            "rows": [
              [
                "A100 (SXM)",
                "19.5 TFLOP/s",
                "312 TFLOP/s",
                "312 dense / 624 sparse"
              ],
              [
                "H100 (SXM)",
                "67 TFLOP/s",
                "989.5 TFLOP/s",
                "989.5 dense / 1979 sparse"
              ]
            ]
          }
        },
        {
          "callout": "Vendor headlines often quote the <strong>sparse</strong> (2:4) number: H100's famous 1979 TFLOP/s bf16 is sparse — dense is half (989.5). Divide a dense workload's FLOP/s by the sparse peak and the reported MFU is half its true value. Also note bf16 ≫ fp32 throughput (≈15× on H100), which is half the reason to train in bf16.",
          "kind": "pitfall"
        },
        {
          "p": "MFU = achieved FLOP/s ÷ peak FLOP/s, where “achieved” is the model's own FLOPs (forward + backward, about \\(6ND\\)) divided by wall-clock time. Communication and overhead add time but no model FLOPs, so they lower MFU. Large-batch, matmul-bound training reaches ~0.4–0.5; >0.5 is excellent. Small models, long context, or comms-heavy parallelism drag it to ~0.2–0.3. MFU cannot exceed 1."
        },
        {
          "math": "\\text{MFU} = \\frac{\\text{achieved FLOP/s}}{\\text{peak FLOP/s}}"
        },
        {
          "math": "T_{\\text{train}} \\approx \\frac{6ND}{n_{\\text{gpu}} \\times \\text{peak FLOP/s} \\times \\text{MFU}}"
        },
        {
          "code": "total_flops = 6 * 70e9 * 15e12           # 6ND = 6.3e24 FLOPs\nh100_bf16   = 1979e12 / 2                # dense; 1979 is the 2:4 sparse number\nthroughput  = 1024 * h100_bf16 * 0.5     # 1024 GPUs, MFU = 0.5\ndays = total_flops / throughput / 86400  # ~144 days (~5 months)",
          "lang": "python"
        },
        {
          "callout": "Worked example: a 70B model on 15T tokens is \\(6 \\cdot 70\\text{e}9 \\cdot 15\\text{e}12 = 6.3\\times10^{24}\\) FLOPs. On 1024 H100s at 989.5 TFLOP/s × 0.5 MFU ≈ \\(5.07\\times10^{17}\\) FLOP/s, that's ≈144 days. Doubling \\(N\\) or \\(D\\) doubles the bill; halving MFU doubles the time. Always run this before requesting a cluster.",
          "kind": "insight"
        },
        {
          "h": "Roofline &amp; arithmetic intensity (Spring 2026)"
        },
        {
          "p": "Why does MFU fall below 1 even with zero communication? Compare an op's <strong>arithmetic intensity</strong> (FLOPs / bytes moved from HBM) against the hardware's <strong>accelerator intensity</strong> (ridge point = peak FLOP/s ÷ HBM bandwidth). On H100 SXM bf16 dense: \\(989.5\\text{ TFLOP/s} / 3.35\\text{ TB/s} \\approx \\mathbf{295.4\\text{ FLOP/byte}}\\). Under the roofline bound, \\(\\text{MFU} \\le \\min(1,\\, \\text{AI}/\\text{ridge})\\)."
        },
        {
          "callout": "<strong>Memory-bound vs. compute-bound (H100 bf16, ridge ≈ 295.4 FLOP/byte):</strong> elementwise ops (ReLU = 0.25, GeLU ≈ 5.0 FLOP/byte), dot products (~0.50), and matrix-vector products (~1.00 — autoregressive decode!) sit far below the ridge and are HBM-bandwidth-bound. Large square bf16 matmuls have \\(\\text{AI} = (2n-1)/6 \\approx n/3\\), crossing into compute-bound at \\(n \\approx 886\\) (e.g., \\(n = 1024 \\implies 341.2\\) FLOP/byte). Because ReLU and GeLU are both bandwidth-bound, ReLU is not faster than GeLU in isolation.",
          "kind": "key"
        }
      ]
    },
    {
      "id": "train-memory",
      "title": "The training memory budget",
      "blocks": [
        {
          "p": "Inference needs roughly the weights plus a KV cache. Training needs weights + gradients + optimizer state + every activation retained for the backward pass — which is why training memory <strong>≫</strong> inference memory for the same model."
        },
        {
          "table": {
            "head": [
              "Component",
              "fp32 naive",
              "mixed precision"
            ],
            "rows": [
              [
                "Parameters",
                "4",
                "2 (bf16)"
              ],
              [
                "Gradients",
                "4",
                "2 (bf16)"
              ],
              [
                "Adam m (1st moment)",
                "4",
                "4 (fp32)"
              ],
              [
                "Adam v (2nd moment)",
                "4",
                "4 (fp32)"
              ],
              [
                "fp32 master copy",
                "—",
                "4"
              ],
              [
                "Total (no activations)",
                "16 B/param",
                "16 B/param"
              ]
            ]
          }
        },
        {
          "callout": "Both columns total <strong>16 bytes/param</strong> — mixed precision does <em>not</em> cut steady-state memory; the fp32 master + Adam moments dominate either way (Rajbhandari et al. 2019). What bf16/fp8 buy is faster matmuls and smaller activations (2 or 1 bytes per element instead of 4). To shrink the per-GPU parameter and optimizer state, use <strong>sharding</strong> (ZeRO / FSDP); to shrink activations further, use <strong>activation checkpointing</strong>. (The Spring 2026 lecture skips the fp32 master copy and counts 12 bytes/param.)",
          "kind": "insight"
        },
        {
          "code": "num_parameters       = (D*D*num_layers) + D\nnum_gradients        = num_parameters\nnum_optimizer_states = 2 * num_parameters      # Adam: m and v\nnum_activations      = B * D * num_layers       # batch x dim x layers\n\n# naive float32: 4 bytes each\ntotal_bytes = 4 * (num_parameters + num_gradients +\n                   num_optimizer_states + num_activations)",
          "lang": "python"
        },
        {
          "p": "Activations are the wildcard: they scale with <em>batch × seq_len × layers × hidden</em>, independent of parameter count, and cause long-context or large-batch OOMs. Two levers shrink activation memory without changing optimization semantics: (1) <strong>Gradient accumulation</strong> splits global batch \\(B\\) into micro-batches of size \\(b\\), accumulating <code>.grad</code> across \\(B/b\\) steps before stepping/zeroing (cutting peak activations by \\(B/b\\times\\)). (2) <strong>Activation checkpointing</strong> (rematerialization) discards intermediate activations in forward and recomputes them in backward: storing all \\(L\\) layers costs \\(O(L)\\) memory / 0 recompute; storing none costs \\(O(1)\\) memory / \\(O(L^2)\\) recompute; checkpointing every \\(\\sqrt{L}\\) layers achieves <strong>\\(O(\\sqrt{L})\\) activation memory</strong> with <strong>\\(O(L)\\) recomputation</strong> (~1 extra forward pass, \\(6ND \\to 8ND\\))."
        },
        {
          "callout": "Napkin cap: on 8×H100 (80 GB each = 640 GB) with naive fp32 Adam at 16 bytes/param, the largest trainable model is \\(640\\text{e}9 / 16 = 40\\)B params, <em>before</em> activations. This assumes the state is sharded evenly across the 8 GPUs (FSDP / ZeRO). Plain data parallelism keeps a full copy on every GPU, so its limit is \\(80\\text{e}9 / 16 = 5\\)B.",
          "kind": "key"
        },
        {
          "p": "The mixed-precision recipe ties it together: keep params/grads in bf16 for fast matmuls, an fp32 master copy + fp32 moments for stable optimizer updates, and fp8 for the linear-layer GEMMs on H100-class hardware. Precision, memory and speed are tied together, so check all three whenever you change a dtype."
        }
      ]
    }
  ],
  "takeaways": [
    "<code>bytes = numel × bytes/element</code>: fp32 = 4 B, fp16/bf16 = 2 B, fp8 = 1 B, nvfp4 = 0.5 B (+ block scales).",
    "bf16 keeps fp32's 8 exponent bits (identical \\(\\sim 10^{\\pm 38}\\) range) with 7 mantissa bits, eliminating fp16's gradient underflow (<code>1e-8</code> rounds to 0 in fp16, survives in bf16).",
    "Matmul \\(A_{m\\times k}B_{k\\times n}\\) costs \\(2mnk\\) FLOPs; linear forward is \\(2ND\\), backward is \\(4ND\\) (weight grad + input grad), training \\(\\approx 6ND\\), KV-cached inference \\(\\approx 2N\\)/token.",
    "H100 SXM bf16 dense peak is 989.5 TFLOP/s (half the 1979 sparse headline) with 3.35 TB/s HBM → ridge point <strong>~295.4 FLOP/byte</strong>. Elementwise ops and decode matvecs are memory-bound; large matmuls (\\(n \\gtrsim 886\\)) are compute-bound. \\(T \\approx 6ND / (n_{\\text{gpu}} \\cdot \\text{peak} \\cdot \\text{MFU})\\).",
    "Steady-state AdamW memory is <strong>16 B/param</strong> in both fp32 and mixed precision with an fp32 master copy (2+2+4+8); mixed precision speeds matmuls and halves activations, while ZeRO/FSDP shards per-GPU state (S2026 napkin math omits the master copy: 12 B/param).",
    "Activation memory scales with batch × seq × layers × hidden: cut it via gradient accumulation (\\(B/b\\times\\) smaller) and activation checkpointing (every \\(\\sqrt{L}\\) layers → \\(O(\\sqrt{L})\\) memory, \\(6ND \\to 8ND\\) compute).",
    "PyTorch tensors are pointer + stride metadata: views (slicing, <code>transpose</code>) share storage for free, while <code>.contiguous()</code> allocates and copies."
  ],
  "references": [
    {
      "label": "CS336 Lecture 2 trace, Spring 2025 (Percy Liang)",
      "url": "https://cs336.stanford.edu/spring2025-lectures/?trace=var/traces/lecture_02.json"
    },
    {
      "label": "Micikevicius et al. 2017 — Mixed Precision Training",
      "url": "https://arxiv.org/abs/1710.03740"
    },
    {
      "label": "Micikevicius et al. 2022 — FP8 Formats for Deep Learning",
      "url": "https://arxiv.org/abs/2209.05433"
    },
    {
      "label": "Rajbhandari et al. 2019 — ZeRO (16 bytes/param)",
      "url": "https://arxiv.org/abs/1910.02054"
    },
    {
      "label": "Kaplan et al. 2020 — Scaling laws (6ND)",
      "url": "https://arxiv.org/abs/2001.08361"
    },
    {
      "label": "Korthikanti et al. 2022 — Reducing Activation Recomputation",
      "url": "https://arxiv.org/abs/2205.05198"
    },
    {
      "label": "Casson 2023 — Transformer FLOPs accounting",
      "url": "https://www.adamcasson.com/posts/transformer-flops"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "dtypes",
      "q": "How much memory do the weights of a 70B-parameter model take in bf16?",
      "options": [
        "70 GB",
        "140 GB",
        "280 GB",
        "560 GB"
      ],
      "answer": 1,
      "explain": "bf16 uses 2 bytes per element: 70e9 × 2 = 140 GB. 70 GB is fp8, 280 GB is fp32, and 560 GB would be fp64."
    },
    {
      "id": 2,
      "section": "dtypes",
      "q": "You switch a training run from fp16 to bf16. What happens to the numbers you can represent?",
      "options": [
        "Wider range, finer precision",
        "Narrower range, finer precision",
        "Same range, coarser precision",
        "Wider range, coarser precision"
      ],
      "answer": 3,
      "explain": "Both formats use 16 bits. bf16 has 8 exponent and 7 mantissa bits, fp16 has 5 and 10, so bf16 gains range (the same as fp32) and loses precision."
    },
    {
      "id": 3,
      "section": "dtypes",
      "q": "Which value becomes 0 when stored in fp16 but stays nonzero in bf16?",
      "options": [
        "1e-8",
        "1e-4",
        "1e-50",
        "1e5"
      ],
      "answer": 0,
      "explain": "fp16's smallest positive value is about 6e-8, so 1e-8 underflows, while bf16 reaches about 1e-38 even without subnormals. 1e-50 underflows in both, 1e-4 survives in both, and 1e5 overflows fp16 to infinity."
    },
    {
      "id": 4,
      "section": "memory",
      "q": "A GPT-3 feed-forward matrix has shape (4·12288, 12288). How much memory does it take in fp32?",
      "options": [
        "0.56 GiB",
        "1.13 GiB",
        "2.25 GiB",
        "4.50 GiB"
      ],
      "answer": 2,
      "explain": "49152 × 12288 = 603,979,776 elements; × 4 bytes = 2,415,919,104 bytes = 2.25 GiB (2.42 GB). 0.56 GiB is 1 byte per element, and 1.13 GiB is a 2-byte format."
    },
    {
      "id": 5,
      "section": "compute",
      "q": "A is 1000 × 200 and B is 200 × 50. About how many FLOPs does the product AB take?",
      "options": [
        "1 × 10⁵",
        "1 × 10⁷",
        "2 × 10⁷",
        "8 × 10⁷"
      ],
      "answer": 2,
      "explain": "FLOPs = 2mnk = 2 × 1000 × 50 × 200 = 2 × 10⁷. Dropping the factor 2 (counting multiplies but not adds) gives 10⁷."
    },
    {
      "id": 6,
      "section": "compute",
      "q": "A linear layer has a square weight matrix of size D × D. You double both D and the number of input tokens. By what factor do the forward FLOPs grow?",
      "options": [
        "2×",
        "4×",
        "8×",
        "16×"
      ],
      "answer": 2,
      "explain": "Forward FLOPs = 2 · tokens · D². Doubling D gives 4× and doubling the tokens gives another 2×, so 8× in total."
    },
    {
      "id": 7,
      "section": "6ND",
      "q": "For y = xW with x of shape (B, D) and W of shape (D, K), which matmul in the backward pass gives the gradient that is passed on to the previous layer?",
      "options": [
        "\\((\\partial L/\\partial y)\\,W^\\top\\)",
        "\\(x^\\top(\\partial L/\\partial y)\\)",
        "\\((\\partial L/\\partial y)\\,W\\)",
        "\\(x^\\top (x\\,W)\\)"
      ],
      "answer": 0,
      "explain": "∂L/∂x must have shape (B, D), and (B, K) × (K, D) gives it. The product xᵀ(∂L/∂y) is the gradient for W itself. Each costs as much as the forward matmul, which is why backward is 4ND and forward 2ND."
    },
    {
      "id": 8,
      "section": "6ND",
      "q": "Full activation checkpointing reruns the forward pass during backward. About how many FLOPs does training then take?",
      "options": [
        "6ND",
        "8ND",
        "10ND",
        "12ND"
      ],
      "answer": 1,
      "explain": "Forward 2ND + recomputed forward 2ND + backward 4ND = 8ND. 6ND is the cost without recomputation; the gradient matmuls themselves are not repeated."
    },
    {
      "id": 9,
      "section": "6ND",
      "q": "A 7B-parameter model generates 1,000 tokens using a KV cache. About how many FLOPs does the generation take?",
      "options": [
        "7.0 × 10¹²",
        "1.4 × 10¹³",
        "4.2 × 10¹³",
        "1.4 × 10¹⁶"
      ],
      "answer": 1,
      "explain": "Inference costs about 2N per token: 2 × 7e9 × 1000 = 1.4 × 10¹³. 4.2 × 10¹³ uses the training cost of 6N per token, and 7 × 10¹² drops the factor 2."
    },
    {
      "id": 10,
      "section": "MFU",
      "q": "In a training run the GPUs spend 30% of each step waiting for communication. How does this show up in MFU?",
      "options": [
        "MFU rises, because fewer FLOPs are needed per second",
        "MFU is unchanged, because waiting performs no FLOPs",
        "MFU falls, because the transfers count as extra FLOPs",
        "MFU falls, because the same FLOPs take more time"
      ],
      "answer": 3,
      "explain": "MFU = (model FLOPs ÷ wall-clock time) ÷ peak. Waiting lengthens the time and leaves the model FLOPs unchanged, so the ratio drops. Transfers do not enter the FLOP count."
    },
    {
      "id": 11,
      "section": "MFU",
      "q": "A team trains in bf16 on H100s, sustains 490 TFLOP/s per GPU, and reports an MFU of 0.25. How should you read the number?",
      "options": [
        "They used the sparse peak, so the MFU is really about 0.50",
        "They left out the backward pass, so it is really about 0.75",
        "They used the fp32 peak, so the MFU is really about 0.02",
        "They made no mistake, so the kernels are really that slow"
      ],
      "answer": 0,
      "explain": "490 / 1979 ≈ 0.25, but 1979 TFLOP/s assumes 2:4 sparsity. Against the dense peak, 490 / 989.5 ≈ 0.50, a very good MFU for large-scale training."
    },
    {
      "id": 12,
      "section": "MFU",
      "q": "A run takes 120 days on 512 GPUs at MFU 0.5. On 1024 GPUs of the same type, MFU drops to 0.4. How long does it take?",
      "options": [
        "48 days",
        "60 days",
        "75 days",
        "150 days"
      ],
      "answer": 2,
      "explain": "Time = 6ND ÷ (n_gpu × peak × MFU), so 120 × (512/1024) × (0.5/0.4) = 75 days. 60 ignores the MFU drop, and 48 applies it in the wrong direction."
    },
    {
      "id": 13,
      "section": "memory",
      "q": "You train with fp32 Adam and plain data parallelism on 8 GPUs with 80 GB each, so every GPU holds the full training state. What is the largest model that fits, ignoring activations?",
      "options": [
        "40B parameters",
        "20B parameters",
        "10B parameters",
        "5B parameters"
      ],
      "answer": 3,
      "explain": "Parameters, gradients, m and v take 4 × 4 = 16 bytes per parameter, and 80 GB / 16 = 5B. 40B needs the state sharded evenly across all 640 GB; 20B counts the weights alone."
    },
    {
      "id": 14,
      "section": "memory",
      "q": "Which part of training memory grows with batch size and sequence length, not just with the number of parameters?",
      "options": [
        "The moments kept by the Adam optimizer",
        "The activations kept for the backward pass",
        "The gradients kept for each weight matrix",
        "The master weights kept in fp32"
      ],
      "answer": 1,
      "explain": "Activations scale with batch × sequence × layers × hidden size. Gradients, Adam moments and master weights are one value per parameter each, whatever the batch."
    },
    {
      "id": 15,
      "section": "memory",
      "q": "You move from fp32 Adam to bf16 weights and gradients, with an fp32 master copy and fp32 moments. What happens to memory per parameter, ignoring activations?",
      "options": [
        "It falls to 8 bytes",
        "It falls to 12 bytes",
        "It stays at 16 bytes",
        "It rises to 20 bytes"
      ],
      "answer": 2,
      "explain": "2 (weights) + 2 (gradients) + 4 (master) + 4 + 4 (moments) = 16, the same as 4 × 4 in fp32. The gains are faster matmuls and smaller activations. 12 is what you get without the master copy."
    },
    {
      "id": 16,
      "section": "views",
      "q": "After <code>y = x.transpose(0, 1)</code>, <code>y.view(2, 3)</code> fails but <code>y.contiguous().view(2, 3)</code> works. What does <code>contiguous()</code> do here?",
      "options": [
        "It copies the data into a new buffer, laid out in y's order",
        "It gives y new strides over the buffer it shares with x",
        "It marks y as contiguous, so that view skips its check",
        "It reorders the shared buffer in place, for both x and y"
      ],
      "answer": 0,
      "explain": "transpose only swaps strides, so y shares x's buffer in an order that view cannot describe as shape (2, 3). contiguous() allocates and copies, so it costs memory and bandwidth, and later changes to x no longer reach the result."
    }
  ]
});
