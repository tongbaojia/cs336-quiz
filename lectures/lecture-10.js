/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 10,
  "estMinutes": 20,
  "topics": [
    "KV cache",
    "arithmetic intensity",
    "speculative decoding",
    "GQA/MLA",
    "quantization"
  ],
  "overview": "Training compute is paid once; inference compute is paid on every served token, evaluation, reasoning trace, and RL rollout. This lecture derives <strong>why autoregressive decode is HBM-bandwidth-bound</strong> from arithmetic intensity (against the H100's ~295 FLOP/byte ridge point), then covers the optimization stack: KV-cache compression (GQA, MQA, MLA, CLA, local), serving systems (continuous batching, selective batching, PagedAttention), lossless speculative decoding, and lossy model compression (quantization, pruning, distillation).",
  "sections": [
    {
      "id": "why-inference",
      "title": "Why inference is the real bill",
      "blocks": [
        {
          "p": "<strong>Inference</strong>: given a fixed model, generate responses to prompts. Training is a one-time cost; inference is paid on every token of every request, so it shows up everywhere:"
        },
        {
          "list": [
            "<strong>Actual use</strong>: chatbots, code completion, batch data processing",
            "<strong>Evaluation</strong>: every benchmark run is inference",
            "<strong>Test-time compute</strong>: reasoning / <em>thinking</em> spends far more inference per query",
            "<strong>RL training</strong>: sample rollouts, then score them — inference sits inside the training loop"
          ]
        },
        {
          "callout": "For a heavily used model, <strong>cumulative inference compute overtakes one-time training compute</strong>. S2025 cites OpenAI at ~100B <em>words</em>/day (Feb 2024) and Cursor at ~1B accepted lines of code/day. S2026 contrasts OpenAI's ~8.6T tokens/day with DeepSeek-V4's 32T training tokens: ~3.7 days of raw token volume, or ~11 days of compute once training's ~3&times; FLOPs/token from the backward pass (\\(6N\\) vs \\(2N\\)) is included. Low-traffic models never hit that crossover.",
          "kind": "key"
        },
        {
          "h": "Metrics that matter"
        },
        {
          "table": {
            "head": [
              "Metric",
              "What it measures",
              "Matters for"
            ],
            "rows": [
              [
                "TTFT (time-to-first-token)",
                "delay before the first generated token; &asymp; prefill time",
                "interactive UX"
              ],
              [
                "Latency (s/token)",
                "how fast tokens stream after the first",
                "interactive UX"
              ],
              [
                "Throughput (tokens/s)",
                "total tokens/s across all requests",
                "batch jobs, cost/token"
              ]
            ]
          }
        },
        {
          "p": "The asymmetry vs training: supervised training sees all target tokens up front and pushes the whole sequence through one big matmul. Generation is autoregressive — token \\(t{+}1\\) needs token \\(t\\) — so you cannot parallelize across time, and keeping the hardware busy is genuinely hard."
        },
        {
          "callout": "Everything below follows from one fact: a matrix-vector product (decode, batch 1) reads the entire weight matrix and does only about one FLOP per byte read. The arithmetic units sit idle waiting on memory. So each technique below either moves fewer bytes or gets more work out of every byte moved.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "arithmetic-intensity",
      "title": "Arithmetic intensity: the one number",
      "blocks": [
        {
          "p": "<strong>Arithmetic intensity</strong> = FLOPs performed per byte moved from HBM. Compare it to the accelerator's own FLOP/byte ratio (the roofline <em>ridge point</em>): above it you are compute-bound (good), below it memory-bound (bad). Work the canonical matmul \\(X\\,(B{\\times}D) \\cdot W\\,(D{\\times}F)\\):"
        },
        {
          "code": "# Arithmetic intensity of a matmul:  X (B x D) @ W (D x F)\nflops = 2*B*D*F                      # D multiply-adds per output element\nbytes = 2*B*D + 2*D*F + 2*B*F        # read X, read W, write Y (bf16 = 2 B/elt)\nintensity = flops / bytes            # FLOPs per byte off HBM\n# B << D, F  =>  intensity -> B\n# H100: 989e12 FLOP/s / 3.35e12 B/s ~= 295  (roofline ridge point)\n# compute-bound iff intensity > 295  =>  need batch B >~ 295",
          "lang": "python"
        },
        {
          "math": "\\text{intensity} = \\frac{2BDF}{2BD + 2DF + 2BF} \\;\\longrightarrow\\; B \\quad (B \\ll D, F)"
        },
        {
          "p": "An H100 does \\(\\approx 989\\) TFLOP/s (bf16) against \\(\\approx 3.35\\) TB/s of HBM bandwidth, so its ridge point is \\(\\approx 295\\) FLOPs/byte. You are compute-bound only when intensity \\(> 295\\), i.e. effective batch \\(B \\gtrsim 295\\). At \\(B{=}1\\) — a matrix-vector product — intensity is \\(1\\): you read a whole \\(D{\\times}F\\) matrix to do \\(2DF\\) FLOPs. <strong>That is exactly what decode does.</strong>"
        },
        {
          "callout": "The ridge point (\\(\\approx 295\\)) is why 'just raise the batch' is the first serving lever: below it the limit is HBM bandwidth, not FLOPs. The catch (next section): batching does not raise the intensity of attention.",
          "kind": "insight"
        },
        {
          "callout": "intensity \\(\\to B\\) holds only while \\(B \\ll D, F\\). Push \\(B\\) too high and the approximation breaks (and you run out of memory long before that) — the throughput win saturates well short of the asymptote.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "prefill-decode",
      "title": "Two phases: prefill vs decode",
      "blocks": [
        {
          "p": "Naive generation re-feeds the full history every step: producing \\(T\\) tokens costs \\(O(T^3)\\) FLOPs (each forward pass is \\(O(T^2)\\)). Storing past keys/values — the <strong>KV cache</strong> — removes that redundant recompute and splits inference into two phases with opposite characteristics."
        },
        {
          "p": "<strong>Prefill</strong> encodes the whole \\(S\\)-token prompt at once, in parallel, like training: one big matmul, compute-bound, and it sets TTFT. <strong>Decode</strong> then generates one token at a time (\\(T{=}1\\)), strictly sequential and memory-bound. Splitting FLOPs/bytes into MLP and attention makes the asymmetry precise."
        },
        {
          "p": "<strong>MLP</strong> intensity \\(\\approx B\\,T\\) (weights are shared across the batch), so decode (\\(T{=}1\\)) gives intensity \\(B\\) — you need many concurrent requests. <strong>Attention</strong> intensity (for MHA) is \\(ST/(S{+}T)\\): prefill (\\(T{=}S\\)) gives \\(S/2\\), which clears the H100 ridge point once the prompt passes roughly 590 tokens (causal masking halves prefill FLOPs to \\(S/4\\)); decode (\\(T{=}1\\)) gives \\(S/(S{+}1) < 1\\), which never does. Under GQA with group size \\(G = N/K\\), decode attention intensity rises to \\(S/(1{+}S/G) < G\\) — still far below 295."
        },
        {
          "math": "I_{\\text{attn}} = \\frac{ST}{S+T} \\;\\Longrightarrow\\; \\underbrace{\\tfrac{S}{2}}_{\\text{prefill: } T=S} \\;\\gg\\; \\underbrace{\\tfrac{S}{S+1} < 1}_{\\text{decode: } T=1}"
        },
        {
          "callout": "Batching raises MLP intensity (to \\(B\\)) but does <strong>nothing</strong> for decode attention: its intensity stays just below \\(1\\), with no \\(B\\) dependence. Why: every sequence shares the same MLP weights (reused \\(B\\) times), but every sequence owns its KV cache, so \\(Q, K, V\\) all scale with \\(B\\) and there is no reuse to amortize. This is the structural reason decode attention is pinned memory-bound.",
          "kind": "insight"
        },
        {
          "table": {
            "head": [
              "",
              "Prefill",
              "Decode"
            ],
            "rows": [
              [
                "Input per step",
                "whole prompt, S tokens at once",
                "one token (T = 1)"
              ],
              [
                "Parallelism",
                "across the sequence (like training)",
                "sequential / autoregressive"
              ],
              [
                "Bottleneck",
                "compute-bound (good utilization)",
                "memory-bound (HBM bandwidth)"
              ],
              [
                "MLP intensity",
                "B&middot;S (large)",
                "B (needs many concurrent reqs)"
              ],
              [
                "Attention intensity",
                "S/2 (T = S)",
                "&lt; 1 (T = 1), no B dependence"
              ],
              [
                "Batching helps?",
                "MLP yes; attention gets its intensity from S, not B",
                "MLP yes; attention no"
              ],
              [
                "Sets which metric",
                "TTFT",
                "per-token latency, throughput"
              ]
            ]
          }
        },
        {
          "callout": "A direct consequence: use <em>small</em> batches in prefill (fast TTFT) and <em>large</em> batches in decode (throughput). Modern servers schedule the phases differently — some even run them on separate machines ('disaggregated' prefill/decode).",
          "kind": "note"
        }
      ]
    },
    {
      "id": "kv-cache",
      "title": "The KV cache: what dominates decode memory",
      "blocks": [
        {
          "p": "The KV cache stores, for every layer, every KV head, every past token, and every sequence in the batch, the key and value vectors (\\(d_{\\text{head}}\\) each). Computed once, reused for all future tokens. Its size is the decisive memory term in decode:"
        },
        {
          "math": "\\text{KV bytes} \\;\\approx\\; 2 \\cdot n_{\\text{layers}} \\cdot n_{\\text{kv}} \\cdot d_{\\text{head}} \\cdot S \\cdot B \\cdot \\text{bytes}"
        },
        {
          "code": "# Per-sequence KV cache (bf16 = 2 bytes); leading 2 stores K and V\nkv_cache   = 2 * n_layers * n_kv_heads * head_dim * seq_len * 2\nmemory     = num_params * 2 + B * kv_cache   # weights + a batch of KV caches\nlatency    = memory / mem_bandwidth          # read it ALL every decode step\nthroughput = B / latency                     # B tokens generated in parallel",
          "lang": "python"
        },
        {
          "callout": "Concrete: Llama-2-13B (40 layers, 40 KV heads, \\(d_{\\text{head}}{=}128\\), bf16) costs \\(2 \\cdot 40 \\cdot 40 \\cdot 128 \\cdot 2 = 819{,}200\\) bytes (\\(\\approx 0.82\\) MB) per token, or \\(0.84\\) GB for a 1024-token sequence. At batch 64 that is <strong>53.69 GB</strong> decimal (<strong>50.00 GiB</strong> binary) of KV, about twice the \\(\\approx 26\\) GB of weights. <strong>At serving batch sizes the KV cache, not the parameters, dominates decode memory.</strong>",
          "kind": "key"
        },
        {
          "p": "Because latency \\(\\propto\\) bytes read per step, shrinking the KV cache directly buys latency, throughput, and bigger batches. Hence a family of architecture changes that all attack the same byte budget:"
        },
        {
          "table": {
            "head": [
              "Variant",
              "KV heads",
              "KV cache vs MHA",
              "Note"
            ],
            "rows": [
              [
                "MHA",
                "K = N",
                "1&times; (baseline)",
                "best quality, biggest cache"
              ],
              [
                "MQA",
                "K = 1",
                "&divide; N",
                "cheapest, can lose quality"
              ],
              [
                "GQA",
                "1 &lt; K &lt; N (Llama-2-70B: K = 8)",
                "&divide; (N/K)",
                "near-MHA quality; a common default"
              ],
              [
                "MLA",
                "low-rank latent (16384&rarr;512, +64 RoPE)",
                "&asymp; &divide; 57 at these dims (576 vs 2&middot;16384 values)",
                "absorbs up-projections into \\(W^{UQ}, W^O\\) at decode; DeepSeek-V2 matches/beats MHA"
              ]
            ]
          }
        },
        {
          "callout": "Same idea on other axes: <strong>CLA</strong> shares KV across <em>layers</em>; <strong>sliding-window / local</strong> attention (Mistral, Longformer) makes the cache independent of sequence length; <strong>hybrids</strong> interleave a few global layers among local ones (character.ai: 1 global layer in every 6, plus CLA). All target the bytes in the KV cache.",
          "kind": "connection"
        },
        {
          "callout": "GQA/MQA/local attention are <em>lossy</em> — they move along the accuracy-vs-KV-size Pareto frontier, not off it. Always validate accuracy; MLA is notable because DeepSeek-V2 reports it matching or slightly beating MHA on most benchmarks <em>while</em> shrinking the cache.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "batching-serving",
      "title": "Throughput, latency, and dynamic batching",
      "blocks": [
        {
          "p": "From the stats above, \\(\\text{latency} = (\\text{params} + B\\cdot\\text{KV}) / \\text{bandwidth}\\) and \\(\\text{throughput} = B/\\text{latency}\\). Raising \\(B\\) raises throughput but also per-token latency, which is the central serving tradeoff. The table evaluates this for Llama-2-13B on one H100 at \\(S{=}1024\\); it is an upper bound that assumes the hardware is purely bandwidth-limited with no overhead."
        },
        {
          "math": "\\text{latency} = \\frac{\\text{params} + B \\cdot \\text{KV}}{\\text{mem bandwidth}}, \\qquad \\text{throughput} = \\frac{B}{\\text{latency}}"
        },
        {
          "table": {
            "head": [
              "Batch B",
              "Per-token latency",
              "Throughput",
              "Memory"
            ],
            "rows": [
              [
                "1",
                "8.0 ms",
                "125 tok/s",
                "26.9 GB (weights dominate)"
              ],
              [
                "64",
                "23.8 ms (3.0&times;)",
                "2,689 tok/s (21.6&times;, not 64&times;)",
                "79.7 GB (barely fits in 80 GB)"
              ],
              [
                "256",
                "71.9 ms (9.0&times;)",
                "3,562 tok/s (28.6&times;)",
                "240.8 GB (does not fit)"
              ]
            ]
          }
        },
        {
          "callout": "<strong>Easy</strong> parallelism: launch \\(M\\) replicas &rarr; same latency, \\(M\\times\\) throughput. <strong>Hard</strong> parallelism: shard the model <em>and</em> the KV cache across GPUs (tensor / pipeline parallel). Combined with phase-aware scheduling (small batches in prefill, large in decode), this is how you actually hit the batch sizes the roofline wants.",
          "kind": "insight"
        },
        {
          "h": "Continuous (in-flight) batching"
        },
        {
          "p": "Static batching wastes the GPU: requests arrive and finish at different times, lengths differ (padding is wasteful), and one finished sequence stalls the whole batch until the longest one ends. Orca's fix is <strong>iteration-level scheduling</strong> — re-form the batch every decode step, admitting new requests and evicting finished ones immediately."
        },
        {
          "list": [
            "<strong>Attention</strong> is per-sequence and ragged &rarr; compute each sequence separately",
            "<strong>MLP / non-attention</strong> matmuls ignore sequence boundaries &rarr; concatenate all sequences into one [&Sigma;T, H] tensor for a single efficient matmul (selective batching)"
          ]
        },
        {
          "callout": "<strong>PagedAttention</strong> (vLLM) borrows OS virtual-memory paging: store each sequence's KV in non-contiguous fixed-size blocks allocated on demand. That removes external fragmentation and limits internal fragmentation to the last, partly filled block of each sequence. Blocks can also be shared across sequences (common system prompts, several samples per prompt) with copy-on-write. The recovered memory is what makes larger serving batches fit.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "speculative-decoding",
      "title": "Speculative decoding: exact but faster",
      "blocks": [
        {
          "p": "Key asymmetry: <strong>checking is cheaper than generating</strong>. Generating \\(k\\) tokens sequentially reads the big model's weights \\(k\\) times; verifying \\(k\\) proposed tokens is one parallel forward pass that reads them once. The extra FLOPs in that pass are nearly free, because decode leaves the arithmetic units idle."
        },
        {
          "p": "A cheap <strong>draft</strong> model \\(p\\) proposes \\(k\\) tokens autoregressively; the <strong>target</strong> \\(q\\) scores all \\(k\\) in a single parallel pass; accept each token \\(x\\) with probability \\(\\min(1, q(x)/p(x))\\), and on the first rejection resample from the normalized residual \\(\\max(q-p, 0)\\) and stop. If all \\(k\\) are accepted, the same pass also gives the target's distribution for the next position, so you sample one bonus token from it. Every round therefore emits between \\(1\\) and \\(k{+}1\\) tokens. (Notation follows the lecture; Leviathan et al. swap the roles and call the target \\(p\\).)"
        },
        {
          "code": "# Speculative decoding, one round: draft p proposes k, target q verifies\ntokens, p = draft.generate(prefix, k)      # k cheap steps; p[i] = draft dist at step i\nq = target.forward(prefix + tokens)        # ONE pass; q[i] = target dist, i = 0..k\nfor i, x in enumerate(tokens):\n    if random() < min(1, q[i][x] / p[i][x]):\n        emit(x)                            # keep the proposed token\n    else:\n        emit(sample(normalize(relu(q[i] - p[i]))))   # corrected draw, then stop\n        break\nelse:\n    emit(sample(q[k]))                     # all k accepted: one bonus token\n# each emitted token is distributed exactly as q  =>  exact sample from the target",
          "lang": "python"
        },
        {
          "callout": "The output is an <strong>exact</strong> sample from the target \\(q\\) — not an approximation. It is modified rejection sampling; the accept/resample math gives \\(P[\\text{emit } x] = q(x)\\) identically. You trade extra draft and verify FLOPs for fewer sequential passes of the big model, and the speedup grows with the acceptance rate. If the draft is often rejected, or the server is already compute-bound at a large batch, the gain can vanish.",
          "kind": "key"
        },
        {
          "p": "In practice: a 70B target with an 8B draft, or 8B with 1B; distill the draft toward the target to raise acceptance. Leviathan et al. report 2-3&times; on T5-XXL with an unchanged output distribution."
        },
        {
          "callout": "<strong>Self-speculation</strong> replaces the independent draft model with something built on the target: <strong>Medusa</strong> trains extra decoding heads that propose several tokens in parallel; <strong>EAGLE</strong> trains a small draft module on the target's own hidden features; early-exit methods draft with a prefix of the model's own layers. Exactness depends on the acceptance rule, not on where the draft comes from: EAGLE keeps the exact rule, while Medusa's faster \"typical acceptance\" option gives up the exact-distribution guarantee when sampling.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "cheaper-models",
      "title": "Cheaper models: quantization, pruning, distillation",
      "blocks": [
        {
          "p": "Speculative decoding leaves the output distribution unchanged. The other lever is to accept a small, validated accuracy hit for a structurally cheaper model. Three routes, all aimed at the memory bottleneck."
        },
        {
          "h": "Quantization"
        },
        {
          "p": "Store weights (and sometimes activations and the KV cache) in fewer bits &rarr; fewer bytes moved &rarr; faster memory-bound decode. QAT (simulate quantization during training) recovers the most accuracy but costs training compute, which the lecture summarizes as \"doesn't scale up\"; PTQ (calibrate scales/zero-points on sample data) is the practical default — e.g., <strong>GPTQ</strong> uses second-order Hessian information to compensate quantization errors in remaining unquantized weights."
        },
        {
          "table": {
            "head": [
              "Format",
              "Bytes/param",
              "Notes"
            ],
            "rows": [
              [
                "fp32",
                "4",
                "training params / optimizer state"
              ],
              [
                "bf16",
                "2",
                "default for inference"
              ],
              [
                "fp8 (e4m3)",
                "1",
                "max &plusmn;448 (the lecture's &plusmn;240 is the IEEE-style variant); can train, carefully"
              ],
              [
                "int8",
                "1",
                "[-128, 127]; inference only, cheaper than fp8"
              ],
              [
                "int4",
                "0.5",
                "[-8, 7]; cheapest, least accurate"
              ]
            ]
          }
        },
        {
          "callout": "Naive max-abs quantization breaks on the <em>outlier features</em> that emerge in large models: a few huge values set the scale and everything else rounds to almost nothing. <strong>LLM.int8()</strong> computes the outlier dimensions (~0.1% of features) in fp16 and the rest in int8; accuracy holds, but mixed-precision dispatch makes it 15-23% <em>slower</em> than fp16. <strong>AWQ</strong> finds the ~1% of weight channels seeing the largest activations. While the lecture describes keeping them in high precision, in the paper fp16 is only the motivating ablation: the shipped method multiplies salient weight channels by a scale \\(s > 1\\) and divides the corresponding input activations by \\(s\\) (\\((W{\\cdot}s)(s^{-1}X) = WX\\)), lowering relative quantization error while keeping every weight uniform low-bit. Its headline ~4&times; memory saving and ~3.2&times; speedup are for int4 vs fp16.",
          "kind": "pitfall"
        },
        {
          "h": "Pruning + distillation"
        },
        {
          "p": "Structured pruning removes whole layers, heads, or hidden dimensions: rank importance on a small calibration set (NVIDIA Minitron used 1024 samples), remove the unimportant ones, then <strong>distill</strong> the original (teacher) into the pruned (student) to repair it. Distillation more broadly: define a faster architecture, initialize from the big model, train the student to match the teacher's outputs."
        },
        {
          "callout": "Beyond tweaking the Transformer: <strong>SSMs</strong> (Mamba) and linear attention replace the \\(O(S)\\) KV cache with an \\(O(1)\\) recurrent state. Hybrids (Jamba, MiniMax-01) do so in most layers but keep some full-attention layers, which still need a KV cache. Text <strong>diffusion</strong> LMs generate tokens in parallel rather than autoregressively. The Transformer was not designed for inference, so the biggest wins may be architectural.",
          "kind": "connection"
        },
        {
          "callout": "Two philosophies, one goal (cut decode cost): <strong>lossless</strong> shortcuts (speculative decoding, continuous batching, paging) use systems ideas and the check-vs-generate asymmetry without changing what the model computes; <strong>lossy</strong> shortcuts (cheaper architectures, quantization, pruning/distillation) must be accuracy-validated.",
          "kind": "key"
        }
      ]
    }
  ],
  "takeaways": [
    "<strong>Prefill vs decode:</strong> prefill processes the prompt in parallel (compute-bound, sets TTFT); decode emits one token per step (HBM-bandwidth-bound, sets inter-token latency and throughput).",
    "<strong>Roofline asymmetry:</strong> vs the H100's ~295 FLOP/byte ridge point, decode MLP intensity scales as \\(B\\), whereas MHA decode-attention intensity stays at \\(S/(S{+}1) < 1\\) regardless of \\(B\\) (\\(< G\\) under GQA) because each sequence owns its KV cache.",
    "<strong>KV cache dominates serving memory:</strong> \\(2\\cdot L\\cdot K\\cdot H\\cdot S\\cdot B\\cdot\\text{bytes}\\) (53.69 GB at \\(B{=}64, S{=}1024\\) on Llama-2-13B vs 26.03 GB weights). GQA, MQA, MLA (~57&times; smaller in DeepSeek-V2), CLA, and hybrid local attention directly buy latency, throughput, and batch capacity.",
    "<strong>Dynamic-workload systems:</strong> larger batches trade latency for throughput; Orca's continuous/selective batching eliminates padding and head-of-line stalls, while vLLM's PagedAttention eliminates external fragmentation and enables copy-on-write prefix sharing.",
    "<strong>Lossless speculative decoding:</strong> a draft model \\(p\\) proposes \\(k\\) tokens verified by target \\(q\\) in one parallel pass; accepting with \\(\\min(1, q/p)\\) and resampling from \\(\\text{norm}(\\max(q{-}p, 0))\\) guarantees exact samples from \\(q\\). EAGLE preserves exactness; Medusa's typical acceptance trades exactness for higher acceptance.",
    "<strong>Lossy compression:</strong> PTQ (GPTQ, AWQ activation-salient channel scaling; watch LLM.int8() outlier overhead), structured pruning + distillation (Minitron), and sub-quadratic architectures (Mamba, hybrids, diffusion LMs) cut HBM traffic but require accuracy validation.",
    "<strong>Lifecycle cost:</strong> training is paid once (\\(6N\\) FLOPs/token), inference on every served token (\\(2N\\) FLOPs/token) — at high traffic, inference compute rapidly overtakes training compute."
  ],
  "references": [
    {
      "label": "CS336 Lecture 10 trace, Spring 2025 (Percy Liang)",
      "url": "https://stanford-cs336.github.io/spring2025-lectures/?trace=var/traces/lecture_10.json"
    },
    {
      "label": "Pope et al. 2022 — Efficiently Scaling Transformer Inference",
      "url": "https://arxiv.org/abs/2211.05102"
    },
    {
      "label": "Ainslie et al. 2023 — GQA",
      "url": "https://arxiv.org/abs/2305.13245"
    },
    {
      "label": "DeepSeek-AI 2024 — DeepSeek-V2 (MLA)",
      "url": "https://arxiv.org/abs/2405.04434"
    },
    {
      "label": "Leviathan et al. 2023 — Speculative decoding",
      "url": "https://arxiv.org/abs/2211.17192"
    },
    {
      "label": "Cai et al. 2024 — Medusa",
      "url": "https://arxiv.org/abs/2401.10774"
    },
    {
      "label": "Li et al. 2024 — EAGLE",
      "url": "https://arxiv.org/abs/2401.15077"
    },
    {
      "label": "Kwon et al. 2023 — vLLM / PagedAttention",
      "url": "https://arxiv.org/abs/2309.06180"
    },
    {
      "label": "Dettmers et al. 2022 — LLM.int8()",
      "url": "https://arxiv.org/abs/2208.07339"
    },
    {
      "label": "Lin et al. 2023 — AWQ",
      "url": "https://arxiv.org/abs/2306.00978"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Phases",
      "q": "A server decodes one sequence at batch size 1 with a KV cache. What limits its speed?",
      "options": [
        "Compute throughput: each step reruns attention over the whole prefix",
        "HBM capacity: each step copies the cache into a larger buffer",
        "Host link bandwidth: each step moves the cache to CPU memory and back",
        "HBM bandwidth: each step reads all the weights to process one token"
      ],
      "answer": 3,
      "explain": "At batch 1 every weight matmul is a matrix-vector product with intensity about 1 FLOP per byte, far below the H100 ridge point of about 295. The arithmetic units wait for memory. Rerunning attention over the prefix is what the cache avoids."
    },
    {
      "id": 2,
      "section": "Intensity",
      "q": "An accelerator delivers 600 TFLOP/s and 3 TB/s of HBM bandwidth. At about what decode batch size does a large MLP matmul in bf16 become compute-bound?",
      "options": [
        "About 100",
        "About 200",
        "About 400",
        "About 1,800"
      ],
      "answer": 1,
      "explain": "The ridge point is 600e12 / 3e12 = 200 FLOPs per byte. For a bf16 MLP matmul with \\(B \\ll D, F\\), the intensity is about \\(B\\), because the 2 FLOPs per multiply-add cancel the 2 bytes per element."
    },
    {
      "id": 3,
      "section": "Phases",
      "q": "Raising the decode batch from 1 to 64 raises MLP intensity about 64-fold but leaves attention intensity just under 1. Why?",
      "options": [
        "Each sequence reads its own keys and values, so bytes grow with FLOPs",
        "Attention projections outweigh the MLP matrices, so they dominate the reads",
        "The softmax runs one sequence at a time, so added sequences have to wait",
        "Shorter sequences are padded, so most of the added FLOPs are wasted"
      ],
      "answer": 0,
      "explain": "MLP weights are shared, so one read serves all 64 sequences. KV caches are private to each sequence: 64 times the FLOPs needs 64 times the bytes, and the ratio stays at \\(S/(S+1)\\)."
    },
    {
      "id": 4,
      "section": "KV cache",
      "q": "A model has 48 query heads. Moving from MHA to GQA with 8 KV heads and the same head size shrinks the KV cache by what factor?",
      "options": [
        "6×",
        "8×",
        "12×",
        "48×"
      ],
      "answer": 0,
      "explain": "The cache scales with the number of KV heads, so it shrinks by 48/8 = 6. A factor of 48 would be MQA, with a single KV head."
    },
    {
      "id": 5,
      "section": "KV cache",
      "q": "Llama-2-13B in bf16 has 26 GB of weights and needs about 0.84 GB of KV cache per 1,024 tokens of context. At about what batch size of 2,048-token sequences does the cache match the weights?",
      "options": [
        "About 8",
        "About 16",
        "About 31",
        "About 62"
      ],
      "answer": 1,
      "explain": "Each 2,048-token sequence needs about 1.68 GB, and 26 / 1.68 is about 15.5. The answer 31 holds for 1,024-token sequences; the cache grows with batch size times sequence length."
    },
    {
      "id": 6,
      "section": "KV cache",
      "q": "How does DeepSeek-V2's multi-head latent attention (MLA) shrink the KV cache?",
      "options": [
        "It caches keys and values for fewer heads and shares each with a group of queries",
        "It caches one low-rank latent per token and derives keys and values from it",
        "It caches keys and values in one layer and reuses them in the next layers",
        "It caches keys and values for a recent window and drops the older tokens"
      ],
      "answer": 1,
      "explain": "MLA stores a 512-dimensional latent plus 64 RoPE dimensions per token and layer, instead of 2 × 16,384 key and value entries. Sharing KV heads among queries is GQA, sharing across layers is CLA, and keeping a recent window is sliding-window attention."
    },
    {
      "id": 7,
      "section": "Phases",
      "q": "Without a KV cache, each decode step reruns the full forward pass over the history. Counting attention's quadratic term, how do the FLOPs to generate \\(T\\) tokens scale?",
      "options": [
        "\\(O(T)\\)",
        "\\(O(T \\log T)\\)",
        "\\(O(T^2)\\)",
        "\\(O(T^3)\\)"
      ],
      "answer": 3,
      "explain": "Step \\(t\\) costs \\(O(t^2)\\), and summing over \\(t = 1..T\\) gives \\(O(T^3)\\). With the cache, step \\(t\\) only attends from one new token, so attention totals \\(O(T^2)\\)."
    },
    {
      "id": 8,
      "section": "Serving",
      "q": "In the lecture's bandwidth-only model, raising Llama-2-13B's decode batch from 1 to 64 makes each step take 3 times as long. What happens to throughput?",
      "options": [
        "It rises about 192×",
        "It rises about 64×",
        "It rises about 21×",
        "It falls about 3×"
      ],
      "answer": 2,
      "explain": "Throughput is batch size over step latency, so it changes by 64 / 3, or about 21. It would reach 64× only if latency stayed flat, but the KV cache read in each step grows with the batch."
    },
    {
      "id": 9,
      "section": "Serving",
      "q": "Under static batching, GPU utilization falls as short requests finish and long ones keep running. What does Orca's continuous batching change?",
      "options": [
        "It groups requests by predicted output length",
        "It splits long outputs into equal chunks",
        "It lowers the batch size as requests finish",
        "It re-forms the batch at every decode step"
      ],
      "answer": 3,
      "explain": "Orca schedules at the level of single iterations: finished requests leave and waiting ones join between decode steps. Grouping by predicted length reduces the problem, but the batch still waits for its longest member."
    },
    {
      "id": 10,
      "section": "Serving",
      "q": "vLLM's PagedAttention gives each sequence fixed-size KV blocks on demand, and the blocks need not be contiguous. What waste remains?",
      "options": [
        "Free slots in each final block",
        "Unusable gaps between the allocated blocks",
        "Slots reserved up to the maximum length",
        "A separate copy of each shared prompt prefix"
      ],
      "answer": 0,
      "explain": "On-demand blocks remove the up-front reservation, and equal block sizes remove external fragmentation. Shared prefixes can point at the same blocks with copy-on-write. Only the partly filled last block is wasted."
    },
    {
      "id": 11,
      "section": "Speculative",
      "q": "In speculative decoding, the draft model gave its proposed token probability 0.5 and the target model gives it 0.3. With what probability is the token accepted?",
      "options": [
        "0.15",
        "0.30",
        "0.60",
        "1.00"
      ],
      "answer": 2,
      "explain": "The rule is \\(\\min(1, q(x)/p(x))\\) with target \\(q\\) and draft \\(p\\): 0.3 / 0.5 = 0.6. The draft over-proposes this token, so some proposals must be rejected for the output to follow the target distribution."
    },
    {
      "id": 12,
      "section": "Speculative",
      "q": "Speculative decoding runs the target model on every drafted token, so total FLOPs go up. Why does decoding still get faster?",
      "options": [
        "The target skips its later layers when it checks a draft",
        "One target pass reads the weights once for several tokens",
        "The draft's KV cache replaces the target's KV cache",
        "Accepted tokens never have to pass through the target"
      ],
      "answer": 1,
      "explain": "Sequential decode is limited by reading the weights from memory. Verifying \\(k\\) tokens in one parallel pass spreads a single read over the whole group, and the extra FLOPs use compute that was idle. Drafted tokens still go through the whole target model."
    },
    {
      "id": 13,
      "section": "Speculative",
      "q": "Medusa adds decoding heads to the target and offers a “typical acceptance” rule. What does that rule give up compared with standard speculative sampling?",
      "options": [
        "The ability to accept several tokens in a single round",
        "The freedom to run without a separate draft model",
        "The reuse of the target's KV cache during verification",
        "The guarantee of sampling from the target's distribution"
      ],
      "answer": 3,
      "explain": "Exactness comes from the accept-and-resample rule. Typical acceptance keeps drafts that look plausible enough under the target, which accepts more tokens but no longer reproduces the target's distribution. EAGLE keeps the exact rule."
    },
    {
      "id": 14,
      "section": "Cheaper",
      "q": "According to LLM.int8(), why does scaling by the maximum absolute value fail when quantizing large language models?",
      "options": [
        "A few outliers set the scale, so ordinary values lose precision",
        "Softmax outputs exceed the int8 range, so attention weights saturate",
        "Weights shift during inference, so scales computed offline go stale",
        "Layer norms amplify rounding errors, so they compound with depth"
      ],
      "answer": 0,
      "explain": "A handful of very large values stretch the range, and everything else falls into a few int8 levels. LLM.int8() computes the outlier dimensions (about 0.1% of features) in fp16 and the rest in int8."
    },
    {
      "id": 15,
      "section": "Cheaper",
      "q": "A model decodes at batch size 1, limited by HBM bandwidth, with a negligible KV cache. Its weights go from bf16 to int4. What does the lecture's latency model predict for time per token?",
      "options": [
        "Unchanged",
        "2× lower",
        "4× lower",
        "8× lower"
      ],
      "answer": 2,
      "explain": "Latency is bytes read over bandwidth, and int4 uses 0.5 bytes per weight against 2 for bf16. Real gains are smaller because of dequantization and other overhead: AWQ reports about 3.2×."
    },
    {
      "id": 16,
      "section": "Why",
      "q": "A model trained on 32T tokens serves 8.6T tokens per day. If a training token costs 3 times the compute of a served token, after about how many days does inference compute pass training compute?",
      "options": [
        "About 1 day",
        "About 4 days",
        "About 11 days",
        "About 33 days"
      ],
      "answer": 2,
      "explain": "Training costs the equivalent of 96T served tokens, and 96 / 8.6 is about 11 days. Four days is what you get by comparing raw token counts and ignoring the backward pass."
    }
  ]
});
