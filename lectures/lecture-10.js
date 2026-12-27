/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 10,
  "estMinutes": 22,
  "topics": [
    "KV cache",
    "arithmetic intensity",
    "GQA/MLA/DSA",
    "quantization",
    "speculative sampling"
  ],
  "overview": "Training compute is paid once; inference compute is paid on every served token, evaluation, agent trace, and RL rollout. This lecture derives <strong>why autoregressive decode is HBM-bandwidth-bound</strong> from arithmetic intensity (against the H100's ~295 FLOP/byte ridge point), models latency and throughput on Llama 2 13B, and then walks through the optimization stack: lossy shortcuts (GQA, MLA, CLA, local and DeepSeek-V4 sparse attention, quantization, pruning + distillation), lossless <strong>speculative sampling</strong>, and dynamic serving systems (continuous and selective batching, PagedAttention).",
  "sections": [
    {
      "id": "why-inference",
      "title": "Why inference is the real bill",
      "blocks": [
        {
          "p": "<strong>Inference</strong> is token generation from a fixed model given a prompt. Training is a large one-time expense, while inference is paid repeatedly across every deployed workload:"
        },
        {
          "list": [
            "<strong>Actual use</strong>: chatbots, code completion, agents, and batch data processing",
            "<strong>Evaluation</strong>: every generation-based benchmark run is inference",
            "<strong>Reinforcement learning</strong>: sampling rollouts before scoring them puts inference directly inside the training loop"
          ]
        },
        {
          "callout": "For a heavily used model, <strong>cumulative inference compute quickly overtakes training compute</strong>. OpenAI serves ~8.6T tokens/day, while DeepSeek-V4 was trained on 32T tokens. That is ~3.7 days of raw token volume, or ~11 days of compute once training's ~3&times; FLOPs/token from the backward pass (\\(6N\\) vs \\(2N\\)) is counted. In chatbots, human reading speed caps output length; in <strong>agents</strong> (query &rarr; internal trace &rarr; final answer), generated tokens can grow unbounded, and tokens generated equals compute spent.",
          "kind": "key"
        },
        {
          "h": "Serving stack and metrics"
        },
        {
          "p": "Closed-model providers (OpenAI, Anthropic, Google) and open-weight providers (Together, Fireworks, Baseten, DeepInfra, Groq, Cerebras) all compete on serving cost and speed. Four open-source engines anchor the ecosystem: <strong>vLLM</strong> (Berkeley, pioneered PagedAttention, common default), <strong>SGLang</strong> (Berkeley, pioneered RadixAttention, strong on agentic prefix reuse), <strong>TensorRT-LLM</strong> (NVIDIA, heavily GPU-tuned), and <strong>llama.cpp</strong> (C++ only, supports local CPU inference)."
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
                "wait before the first generated token; &asymp; prefill time",
                "interactive UX"
              ],
              [
                "Latency (s/token)",
                "how fast tokens stream for one request",
                "interactive UX"
              ],
              [
                "Throughput (tokens/s)",
                "total tokens/s across many concurrent requests",
                "batch jobs, cost/token"
              ]
            ]
          }
        },
        {
          "p": "The core asymmetry against training: supervised training sees all target tokens up front and parallelizes across the sequence in large matrix multiplications. Autoregressive generation must produce token \\(t\\) before token \\(t{+}1\\), blocking sequence parallelism and making it hard to keep arithmetic units busy."
        },
        {
          "callout": "Everything in this lecture follows from one roofline fact: batch-1 decode reads the entire weight matrix from HBM for roughly one FLOP per byte moved. Compute units sit idle waiting on memory, so every optimization either moves fewer bytes or gets more tokens out of each read.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "arithmetic-intensity",
      "title": "Arithmetic intensity and Transformer shapes",
      "blocks": [
        {
          "p": "Following the Scaling Book's einops-style notation, let \\(B\\) be batch size, \\(S\\) context length already present, \\(T\\) tokens processed in the current step, \\(D\\) model dimension, \\(F\\) MLP hidden dimension (\\(\\approx 4D\\)), \\(N\\) query heads, \\(K\\) key/value heads, \\(H\\) head dimension (\\(D = NH\\), and \\(N = KG\\) for GQA with group size \\(G\\)), \\(L\\) layers, and \\(V\\) vocabulary size. During training and prefill \\(T = S\\); during single-token decode \\(T = 1\\)."
        },
        {
          "p": "<strong>Arithmetic intensity</strong> is FLOPs performed per byte transferred from HBM. Compare it to the accelerator's own FLOP/byte ratio (its roofline <em>ridge point</em>): above it the kernel is compute-bound (good), below it memory-bound (bad). For a BF16 matrix multiplication \\(X\\,(B{\\times}D) \\cdot W\\,(D{\\times}F)\\):"
        },
        {
          "code": "# Arithmetic intensity of a BF16 matmul:  X (B x D) @ W (D x F)\nflops = 2*B*D*F                      # D multiply-adds per output element\nbytes = 2*B*D + 2*D*F + 2*B*F        # read X, read W, write Y (bf16 = 2 B/elt)\nintensity = flops / bytes            # FLOPs per byte off HBM\n# B << D, F  =>  intensity -> B\n# H100: 989e12 FLOP/s / 3.35e12 B/s ~= 295  (accelerator ridge point)\n# compute-bound iff intensity > 295  =>  need batch B >~ 295",
          "lang": "python"
        },
        {
          "math": "\\text{intensity} = \\frac{2BDF}{2BD + 2DF + 2BF} \\;\\longrightarrow\\; B \\quad (B \\ll D, F)"
        },
        {
          "p": "An H100 SXM delivers \\(\\approx 989\\) TFLOP/s (BF16) against \\(\\approx 3.35\\) TB/s of HBM bandwidth, giving an accelerator intensity of \\(\\approx 295\\) FLOPs/byte. A large matmul becomes compute-bound only once \\(B \\gtrsim 295\\). At the extreme \\(B{=}1\\) (a matrix-vector product), intensity is \\(1\\): the GPU reads the whole \\(D{\\times}F\\) matrix to do \\(2DF\\) FLOPs. <strong>That is the regime of single-token decode.</strong>"
        },
        {
          "callout": "The approximation \\(\\text{intensity} \\to B\\) holds only while \\(B \\ll D, F\\). Pushing \\(B\\) far higher breaks the simplification and hits HBM capacity long before throughput reaches its asymptote.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "prefill-decode",
      "title": "Two phases: prefill vs decode",
      "blocks": [
        {
          "p": "Naive generation re-feeds the entire history at every step. Because one forward pass over \\(t\\) tokens costs \\(O(t^2)\\) attention FLOPs, generating \\(T\\) tokens costs \\(O(T^3)\\) FLOPs. Causal masking lets us cache past keys and values in HBM — the <strong>KV cache</strong> (for every sequence \\(B\\), token \\(S\\), layer \\(L\\), and KV head \\(K\\), store two \\(H\\)-dimensional vectors). Caching removes redundant recompute and splits inference into two phases."
        },
        {
          "anim": "prefilldecode"
        },
        {
          "p": "<strong>Prefill</strong> encodes the whole \\(S\\)-token prompt in one parallel pass (\\(T{=}S\\)), just like training; it is compute-bound and sets TTFT. <strong>Decode</strong> (generation) emits one token at a time (\\(T{=}1\\)), strictly sequential and memory-bound. Separate accounting for MLP and attention layers makes the asymmetry exact."
        },
        {
          "p": "For a gated MLP (\\(W_{\\text{up}}, W_{\\text{gate}}, W_{\\text{down}}\\)), \\(\\text{FLOPs} = 6BTDF\\) and \\(\\text{bytes} = 4BTD + 4BTF + 6DF\\), so \\(I_{\\text{MLP}} \\to BT\\) when \\(BT \\ll D, F\\). Prefill gets \\(B\\cdot S\\) (high); decode (\\(T{=}1\\)) gets \\(B\\), which requires high concurrency. For FlashAttention (MHA, \\(K{=}N\\)), \\(\\text{FLOPs} = 4BSTD\\) and \\(\\text{bytes} = 4BSD + 4BTD\\), giving \\(I_{\\text{attn}} = ST/(S{+}T)\\). Prefill (\\(T{=}S\\)) yields \\(S/2\\), which clears 295 once prompts pass ~590 tokens (causal masking halves prefill FLOPs to \\(S/4\\)). Decode (\\(T{=}1\\)) yields \\(S/(S{+}1) < 1\\), which never clears 295. Under GQA with group size \\(G = N/K\\), KV bytes drop by \\(G\\) and decode attention intensity rises to \\(S/(1{+}S/G) < G\\), still far below 295."
        },
        {
          "math": "I_{\\text{attn}} = \\frac{ST}{S+T} \\;\\Longrightarrow\\; \\underbrace{\\tfrac{S}{2}}_{\\text{prefill: } T=S} \\;\\gg\\; \\underbrace{\\tfrac{S}{S+1} < 1}_{\\text{decode: } T=1}"
        },
        {
          "callout": "Batching raises decode MLP intensity to \\(B\\) but leaves MHA decode attention pinned below \\(1\\), with zero \\(B\\) dependence. Every sequence in the batch shares the same MLP weights (reused \\(B\\) times), while every sequence owns a separate KV cache so \\(Q, K, V\\) all grow with \\(B\\). Nothing is amortized across requests.",
          "kind": "insight"
        },
        {
          "table": {
            "head": [
              "",
              "Prefill",
              "Decode (generation)"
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
                "compute-bound (high utilization)",
                "memory-bound (HBM bandwidth)"
              ],
              [
                "MLP intensity",
                "B&middot;S (large)",
                "B (needs many concurrent requests)"
              ],
              [
                "Attention intensity",
                "S/2 (T = S)",
                "&lt; 1 (T = 1), no B dependence"
              ],
              [
                "Batching helps?",
                "MLP yes; attention scales with S",
                "MLP yes; attention no"
              ],
              [
                "Primary metric",
                "TTFT",
                "per-token latency, throughput"
              ]
            ]
          }
        }
      ]
    },
    {
      "id": "throughput-latency",
      "title": "Latency, throughput, and the batching tradeoff",
      "blocks": [
        {
          "p": "Because decode is memory-bandwidth-bound, we can build an upper-bound model (assuming perfect compute/communication overlap and zero launch overhead) by dividing total bytes read per step by HBM bandwidth. For a Transformer with \\(P = 2VD + 3DFL + (2DNH + 2DKH)L\\) parameters and per-sequence BF16 KV cache \\(M_{\\text{KV,seq}} = 4 \\cdot S \\cdot K \\cdot H \\cdot L\\) bytes:"
        },
        {
          "code": "# Idealized bandwidth-bound decode model (BF16 = 2 bytes/element)\nkv_cache_per_seq = S * (K * H) * L * 2 * 2   # 2 for K and V, 2 for bf16\nmemory           = 2 * num_params + B * kv_cache_per_seq\nlatency          = memory / memory_bandwidth # read all weights + KV every step\nthroughput       = B / latency               # B tokens generated in parallel",
          "lang": "python"
        },
        {
          "math": "\\text{latency} = \\frac{\\text{params} + B \\cdot \\text{KV}}{\\text{mem bandwidth}}, \\qquad \\text{throughput} = \\frac{B}{\\text{latency}}"
        },
        {
          "p": "Instantiate this on <strong>Llama 2 13B</strong> (\\(S{=}1024, D{=}5120, F{=}13824, N{=}K{=}40, H{=}128, L{=}40, V{=}32000\\)) on one H100 (80 GB HBM, 3.35 TB/s). Parameters are 13.015B (26.03 GB in BF16), and each 1,024-token sequence adds 0.84 GB of KV cache (819,200 bytes per token):"
        },
        {
          "table": {
            "head": [
              "Batch B",
              "KV cache",
              "Total memory",
              "Latency (ms/tok)",
              "Throughput (tok/s)"
            ],
            "rows": [
              [
                "1",
                "0.84 GB",
                "26.87 GB",
                "8.02",
                "124.7"
              ],
              [
                "64",
                "53.69 GB (50.00 GiB)",
                "79.72 GB",
                "23.80",
                "2,689.5"
              ],
              [
                "256",
                "214.75 GB",
                "240.78 GB (OOM)",
                "71.87",
                "3,561.8"
              ]
            ]
          }
        },
        {
          "chart": "serving"
        },
        {
          "callout": "At \\(B{=}64\\), the KV cache alone is <strong>53.69 GB</strong> decimal (50.00 GiB binary), more than double the 26.03 GB of weights, filling an 80 GB H100 with zero headroom. Raising \\(B\\) from 1 to 64 increases latency 3.0&times; while multiplying throughput 21.6&times;. At \\(B{=}256\\), the batch overflows memory and throughput gains already taper off because KV traffic dwarfs weights.",
          "kind": "key"
        },
        {
          "callout": "<strong>Easy parallelism</strong> launches \\(M\\) model replicas: same latency, \\(M\\times\\) throughput. <strong>Hard parallelism</strong> shards the model and KV cache across GPUs (tensor or pipeline parallelism, Lectures 7 and 8). Because TTFT is set by prefill, interactive servers use small batches in prefill and large batches in decode, sometimes on separate disaggregated pools.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "kv-cache",
      "title": "Lossy shortcuts I: shrinking the KV cache",
      "blocks": [
        {
          "p": "Since decode latency scales directly with bytes read per step, shrinking the KV cache buys lower latency, higher throughput, and larger batch capacity at once. The catch is quality: every architectural shortcut below is lossy and must be accuracy-checked."
        },
        {
          "math": "\\text{KV bytes} = 2 \\cdot L \\cdot K \\cdot H \\cdot S \\cdot B \\cdot \\text{bytes per value}"
        },
        {
          "h": "GQA, MQA, and MLA"
        },
        {
          "p": "<strong>Grouped-query attention (GQA)</strong> keeps \\(N\\) query heads but only \\(K\\) key/value heads (\\(1 < K < N\\)), cutting the KV cache by \\(N/K\\). Multi-head attention (MHA) sets \\(K{=}N\\) and multi-query attention (MQA) sets \\(K{=}1\\). On Llama 2 13B at \\(B{=}64\\), switching from MHA (\\(K{=}40\\)) to 1:5 GQA (\\(K{=}8\\)) drops parameters to 11.338B (22.68 GB) and KV cache from 53.69 GB to 10.74 GB (33.41 GB total), cutting latency from <strong>23.80 ms to 9.97 ms</strong> and lifting throughput from <strong>2,689 to 6,417 tok/s</strong>. Better yet, \\(B{=}256\\) now fits in 65.63 GB at 19.59 ms and <strong>13,068 tok/s</strong>. Note that while Ainslie et al. show GQA-8 nearly matching MHA on their benchmarks, DeepSeek-V2 (Table 8) shows a visible gap on harder tasks, so accuracy still has to be verified."
        },
        {
          "p": "<strong>Multi-head latent attention (MLA)</strong> (DeepSeek-V2) projects hidden state \\(h\\) into a compact low-rank latent \\(c = W_c h\\) and caches \\(c\\) instead of full \\(K, V\\). DeepSeek-V2 compresses \\(NH{=}16{,}384\\) down to \\(C{=}512\\). Because RoPE acts directly on keys and queries and cannot fold through the projection, MLA caches 64 extra decoupled RoPE dimensions (576 values per token per layer vs \\(2 \\times 16{,}384 = 32{,}768\\), roughly <strong>57&times; smaller</strong>). At decode time, the up-projections \\(W^{UK}, W^{UV}\\) fold into \\(W^{UQ}\\) and \\(W^O\\), avoiding full \\(K, V\\) materialization. DeepSeek-V2 (Table 9) reports MLA matching or slightly beating MHA while slashing cache size."
        },
        {
          "table": {
            "head": [
              "Variant",
              "What is cached",
              "KV cache vs MHA",
              "Tradeoff"
            ],
            "rows": [
              [
                "MHA",
                "K = N heads (K and V)",
                "1&times; (baseline)",
                "strongest baseline, largest cache"
              ],
              [
                "MQA",
                "K = 1 head",
                "&divide; N",
                "smallest standard cache, can hurt quality"
              ],
              [
                "GQA",
                "1 &lt; K &lt; N heads",
                "&divide; (N/K)",
                "good default; check accuracy on hard tasks"
              ],
              [
                "MLA",
                "512-d latent + 64-d RoPE",
                "&asymp; &divide; 57 (at DeepSeek-V2 dims)",
                "absorbs up-projections at decode; matches/beats MHA"
              ]
            ]
          }
        },
        {
          "chart": "kvvariants"
        },
        {
          "h": "Sharing across layers, local windows, and DeepSeek-V4"
        },
        {
          "p": "Three further axes reduce how many vectors are stored or retrieved:"
        },
        {
          "list": [
            "<strong>Cross-layer attention (CLA)</strong>: shares KV caches across <em>layers</em> just as GQA shares them across heads, improving the validation-perplexity vs KV-size Pareto frontier.",
            "<strong>Local (sliding-window) and hybrid attention</strong> (Longformer, Sparse Transformer, Mistral 7B): each query attends only to the last \\(w\\) tokens, making the KV cache independent of sequence length \\(S\\) while effective context grows linearly with depth. Interleaving global layers among local layers prevents long-range retrieval failures.",
            "<strong>DeepSeek-V4 attention (1M context)</strong>: scales to million-token contexts with three complementary mechanisms: <strong>Compressed Sparse Attention (CSA)</strong> compresses every \\(m\\) tokens into 1, <strong>DeepSeek Sparse Attention (DSA)</strong> selects the top \\(k\\) entries via a lightweight indexer, and <strong>Heavily Compressed Attention (HCA)</strong> compresses distant history even further."
          ]
        },
        {
          "callout": "Beyond tweaking Transformer attention, linear attention and state-space models (Mamba 2, GatedDeltaNet) summarize history in an \\(O(1)\\) recurrent state, and diffusion LMs generate tokens in parallel rather than autoregressively. Lecture 4 covers those architectural alternatives in detail.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "cheaper-models",
      "title": "Lossy shortcuts II: quantization, pruning, and distillation",
      "blocks": [
        {
          "p": "The second family of lossy shortcuts shrinks parameter precision or removes model structure altogether, then repairs accuracy when needed."
        },
        {
          "h": "Quantization"
        },
        {
          "p": "Storing weights (and optionally activations or KV cache) in fewer bits reduces HBM traffic proportionally in memory-bound decode. Affine integer quantization maps a float \\(x\\) to an integer using a scale \\(s\\) and zero point \\(z\\), then reconstructs \\(\\hat{x}\\):"
        },
        {
          "code": "# Affine quantization mechanics (from lecture_10.py)\nx = 5.2342\nscale = 0.1\nzero_point = 4\nx_quant  = round(x / scale) + zero_point   # 52 + 4 = 56\nx_approx = (x_quant - zero_point) * scale  # (56 - 4) * 0.1 = 5.2  (error = 0.0342)",
          "lang": "python"
        },
        {
          "table": {
            "head": [
              "Format",
              "Bytes/value",
              "Range / role"
            ],
            "rows": [
              [
                "fp32",
                "4",
                "training master weights and optimizer states"
              ],
              [
                "bf16",
                "2",
                "default for inference"
              ],
              [
                "fp8 (e4m3)",
                "1",
                "max &plusmn;448 on H100 (lecture notes &plusmn;240 IEEE-style variant); can train carefully"
              ],
              [
                "int8",
                "1",
                "[-128, 127]; cheaper than fp8, inference only"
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
          "p": "<strong>Quantization-aware training (QAT)</strong> inserts quantize-and-dequantize steps into the forward pass during training so weights adapt to rounding noise, at the cost of expensive large-scale training. <strong>Post-training quantization (PTQ)</strong> calibrates scales and zero points after training on a small sample set: <strong>GPTQ</strong> uses second-order Hessian information to adjust remaining unquantized weights and compensate quantization error."
        },
        {
          "callout": "<strong>Activation-aware Weight Quantization (AWQ)</strong> starts from the observation that a small fraction of activation channels have large magnitude, so the ~0.1–1% of weights hitting them dominate output error. While the lecture describes keeping those salient weights in high precision and quotes <code>fp16 &rarr; int3</code> with 4&times; lower memory and 3.2&times; speedup, in Lin et al. (2023) fp16 protection is only the motivating ablation: the deployed algorithm multiplies salient weight channels by a scale \\(s > 1\\) and divides the corresponding input activations by \\(s\\) (\\((W{\\cdot}s)(s^{-1}X) = WX\\)), cutting relative rounding error while keeping every weight uniform low-bit (avoiding slow mixed-precision kernels), and the ~4&times; memory reduction and ~3.2&times; speedup are for <strong>int4</strong> vs fp16.",
          "kind": "pitfall"
        },
        {
          "h": "Structured pruning and distillation"
        },
        {
          "p": "Structured pruning rips out whole layers, attention heads, or hidden dimensions, then repairs the smaller model via distillation (NVIDIA Minitron, 2024):"
        },
        {
          "list": [
            "Run a small calibration set (1,024 samples) to rank importance of layers, heads, and hidden dimensions",
            "Remove the lowest-importance components to get a smaller, faster architecture",
            "Distill the original teacher model into the pruned student to recover accuracy"
          ]
        },
        {
          "callout": "Two general recipes summarize all lossy shortcuts: the <strong>from-scratch recipe</strong> (define a faster architecture, train it) and the <strong>distillation recipe</strong> (define a faster architecture, initialize weights from the original model, repair it with distillation).",
          "kind": "key"
        }
      ]
    },
    {
      "id": "speculative-decoding",
      "title": "Lossless shortcuts: speculative sampling",
      "blocks": [
        {
          "p": "Lossy shortcuts trade accuracy for speed. <strong>Speculative sampling</strong> (Leviathan et al. 2022; Chen et al. 2023) speeds up decode with <em>zero</em> change to the output distribution by exploiting one asymmetry: <strong>checking is faster than generating</strong>. Generating \\(k\\) tokens sequentially reads the target model's weights \\(k\\) times; verifying \\(k\\) proposed tokens runs a single prefill-like parallel pass that reads the weights once, using compute that decode otherwise leaves idle."
        },
        {
          "p": "A cheap <strong>draft model</strong> \\(p\\) proposes \\(k\\) tokens (e.g. \\(k{=}4\\)) autoregressively. The <strong>target model</strong> \\(q\\) scores all \\(k\\) positions in one parallel pass. Scanning left to right, accept proposed token \\(x\\) with probability \\(\\min(1, q(x)/p(x))\\). On the first rejection, resample from the normalized residual \\(\\max(q - p, 0)\\) and stop. If all \\(k\\) tokens are accepted, the same target pass already yields the next distribution, giving one bonus token from \\(q\\). Every round therefore emits between \\(1\\) and \\(k{+}1\\) tokens. (Notation follows the lecture; Leviathan et al. swap \\(p\\) and \\(q\\).)"
        },
        {
          "code": "# Speculative sampling, one round: draft p proposes k, target q verifies\ntokens, p = draft.generate(prefix, k)      # k cheap steps; p[i] = draft dist at step i\nq = target.forward(prefix + tokens)        # ONE pass; q[i] = target dist, i = 0..k\nfor i, x in enumerate(tokens):\n    if random() < min(1, q[i][x] / p[i][x]):\n        emit(x)                            # keep proposed token\n    else:\n        emit(sample(normalize(relu(q[i] - p[i]))))   # corrected draw, then stop\n        break\nelse:\n    emit(sample(q[k]))                     # all k accepted: one free bonus token\n# Modified rejection sampling => P[emit x] = q(x) identically",
          "lang": "python"
        },
        {
          "anim": "specdecode"
        },
        {
          "callout": "<strong>Exactness check on two tokens \\(\\{A, B\\}\\):</strong> suppose the draft oversamples \\(A\\) (\\(p(A) > q(A)\\), so \\(p(B) < q(B)\\)). The normalized residual \\(\\max(q-p, 0)\\) puts probability \\(1\\) on \\(B\\). Then \\(P[\\text{emit } A] = p(A)\\cdot\\frac{q(A)}{p(A)} = q(A)\\), and \\(P[\\text{emit } B] = p(B)\\cdot 1 + p(A)\\bigl(1 - \\frac{q(A)}{p(A)}\\bigr)\\cdot 1 = q(B)\\). Because it always emits at least one token, modified rejection sampling never loops indefinitely while matching \\(q\\) exactly.",
          "kind": "key"
        },
        {
          "p": "How many tokens \\(k\\) to draft balances target parallelism against draft cost and rejection waste. If each token is accepted independently with probability \\(\\alpha\\) and a draft step costs a fraction \\(c\\) of a target pass, one round averages \\((1-\\alpha^{k+1})/(1-\\alpha)\\) tokens at cost \\(1+ck\\) target passes (Leviathan et al., Theorem 3.8):"
        },
        {
          "math": "\\text{speedup} = \\frac{1-\\alpha^{k+1}}{(1-\\alpha)(1+ck)}"
        },
        {
          "chart": "speculation"
        },
        {
          "p": "Typical pairs are a 70B target with an 8B draft, or an 8B target with a 1B draft, often distilling the draft toward the target to raise acceptance. When the server is already compute-bound at large batch sizes, verification stops being free and the speedup shrinks."
        },
        {
          "callout": "<strong>Better draft models</strong> skip maintaining an independent network: <strong>Medusa</strong> adds extra parallel decoding heads to the target, while <strong>EAGLE</strong> runs a small draft module on the target's own high-level hidden features. Exactness depends on the acceptance rule: EAGLE keeps modified rejection sampling (exact), whereas Medusa's optional \"typical acceptance\" accepts more tokens at the cost of no longer sampling strictly from \\(q\\).",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "batching-serving",
      "title": "Handling dynamic workloads: continuous batching and PagedAttention",
      "blocks": [
        {
          "p": "Training feeds dense rectangular batches of shape \\((B, S)\\). Live inference traffic is ragged in three ways: (1) requests arrive and finish at different times, so waiting to fill a static batch hurts early arrivals; (2) sequences often share prefixes (system prompts, multiple samples per prompt); and (3) prompts and outputs have varying lengths, so padding wastes compute and memory."
        },
        {
          "h": "Continuous and selective batching (Orca)"
        },
        {
          "p": "Static batching freezes a group of requests until the longest one finishes, leaving finished slots idle. <strong>Continuous batching</strong> (Orca, OSDI 2022) uses <strong>iteration-level scheduling</strong>: after every single decode step, finished sequences leave and waiting requests enter immediately."
        },
        {
          "anim": "contbatch"
        },
        {
          "p": "Because active requests sit at different sequence lengths (for example, lengths 3, 9, and 5), Orca pairs continuous batching with <strong>selective batching</strong>:"
        },
        {
          "list": [
            "<strong>Attention</strong> runs per sequence, since each sequence attends over its own ragged KV cache",
            "<strong>Non-attention operations</strong> (MLP, projections, layer norms) ignore sequence boundaries, so tokens concatenate into a single dense <code>[3 + 9 + 5, H] = [17, H]</code> matrix for one efficient matmul"
          ]
        },
        {
          "h": "PagedAttention and KV-cache memory management (vLLM)"
        },
        {
          "p": "Pre-allocating a contiguous KV buffer up to maximum sequence length for each incoming request causes heavy waste: <strong>internal fragmentation</strong> (reserved slots the sequence never fills) and <strong>external fragmentation</strong> (unusable gaps between variable-sized allocations)."
        },
        {
          "p": "<strong>PagedAttention</strong> (vLLM, Kwon et al. 2023) borrows operating-system virtual memory. Each sequence's logical KV cache is split into fixed-size <strong>blocks</strong> mapped through a block table to non-contiguous physical HBM blocks allocated on demand. External fragmentation disappears, and internal fragmentation shrinks to at most the partially filled last block of each sequence."
        },
        {
          "callout": "Block indirection unlocks <strong>prefix sharing with copy-on-write</strong>: requests sharing a system prompt or sampling multiple completions for one prompt point to the same physical KV blocks, duplicating a block only when two continuations diverge. vLLM pairs paging with fused block-read and attention kernels, FlashAttention/FlashDecoding, and CUDA graphs to cut kernel-launch overhead. For multi-turn agent workloads with deep shared trees, <strong>SGLang's RadixAttention</strong> extends prefix reuse across requests via a radix tree.",
          "kind": "connection"
        },
        {
          "callout": "Two philosophies attack the same HBM bottleneck: <strong>lossy</strong> shortcuts (KV compression, quantization, pruning/distillation) shrink what the model reads and must be accuracy-validated; <strong>lossless</strong> systems techniques (speculative sampling, continuous/selective batching, paging) recover wasted hardware without altering the target distribution.",
          "kind": "key"
        }
      ]
    }
  ],
  "takeaways": [
    "<strong>Lifecycle bill:</strong> training is paid once (\\(6N\\) FLOPs/token), while inference repeats on every served token (\\(2N\\) FLOPs/token), evaluation, agent trace, and RL rollout. At ~8.6T served tokens/day against 32T training tokens, inference compute passes training compute in ~11 days.",
    "<strong>Prefill vs decode roofline:</strong> against the H100's ~295 FLOP/byte ridge point, prefill is compute-bound (sets TTFT), while decode is HBM-bandwidth-bound: MLP intensity scales as \\(B\\), whereas MHA decode attention stays at \\(S/(S{+}1) < 1\\) regardless of \\(B\\) (\\(< G\\) under GQA) because each sequence owns its KV cache.",
    "<strong>Latency-throughput tradeoff:</strong> on Llama 2 13B (\\(S{=}1024\\), BF16, 1&times; H100), \\(B{=}64\\) needs 53.69 GB (50.00 GiB) of KV cache vs 26.03 GB of weights (79.72 GB total), trading 3.0&times; higher latency for 21.6&times; higher throughput; \\(B{=}256\\) OOMs at 240.78 GB.",
    "<strong>KV-cache reduction (lossy):</strong> GQA (1:5 cuts Llama 2 13B latency from 23.80 to 9.97 ms at \\(B{=}64\\) and fits \\(B{=}256\\) in 65.63 GB), MLA (~57&times; smaller at DeepSeek-V2 dims via 512-d latent + 64-d RoPE), CLA, hybrid local/global windows, and DeepSeek-V4's 1M-context CSA/DSA/HCA all trade memory directly for speed.",
    "<strong>Quantization and pruning (lossy):</strong> affine quantization, PTQ/GPTQ, AWQ (protecting the ~0.1–1% activation-salient weight channels via channel scaling for uniform int4), and Minitron-style structured pruning + distillation cut HBM traffic but require accuracy validation.",
    "<strong>Speculative sampling (lossless):</strong> draft \\(p\\) proposes \\(k\\) tokens verified by target \\(q\\) in one parallel pass; accepting with \\(\\min(1, q/p)\\) and resampling from \\(\\text{norm}(\\max(q{-}p, 0))\\) guarantees exact samples from \\(q\\). EAGLE keeps exactness; Medusa's typical acceptance trades it for higher acceptance.",
    "<strong>Dynamic serving systems (lossless):</strong> Orca's continuous and selective batching eliminate static-batch idle slots and padding; vLLM's PagedAttention eliminates external fragmentation and enables copy-on-write prefix sharing (extended to agent trees by SGLang's RadixAttention)."
  ],
  "references": [
    {
      "label": "CS336 Lecture 10 source, Spring 2026 (Percy Liang)",
      "url": "https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_10.py"
    },
    {
      "label": "The Scaling Book — Inference",
      "url": "https://jax-ml.github.io/scaling-book/inference/"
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
      "label": "DeepSeek-AI 2026 — DeepSeek-V4 (1M context: CSA, DSA, HCA)",
      "url": "https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/DeepSeek_V4.pdf"
    },
    {
      "label": "Frantar et al. 2022 — GPTQ",
      "url": "https://arxiv.org/abs/2210.17323"
    },
    {
      "label": "Lin et al. 2023 — AWQ",
      "url": "https://arxiv.org/abs/2306.00978"
    },
    {
      "label": "Muralidharan et al. 2024 — NVIDIA Minitron pruning & distillation",
      "url": "https://arxiv.org/abs/2407.14679"
    },
    {
      "label": "Leviathan et al. 2022 — Speculative decoding",
      "url": "https://arxiv.org/abs/2211.17192"
    },
    {
      "label": "Chen et al. 2023 — Speculative sampling",
      "url": "https://arxiv.org/abs/2302.01318"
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
      "label": "Yu et al. 2022 — Orca (continuous & selective batching)",
      "url": "https://www.usenix.org/system/files/osdi22-yu.pdf"
    },
    {
      "label": "Kwon et al. 2023 — vLLM / PagedAttention",
      "url": "https://arxiv.org/abs/2309.06180"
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
      "q": "An accelerator delivers 600 TFLOP/s and 3 TB/s of HBM bandwidth. At about what decode batch size does a large MLP matmul in BF16 become compute-bound?",
      "options": [
        "About 100",
        "About 200",
        "About 400",
        "About 1,800"
      ],
      "answer": 1,
      "explain": "The ridge point is 600e12 / 3e12 = 200 FLOPs per byte. For a BF16 MLP matmul with \\(B \\ll D, F\\), the intensity is about \\(B\\), because the 2 FLOPs per multiply-add cancel the 2 bytes per element."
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
      "q": "Llama 2 13B in BF16 has 26 GB of weights and needs about 0.84 GB of KV cache per 1,024 tokens of context. At about what batch size of 2,048-token sequences does the cache match the weights?",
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
      "section": "Throughput",
      "q": "In the lecture's bandwidth-only model, raising Llama 2 13B's decode batch from 1 to 64 makes each step take 3 times as long. What happens to throughput?",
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
      "q": "In speculative sampling, the draft model gave its proposed token probability 0.5 and the target model gives it 0.3. With what probability is the token accepted?",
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
      "q": "Speculative sampling runs the target model on every drafted token, so total FLOPs go up. Why does decoding still get faster?",
      "options": [
        "The target skips its later layers whenever it checks a draft",
        "One target pass reads weights once across several tokens",
        "The draft's KV cache replaces the target's full KV cache",
        "Accepted tokens never have to pass through the target model"
      ],
      "answer": 1,
      "explain": "Sequential decode is limited by reading the weights from memory. Verifying \\(k\\) tokens in one parallel pass spreads a single read over the whole group, and the extra FLOPs use compute that was idle. Drafted tokens still go through the whole target model."
    },
    {
      "id": 13,
      "section": "Speculative",
      "q": "Medusa adds decoding heads to the target and offers a “typical acceptance” rule. What does that rule give up compared with standard speculative sampling?",
      "options": [
        "The ability to accept several drafted tokens in one round",
        "The option to run without a separate smaller draft model",
        "The reuse of the target's KV cache during verification",
        "The guarantee of sampling strictly from the target"
      ],
      "answer": 3,
      "explain": "Exactness comes from the accept-and-resample rule. Typical acceptance keeps drafts that look plausible enough under the target, which accepts more tokens but no longer reproduces the target's distribution. EAGLE keeps the exact rule."
    },
    {
      "id": 14,
      "section": "Cheaper",
      "q": "How does AWQ identify the small fraction of weights that need extra protection during low-bit post-training quantization?",
      "options": [
        "By finding the channels that hit the largest activations",
        "By finding the weights with the largest absolute magnitudes",
        "By finding the layers with the highest gradient variance",
        "By finding the heads with the widest attention entropy"
      ],
      "answer": 0,
      "explain": "AWQ observes that ~0.1–1% of weight channels interact with unusually large activation channels, so rounding errors there cause disproportionate output error. Rather than slow mixed precision, AWQ scales those salient weight channels up and divides input activations by the same factor before uniform int4 quantization."
    },
    {
      "id": 15,
      "section": "Cheaper",
      "q": "A model decodes at batch size 1, limited by HBM bandwidth, with a negligible KV cache. Its weights go from BF16 to INT4. What does the lecture's latency model predict for time per token?",
      "options": [
        "Unchanged",
        "2× lower",
        "4× lower",
        "8× lower"
      ],
      "answer": 2,
      "explain": "Latency is bytes read over bandwidth, and INT4 uses 0.5 bytes per weight against 2 for BF16. Real gains are smaller because of dequantization and other overhead: AWQ reports about 3.2×."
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
