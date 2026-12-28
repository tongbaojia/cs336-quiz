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
  "overview": "A model is trained once, but it runs for every token it serves. This lecture explains why generating text leaves a GPU mostly idle: each new token needs little arithmetic but a full read of the weights from memory. It works out the memory, latency and throughput of Llama 2 13B on one H100, then covers the four ways to do better: <strong>shrink the KV cache</strong>, <strong>shrink the weights</strong>, <strong>get several tokens from one read</strong> (speculative sampling), and <strong>keep the batch full</strong> (continuous batching, paged memory, and separate GPUs for prefill and decode).",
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
          "callout": "For a heavily used model, <strong>inference compute soon passes training compute</strong>. For a sense of scale, OpenAI's API processed about 8.6T tokens per day in late 2025, and DeepSeek-V4 Flash was trained on 32T tokens. A training token costs about 3&times; a served one, because of the backward pass (\\(6N\\) FLOPs against \\(2N\\)). At that volume, serving would pass such a training run in \\(3 \\times 32 / 8.6 \\approx 11\\) days. <strong>Agents</strong> push the total higher: a chat reply is limited by how much a person will read, and an agent's internal steps are not.",
          "kind": "key"
        },
        {
          "h": "Engines and metrics"
        },
        {
          "p": "Few teams write this software from scratch. <strong>vLLM</strong> (from Berkeley) is a common default and introduced paged KV memory. <strong>SGLang</strong> (from Stanford and Berkeley) was built for programs that call a model many times with the same prefix. <strong>TensorRT-LLM</strong> is NVIDIA's engine for its own GPUs, and <strong>llama.cpp</strong> runs models on laptops and other local machines. They are compared on three numbers:"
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
          "p": "Training sees all target tokens up front, so it processes a whole sequence in large matrix multiplications. Generation must finish token \\(t\\) before it can start token \\(t{+}1\\). It cannot parallelize across the sequence, which makes it hard to keep the arithmetic units busy."
        },
        {
          "callout": "One fact drives this lecture: decoding one sequence reads every weight from HBM and does about one FLOP per byte read. The compute units wait on memory, so every optimization either moves fewer bytes or gets more tokens out of each read.",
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
          "p": "Naive generation feeds the entire history back in at every step. One forward pass over \\(t\\) tokens costs \\(O(t^2)\\) attention FLOPs, so generating \\(T\\) tokens costs \\(O(T^3)\\). With causal masking, a past token's keys and values never change, so we can store them in HBM. This is the <strong>KV cache</strong>: two \\(H\\)-dimensional vectors for every sequence, token, layer, and KV head. It splits inference into two phases."
        },
        {
          "anim": "prefilldecode"
        },
        {
          "p": "<strong>Prefill</strong> encodes the whole \\(S\\)-token prompt in one parallel pass (\\(T{=}S\\)), just like training. It is compute-bound and sets TTFT. <strong>Decode</strong> (generation) emits one token at a time (\\(T{=}1\\)). It is sequential and memory-bound. Counting FLOPs and bytes for each layer type shows why."
        },
        {
          "p": "<strong>MLP.</strong> A gated MLP has three matrices. It does \\(6BTDF\\) FLOPs and moves \\(4BTD + 4BTF + 6DF\\) bytes, so while \\(BT\\) is small its intensity is about \\(BT\\). On Llama 2 13B, prefilling one 1,024-token prompt gives about 870, well above 295. Decoding one sequence gives 1, and it takes about 300 concurrent sequences to reach the ridge point."
        },
        {
          "p": "<strong>Attention.</strong> With MHA, FlashAttention does \\(4BSTD\\) FLOPs and moves \\(4BSD + 4BTD\\) bytes. The batch size \\(B\\) cancels. Prefill gives \\(S/2\\), which passes 295 at about 590 tokens (about 1,180 if causal masking skips half the FLOPs). Decode stays just under 1 at any batch size. GQA with \\(G\\) query heads per KV head reads fewer bytes, but that lifts decode attention only to at most \\(G\\), such as 5."
        },
        {
          "math": "I_{\\text{attn}} = \\frac{ST}{S+T} \\;\\Longrightarrow\\; \\underbrace{\\tfrac{S}{2}}_{\\text{prefill: } T=S} \\;\\gg\\; \\underbrace{\\tfrac{S}{S+1} < 1}_{\\text{decode: } T=1}"
        },
        {
          "callout": "<strong>Batching fixes only half of decode.</strong> All sequences share one copy of the MLP weights, so one read serves \\(B\\) tokens. Every sequence owns its KV cache, so attention reads \\(B\\) times as much for \\(B\\) times the work. The two phases also interfere: on a shared GPU, one long prefill stalls the token stream of every other user. The last section returns to that problem.",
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
          "p": "Decode is limited by memory bandwidth, so an optimistic latency estimate is simple: total bytes read per step divided by HBM bandwidth. (It assumes that compute overlaps perfectly with memory traffic and that launching kernels is free.) A Transformer has \\(P = 2VD + 3DFL + (2DNH + 2DKH)L\\) parameters, and one sequence's BF16 KV cache takes \\(4 \\cdot S \\cdot K \\cdot H \\cdot L\\) bytes:"
        },
        {
          "code": "# Idealized bandwidth-bound decode model (BF16 = 2 bytes/element)\nkv_cache_per_seq = S * (K * H) * L * 2 * 2   # 2 for K and V, 2 for bf16\nmemory           = 2 * num_params + B * kv_cache_per_seq\nlatency          = memory / memory_bandwidth # read all weights + KV every step\nthroughput       = B / latency               # B tokens generated in parallel",
          "lang": "python"
        },
        {
          "math": "\\text{latency} = \\frac{\\text{weight bytes} + B \\cdot \\text{KV bytes}}{\\text{memory bandwidth}}"
        },
        {
          "math": "\\text{throughput} = \\frac{B}{\\text{latency}}"
        },
        {
          "p": "Instantiate this on <strong>Llama 2 13B</strong> (\\(S{=}1024\\), \\(D{=}5120\\), \\(F{=}13824\\), \\(N{=}K{=}40\\), \\(H{=}128\\), \\(L{=}40\\), \\(V{=}32000\\)) on one H100 (80 GB HBM, 3.35 TB/s). Parameters are 13.015B (26.03 GB in BF16), and each 1,024-token sequence adds 0.84 GB of KV cache (819,200 bytes per token):"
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
          "callout": "At \\(B{=}64\\), the KV cache takes <strong>53.69 GB</strong>, more than double the 26.03 GB of weights, and together they fill an 80 GB H100. Going from 1 to 64 multiplies latency by 3.0 and throughput by 21.6. Going on to 256 would not fit, and it would add only another 1.3&times; of throughput, because by then most of the bytes read are KV cache, which batching does not share.",
          "kind": "key"
        },
        {
          "callout": "<strong>Easy parallelism</strong> launches \\(M\\) model replicas: same latency, \\(M\\times\\) throughput. <strong>Hard parallelism</strong> shards the model and KV cache across GPUs (tensor or pipeline parallelism, Lectures 7 and 8). Because prefill sets TTFT, interactive servers use small batches in prefill and large batches in decode.",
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
          "p": "Multi-head attention (MHA) gives every query head its own keys and values. <strong>Multi-query attention (MQA)</strong> went to the other extreme, one KV head for all \\(N\\) query heads, which shrinks the cache by \\(N\\) but can cost quality. <strong>Grouped-query attention (GQA)</strong> sits between them: \\(K\\) KV heads, each shared by \\(N/K\\) query heads. For Llama 2 13B, going from 40 KV heads to 8 looks like this:"
        },
        {
          "table": {
            "head": [
              "KV heads",
              "Batch B",
              "Total memory",
              "Latency (ms/tok)",
              "Throughput (tok/s)"
            ],
            "rows": [
              [
                "40 (MHA)",
                "64",
                "79.72 GB",
                "23.80",
                "2,689"
              ],
              [
                "8 (GQA)",
                "64",
                "33.41 GB",
                "9.97",
                "6,417"
              ],
              [
                "8 (GQA)",
                "256",
                "65.63 GB",
                "19.59",
                "13,068"
              ]
            ]
          }
        },
        {
          "p": "The smaller cache helps twice: each step reads less, and a batch of 256 now fits. (Fewer KV heads also trim the weights, from 26.0 to 22.7 GB.) Accuracy still has to be checked. The GQA paper found GQA close to MHA on its benchmarks, while DeepSeek-V2 (Table 8) measured a clear gap on MMLU: 41.2 against 45.2 for a 7B model."
        },
        {
          "p": "<strong>Multi-head latent attention (MLA)</strong>, from DeepSeek-V2, was designed to close that gap. It keeps all the heads and caches a compressed version of what they need: one 512-number latent \\(c = W_c h\\) per token, from which every head's keys and values can be computed. RoPE's rotation does not pass through that projection, so MLA caches 64 more numbers for position. That makes 576 values per token and layer, against \\(2 \\times 16{,}384 = 32{,}768\\) for MHA, or about <strong>57&times; fewer</strong>. At decode time the up-projections are merged into neighboring matrices, so the full keys and values are never written out. DeepSeek-V2 (Table 9) reports MLA matching or slightly beating MHA."
        },
        {
          "table": {
            "head": [
              "Variant",
              "What is cached",
              "KV cache vs MHA",
              "Pros &amp; cons today"
            ],
            "rows": [
              [
                "MHA",
                "K = N heads (K and V)",
                "1&times; (baseline)",
                "Pro: the quality baseline. Con: the cache outgrows the weights at serving batch sizes."
              ],
              [
                "MQA",
                "K = 1 head",
                "&divide; N",
                "Pro: smallest cache of the three head-sharing options. Con: can lose quality and make training unstable (GQA paper)."
              ],
              [
                "GQA",
                "1 &lt; K &lt; N heads",
                "&divide; (N/K)",
                "Pro: simple, and an MHA model can be converted with about 5% of its original training compute. Con: can trail MHA on harder tasks."
              ],
              [
                "MLA",
                "512-d latent + 64-d RoPE",
                "&asymp; &divide; 57 (at DeepSeek-V2 dims)",
                "Pro: matches MHA with a far smaller cache. Con: more complex, needs its own attention kernels, and is normally chosen before training."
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
          "p": "Even a compressed cache grows with sequence length \\(S\\). Three more ideas go after that growth:"
        },
        {
          "list": [
            "<strong>Cross-layer attention (CLA)</strong> shares keys and values between adjacent layers, as GQA shares them between heads. <em>Pro:</em> another 2&times; smaller on top of MQA, with nearly the same accuracy. <em>Con:</em> the cache still grows with \\(S\\).",
            "<strong>Local (sliding-window) attention</strong> (Longformer, Mistral 7B) lets each query see only the last \\(w\\) tokens. <em>Pro:</em> the cache stops growing. <em>Con:</em> the model can no longer look up a distant detail directly, so many models mix in some layers with global attention.",
            "<strong>DeepSeek-V4</strong> targets 1M-token contexts by alternating two layer types. <strong>Compressed Sparse Attention (CSA)</strong> merges the KV of every 4 tokens into one entry, then uses a small indexer to pick the top 512 or 1,024 entries for each query; that selection step is DeepSeek Sparse Attention (DSA), from V3.2. <strong>Heavily Compressed Attention (HCA)</strong> merges every 128 tokens and attends to all the results. Both keep the last 128 tokens uncompressed. <em>Pro:</em> at 1M tokens, V4-Pro needs 10% of V3.2's KV cache. <em>Con:</em> more machinery, and the selection can miss a token that mattered."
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
          "p": "The second family makes the model itself smaller, by storing each weight in fewer bits or by removing parts of the network."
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
                "max &plusmn;448; native on H100 and later GPUs"
              ],
              [
                "int8",
                "1",
                "[-128, 127]; cheaper hardware than fp8, inference only"
              ],
              [
                "int4",
                "0.5",
                "[-8, 7]; largest bandwidth cut for memory-bound decode, highest accuracy risk"
              ]
            ]
          }
        },
        {
          "p": "<strong>What went wrong first.</strong> Converting weights and activations directly to INT8 works for small models and starts to fail at about 6.7B parameters. In larger models a few activation features (about 0.1%) take very large values. The scale must stretch to cover them, so all the ordinary values are squeezed into a few integer levels. <strong><code>LLM.int8()</code></strong> (2022) found this and fixed it by computing the outlier features in FP16 and the rest in INT8. Accuracy recovered, but the split added overhead: models up to 6.7B ran slower than in FP16, and the main gain was memory. Later methods keep the lesson about outliers and avoid the split:"
        },
        {
          "list": [
            "<strong>FP8 (E4M3)</strong>: a floating-point format covers small and large values better than evenly spaced integers, so it needs less calibration than INT8. <em>Pro:</em> half the bytes of BF16, with native support on H100 and later GPUs. <em>Con:</em> it stops at half, while INT4 reaches a quarter.",
            "<strong>QAT (quantization-aware training)</strong>: simulates the rounding during training so the weights adapt to it. DeepSeek-V4 trains its expert weights this way for FP4. <em>Pro:</em> best accuracy at very low precision. <em>Con:</em> needs a training run.",
            "<strong>PTQ (post-training quantization)</strong>: sets the scales afterwards, using a small calibration set. <strong>GPTQ</strong> quantizes weights a few at a time and adjusts the remaining ones to cancel the error so far. <em>Pro:</em> cheap, and works on any finished model. <em>Con:</em> the result depends on the calibration data; AWQ's authors argue that GPTQ can overfit it.",
            "<strong>AWQ (activation-aware weight quantization)</strong>: a PTQ method that protects the weights that meet large activations, while storing every weight in INT4. <em>Pro:</em> 4&times; less weight memory than FP16. <em>Con:</em> only the weights shrink, so decode gains far more than compute-bound prefill."
          ]
        },
        {
          "callout": "<strong>How AWQ protects weights without mixing formats:</strong> only about 0.1&ndash;1% of the weights matter most, namely those multiplied by large activations. AWQ scales their channels up by \\(s\\) before rounding and divides the matching activations by \\(s\\). The product is unchanged, since \\((W{\\cdot}s)(s^{-1}X) = WX\\), but the rounding error on those weights is relatively smaller. The paper reports a 3.2&times; average speedup over FP16. Part of that comes from the authors' faster inference engine, since the FP16 baseline ran on Hugging Face code.",
          "kind": "pitfall"
        },
        {
          "h": "Structured pruning and distillation"
        },
        {
          "p": "Structured pruning removes whole layers, attention heads, or hidden dimensions, then repairs the smaller model by distillation, as in NVIDIA's Minitron (2024). <strong>Pro:</strong> it cuts prefill FLOPs as well as decode memory, and the result is an ordinary dense model. <strong>Con:</strong> it removes capacity for good and needs a distillation run. The steps:"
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
          "p": "Typical pairs are a 70B target with an 8B draft, or an 8B target with a 1B draft. Distilling the draft toward the target raises \\(\\alpha\\). <strong>Pro:</strong> the output distribution is unchanged, and Leviathan et al. measured 2&ndash;3&times; faster decoding on T5-XXL at batch size 1. <strong>Con:</strong> the gain comes from idle compute, so it fades as larger batches use that compute up. A separate draft also takes memory, and a low \\(\\alpha\\) with a large \\(k\\) runs slower than plain decoding."
        },
        {
          "callout": "<strong>Drafting without a second model:</strong> <strong>Medusa</strong> adds extra heads to the target that guess several future tokens at once. <strong>EAGLE</strong> feeds the target's own hidden features into a small draft layer. EAGLE keeps the exact accept rule. Medusa also offers \"typical acceptance\", which accepts more tokens per round but no longer samples strictly from \\(q\\).",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "batching-serving",
      "title": "Handling dynamic workloads: continuous batching and PagedAttention",
      "blocks": [
        {
          "p": "Training feeds neat rectangular batches of shape \\((B, S)\\). Live traffic is ragged in three ways: (1) requests arrive and finish at different times, (2) many share a prefix, such as a system prompt, and (3) prompts and outputs have different lengths, so padding wastes compute and memory."
        },
        {
          "h": "Continuous and selective batching (Orca)"
        },
        {
          "p": "Static batching holds a group of requests together until the longest one finishes, so finished slots sit idle and new arrivals wait. <strong>Continuous batching</strong> (Orca, OSDI 2022) schedules one decode step at a time: after every step, finished sequences leave and waiting requests enter."
        },
        {
          "anim": "contbatch"
        },
        {
          "p": "The requests in the batch now have different lengths, for example 3, 9, and 5, which no longer form a rectangle. Orca handles this with <strong>selective batching</strong>:"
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
          "p": "Before vLLM, engines reserved one contiguous KV buffer per request, sized for the longest output it might produce. Most of it went unused: the vLLM authors measured that only 20&ndash;38% of KV memory held actual tokens. Some was reserved but never filled (<strong>internal fragmentation</strong>), and some was lost in gaps between buffers of different sizes (<strong>external fragmentation</strong>). Wasted memory means smaller batches, so lower throughput."
        },
        {
          "p": "<strong>PagedAttention</strong> (vLLM, 2023) borrows virtual memory from operating systems. It cuts each sequence's cache into small fixed-size <strong>blocks</strong>, allocates them on demand, and uses a table to record where each one lives. <strong>Pro:</strong> the only waste left is the unfilled part of each last block, and sequences with the same prefix can point at the same blocks, copying one only when they diverge (<strong>copy-on-write</strong>). The paper reports 2&ndash;4&times; higher throughput at the same latency. <strong>Con:</strong> looking up scattered blocks makes the attention kernel itself 20&ndash;26% slower."
        },
        {
          "h": "RadixAttention and prefill/decode disaggregation"
        },
        {
          "list": [
            "<strong>RadixAttention (SGLang).</strong> <em>Problem:</em> an agent sends the same long prefix on every call, yet a normal engine drops the cache when a request ends and recomputes it next time. <em>Idea:</em> keep finished caches in a tree of shared prefixes and evict the least recently used. The next call skips prefill for the part it shares. <em>Price:</em> the request must reach the machine that holds its prefix, so the cluster router has to track where caches live.",
            "<strong>Prefill/decode disaggregation</strong> (Splitwise, DistServe). <em>Problem:</em> continuous batching puts prefill and decode in the same steps, so one long prompt makes everyone else's next token late. Cutting prefills into chunks softens this but does not remove it. <em>Idea:</em> run each phase on its own GPUs, sized and batched for that phase. In DistServe's 13B example, two prefill GPUs plus one decode GPU serve 2.1&times; more requests per GPU than running both phases together. <em>Price:</em> each request's KV cache must be sent between GPUs, which needs a fast link."
          ]
        },
        {
          "callout": "Two kinds of fix for the same memory bottleneck. <strong>Lossy</strong> ones (smaller KV cache, quantization, pruning) shrink what each step reads, so accuracy must be checked. <strong>Lossless</strong> ones (speculative sampling, continuous batching, paging, prefix reuse, disaggregation) recover wasted hardware and leave the output distribution alone.",
          "kind": "key"
        }
      ]
    }
  ],
  "takeaways": [
    "<strong>Inference is the recurring cost.</strong> Training is paid once; inference is paid on every served token, evaluation, and RL rollout. A training token costs about 3&times; a served one, so at 8.6T tokens per day, serving passes a 32T-token training run in about 11 days.",
    "<strong>Prefill is compute-bound; decode is memory-bound.</strong> An H100 needs about 295 FLOPs per byte to stay busy. In decode, the MLP reaches about \\(B\\), because sequences share the weights. MHA attention stays below 1, because each sequence owns its KV cache.",
    "<strong>Batching trades latency for throughput until memory runs out.</strong> For Llama 2 13B with 1,024-token sequences on one H100, going from \\(B{=}1\\) to 64 costs 3.0&times; the latency for 21.6&times; the throughput. The cache is then 53.7 GB against 26.0 GB of weights, and 80 GB is full.",
    "<strong>Smaller KV caches (lossy).</strong> GQA shares KV heads and is simple. MLA caches a small latent (about 57&times; smaller) and keeps MHA's quality, with more complexity. For very long contexts, models add local windows or, in DeepSeek-V4, compressed and sparse attention.",
    "<strong>Smaller weights (lossy).</strong> Direct INT8 broke on activation outliers. <code>LLM.int8()</code> found the cause but ran slowly; FP8, GPTQ, and AWQ avoid its mixed formats. Pruning with distillation also cuts prefill FLOPs.",
    "<strong>Speculative sampling (lossless).</strong> A draft \\(p\\) proposes \\(k\\) tokens and the target \\(q\\) checks them in one pass, so one read of the weights covers several tokens. Accepting with probability \\(\\min(1, q/p)\\) and resampling the first rejection from \\(\\max(q{-}p, 0)\\), normalized, gives exact samples from \\(q\\). The gain fades at large batch sizes.",
    "<strong>Keeping the hardware full (lossless).</strong> Continuous batching refills finished slots at every step, PagedAttention stops wasting KV memory, RadixAttention reuses prefixes across calls, and prefill/decode disaggregation keeps long prompts from stalling live streams."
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
      "label": "Brandon et al. 2024 — Cross-layer attention (CLA)",
      "url": "https://arxiv.org/abs/2405.12981"
    },
    {
      "label": "DeepSeek-AI 2026 — DeepSeek-V4 (CSA and HCA)",
      "url": "https://arxiv.org/abs/2606.19348"
    },
    {
      "label": "Micikevicius et al. 2022 — FP8 formats",
      "url": "https://arxiv.org/abs/2209.05433"
    },
    {
      "label": "Dettmers et al. 2022 — LLM.int8()",
      "url": "https://arxiv.org/abs/2208.07339"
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
    },
    {
      "label": "Zheng et al. 2024 — SGLang / RadixAttention",
      "url": "https://arxiv.org/abs/2312.07104"
    },
    {
      "label": "Patel et al. 2024 — Splitwise (splitting prefill and decode)",
      "url": "https://arxiv.org/abs/2311.18677"
    },
    {
      "label": "Zhong et al. 2024 — DistServe (prefill/decode disaggregation)",
      "url": "https://arxiv.org/abs/2401.09670"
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
      "q": "Raising the decode batch from 1 to 64 raises MLP intensity about 64-fold but leaves multi-head attention intensity just under 1. Why?",
      "options": [
        "Each sequence reads its own keys and values, so bytes grow with FLOPs",
        "Attention projections outweigh the MLP matrices, so they dominate the reads",
        "The softmax runs one sequence at a time, so added sequences have to wait",
        "Shorter sequences are padded, so most of the added FLOPs are wasted"
      ],
      "answer": 0,
      "explain": "MLP weights are shared, so one read serves all 64 sequences. KV caches are private to each sequence: 64 times the FLOPs needs 64 times the bytes, so MHA stays at \\(S/(S+1) < 1\\) (and even GQA caps out at group size \\(G\\), independent of batch size)."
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
        "Unused slots in each sequence's final block",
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
      "explain": "About 0.1–1% of the weights matter most: those multiplied by large activations, where a small rounding error becomes a large output error. AWQ scales their channels up before rounding and divides the activations to match. A large weight is the tempting choice, but if its input is close to zero its error barely reaches the output."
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
      "explain": "Latency is bytes read over bandwidth, and INT4 uses 0.5 bytes per weight against 2 for BF16. The 2× answer would fit INT8 or FP8. Measured gains are usually smaller because of dequantization and other overhead."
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
