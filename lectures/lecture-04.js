/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 4,
  "estMinutes": 22,
  "topics": [
    "linear attention",
    "Mamba-2",
    "Gated DeltaNet",
    "sparse attention",
    "MoE",
    "load balancing",
    "expert parallelism",
    "DeepSeek"
  ],
  "overview": "Both sublayers of a dense Transformer charge full cost on every token: self-attention scales as \\(O(n^2)\\) in context length, and the dense FFN runs every stored weight on every token. Lecture 4 tackles both with conditional, budgeted computation. The first half covers <strong>attention alternatives</strong>: linear attention via matrix associativity and its parallel/recurrent duality, gated recurrences (Mamba-2, Gated DeltaNet), hybrid linear/softmax stacks, and DeepSeek Sparse Attention (DSA). The second half covers <strong>Mixture of Experts (MoE)</strong>: decoupling parameter capacity (\\(\\propto N\\)) from per-token FLOPs (\\(\\propto k\\)), routing variants, load balancing (Switch auxiliary loss, router z-loss, DeepSeek-V3 bias balancing), expert parallelism and LatentMoE, sparse upcycling, and DeepSeek-MoE V1→V3.",
  "sections": [
    {
      "id": "linear-attention",
      "title": "Long context & linear attention",
      "blocks": [
        {
          "p": "Context windows grew from 512 tokens in GPT-1 and 2K in GPT-3 to 1M+ in Gemini 1.5 and 10M in Llama 4 Scout. In a dense Transformer block, feed-forward cost scales linearly with sequence length \\(n\\), whereas full self-attention scores every query against every key and scales as \\(O(n^2)\\). Past a few thousand tokens, attention overtakes the FFN and dominates latency; during decoding, its KV cache also grows linearly with \\(n\\)."
        },
        {
          "p": "Two established tools already help: interleaving cheap local (sliding-window) layers with occasional global attention (e.g., 1 global per 7 local), and kernel engineering such as FlashAttention, which avoids materializing the \\(n\\times n\\) matrix in HBM. FlashAttention gives large constant-factor speedups, though its arithmetic stays \\(O(n^2)\\). Pushing to millions of tokens motivates more radical changes."
        },
        {
          "p": "Write standard attention with \\(Q, K \\in \\mathbb{R}^{n\\times d_k}\\) and \\(V \\in \\mathbb{R}^{n\\times d_v}\\) as \\(\\mathrm{Attn}(Q, K, V) = \\rho(QK^\\top)V\\), where \\(\\rho\\) applies causal masking and row-wise softmax. Forming \\(QK^\\top\\) first costs \\(n^2 d_k + n^2 d_v\\) multiply-adds (\\(2 n^2 (d_k + d_v)\\) FLOPs). Drop the softmax so \\(\\rho\\) is the identity, and matrix multiplication becomes associative (Shen et al. 2018; Katharopoulos et al. 2020 for kernelized feature maps):"
        },
        {
          "math": "\\begin{aligned}(QK^\\top)V &= Q(K^\\top V), \\\\ n^2 d_k + n^2 d_v &\\longrightarrow 2 n d_k d_v \\text{ multiply-adds}\\end{aligned}"
        },
        {
          "p": "Computing \\(K^\\top V \\in \\mathbb{R}^{d_k \\times d_v}\\) first eliminates the \\(n\\times n\\) grid and cuts work by a factor of \\(n / d\\) (when \\(d_k = d_v = d\\)). At \\(n = 128{,}000\\) and \\(d = 128\\), that is a 1,000× reduction in multiplications."
        },
        {
          "anim": "attnorder"
        },
        {
          "p": "For causal sequences, accumulating \\(K^\\top V\\) one token at a time turns linear attention into an RNN with a fixed-size matrix state \\(S_t \\in \\mathbb{R}^{d_k\\times d_v}\\):"
        },
        {
          "math": "S_t \\;=\\; S_{t-1} + k_t v_t^\\top, \\qquad y_t \\;=\\; q_t^\\top S_t"
        },
        {
          "p": "Expanding the sum gives \\(y_t = \\sum_{i=1}^{t} (q_t^\\top k_i) v_i^\\top\\): the state \\(S_t\\) works as an associative fast-weight memory. This yields a <strong>parallel/recurrent duality</strong>: training runs in parallel across tokens via chunkwise matrix products on GPUs, while autoregressive decoding updates \\(S_t\\) in \\(O(1)\\) time and fixed memory per token instead of scanning a growing KV cache. Weighting \\(S_{t-1}\\) by a fixed scalar decay \\(\\gamma\\) produces RetNet."
        },
        {
          "p": "At frontier scale, <strong>MiniMax M1</strong> (and MiniMax-Text-01) uses a <strong>7:1 hybrid</strong> of 7 linear (Lightning) attention layers to 1 full softmax layer alongside MoE. Its generation FLOPs scale nearly linearly out to 128K tokens, using less than a third of DeepSeek-R1's FLOPs at 128K while remaining competitive on reasoning and long-context benchmarks."
        },
        {
          "callout": "Dropping softmax is the lossy architectural step: linear attention does <strong>not</strong> compute the same function as softmax attention. Once softmax is removed, the parallel form \\(Q(K^\\top V)\\) and the recurrent form \\(S_t = S_{t-1} + k_t v_t^\\top\\) are exact mathematical duals.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "gated-and-sparse",
      "title": "Gated recurrences, hybrids & sparse attention",
      "blocks": [
        {
          "p": "Plain linear attention can only add new outer products to \\(S_t\\); old values accumulate forever and interfere with updates. Two gated generalizations make fixed-size states far more expressive while preserving parallel training."
        },
        {
          "p": "<strong>Mamba-2</strong> adds an input-dependent scalar retention gate \\(\\gamma_t = f(x_t)\\) and a direct value pass-through \\(D\\) (Dao &amp; Gu 2024). Because \\(\\gamma_t\\) depends on the current input \\(x_t\\) rather than recursively on \\(S_{t-1}\\), every decay factor can be computed in parallel and the parallel/recurrent duality still holds:"
        },
        {
          "math": "\\begin{aligned}S_t &= \\gamma_t S_{t-1} + k_t v_t^\\top, \\\\ y_t &= q_t^\\top S_t + v_t^\\top D\\end{aligned}"
        },
        {
          "p": "<strong>Gated DeltaNet</strong> adds a second input-dependent gate \\(\\beta_t = g(x_t)\\) that controls whether to write and selectively erases whatever was already stored along the current key direction \\(k_t\\) before inserting \\(v_t\\) (Yang et al. 2024; linked to fast-weight programmers and test-time training):"
        },
        {
          "math": "\\begin{aligned}S_t &= \\gamma_t\\big(I - \\beta_t k_t k_t^\\top\\big) S_{t-1} + \\beta_t k_t v_t^\\top, \\\\ y_t &= q_t^\\top S_t\\end{aligned}"
        },
        {
          "p": "Setting \\(\\beta_t = 0\\) leaves memory untouched (a no-op write). When \\(k_t\\) is unit-normalized and \\(\\beta_t = 1\\), the factor \\(I - k_t k_t^\\top\\) projects out the old component along \\(k_t\\) so \\(k_t^\\top S_t\\) becomes \\(v_t\\) cleanly instead of summing old and new values. Still, a state of dimension \\(d_k \\times d_v\\) has finite capacity: once more distinct keys arrive than dimensions can separate, even Gated DeltaNet starts overwriting earlier entries."
        },
        {
          "anim": "fixedstate"
        },
        {
          "p": "That finite-capacity ceiling explains why production models are <strong>hybrids</strong> rather than pure recurrences. <strong>Nemotron 3</strong> (e.g., Nemotron-3-Nano-30B-A3B) interleaves Mamba-2 and MoE layers with a few full-attention layers, reaching roughly 3.3× the throughput of comparable pure-attention MoEs at long context. <strong>Qwen 3.5 / Qwen3-Next</strong> uses a <strong>3:1</strong> Gated DeltaNet to full-attention hybrid (+ MoE), pushing relative decode throughput past 10× at 32K–128K compared to Qwen3-32B. Controlled studies on RULER recall (Wang et al. 2025) confirm the pattern: small hybrid ratios (3:1 or 6:1) match full-attention recall closely, whereas all-recurrent models drop sharply on needle-in-a-haystack and QA retrieval."
        },
        {
          "p": "<strong>DeepSeek Sparse Attention (DSA)</strong> takes a different path: keep the full KV cache and preserve exact softmax attention, but run it only on the top-\\(k\\) past tokens selected by a lightweight <strong>lightning indexer</strong> (DeepSeek-V3.2, GLM-5):"
        },
        {
          "math": "\\begin{aligned}I_{t,s} &= \\sum_{j=1}^{H^I} w_{t,j}^I\\,\\mathrm{ReLU}\\big(q_{t,j}^I \\cdot k_s^I\\big), \\\\ u_t &= \\mathrm{Attn}\\Big(h_t,\\ \\big\\{c_s \\mid I_{t,s} \\in \\mathrm{TopK}_k(I_{t,:})\\big\\}\\Big)\\end{aligned}"
        },
        {
          "p": "The indexer still scores every query against every past key, so it remains \\(O(n^2)\\) asymptotically. Its win comes from constants: a few tiny heads \\(H^I\\), low dimension \\(d^I\\), ReLU activation, and FP8 execution make scoring cheap, while expensive full-precision attention runs over a fixed budget of \\(k\\) tokens. Even better, DSA can be <strong>adapted post-hoc</strong> after standard dense short-context pretraining. On DeepSeek-V3.2, 128K decode cost falls from roughly $2.20 to $0.30 per million tokens (prefill from ~$0.68 to ~$0.19). On GLM-4.7-Flash, freezing the base model and warming up only the indexer drops 128K RULER accuracy from 79.21 to 71.35, while jointly training both for 150B tokens recovers 78.86."
        },
        {
          "table": {
            "head": [
              "Mechanism",
              "Sequence scaling",
              "Decode state",
              "Trade-off &amp; example"
            ],
            "rows": [
              [
                "Full softmax",
                "\\(O(n^2 d)\\)",
                "Growing KV cache \\(O(n)\\)",
                "Exact retrieval; slow at long context"
              ],
              [
                "Linear attention",
                "\\(O(n d^2)\\)",
                "Fixed \\(d_k\\times d_v\\) state",
                "Additive only; MiniMax M1 (7:1 hybrid)"
              ],
              [
                "Mamba-2",
                "\\(O(n d^2)\\)",
                "Fixed \\(d_k\\times d_v\\) state",
                "Input-gated decay; Nemotron 3 hybrid"
              ],
              [
                "Gated DeltaNet",
                "\\(O(n d^2)\\)",
                "Fixed \\(d_k\\times d_v\\) state",
                "Selective erase + write; Qwen 3.5 (3:1 hybrid)"
              ],
              [
                "DSA (sparse)",
                "Cheap \\(O(n^2)\\) index + \\(O(nkd)\\)",
                "Full KV cache",
                "Post-hoc adaptable; DeepSeek-V3.2, GLM-5"
              ]
            ]
          }
        },
        {
          "callout": "DSA's hard top-\\(k\\) token selection introduces the same theme that governs the second half of this lecture: <strong>conditional computation via top-\\(k\\) selection</strong> works well at scale even though top-\\(k\\) is non-differentiable, provided the training recipe is right. Mixture of Experts applies that exact principle to the FFN.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "why-moe",
      "title": "Mixture of Experts: capacity without compute",
      "blocks": [
        {
          "p": "A standard Transformer block spends roughly two-thirds of its parameters in the FFN. A <strong>sparse MoE</strong> replaces that single FFN with \\(N\\) parallel expert FFNs \\(E_1,\\dots,E_N\\) and a lightweight router that activates only \\(k\\) of them per token (1 or 2 in early models, 4 to 8 with modern smaller experts). Total capacity scales with \\(N\\), while per-token compute scales with \\(k\\):"
        },
        {
          "math": "\\underbrace{|\\theta|}_{\\text{capacity}\\;\\propto\\;N} \\qquad\\text{decoupled from}\\qquad \\underbrace{\\text{FLOPs}/\\text{token}}_{\\text{compute}\\;\\propto\\;k}, \\qquad k \\ll N"
        },
        {
          "p": "Four empirical properties explain why MoEs dominate open frontier models: (1) at fixed FLOPs, more parameters yield lower loss (Fedus et al. 2021); (2) they train faster to a target loss (OLMoE reaches dense quality in a fraction of the FLOPs); (3) they match much larger dense peers at matched active parameters — Mixtral 8×7B (~47B total, ~13B active) roughly matches Llama-2 70B; (4) experts shard cleanly across devices. The price is weight memory, multi-node all-to-all communication, and heuristic, sometimes unstable routing objectives."
        },
        {
          "table": {
            "head": [
              "Axis",
              "Dense FFN",
              "Sparse MoE (top-k of N)"
            ],
            "rows": [
              [
                "Total parameters",
                "1×",
                "≈ N× (every expert stored)"
              ],
              [
                "Active params / token",
                "all",
                "≈ k/N of the FFN params"
              ],
              [
                "FLOPs / token",
                "1×",
                "≈ k× one FFN (≪ N×)"
              ],
              [
                "Weight VRAM",
                "1×",
                "≈ N× (<strong>no saving</strong>)"
              ],
              [
                "Extra machinery",
                "—",
                "router + all-to-all + balance loss"
              ]
            ]
          }
        },
        {
          "callout": "The bet behind MoE: <strong>capacity is cheap, compute is expensive.</strong> Parameters cost memory (you can add GPUs); FLOPs sit on the critical path of every forward pass. MoE spends the cheaper resource to save the expensive one, storing knowledge a token can look up without forcing every token to execute it.",
          "kind": "insight"
        },
        {
          "callout": "An MoE does <strong>not</strong> shrink your memory footprint: all \\(N\\) experts must stay resident, so weight VRAM scales with <em>total</em> rather than active parameters. A 47B MoE still needs ~47B-parameters worth of HBM even though it computes like a 13B model.",
          "kind": "pitfall"
        },
        {
          "chart": "moeactive"
        },
        {
          "list": [
            "<strong>Shazeer et al. 2017</strong>: sparsely-gated MoE between LSTMs with noisy top-\\(k\\) gating and a load-balance loss, scaled to 137B parameters.",
            "<strong>GShard</strong> (Lepikhin 2020): top-2 routing scaled to 600B parameters for translation; introduces per-expert capacity limits and auxiliary balance loss.",
            "<strong>Switch Transformer</strong> (Fedus 2021): top-<strong>1</strong> routing to 1.6T parameters; defines the capacity factor and selective-fp32 router stability.",
            "<strong>GLaM / ST-MoE</strong>: GLaM scales decoder-only MoE LMs; ST-MoE (Zoph 2022) adds the router z-loss.",
            "<strong>Mixtral, DBRX, Grok</strong> (2024): open softmax top-2 and top-4 decoder MoEs.",
            "<strong>DeepSeek-MoE, Qwen-MoE, Nemotron 3</strong>: fine-grained + shared experts; <strong>DeepSeek-V3</strong> (671B total / 37B active) introduces aux-loss-free bias balancing."
          ]
        }
      ]
    },
    {
      "id": "anatomy",
      "title": "Anatomy of an MoE layer",
      "blocks": [
        {
          "p": "Almost every production MoE replaces the MLP; routing attention heads is rare (ModuleFormer, JetMoE). Three choices distinguish designs: the <strong>routing function</strong>, <strong>expert granularity</strong>, and the <strong>training objective</strong>. The forward pass is a gate-weighted sum over the selected experts:"
        },
        {
          "math": "y(x) \\;=\\; \\sum_{i \\in \\mathcal{T}(x)} g_i(x)\\, E_i(x), \\qquad \\mathcal{T}(x) = \\mathrm{TopK}_k\\big(h(x)\\big), \\qquad h(x) = W_r\\,x"
        },
        {
          "p": "The router \\(W_r\\) is a tiny linear layer (\\(d_{\\text{model}} \\to N\\)) with negligible FLOPs. For each token, it computes affinities \\(h(x)\\), selects the top-\\(k\\) experts, maps their scores to gate weights \\(g_i\\), dispatches the token to those experts, and combines the outputs weighted by \\(g_i\\). Standard softmax gating computes:"
        },
        {
          "math": "g_i(x) \\;=\\; \\frac{\\exp\\!\\big(h_i(x)\\big)}{\\sum_{j=1}^{N}\\exp\\!\\big(h_j(x)\\big)}"
        },
        {
          "code": "def moe_layer(x, W_r, experts, k):\n    # x: (T, D);  N experts;  top-k routing\n    h = x @ W_r                      # (T, N) affinities (run in fp32)\n    p = softmax(h, dim=-1)\n    gate, idx = p.topk(k, dim=-1)    # token-choice top-k\n    gate = gate / gate.sum(-1, keepdim=True)   # renormalize selected\n    y = zeros_like(x)\n    for j in range(k):                # scatter to chosen experts\n        e = idx[:, j]\n        y += gate[:, j, None] * apply_per_token_expert(experts, e, x)\n    return y",
          "lang": "python"
        },
        {
          "callout": "Where normalization sits varies across models. <strong>Softmax-then-TopK</strong> (DeepSeek V1–V2, Grok, Qwen) computes softmax over all \\(N\\) logits and keeps the top-\\(k\\) weights as-is. <strong>TopK-then-softmax</strong> (Mixtral, DBRX) selects first and renormalizes only the chosen \\(k\\) so gates sum to 1 (equivalent to the renormalized snippet above). DeepSeek-V3 replaces softmax with a per-expert <em>sigmoid</em> affinity, then normalizes the selected top-\\(k\\) gates.",
          "kind": "note"
        },
        {
          "callout": "Despite the name 'expert', a linear router does not cleanly divide text into human domains like medicine or law. Observed specialization is often shallow and lexical: punctuation, code syntax, whitespace, or specific character sets.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "routing",
      "title": "Routing: who chooses whom",
      "blocks": [
        {
          "p": "Most routing reduces to 'choose top-\\(k\\)', either with tokens choosing experts, experts choosing tokens, or a global matching solver. That single choice governs load balance, causality, and whether tokens can be dropped."
        },
        {
          "table": {
            "head": [
              "Routing",
              "Who selects",
              "Balance",
              "Failure mode"
            ],
            "rows": [
              [
                "Token-choice top-k",
                "token picks k experts",
                "none (needs aux loss or bias)",
                "collapse; capacity overflow drops"
              ],
              [
                "Expert-choice",
                "expert picks its top tokens",
                "exact by construction",
                "some tokens get 0 experts; non-causal"
              ],
              [
                "Global / linear assignment",
                "solve a matching",
                "balanced",
                "expensive (Sinkhorn / BASE overhead)"
              ]
            ]
          }
        },
        {
          "p": "In practice almost every large MoE uses <strong>token-choice top-k</strong>. Switch runs top-1; GShard, Mixtral, MiniMax, and Grok use 2; Qwen-MoE and DBRX use 4; DeepSeek routes 6 to 8 fine-grained experts. Top-1 minimizes compute and dispatch traffic but gives the router a weak learning signal; \\(k \\ge 2\\) lets gradients compare experts at the cost of extra compute and communication."
        },
        {
          "table": {
            "head": [
              "",
              "Top-1 (Switch)",
              "Top-k, k ≥ 2 (most MoEs)"
            ],
            "rows": [
              [
                "Compute / token",
                "one FFN",
                "k FFNs"
              ],
              [
                "Router signal",
                "weak (single winner)",
                "richer (ranks k experts)"
              ],
              [
                "Balance pressure",
                "high (1 winner/token)",
                "lower"
              ],
              [
                "Examples",
                "Switch Transformer",
                "Mixtral, Qwen, DeepSeek"
              ]
            ]
          }
        },
        {
          "callout": "Other baselines appear in the literature: fixed <strong>hashing</strong> is a surprisingly strong non-learned baseline (Roller 2021); <strong>RL</strong> over discrete routes is principled (Bengio 2013; Clark 2020) because unselected experts yield no reward, yet high gradient variance and complexity keep it out of production; <strong>linear-assignment / BASE layers</strong> (Lewis 2021, Clark 2022) enforce balance at the cost of solving a matching problem each step.",
          "kind": "connection"
        },
        {
          "callout": "Token-choice gives no balance guarantee on its own, so it needs a balancing objective and can overflow fixed capacities. Expert-choice flips the failure: load is perfectly even, yet unpopular tokens can receive <strong>zero</strong> experts, and ranking tokens across the sequence breaks autoregressive causality.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "load-balancing",
      "title": "Load balancing & the training objective",
      "blocks": [
        {
          "p": "Hardware utilization requires even expert loads: idle experts waste devices, and overloaded ones create stragglers or drop tokens. Left unconstrained, sparse routing falls into a rich-get-richer loop called <strong>expert collapse</strong>, where a few experts get slightly more updates, grow stronger, attract even more tokens, and starve the rest. Early work tried Gaussian noise (Shazeer 2017) or multiplicative jitter (Switch, later dropped in ST-MoE), while RL suffers high variance. Practice relies on heuristic load-balancing objectives. The Switch Transformer auxiliary loss is the template:"
        },
        {
          "math": "\\mathcal{L}_{\\text{bal}} \\;=\\; \\alpha\\,N \\sum_{i=1}^{N} f_i\\, P_i, \\qquad f_i = \\tfrac{1}{T}\\sum_{x}\\mathbf{1}\\{\\arg\\max_j p_j(x) = i\\}, \\qquad P_i = \\tfrac{1}{T}\\sum_{x} p_i(x)"
        },
        {
          "p": "Here \\(f_i\\) is the hard fraction of tokens routed to expert \\(i\\), and \\(P_i\\) is its mean soft probability. When soft and hard loads agree (\\(P_i \\approx f_i\\)), the loss is approximately \\(\\alpha N\\sum_i f_i^2\\): equal to \\(\\alpha\\) under uniform load (\\(f_i = P_i = 1/N\\)) and \\(\\alpha N\\) under complete collapse (an \\(N\\times\\) jump). Because \\(f_i\\) is a piecewise-constant argmax count with zero gradient almost everywhere, gradients flow strictly through \\(P_i\\): \\(\\partial \\mathcal{L}_{\\text{bal}}/\\partial p_i(x) = \\frac{\\alpha N}{T} f_i\\). Overloaded experts have larger \\(f_i\\) and get pushed down hardest."
        },
        {
          "callout": "The trick multiplies a <strong>non-differentiable</strong> load count \\(f_i\\) by a <strong>differentiable</strong> soft probability \\(P_i\\). You cannot backprop through the discrete argmax, so you penalize the soft probability of whichever experts win too often, steering load toward balance without differentiating the selection.",
          "kind": "insight"
        },
        {
          "p": "Even with a balancing loss, batch loads fluctuate, so GShard and Switch enforce a fixed per-expert <strong>capacity</strong>. Overflow tokens are dropped and skip the FFN on the residual path alone. The capacity factor \\(f_{\\text{cap}}\\) trades dropped tokens against empty padding slots:"
        },
        {
          "math": "\\text{capacity} \\;=\\; f_{\\text{cap}}\\cdot\\frac{k\\,T}{N}\\ \\text{tokens/expert}, \\qquad \\text{overflow}\\ \\to\\ \\text{dropped (residual only)}"
        },
        {
          "chart": "capacity"
        },
        {
          "p": "DeepSeek's modern recipe layers three ideas: <strong>fine-grained experts</strong> (splitting each FFN into smaller sub-experts and routing more of them for far more combinations per FLOP), <strong>shared experts</strong> (always-on experts that absorb common knowledge so routed experts can specialize), and <strong>aux-loss-free balancing</strong>. Instead of adding a competing gradient to the router, V3 adds a per-expert bias \\(b_i\\) to the <em>selection</em> score only and updates it online toward even load, leaving the final gate weight untouched (paired with a light sequence-wise auxiliary safeguard):"
        },
        {
          "math": "\\mathcal{T}(x) = \\mathrm{TopK}_k\\big(s(x) + b\\big), \\qquad g_i \\propto s_i(x), \\qquad b_i \\leftarrow b_i + \\gamma\\,\\mathrm{sign}\\big(\\bar c - c_i\\big)"
        },
        {
          "anim": "moeroute"
        },
        {
          "table": {
            "head": [
              "Model",
              "Routed",
              "Active",
              "Shared",
              "Fine-grained"
            ],
            "rows": [
              [
                "GShard",
                "2048",
                "2",
                "0",
                "—"
              ],
              [
                "Switch (XXL, 395B)",
                "64",
                "1",
                "0",
                "—"
              ],
              [
                "Mixtral",
                "8",
                "2",
                "0",
                "—"
              ],
              [
                "DBRX",
                "16",
                "4",
                "0",
                "—"
              ],
              [
                "DeepSeek-V1",
                "64",
                "6",
                "2",
                "1/4"
              ],
              [
                "Qwen1.5-MoE",
                "60",
                "4",
                "4",
                "1/8"
              ],
              [
                "DeepSeek-V3",
                "256",
                "8",
                "1",
                "1/14"
              ],
              [
                "OLMoE",
                "64",
                "8",
                "0",
                "1/8"
              ],
              [
                "MiniMax",
                "32",
                "2",
                "0",
                "~1/4"
              ],
              [
                "Llama 4 Maverick",
                "128",
                "1",
                "1",
                "1/2"
              ]
            ]
          }
        },
        {
          "callout": "Auxiliary losses directly fight the language-modeling loss: too large an \\(\\alpha\\) hurts perplexity, while too small causes collapse (ablations without balancing collapse onto ~2 experts). DeepSeek-V3's bias rule avoids injecting a competing gradient into the gate, though it still retains a light sequence-wise auxiliary term. Evidence on shared experts is also mixed: DeepSeek reports gains, whereas OLMoE's ablations found gains from fine-grained experts and none from shared ones.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "systems",
      "title": "Systems: all-to-all, LatentMoE & stability",
      "blocks": [
        {
          "p": "MoEs add a fourth scaling axis alongside data, tensor, and pipeline parallelism: <strong>expert parallelism (EP)</strong>. Each expert FFN fits naturally on its own device, which is why sparse models scale so well once interconnect bandwidth can keep up."
        },
        {
          "list": [
            "<strong>Expert parallelism (EP):</strong> shard the \\(N\\) experts across devices so each device holds \\(N / \\text{EP}\\) experts.",
            "<strong>Two all-to-all collectives per layer:</strong> a <em>dispatch</em> sends each token's activations to its chosen experts' devices, and a <em>combine</em> gathers the weighted outputs back.",
            "<strong>MegaBlocks (Gale 2022):</strong> casts MoE execution as grouped block-sparse matmuls, eliminating capacity-factor padding waste and token drops.",
            "<strong>LatentMoE (Nemotron 3):</strong> down-projects activations into a narrower latent vector before all-to-all dispatch, runs routed experts in that latent space, and up-projects after combine (while keeping the shared expert at full hidden width), directly shrinking communication volume per token."
          ]
        },
        {
          "callout": "All-to-all is the systems bottleneck. It is bandwidth-bound, scales with tokens × hidden width, and stalls on stragglers: one overloaded expert makes every device wait at the combine collective. Multi-node MoE pays off only when interconnect bandwidth (NVLink/InfiniBand) lets communication hide behind expert compute.",
          "kind": "pitfall"
        },
        {
          "p": "MoEs are also less numerically stable than dense models because the router's softmax can overflow or saturate under bf16 roundoff. Two standard, low-cost fixes stabilize training: run the tiny <strong>router in fp32</strong> (Fedus 2021) and add a <strong>router z-loss</strong> (Zoph 2022) penalizing large log-partition values (OLMoE shows visibly spikier loss curves when z-loss is removed):"
        },
        {
          "math": "\\mathcal{L}_{z} \\;=\\; \\frac{1}{T}\\sum_{x}\\Big(\\log\\!\\sum_{j=1}^{N} e^{\\,h_j(x)}\\Big)^{2}"
        },
        {
          "callout": "Capacity-limited MoEs add a genuine source of <em>nondeterminism</em>: because overflow capacity is shared across the batch, other users' tokens sharing your batch can push an expert over its limit and drop your token. Speculation linked this effect to GPT-4's run-to-run variability (never confirmed). Dropless kernels such as MegaBlocks avoid batch-dependent dropping.",
          "kind": "insight"
        },
        {
          "p": "Finally, sparse MoEs easily <strong>overfit</strong> small fine-tuning datasets because they expose huge parameter counts to limited supervision. Two fixes appear in practice: freeze the routed experts and tune only non-MoE layers (Zoph 2022), or scale up supervised fine-tuning data (DeepSeek uses ~1.4M SFT examples)."
        }
      ]
    },
    {
      "id": "deepseek",
      "title": "Case study: DeepSeek-MoE V1 → V3 & upcycling",
      "blocks": [
        {
          "p": "The DeepSeek series illustrates how modern MoE objectives co-evolve with systems constraints. Across all three versions, the backbone keeps fine-grained plus shared experts while refining balancing and gating; by V3, the model reaches 671B total parameters with only 37B active per token (~5.5%)."
        },
        {
          "table": {
            "head": [
              "",
              "V1 (DeepSeekMoE)",
              "V2",
              "V3"
            ],
            "rows": [
              [
                "Total / active params",
                "16B / 2.8B",
                "236B / 21B",
                "671B / 37B"
              ],
              [
                "Routed / active-k",
                "64 / 6",
                "160 / 6",
                "256 / 8"
              ],
              [
                "Shared experts",
                "2",
                "2",
                "1"
              ],
              [
                "Gate",
                "softmax",
                "softmax",
                "sigmoid (normalized top-k)"
              ],
              [
                "Balancing",
                "expert + device aux",
                "top-M device + comm-balance",
                "aux-loss-free bias + seq-wise"
              ],
              [
                "Also ships",
                "fine-grained + shared",
                "MLA",
                "MLA + MTP"
              ]
            ]
          }
        },
        {
          "p": "V1 establishes fine-grained (64) plus shared (2) experts with expert- and device-level auxiliary losses. V2 scales to 236B total and adds top-\\(M\\) device-limited routing plus a communication-balancing loss to keep traffic balanced both into and out of each device. V3 switches to normalized sigmoid gating and replaces the expert auxiliary loss with online per-expert biases plus a light sequence-wise safeguard."
        },
        {
          "p": "<strong>Sparse upcycling</strong> avoids training an MoE from scratch: clone a pretrained dense model's FFN into \\(N\\) initially identical experts, attach a fresh router, and continue training so routing differences cause the experts to diverge (Komatsuzaki et al. 2022). MiniCPM-MoE upcycles to 8 experts (top-2, ~4B active) with ~520B extra tokens, and Qwen-MoE upcycles Qwen-1.8B into 60 routed (top-4) plus 4 shared experts. Komatsuzaki et al. report upcycled T5 and ViT models beating their dense starting checkpoints at roughly half the original pretraining compute."
        },
        {
          "callout": "Two orthogonal V3 components often get conflated with MoE: <strong>MLA</strong> (Multi-Head Latent Attention) compresses \\(K, V\\) into a low-rank latent \\(c_t^{KV}\\) for a tiny KV cache, with a few decoupled non-latent key dimensions reserved for RoPE because position-dependent rotations cannot merge statically into \\(W^Q W^{UK}\\); <strong>MTP</strong> (Multi-Token Prediction) adds a lightweight head predicting 1 extra token ahead for denser training signal and speculative decoding drafts.",
          "kind": "connection"
        },
        {
          "callout": "Both halves of Lecture 4 follow one principle: stop paying full cost on every token. Attention alternatives shrink quadratic context scaling through associative recurrences (in hybrids) or cheap top-\\(k\\) sparse indexers, while MoEs shrink dense FFN FLOPs through learned top-\\(k\\) expert routing. In both cases, hardware-aware co-design, hybrid mixes, and simple heuristics beat pure asymptotics.",
          "kind": "key"
        }
      ]
    }
  ],
  "takeaways": [
    "Dropping softmax lets matrix associativity rewrite \\((QK^\\top)V\\) as \\(Q(K^\\top V)\\), reducing multiply-adds from \\(n^2(d_k+d_v)\\) to \\(2 n d_k d_v\\) (an \\(n/d\\) speedup) and giving a parallel-training / recurrent-decoding duality with fixed state \\(S_t\\).",
    "Mamba-2 adds an input-dependent retention gate \\(\\gamma_t = f(x_t)\\) while preserving parallel training; Gated DeltaNet adds a write/erase gate \\(\\beta_t\\) that clears the old component along \\(k_t\\) before writing \\(v_t\\).",
    "Because a fixed-size state drops exact retrieval once distinct keys exceed its capacity, production models use hybrids (MiniMax M1 7:1, Qwen 3.5 3:1, Nemotron 3) or DeepSeek Sparse Attention (a cheap FP8 quadratic indexer picking top-\\(k\\) tokens for exact attention, adaptable post-hoc).",
    "MoE replaces the dense FFN with \\(N\\) experts and a top-\\(k\\) router, decoupling parameter capacity (\\(\\propto N\\)) from per-token FLOPs (\\(\\propto k\\)), while weight VRAM still scales with all \\(N\\) stored experts.",
    "Token-choice top-\\(k\\) dominates in practice; the Switch auxiliary loss \\(\\alpha N\\sum_i f_i P_i\\) steers load with gradient \\(\\frac{\\alpha N}{T} f_i\\) through soft probabilities, while DeepSeek-V3 adjusts selection via online per-expert biases \\(b_i\\) without taxing the gate gradient.",
    "Under expert parallelism, two bandwidth-bound all-to-all collectives stall on stragglers; dropless block-sparse kernels (MegaBlocks), activation down-projection (Nemotron 3's LatentMoE), fp32 routers, and router z-loss address the systems and stability bottlenecks.",
    "DeepSeek-V3 (671B total / 37B active) pairs fine-grained + shared experts with bias balancing, MLA, and MTP; sparse upcycling initializes MoE experts by cloning a pretrained dense FFN."
  ],
  "references": [
    {
      "label": "CS336 Lecture 4 slides — Attention Alternatives and Mixtures of Experts (Hashimoto, Spring 2026)",
      "url": "https://github.com/stanford-cs336/lectures/blob/8b59b50730766695c2ffedd1a79c50cd09b9eb91/lecture_04.pdf"
    },
    {
      "label": "Shen et al. 2018 — Efficient Attention: Attention with Linear Complexities",
      "url": "https://arxiv.org/abs/1812.01243"
    },
    {
      "label": "Katharopoulos et al. 2020 — Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention",
      "url": "https://arxiv.org/abs/2006.16236"
    },
    {
      "label": "Dao & Gu 2024 — Transformers are SSMs (Mamba-2)",
      "url": "https://arxiv.org/abs/2405.21060"
    },
    {
      "label": "Yang et al. 2024 — Gated Delta Networks",
      "url": "https://arxiv.org/abs/2412.06464"
    },
    {
      "label": "DeepSeek-AI 2025 — DeepSeek-V3.2 (DeepSeek Sparse Attention)",
      "url": "https://arxiv.org/abs/2512.02556"
    },
    {
      "label": "Shazeer et al. 2017 — Outrageously Large Neural Networks (sparsely-gated MoE)",
      "url": "https://arxiv.org/abs/1701.06538"
    },
    {
      "label": "Lepikhin et al. 2020 — GShard",
      "url": "https://arxiv.org/abs/2006.16668"
    },
    {
      "label": "Fedus et al. 2021 — Switch Transformer (JMLR 2022)",
      "url": "https://arxiv.org/abs/2101.03961"
    },
    {
      "label": "Zoph et al. 2022 — ST-MoE (stable & transferable MoE, z-loss)",
      "url": "https://arxiv.org/abs/2202.08906"
    },
    {
      "label": "Zhou et al. 2022 — Mixture-of-Experts with Expert Choice Routing",
      "url": "https://arxiv.org/abs/2202.09368"
    },
    {
      "label": "Dai et al. 2024 — DeepSeekMoE (fine-grained + shared experts)",
      "url": "https://arxiv.org/abs/2401.06066"
    },
    {
      "label": "DeepSeek-AI 2024 — DeepSeek-V3 (aux-loss-free balancing, MLA, MTP)",
      "url": "https://arxiv.org/abs/2412.19437"
    },
    {
      "label": "Komatsuzaki et al. 2022 — Sparse Upcycling",
      "url": "https://arxiv.org/abs/2212.12555"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Linear attention",
      "q": "For one head with sequence length \\(n = 65{,}536\\) and \\(d_k = d_v = 128\\), dropping softmax lets you compute \\(Q(K^\\top V)\\) instead of \\((QK^\\top)V\\). About how many times fewer multiplications does the reordered product take?",
      "options": [
        "128×",
        "256×",
        "512×",
        "1,024×"
      ],
      "answer": 2,
      "explain": "\\((QK^\\top)V\\) costs \\(2n^2 d\\) multiplications and \\(Q(K^\\top V)\\) costs \\(2nd^2\\), so the ratio is \\(n/d = 65{,}536 / 128 = 512\\)."
    },
    {
      "id": 2,
      "section": "Linear attention",
      "q": "Why can't standard softmax attention use matrix associativity to compute \\(Q(K^\\top V)\\) in \\(O(n d^2)\\) time?",
      "options": [
        "Softmax normalizes each row of \\(QK^\\top\\), so the \\(n\\times n\\) matrix must be formed first",
        "Softmax requires \\(d_k\\) and \\(d_v\\) to differ, which prevents multiplying \\(K^\\top\\) by \\(V\\)",
        "Softmax makes \\(K^\\top V\\) non-invertible, so multiplying by \\(Q\\) loses position order",
        "Softmax forces \\(Q\\) and \\(K\\) to run in fp32, which breaks the recurrent state update"
      ],
      "answer": 0,
      "explain": "Because softmax applies a nonlinear row-wise operation to the full \\(n\\times n\\) score matrix \\(QK^\\top\\), it sits between the two products and prevents moving the parentheses to \\(K^\\top V\\)."
    },
    {
      "id": 3,
      "section": "Linear attention",
      "q": "Once softmax is dropped, how do the parallel form \\(Q(K^\\top V)\\) and the recurrent form \\(S_t = S_{t-1} + k_t v_t^\\top,\\; y_t = q_t^\\top S_t\\) relate for causal attention?",
      "options": [
        "Both approximate softmax attention to within a fixed scalar factor",
        "They compute the same function, so you can train in parallel and decode recurrently",
        "The parallel form runs at inference, while the recurrent form is needed for training",
        "The recurrent form grows linearly in state size, while the parallel form stays fixed"
      ],
      "answer": 1,
      "explain": "Dropping softmax changes the model, and once dropped the parallel and recurrent forms are exact duals: GPUs train in parallel via matrix products while decoding carries a fixed \\(d_k\\times d_v\\) state \\(S_t\\)."
    },
    {
      "id": 4,
      "section": "Gated recurrences",
      "q": "Mamba-2 adds a retention gate \\(\\gamma_t\\) to linear attention: \\(S_t = \\gamma_t S_{t-1} + k_t v_t^\\top\\). What keeps this recurrence parallelizable during training?",
      "options": [
        "\\(\\gamma_t\\) is fixed to a single learned constant shared across every token in the sequence",
        "\\(\\gamma_t\\) zeroes out all entries of \\(S_{t-1}\\) whenever the sequence passes a chunk boundary",
        "\\(\\gamma_t\\) is applied only during decoding and omitted from the parallel training pass",
        "\\(\\gamma_t\\) is computed from the input \\(x_t\\), not recursively from the previous state \\(S_{t-1}\\)"
      ],
      "answer": 3,
      "explain": "Because \\(\\gamma_t = f(x_t)\\) depends only on the current token input rather than on \\(S_{t-1}\\), all decay gates can be computed up front in parallel, preserving the parallel/recurrent duality."
    },
    {
      "id": 5,
      "section": "Gated recurrences",
      "q": "A Gated DeltaNet head holds state \\(S_{t-1}\\) with \\(k_t^\\top S_{t-1} = 8\\) along a unit key \\(k_t\\). Token \\(t\\) arrives with \\(v_t = 5\\), \\(\\gamma_t = 1\\), \\(\\beta_t = 1\\). What is \\(k_t^\\top S_t\\) after \\(S_t = \\gamma_t(I - \\beta_t k_t k_t^\\top)S_{t-1} + \\beta_t k_t v_t^\\top\\)?",
      "options": [
        "13",
        "8",
        "5",
        "3"
      ],
      "answer": 2,
      "explain": "Since \\(k_t^\\top k_t = 1\\), \\(k_t^\\top(I - k_t k_t^\\top) = 0\\) erases the old value 8 along \\(k_t\\) and replaces it with \\(v_t = 5\\). Plain linear attention would add them to get 13."
    },
    {
      "id": 6,
      "section": "Hybrids",
      "q": "Models such as MiniMax M1 (7:1) and Qwen 3.5 (3:1) interleave periodic full-attention layers into linear or Gated DeltaNet stacks. What weakness of pure recurrence does this fix?",
      "options": [
        "A fixed-size state compresses the past and drops exact retrieval as keys pile up",
        "Pure recurrent layers cannot be trained in parallel across the sequence on GPUs",
        "Pure recurrent layers need a growing KV cache that runs out of HBM at long context",
        "A fixed-size state has higher per-token FLOPs than full attention beyond 32K tokens"
      ],
      "answer": 0,
      "explain": "A \\(d_k\\times d_v\\) state has bounded capacity, so overlapping keys eventually corrupt earlier entries. Periodic softmax layers restore sharp long-context recall."
    },
    {
      "id": 7,
      "section": "Sparse attention",
      "q": "How does DeepSeek Sparse Attention (DSA) cut long-context cost while keeping exact attention on relevant tokens?",
      "options": [
        "A fixed-size recurrent state compresses older tokens, and full attention runs on a local window",
        "A cheap quadratic indexer scores all past keys, and full attention runs on the top-\\(k\\)",
        "A learned router sends each query to one of \\(N\\) expert attention heads with a shared cache",
        "A low-rank projection removes the softmax, turning all-to-all scoring into linear \\(Q(K^\\top V)\\)"
      ],
      "answer": 1,
      "explain": "DSA's FP8 lightning indexer still touches all query-key pairs (quadratic with tiny constants) to select the top-\\(k\\) past entries, keeping expensive full attention bounded to \\(k\\) tokens."
    },
    {
      "id": 8,
      "section": "Sparse attention",
      "q": "In GLM-4.7-Flash's DSA adaptation table, training only the lightning indexer on a frozen dense model drops 128K RULER accuracy from 79.2 to 71.4. What recovers dense-level accuracy (78.9)?",
      "options": [
        "Raising the indexer precision from fp8 to fp32 while keeping the base model frozen",
        "Replacing the indexer's top-\\(k\\) selection with a fixed 3:1 sliding-window attention mask",
        "Switching the base model's attention layers to Gated DeltaNet during post-training",
        "Jointly training the indexer and the base model together during long-context adaptation"
      ],
      "answer": 3,
      "explain": "DSA can be added post-hoc after dense short-context pretraining, and jointly adapting both the base weights and the indexer (150B tokens in GLM-4.7-Flash) recovers near-dense 128K recall."
    },
    {
      "id": 9,
      "section": "Why MoE",
      "q": "A team swaps a 13B dense model for an MoE with 47B total and 13B active parameters (like Mixtral 8×7B). How do per-token FLOPs and weight VRAM change?",
      "options": [
        "Per-token FLOPs stay roughly equal; weight VRAM grows to hold all 47B parameters",
        "Per-token FLOPs drop by nearly 4×; weight VRAM stays equal to the 13B dense model",
        "Per-token FLOPs grow to match 47B; weight VRAM drops because only 2 experts load",
        "Per-token FLOPs and weight VRAM both stay equal because the router compresses weights"
      ],
      "answer": 0,
      "explain": "FLOPs follow active parameters (~13B), whereas every expert must stay resident in HBM because any token may route to it, so weight VRAM follows total parameters (47B)."
    },
    {
      "id": 10,
      "section": "Routing",
      "q": "You switch an MoE layer from token-choice to expert-choice routing. What do you gain, and what do you give up?",
      "options": [
        "Every token gets exactly \\(k\\) experts, but load may become uneven across devices",
        "Load becomes exactly even, but some tokens get zero experts and routing is non-causal",
        "Load becomes exactly even, but the router weights can no longer receive gradients",
        "Routing stays strictly causal, but popular experts overflow and drop excess tokens"
      ],
      "answer": 1,
      "explain": "In expert-choice, each expert picks a fixed count of its top tokens across the batch, guaranteeing even load while leaving unpopular tokens uncovered and breaking causal generation."
    },
    {
      "id": 11,
      "section": "Load balancing",
      "q": "In the Switch balance loss \\(\\alpha N\\sum_i f_i P_i\\), \\(f_i\\) is the hard fraction of tokens picking expert \\(i\\) and \\(P_i\\) is its mean soft probability. How does its gradient steer routing?",
      "options": [
        "Through \\(f_i\\), weighted by \\(P_i\\), so high-probability experts lose assignments directly",
        "Through \\(P_i\\), weighted by \\(1/f_i\\), so starved experts receive the largest upward step",
        "Through \\(f_i\\) and \\(P_i\\) equally, pulling every expert's count and score toward \\(1/N\\)",
        "Through \\(P_i\\), weighted by \\(f_i\\), so overloaded experts get pushed down hardest"
      ],
      "answer": 3,
      "explain": "\\(f_i\\) is an argmax count with zero gradient almost everywhere, so it acts as a constant weight on \\(P_i\\). Busy experts have larger \\(f_i\\), so gradient descent lowers their soft probabilities fastest."
    },
    {
      "id": 12,
      "section": "Load balancing",
      "q": "A Switch-style layer routes 4,096 tokens top-1 over 64 experts with capacity factor 1.25. One expert receives 100 tokens. What happens?",
      "options": [
        "It processes 80; the other 20 go to their second-choice expert",
        "It processes 64; the other 36 pass through on the residual alone",
        "It processes 80; the other 20 pass through on the residual alone",
        "It processes all 100; the other experts wait until it finishes"
      ],
      "answer": 2,
      "explain": "Per-expert capacity is \\(1.25 \\times 4096 / 64 = 80\\) tokens. Overflow tokens are dropped rather than rerouted, passing through on the residual connection alone."
    },
    {
      "id": 13,
      "section": "Load balancing",
      "q": "In DeepSeek-V3, expert \\(i\\) was overloaded in the last step. How does its main balancing mechanism respond?",
      "options": [
        "Lowers \\(b_i\\), which shrinks its gate weight for every token that selects it",
        "Raises its auxiliary loss, which adds a competing gradient to the router weights",
        "Lowers its capacity limit, which drops overflow tokens onto the residual stream",
        "Lowers \\(b_i\\), which affects top-\\(k\\) selection without changing its gate weight"
      ],
      "answer": 3,
      "explain": "DeepSeek-V3 adds \\(b_i\\) to the scores only when selecting the top-\\(k\\) experts; the gate still uses the unbiased affinity, avoiding a competing gradient against the LM loss."
    },
    {
      "id": 14,
      "section": "Systems",
      "q": "Under expert parallelism, two all-to-all collectives ship token activations to remote experts and back. How does Nemotron 3's LatentMoE cut that communication cost?",
      "options": [
        "Down-projects activations before dispatch, runs routed experts in latent space, then up-projects",
        "Replicates every routed expert on every GPU so tokens never cross the network interconnect",
        "Drops tokens whose top expert sits on a remote node and sends them only to the shared expert",
        "Compresses router logits to 4-bit integers so the gating table takes less bandwidth to broadcast"
      ],
      "answer": 0,
      "explain": "LatentMoE projects token activations into a lower-dimensional latent space before all-to-all dispatch and up-projects after combine, keeping the shared expert at full hidden width."
    },
    {
      "id": 15,
      "section": "Systems",
      "q": "While training an MoE in bf16, router logits drift upward and cause loss spikes. Which pair of standard fixes addresses this cheaply?",
      "options": [
        "Move all expert FFNs to fp32 and raise the load-balancing weight \\(\\alpha\\)",
        "Run the small router in fp32 and add a z-loss penalizing \\(\\big(\\log\\sum_j e^{h_j}\\big)^2\\)",
        "Freeze the router weights after warmup and drop tokens past capacity factor 1.0",
        "Switch from token-choice to hash routing and remove the shared expert pathway"
      ],
      "answer": 1,
      "explain": "The router is a tiny linear layer plus softmax, so running it in fp32 is nearly free, and the z-loss keeps the log-partition function from blowing up."
    },
    {
      "id": 16,
      "section": "DeepSeek & upcycling",
      "q": "In sparse upcycling (Komatsuzaki et al. 2022, used in Qwen-MoE and MiniCPM), how are the MoE experts initialized from a dense checkpoint?",
      "options": [
        "Slice the dense FFN neurons evenly across the \\(N\\) experts, then resume training",
        "Train each expert separately on one domain shard, then attach a learned router",
        "Clone the dense FFN into each expert, add a new router, and continue training",
        "Distill the dense checkpoint into freshly initialized experts with frozen attention"
      ],
      "answer": 2,
      "explain": "Upcycling copies the trained dense FFN into every expert so each starts functional, then lets continued sparse training with a new router differentiate them."
    }
  ]
});
