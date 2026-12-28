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
  "overview": "A dense Transformer pays in two places for every token: self-attention compares it with every earlier token, and the feed-forward network (FFN) runs every weight it stores. Both costs climb as contexts and models grow. The first half of Lecture 4 covers <strong>attention alternatives</strong>: linear attention, gated recurrences (Mamba-2, Gated DeltaNet), hybrids that keep periodic full attention, and DeepSeek Sparse Attention (DSA). The second half covers <strong>Mixture of Experts (MoE)</strong>: storing many FFNs, running only a few per token, and managing routing, load balance, communication, and stability, ending with DeepSeek V1 to V3.",
  "sections": [
    {
      "id": "linear-attention",
      "title": "Long context & linear attention",
      "blocks": [
        {
          "p": "Context windows grew from 512 tokens in GPT-1 to 1M+ in Gemini 1.5 and 10M in Llama 4 Scout. FFN work grows linearly with sequence length \\(n\\), whereas full attention scores every query against every key and grows as \\(O(n^2)\\). Per token, an FFN takes about \\(8 d_{\\text{model}}^2\\) multiply-adds, while attention over an \\(n\\times n\\) grid takes \\(2 n\\, d_{\\text{model}}\\) (half that with causal masking), overtaking the FFN past \\(n = 4\\) to \\(8\\) times \\(d_{\\text{model}}\\) (16K to 32K tokens at width 4,096). Decoding also carries a KV cache that grows linearly with \\(n\\)."
        },
        {
          "p": "Two established tools delay the wall. Most layers can use a cheap local sliding window with occasional global layers (Gemma 3 uses 5 local layers per global one). FlashAttention tiles attention in fast on-chip SRAM without writing the \\(n\\times n\\) grid to GPU main memory (HBM), giving large constant-factor speedups while keeping \\(O(n^2)\\) arithmetic. Reaching millions of tokens requires changing the arithmetic itself."
        },
        {
          "p": "The quadratic cost comes from multiplication order. Write attention as \\(\\mathrm{Attn}(Q, K, V) = \\rho(QK^\\top)V\\) with \\(Q, K \\in \\mathbb{R}^{n\\times d_k}\\), \\(V \\in \\mathbb{R}^{n\\times d_v}\\), and row-wise softmax \\(\\rho\\) (ignoring the causal mask for now). Softmax needs the full \\(n\\times n\\) matrix \\(QK^\\top\\) first, costing \\(n^2(d_k + d_v)\\) multiply-adds. Drop softmax so \\(\\rho\\) is the identity, and matrix multiplication becomes associative (Shen et al. 2018; Katharopoulos et al. 2020 add a feature map to \\(Q, K\\) first):"
        },
        {
          "math": "\\begin{aligned}(QK^\\top)V &= Q(K^\\top V), \\\\ n^2 d_k + n^2 d_v &\\longrightarrow 2 n d_k d_v \\text{ multiply-adds}\\;\\;(4 n d_k d_v \\text{ FLOPs})\\end{aligned}"
        },
        {
          "p": "\\(K^\\top V\\) is a small \\(d_k \\times d_v\\) matrix, so the \\(n\\times n\\) grid never appears. When \\(d_k = d_v = d\\), work drops by a factor of \\(n / d\\): at \\(n = 128{,}000\\) and \\(d = 128\\), that is 1,000× fewer multiplications."
        },
        {
          "anim": "attnorder"
        },
        {
          "p": "For causal sequences, building \\(K^\\top V\\) one token at a time turns linear attention into an RNN with a fixed-size matrix state \\(S_t \\in \\mathbb{R}^{d_k\\times d_v}\\):"
        },
        {
          "math": "S_t \\;=\\; S_{t-1} + k_t v_t^\\top, \\qquad y_t \\;=\\; q_t^\\top S_t"
        },
        {
          "p": "Expanding gives \\(y_t = \\sum_{i=1}^{t} (q_t^\\top k_i) v_i^\\top\\): all past pairs live in one fixed matrix instead of a growing KV cache. This gives a <strong>parallel/recurrent duality</strong>: training runs in parallel via causally masked or chunkwise matmuls on GPUs, while decoding updates \\(S_t\\) in \\(O(1)\\) time and constant memory per token. Multiplying \\(S_{t-1}\\) by a fixed scalar decay \\(\\gamma\\) gives RetNet."
        },
        {
          "p": "<strong>MiniMax M1</strong> tested this at scale with a <strong>7:1 hybrid</strong> (7 linear 'Lightning' layers per full softmax layer) plus MoE, using ~25% of DeepSeek-R1's FLOPs at 100K–128K generation length. MiniMax M2 then returned to full attention, and M3 (June 2026) moved to sparse attention, covered in the next section."
        },
        {
          "callout": "Dropping softmax is the lossy step: linear attention does <strong>not</strong> compute the same function as softmax attention. Once softmax is removed, nothing else is lost: the causally masked parallel training form and the recurrent form \\(S_t = S_{t-1} + k_t v_t^\\top\\) produce identical outputs.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "gated-and-sparse",
      "title": "Gated recurrences, hybrids & sparse attention",
      "blocks": [
        {
          "h": "From pure addition to gated forgetting: Mamba-2 and Gated DeltaNet"
        },
        {
          "p": "Plain linear attention can only add outer products \\(k_t v_t^\\top\\) into \\(S_t\\). Old entries never fade and are never overwritten, so new writes blur into stale history. Two upgrades address this step by step while keeping parallel GPU training:"
        },
        {
          "p": "<strong>1. Mamba-2 (forget):</strong> adds an input-dependent retention gate \\(\\gamma_t = f(x_t)\\) and a direct value pass-through \\(D\\) (Dao &amp; Gu 2024). Because \\(\\gamma_t\\) depends only on the current token \\(x_t\\) and never recursively on \\(S_{t-1}\\), every decay factor computes in parallel and the parallel/recurrent duality survives:"
        },
        {
          "math": "\\begin{aligned}S_t &= \\gamma_t S_{t-1} + k_t v_t^\\top, \\\\ y_t &= q_t^\\top S_t + v_t^\\top D\\end{aligned}"
        },
        {
          "p": "<em>What still falls short:</em> a single scalar \\(\\gamma_t\\) shrinks every stored entry equally. The model cannot replace one fact while leaving unrelated keys alone."
        },
        {
          "p": "<strong>2. Gated DeltaNet (replace):</strong> adds a second input-dependent gate \\(\\beta_t = g(x_t)\\) that erases whatever was stored along the current key direction \\(k_t\\) before writing \\(v_t\\) (Yang et al. 2024; linked to fast-weight programmers and test-time training):"
        },
        {
          "math": "\\begin{aligned}S_t &= \\gamma_t\\big(I - \\beta_t k_t k_t^\\top\\big) S_{t-1} + \\beta_t k_t v_t^\\top, \\\\ y_t &= q_t^\\top S_t\\end{aligned}"
        },
        {
          "p": "Take a unit-length key \\(k_t\\) and \\(\\gamma_t = 1\\). Setting \\(\\beta_t = 0\\) leaves memory untouched (a no-op write). Setting \\(\\beta_t = 1\\) projects out the old value along \\(k_t\\) so reading \\(k_t^\\top S_t\\) returns \\(v_t\\) cleanly: if the state held 2 along \\(k_t\\) and the new value is 7, plain linear attention reads 9 while Gated DeltaNet reads 7. One hard limit remains. A \\(d_k \\times d_v\\) matrix can keep at most \\(d_k\\) keys mutually orthogonal, so exact copying and recall degrade once a long context holds more distinct keys than that."
        },
        {
          "anim": "fixedstate"
        },
        {
          "h": "Hybrids: mostly recurrent, a little full attention"
        },
        {
          "p": "That fixed-capacity ceiling is why deployed recurrent models are <strong>hybrids</strong>: most layers run fast constant-state updates, while periodic full softmax layers restore exact recall."
        },
        {
          "list": [
            "<strong>Nemotron 3 Nano:</strong> 52 layers (23 Mamba-2, 23 MoE, 6 full attention), reporting 3.3× the throughput of Qwen3-30B-A3B at 8K input and 16K output tokens.",
            "<strong>Qwen3-Next and Qwen 3.5:</strong> 3 Gated DeltaNet layers per full-attention layer plus MoE. Qwen3-Next-80B-A3B reaches >10× the decode throughput of dense Qwen3-32B past 32K tokens (~3× from ~3B active MoE vs. 32B dense, plus ~3×+ from hybrid attention at long context).",
            "<strong>Recall ablations:</strong> Wang et al. (2025, up to 1.3B params, 4,096 context) found LM loss barely depended on the mix, whereas RULER recall dropped sharply for pure linear stacks and mostly caught up at 3:1 to 6:1.",
            "<strong>Counterexample:</strong> MiniMax found small hybrids matched full attention while larger ones lagged on multi-hop reasoning and hit less mature software, so M2 returned to full attention."
          ]
        },
        {
          "h": "Sparse attention: keep everything, read a little"
        },
        {
          "p": "<strong>DeepSeek Sparse Attention (DSA)</strong> (DeepSeek-V3.2, GLM-5) keeps the whole KV cache. A tiny <strong>lightning indexer</strong> scores every past token for the current query, and exact softmax attention runs only on the top \\(k\\) (2,048 in V3.2). Below, \\(I_{t,s}\\) scores past token \\(s\\) across \\(H^I\\) small indexer heads with learned weights \\(w_{t,j}^I\\), and \\(c_s\\) is token \\(s\\)'s cached KV entry:"
        },
        {
          "math": "\\begin{aligned}I_{t,s} &= \\sum_{j=1}^{H^I} w_{t,j}^I\\,\\mathrm{ReLU}\\big(q_{t,j}^I \\cdot k_s^I\\big), \\\\ u_t &= \\mathrm{Attn}\\Big(h_t,\\ \\big\\{c_s \\mid I_{t,s} \\in \\mathrm{TopK}_k(I_{t,:})\\big\\}\\Big)\\end{aligned}"
        },
        {
          "p": "<em>The price:</em> the indexer still scores every query-key pair, so DSA stays \\(O(n^2)\\) and keeps the full KV cache. Speedups come from tiny constants (few heads, low dim, ReLU, FP8) and capping exact attention at \\(k\\) tokens. Crucially, DSA can be adapted post-hoc onto a dense short-context checkpoint:"
        },
        {
          "list": [
            "<strong>Cost drop (DeepSeek-V3.2, 128K):</strong> decode falls from ~$2.20 to ~$0.30/M tokens, prefill from ~$0.68 to ~$0.19/M.",
            "<strong>Joint adaptation (GLM-4.7-Flash, 128K RULER):</strong> indexer-only warmup on a frozen base drops accuracy from 79.21 to 71.35; joint training (150B tokens) recovers 78.86.",
            "<strong>Vs. hybrid (GLM-5, 9B):</strong> converting half the layers to Gated DeltaNet dropped 128K RULER from 75.28 to 64.00."
          ]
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
                "Input-gated decay; Nemotron 3 Nano hybrid"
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
          "callout": "The choice between hybrids and sparse attention is still open. Hybrids shrink KV memory alongside compute at the risk of weaker recall; sparse attention keeps recall and pays for the full cache. The second half of the lecture applies DSA's move to the FFN: score cheaply, then run the expensive work on the top \\(k\\) only.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "why-moe",
      "title": "Mixture of Experts: capacity without compute",
      "blocks": [
        {
          "p": "A Transformer block keeps roughly two-thirds of its parameters in the FFN, and a dense model executes every one of them on every token. A <strong>sparse MoE</strong> replaces that single FFN with \\(N\\) parallel expert FFNs \\(E_1,\\dots,E_N\\) and a small router that runs only \\(k\\) of them per token. Stored capacity grows with \\(N\\), while per-token compute grows with \\(k\\):"
        },
        {
          "math": "\\underbrace{|\\theta|}_{\\text{capacity}\\;\\propto\\;N} \\qquad\\text{decoupled from}\\qquad \\underbrace{\\text{FLOPs}/\\text{token}}_{\\text{compute}\\;\\propto\\;k}, \\qquad k \\ll N"
        },
        {
          "p": "Three empirical results explain why MoEs dominate open frontier models:"
        },
        {
          "list": [
            "<strong>More capacity at fixed compute:</strong> in Switch Transformer (Fedus et al. 2021), adding sparse experts at the same FLOPs per token steadily lowers loss.",
            "<strong>Less compute to reach a target loss:</strong> OLMoE matches comparable dense models using roughly 3× fewer training FLOPs (~2× faster wall-clock).",
            "<strong>Strong quality per active FLOP:</strong> Mixtral 8×7B matches or beats Llama 2 70B while running about 13B of its 47B parameters per token."
          ]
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
                "router + all-to-all + balancing"
              ]
            ]
          }
        },
        {
          "callout": "The bet behind MoE is that <strong>capacity is cheap and compute is expensive</strong>. Stored parameters cost memory, which scales by adding GPUs; FLOPs sit on the latency path of every token.",
          "kind": "insight"
        },
        {
          "callout": "An MoE does <strong>not</strong> shrink your memory footprint. Because any token may route to any expert, all \\(N\\) experts must stay resident in HBM. Mixtral computes like a 13B model while needing GPU memory for all 47B parameters.",
          "kind": "pitfall"
        },
        {
          "chart": "moeactive"
        },
        {
          "list": [
            "<strong>Shazeer et al. 2017:</strong> scaled sparsely-gated MoE between LSTMs to 137B parameters using noisy top-\\(k\\) routing and a load-balance loss.",
            "<strong>GShard (2020):</strong> moved top-2 MoE into Transformer FFNs (600B parameters) and introduced per-expert capacity limits.",
            "<strong>Switch Transformer (2021):</strong> simplified to top-1 routing at 1.6T parameters and introduced fp32 router stability.",
            "<strong>DeepSeekMoE (2024) &amp; DeepSeek-V3:</strong> split experts into many small sub-experts with always-on shared experts, then replaced most of the balancing loss with a per-expert bias."
          ]
        }
      ]
    },
    {
      "id": "anatomy",
      "title": "Anatomy of an MoE layer",
      "blocks": [
        {
          "p": "MoE almost always replaces the FFN; routing attention heads (ModuleFormer, JetMoE) has been tried and stayed rare. Designs differ in three choices: the <strong>routing function</strong>, <strong>expert size and count</strong>, and the <strong>training objective</strong>. The output is a weighted sum over the selected experts \\(\\mathcal{T}(x)\\), where \\(E_i\\) is expert \\(i\\) and \\(g_i\\) is its gate weight:"
        },
        {
          "math": "y(x) \\;=\\; \\sum_{i \\in \\mathcal{T}(x)} g_i(x)\\, E_i(x), \\qquad \\mathcal{T}(x) = \\mathrm{TopK}_k\\big(h(x)\\big), \\qquad h(x) = W_r\\,x"
        },
        {
          "p": "The router \\(W_r\\) is a tiny linear layer from \\(d_{\\text{model}}\\) to \\(N\\) scores, adding negligible FLOPs. It scores every expert, picks the top \\(k\\), converts scores into gate weights \\(g_i\\), dispatches the token to those experts, and sums their weighted outputs. Standard softmax gating computes:"
        },
        {
          "math": "g_i(x) \\;=\\; \\frac{\\exp\\!\\big(h_i(x)\\big)}{\\sum_{j=1}^{N}\\exp\\!\\big(h_j(x)\\big)}"
        },
        {
          "code": "def moe_layer(x, W_r, experts, k):\n    # x: (T, D);  N experts;  top-k routing\n    h = x @ W_r                      # (T, N) affinities (run in fp32)\n    p = softmax(h, dim=-1)\n    gate, idx = p.topk(k, dim=-1)    # token-choice top-k\n    gate = gate / gate.sum(-1, keepdim=True)   # renormalize selected\n    y = zeros_like(x)\n    for j in range(k):                # scatter to chosen experts\n        e = idx[:, j]\n        y += gate[:, j, None] * apply_per_token_expert(experts, e, x)\n    return y",
          "lang": "python"
        },
        {
          "callout": "Models differ in where they normalize. <strong>DeepSeek V1 and V2</strong> (and Grok, Qwen) apply softmax over all \\(N\\) logits and keep the top-\\(k\\) weights as-is, so they sum to less than 1. <strong>Mixtral and DBRX</strong> apply softmax after top-\\(k\\) selection so the kept \\(k\\) weights sum to 1 (equivalent to the renormalized snippet above). <strong>DeepSeek-V3</strong> replaces softmax with an independent <em>sigmoid</em> per expert, then normalizes over the selected \\(k\\).",
          "kind": "note"
        },
        {
          "callout": "The name 'expert' suggests human domains like medicine or law, yet routing is often shallower. Mixtral's authors saw no obvious pattern by topic, while code indentation always went to the same experts. OLMoE did find experts aligned with distinctive domains like arXiv papers, and suggests Mixtral's weaker domain specialization may reflect initialization from a single dense checkpoint.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "routing",
      "title": "Routing: who chooses whom",
      "blocks": [
        {
          "p": "Something must match tokens to experts. Tokens can pick experts, experts can pick tokens, or a global solver can match them. That choice sets load balance, whether a token can be skipped, and whether generation stays causal."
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
                "expensive (matching overhead)"
              ]
            ]
          }
        },
        {
          "p": "Almost every large MoE uses <strong>token-choice top-k</strong>. Switch picks 1 expert; Mixtral and Grok pick 2; Qwen1.5-MoE and DBRX pick 4; DeepSeek-V3 and Qwen3 pick 8 smaller ones. Top-1 minimizes compute and traffic, yet the router only gets a gradient from the single winner. Choosing \\(k \\ge 2\\) lets gradients compare experts on the same token, at higher compute and dispatch cost."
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
          "callout": "Two alternatives clarify why simple top-\\(k\\) persists. Fixed <strong>hashing</strong> of tokens to experts is a surprisingly strong baseline (Roller 2021), showing that sparse capacity helps even without learned routing. <strong>Reinforcement learning</strong> (Bengio 2013; Clark 2020) is principled for discrete choices, yet high gradient variance and complexity keep it out of production.",
          "kind": "connection"
        },
        {
          "callout": "Expert-choice trades one failure for another. Load is perfectly even because every expert takes a fixed count of tokens. In return, unpopular tokens can receive <strong>zero</strong> experts, and ranking tokens across a sequence compares them against future tokens, breaking autoregressive causality.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "load-balancing",
      "title": "Load balancing & the training objective",
      "blocks": [
        {
          "h": "The problem, and the first fix that scaled"
        },
        {
          "p": "Experts live across multiple GPUs, so uneven load leaves some devices idle while everyone waits for the busiest one. Left unconstrained, sparse routing falls into <strong>expert collapse</strong>: an expert that wins slightly more tokens gets more gradient updates, improves faster, and wins even more tokens. When OLMoE trained 8 experts with no balancing loss, nearly all first-layer tokens collapsed onto 1 expert, then 2, starving the other 6."
        },
        {
          "p": "Early MoEs tried random noise (Shazeer 2017) or multiplicative jitter (Switch) to spread traffic; ST-MoE dropped jitter after it lowered quality at XL scale. The first scalable fix was the <strong>Switch auxiliary loss</strong> (for \\(T\\) tokens, \\(N\\) experts, and weight \\(\\alpha\\), set to 0.01 in Switch):"
        },
        {
          "math": "\\mathcal{L}_{\\text{bal}} \\;=\\; \\alpha\\,N \\sum_{i=1}^{N} f_i\\, P_i, \\qquad f_i = \\tfrac{1}{T}\\sum_{x}\\mathbf{1}\\{\\arg\\max_j p_j(x) = i\\}, \\qquad P_i = \\tfrac{1}{T}\\sum_{x} p_i(x)"
        },
        {
          "p": "Here \\(f_i\\) is the fraction of tokens routed to expert \\(i\\), and \\(P_i\\) is its mean router probability. When both agree (\\(P_i \\approx f_i\\)), the loss is roughly \\(\\alpha N\\sum_i f_i^2\\): uniform load gives \\(\\alpha\\), while sending every token to one of 64 experts gives \\(64\\alpha\\). Because \\(f_i\\) is a step-function count with zero gradient almost everywhere, gradients flow strictly through \\(P_i\\): \\(\\partial \\mathcal{L}_{\\text{bal}}/\\partial p_i(x) = \\frac{\\alpha N}{T} f_i\\). The busiest expert has the largest \\(f_i\\) and is pushed down hardest."
        },
        {
          "callout": "The trick multiplies a count you cannot differentiate (\\(f_i\\)) by a probability you can (\\(P_i\\)). The count decides how hard to push, and the probability gives gradient descent something to push on.",
          "kind": "insight"
        },
        {
          "p": "Batch loads still fluctuate, so GShard and Switch gave each expert a fixed slot budget, its <strong>capacity</strong>: the even share \\(kT/N\\) scaled by a capacity factor \\(f_{\\text{cap}}\\). Overflow tokens are dropped, skipping the FFN on the residual path alone. Raising \\(f_{\\text{cap}}\\) drops fewer tokens while leaving more empty padding slots. With 1,024 tokens, 8 experts, top-1 routing, and \\(f_{\\text{cap}} = 1.25\\), each expert gets 160 slots:"
        },
        {
          "math": "\\text{capacity} \\;=\\; f_{\\text{cap}}\\cdot\\frac{k\\,T}{N}\\ \\text{tokens/expert}, \\qquad \\text{overflow}\\ \\to\\ \\text{dropped (residual only)}"
        },
        {
          "chart": "capacity"
        },
        {
          "h": "What works today: fine-grained experts, shared experts &amp; online bias"
        },
        {
          "p": "Modern MoEs (DeepSeek, Qwen, Kimi) moved past coarse experts and heavy auxiliary losses with three refinements:"
        },
        {
          "list": [
            "<strong>Fine-grained experts:</strong> split each expert into smaller sub-experts and activate more of them at the same FLOPs. Choosing 2 of 8 experts gives 28 combinations; choosing 8 of 32 quarter-size experts gives about 10.5 million. Both DeepSeekMoE and OLMoE measured clear quality gains, at the cost of finer dispatch.",
            "<strong>Shared experts:</strong> keep 1 or 2 always-on experts for common knowledge so routed experts can specialize. Evidence is mixed: DeepSeek measured gains, whereas OLMoE measured slightly worse loss when turning 1 of 32 routed experts into a shared one, cutting routing combinations from 35,960 to 4,495.",
            "<strong>Bias balancing (DeepSeek-V3):</strong> a large auxiliary loss pulls tokens away from their best expert, hurting quality. DeepSeek-V3 instead adds a per-expert bias \\(b_i\\) to <em>selection</em> only: after each step, \\(b_i\\) decreases by \\(\\gamma\\) (0.001) if load \\(c_i\\) exceeds the mean \\(\\bar c\\) and increases by \\(\\gamma\\) if below. Gate weights \\(g_i\\) ignore \\(b_i\\), paired with a tiny sequence-wise safeguard (\\(\\alpha = 0.0001\\)):"
          ]
        },
        {
          "math": "\\mathcal{T}(x) = \\mathrm{TopK}_k\\big(s(x) + b\\big), \\qquad g_i \\propto s_i(x), \\qquad b_i \\leftarrow b_i + \\gamma\\,\\mathrm{sign}\\big(\\bar c - c_i\\big)"
        },
        {
          "anim": "moeroute"
        },
        {
          "p": "Across recent models, experts have grown more numerous and narrower. Expert width is one expert's FFN intermediate size, with its ratio to model width in parentheses."
        },
        {
          "table": {
            "head": [
              "Model",
              "Model width",
              "Routed",
              "Active",
              "Shared",
              "Expert width"
            ],
            "rows": [
              [
                "Mixtral 8×7B",
                "4,096",
                "8",
                "2",
                "0",
                "14,336 (3.5×)"
              ],
              [
                "DeepSeekMoE 16B",
                "2,048",
                "64",
                "6",
                "2",
                "1,408 (0.69×)"
              ],
              [
                "Qwen3-235B",
                "4,096",
                "128",
                "8",
                "0",
                "1,536 (0.38×)"
              ],
              [
                "DeepSeek-V3",
                "7,168",
                "256",
                "8",
                "1",
                "2,048 (0.29×)"
              ],
              [
                "Kimi K2",
                "7,168",
                "384",
                "8",
                "1",
                "2,048 (0.29×)"
              ]
            ]
          }
        },
        {
          "callout": "Auxiliary losses compete directly with language modeling: too large an \\(\\alpha\\) forces even routing at the cost of perplexity, while too small causes collapse. Bias balancing eases that trade-off without eliminating it altogether (DeepSeek-V3 still keeps a tiny sequence-wise loss); in V3's 229B ablation, it raised GSM8K from 70.7 to 74.5 while nudging MMLU down from 68.3 to 67.2.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "systems",
      "title": "Systems: all-to-all, LatentMoE & stability",
      "blocks": [
        {
          "p": "Each expert is a self-contained FFN, so a natural layout places different experts on different GPUs. This fourth scaling axis is <strong>expert parallelism (EP)</strong>. Its price is communication, because a token's chosen experts usually sit on other devices."
        },
        {
          "list": [
            "<strong>Two all-to-all exchanges per layer:</strong> every device sends its tokens to the GPUs holding their chosen experts (<em>dispatch</em>), then collects the weighted outputs back (<em>combine</em>).",
            "<strong>MegaBlocks (Gale 2022):</strong> removes fixed capacities by computing all experts as one grouped block-sparse matmul, eliminating padding waste and dropped tokens.",
            "<strong>LatentMoE (Nemotron 3 Super):</strong> projects token activations down from width 4,096 to 1,024 before dispatch and back up after combine, cutting traffic per routed copy to a quarter. NVIDIA spends that saving on more experts: 512 routed with 22 active, versus 128 routed with 6 active in Nemotron 3 Nano, while keeping the shared expert at full width."
          ]
        },
        {
          "callout": "All-to-all is the systems bottleneck. Traffic scales with tokens × width × active experts, and every GPU waits at the combine barrier for the slowest device, so one overloaded expert stalls the whole cluster. Multi-node MoE pays off only when interconnect bandwidth lets communication overlap expert compute.",
          "kind": "pitfall"
        },
        {
          "p": "MoE training is also less numerically stable than dense training. Because the router exponentiates its scores, large logits amplify 16-bit (bf16) rounding errors and trigger loss spikes. Two cheap fixes are standard: run the tiny <strong>router in fp32</strong> (Switch), and add a <strong>router z-loss</strong> (ST-MoE) that penalizes large log-sum-exp values (OLMoE shows visibly spikier loss curves when z-loss is removed):"
        },
        {
          "math": "\\mathcal{L}_{z} \\;=\\; \\frac{1}{T}\\sum_{x}\\Big(\\log\\!\\sum_{j=1}^{N} e^{\\,h_j(x)}\\Big)^{2}"
        },
        {
          "callout": "Fixed capacity limits also make serving nondeterministic. Because slots are shared across a batch, other users' tokens can fill an expert and drop yours, so the same prompt can return different outputs (often cited as a possible cause of GPT-4's run-to-run variability, though never confirmed). Dropless kernels such as MegaBlocks eliminate batch-dependent dropping.",
          "kind": "insight"
        },
        {
          "p": "Finally, sparse MoEs easily <strong>overfit</strong> small fine-tuning sets because they expose huge parameter counts to limited supervision. Two remedies work in practice: freeze routed experts and tune only non-MoE layers (ST-MoE), or scale up supervised fine-tuning data (DeepSeek uses ~1.4M SFT examples)."
        }
      ]
    },
    {
      "id": "deepseek",
      "title": "Case study: DeepSeek-MoE V1 → V3 & upcycling",
      "blocks": [
        {
          "p": "DeepSeek's three MoE generations trace how routing objectives co-evolve with cluster constraints. All three pair fine-grained routed experts with shared experts, refining how load and communication stay balanced."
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
          "p": "V1 balances experts and devices with auxiliary losses. V2 scales to 160 experts across more devices, caps each token to the top \\(M\\) devices, and adds a communication-balancing loss to even out both incoming and outgoing traffic. V3 stores 671B parameters with 37B active (~5.5%), caps routing to at most \\(M = 4\\) nodes, switches to normalized sigmoid gates, and replaces the expert auxiliary loss with online per-expert biases plus a tiny sequence-wise safeguard."
        },
        {
          "h": "Sparse upcycling: turning a dense checkpoint into an MoE"
        },
        {
          "p": "When you already have a pretrained dense checkpoint, <strong>sparse upcycling</strong> avoids starting from zero: clone the dense FFN into \\(N\\) identical experts, attach a fresh router, and continue training so different token streams make the copies diverge (Komatsuzaki et al. 2022). Upcycled T5 and ViT models beat their dense starting checkpoints at roughly half the original pretraining compute, and early Qwen-MoE and MiniCPM-MoE used the method. Upcycling pays off mainly under modest extra compute: when OLMoE upcycled OLMo-1B (2T tokens), an MoE trained from scratch caught up after 500B tokens (a quarter of the dense token budget) and then passed it."
        },
        {
          "callout": "Two V3 components are separate from MoE and often conflated with it. <strong>MLA</strong> (Multi-Head Latent Attention) caches one compressed latent vector \\(c_t^{KV}\\) per token to shrink the KV cache, absorbing \\(W^{UK}\\) into \\(W^Q\\); because position-dependent RoPE rotations cannot fold statically into that product, a few key dimensions stay outside the latent. <strong>MTP</strong> (Multi-Token Prediction) adds a lightweight head predicting 1 extra token ahead for denser training signal and speculative decoding drafts.",
          "kind": "connection"
        },
        {
          "callout": "Both halves of Lecture 4 follow one rule: stop paying full cost on every token. Attention alternatives either fold the past into a fixed state (with periodic full attention for recall) or score it cheaply and read the top \\(k\\). MoE stores many experts and runs only the top \\(k\\). Both cut FLOPs: attention alternatives pay with weaker recall or a full cache, while MoE pays with GPU memory and all-to-all traffic.",
          "kind": "key"
        }
      ]
    }
  ],
  "takeaways": [
    "Without softmax, \\((QK^\\top)V\\) rewrites as \\(Q(K^\\top V)\\), cutting multiply-adds from \\(n^2(d_k+d_v)\\) to \\(2 n d_k d_v\\) (\\(n/d\\) speedup) and giving a parallel-training / fixed-state-decoding duality.",
    "Mamba-2 fades state with an input gate \\(\\gamma_t = f(x_t)\\); Gated DeltaNet adds \\(\\beta_t\\) to erase along \\(k_t\\) before writing \\(v_t\\). Both gates depend only on \\(x_t\\), keeping training parallel.",
    "Fixed states lose exact recall as keys pile up. Models either use hybrids (MiniMax M1 7:1, Qwen 3.5 3:1, Nemotron 3 Nano) or DSA (cheap FP8 indexer + top-\\(k\\) exact attention); MiniMax M2 returned to full attention, and M3 went sparse.",
    "MoE replaces the dense FFN with \\(N\\) experts and a top-\\(k\\) router, decoupling capacity (\\(\\propto N\\)) from FLOPs (\\(\\propto k\\)), while weight VRAM still scales with all \\(N\\) stored experts.",
    "Token-choice top-\\(k\\) dominates and collapses without balancing. Switch's loss \\(\\alpha N\\sum_i f_i P_i\\) pushes busy experts down via \\(\\frac{\\alpha N}{T} f_i\\); DeepSeek-V3 shifts selection with online biases \\(b_i\\) instead.",
    "Expert parallelism pays two bandwidth-bound all-to-all exchanges per layer. MegaBlocks removes capacity drops, LatentMoE compresses sent activations, and an fp32 router plus z-loss stabilizes training.",
    "Modern MoEs pair fine-grained experts with light balancing (DeepSeek-V3: 671B total, 37B active, 256 routed top-8 + 1 shared). Sparse upcycling clones a dense FFN when extra compute is limited."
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
      "label": "Wang et al. 2025 — A Systematic Analysis of Hybrid Linear Attention",
      "url": "https://arxiv.org/abs/2507.06457"
    },
    {
      "label": "DeepSeek-AI 2025 — DeepSeek-V3.2 (DeepSeek Sparse Attention)",
      "url": "https://arxiv.org/abs/2512.02556"
    },
    {
      "label": "GLM-5 Team 2026 — GLM-5 (sparse vs. linear attention ablations)",
      "url": "https://arxiv.org/abs/2602.15763"
    },
    {
      "label": "MiniMax 2025 — Why Did MiniMax M2 End Up as a Full Attention Model?",
      "url": "https://www.minimax.io/news/why-did-m2-end-up-as-a-full-attention-model"
    },
    {
      "label": "MiniMax 2026 — MiniMax M3 (sparse attention)",
      "url": "https://www.minimax.io/blog/minimax-m3"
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
      "label": "Komatsuzaki et al. 2022 — Sparse Upcycling",
      "url": "https://arxiv.org/abs/2212.05055"
    },
    {
      "label": "Dai et al. 2024 — DeepSeekMoE (fine-grained + shared experts)",
      "url": "https://arxiv.org/abs/2401.06066"
    },
    {
      "label": "Muennighoff et al. 2024 — OLMoE (ablations on granularity, shared experts, balancing, upcycling)",
      "url": "https://arxiv.org/abs/2409.02060"
    },
    {
      "label": "DeepSeek-AI 2024 — DeepSeek-V3 (aux-loss-free balancing, MLA, MTP)",
      "url": "https://arxiv.org/abs/2412.19437"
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
      "explain": "\\((QK^\\top)V\\) costs \\(2n^2 d\\) multiplications and \\(Q(K^\\top V)\\) costs \\(2nd^2\\), so the ratio is \\(n/d = 65{,}536 / 128 = 512\\). The other choices come from misreading \\(n\\) or dividing by \\(2d\\) or \\(d/2\\)."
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
      "explain": "Softmax applies a nonlinear row-wise normalization to the full \\(n\\times n\\) matrix \\(QK^\\top\\), sitting between the two products and blocking the regrouping. \\(d_k\\) and \\(d_v\\) can match or differ, no matrix inverse is needed, and precision does not govern associativity."
    },
    {
      "id": 3,
      "section": "Linear attention",
      "q": "Once softmax is dropped, how do the parallel training form and the recurrent decoding form \\(S_t = S_{t-1} + k_t v_t^\\top,\\; y_t = q_t^\\top S_t\\) relate?",
      "options": [
        "Both approximate softmax attention to within a fixed scalar factor",
        "They compute the same function, so you can train in parallel and decode recurrently",
        "The parallel form runs at inference, while the recurrent form is needed for training",
        "The recurrent form grows linearly in state size, while the parallel form stays fixed"
      ],
      "answer": 1,
      "explain": "Dropping softmax changes the function itself. Once dropped, the causal parallel form and the recurrent update are exact duals: identical outputs, computed with matrix products during training and a fixed \\(d_k\\times d_v\\) state during decoding. Swapping training and inference roles is backwards, and the recurrent state never grows with \\(n\\)."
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
      "explain": "Because \\(\\gamma_t = f(x_t)\\) depends only on the current token input, every gate can be computed up front in parallel, keeping the parallel/recurrent duality intact. A fixed constant across tokens would also parallelize, yet that describes RetNet rather than Mamba-2."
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
      "explain": "Since \\(k_t^\\top k_t = 1\\), \\(k_t^\\top(I - k_t k_t^\\top) = 0\\) erases the old value 8 along \\(k_t\\) and replaces it with \\(v_t = 5\\). Plain linear attention adds them to get 13, while \\(\\beta_t = 0\\) would leave the old value 8 unchanged."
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
      "explain": "A \\(d_k\\times d_v\\) state has bounded rank, so overlapping keys eventually corrupt earlier entries; periodic softmax layers restore exact recall. Pure linear/gated recurrences do train in parallel, and avoiding a growing KV cache is their main advantage."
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
      "explain": "DSA's FP8 lightning indexer scores every past key cheaply (still quadratic, with tiny constants), and exact softmax attention runs only on the top-\\(k\\) selected entries. Compressing old tokens into a fixed state describes a recurrent hybrid, and dropping softmax describes linear attention."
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
      "explain": "Jointly training both the base weights and the indexer (150B tokens in GLM-4.7-Flash) brings 128K RULER accuracy back to 78.86. With the base model frozen, its attention layers never adapt to attending only to the selected top-\\(k\\) slice, and raising indexer precision does not fix that."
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
      "explain": "FLOPs follow active parameters (~13B in both models), whereas any token in a batch may route to any expert, so all 47B parameters must remain resident in HBM. Loading only 2 experts fails because different tokens pick different experts."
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
      "explain": "In expert-choice, each expert picks a fixed count of its top tokens across the sequence, making load exact by construction while leaving unpopular tokens with zero experts and using future tokens (non-causal). Giving every token \\(k\\) experts with uneven load describes token-choice, and the router still gets gradients through gate weights."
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
      "explain": "\\(f_i\\) is an argmax count with zero derivative almost everywhere, so no gradient flows through \\(f_i\\). Instead, \\(\\partial \\mathcal{L}_{\\text{bal}}/\\partial p_i(x) = \\frac{\\alpha N}{T} f_i\\) scales each expert's downward push by its load \\(f_i\\), penalizing overloaded experts most."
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
      "explain": "Per-expert capacity is \\(1.25 \\times 4{,}096 / 64 = 80\\) tokens. In GShard and Switch, the 20 overflow tokens are dropped onto the residual path rather than rerouted to a second-choice expert; processing all 100 describes dropless kernels like MegaBlocks."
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
      "explain": "DeepSeek-V3 adds \\(b_i\\) to the scores only when selecting the top-\\(k\\) experts; the gate weight still uses the unbiased affinity \\(s_i(x)\\), so balancing does not inject a competing gradient against the LM loss or distort the output weight of selected tokens."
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
      "explain": "LatentMoE projects activations into a narrower latent vector before dispatch and up-projects after combine (keeping the shared expert at full width), shrinking bytes sent per token. Replicating every expert defeats the memory savings of expert parallelism, and router logits are tiny compared to activations."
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
      "explain": "The router is one tiny linear layer plus softmax, so running it in fp32 is nearly free, and the z-loss keeps its log-partition from drifting. Moving all expert FFNs to fp32 is expensive and misses the router's softmax overflow, while \\(\\alpha\\) controls load balance rather than logit magnitude."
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
      "explain": "Upcycling copies the trained dense FFN into every expert so each starts functional, then lets continued sparse training with a new router make the copies diverge. Slicing the dense FFN splits weights that were trained to work together."
    }
  ]
});
