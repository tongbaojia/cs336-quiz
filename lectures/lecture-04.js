/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 4,
  "estMinutes": 19,
  "topics": [
    "MoE",
    "routing",
    "load balancing",
    "expert parallelism",
    "DeepSeek"
  ],
  "overview": "Mixture-of-Experts replaces a Transformer's dense FFN with \\(N\\) parallel <strong>expert</strong> FFNs and a lightweight <strong>router</strong> that activates only the top-\\(k\\) per token (\\(k \\ll N\\)) — decoupling total parameter count (\\(\\propto N\\)) from per-token FLOPs (\\(\\propto k\\)). Lecture 4 covers token- vs. expert-choice routing, load-balancing objectives (Switch auxiliary loss, router z-loss, DeepSeek-V3 bias balancing), all-to-all communication under expert parallelism, sparse upcycling, and the DeepSeek-MoE V1→V3 architecture.",
  "sections": [
    {
      "id": "why-moe",
      "title": "Sparsity: capacity without compute",
      "blocks": [
        {
          "p": "A standard transformer block spends roughly two-thirds of its parameters in the FFN. A <strong>sparse MoE</strong> replaces that single FFN with \\(N\\) parallel expert FFNs \\(E_1,\\dots,E_N\\) and a router that, per token, selects only \\(k\\) of them (1 or 2 in early designs, 4 to 8 with today's smaller experts). This is <em>conditional computation</em>: total capacity scales with \\(N\\), but the compute each token pays scales with \\(k\\)."
        },
        {
          "math": "\\underbrace{|\\theta|}_{\\text{capacity}\\;\\propto\\;N} \\qquad\\text{decoupled from}\\qquad \\underbrace{\\text{FLOPs}/\\text{token}}_{\\text{compute}\\;\\propto\\;k}, \\qquad k \\ll N"
        },
        {
          "p": "Four properties drive MoE adoption: (1) at fixed FLOPs, more parameters yield lower loss — MoEs trace a better compute-vs-quality frontier (Fedus et al. 2021); (2) they train faster to a target loss (OLMoE); (3) they match larger dense peers at a fraction of the active parameters — Mixtral 8×7B (~47B total, ~13B active) roughly matches Llama-2 70B; (4) experts shard cleanly across devices. The cost is weight memory, all-to-all communication, and heuristic, sometimes-unstable routing objectives."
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
                "≈ N× — <strong>no saving</strong>"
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
          "callout": "The bet behind MoE: <strong>capacity is cheap, compute is expensive.</strong> Parameters cost memory (you can buy more GPUs); FLOPs cost wall-clock on the critical path. MoE spends the cheap resource to save the expensive one — adding knowledge a token can <em>look up</em> without making every token pay for it.",
          "kind": "insight"
        },
        {
          "callout": "An MoE does <strong>not</strong> shrink your memory footprint — all \\(N\\) experts must be resident, so weight VRAM scales with <em>total</em> not active params. The win is FLOPs and quality-per-FLOP, never footprint. A '47B' MoE needs ~47B-params worth of HBM even though it computes like a 13B.",
          "kind": "pitfall"
        },
        {
          "list": [
            "<strong>Shazeer et al. 2017</strong> — sparsely-gated MoE between LSTMs; noisy top-k gating + a load-balance loss; up to 137B params.",
            "<strong>GShard</strong> (Lepikhin 2020) — top-2 routing scaled to 600B params for translation; per-expert capacity limit + auxiliary balance loss.",
            "<strong>Switch Transformer</strong> (Fedus 2021) — top-<strong>1</strong> routing to 1.6T params; defines the capacity factor; selective-fp32 + init tricks for stability.",
            "<strong>GLaM / ST-MoE</strong> — GLaM is a decoder-only MoE LM; ST-MoE (Zoph 2022) is an encoder-decoder and adds the router z-loss.",
            "<strong>Mixtral, DBRX, Grok</strong> (2024) — open softmax top-2/top-4 decoder MoEs.",
            "<strong>DeepSeek-MoE, Qwen-MoE</strong> — fine-grained + shared experts; <strong>DeepSeek-V3</strong> (671B total / 37B active) sets the open frontier with aux-loss-free balancing."
          ]
        }
      ]
    },
    {
      "id": "anatomy",
      "title": "Anatomy of an MoE layer",
      "blocks": [
        {
          "p": "Almost always the MoE replaces the MLP; routing attention heads is rare (ModuleFormer, JetMoE). Three things vary across designs: the <strong>routing function</strong>, the <strong>expert size/count</strong>, and the <strong>training objective</strong>. The forward pass is a router-weighted sum over the selected experts:"
        },
        {
          "math": "y(x) \\;=\\; \\sum_{i \\in \\mathcal{T}(x)} g_i(x)\\, E_i(x), \\qquad \\mathcal{T}(x) = \\mathrm{TopK}_k\\big(h(x)\\big), \\qquad h(x) = W_r\\,x"
        },
        {
          "p": "The router \\(W_r\\) is a linear projection (\\(d_{\\text{model}} \\to N\\)) with negligible FLOPs. The pipeline per token: compute affinities \\(h(x)\\), select the top-\\(k\\) experts, map their scores to gate weights \\(g_i\\), dispatch the token to those experts, then combine outputs weighted by \\(g_i\\). The gate is usually a softmax over affinities:"
        },
        {
          "math": "g_i(x) \\;=\\; \\frac{\\exp\\!\\big(h_i(x)\\big)}{\\sum_{j=1}^{N}\\exp\\!\\big(h_j(x)\\big)}"
        },
        {
          "code": "def moe_layer(x, W_r, experts, k):\n    # x: (T, D);  N experts;  top-k routing\n    h = x @ W_r                      # (T, N) affinities\n    p = softmax(h, dim=-1)\n    gate, idx = p.topk(k, dim=-1)    # token-choice top-k\n    gate = gate / gate.sum(-1, keepdim=True)   # renormalize selected\n    y = zeros_like(x)\n    for j in range(k):                # scatter to chosen experts\n        e = idx[:, j]\n        y += gate[:, j, None] * apply_per_token_expert(experts, e, x)\n    return y",
          "lang": "python"
        },
        {
          "callout": "Where the softmax sits matters. <strong>Gate-then-TopK</strong> (DeepSeek V1-2, Grok, Qwen): softmax over all \\(N\\), then keep the top-\\(k\\) weights as-is. <strong>TopK-then-softmax</strong> (Mixtral, DBRX): select first, renormalize only the chosen \\(k\\) so gates sum to 1. The code above looks like the first but is the second: renormalizing the kept softmax weights gives exactly a softmax over the \\(k\\) selected logits. DeepSeek-V3 swaps the softmax for a per-expert <em>sigmoid</em> affinity, then normalizes the selected gates.",
          "kind": "note"
        },
        {
          "callout": "Because only \\(k\\) of \\(N\\) experts run, the layer is a learned, sparse lookup over sub-networks — the same trick as conditional computation in Shazeer 2017, but now cheap enough to dominate the parameter budget of frontier models.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "routing",
      "title": "Routing: who chooses whom",
      "blocks": [
        {
          "p": "Most routing reduces to 'choose top-\\(k\\)', but the choice can run in either direction — or be solved globally. This single decision drives load balance, causality, and whether tokens get dropped."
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
                "none — needs aux loss",
                "collapse; capacity overflow drops"
              ],
              [
                "Expert-choice",
                "expert picks its top tokens",
                "exact by construction",
                "some tokens get 0 experts; not causal"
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
          "p": "In practice almost everyone uses <strong>token-choice top-k</strong>. The interesting axis is \\(k\\): Switch runs top-1; GShard, Mixtral, and Grok use 2; Qwen-MoE and DBRX use 4; DeepSeek routes 6-8 fine-grained experts. Top-1 is cheapest and easiest to shard but gives the router a weak learning signal; \\(k\\!\\ge\\!2\\) lets gradients compare experts at the cost of more compute and comm."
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
          "callout": "Alternatives exist but rarely win: <strong>hashing</strong> (fixed random routes) is a stubbornly strong baseline (Roller 2021); <strong>RL</strong> over routes is the 'right' answer in principle (Bengio 2013) but gradient variance kills it; <strong>linear-assignment / BASE layers</strong> (Lewis 2021, Clark 2022) buy balance by solving a matching problem each step.",
          "kind": "connection"
        },
        {
          "callout": "Token-choice gives <em>no</em> balance guarantee, so it leans on an auxiliary loss and still drops overflow tokens. Expert-choice flips the failure: load is perfectly balanced, but a token can be picked by <strong>zero</strong> experts, and because experts look across the whole batch it is awkward to keep autoregressive/causal.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "load-balancing",
      "title": "Load balancing & the training objective",
      "blocks": [
        {
          "p": "Systems efficiency demands experts get used <em>evenly</em> — idle experts waste their device, overloaded ones drop tokens. But left alone, routing collapses onto a few favorites, and the hard top-\\(k\\) decision is non-differentiable. Three historical fixes: RL on the gating policy, stochastic perturbations, and heuristic balancing losses. Practice overwhelmingly picks the last. The Switch Transformer auxiliary loss is the template:"
        },
        {
          "math": "\\mathcal{L}_{\\text{bal}} \\;=\\; \\alpha\\,N \\sum_{i=1}^{N} f_i\\, P_i, \\qquad f_i = \\tfrac{1}{T}\\sum_{x}\\mathbf{1}\\{\\arg\\max_j p_j(x) = i\\}, \\qquad P_i = \\tfrac{1}{T}\\sum_{x} p_i(x)"
        },
        {
          "p": "\\(f_i\\) is the hard fraction of tokens routed to expert \\(i\\); \\(P_i\\) is its mean soft probability. When soft and hard loads agree (\\(P_i \\approx f_i\\)), the loss is approximately \\(\\alpha N\\sum_i f_i^2\\), taking value \\(\\alpha\\) under uniform load (\\(f_i=P_i=1/N\\)) and \\(\\alpha N\\) under complete collapse. (Uniform is not the global minimum over all valid routing distributions; what balances load is the gradient.) Because \\(f_i\\) is a piecewise-constant argmax count with zero gradient almost everywhere, the signal flows strictly through \\(P_i\\): \\(\\;\\partial \\mathcal{L}_{\\text{bal}}/\\partial p_i(x) = \\frac{\\alpha N}{T^2}\\sum_{x'} \\mathbf{1}\\{\\arg\\max_j p_j(x')=i\\} = \\frac{\\alpha N}{T} f_i\\) — proportional to how often expert \\(i\\) already wins, so overloaded experts are pushed down hardest."
        },
        {
          "callout": "The elegance: the loss multiplies a <strong>non-differentiable</strong> load term \\(f_i\\) by a <strong>differentiable</strong> probability term \\(P_i\\). You can't backprop through the discrete route, so you instead penalize the soft probability of whichever experts are over-chosen — a surrogate that steers routing toward balance without ever differentiating the argmax.",
          "kind": "insight"
        },
        {
          "p": "Even with the loss, instantaneous load is bursty, so each expert has a fixed <strong>capacity</strong>. Tokens past it overflow and are <em>dropped</em> — they skip the FFN and pass through on the residual only. The capacity factor \\(f_{\\text{cap}}\\) trades dropped tokens against wasted compute/memory:"
        },
        {
          "math": "\\text{capacity} \\;=\\; f_{\\text{cap}}\\cdot\\frac{k\\,T}{N}\\ \\text{tokens/expert}, \\qquad \\text{overflow}\\ \\to\\ \\text{dropped (residual only)}"
        },
        {
          "p": "DeepSeek's modern recipe layers three ideas: <strong>fine-grained experts</strong> (split each expert into several smaller ones and route more of them — far more routing combinations per FLOP), <strong>shared experts</strong> (a handful always-on for common knowledge, freeing routed experts to specialize), and <strong>aux-loss-free balancing</strong> — a per-expert bias added to the selection score only, nudged online toward balanced load while the gate value stays untouched:"
        },
        {
          "math": "\\mathcal{T}(x) = \\mathrm{TopK}_k\\big(s(x) + b\\big), \\qquad g_i \\propto s_i(x), \\qquad b_i \\leftarrow b_i + \\gamma\\,\\mathrm{sign}\\big(\\bar c - c_i\\big)"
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
          "callout": "The aux loss directly <em>fights</em> the LM loss: too large an \\(\\alpha\\) trades quality for balance, too small and you get collapse and dropped tokens. DeepSeek-V3's bias trick is attractive precisely because it changes <strong>who gets selected</strong> without injecting a competing gradient into the gate — balance without taxing the language objective. (Note OLMoE found gains from fine-grained experts but, unlike DeepSeek, <em>none</em> from shared ones — the recipe is not settled.)",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "systems",
      "title": "Systems: all-to-all, parallelism, instability",
      "blocks": [
        {
          "p": "MoEs parallelize beautifully — each expert FFN can live on its own device — which is exactly why they scale. This is <strong>expert parallelism</strong>, composable with data/tensor/pipeline parallel. But routing tokens to far-away experts is a communication problem, not a compute one."
        },
        {
          "list": [
            "<strong>Expert parallelism (EP):</strong> shard the \\(N\\) experts across devices; each holds \\(N/\\text{EP}\\) of them.",
            "<strong>Two all-to-all per MoE layer:</strong> a <em>dispatch</em> sends each token to its expert's device, then a <em>combine</em> gathers the weighted outputs back.",
            "<strong>MegaBlocks</strong> (Gale 2022): recast the MoE forward as block-sparse matmuls, eliminating capacity-factor token drops and padding waste — used in many open MoEs."
          ]
        },
        {
          "callout": "All-to-all is the real bottleneck. It is bandwidth-bound, scales with tokens × \\(d_{\\text{model}}\\), and — worse — <strong>stalls on imbalance</strong>: one overloaded expert makes every device wait at the collective. Multi-node MoE only pays off when interconnect (NVLink/InfiniBand) is fast enough that comm hides behind expert compute.",
          "kind": "pitfall"
        },
        {
          "p": "MoEs are also less stable than dense models: router logits can blow up, saturating the softmax and amplifying roundoff. The standard fixes are to compute the <strong>router in fp32</strong> even under bf16 training (Fedus 2021), and to add a <strong>z-loss</strong> (Zoph 2022) that penalizes large logits via the log-partition function:"
        },
        {
          "math": "\\mathcal{L}_{z} \\;=\\; \\frac{1}{T}\\sum_{x}\\Big(\\log\\!\\sum_{j=1}^{N} e^{\\,h_j(x)}\\Big)^{2}"
        },
        {
          "callout": "MoEs with a hard capacity limit add a genuine source of <em>nondeterminism</em>. Token dropping is decided at the <strong>batch</strong> level, so other users' tokens sharing your batch can push yours over an expert's capacity — identical prompts can route, and answer, differently. The lecture notes speculation that this explained GPT-4's run-to-run variability; it was never confirmed. Serving stacks that never drop tokens avoid the effect.",
          "kind": "insight"
        },
        {
          "p": "Finally, sparse MoEs <strong>overfit</strong> small fine-tuning sets — too many specialized parameters for too little data. Two fixes seen in the wild: freeze the experts and fine-tune only the non-MoE MLPs (Zoph 2022), or simply use much more SFT data (DeepSeek's ~1.4M examples)."
        }
      ]
    },
    {
      "id": "deepseek",
      "title": "Case study: DeepSeek-MoE V1 → V3 & upcycling",
      "blocks": [
        {
          "p": "The DeepSeek line is the clearest modern arc — each version keeps fine-grained + shared experts and changes the balancing and gating. By V3 the headline is 671B total parameters but only 37B active per token."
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
                "Total / active",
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
                "sigmoid"
              ],
              [
                "Balancing",
                "expert + device aux",
                "+ comm-balance, device-limited",
                "aux-loss-free bias + seq-wise"
              ],
              [
                "Also ships",
                "fine-grained experts",
                "MLA",
                "MLA + MTP"
              ]
            ]
          }
        },
        {
          "p": "V1 establishes the template: standard top-k with fine-grained (64) + shared (2) experts and a classic expert + device auxiliary loss. V2 scales to 236B and adds device-limited routing plus a <em>communication</em>-balancing loss (balancing tokens in <em>and</em> out of each device). V3 drops the aux loss in favor of the per-expert bias trick, adds a light sequence-wise balance term, and switches to sigmoid gating."
        },
        {
          "p": "<strong>Upcycling</strong> sidesteps training from scratch: clone a dense model's FFN into \\(N\\) experts and continue training (Komatsuzaki 2022). Qwen-MoE was upcycled from Qwen-1.8B (60 experts, top-4, 4 shared); MiniCPM-MoE from MiniCPM with ~520B extra tokens. It is cheap, and reported results beat the dense checkpoint it started from: Komatsuzaki et al. improve on T5 and ViT models with about half the original pretraining compute."
        },
        {
          "callout": "Two non-MoE pieces ship alongside DeepSeek-V3 and are easy to conflate with it: <strong>MLA</strong> (multi-head latent attention — compress K/V into a low-rank latent \\(c^{KV}_t\\) so the KV-cache is tiny) and <strong>MTP</strong> (multi-token prediction heads for a denser training signal / speculative decoding). Orthogonal to MoE, but part of why V3 is efficient end-to-end.",
          "kind": "connection"
        },
        {
          "callout": "The summary: MoEs exploit that <em>not every token needs the full model</em>. Discrete routing is genuinely hard, but top-\\(k\\) heuristics plus balancing losses work in practice, and there is now substantial empirical evidence that MoEs are cost-effective — most top open models are sparse.",
          "kind": "key"
        },
        {
          "callout": "<strong>Spring 2026 evolution:</strong> Retitled <em>Attention Alternatives and Mixture of Experts</em>, adding a first half on cheaper long-context attention — <strong>Linear Attention</strong> (\\(Q(K^\\top V)\\) parallel/recurrent duality), <strong>Mamba-2</strong> (gated decay), <strong>Gated DeltaNet</strong> (write/erase gate), and <strong>DeepSeek Sparse Attention</strong> (its token selector is still quadratic, but low-dimensional and cheap) — emphasizing <strong>MoE + linear/full-attention hybrids</strong> (e.g., Qwen 3.5 ~3:1, MiniMax M1 7:1) over pure fixed-state recurrence.",
          "kind": "connection",
          "title": "Spring 2026 update"
        }
      ]
    }
  ],
  "takeaways": [
    "MoE replaces the dense FFN with \\(N\\) experts and a top-\\(k\\) router, decoupling parameter capacity (\\(\\propto N\\)) from per-token FLOPs (\\(\\propto k\\)).",
    "MoE saves FLOPs, not VRAM: all \\(N\\) experts remain resident in memory, so weight footprint scales with total rather than active parameters.",
    "Token-choice top-\\(k\\) dominates in practice; because discrete selection is non-differentiable and RL suffers high variance, training relies on heuristic balancing objectives.",
    "The Switch auxiliary loss \\(\\alpha N\\sum_i f_i P_i\\) penalizes overused experts with gradient \\(\\frac{\\alpha N}{T} f_i\\) flowing strictly through soft probabilities \\(P_i\\).",
    "Per-expert capacity \\(f_{\\text{cap}} \\cdot kT/N\\) drops overflow tokens to the residual path; because capacity is enforced per batch, dropping introduces cross-request nondeterminism.",
    "Stability requires an fp32 router and often a logit z-loss; under expert parallelism, the primary systems bottleneck is two bandwidth-bound all-to-all collectives that stall on stragglers.",
    "DeepSeek-V3 (671B total / 37B active) combines fine-grained + shared experts with aux-loss-free bias balancing (plus a light sequence-wise term); sparse upcycling initializes experts by cloning a dense FFN."
  ],
  "references": [
    {
      "label": "CS336 Lecture 4 slides — Mixture of Experts (Hashimoto)",
      "url": "https://github.com/stanford-cs336/spring2025-lectures/blob/98455ec198c9a88ec1ab2b1c4058662431b54ce3/nonexecutable/2025%20Lecture%204%20-%20MoEs.pdf"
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
      "url": "https://arxiv.org/abs/2212.05055"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Sparsity",
      "q": "An MoE layer uses top-\\(k\\) routing over \\(N\\) experts. You double \\(N\\) and keep \\(k\\) and the size of each expert fixed. What changes?",
      "options": [
        "Expert FLOPs per token double; stored weights stay the same",
        "Stored weights and expert FLOPs per token both double",
        "Stored weights double; expert FLOPs per token stay the same",
        "Stored weights stay the same; expert FLOPs per token halve"
      ],
      "answer": 2,
      "explain": "Storage scales with \\(N\\) because every expert is kept; compute scales with \\(k\\) because only the routed experts run. The router also gets wider, but it is tiny."
    },
    {
      "id": 2,
      "section": "Why MoE",
      "q": "Mixtral 8×7B stores about 47B parameters. About 45B of them are expert FFNs, 8 per layer, with top-2 routing. How many parameters does one token use?",
      "options": [
        "About 13B",
        "About 8B",
        "About 24B",
        "About 47B"
      ],
      "answer": 0,
      "explain": "Two of eight experts is \\(45\\times 2/8 \\approx 11\\)B, plus about 2B of always-used weights. Counting one expert gives about 8B; 47B is what memory has to hold."
    },
    {
      "id": 3,
      "section": "Why MoE",
      "q": "A team picks an MoE over a dense model with the same active parameter count, hoping to serve it on fewer GPUs. How does its weight memory compare with the dense model's?",
      "options": [
        "Equal, since only the routed experts are resident",
        "Smaller, since the experts share one set of weights",
        "Smaller, since each expert is a slice of one dense FFN",
        "Larger, since every expert has to stay resident"
      ],
      "answer": 3,
      "explain": "Any token may route to any expert, so all \\(N\\) stay in memory and weight storage follows total parameters. MoE saves FLOPs at a given quality, not footprint."
    },
    {
      "id": 4,
      "section": "Routing",
      "q": "Reinforcement learning is a principled way to train discrete routing decisions. Why do MoEs rarely use it?",
      "options": [
        "Its reward needs a label for each token's correct expert",
        "Its gradient estimates are noisy and it adds complexity",
        "It balances load well but cannot optimize the LM loss",
        "It makes the router too large to compute in full precision"
      ],
      "answer": 1,
      "explain": "REINFORCE works in principle, and the reward can simply be the LM loss, but high gradient variance and extra machinery make it lose to top-\\(k\\) with a balancing heuristic."
    },
    {
      "id": 5,
      "section": "Routing",
      "q": "What did Switch Transformer change in its routing relative to GShard?",
      "options": [
        "Each expert picks its tokens instead of the reverse",
        "Each token goes to one expert instead of two",
        "A fixed hash assigns experts instead of a learned router",
        "A score bias balances load instead of an auxiliary loss"
      ],
      "answer": 1,
      "explain": "Top-1 routing halves expert compute and dispatch traffic relative to top-2. Switch kept learned token-choice routing and an auxiliary loss; the score bias came later, with DeepSeek-V3."
    },
    {
      "id": 6,
      "section": "Load balancing",
      "q": "In the Switch balance loss \\(\\alpha N\\sum_i f_i P_i\\), \\(f_i\\) is the fraction of tokens whose top expert is \\(i\\) and \\(P_i\\) is its mean router probability. How does the gradient act?",
      "options": [
        "Through \\(f_i\\), scaled by \\(P_i\\), so likely experts are pushed down hardest",
        "Through \\(P_i\\), scaled by \\(1/f_i\\), so idle experts are pulled up hardest",
        "Through \\(f_i\\) and \\(P_i\\) equally, so every expert is pushed toward \\(1/N\\)",
        "Through \\(P_i\\), scaled by \\(f_i\\), so busy experts are pushed down hardest"
      ],
      "answer": 3,
      "explain": "\\(f_i\\) counts argmaxes, so its gradient is zero almost everywhere and it acts as a constant weight on \\(P_i\\). The softmax then hands the probability taken from busy experts to the others."
    },
    {
      "id": 7,
      "section": "Load balancing",
      "q": "A layer has 64 experts and balance loss \\(\\alpha N\\sum_i f_i P_i\\). Compare total collapse (one expert has \\(f=P=1\\)) with perfectly uniform load. How many times larger is the loss under collapse?",
      "options": [
        "64×",
        "8×",
        "4,096×",
        "128×"
      ],
      "answer": 0,
      "explain": "Collapse gives \\(\\alpha N\\cdot 1 = 64\\alpha\\); uniform gives \\(\\alpha N\\cdot N\\cdot(1/N)^2 = \\alpha\\). The ratio is \\(N\\)."
    },
    {
      "id": 8,
      "section": "Load balancing",
      "q": "A Switch-style layer routes 4,096 tokens top-1 over 64 experts with capacity factor 1.25. One expert is chosen by 100 tokens. What happens?",
      "options": [
        "It processes 80; the other 20 go to their second-choice expert",
        "It processes 64; the other 36 pass through on the residual alone",
        "It processes 80; the other 20 pass through on the residual alone",
        "It processes all 100; the other experts wait until it has finished"
      ],
      "answer": 2,
      "explain": "Capacity is \\(1.25\\times 4096/64 = 80\\) tokens. Overflow is dropped rather than rerouted, so those tokens get no expert output. Leaving out the capacity factor gives 64."
    },
    {
      "id": 9,
      "section": "Stability",
      "q": "An MoE served with greedy decoding and a hard per-expert capacity gives different answers to the same prompt. Which MoE-specific cause does the lecture describe?",
      "options": [
        "The router adds sampling noise at inference, and your tokens change experts",
        "The balancing bias keeps updating online, and your tokens change experts",
        "Requests land on different replicas, and each one holds different experts",
        "Other requests in the batch fill an expert, and some of your tokens are dropped"
      ],
      "answer": 3,
      "explain": "Capacity is shared by the whole batch, so other people's tokens decide whether yours overflow. Router noise is a training-time device, and the V3-style bias is frozen at inference."
    },
    {
      "id": 10,
      "section": "Stability",
      "q": "The router z-loss is \\(\\frac{1}{T}\\sum_x\\big(\\log\\sum_j e^{h_j(x)}\\big)^2\\). What does it keep under control?",
      "options": [
        "The magnitude of the router logits",
        "The evenness of the expert loads",
        "The norm of the expert weights",
        "The entropy of the routing choice"
      ],
      "answer": 0,
      "explain": "The penalized term is the log-partition function, which grows with the logits, so the loss keeps the softmax input in a well-behaved range. Evenness of load is the job of the separate balance loss."
    },
    {
      "id": 11,
      "section": "Stability",
      "q": "Training an MoE in bf16, you trace loss spikes to roundoff in the router's softmax. What is the cheapest standard fix?",
      "options": [
        "Run just the expert FFNs in fp32",
        "Keep the router in bf16 and raise \\(k\\)",
        "Run just the router computation in fp32",
        "Keep the router in bf16 and freeze it"
      ],
      "answer": 2,
      "explain": "The router is one small linear layer plus a softmax, so fp32 there costs almost nothing. Moving the experts to fp32 would double the size of most of the weights and leave the unstable softmax alone."
    },
    {
      "id": 12,
      "section": "Routing",
      "q": "You switch a layer from token-choice to expert-choice routing. What do you gain, and what do you give up?",
      "options": [
        "Every token gets exactly \\(k\\) experts, but load may become uneven",
        "Load becomes exactly even, but some tokens may get no expert",
        "Load becomes exactly even, but the router can no longer learn",
        "Routing becomes causal, but some experts may get no tokens"
      ],
      "answer": 1,
      "explain": "Each expert takes a fixed number of its top-scoring tokens, so balance holds by construction and unpopular tokens can be missed. It is also not causal, because an expert ranks tokens across the whole sequence or batch."
    },
    {
      "id": 13,
      "section": "DeepSeek",
      "q": "What do the shared experts in DeepSeekMoE do?",
      "options": [
        "Process every token, so the routed experts can specialize",
        "Process the tokens that overflow a routed expert's capacity",
        "Reuse one set of expert weights across all of the layers",
        "Sit on every device, so dispatch needs no communication"
      ],
      "answer": 0,
      "explain": "Shared experts bypass the router and absorb common computation. OLMoE's ablation found no gain from them, so their value is still debated."
    },
    {
      "id": 14,
      "section": "Load balancing",
      "q": "In DeepSeek-V3, expert \\(i\\) was overloaded in the last step. How does its main balancing mechanism respond?",
      "options": [
        "Lowers \\(b_i\\), which shrinks its gate value for every token that selects it",
        "Raises its auxiliary loss, which sends a gradient into the router weights",
        "Lowers its capacity, which drops tokens until the load is even again",
        "Lowers \\(b_i\\), which affects who selects the expert but not its gate value"
      ],
      "answer": 3,
      "explain": "The bias is added to the scores only when choosing the top-\\(k\\); the gate uses the unbiased score, so the LM loss sees no competing gradient. V3 also keeps a light sequence-wise auxiliary loss as a complement."
    },
    {
      "id": 15,
      "section": "Systems",
      "q": "Under expert parallelism, one expert receives three times the average load. Why does the whole layer slow down?",
      "options": [
        "The dispatch all-to-all sends every token to all of the experts",
        "The combine all-to-all waits for the device holding that expert",
        "The router recomputes its softmax for each overflowing token",
        "The gradient all-reduce averages that expert over all devices"
      ],
      "answer": 1,
      "explain": "Outputs can only be combined once the slowest device is done, so the layer runs at the pace of the busiest expert. Dispatch sends each token only to the experts it chose."
    },
    {
      "id": 16,
      "section": "Upcycling",
      "q": "In sparse upcycling (Komatsuzaki et al. 2022), how are the experts initialized?",
      "options": [
        "Split the dense model's FFN across the experts, then keep training",
        "Train the experts separately on different domains, then merge them",
        "Copy the dense model's FFN into each expert, then keep training",
        "Distill the dense model into randomly initialized experts, then fine-tune"
      ],
      "answer": 2,
      "explain": "Every expert starts as the same copy of the dense FFN and they diverge as training continues. Splitting would leave each expert only a fraction of the trained function."
    }
  ]
});
