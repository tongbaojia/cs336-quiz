/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 3,
  "estMinutes": 20,
  "topics": [
    "pre-norm",
    "RMSNorm",
    "SwiGLU",
    "RoPE",
    "GQA"
  ],
  "overview": "Modern dense LMs converge on a single decoder template: <strong>pre-norm + RMSNorm + SwiGLU + RoPE + GQA</strong> with biases dropped. Lecture 3 dissects each axis from the 2017 Transformer — separating load-bearing mechanisms (pre-norm gradient stability, GQA decode bandwidth) from wide, near-flat hyperparameter basins governed by systems constraints.",
  "sections": [
    {
      "id": "recap",
      "title": "The standard Transformer, and what you built",
      "blocks": [
        {
          "p": "The 2017 Transformer (Vaswani et al.) is the common ancestor; the block you implement in the assignment is a stripped, modernized <em>decoder-only</em> version. Tatsu's framing: there is <em>low consensus</em> on most architecture knobs — except pre-norm — and a steady drift toward 'LLaMA-like' designs. Over 19 dense models shipped in the past year, most differing only in minor tweaks."
        },
        {
          "callout": "The theme of the lecture: the best way to learn architecture is to build it; the second best is to mine what everyone else shipped. The real signal isn't any single paper's ablation — it's the <strong>convergence</strong> across dozens of independent teams.",
          "kind": "key"
        },
        {
          "h": "Original (2017) vs. the modern variant"
        },
        {
          "table": {
            "head": [
              "Axis",
              "Original Transformer (2017)",
              "Modern decoder (LLaMA-like)"
            ],
            "rows": [
              [
                "Norm placement",
                "post-norm",
                "pre-norm"
              ],
              [
                "Norm type",
                "LayerNorm",
                "RMSNorm"
              ],
              [
                "Positions",
                "sinusoidal absolute",
                "RoPE (rotary)"
              ],
              [
                "FFN",
                "ReLU, d_ff = 4·d_model",
                "SwiGLU, d_ff ≈ (8/3)·d_model"
              ],
              [
                "Linear / norm bias",
                "present",
                "none"
              ],
              [
                "Topology",
                "encoder–decoder",
                "decoder-only"
              ]
            ]
          }
        },
        {
          "p": "Every row is a separate decision with its own literature, and the rest of the lecture walks them axis by axis. Note what did <em>not</em> change: scaled dot-product attention, residual connections, and the attention-then-FFN block. The skeleton is untouched since 2017."
        },
        {
          "callout": "The deltas concentrate in <strong>position embeddings, activations, and tokenization</strong>; the skeleton (attention + residual + FFN) is fixed. When you read a new model card, scan those three columns first — that's where the real differences hide.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "normalization",
      "title": "Normalization: where it goes, and what kind",
      "blocks": [
        {
          "p": "Two orthogonal choices: <em>where</em> the norm sits relative to the residual, and <em>which</em> norm. Post-norm (original) puts the norm <em>on</em> the residual path, \\(x_{l+1} = \\mathrm{Norm}(x_l + \\mathrm{Sublayer}(x_l))\\); pre-norm moves it <em>inside</em> the block so the residual highway stays a clean identity:"
        },
        {
          "math": "x_{l+1} \\;=\\; x_l \\,+\\, \\mathrm{Sublayer}\\!\\big(\\mathrm{Norm}(x_l)\\big) \\qquad \\text{(pre-norm: unnormalized residual path)}"
        },
        {
          "callout": "Pre-norm is the <em>one</em> near-universal consensus in the architecture (BERT and a lone OPT-350M are the post-norm holdouts). The unnormalized residual lets gradients flow undistorted, so training tolerates larger learning rates and depends less on warmup. Post-norm suffers gradient attenuation and spikes that can make deep models diverge (Xiong 2020). A recent twist is 'double norm' — a second norm <em>outside</em> the residual stream (Grok, Gemma 2; OLMo 2 uses only non-residual post-norm).",
          "kind": "insight"
        },
        {
          "h": "RMSNorm vs. LayerNorm"
        },
        {
          "p": "LayerNorm normalizes both mean and variance across \\(d_{model}\\) and adds a learned gain <em>and</em> bias. RMSNorm (Zhang &amp; Sennrich 2019) drops mean-centering and the bias entirely — just divide by the root-mean-square and rescale:"
        },
        {
          "math": "\\mathrm{LayerNorm}(x) = \\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}}\\odot\\gamma + \\beta, \\qquad \\mu = \\tfrac1d\\textstyle\\sum_i x_i,\\;\\; \\sigma^2 = \\tfrac1d\\textstyle\\sum_i (x_i-\\mu)^2"
        },
        {
          "math": "\\mathrm{RMSNorm}(x) = \\frac{x}{\\sqrt{\\tfrac1d\\sum_i x_i^2 + \\epsilon}}\\odot\\gamma \\qquad \\text{(no mean subtraction, no bias)}"
        },
        {
          "p": "RMSNorm is used by LLaMA, Chinchilla, T5; LayerNorm by GPT-1/2/3, OPT, GPT-J, BLOOM. The modern justification: <em>faster, and just as good</em> — fewer ops (no mean) and fewer params (no bias). The same logic kills bias terms broadly: most modern linear layers have none, for memory and optimization-stability reasons, with little measured cost in quality."
        },
        {
          "callout": "Normalization is a rounding error in FLOPs (matmuls dominate) — so why does it move wall-clock? Because <strong>FLOPs ≠ runtime</strong>. Norms are memory-bandwidth-bound (low arithmetic intensity); cutting the mean and bias reduces data movement and kernel work, which shows up in runtime (Ivanov et al. 2020: in a BERT-large training profile, statistical normalization ops — LayerNorm and softmax combined — are 0.17% of FLOPs but 25.5% of runtime). Narang et al. 2021 also report a small quality gain.",
          "kind": "insight"
        },
        {
          "callout": "Post-norm does not produce worse models when it trains. In the machine-translation experiments of Liu et al. 2020 it beat pre-norm in 7 of the 8 settings where it converged, but it diverged in the other 7 of 15. It needs careful warmup and LR tuning, and the divergence risk grows with depth, so it is a poor bet for one large run.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "activations",
      "title": "Activations and the GLU family",
      "blocks": [
        {
          "p": "The FFN is two matmuls with a nonlinearity between; the zoo — ReLU, GeLU, Swish, GLU, ReGLU, GeGLU, SwiGLU — varies only that middle piece and whether it is <em>gated</em>. The original FFN is \\(\\mathrm{FF}(x)=\\max(0,xW_1)W_2\\); GeLU (GPT-1/2/3, GPT-J, BLOOM) swaps the hard gate for a smooth, probabilistic one, \\(\\mathrm{GELU}(x)=x\\,\\Phi(x)\\) with \\(\\Phi\\) the standard-Gaussian CDF."
        },
        {
          "h": "Gated linear units (*GLU)"
        },
        {
          "p": "A GLU augments the first projection with a second linear term that <em>gates</em> it elementwise: \\(\\max(0,xW_1)\\) becomes \\(\\max(0,xW_1)\\otimes(xV)\\), adding a weight matrix \\(V\\) (this is ReGLU). Swap the activation on the gated branch to get the family — <strong>GeGLU</strong> (GeLU gate; T5 v1.1, Gemma 2/3) and <strong>SwiGLU</strong> (SiLU / Swish-1 gate, \\(\\mathrm{Swish}(z)=\\mathrm{SiLU}(z)=z\\,\\sigma(z)\\); LLaMA, PaLM, Mistral, OLMo, most models post-2023):"
        },
        {
          "math": "\\mathrm{FF}_{\\mathrm{SwiGLU}}(x) = \\big(\\mathrm{Swish}(xW_1)\\otimes xV\\big)\\,W_2, \\qquad \\mathrm{Swish}(z) = z\\,\\sigma(z)"
        },
        {
          "chart": "activations"
        },
        {
          "code": "def swiglu_ffn(x, W1, V, W2):           # W1, V: d_model -> d_ff ;  W2: d_ff -> d_model\n    g = silu(x @ W1)                   # silu(z) = z * sigmoid(z)  (Swish)\n    return (g * (x @ V)) @ W2           # elementwise gate, then project back down",
          "lang": "python"
        },
        {
          "p": "A GLU FFN has <em>three</em> weight matrices (\\(W_1, V, W_2\\)) instead of two. To hold parameter count fixed against the standard \\(d_{ff}=4d_{model}\\), scale the hidden width down by \\(2/3\\):"
        },
        {
          "math": "d_{ff} \\;=\\; \\tfrac{2}{3}\\cdot 4\\,d_{model} \\;=\\; \\tfrac{8}{3}\\,d_{model} \\;\\approx\\; 2.67\\,d_{model}"
        },
        {
          "callout": "This is why the original LLaMA's FFN ratio is ~2.67, not 4 (LLaMA-2 70B uses 3.5) — it's a parameter-matching convention, not a different design. Shazeer's own verdict on <em>why</em> SwiGLU helps: 'we offer no explanation… divine benevolence.' The gains are small but consistent (Shazeer 2020, corroborated by Narang et al. 2021).",
          "kind": "insight"
        },
        {
          "callout": "GLU is helpful, not necessary: GPT-3 (plain GeLU) is fine, and outliers like Nemotron-340B (squared ReLU) and Falcon 2 11B (ungated GeLU) work too. The case for SwiGLU is 'consistent, nearly free gain', not 'required'.",
          "kind": "note"
        }
      ]
    },
    {
      "id": "positions",
      "title": "Positional information: from sinusoids to RoPE",
      "blocks": [
        {
          "p": "Without a mask, self-attention ignores order: permute the input tokens and the outputs are permuted the same way (it is permutation-equivariant). So position must be injected. Four generations: sinusoidal absolute → learned absolute → relative bias → rotary (RoPE), with ALiBi and NoPE as notable alternatives."
        },
        {
          "table": {
            "head": [
              "Scheme",
              "Mechanism",
              "Notable models"
            ],
            "rows": [
              [
                "Sinusoidal absolute",
                "add fixed sines/cosines PE_i to the input",
                "Original Transformer"
              ],
              [
                "Learned absolute",
                "add a learned vector u_i to the input",
                "GPT-1/2/3, OPT"
              ],
              [
                "Relative",
                "add a relative-offset term to the attention logits",
                "T5, Gopher, Chinchilla"
              ],
              [
                "RoPE (rotary)",
                "rotate Q/K by an angle ∝ position, every layer",
                "GPT-J, PaLM, LLaMA, most 2024+"
              ]
            ]
          }
        },
        {
          "h": "RoPE: rotary position embeddings"
        },
        {
          "p": "The design goal (Su et al. 2021): an embedding \\(f(x,i)\\) whose attention inner product depends only on the <em>relative</em> offset, \\(\\langle f(x,i), f(y,j)\\rangle = g(x,\\,y,\\,i-j)\\). Absolute schemes fail this — they leave non-relative cross-terms in the inner product. The trick: inner products are invariant under rotation, so encode position \\(i\\) by <em>rotating</em> the query/key vector by an angle proportional to \\(i\\). Pair up coordinates and rotate each 2-D pair by \\(i\\theta_k\\) with \\(\\theta_k=\\mathrm{base}^{-2k/d}\\) (base \\(=10^4\\)):"
        },
        {
          "math": "R_{i,k} = \\begin{pmatrix}\\cos i\\theta_k & -\\sin i\\theta_k \\\\ \\sin i\\theta_k & \\cos i\\theta_k\\end{pmatrix}, \\qquad (R_i q)^{\\top}(R_j k) = q^{\\top} R_{j-i}\\, k"
        },
        {
          "p": "The dot product depends only on \\(j-i\\) — exactly the relative property. RoPE is multiplicative (no additive cross-terms) and is reapplied at <em>every</em> attention layer to enforce position invariance."
        },
        {
          "code": "# q, k: (B, H, T, d_head);  cos, sin: (T, d_head/2) from theta_k = base ** (-2k/d)\ndef apply_rope(x, cos, sin):\n    x1, x2 = x[..., 0::2], x[..., 1::2]            # pair up coordinates\n    rot = stack([x1 * cos - x2 * sin,\n                 x1 * sin + x2 * cos], dim=-1)      # rotate each 2-D pair\n    return rot.flatten(-2)                          # re-interleave the pairs",
          "lang": "python"
        },
        {
          "callout": "RoPE is now the default (GPT-J/PaLM/LLaMA onward). Low frequencies (small \\(\\theta_k\\)) carry long-range position, high frequencies carry local order. The main long-context knob is the set of frequencies: NTK-aware scaling raises the rotary <strong>base</strong>, position interpolation compresses all positions equally, and YaRN slows the low-frequency pairs while leaving the high-frequency pairs alone.",
          "kind": "insight"
        },
        {
          "callout": "RoPE does <em>not</em> extrapolate for free — quality degrades past the trained length because the low-frequency pairs reach angles they never saw in training. (High-frequency pairs have already gone through full circles.) For longer contexts, raise the base or interpolate positions, usually with some fine-tuning.",
          "kind": "pitfall"
        },
        {
          "chart": "ropefix"
        },
        {
          "p": "<strong>ALiBi</strong> (Press et al. 2022) drops embeddings entirely and adds a head-specific linear penalty \\(-m\\,(i-j)\\) to the attention logits — closer tokens score higher. It was built for <em>length extrapolation</em>: train short, test long. <strong>NoPE</strong> (no positional encoding) leans on the causal mask alone to recover order and is surprisingly competitive — recent models interleave it (long-range info via NoPE) with RoPE + sliding-window for short-range (e.g. Cohere Command A)."
        }
      ]
    },
    {
      "id": "attention",
      "title": "Attention variants and the KV-cache problem",
      "blocks": [
        {
          "p": "Multi-head attention (MHA) is largely unchanged since 2017. What changed is driven by <em>inference</em>, not quality: the KV cache. Training and prefill process all positions in parallel — attention is matmul-heavy with high arithmetic intensity, so the GPU stays busy. Autoregressive <em>decoding</em> cannot parallelize over the sequence: you emit one token at a time and must read the entire cached K, V at every step."
        },
        {
          "math": "\\text{KV cache bytes} \\;=\\; 2 \\cdot b \\cdot n_{\\mathrm{layers}} \\cdot n_{kv} \\cdot d_{head} \\cdot T \\cdot (\\text{bytes/elt})"
        },
        {
          "p": "That read is pure data movement: low arithmetic intensity, memory-bandwidth-bound. For incremental MHA decoding over length \\(n\\), width \\(d\\), and batch \\(b\\), arithmetic intensity scales as \\(\\Theta\\big((\\tfrac{n}{d} + \\tfrac{1}{b})^{-1}\\big)\\) — maximized by large batches and short sequences. With MQA (1 KV head across \\(h\\) query heads), it improves to \\(\\Theta\\big((\\tfrac{1}{d} + \\tfrac{n}{dh} + \\tfrac{1}{b})^{-1}\\big)\\), shrinking the \\(n/d\\) cache term by \\(h\\times\\). The KV cache — not FLOPs — caps servable batch size and context length, and the direct lever is \\(n_{kv}\\)."
        },
        {
          "h": "MHA → MQA → GQA"
        },
        {
          "p": "<strong>MQA</strong> (Shazeer 2019): keep all \\(H\\) query heads but share a <em>single</em> K and V head — shrinks the cache by \\(H\\times\\), with a small perplexity hit. <strong>GQA</strong> (Ainslie 2023): interpolate — split \\(H\\) query heads into \\(G\\) groups, each sharing one KV head. \\(G=H\\) is MHA, \\(G=1\\) is MQA; a clean knob trading expressiveness for cache size, with <em>negligible</em> quality loss at e.g. \\(G=8\\) (LLaMA-2 70B)."
        },
        {
          "table": {
            "head": [
              "Variant",
              "Query heads",
              "KV heads",
              "KV cache",
              "Quality"
            ],
            "rows": [
              [
                "MHA",
                "H",
                "H",
                "1× (largest)",
                "baseline"
              ],
              [
                "GQA",
                "H",
                "G (e.g. 8)",
                "H/G smaller",
                "≈ MHA"
              ],
              [
                "MQA",
                "H",
                "1",
                "H× smaller",
                "small PPL hit"
              ]
            ]
          }
        },
        {
          "code": "# H query heads share n_kv KV heads; each KV head serves g = H // n_kv queries\ndef repeat_kv(k, g):                     # k: (B, n_kv, T, d_head)\n    return k.repeat_interleave(g, dim=1)  # -> (B, H, T, d_head), then attend as MHA",
          "lang": "python"
        },
        {
          "callout": "GQA wins because the decode bottleneck is memory bandwidth, not arithmetic. Cutting KV heads 8× (e.g., LLaMA-2 70B at \\(T=4096\\), bf16: 1.34 GB vs. 10.7 GB for MHA) barely moves loss while multiplying servable batch/context — pure inference economics. This is why LLaMA-2 70B, LLaMA 3, Mistral 7B and Qwen2 use GQA. DeepSeek-V2/V3 attack the same bottleneck with MLA, which caches a compressed latent instead.",
          "kind": "insight"
        },
        {
          "p": "<strong>QK-norm</strong>: RMS/LayerNorm the queries and keys <em>before</em> the softmax to stop attention logits from blowing up — a stability trick from vision/multimodal (Dehghani 2023, Chameleon), now in DCLM, OLMo 2, Gemma 3. Separately, <strong>sparse / sliding-window</strong> attention (GPT-3's sparse blocks; Mistral's sliding window) caps the quadratic cost; modern models interleave full and local layers (e.g. every 4th layer full in Command A; also LLaMA 4, Gemma)."
        },
        {
          "callout": "Softmaxes are the usual suspects in training blow-ups (exponentials, near-zero denominators). <strong>QK-norm</strong> stabilizes the <em>attention</em> softmax; <strong>z-loss</strong> (PaLM: add \\(c\\cdot\\log^2 Z\\), \\(c\\approx 10^{-4}\\)) stabilizes the <em>output</em> softmax by anchoring \\(\\log Z \\approx 0\\) so shift-invariant logits cannot drift; and <strong>logit soft-capping</strong> (Gemma 2: \\(c\\cdot\\tanh(\\cdot/c)\\)) hard-bounds logit magnitude.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "hparams",
      "title": "Hyperparameters that (don't) matter",
      "blocks": [
        {
          "p": "The striking empirical fact: most LMs cluster at the <em>same</em> hyperparameters, and the loss surface around them is a broad basin. The binding constraints are systems, not accuracy."
        },
        {
          "h": "FFN ratio and head dimension"
        },
        {
          "p": "<strong>FFN ratio:</strong> \\(d_{ff}=4\\,d_{model}\\) (ungated) or \\(\\approx\\tfrac{8}{3}d_{model}\\) (GLU) is nearly universal; Kaplan 2020 finds a broad near-optimal basin from ~1–10×. The bold exception is T5-11B at \\(d_{ff}=65536,\\,d_{model}=1024\\) — a 64× multiplier — but T5 v1.1 reverted to ~2.5× GeGLU, implying 64× was suboptimal. <strong>Head dim:</strong> by convention \\(n_{heads}\\times d_{head}\\approx d_{model}\\) (ratio ~1), with \\(d_{head}\\approx128\\) typical (GPT-3, LLaMA-2). It need not hold, and Bhojanapalli 2020 warned of low-rank bottlenecks, but they don't bite in practice."
        },
        {
          "h": "Aspect ratio, vocab, tying, regularization"
        },
        {
          "p": "<strong>Aspect ratio</strong> \\(d_{model}/n_{layers}\\) sits in a wide 100–200 band (GPT-3/OPT/Mistral/Qwen ~128; LLaMA ~102; BLOOM ~205). Loss is flat across it; the real constraint is systems — very deep models are harder to parallelize and have higher latency (Tay 2021)."
        },
        {
          "table": {
            "head": [
              "Hyperparameter",
              "Typical value",
              "What actually drives it"
            ],
            "rows": [
              [
                "d_ff / d_model",
                "4 (ungated), 8/3 (GLU)",
                "parameter budget; flat 1–10× basin"
              ],
              [
                "d_head",
                "≈128, with n_h·d_head ≈ d_model",
                "convention; weak validation"
              ],
              [
                "d_model / n_layers",
                "100–200",
                "parallelism + latency (systems)"
              ],
              [
                "Vocab size",
                "30–50k mono, 100–250k multi",
                "language coverage"
              ]
            ]
          }
        },
        {
          "p": "<strong>Vocab:</strong> monolingual models need only 30–50k (LLaMA 32k, GPT-2/3 50k); multilingual/production systems run 100–250k (PaLM 256k, Qwen 152k, GPT-4 ~100k). <strong>Weight tying</strong> — sharing the input embedding with the output projection (Press &amp; Wolf 2017) — saves \\(|V|\\times d_{model}\\) params; it matters most for small models / large vocab, and many large models <em>untie</em> because the saving is marginal, and Narang et al. 2021 measured a small gain from untying. It is not universal: Gemma 2 ties at every size, including 27B."
        },
        {
          "p": "<strong>Regularization &amp; AdamW:</strong> modern pretraining mostly drops dropout (trillions of tokens, single epoch → little memorization risk) but keeps decoupled weight decay (typically \\(\\lambda = 0.1\\), with standard LLM AdamW \\(\\beta_1 = 0.9, \\beta_2 = 0.95, \\epsilon = 10^{-8}\\)). Andriushchenko et al. 2023 show weight decay here isn't preventing overfitting — it shapes optimization dynamics and interacts with the cosine LR schedule."
        },
        {
          "callout": "Treat these as near-flat basins, not sharp optima. Models converge on the defaults because the defaults are <em>fine</em> and the binding constraints (parallelism, latency, KV cache, language coverage) live elsewhere. Spend your tuning budget on data and scale, not on the FFN ratio.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "consensus",
      "title": "The 2025 consensus decoder",
      "blocks": [
        {
          "p": "Stack the winners and you get the modern default — a decoder-only Transformer that is <strong>pre-norm + RMSNorm + SwiGLU + RoPE + GQA</strong>, few or no biases, sometimes with QK-norm / z-loss for stability. LLaMA is the template; Qwen, Mistral, OLMo and DeepSeek (with MLA in place of GQA) are variations on it."
        },
        {
          "table": {
            "head": [
              "Axis",
              "Old default",
              "2025 consensus",
              "Why it won"
            ],
            "rows": [
              [
                "Norm placement",
                "post-norm",
                "pre-norm",
                "clean residual → stable grads, larger LR, less need for warmup"
              ],
              [
                "Norm type",
                "LayerNorm",
                "RMSNorm",
                "equal quality, fewer params/ops, less memory movement"
              ],
              [
                "Activation",
                "ReLU",
                "SwiGLU",
                "small consistent gain, ~free at d_ff = (8/3)·d_model"
              ],
              [
                "Positional",
                "sinusoidal / learned absolute",
                "RoPE",
                "depends only on relative offset; context extendable by rescaling"
              ],
              [
                "Attention",
                "MHA",
                "GQA",
                "shrinks KV cache → cheaper serving, ≈ no quality loss"
              ],
              [
                "Biases",
                "present",
                "none",
                "memory + optimization stability, little quality cost"
              ]
            ]
          }
        },
        {
          "p": "Read the table as a hierarchy of confidence. Pre-norm is a genuine consensus with mechanistic backing. GQA is a hard inference win. RMSNorm and no-bias are cheap, safe efficiency. SwiGLU and the exact FFN ratio are small, partly cargo-culted gains."
        },
        {
          "callout": "Tatsu's meta-point: learn from others' experience, but know <em>which</em> choices are load-bearing. Pre-norm and GQA you should copy with confidence; the precise \\(d_{ff}\\) ratio or aspect ratio you can treat as a wide basin set by systems constraints. Convergence across teams is strong evidence — but some of it is imitation, not independent validation.",
          "kind": "key"
        },
        {
          "p": "What's still genuinely contested — and where the next deltas will come from — is where models already differ: <strong>position handling</strong> (long-context: RoPE scaling, NoPE interleaving, sliding windows), <strong>activations / sparsity</strong> (MoE, squared-ReLU outliers), and <strong>tokenization</strong>."
        }
      ]
    }
  ],
  "takeaways": [
    "<strong>Pre-norm</strong> is the lone near-universal architectural consensus: keeping an unnormalized residual path stabilizes gradients, enables larger LRs, and reduces warmup sensitivity.",
    "<strong>RMSNorm</strong> and dropping biases cut memory-bandwidth traffic with no quality loss (FLOPs ≠ runtime: in Ivanov et al. 2020's BERT profile, normalization ops are 0.17% of FLOPs but 25.5% of runtime).",
    "<strong>SwiGLU</strong> delivers small, consistent parameter-matched gains at \\(d_{ff} = \\tfrac{8}{3}d_{model}\\) (three matrices instead of two).",
    "<strong>RoPE</strong> rotates \\(Q, K\\) in 2-D pairs at every layer so \\((R_i q)^\\top(R_j k) = q^\\top R_{j-i} k\\) depends only on relative offset; long-context extension requires raising the base or interpolating frequencies (NTK / YaRN).",
    "<strong>GQA</strong> cuts decode KV-cache size and HBM traffic by \\(H/G\\times\\) (e.g., 8× in LLaMA-2 70B) with negligible quality loss — solving a memory-bandwidth bottleneck, not an accuracy one.",
    "<strong>Softmax stability</strong>: QK-norm bounds attention logits; z-loss (\\(c\\log^2 Z\\)) anchors output logits; soft-capping bounds logits via \\(c\\tanh(\\cdot/c)\\).",
    "<strong>Hyperparameter basins</strong>: FFN ratio (1–10×), head dim (\\(n_h d_h \\approx d_{model}\\)), and aspect ratio (100–200) are broad near-flat basins chosen by systems constraints; modern pretraining drops dropout and keeps AdamW weight decay (\\(\\lambda = 0.1\\)) for optimization dynamics."
  ],
  "references": [
    {
      "label": "CS336 Lecture 3 slides, Spring 2025 (Tatsu Hashimoto)",
      "url": "https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%203%20-%20architecture.pdf"
    },
    {
      "label": "Vaswani et al. 2017 — Attention Is All You Need",
      "url": "https://arxiv.org/abs/1706.03762"
    },
    {
      "label": "Xiong et al. 2020 — On Layer Normalization in the Transformer",
      "url": "https://arxiv.org/abs/2002.04745"
    },
    {
      "label": "Zhang & Sennrich 2019 — Root Mean Square Layer Normalization",
      "url": "https://arxiv.org/abs/1910.07467"
    },
    {
      "label": "Shazeer 2020 — GLU Variants Improve Transformer",
      "url": "https://arxiv.org/abs/2002.05202"
    },
    {
      "label": "Su et al. 2021 — RoFormer (RoPE)",
      "url": "https://arxiv.org/abs/2104.09864"
    },
    {
      "label": "Press et al. 2022 — ALiBi (Train Short, Test Long)",
      "url": "https://arxiv.org/abs/2108.12409"
    },
    {
      "label": "Ainslie et al. 2023 — GQA",
      "url": "https://arxiv.org/abs/2305.13245"
    },
    {
      "label": "Narang et al. 2021 — Do Transformer Modifications Transfer Across Implementations and Applications?",
      "url": "https://arxiv.org/abs/2102.11972"
    },
    {
      "label": "Liu et al. 2020 — Understanding the Difficulty of Training Transformers",
      "url": "https://arxiv.org/abs/2004.08249"
    },
    {
      "label": "Ivanov et al. 2020 — Data Movement Is All You Need",
      "url": "https://arxiv.org/abs/2007.00072"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Architecture",
      "q": "Which departure from the 2017 Transformer does the lecture single out as the one almost every model agrees on?",
      "options": [
        "Rotary positions",
        "Pre-norm placement",
        "Gated activations",
        "Grouped KV heads"
      ],
      "answer": 1,
      "explain": "The lecture calls pre-norm the one thing everyone agrees on, with OPT-350M as a stray exception. Position embeddings, activations and KV-head counts still vary between models."
    },
    {
      "id": 2,
      "section": "Normalization",
      "q": "What makes very deep post-norm Transformers harder to train than pre-norm ones?",
      "options": [
        "Each sublayer reads raw activations, so its inputs can overflow",
        "Each norm averages over the batch, so small batches add noise",
        "Each residual sum goes through a norm, which distorts gradients",
        "Each residual branch is dropped, so early layers never get updates"
      ],
      "answer": 2,
      "explain": "Post-norm computes Norm(x + F(x)), so no identity path runs from top to bottom, and gradients shrink or spike with depth. Pre-norm computes x + F(Norm(x)), which leaves the residual path untouched and tolerates larger learning rates."
    },
    {
      "id": 3,
      "section": "Normalization",
      "q": "Take x = (3, 3, 3, 3), gain 1, bias 0 and negligible ε. What do the two norms return for each entry?",
      "options": [
        "LayerNorm 0, RMSNorm 1",
        "LayerNorm 1, RMSNorm 0",
        "LayerNorm 0, RMSNorm 0.5",
        "LayerNorm 1, RMSNorm 0.5"
      ],
      "answer": 0,
      "explain": "LayerNorm subtracts the mean, so a constant vector becomes 0. RMSNorm only divides by the root-mean-square, 3/3 = 1. Getting 0.5 means dividing by the L2 norm (6) and forgetting the mean over d."
    },
    {
      "id": 4,
      "section": "Normalization",
      "q": "A training profile shows normalization at 0.2% of the FLOPs but 25% of the runtime. What explains the gap?",
      "options": [
        "It moves a lot of data for each FLOP, so memory traffic is the limit",
        "It handles tokens one after another, so it cannot use the GPU",
        "It takes square roots, so each element costs hundreds of FLOPs",
        "It needs means from other GPUs, so it waits on the network"
      ],
      "answer": 0,
      "explain": "Norms do a few operations on every value they load, so they are limited by memory bandwidth, not arithmetic. This is why RMSNorm, with no mean and no bias, can save time while hardly changing the FLOP count. Costly square roots would show up in the FLOP share."
    },
    {
      "id": 5,
      "section": "Activations",
      "q": "A model has d_model = 4096. Which SwiGLU hidden width gives about the same parameter count as a ReLU FFN with d_ff = 4·d_model?",
      "options": [
        "8,192",
        "10,923",
        "12,288",
        "16,384"
      ],
      "answer": 1,
      "explain": "A GLU has three matrices instead of two, so 3·d_ff = 2·(4·4096), giving d_ff = (8/3)·4096 ≈ 10,923. Keeping 16,384 would add 50% more FFN parameters."
    },
    {
      "id": 6,
      "section": "Activations",
      "q": "Which statement about SwiGLU matches the evidence presented in the lecture?",
      "options": [
        "Small, steady gains that disappear once parameters are matched",
        "Large gains at equal size, as the theory of gating had predicted",
        "Large gains that leave ungated models unable to compete",
        "Small, steady gains at equal size, with no clear explanation"
      ],
      "answer": 3,
      "explain": "Shazeer 2020 and Narang et al. 2021 find modest gains in parameter-matched tests, and Shazeer credits “divine benevolence”, not theory. GPT-3 and Nemotron-340B show that a strong model does not need a GLU."
    },
    {
      "id": 7,
      "section": "Positions",
      "q": "With RoPE, a query at position 5 and a key at position 3 give some attention score. At which positions would the same two vectors give exactly that score?",
      "options": [
        "Query at 6, key at 2",
        "Query at 3, key at 5",
        "Query at 105, key at 103",
        "Query at 10, key at 6"
      ],
      "answer": 2,
      "explain": "The score depends only on the signed offset between query and key, here 2. Swapping the positions flips the sign of the offset, and doubling both positions doubles it."
    },
    {
      "id": 8,
      "section": "Positions",
      "q": "Where does RoPE act in the network?",
      "options": [
        "On the queries and keys in every attention layer",
        "On the queries, keys and values in every attention layer",
        "On the token embeddings before the first attention layer",
        "On the attention logits, as a bias in every layer"
      ],
      "answer": 0,
      "explain": "Each layer rotates its queries and keys by angles proportional to position. Values are not rotated: position only needs to affect the query–key inner product. Adding a bias to the logits is what T5 and ALiBi do."
    },
    {
      "id": 9,
      "section": "Positions",
      "q": "Which problem was ALiBi's distance penalty −m·(i−j) designed to solve?",
      "options": [
        "Serving long prompts without the KV cache growing",
        "Avoiding quadratic attention cost on long inputs",
        "Making distant tokens count more in long documents",
        "Handling inputs longer than any seen in training"
      ],
      "answer": 3,
      "explain": "The paper's title is “Train Short, Test Long”. The penalty favors nearby tokens at any length. It does not shrink the cache, and every pair of positions is still scored."
    },
    {
      "id": 10,
      "section": "Attention",
      "q": "Which workload lets a GPU use the largest share of its FLOP/s while decoding with a KV cache?",
      "options": [
        "Small batches of short sequences",
        "Small batches of long sequences",
        "Large batches of short sequences",
        "Large batches of long sequences"
      ],
      "answer": 2,
      "explain": "A large batch spreads the cost of reading the weights over more tokens, and short sequences leave less cache to read per token. For multi-head attention, FLOPs per byte scale like (n/d + 1/b)⁻¹ with length n, width d and batch b."
    },
    {
      "id": 11,
      "section": "Attention",
      "q": "A model with 64 query heads has a 32 GB KV cache under standard multi-head attention. How big is the cache with GQA and 8 KV heads, all else equal?",
      "options": [
        "0.5 GB",
        "4 GB",
        "8 GB",
        "32 GB"
      ],
      "answer": 1,
      "explain": "The cache is proportional to the number of KV heads: 32 × 8/64 = 4 GB. 0.5 GB is MQA, with a single KV head. The number of query heads does not affect the cache."
    },
    {
      "id": 12,
      "section": "Attention",
      "q": "A run becomes unstable because the logits of the attention softmax grow very large. Which change targets that directly?",
      "options": [
        "Penalize log² Z of the output softmax",
        "Share key and value heads among queries",
        "Normalize the values before they are averaged",
        "Normalize queries and keys before their product"
      ],
      "answer": 3,
      "explain": "QK-norm bounds the size of the query–key products before the softmax sees them. The z-loss, log² Z, treats a similar problem in the output softmax, which is a different layer."
    },
    {
      "id": 13,
      "section": "Hyperparameters",
      "q": "T5-11B used d_ff = 64·d_model, while its successor T5 v1.1 went back to about 2.5×. What is the most reasonable conclusion?",
      "options": [
        "The ratio is a hard limit, since models beyond 4× do not train",
        "The ratio is flexible, but 64× was probably not the best choice",
        "The ratio is irrelevant, so 64× and 2.5× should do equally well",
        "The ratio should rise with size, and 64× suits an 11B model"
      ],
      "answer": 1,
      "explain": "T5-11B works, so the usual ratios are not a law, and Kaplan et al. 2020 find a flat region from about 1× to 10×. But 64× lies far outside it, and the same line of models dropped it."
    },
    {
      "id": 14,
      "section": "Hyperparameters",
      "q": "Within the usual range of d_model / n_layers, what does the lecture give as the main reason to prefer a wider, shallower model?",
      "options": [
        "Lower loss, since width helps accuracy more than depth",
        "Fewer FLOPs, since wide layers cost less per parameter",
        "Lower latency, since fewer layers run in sequence",
        "More stability, since wide layers train without any norms"
      ],
      "answer": 2,
      "explain": "Loss is nearly flat across the range, so systems constraints decide: layers run one after another, and deep models are harder to parallelize. Matmul cost per parameter is the same for wide and narrow layers."
    },
    {
      "id": 15,
      "section": "Hyperparameters",
      "q": "A model has |V| = 32,000 and d_model = 4096. How many parameters does weight tying save?",
      "options": [
        "16.8 million",
        "65.5 million",
        "131 million",
        "262 million"
      ],
      "answer": 2,
      "explain": "Tying reuses the input embedding as the output projection, which saves one |V| × d_model matrix: 32,000 × 4096 ≈ 131 million. 262 million counts both matrices, but one of them remains."
    },
    {
      "id": 16,
      "section": "Consensus",
      "q": "A decoder uses pre-norm, LayerNorm, a GeLU FFN, RoPE and GQA. Which two swaps bring it to the lecture's 2025 consensus design?",
      "options": [
        "RMSNorm and SwiGLU",
        "RMSNorm and ALiBi",
        "Post-norm and SwiGLU",
        "ALiBi and full MHA"
      ],
      "answer": 0,
      "explain": "The consensus stack is pre-norm, RMSNorm, SwiGLU, RoPE and GQA, usually without biases. Pre-norm, RoPE and GQA are already in place, so only the norm type and the activation change."
    }
  ]
});
