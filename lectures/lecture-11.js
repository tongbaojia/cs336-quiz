/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 11,
  "estMinutes": 23,
  "topics": [
    "WSD",
    "Step Law",
    "Muon",
    "μP",
    "data-constrained",
    "over-training"
  ],
  "overview": "Chinchilla pins down the theoretical \\((N, D)\\) frontier, but real pretraining still has to set architectures, learning rates, batch sizes, and optimizers without paying \\(O(n^2)\\) sweep compute. Lecture 11 covers the operational layer — <strong>WSD</strong> schedules, empirical hyperparameter laws (DeepSeek, <strong>Step Law</strong>), optimizer scaling and <strong>Muon</strong>, and <strong>μP</strong> width transfer — plus two Lecture 9 corrections: data-constrained repetition decay (~16&times; unique-token ceiling) and <strong>inference-aware over-training</strong>.",
  "sections": [
    {
      "id": "practice",
      "title": "Scaling in the wild: public recipes",
      "blocks": [
        {
          "p": "Chinchilla (2022) gave a recipe for splitting compute between parameters \\(N\\) and tokens \\(D\\), yet real pretraining runs face three practical problems before that formula can even be applied:"
        },
        {
          "list": [
            "Architecture hyperparameters — width, depth, aspect ratio, and MoE sparsity at the target size.",
            "Optimizer hyperparameters — learning rate, batch size, and weight decay, which drift with scale.",
            "Compute to fit the sweep — a naive Chinchilla fit needs a separate from-scratch cosine run for every token budget, turning a cost of \\(n\\) into \\(n^2\\)."
          ],
          "ordered": true
        },
        {
          "p": "Public scaling recipes split into two philosophies. Either enforce scale invariance with <strong>μP</strong> (Cerebras-GPT, MiniCPM) or accept drift and fit power laws directly from small grids (DeepSeek, Qwen, StepFun). Newer reports treat basic Chinchilla fitting as settled machinery and aim their scaling studies at whichever architectural decision is new:"
        },
        {
          "table": {
            "head": [
              "Model / lab",
              "HP strategy",
              "Sweep & scaling focus"
            ],
            "rows": [
              [
                "Cerebras-GPT (2023)",
                "μP on 111M–2.7B models",
                "Chinchilla 20:1; lower fit variance than SP"
              ],
              [
                "MiniCPM (2024)",
                "μP (<code>lr=0.01</code>); fit batch vs. loss",
                "WSD (~10% decay) → Method 1 &amp; 3 joint fit (~96–192:1)"
              ],
              [
                "DeepSeek LLM (2024)",
                "No μP; fit \\(\\eta^*(C), B^*(C)\\) directly",
                "Multi-step WSD (80/10/10) + IsoFLOP (Method 2)"
              ],
              [
                "Llama 3 (2024)",
                "Sparse public HP details",
                "IsoFLOP (39:1) + compute → NLL → sigmoid accuracy"
              ],
              [
                "Hunyuan-Large (2024)",
                "Sparse public HP details",
                "MoE IsoFLOP on active params (96:1)"
              ],
              [
                "Qwen 2.5 / 3 (2024–25)",
                "Fit \\(\\eta^*, B^*\\) across dense &amp; MoE",
                "Predicts HPs across 44M–14B dense, 44M–1B active MoE"
              ],
              [
                "MiniMax-01 (2025)",
                "Architecture comparison (70M–7B)",
                "Method 1 envelope: Softmax vs. Lightning vs. Hybrid"
              ],
              [
                "Kimi K2 (2025)",
                "MuonClip optimizer at 1T MoE",
                "MoE sparsity scaling law: \\(s = E/k = 48\\) (8/384 active)"
              ]
            ]
          }
        },
        {
          "p": "<strong>What recent reports actually scale:</strong> Kimi K2 varies MoE sparsity \\(s = E/k\\) at fixed active parameters (constant FLOPs). At validation loss 1.5, sparsity 48 cuts FLOPs by 1.69&times;, 1.39&times;, and 1.15&times; relative to sparsities 8, 16, and 32; they stop at 48 (8 routed experts out of 384, plus 1 shared) to balance FLOPs against infrastructure complexity. Llama 3 links compute to benchmark accuracy in two steps — a power law from FLOPs to normalized negative log-likelihood, then a sigmoid from NLL to accuracy — because pretraining loss is smooth while accuracy is discrete. MiniMax-01 checks that hybrid linear-softmax attention tracks full softmax's scaling slope from 70M to 7B before committing to the large run."
        },
        {
          "callout": "There is no consensus on μP. MiniCPM uses μP to hold one base LR (0.01) across a ~5&times; jump from its scaling ladder to the final 1–2.5B models; DeepSeek skips μP and extrapolates empirical power laws from small grids to 7B and 67B. Both approaches produced accurate predictions at target scale.",
          "kind": "note"
        }
      ]
    },
    {
      "id": "wsd",
      "title": "WSD schedules: cheap Chinchilla sweeps",
      "blocks": [
        {
          "p": "Chinchilla has a hidden cost: to fit a scaling law honestly you must train each grid point <em>from scratch</em>. You cannot read intermediate checkpoints off one long cosine run, because a cosine schedule ties its entire curve to a planned horizon \\(T\\) — at step \\(T/2\\) the learning rate is still at half its peak, so the loss overstates what a model scheduled to finish at \\(T/2\\) would reach. In the slides' shorthand, retraining every prefix turns a cost of \\(n\\) into \\(n^2\\)."
        },
        {
          "p": "The <strong>WSD</strong> (warmup–stable–decay) schedule from MiniCPM solves this by splitting training into three phases: a fixed-step warmup, a long <em>stable</em> plateau at constant peak LR, and a short <em>decay</em> tail (~10% of steps) where the LR drops and loss falls sharply. The sketch below uses a linear decay; cosine or inverse-square-root tails also work."
        },
        {
          "code": "def wsd_lr(step, warmup, stable_end, total, peak):\n    if step < warmup:\n        return peak * step / warmup\n    if step < stable_end:\n        return peak                      # long stable phase, constant LR\n    # decay phase (~last 10% of steps): rapid loss drop\n    frac = (step - stable_end) / (total - stable_end)\n    return peak * (1.0 - frac)",
          "lang": "python"
        },
        {
          "callout": "Because the stable phase holds LR constant, you can save checkpoints along <strong>one</strong> long trunk and branch a cheap ~10% decay tail at every target token budget \\(D_i\\). For each model size, one trunk plus short decays replaces one from-scratch cosine run per budget, cutting sweep cost from \\(O(n^2)\\) back toward \\(O(n)\\).",
          "kind": "insight"
        },
        {
          "chart": "wsdsweep"
        },
        {
          "p": "WSD looks worse than cosine during the high-LR plateau, then drops abruptly during cooldown to match cosine's final loss. DeepSeek uses a piecewise multi-step variant — 2,000-step warmup, constant LR to 80% of tokens, drop to 31.6% of peak at 80%, and drop to 10% of peak at 90% — and also reports parity with cosine. MiniCPM feeds its branched WSD endpoints into Chinchilla Method 1 (lower envelope) and Method 3 (joint fit)."
        },
        {
          "callout": "The decay phase doubles as a natural slot to anneal in high-quality data. MiniCPM trains the stable plateau on bulk web-scale data and mixes in curated and instruction-style data during the cooldown, when loss is falling fastest.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "lr-batch",
      "title": "Batch size and learning rate scaling",
      "blocks": [
        {
          "p": "Even if μP stabilizes the learning rate across width, batch size still scales with training progress. And if you skip μP, both batch size and learning rate must be extrapolated. Three complementary views appear in the lecture: critical batch theory, compute power laws (DeepSeek), and joint \\((N, D)\\) empirical laws (StepFun)."
        },
        {
          "h": "Critical batch size (McCandlish 2018)"
        },
        {
          "p": "Larger batches average away gradient noise, but once noise is small relative to the true gradient, extra examples per step buy little. The critical batch size marks the knee of that tradeoff, modeled by a hyperbola in optimizer steps \\(S\\) (wall-clock time when parallelized) and examples processed \\(E = BS\\) (compute):"
        },
        {
          "math": "\\left(\\frac{S}{S_{\\min}} - 1\\right)\\!\\left(\\frac{E}{E_{\\min}} - 1\\right) = 1, \\qquad B_{\\mathrm{crit}} = \\frac{E_{\\min}}{S_{\\min}}"
        },
        {
          "p": "Well below \\(B_{\\mathrm{crit}}\\) you spend near-minimal compute but many steps; well above it, near-minimal steps but wasted compute. At exactly \\(B_{\\mathrm{crit}}\\) you pay twice the minimum of both: \\(S = 2S_{\\min}\\) and \\(E = 2E_{\\min}\\). As loss falls late in training, the true gradient shrinks while per-example noise remains, so \\(B_{\\mathrm{crit}}\\) grows. MiniCPM confirms this empirically (following Kaplan 2020), fitting \\(\\log B_{\\text{opt}} = -6.24\\log L + 20.91\\) across 9M, 30M, and 170M models."
        },
        {
          "h": "DeepSeek and StepFun empirical HP laws"
        },
        {
          "p": "DeepSeek LLM sweeps small models over a \\((\\eta, B)\\) grid, keeps every run within 0.25% of the minimum loss, and fits power laws in non-embedding compute \\(C\\) (FLOPs, with \\(B_{\\text{opt}}\\) in tokens): \\(\\eta_{\\text{opt}} = 0.3118\\,C^{-0.1250}\\) and \\(B_{\\text{opt}} = 0.2920\\,C^{0.3271}\\). Bigger runs want larger batches and smaller LRs, though coarse grid quantization makes the LR slope noisy — the slides call it \"a bit questionable.\""
        },
        {
          "p": "StepFun's <strong>Step Law</strong> (Li et al. 2025) runs a much denser \\((\\eta, B)\\) grid across 59M–1B models up to 100B tokens to separate model-size \\(N\\) and token-count \\(D\\) dependence. First, the pretraining loss surface is smooth and nearly convex in \\((\\log B, \\log \\eta)\\), so optima are cleanly identifiable. Second, fitting jointly yields:"
        },
        {
          "math": "B^*(D) = 0.58\\,D^{0.571}, \\qquad \\eta^*(N, D) = 1.79\\,N^{-0.713}\\,D^{0.307}"
        },
        {
          "p": "Two findings stand out. Optimal batch size depends almost entirely on dataset size \\(D\\) (roughly \\(D^{1/2}\\)), with differently sized dense models collapsing onto one curve. Optimal LR falls with model size \\(N\\) but carries a <em>positive</em> exponent on \\(D\\) (\\(+0.307\\)) — because this fit is evaluated along the optimal batch trajectory \\(B^*(D) \\propto D^{0.571}\\), where larger batches permit larger LRs. Step Law generalizes reasonably to MoEs across sparsity ratios and to bilingual and code corpora, though changing the data mix still shifts the basin."
        },
        {
          "callout": "Do not read \\(D^{+0.307}\\) as \"longer runs always want a higher LR.\" At a <em>fixed</em> batch size, longer horizons need a smaller LR, and the slides note that Step Law's positive \\(D\\) exponent is fragile when switching from cosine to WSD (Zhou et al. 2026, InternLM scaling law). Treat empirical HP formulas as strong starting points, then verify locally.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "optimizers",
      "title": "Optimizer scaling and Muon",
      "blocks": [
        {
          "p": "Optimizer research routinely claims 1.4&times; to 2&times; pretraining speedups over AdamW, yet AdamW remains the default in most frontier runs. A systematic study of ten optimizers across 130M–1.2B models and 1&times;–8&times; Chinchilla ratios (Wen et al. 2025) pinpoints two confounders that make small-scale benchmarks mislead:"
        },
        {
          "list": [
            "<strong>Unequal hyperparameter tuning:</strong> on 130M models, merely tuning AdamW's LR from <code>6e-4</code> to <code>8e-3</code> yields a 2&times; speedup and matches Mars and NAdamW. Optimal weight decay also diverges sharply — Lion peaks near <code>wd ≈ 0.6</code> against AdamW's <code>0.1</code> — so sharing hyperparameters across optimizers is unfair.",
            "<strong>Scale and ratio dependence:</strong> matrix-based preconditioners (Muon, SOAP, Kron) consistently beat scalar optimizers (AdamW, Mars, NAdamW) across 1&times;–8&times; Chinchilla, but their speedup over well-tuned AdamW shrinks with model size — from <strong>~1.4&times; at 130M down to ~1.1&times; at 1.2B</strong> (at 8&times; Chinchilla). Rankings can also flip at intermediate checkpoints before LR decay finishes."
          ]
        },
        {
          "p": "Even clean small-scale IsoFLOP curves can fail abruptly at target scale. In the Marin/Delphi scaling suite, Cautious AdamC with \\(\\sqrt{B}\\) learning-rate scaling traced seven tidy IsoFLOP parabolas from \\(3\\times 10^{18}\\) to \\(3\\times 10^{20}\\) FLOPs, then missed its forecast by 0.8% at \\(10^{21}\\), missed by 2.5% at \\(10^{22}\\), and <strong>diverged at \\(10^{23}\\) FLOPs</strong>. Adding a token-horizon LR correction and switching to AdamH (which constrains projection weights to a Frobenius-norm sphere, dropping weight decay) brought the \\(10^{23}\\) run within 0.2% of prediction."
        },
        {
          "h": "Muon: orthogonalizing matrix updates"
        },
        {
          "p": "Standard adaptive optimizers treat every parameter entry as a scalar. <strong>Muon</strong> (Jordan 2024) targets 2-D hidden weight matrices (attention projections and MLP matrices; embeddings, readout head, norm gains, and biases stay on AdamW). Given a momentum matrix \\(B_t = \\mu B_{t-1} + G_t\\) with SVD \\(B_t = USV^\\top\\), Muon replaces all singular values with 1 — mapping \\(B_t \\mapsto UV^\\top\\) — so weak spectral directions move as much as dominant ones:"
        },
        {
          "code": "# Muon step for a 2-D hidden weight matrix W\nB = mu * B + grad                     # momentum buffer (no second moment)\nO = newton_schulz_5(B)                # ~5 matmul iterations: USV^T -> ~UV^T\nW = W - lr * O                        # 1-D params, embeddings, head use AdamW",
          "lang": "python"
        },
        {
          "p": "Computing an exact SVD every step is slow on GPUs. Muon approximates \\(UV^\\top\\) with five odd-polynomial <strong>Newton–Schulz iterations</strong> (\\(p(s) = 3.4445s - 4.7750s^3 + 2.0315s^5\\)), which reduce to pure matrix multiplications on tensor cores. That places Muon in the matrix-preconditioner family alongside <strong>Shampoo</strong> (Kronecker factors \\(L_t, R_t\\)) and <strong>SOAP</strong> (Adam in Shampoo's eigenbasis), but without persistent second-order buffers. On the NanoGPT speedrun (8&times;H100), Muon runs at <strong>142 ms/step</strong> versus 139 ms for Adam, 154–179 ms for DistributedShampoo, and 301 ms for SOAP."
        },
        {
          "anim": "muon"
        },
        {
          "callout": "<strong>What Kimi K2 proves — and does not prove:</strong> Moonshot pre-trained Kimi K2 (1.04T total / 32B active MoE) on 15.5T tokens with zero loss spikes using <strong>MuonClip</strong> (Muon plus QK-Clip to cap attention-logit growth). That proves Muon is workable at trillion-parameter scale, but without a matched, well-tuned 1T AdamW baseline it does not settle how large the frontier-scale speedup really is. Always evaluate optimizers across both compute \\(C\\) and Chinchilla ratio \\(D/N\\).",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "mup",
      "title": "μP: hyperparameter transfer across width",
      "blocks": [
        {
          "p": "The alternative to fitting LR drift is preventing it. <strong>Maximal update parameterization</strong> (μP; Yang et al. 2022) rescales initializations and per-layer learning rates with width \\(n\\) so that a base LR tuned on a cheap narrow proxy transfers zero-shot to a wide model. Cerebras-GPT (111M–13B) shows that μP also cuts scatter around the scaling-law curve compared to standard parameterization (SP)."
        },
        {
          "p": "The spectral-condition derivation (Yang, Simon, Bernstein 2023) starts from two width-scaling invariants on a deep linear net \\(h_l = W_l h_{l-1}\\) with \\(W_l \\in \\mathbb{R}^{n_l \\times n_{l-1}}\\):"
        },
        {
          "list": [
            "<strong>A1 (init activations):</strong> each coordinate of \\(h_l\\) stays \\(\\Theta(1)\\) at initialization, so \\(\\|h_l\\|_2 = \\Theta(\\sqrt{n_l})\\).",
            "<strong>A2 (feature learning):</strong> after one gradient step, each coordinate of \\(\\Delta h_l\\) also stays \\(\\Theta(1)\\), so \\(\\|\\Delta h_l\\|_2 = \\Theta(\\sqrt{n_l})\\) instead of vanishing as in the NTK limit."
          ]
        },
        {
          "p": "For Gaussian weights \\(W_l \\sim \\mathcal{N}(0, \\sigma_l^2)\\), random-matrix concentration gives operator norm \\(\\|W_l\\|_* \\approx \\sigma_l(\\sqrt{n_{l-1}} + \\sqrt{n_l})\\). Enforcing \\(\\|h_l\\|_2 \\approx \\|W_l\\|_* \\|h_{l-1}\\|_2 = \\Theta(\\sqrt{n_l})\\) (A1) and \\(\\|\\Delta W_l\\|_* \\sqrt{n_{l-1}} = \\Theta(\\sqrt{n_l})\\) with \\(\\Delta\\ell = O(1)\\) (A2) pins both init variance and layerwise LR:"
        },
        {
          "math": "\\sigma_l^2 = \\Theta\\!\\left(\\frac{1}{n_{l-1}}\\,\\min\\!\\left(1, \\frac{n_l}{n_{l-1}}\\right)\\right), \\qquad \\eta_l^{\\text{SGD}} = \\Theta\\!\\left(\\frac{n_l}{n_{l-1}}\\right), \\qquad \\eta_l^{\\text{Adam}} = \\Theta\\!\\left(\\frac{1}{n_{l-1}}\\right)"
        },
        {
          "p": "Standard parameterization (SP) keeps the hidden-layer Adam LR \\(\\Theta(1)\\). Its \\(1/\\text{fan-in}\\) initialization already satisfies A1; the update is what breaks. Adam moves every weight by roughly \\(\\eta\\), and those moves align with the incoming activations, so the change in each output coordinate sums across the fan-in and grows as \\(\\eta \\cdot \\text{width}\\), violating A2. The optimal SP learning rate therefore drifts downward as \\(1/\\text{width}\\)."
        },
        {
          "anim": "mupwidth"
        },
        {
          "table": {
            "head": [
              "Layer / component (width n)",
              "Standard (SP)",
              "μP (Yang+ 2022 / Lingle 2024)"
            ],
            "rows": [
              [
                "Input / embedding (O(1) &rarr; n)",
                "init var Θ(1); SGD Θ(1); Adam Θ(1)",
                "init var Θ(1); SGD Θ(n); Adam Θ(1)"
              ],
              [
                "Hidden layers: Q/K/V/O, MLP (n &rarr; n)",
                "init var Θ(1/n); SGD Θ(1); Adam Θ(1)",
                "init var Θ(1/n); SGD Θ(1); Adam Θ(1/n)"
              ],
              [
                "Readout / unembed (n &rarr; O(1))",
                "init var Θ(1/n); SGD Θ(1); Adam Θ(1)",
                "init var Θ(1/n&sup2;); SGD Θ(1/n); Adam Θ(1/n)"
              ],
              [
                "Readout, tied/equivalent form (Cerebras-GPT)",
                "logit multiplier 1",
                "init var Θ(1) &amp; Adam LR Θ(1), logits &times; 1/n"
              ],
              [
                "Attention logits (if d<sub>head</sub> scales)",
                "QK<sup>T</sup> / &radic;d<sub>head</sub>",
                "QK<sup>T</sup> / d<sub>head</sub> (matches SP when d<sub>head</sub> is fixed)"
              ],
              [
                "Optimal base LR vs. width",
                "drifts as 1/n &rarr; must retune",
                "&asymp; constant &rarr; transfers (μTransfer)"
              ]
            ]
          }
        },
        {
          "p": "Because μP's derivation covers only width in a simplified network, Lingle (2024) ran a large-scale replication across 24-layer transformers from width 128 (2M params) to width 8,192 (10B params). Under baseline μP, the best base LR stayed pinned at \\(2^{-6}\\) across all widths, whereas SP drifted 16-fold from \\(2^{-6}\\) (width 128) to \\(2^{-8}\\) (width 512) to \\(2^{-10}\\) (width 2,048). Modern architecture tweaks fared unevenly:"
        },
        {
          "table": {
            "head": [
              "Component",
              "Transfers under μP?"
            ],
            "rows": [
              [
                "SwiGLU / squared-ReLU, projection biases",
                "Yes — same optimal base LR"
              ],
              [
                "Large vs. small batch sizes",
                "Yes — robust (outside original derivation)"
              ],
              [
                "Zero-query / SP-unembedding init tweaks",
                "Mostly yes"
              ],
              [
                "Learnable RMSNorm gains (vector or scalar)",
                "No — breaks μP (removable with little loss)"
              ],
              [
                "Sign-based optimizers (Lion)",
                "No — LR tuned at width 128 did not transfer"
              ],
              [
                "Strong decoupled weight decay (0.1)",
                "No — slides call this \"maybe the only significant muP failure\""
              ]
            ]
          }
        },
        {
          "callout": "μP's guarantee covers width, not depth, batch size, or strong decoupled weight decay. Treat μTransfer as a way to cut tuning variance and verify transfer at one intermediate width before committing the big run.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "data-constrained",
      "title": "Data-constrained scaling",
      "blocks": [
        {
          "p": "Chinchilla assumes an endless supply of fresh tokens. Real corpora are finite, so once you exhaust unique data, how much is repeating it worth? Muennighoff et al. (2023) — introduced in Lecture 9 and revisited alongside practical scaling limits — answer with a data-constrained scaling law."
        },
        {
          "p": "Training for up to <strong>~4 epochs is nearly as good as the same volume of fresh tokens</strong> (~93% as effective). Beyond that, each extra pass loses value: by 16 epochs a further pass is worth roughly a third of a fresh one, and by 40 epochs it adds almost nothing."
        },
        {
          "math": "D' = U_D + U_D\\,R_D^{*}\\left(1 - e^{-R_D / R_D^{*}}\\right), \\qquad R_D^{*} \\approx 15.4"
        },
        {
          "p": "Here \\(U_D\\) is unique tokens, \\(R_D\\) the number of <em>repetitions</em> (epochs minus one), and \\(D'\\) the <em>effective</em> token count plugged into the Chinchilla loss formula. \\(R_D^{*}\\) acts as a decay constant: after \\(R_D^{*}\\) repetitions, a repeated token retains \\(1/e\\) of its marginal value. As \\(R_D \\to \\infty\\), \\(D'\\) saturates at \\(U_D(1 + R_D^{*}) \\approx 16.4\\,U_D\\), placing a hard ceiling on what a fixed corpus can buy regardless of training duration."
        },
        {
          "chart": "effdata"
        },
        {
          "callout": "Because repeated tokens lose value, <strong>data filtering should be scale-aware</strong>: at small compute budgets filter aggressively for quality; at large budgets you cannot afford to discard unique tokens, so the quality–quantity tradeoff tips toward keeping more. The optimal data mixture depends on compute.",
          "kind": "connection"
        },
        {
          "callout": "Standard Chinchilla is overly optimistic in the data-constrained regime because it counts every repeated token as fresh. Substitute effective data \\(D'\\) for raw tokens once you pass one epoch; the discrepancy is modest at 2–4 epochs and large by 16.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "over-training",
      "title": "Inference-aware over-training and open gaps",
      "blocks": [
        {
          "p": "Chinchilla minimizes <em>training</em> compute, yet for a heavily served model most lifetime FLOPs go to <em>inference</em> (connecting Lecture 9 and Lecture 10). The right objective is total lifecycle compute, where over-training a smaller model lowers the total bill (Sardana &amp; Frankle 2023):"
        },
        {
          "math": "C_{\\text{total}} \\approx \\underbrace{6 N D}_{\\text{train}} + \\underbrace{2 N D_{\\text{inf}}}_{\\text{inference}}"
        },
        {
          "p": "As expected inference volume \\(D_{\\text{inf}}\\) grows, the cost-optimal design shifts toward <strong>smaller \\(N\\), larger \\(D\\)</strong> — spending extra pretraining compute upfront to ship a model that is cheaper on every served token."
        },
        {
          "chart": "lifetime"
        },
        {
          "p": "Released models reflect that shift:"
        },
        {
          "table": {
            "head": [
              "Model",
              "Tokens / param",
              "Note"
            ],
            "rows": [
              [
                "Chinchilla 70B",
                "20",
                "training-compute-optimal baseline"
              ],
              [
                "Llama 2 70B",
                "≈ 29",
                "mild over-train (2T tokens)"
              ],
              [
                "Llama 3 70B",
                "≈ 214",
                "15T tokens"
              ],
              [
                "Llama 3 8B",
                "≈ 1,875",
                "15T tokens — ~94&times; Chinchilla's 20:1"
              ]
            ]
          }
        },
        {
          "p": "Even the <em>training</em>-compute optimum is not a universal constant: published fits span 20:1 (Chinchilla), 39:1 (Llama 3 IsoFLOP), 96:1 (Hunyuan active MoE params), and 96–192:1 (MiniCPM joint fits). Architecture, data quality, tokenizer, and schedule all move the ratio."
        },
        {
          "callout": "<strong>One major open gap:</strong> every law in Lectures 9 and 11 models <em>pretraining</em> loss. There is still no mature joint scaling law telling a team how to split compute across pretraining, mid-training, SFT (Lecture 15), and RLVR (Lecture 16) — where post-training changes which base-model capabilities matter most.",
          "kind": "note"
        }
      ]
    }
  ],
  "takeaways": [
    "<strong>Two HP-scaling philosophies:</strong> enforce width invariance with μP (Cerebras-GPT, MiniCPM) or fit empirical drift laws directly from small grids (DeepSeek, Qwen, StepFun); modern reports also target new architectural knobs like Kimi K2's MoE sparsity (\\(s = E/k = 48\\)).",
    "<strong>WSD schedules:</strong> branching ~10% decay tails off one constant-LR trunk cuts Chinchilla sweep cost from \\(O(n^2)\\) toward \\(O(n)\\) at parity with cosine, and gives a natural cooldown slot for high-quality data.",
    "<strong>Critical batch &amp; Step Law:</strong> McCandlish's hyperbola puts the knee at \\(B_{\\mathrm{crit}} = E_{\\min}/S_{\\min}\\) (2&times; min steps and examples), growing as loss falls. StepFun's empirical fit finds \\(B^*(D) = 0.58\\,D^{0.571}\\) and \\(\\eta^*(N,D) = 1.79\\,N^{-0.713}D^{0.307}\\) (positive \\(D\\) exponent reflects co-scaled \\(B^*\\) under cosine, fragile under WSD).",
    "<strong>Optimizer scaling hygiene:</strong> tune LR and weight decay independently per optimizer and test across both \\(C\\) and \\(D/N\\). Matrix-preconditioner speedups over well-tuned AdamW shrink from ~1.4&times; at 130M to ~1.1&times; at 1.2B (Wen et al.), and clean small fits can still blow up at scale (Marin/Delphi at \\(10^{23}\\) FLOPs).",
    "<strong>Muon:</strong> applies ~5 Newton–Schulz matmul iterations to approximately orthogonalize 2-D momentum matrices (\\(USV^\\top \\mapsto UV^\\top\\)) without Shampoo/SOAP's second-order buffers (142 ms vs. 139 ms/step for Adam on 8&times;H100). Kimi K2's 1T MuonClip run proves workability at scale, not proven superiority over matched AdamW.",
    "<strong>μP width transfer &amp; limits:</strong> enforcing \\(\\Theta(1)\\) init activations (A1) and one-step updates (A2) scales hidden/readout Adam LRs as \\(1/n_{\\text{in}}\\) and readout init var as \\(1/n^2\\), pinning base LR at \\(2^{-6}\\) from width 128 to 8,192 (Lingle 2024) — but learnable RMSNorm gains, Lion, and strong decoupled weight decay (0.1) break it.",
    "<strong>Data limits &amp; over-training:</strong> effective tokens \\(D' = U_D + U_D R_D^*(1 - e^{-R_D/R_D^*})\\) (\\(R_D^* \\approx 15.4\\)) saturate at \\(16.4\\,U_D\\); minimizing lifetime compute \\(6ND + 2ND_{\\text{inf}}\\) shifts designs to smaller \\(N\\), larger \\(D\\) (Llama 3 8B at 1,875 tokens/param)."
  ],
  "references": [
    {
      "label": "CS336 Lecture 11 slides — Scaling: case study and details (Tatsu Hashimoto, Spring 2026)",
      "url": "https://github.com/stanford-cs336/lectures/blob/main/lecture_11.pdf"
    },
    {
      "label": "Hu et al. 2024 — MiniCPM (WSD + μP scaling)",
      "url": "https://arxiv.org/abs/2404.06395"
    },
    {
      "label": "DeepSeek-AI 2024 — DeepSeek LLM (empirical HP fits & multi-step WSD)",
      "url": "https://arxiv.org/abs/2401.02954"
    },
    {
      "label": "Li et al. 2025 — Predictable Scale: Part I, Step Law (StepFun HP scaling)",
      "url": "https://arxiv.org/abs/2503.04715"
    },
    {
      "label": "Wen et al. 2025 — Fantastic Pretraining Optimizers and Where to Find Them",
      "url": "https://arxiv.org/abs/2509.02046"
    },
    {
      "label": "Jordan 2024 — Muon: an optimizer for hidden layers in neural networks",
      "url": "https://kellerjordan.github.io/posts/muon/"
    },
    {
      "label": "Kimi Team 2025 — Kimi K2 (MuonClip & MoE sparsity scaling)",
      "url": "https://arxiv.org/abs/2507.20534"
    },
    {
      "label": "Held 2026 — Scaling laws that extrapolate 300× past the fit (Marin / Delphi)",
      "url": "https://oa.williamheld.com/blog/delphi/"
    },
    {
      "label": "Yang et al. 2022 — Tensor Programs V: μTransfer (zero-shot HP transfer)",
      "url": "https://arxiv.org/abs/2203.03466"
    },
    {
      "label": "Yang, Simon & Bernstein 2023 — A Spectral Condition for Feature Learning",
      "url": "https://arxiv.org/abs/2310.17813"
    },
    {
      "label": "Lingle 2024 — An Empirical Study of μP Learning Rate Transfer (replication)",
      "url": "https://arxiv.org/abs/2404.05728"
    },
    {
      "label": "Dey et al. 2023 — Cerebras-GPT (μP at scale)",
      "url": "https://arxiv.org/abs/2304.03208"
    },
    {
      "label": "McCandlish et al. 2018 — An empirical model of large-batch training",
      "url": "https://arxiv.org/abs/1812.06162"
    },
    {
      "label": "Muennighoff et al. 2023 — Scaling data-constrained language models",
      "url": "https://arxiv.org/abs/2305.16264"
    },
    {
      "label": "Sardana & Frankle 2023 — Beyond Chinchilla-optimal: accounting for inference",
      "url": "https://arxiv.org/abs/2401.00448"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Practice",
      "q": "How did DeepSeek LLM choose the batch size and learning rate for its 7B and 67B runs?",
      "options": [
        "It tuned both on a narrow proxy and used μP",
        "It fitted both as power laws of training compute",
        "It derived both from the gradient noise scale",
        "It reused the values published for Chinchilla"
      ],
      "answer": 1,
      "explain": "DeepSeek ran batch and learning-rate grids on small models, kept configurations within 0.25% of the minimum loss, and extrapolated \\(B_{\\text{opt}} \\propto C^{0.33}\\) and \\(\\eta_{\\text{opt}} \\propto C^{-0.125}\\). Tuning a narrow proxy and transferring with μP is MiniCPM and Cerebras-GPT's route."
    },
    {
      "id": 2,
      "section": "WSD",
      "q": "You read the loss at 50B tokens from a cosine run scheduled for 100B. Why does it overstate the loss of a run scheduled for 50B?",
      "options": [
        "Its data has not been fully shuffled by 50B tokens",
        "Its learning rate is still high at 50B, not yet decayed",
        "Its warmup phase is still in progress at 50B tokens",
        "Its batch size has not reached the maximum by 50B"
      ],
      "answer": 1,
      "explain": "Much of the loss drop arrives during learning-rate decay, and halfway through a cosine schedule the rate is still near half its peak. A fair scaling-law point needs a schedule that ends at that budget, so cosine requires a separate run per budget."
    },
    {
      "id": 3,
      "section": "WSD",
      "q": "You need losses at budgets of 20B, 40B, 60B, 80B, and 100B tokens for one model size. Separate cosine runs cost 300B tokens. With WSD, one long trunk is branched so the last 10% of each budget is decay. What is the total cost?",
      "options": [
        "30B tokens",
        "90B tokens",
        "120B tokens",
        "270B tokens"
      ],
      "answer": 2,
      "explain": "The shared constant-LR trunk runs to 90B, where the last decay branch begins. The five decay tails add 2 + 4 + 6 + 8 + 10 = 30B, for 120B tokens total. Counting only the decays or only the trunk misses part of the bill."
    },
    {
      "id": 4,
      "section": "Batch & LR",
      "q": "In McCandlish et al.'s model, \\((S/S_{\\min} - 1)(E/E_{\\min} - 1) = 1\\), where \\(S\\) is optimizer steps and \\(E\\) is examples processed. What does training at exactly \\(B_{\\mathrm{crit}} = E_{\\min}/S_{\\min}\\) cost?",
      "options": [
        "Twice the minimum steps and examples",
        "Minimum steps, twice the examples",
        "Minimum examples, twice the steps",
        "The minimum steps and examples"
      ],
      "answer": 0,
      "explain": "At the critical batch size \\(E/S = E_{\\min}/S_{\\min}\\), so both ratios are equal and each equals 2. Neither minimum is reached exactly: steps approach \\(S_{\\min}\\) with huge batches, and examples approach \\(E_{\\min}\\) with tiny batches."
    },
    {
      "id": 5,
      "section": "Batch & LR",
      "q": "The critical batch size rises as the training loss falls. What explains this?",
      "options": [
        "Gradient noise shrinks relative to the gradient",
        "The best learning rate grows as loss falls",
        "The data loader repeats examples more often",
        "Gradient noise grows relative to the gradient"
      ],
      "answer": 3,
      "explain": "Late in training the true gradient is small, so per-example noise dominates and averaging over more examples continues to pay off. If noise shrank relative to the gradient, small batches would suffice."
    },
    {
      "id": 6,
      "section": "Batch & LR",
      "q": "StepFun's Step Law finds \\(B^*(D) = 0.58\\,D^{0.571}\\) and \\(\\eta^*(N, D) = 1.79\\,N^{-0.713}\\,D^{0.307}\\). Why does optimal learning rate carry a positive exponent on dataset size \\(D\\)?",
      "options": [
        "Longer horizons need higher learning rates even at fixed batch",
        "The optimal batch grows with D, letting the optimal LR rise",
        "Larger models shrink the gradient norm as D becomes larger",
        "WSD schedules force higher peak learning rates at larger D"
      ],
      "answer": 1,
      "explain": "Step Law evaluates \\(\\eta^*(N, D)\\) along the jointly optimal batch trajectory \\(B^*(D) \\propto D^{0.571}\\); larger batches support higher LRs. At fixed batch size, longer horizons need smaller LRs, and the positive \\(D\\) exponent is fragile when switching to WSD."
    },
    {
      "id": 7,
      "section": "Optimizers",
      "q": "What does Muon do to the momentum matrix \\(B_t = USV^\\top\\) of a 2-D hidden weight layer?",
      "options": [
        "Normalizes each entry independently via running second moments",
        "Truncates small singular values to zero before updating weights",
        "Pushes singular values toward 1 via pure matrix products",
        "Stores Kronecker factor matrices to precondition every layer"
      ],
      "answer": 2,
      "explain": "Muon runs ~5 Newton–Schulz polynomial iterations (pure matmuls on tensor cores) to approximate \\(UV^\\top\\), equalizing singular values without computing an SVD or keeping Shampoo/Adam second-order buffers."
    },
    {
      "id": 8,
      "section": "Optimizers",
      "q": "In Wen et al.'s controlled optimizer scaling study (130M to 1.2B parameters at 8× Chinchilla), what happened as model size increased?",
      "options": [
        "Muon and SOAP speedups over AdamW shrank from 1.4× to 1.1×",
        "Muon and SOAP speedups over tuned AdamW grew from 1.1× to 1.4×",
        "Scalar optimizers overtook matrix preconditioners past 500M",
        "Shared weight decay consistently favored AdamW at every scale"
      ],
      "answer": 0,
      "explain": "Matrix preconditioners stayed ahead of scalar optimizers across all tested sizes and Chinchilla ratios, but their speedup over well-tuned AdamW decayed with scale from ~1.4× at 130M to ~1.1× at 1.2B."
    },
    {
      "id": 9,
      "section": "Optimizers",
      "q": "Kimi K2 pre-trained a 1T-parameter MoE on 15.5T tokens with zero loss spikes using MuonClip. What does this result establish?",
      "options": [
        "Muon beats well-tuned AdamW by 2× at trillion-parameter scale",
        "Standard Muon stays spike-free at 1T scale with no changes",
        "Muon eliminates the need to tune learning rates at large scale",
        "Muon works stably at 1T scale, though superiority is unproven"
      ],
      "answer": 3,
      "explain": "Kimi K2 proves Muon (augmented with QK-Clip for stability) scales cleanly to 1T parameters, but because there is no matched, fully tuned 1T AdamW ablation, it does not prove superiority over AdamW at that scale."
    },
    {
      "id": 10,
      "section": "μP",
      "q": "Under standard parameterization with Adam, a learning rate tuned on a narrow model is too large for a much wider one. What goes wrong?",
      "options": [
        "Activations at initialization are too large",
        "Hidden-layer gradients vanish with width",
        "Adam's moment estimates fail to converge",
        "Each step changes the activations too much"
      ],
      "answer": 3,
      "explain": "Adam moves each weight by roughly \\(\\eta\\), and those aligned moves add up across the fan-in, so each activation changes by \\(\\Theta(\\eta \\cdot \\text{width})\\). Standard \\(1/\\text{fan-in}\\) initialization already keeps initial activations at \\(\\Theta(1)\\)."
    },
    {
      "id": 11,
      "section": "μP",
      "q": "With Adam under μP, a hidden layer's learning rate is 0.008 at width 256. What does it become at width 4,096?",
      "options": [
        "0.0005",
        "0.0020",
        "0.0080",
        "0.1280"
      ],
      "answer": 0,
      "explain": "Under μP, Adam's hidden-layer rate scales as \\(1/\\text{width}\\). Width grows 16-fold, so the rate becomes 0.008 / 16 = 0.0005. Keeping 0.008 is standard parameterization, and 0.0020 would be \\(1/\\sqrt{\\text{width}}\\) scaling."
    },
    {
      "id": 12,
      "section": "μP",
      "q": "In Lingle's (2024) replication study of μP, which change broke learning-rate transfer across width?",
      "options": [
        "SwiGLU nonlinearity",
        "A larger batch size",
        "Learnable RMSNorm gains",
        "Zero-initialized queries"
      ],
      "answer": 2,
      "explain": "Transfer survived SwiGLU, larger batch sizes, projection biases, and zero-query initialization. It broke with learnable RMSNorm gains (removable with little loss), sign-based optimizers like Lion, and strong decoupled weight decay (0.1)."
    },
    {
      "id": 13,
      "section": "Data",
      "q": "A lab has 1T unique tokens and trains for 4 epochs. Under Muennighoff et al.'s fit, about how many fresh tokens is that worth?",
      "options": [
        "About 1.0T",
        "About 1.6T",
        "About 2.5T",
        "About 3.7T"
      ],
      "answer": 3,
      "explain": "With \\(R_D = 3\\) repetitions and \\(R_D^{*} \\approx 15.4\\), \\(D' = 1 + 15.4\\,(1 - e^{-3/15.4}) \\approx 3.73\\)T, or ~93% of the value of 4T fresh tokens. That is why up to ~4 epochs cost little."
    },
    {
      "id": 14,
      "section": "Data",
      "q": "A corpus is filtered so strictly that a small budget uses it up in one epoch. The token budget then grows 20-fold. What does scale-aware data selection recommend?",
      "options": [
        "Loosen the filter, since repeated data loses value",
        "Tighten the filter, since larger models amplify bad data",
        "Keep the filter, since the best mixture is independent of scale",
        "Drop the filter, since quality stops mattering at large scale"
      ],
      "answer": 0,
      "explain": "Repeating a tiny clean set 20 times approaches the \\(16.4\\,U_D\\) ceiling, so slightly lower-quality unique tokens beat heavily repeated ones. Quality still matters; what shifts with compute is the balance between quality and quantity."
    },
    {
      "id": 15,
      "section": "Over-train",
      "q": "Llama 3 8B was trained on about 15T tokens. By what factor does its tokens-per-parameter ratio exceed Chinchilla's 20?",
      "options": [
        "About 9×",
        "About 94×",
        "About 750×",
        "About 1,875×"
      ],
      "answer": 1,
      "explain": "15T / 8B = 1,875 tokens per parameter, and 1,875 / 20 = 93.75 (about 94×). That ratio pays off when the model is served heavily, because a smaller model cuts inference cost on every generated token."
    },
    {
      "id": 16,
      "section": "Over-train",
      "q": "Total cost is roughly \\(6ND + 2ND_{\\text{inf}}\\) for \\(N\\) parameters, \\(D\\) training tokens, and \\(D_{\\text{inf}}\\) served tokens. If \\(D_{\\text{inf}}\\) rises tenfold at a fixed quality target, how does the cheapest design change?",
      "options": [
        "A larger model trained on fewer tokens",
        "A smaller model trained on fewer tokens",
        "A smaller model trained on more tokens",
        "The same model trained on more tokens"
      ],
      "answer": 2,
      "explain": "Serving cost scales linearly with \\(N\\), so higher traffic favors a smaller model. To hold loss constant, that smaller model must train on more tokens; shrinking both would miss the quality target."
    }
  ]
});
