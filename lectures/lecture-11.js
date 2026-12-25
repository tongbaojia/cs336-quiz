/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 11,
  "estMinutes": 21,
  "topics": [
    "muP",
    "critical batch",
    "WSD",
    "data repetition",
    "over-training"
  ],
  "overview": "Chinchilla pins down the theoretical \\((N, D)\\) frontier, but production scaling still has to set widths, learning rates, and batch sizes without paying \\(O(n^2)\\) sweep compute. Lecture 11 covers the operational layer: <strong>μP</strong> for width-invariant LR transfer, critical batch size and empirical HP laws, and <strong>WSD</strong> schedules for cheap branched sweeps — plus two Lecture 9 corrections: data-constrained repetition decay (~16&times; unique-token ceiling) and <strong>inference-aware over-training</strong>.",
  "sections": [
    {
      "id": "practice",
      "title": "Scaling in the wild: the three problems",
      "blocks": [
        {
          "p": "Up to this point, Chinchilla (2022) was the newest model the course had covered with a detailed scaling recipe. Several later models (2023-2025) published theirs too. They face the same three practical problems and solve them differently:"
        },
        {
          "list": [
            "Architecture hyperparameters — width, depth, aspect ratio at the target size.",
            "Optimizer hyperparameters — learning rate and batch size, which drift with scale.",
            "Compute to fit the sweep — a naive Chinchilla fit needs a separate from-scratch run for every point, which the slides describe as going from \\(n\\) to \\(n^2\\)."
          ],
          "ordered": true
        },
        {
          "p": "Three recipes cover the design space. Either enforce hyperparameter invariance with μP or assume it and fit what drifts; two of the three also use a WSD schedule to cut the cost of the sweep:"
        },
        {
          "table": {
            "head": [
              "Recipe",
              "HP transfer",
              "Sweep trick"
            ],
            "rows": [
              [
                "Cerebras-GPT",
                "μP makes HPs width-invariant",
                "direct Chinchilla formula"
              ],
              [
                "MiniCPM",
                "μP for transformer + LR; fit batch size",
                "WSD → cheap Method-3 joint fit"
              ],
              [
                "DeepSeek",
                "assume hypers ~invariant; fit batch/LR directly",
                "WSD-style + IsoFLOP (Method 2)"
              ]
            ]
          }
        },
        {
          "callout": "There is no consensus on μP. Cerebras and MiniCPM use μP to keep tuning stable; DeepSeek skips it, assumes most transformer hyperparameters are scale-stable, and fits batch size and LR at small scale. Both routes produced competitive models, so μP is a convenience, not a requirement.",
          "kind": "note"
        }
      ]
    },
    {
      "id": "mup",
      "title": "μP: hyperparameter transfer across width",
      "blocks": [
        {
          "p": "The goal is <strong>scale-invariant tuning</strong>: sweep the learning rate on a cheap narrow model, then copy it to the wide one. The maximal update parameterization (μP; Yang+ 2022) makes this work by demanding that two quantities stay \\(\\Theta(1)\\) as width \\(n\\) grows."
        },
        {
          "list": [
            "A1 — activations at initialization stay \\(\\Theta(1)\\) per coordinate (so the activation norm is \\(\\Theta(\\sqrt{n})\\)).",
            "A2 — after one gradient step, the change in each activation is also \\(\\Theta(1)\\) (real feature learning at every width)."
          ]
        },
        {
          "p": "Enforcing A1 and A2 on a deep linear net pins the init scale and the per-layer learning rate as functions of fan-in \\(n_{l-1}\\) and fan-out \\(n_l\\):"
        },
        {
          "math": "W_l \\sim \\mathcal{N}\\!\\left(0,\\; \\frac{1}{n_{l-1}}\\,\\min\\!\\left(1, \\frac{n_l}{n_{l-1}}\\right)\\right), \\qquad \\eta_l \\;\\propto\\; \\frac{1}{n_{l-1}} \\;\\;(\\text{hidden, Adam})"
        },
        {
          "p": "Standard parameterization (SP) keeps the hidden-layer LR \\(\\Theta(1)\\) across width. Its init is fine for hidden layers (variance \\(1/\\text{fan-in}\\) satisfies A1); the update is what breaks. Adam moves every weight by roughly \\(\\eta\\), and those moves are aligned with the incoming activations, so the change in each output coordinate adds up over the fan-in and grows like \\(\\eta \\cdot \\text{width}\\), violating A2. The best LR therefore <strong>drifts</strong> downward as the model widens, and a value tuned at small width is too large at large width."
        },
        {
          "table": {
            "head": [
              "Layer / component (width n)",
              "Standard (SP)",
              "μP (Yang+ 2022 / L11 slides)"
            ],
            "rows": [
              [
                "Input / embedding (O(1) &rarr; n)",
                "init var Θ(1); SGD Θ(1); Adam Θ(1)",
                "init var Θ(1); SGD Θ(n); Adam Θ(1)"
              ],
              [
                "Hidden layers (n &rarr; n)",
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
                "Optimal base LR vs width",
                "drifts &rarr; must retune",
                "&asymp; constant &rarr; transfers"
              ]
            ]
          }
        },
        {
          "callout": "<strong>μTransfer</strong> is the payoff: under μP the optimal LR (and other HPs) is ~width-invariant, so you tune once on a small-width proxy and transfer zero-shot to a much wider model. Yang et al. tuned a 40M-parameter proxy (width 256) and transferred to a 6.7B GPT-3 (width 4096, 16&times; wider), with tuning costing 7% of the pretraining compute. Cerebras-GPT reports more predictable scaling with μP than with SP, and MiniCPM uses μP to hold one LR (0.01) across sizes.",
          "kind": "insight"
        },
        {
          "p": "But the theory covers only <em>width</em> scaling, and real architectures add components it never modeled. The slides use an independent replication (Lingle 2024) to check what survives:"
        },
        {
          "table": {
            "head": [
              "Component",
              "Transfers under μP?"
            ],
            "rows": [
              [
                "SwiGLU / squared-ReLU nonlinearities",
                "Yes — same optimal LR"
              ],
              [
                "Large vs small batch sizes",
                "Yes — robust (though not in the original derivation)"
              ],
              [
                "Zero-query / SP-unembedding init tweaks",
                "Mostly yes"
              ],
              [
                "RMSNorm learnable gains",
                "No — breaks μP (removable with little loss)"
              ],
              [
                "Sign-based optimizers (Lion)",
                "Not reliably — the LR tuned on the smallest model did not transfer"
              ],
              [
                "Strong (0.1) weight decay",
                "No — per the slides, \"maybe the only significant muP failure\""
              ]
            ]
          }
        },
        {
          "callout": "μP's guarantee is about width. Depth, learnable RMSNorm gains, sign-based optimizers, and strong weight decay fall outside it. Treat μTransfer as a strong prior and validate it at one larger width before the big run.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "lr-batch",
      "title": "Learning rate and batch size scaling",
      "blocks": [
        {
          "p": "Even without μP, batch and LR have their own scaling structure. DeepSeek fits both directly: run small models over a batch/LR grid, keep every configuration within 0.25% of the minimum loss, and fit power laws in compute \\(C\\) (in FLOPs, with \\(B_{\\text{opt}}\\) in tokens). The paper gets \\(\\eta_{\\text{opt}} = 0.3118\\,C^{-0.125}\\) and \\(B_{\\text{opt}} = 0.2920\\,C^{0.3271}\\): bigger runs want larger batches and smaller LRs. (The slides call the LR fit \"a bit questionable\".) MiniCPM relies on μP for the LR and fits only the batch size."
        },
        {
          "h": "Critical batch size (McCandlish 2018)"
        },
        {
          "p": "Larger batches average away gradient noise, but once the noise is small relative to the gradient, extra examples per step buy little. The critical batch size is the knee of that tradeoff, and the gradient noise scale predicts where it sits. McCandlish models the steps-vs-examples tradeoff as a hyperbola:"
        },
        {
          "math": "\\left(\\frac{S}{S_{\\min}} - 1\\right)\\!\\left(\\frac{E}{E_{\\min}} - 1\\right) = 1, \\qquad B_{\\mathrm{crit}} = \\frac{E_{\\min}}{S_{\\min}}"
        },
        {
          "p": "\\(S\\) is optimizer steps (wall-clock time, if a bigger batch is spread over more devices) and \\(E = BS\\) is examples processed (compute). Well below \\(B_{\\mathrm{crit}}\\) you spend near-minimal compute but many steps; well above it, near-minimal steps but wasted compute. At exactly \\(B_{\\mathrm{crit}}\\) you pay twice the minimum of both: \\(S = 2S_{\\min}\\) and \\(E = 2E_{\\min}\\)."
        },
        {
          "callout": "Critical batch size <em>grows as the target loss falls</em> — as the gradient signal shrinks, more averaging is worth paying for. This is the argument for increasing the batch size during training, and it helps data parallelism: the lower the loss you are aiming for, the larger the batch you can use efficiently.",
          "kind": "insight"
        },
        {
          "p": "Empirically the optimal batch size follows a fairly clean power law, rising as the loss decreases (Kaplan 2020; MiniCPM). So you measure the batch-vs-loss law at small scale and read off the batch for the big run."
        }
      ]
    },
    {
      "id": "wsd",
      "title": "WSD schedules: cheap Chinchilla sweeps",
      "blocks": [
        {
          "p": "Chinchilla has a hidden cost: to fit a scaling law honestly you must train each grid point <em>from scratch</em> — you can't just early-stop one long run, because a cosine schedule's loss at step \\(t\\) isn't the loss of a model <em>scheduled</em> to stop at \\(t\\). In the slides' shorthand, that turns a cost of \\(n\\) into \\(n^2\\)."
        },
        {
          "p": "The <strong>WSD</strong> (warmup–stable–decay) schedule, from MiniCPM, fixes this. Replace cosine with three phases: a short warmup, a long <em>stable</em> phase at high constant LR, and a short <em>decay</em> phase (~10% of steps) where LR drops and loss falls rapidly. The sketch below uses a linear decay; the shape varies between recipes."
        },
        {
          "code": "def wsd_lr(step, warmup, stable_end, total, peak):\n    if step < warmup:\n        return peak * step / warmup\n    if step < stable_end:\n        return peak                      # long stable phase, constant LR\n    # decay phase (~last 10% of steps): rapid loss drop\n    frac = (step - stable_end) / (total - stable_end)\n    return peak * (1.0 - frac)",
          "lang": "python"
        },
        {
          "callout": "Because the stable phase holds LR constant, you can <strong>branch</strong> one long run at many points and pay only a short decay (~10% of that point's budget) to get each scaling-law data point. For each model size, one long run plus short decays replaces one from-scratch run per token budget, so the sweep cost drops from \\(n^2\\) back toward \\(n\\).",
          "kind": "insight"
        },
        {
          "p": "WSD roughly matches cosine's final loss. DeepSeek uses a WSD-style schedule (LR drops to 31.6% of peak after 80% of the tokens, then to 10% of peak after 90%) and reports parity with cosine. MiniCPM uses the resulting cheap samples to fit Chinchilla Method 3. The slides also mention a different way to save compute: Gadre et al. (2024) fit curves that include over-trained models, relying on the over-training penalty staying stable across scale."
        },
        {
          "callout": "The decay phase is also a natural place to mix in high-quality data. MiniCPM trains the stable phase on bulk web-scale data and adds curated and instruction-style data only during the decay, when the loss is dropping fastest.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "data-constrained",
      "title": "Data-constrained scaling",
      "blocks": [
        {
          "p": "Chinchilla assumes infinite fresh tokens. Real corpora are finite, so once you run out of unique data, is repeating it worth anything? Muennighoff et al. (2023), covered in the Lecture 9 slides, answer with a data-constrained scaling law."
        },
        {
          "p": "The result: training for up to <strong>~4 epochs is nearly as good as the same volume of fresh tokens</strong>. Beyond that, each extra pass is worth less. By 16 epochs a further pass is worth roughly a third of a fresh one, and by 40 epochs it adds almost nothing."
        },
        {
          "math": "D' = U_D + U_D\\,R_D^{*}\\left(1 - e^{-R_D / R_D^{*}}\\right), \\qquad R_D^{*} \\approx 15.4"
        },
        {
          "p": "Here \\(U_D\\) is unique tokens, \\(R_D\\) the number of <em>repetitions</em> (epochs minus one), and \\(D'\\) the <em>effective</em> data that goes into the Chinchilla-style loss formula. \\(R_D^{*}\\) works like a decay constant: after that many repetitions, a repeated token has lost all but \\(1/e\\) of its value. As \\(R_D \\to \\infty\\), \\(D'\\) saturates at \\(U_D(1+R_D^{*}) \\approx 16.4\\,U_D\\), a ceiling on what a fixed corpus can buy no matter how long you train."
        },
        {
          "table": {
            "head": [
              "Training length",
              "Effective data from the formula"
            ],
            "rows": [
              [
                "4 epochs",
                "≈ 3.7 U (93% of fresh data)"
              ],
              [
                "16 epochs",
                "≈ 10.6 U (66% of fresh data)"
              ],
              [
                "40 epochs",
                "≈ 15.2 U, close to the 16.4 U ceiling"
              ]
            ]
          }
        },
        {
          "callout": "Repeated tokens are worth less, so <strong>data selection should be scale-aware</strong>: at small scale aggressively filter for quality; at large scale you can't afford to throw tokens away, so the quality–quantity tradeoff tips toward keeping more. The optimal mixture is itself a function of compute.",
          "kind": "connection"
        },
        {
          "callout": "Standard Chinchilla is too optimistic in the data-constrained regime because it counts every repeated token as fresh. Use effective data \\(D'\\) instead of raw tokens as soon as you repeat; the gap is small at 2-4 epochs and large by 16.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "over-training",
      "title": "Inference-aware over-training",
      "blocks": [
        {
          "p": "Chinchilla minimizes <em>training</em> compute, but for a heavily used model most of the lifetime compute goes to <em>inference</em> (also a Lecture 9 point). The right objective is then the total, and over-training a smaller model can lower it:"
        },
        {
          "math": "C_{\\text{total}} \\approx \\underbrace{6 N D}_{\\text{train}} + \\underbrace{2 N D_{\\text{inf}}}_{\\text{inference}}"
        },
        {
          "p": "As expected inference volume \\(D_{\\text{inf}}\\) grows, the cost-optimal point shifts to <strong>smaller \\(N\\), larger \\(D\\)</strong> — you spend more training compute than necessary to get a cheaper-to-serve model at the same quality (Sardana &amp; Frankle 2023). Released models have moved in that direction:"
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
                "compute-optimal baseline"
              ],
              [
                "Llama 2 70B",
                "≈ 29",
                "mild over-train"
              ],
              [
                "Llama 3 70B",
                "≈ 214",
                "15T tokens"
              ],
              [
                "Llama 3 8B",
                "≈ 1875",
                "15T tokens — ~94× Chinchilla's ratio"
              ]
            ]
          }
        },
        {
          "callout": "<strong>Llama-3 8B on 15T tokens is an extreme case</strong>: ~1875 tokens/param vs Chinchilla's 20. That is far from optimal for training compute but reasonable for deployment, because a small model that is served heavily earns the extra pretraining back at inference time. The more usage you expect, the further past 20 it pays to go.",
          "kind": "insight"
        },
        {
          "p": "MiniCPM makes a separate argument. Its joint fit puts even the <em>training</em>-compute optimum near 192 tokens/param on average for its own setup, and it reads Llama 2's curves as implying roughly 70-100. So 20:1 is neither a deployment optimum nor a universal training optimum: it depends on the architecture, data, and schedule behind the fit."
        },
        {
          "callout": "When you report a model as “Chinchilla-optimal” or “over-trained,” state the objective. 20:1 is Chinchilla's estimate of what minimizes training FLOPs for a target loss; if you care about serving cost or on-device size, the optimum is a much higher ratio and depends on your inference forecast.",
          "kind": "note"
        },
        {
          "callout": "<strong>Spring 2026 evolution:</strong> S2026 adds optimizer scaling with <strong>Muon</strong>, which orthogonalizes the momentum matrix (\\(B_t = USV^\\top \\mapsto UV^\\top\\)) via ~5 Newton–Schulz matmul iterations on 2-D hidden weights (keeping AdamW for embeddings, readout, norm gains, and biases). Muon belongs to the matrix-preconditioner family alongside <strong>Shampoo</strong> (Kronecker factors \\(L_t, R_t\\)) and <strong>SOAP</strong> (Adam in Shampoo's eigenbasis), but drops persistent second-order buffers for lower memory and matmul-native GPU speed. S2026 cites <strong>Kimi K2</strong> for Muon at scale and MoE sparsity (\\(s = E/k = 48\\)), adds StepFun's empirical HP laws (\\(B^* = 0.58\\,D^{0.571}\\), \\(\\eta^* = 1.79\\,N^{-0.713}D^{0.307}\\), positive \\(D\\) exponent because \\(B^*\\) co-scales), and stresses comparing optimizers across both \\(C\\) and \\(D/N\\).",
          "kind": "connection",
          "title": "Spring 2026 update"
        }
      ]
    }
  ],
  "takeaways": [
    "<strong>μP width invariants:</strong> enforcing \\(\\Theta(1)\\) init activations and \\(\\Theta(1)\\) one-step activation updates yields init var \\(\\frac{1}{n_{l-1}}\\min(1, \\frac{n_l}{n_{l-1}})\\), \\(\\eta^{\\text{SGD}} \\propto n_l/n_{l-1}\\), and \\(\\eta^{\\text{Adam}} \\propto 1/n_{l-1}\\) — making the optimal base LR width-invariant (μTransfer).",
    "<strong>Why SP drifts:</strong> standard \\(\\Theta(1)\\) Adam hidden LRs cause per-step activation changes to grow as \\(\\eta\\cdot\\text{width}\\); μP prevents blow-up by scaling hidden/readout Adam LRs as \\(1/\\text{width}\\) and shrinking readout variance to \\(1/\\text{width}^2\\) (or multiplying logits by \\(1/\\text{width}\\)).",
    "<strong>μP failure boundaries:</strong> transfer survives SwiGLU, batch-size changes, and zero-query init, but breaks under learnable RMSNorm gains, sign-based optimizers (Lion), and strong decoupled weight decay (0.1).",
    "<strong>Critical batch size:</strong> McCandlish's hyperbola \\((S/S_{\\min}-1)(E/E_{\\min}-1)=1\\) puts the knee at \\(B_{\\mathrm{crit}} = E_{\\min}/S_{\\min}\\) (2&times; min steps and examples), rising as loss falls and gradient noise dominates signal.",
    "<strong>WSD schedules:</strong> branching short ~10% decay tails off one constant-LR trunk reduces Chinchilla sweep compute from \\(O(n^2)\\) toward \\(O(n)\\) at parity with cosine, while providing a natural cooldown slot for high-quality data.",
    "<strong>Data-constrained scaling (Muennighoff 2023):</strong> up to ~4 epochs matches ~93% of fresh tokens, but effective data \\(D' = U_D + U_D R_D^*(1 - e^{-R_D/R_D^*})\\) (\\(R_D^* \\approx 15.4\\)) saturates at \\(\\approx 16.4\\,U_D\\); scale-aware filtering must loosen as budgets grow.",
    "<strong>Inference-aware over-training:</strong> minimizing total compute \\(6ND + 2ND_{\\text{inf}}\\) shifts the optimum to smaller \\(N\\) and larger \\(D\\) (e.g., Llama 3 8B at 1,875 tokens/param, ~94&times; Chinchilla's 20:1)."
  ],
  "references": [
    {
      "label": "CS336 Lecture 11 slides — Scaling details (Tatsu Hashimoto)",
      "url": "https://github.com/stanford-cs336/spring2025-lectures/blob/00191bba00d6d64621dc46ccaed9122681413a24/nonexecutable/2025%20Lecture%2011%20-%20Scaling%20details.pdf"
    },
    {
      "label": "Yang et al. 2022 — Tensor Programs V: μTransfer (zero-shot HP transfer)",
      "url": "https://arxiv.org/abs/2203.03466"
    },
    {
      "label": "Lingle 2024 — An Empirical Study of μP Learning Rate Transfer (replication)",
      "url": "https://arxiv.org/abs/2404.05728"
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
      "label": "Hu et al. 2024 — MiniCPM (WSD + μP scaling)",
      "url": "https://arxiv.org/abs/2404.06395"
    },
    {
      "label": "DeepSeek LLM 2024 — Scaling open LMs with longtermism",
      "url": "https://arxiv.org/abs/2401.02954"
    },
    {
      "label": "Dey et al. 2023 — Cerebras-GPT (μP at scale)",
      "url": "https://arxiv.org/abs/2304.03208"
    },
    {
      "label": "Sardana & Frankle 2023 — Beyond Chinchilla-optimal: accounting for inference",
      "url": "https://arxiv.org/abs/2401.00448"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "muP",
      "q": "A team tunes the learning rate on a narrow proxy and reuses it on a model 16 times wider. Which property of μP justifies this?",
      "options": [
        "The training loss stays roughly constant as width grows",
        "The best learning rate stays roughly constant as width grows",
        "The best batch size stays roughly constant as data grows",
        "The best learning rate stays roughly constant as depth grows"
      ],
      "answer": 1,
      "explain": "μP rescales initialization and per-layer learning rates with width, so the best global setting carries over. Its guarantee is about width; depth is outside the basic theory."
    },
    {
      "id": 2,
      "section": "muP",
      "q": "Under standard parameterization with Adam, a learning rate tuned on a narrow model is too large for a much wider one. What goes wrong?",
      "options": [
        "Activations at initialization are too large",
        "Hidden-layer gradients vanish with width",
        "Adam's moment estimates fail to converge",
        "Each step changes the activations too much"
      ],
      "answer": 3,
      "explain": "Adam moves each weight by about the learning rate, and those moves add up over the fan-in, so the change in each activation grows with width. The standard \\(1/\\text{fan-in}\\) initialization already keeps the initial activations at \\(\\Theta(1)\\)."
    },
    {
      "id": 3,
      "section": "muP",
      "q": "The slides derive μP from two conditions. The first is that activations are \\(\\Theta(1)\\) at initialization. What is the second?",
      "options": [
        "One step changes the activations by \\(\\Theta(1)\\)",
        "One step changes each hidden weight by \\(\\Theta(1)\\)",
        "One step changes the gradient norm by \\(\\Theta(1)\\)",
        "One step changes the learning rate by \\(\\Theta(1)\\)"
      ],
      "answer": 0,
      "explain": "The second condition keeps feature learning at the same size for every width. It requires each hidden weight to move by much less, about \\(1/\\text{width}\\) under Adam, because many small moves add up in every activation."
    },
    {
      "id": 4,
      "section": "muP",
      "q": "With Adam under μP, a hidden layer's learning rate is 0.008 at width 256. What does it become at width 4,096?",
      "options": [
        "0.0005",
        "0.0020",
        "0.0080",
        "0.1280"
      ],
      "answer": 0,
      "explain": "The hidden-layer rate scales as 1/width. Width grows 16-fold, so the rate is 0.008 / 16 = 0.0005. Leaving it at 0.008 is standard parameterization, and 0.002 would be \\(1/\\sqrt{\\text{width}}\\) scaling."
    },
    {
      "id": 5,
      "section": "muP",
      "q": "In the replication study cited in the slides, which change broke learning-rate transfer under μP?",
      "options": [
        "SwiGLU nonlinearity",
        "A larger batch size",
        "Learnable RMSNorm gains",
        "Zero-initialized queries"
      ],
      "answer": 2,
      "explain": "Transfer survived changes of nonlinearity, batch size, and query initialization. It failed with learnable RMSNorm gains, a sign-based optimizer, and strong weight decay. Removing the gains costs little."
    },
    {
      "id": 6,
      "section": "Batch",
      "q": "In McCandlish et al.'s model, \\((S/S_{\\min} - 1)(E/E_{\\min} - 1) = 1\\), where \\(S\\) is optimizer steps and \\(E\\) is examples processed. What does training at exactly \\(B_{\\mathrm{crit}} = E_{\\min}/S_{\\min}\\) cost?",
      "options": [
        "Twice the minimum steps and examples",
        "Minimum steps, twice the examples",
        "Minimum examples, twice the steps",
        "The minimum steps and examples"
      ],
      "answer": 0,
      "explain": "At the critical batch size \\(E/S = E_{\\min}/S_{\\min}\\), so both ratios are equal and each must be 2. Neither minimum is reached exactly: steps approach theirs with very large batches, and examples approach theirs with very small ones."
    },
    {
      "id": 7,
      "section": "Batch",
      "q": "The critical batch size rises as the training loss falls. What explains this?",
      "options": [
        "Gradient noise shrinks relative to the gradient",
        "The best learning rate grows as loss falls",
        "The data loader repeats examples more often",
        "Gradient noise grows relative to the gradient"
      ],
      "answer": 3,
      "explain": "Late in training the true gradient is small, so the per-example noise dominates and averaging over more examples still pays off. If the noise shrank relative to the gradient, small batches would be enough."
    },
    {
      "id": 8,
      "section": "WSD",
      "q": "You read the loss at 50B tokens from a cosine run scheduled for 100B. Why does it overstate the loss of a run scheduled for 50B?",
      "options": [
        "Its data has not been fully shuffled by 50B tokens",
        "Its learning rate is still high at 50B, not yet decayed",
        "Its warmup phase is still in progress at 50B tokens",
        "Its batch size has not reached the maximum by 50B"
      ],
      "answer": 1,
      "explain": "Much of the loss drop comes while the learning rate decays, and halfway through a cosine schedule it is still at about half its peak. A fair data point needs a schedule that ends at that budget, so each cosine budget needs its own run."
    },
    {
      "id": 9,
      "section": "WSD",
      "q": "You need losses at budgets of 20B, 40B, 60B, 80B, and 100B tokens for one model size. Separate cosine runs cost 300B tokens. With WSD, one long run is branched so that the last 10% of each budget is decay. What is the total cost?",
      "options": [
        "30B tokens",
        "90B tokens",
        "120B tokens",
        "270B tokens"
      ],
      "answer": 2,
      "explain": "The shared constant-rate run goes to 90B, where the last branch starts. The five decays add 2 + 4 + 6 + 8 + 10 = 30B, for 120B in total. Counting only the decays or only the shared run misses part of the bill."
    },
    {
      "id": 10,
      "section": "Data",
      "q": "A lab has 1T unique tokens and trains for 4 epochs. Under Muennighoff et al.'s fit, about how many fresh tokens is that worth?",
      "options": [
        "About 1.0T",
        "About 1.6T",
        "About 2.5T",
        "About 3.7T"
      ],
      "answer": 3,
      "explain": "With \\(R_D = 3\\) repetitions and \\(R_D^{*} \\approx 15.4\\), \\(D' = 1 + 15.4\\,(1 - e^{-3/15.4}) \\approx 3.7\\)T, or 93% of the value of 4T fresh tokens. This is the basis of the rule that about 4 epochs cost little."
    },
    {
      "id": 11,
      "section": "Data",
      "q": "In \\(D' = U_D + U_D R_D^{*}(1 - e^{-R_D/R_D^{*}})\\) with \\(R_D^{*} \\approx 15.4\\), how large can the effective data from 100B unique tokens get as training continues?",
      "options": [
        "About 0.10T tokens",
        "About 0.40T tokens",
        "About 1.64T tokens",
        "Arbitrarily large"
      ],
      "answer": 2,
      "explain": "As \\(R_D \\to \\infty\\) the exponential vanishes and \\(D' \\to U_D(1 + R_D^{*}) = 16.4 \\times 100\\)B. Four epochs is roughly where repetition stops being nearly free, not where effective data stops growing."
    },
    {
      "id": 12,
      "section": "Data",
      "q": "A corpus is filtered so strictly that a small budget uses it up in one epoch. The token budget then grows 20-fold. What does scale-aware data selection recommend?",
      "options": [
        "Loosen the filter, since repeated data loses value",
        "Tighten the filter, since larger models amplify bad data",
        "Keep the filter, since the best mixture is independent of scale",
        "Drop the filter, since quality stops mattering at large scale"
      ],
      "answer": 0,
      "explain": "Twenty epochs on the small clean set are worth much less than 20 fresh epochs of data, so somewhat lower-quality unique tokens become the better choice. Quality still matters; what moves with compute is the balance between quality and quantity."
    },
    {
      "id": 13,
      "section": "Over-train",
      "q": "Llama 3 8B was trained on about 15T tokens. By what factor does its tokens-per-parameter ratio exceed Chinchilla's 20?",
      "options": [
        "About 9×",
        "About 94×",
        "About 750×",
        "About 1,875×"
      ],
      "answer": 1,
      "explain": "15T / 8B is 1,875 tokens per parameter, and 1,875 / 20 is about 94. The ratio makes sense if the model will be served heavily, since a small model is cheaper on every served token."
    },
    {
      "id": 14,
      "section": "Over-train",
      "q": "Total cost is roughly \\(6ND + 2ND_{\\text{inf}}\\) for \\(N\\) parameters, \\(D\\) training tokens, and \\(D_{\\text{inf}}\\) served tokens. If \\(D_{\\text{inf}}\\) rises tenfold at a fixed quality target, how does the cheapest choice change?",
      "options": [
        "A larger model trained on fewer tokens",
        "A smaller model trained on more tokens",
        "A smaller model trained on fewer tokens",
        "The same model trained on more tokens"
      ],
      "answer": 1,
      "explain": "Serving cost is proportional to \\(N\\), so more traffic favors a smaller model. To keep the same quality, that model needs more training tokens; cutting both would miss the target."
    },
    {
      "id": 15,
      "section": "Practice",
      "q": "How did DeepSeek LLM choose the batch size and learning rate for its large runs?",
      "options": [
        "It tuned both on a narrow proxy and used μP",
        "It reused the values published for Chinchilla",
        "It derived both from the gradient noise scale",
        "It fitted both as power laws of training compute"
      ],
      "answer": 3,
      "explain": "DeepSeek ran batch and learning-rate grids on small models, kept the near-optimal settings, and extrapolated \\(B_{\\text{opt}} \\propto C^{0.33}\\) and \\(\\eta_{\\text{opt}} \\propto C^{-0.125}\\). Tuning a narrow proxy and transferring with μP is Cerebras-GPT's route."
    }
  ]
});
