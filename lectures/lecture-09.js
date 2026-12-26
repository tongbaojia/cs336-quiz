/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 9,
  "estMinutes": 20,
  "topics": [
    "power laws",
    "Chinchilla",
    "IsoFLOP",
    "compute-optimal",
    "6ND"
  ],
  "overview": "Given 10,000 H100s for a month, tuning architecture, optimizer, and token-to-parameter ratios directly at full scale is unaffordable. Scaling laws convert that irreversible bet into a regression: fit power laws on cheap small runs, validate held-out extrapolation, and allocate compute via <strong>C &approx; 6ND</strong>, IsoFLOP profiles, and Chinchilla's <strong>D* &approx; 20N*</strong> optimum.",
  "sections": [
    {
      "id": "why-scale",
      "title": "Why scaling laws exist",
      "blocks": [
        {
          "p": "The motivating scenario: someone hands you a 10k-H100 month and asks for a good open LM. Infra (A2) and data (A4) you can build — but the single biggest lever is <em>which model</em> to run. Wide or deep? How many heads? Adam or SGD? The old answer is to tune on big models (unaffordable); the new answer is to <strong>tune on small models and extrapolate</strong>."
        },
        {
          "callout": "A scaling law is a simple, <em>predictive</em> rule for how loss falls as you spend more of a resource. Its value is economic: you fit it from a handful of cheap runs and use it to derisk a single $10M run you can only do once.",
          "kind": "key"
        },
        {
          "h": "The design procedure"
        },
        {
          "p": "Nearly every use of scaling laws in this lecture is the same three-step recipe — it converts an irreversible bet into a regression:"
        },
        {
          "list": [
            "Train a few small models that vary the one knob you care about (optimizer, architecture, N, D).",
            "Fit a scaling law to the resulting loss-vs-resource curve.",
            "Read off the optimal choice at the target scale from the fitted law."
          ],
          "ordered": true
        },
        {
          "callout": "This is how you answer <em>Transformer vs LSTM</em> or <em>Adam vs SGD</em> without spending tens of millions: you don't need to win at scale, you need the scaling <em>curve</em> with the better slope/offset. Hestness 2017 already showed loss is predictable across MT, speech, and LM.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "data-scaling",
      "title": "Data scaling and why it's a power law",
      "blocks": [
        {
          "p": "The empirical observation (Kaplan+ 2020): test loss vs dataset size is <strong>linear on a log–log plot</strong> — i.e. a power law, or “scale-free.” The cleanest functional form adds an irreducible floor:"
        },
        {
          "math": "L(X) = L_{\\infty} + \\left(\\frac{X_0}{X}\\right)^{\\alpha}"
        },
        {
          "p": "Here \\(X\\) is the resource (data \\(D\\), params \\(N\\), or compute \\(C\\)), \\(\\alpha\\) is the scaling exponent (the log–log slope), and \\(L_{\\infty}\\) is the <strong>irreducible loss</strong> — the entropy of the data the model can never beat. The floor flattens the log–log curve as you approach it: the local slope is \\(-\\alpha\\,(L-L_{\\infty})/L\\). A pure power-law fit near the floor therefore understates \\(\\alpha\\), and one fitted far above the floor and then extrapolated predicts a loss that is too low."
        },
        {
          "chart": "lossfloor"
        },
        {
          "h": "Why a power law? Estimation error decays polynomially"
        },
        {
          "p": "The conceptual anchor: error from finite samples decays like \\(1/n^{\\alpha}\\). The toy case is estimating a mean from \\(n\\) Gaussian samples:"
        },
        {
          "math": "\\mathbb{E}\\big[(\\hat{\\mu}-\\mu)^2\\big] = \\frac{\\sigma^2}{n} \\quad\\Longrightarrow\\quad \\log \\mathrm{Error} = -\\log n + 2\\log\\sigma"
        },
        {
          "p": "That is already a scaling law with slope \\(-1\\). Most classical parametric estimators (regression, etc.) share this \\(1/n\\) rate. Measured neural exponents are <em>much shallower</em> &mdash; about \\(-0.13\\) for machine translation, \\(-0.3\\) for speech (Hestness+ 2017), and in Kaplan+ 2020 language modeling \\(\\alpha_D \\approx 0.095\\) (data), \\(\\alpha_N \\approx 0.076\\) (non-embedding params), and \\(\\alpha_C \\approx 0.050\\) (compute)."
        },
        {
          "p": "The flexibility story: a nonparametric estimator tiling \\(d\\)-dimensional input space gives roughly \\(\\mathrm{Error} \\approx n^{-1/d}\\), i.e. slope \\(-1/d\\). (That is the lecture's informal version; the textbook squared-error rate for Lipschitz functions is \\(n^{-2/(d+2)}\\). Both flatten as \\(d\\) grows.) Bahri+ 2021 argues the small neural exponent reflects the data's <strong>intrinsic dimension</strong> — though intrinsic-dimension estimators are sketchy, so treat this as intuition, not proof."
        },
        {
          "callout": "Composition shifts the <em>offset</em>, not the slope. Distribution-shift scaling laws (e.g. Hashimoto 2021) find that changing the data mix mostly moves the intercept while the exponent stays put. If the lines stay parallel, the mix that wins on small runs also wins on large ones, so you can choose it cheaply.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "engineering",
      "title": "Scaling laws for model engineering",
      "blocks": [
        {
          "p": "Before the data-vs-model question, the classic Kaplan paper used scaling laws to settle architecture and optimizer choices — predicting the big-model winner from small-model curves. The surprising payoff: many design decisions are <em>predictable before training</em>."
        },
        {
          "table": {
            "head": [
              "Decision",
              "Scaling-law finding"
            ],
            "rows": [
              [
                "Transformer vs LSTM",
                "At equal non-embedding parameters, Transformers reach lower loss at every size Kaplan et al. plot; LSTMs keep up on the first tokens of the context but not on later ones"
              ],
              [
                "Adam vs SGD",
                "similar slopes, but Adam has the better offset (Hestness 2017, recurrent nets, pre-Transformer)"
              ],
              [
                "Depth vs width",
                "1→2 layers matters hugely; beyond that, aspect ratio is a weak knob — width/depth are largely interchangeable at fixed N"
              ],
              [
                "Batch size",
                "strong diminishing returns past a critical batch size"
              ]
            ]
          }
        },
        {
          "callout": "Not all parameters scale alike. <strong>Embedding</strong> parameters behave differently from the rest, so count non-embedding params when you fit \\(L(N)\\) — mixing them in distorts the exponent (and matters again for MoE).",
          "kind": "pitfall"
        },
        {
          "h": "Critical batch size"
        },
        {
          "p": "Batch size has strong diminishing returns. McCandlish et al. (2018) model the steps-vs-examples trade-off for a target loss with a normalized hyperbola, placing the knee at the <strong>critical batch size</strong> \\(B_{\\text{crit}}\\):"
        },
        {
          "math": "\\left(\\frac{S}{S_{\\min}} - 1\\right)\\left(\\frac{E}{E_{\\min}} - 1\\right) = 1, \\qquad B_{\\text{crit}} = \\frac{E_{\\min}}{S_{\\min}} \\approx \\frac{\\mathrm{tr}(\\mathrm{Cov}[g])}{\\|\\mathbb{E}[g]\\|_2^2}"
        },
        {
          "p": "Running at \\(B = B_{\\text{crit}}\\) costs \\(2\\times\\) the minimum steps \\(S_{\\min}\\) and \\(2\\times\\) the minimum examples \\(E_{\\min}\\). Lower target loss yields a <em>larger</em> \\(B_{\\text{crit}}\\) &mdash; favorable for data parallelism, because larger, higher-quality runs sustain bigger batches. Lecture 11 derives this in full."
        },
        {
          "callout": "Reframe: scaling laws let you <em>pick the design</em> (optimizer, arch, sizes) on small models and the <em>resource split</em> (more data or bigger model) on the fitted surface — two different uses of the same machinery.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "compute-optimal",
      "title": "Compute-optimal: Kaplan vs Chinchilla",
      "blocks": [
        {
          "p": "The headline question: with a fixed compute budget, do you train a big undertrained model or a small well-trained one? The link that makes this answerable is the training-compute identity — every parameter costs about 2 FLOPs per token in the forward pass and 4 in the backward pass:"
        },
        {
          "math": "C \\approx 6ND"
        },
        {
          "p": "Joint data–model fits (Rosenfeld+ 2020: \\(\\mathrm{Error} = N^{-\\alpha} + D^{-\\beta} + \\text{const}\\); Kaplan's variant) describe loss over the \\((N, D)\\) grid. Substituting \\(D = C/6N\\) and minimizing over \\(N\\) at fixed \\(C\\) gives a compute-optimal frontier:"
        },
        {
          "math": "N^{*} \\propto C^{a}, \\quad D^{*} \\propto C^{b}, \\qquad a \\approx b \\approx 0.5 \\;\\Rightarrow\\; D^{*}/N^{*} \\approx \\text{const}"
        },
        {
          "p": "Kaplan+ 2020 and Hoffmann+ 2022 (Chinchilla) disagreed on the exponents. Kaplan recommended pouring compute mostly into <strong>model size</strong> (\\(a\\approx0.73\\)); Chinchilla showed you should grow \\(N\\) and \\(D\\) <strong>together</strong> (\\(a\\approx b\\approx0.5\\)). Kaplan systematically <em>under-weighted data</em> and led to models too big for their token budgets."
        },
        {
          "table": {
            "head": [
              "Quantity",
              "Kaplan 2020",
              "Chinchilla 2022"
            ],
            "rows": [
              [
                "Parameter / FLOP count",
                "Non-embedding params \\(N_{\\text{non-emb}}\\) (excludes input &amp; output head)",
                "Total params \\(N\\) (includes embeddings &amp; output head)"
              ],
              [
                "Model-size exponent a",
                "≈ 0.73",
                "≈ 0.50"
              ],
              [
                "Data exponent b",
                "≈ 0.27",
                "≈ 0.50"
              ],
              [
                "Recommendation",
                "mostly bigger models",
                "grow N and D together"
              ]
            ]
          }
        },
        {
          "chart": "recipes"
        },
        {
          "callout": "Why they disagreed is itself debated. Hoffmann et al. point to the <strong>learning-rate schedule</strong>: Kaplan used one cosine length for all runs, so losses read off early were measured before the LR had decayed, which undersells short runs. Porian+ 2024 re-ran the comparison and found decay matters little. They trace the gap to three other choices: leaving the output layer out of the compute count, a warmup too long for small models, and one batch size and learning rate for every model size. The 2026 slides adopt that account.",
          "kind": "pitfall"
        },
        {
          "callout": "Because \\(C \\approx 6ND\\) and both \\(N^{*}, D^{*} \\propto C^{0.5}\\), the optimal tokens-per-parameter ratio is <em>roughly independent of scale</em>. Equal exponents only tell you the ratio is constant; its value, about 20, comes from the measured prefactors and depends on data and architecture.",
          "kind": "key"
        }
      ]
    },
    {
      "id": "three-methods",
      "title": "Chinchilla's three estimation methods",
      "blocks": [
        {
          "p": "Chinchilla fits the same compute-optimal frontier three ways. Approach 1 (\\(a=0.50, b=0.50\\)) and Approach 2 (\\(a=0.49, b=0.51\\)) agree closely; Approach 3 as originally published drifted (\\(a=0.45, b=0.55\\)) &mdash; a useful lesson in how fragile parametric fits are."
        },
        {
          "h": "Method 1 — minimum over training curves"
        },
        {
          "p": "Overlay every training run's loss-vs-compute curve; the <strong>lower envelope</strong> (the min over all runs at each FLOP count) is itself a power law. This mirrors Kaplan's FLOPs figure and needs no parametric model — just the frontier of what you've already trained."
        },
        {
          "h": "Method 2 — IsoFLOP profiles"
        },
        {
          "p": "Pick several fixed FLOP budgets (IsoFLOP slices). Within a slice, \\(C\\) is constant, so choosing \\(N\\) fixes \\(D = C/6N\\) — you slide along a parameters-vs-tokens tradeoff. Plot final loss vs \\(N\\) and each slice is a <strong>convex “U”</strong>: too-small \\(N\\) underfits; too-large \\(N\\) starves on tokens. The bottom of each U is the compute-optimal \\(N\\) for that budget; connecting the minima across budgets traces \\(N^{*}\\propto C^{a}\\) and \\(D^{*}\\propto C^{b}\\)."
        },
        {
          "callout": "IsoFLOP is the easiest method to repeat: it needs only a grid of runs per budget, and each minimum is interpolated from runs on both sides of it, not extrapolated. The lectures show it applied to diffusion models (Gulrajani+ 2023) and, in 2026, to MoEs (Abnar+ 2025). When in doubt, profile IsoFLOPs.",
          "kind": "insight"
        },
        {
          "h": "Method 3 — parametric joint fit"
        },
        {
          "p": "Train a grid over \\((N, D)\\) and least-squares fit the full surface, e.g."
        },
        {
          "math": "L(N, D) = E + \\frac{A}{N^{\\alpha}} + \\frac{B}{D^{\\beta}}"
        },
        {
          "p": "Chinchilla published \\(E\\approx1.69\\), \\(A\\approx406.4\\), \\(B\\approx410.7\\), \\(\\alpha\\approx0.34\\), \\(\\beta\\approx0.28\\). Minimizing over \\(N\\) at fixed \\(C=6ND\\) gives \\(a = \\beta/(\\alpha+\\beta) \\approx 0.45\\) and \\(b = \\alpha/(\\alpha+\\beta) \\approx 0.55\\) (Hoffmann et al.'s Table 2 prints \\(0.46 / 0.54\\) from unrounded exponents)."
        },
        {
          "callout": "Besiroglu+ 2024 reconstructed Chinchilla's data points from the paper's plots and found that the published Method 3 parameters fit them poorly, with implausibly narrow confidence intervals. The optimizer had stopped early because the Huber loss was averaged over runs instead of summed. Their refit (\\(\\alpha\\approx0.35, \\beta\\approx0.37\\)) gives \\(a \\approx 0.51, b \\approx 0.49\\) instead of \\(0.45 / 0.55\\), reconciling Method 3 with Methods 1 and 2.",
          "kind": "pitfall"
        },
        {
          "chart": "isoflop"
        }
      ]
    },
    {
      "id": "pitfalls",
      "title": "Where scaling laws bite back",
      "blocks": [
        {
          "p": "Scaling laws are predictions, and predictions extrapolate. Three failure modes matter in practice."
        },
        {
          "p": "<strong>Train-optimal is not deployment-optimal.</strong> Chinchilla minimizes loss per unit of <em>training</em> compute, but a widely used model spends most of its lifetime compute on <em>inference</em>. So in practice you deliberately over-train small models past 20 tokens/param to get a cheaper-to-serve model — the more usage you expect, the further you push:"
        },
        {
          "table": {
            "head": [
              "Model",
              "Tokens / param"
            ],
            "rows": [
              [
                "GPT-3 (175B)",
                "≈ 2"
              ],
              [
                "Chinchilla (70B)",
                "20"
              ],
              [
                "LLaMA 65B",
                "≈ 22"
              ],
              [
                "Llama 2 70B",
                "≈ 29"
              ],
              [
                "Mistral 7B",
                "≈ 110"
              ],
              [
                "Llama 3 70B",
                "≈ 215"
              ]
            ]
          }
        },
        {
          "callout": "<strong>Extrapolation and single-epoch assumptions.</strong> Standard scaling laws assume fresh tokens every step (one epoch). Under data repetition the curve bends — repeated tokens are worth less, so a law fit on unique data predicts a lower loss than you will get. And upstream loss being predictable does <em>not</em> mean downstream task accuracy is: Tay+ 2023 shows downstream metrics can scale very differently from perplexity.",
          "kind": "pitfall"
        },
        {
          "p": "<strong>More is different.</strong> A conclusion drawn at 100M params (which optimizer, which architecture, the FLOP split between attention and MLP) can flip at 100B. The fitted slope is only credible inside — and slightly beyond — the range you actually measured."
        },
        {
          "callout": "Practical hygiene: fit on at least a decade of scale, always include \\(L_{\\infty}\\), hold out the largest run to validate the extrapolation, and re-fit when you change data mix, schedule, or epoch count.",
          "kind": "note"
        }
      ]
    }
  ],
  "takeaways": [
    "Scaling laws turn an irreversible large run into a controlled regression: train across orders of magnitude at small scale, fit power laws, and validate on held-out scale before committing compute.",
    "Loss follows \\(L(X)=L_{\\infty}+(X_0/X)^{\\alpha}\\); local log&ndash;log slope is \\(-\\alpha(L-L_{\\infty})/L\\), so omitting the irreducible floor \\(L_{\\infty}\\) understates \\(\\alpha\\) near the floor and over-predicts gains upon extrapolation.",
    "Classical parametric estimation decays as \\(n^{-1}\\); neural LM exponents are much shallower (\\(\\alpha_D\\approx0.095, \\alpha_N\\approx0.076, \\alpha_C\\approx0.050\\)), qualitatively matching nonparametric \\(n^{-1/d}\\) rates on high intrinsic dimension (Bahri+ 2021).",
    "Under \\(C\\approx6ND\\), Kaplan (non-embedding \\(N\\)) found \\(N^*\\propto C^{0.73}, D^*\\propto C^{0.27}\\); Chinchilla (total \\(N\\)) found \\(a\\approx b\\approx0.50\\) and \\(D^*\\approx20N^*\\). Porian+ 2024 trace the gap mainly to output-layer FLOPs, long small-model warmup, and untuned batch/LR rather than cosine decay.",
    "Chinchilla's Approaches 1 (lower envelope, \\(a=0.50\\)) and 2 (IsoFLOP, \\(a=0.49\\)) are robust; Approach 3's parametric fit (\\(E+AN^{-\\alpha}+BD^{-\\beta}\\)) originally drifted to \\(a=0.45\\) from early optimizer stopping, reconciled to \\(a\\approx0.51\\) by Besiroglu+ 2024.",
    "Train-optimal &ne; deployment-optimal: when lifetime inference dominates training, over-train smaller models far past 20 tokens/param (e.g., Llama 3 70B at ~215), and account for diminishing returns past ~4 epochs of data repetition."
  ],
  "references": [
    {
      "label": "CS336 Lecture 9 slides — Scaling laws basics (Tatsu Hashimoto)",
      "url": "https://github.com/stanford-cs336/spring2025-lectures/blob/fb79eb018fa047bf99c4c785dcbbd62fff361e54/nonexecutable/2025%20Lecture%209%20-%20Scaling%20laws%20basics.pdf"
    },
    {
      "label": "Kaplan et al. 2020 — Scaling laws for neural LMs",
      "url": "https://arxiv.org/abs/2001.08361"
    },
    {
      "label": "Hoffmann et al. 2022 — Training compute-optimal LLMs (Chinchilla)",
      "url": "https://arxiv.org/abs/2203.15556"
    },
    {
      "label": "Hestness et al. 2017 — Deep learning scaling is predictable, empirically",
      "url": "https://arxiv.org/abs/1712.00409"
    },
    {
      "label": "Rosenfeld et al. 2020 — A constructive prediction of error across scales",
      "url": "https://arxiv.org/abs/1909.12673"
    },
    {
      "label": "Bahri et al. 2021 — Explaining neural scaling laws",
      "url": "https://arxiv.org/abs/2102.06701"
    },
    {
      "label": "Besiroglu et al. 2024 — Chinchilla scaling: a replication attempt",
      "url": "https://arxiv.org/abs/2404.10102"
    },
    {
      "label": "Porian et al. 2024 — Resolving discrepancies in compute-optimal scaling of language models",
      "url": "https://arxiv.org/abs/2406.19146"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Why",
      "q": "On small runs, optimizer A has lower loss at every size tested. Both fitted log–log lines are straight, but B's is steeper. What do the fits predict?",
      "options": [
        "A keeps the same relative lead at larger scales.",
        "A's relative lead keeps growing at larger scales.",
        "B overtakes A at some larger scale and stays ahead.",
        "B closes in on A but levels off above it."
      ],
      "answer": 2,
      "explain": "Two straight lines with different slopes must cross, and past the crossing the steeper one is lower. This is why the recipe compares fitted curves and not just the small-run losses. A constant relative lead would need equal slopes."
    },
    {
      "id": 2,
      "section": "Data",
      "q": "Excess loss \\(L-L_{\\infty}\\) against tokens is a straight log–log line of slope \\(-0.1\\). What does \\(10\\times\\) more data do to the excess loss?",
      "options": [
        "cuts it by about 21%",
        "cuts it by about 10%",
        "cuts it by about 90%",
        "cuts it by about 0.1"
      ],
      "answer": 0,
      "explain": "\\(10^{-0.1} \\approx 0.79\\), a 21% cut. A 90% cut would need the classical slope of \\(-1\\)."
    },
    {
      "id": 3,
      "section": "Data",
      "q": "The truth is \\(L = L_{\\infty} + (X_0/X)^{\\alpha}\\), but you fit a pure power law, with no floor, to points near the floor. What happens to the fitted exponent?",
      "options": [
        "It matches \\(\\alpha\\), as the offset absorbs the floor.",
        "It is above \\(\\alpha\\), as the floor steepens the curve.",
        "It is below \\(\\alpha\\), as the floor adds noise to the loss.",
        "It is below \\(\\alpha\\), as the floor flattens the curve."
      ],
      "answer": 3,
      "explain": "The local log–log slope is \\(-\\alpha(L-L_{\\infty})/L\\), which shrinks toward zero as \\(L\\) approaches the floor. An offset cannot absorb this, because the floor adds to the loss instead of multiplying it."
    },
    {
      "id": 4,
      "section": "Data",
      "q": "Estimating a mean gives a log–log slope of \\(-1\\), but language models scale at about \\(-0.1\\). Which explanation does the lecture offer?",
      "options": [
        "Nearby tokens are correlated, so each one adds little information.",
        "Flexible learners converge at rates that slow with data dimension.",
        "Larger models reach their irreducible loss after fewer samples.",
        "Minibatch gradients add noise that more data does not remove."
      ],
      "answer": 1,
      "explain": "A nonparametric learner that tiles \\(d\\) dimensions improves at roughly \\(n^{-1/d}\\), so a slope of \\(-0.1\\) looks like \\(d \\approx 10\\). Correlated tokens would shrink the effective \\(n\\) by a constant factor, which moves the offset, not the slope."
    },
    {
      "id": 5,
      "section": "Data",
      "q": "Data mixes A and B give parallel log–log loss lines. A needs half as many tokens as B to reach loss 3.0. What holds at loss 2.5?",
      "options": [
        "A needs less than half as many tokens.",
        "A needs more than half as many tokens.",
        "A saves the same number of tokens.",
        "A needs half as many tokens."
      ],
      "answer": 3,
      "explain": "Parallel lines are a fixed horizontal distance apart in log space, which is a fixed <em>ratio</em> of tokens. The absolute saving therefore grows. This is why a mix chosen on small runs can carry over to large ones."
    },
    {
      "id": 6,
      "section": "Compute",
      "q": "Roughly how many FLOPs does it take to train a 10B-parameter dense Transformer on 2T tokens?",
      "options": [
        "\\(1.2\\times10^{23}\\)",
        "\\(2\\times10^{22}\\)",
        "\\(4\\times10^{22}\\)",
        "\\(8\\times10^{22}\\)"
      ],
      "answer": 0,
      "explain": "\\(C \\approx 6ND = 6 \\cdot 10^{10} \\cdot 2\\times10^{12}\\). Counting only the forward pass (\\(2ND\\)) gives \\(4\\times10^{22}\\), and only the backward pass (\\(4ND\\)) gives \\(8\\times10^{22}\\)."
    },
    {
      "id": 7,
      "section": "Compute",
      "q": "Your compute budget grows \\(100\\times\\). Under Chinchilla's exponents, how should model size and training tokens change?",
      "options": [
        "\\(N\\) by \\(100\\times\\), \\(D\\) by \\(100\\times\\)",
        "\\(N\\) by \\(29\\times\\), \\(D\\) by \\(3.5\\times\\)",
        "\\(N\\) by \\(10\\times\\), \\(D\\) by \\(10\\times\\)",
        "\\(N\\) by \\(50\\times\\), \\(D\\) by \\(50\\times\\)"
      ],
      "answer": 2,
      "explain": "Both scale as \\(C^{0.5}\\), and \\(100^{0.5} = 10\\). The 29 and 3.5 come from Kaplan's exponents, 0.73 and 0.27. Growing both by \\(50\\times\\) would cost \\(2500\\times\\) the compute."
    },
    {
      "id": 8,
      "section": "Compute",
      "q": "Porian et al. (2024) corrected Kaplan's setup step by step. Which correction moved the compute-optimal exponent the least?",
      "options": [
        "counting the output layer's compute",
        "matching LR decay to each run's length",
        "shortening warmup for small models",
        "tuning batch size and LR per model size"
      ],
      "answer": 1,
      "explain": "Adding matched cosine decay moved the exponent only from about 0.60 to 0.57. Hoffmann et al. had named the LR schedule as a cause of the disagreement, so this result revised the usual story."
    },
    {
      "id": 9,
      "section": "Compute",
      "q": "You have \\(1.2\\times10^{24}\\) training FLOPs. Which run follows Chinchilla's rule of thumb and uses exactly this budget?",
      "options": [
        "245B parameters on 4.9T tokens",
        "447B parameters on 447B tokens",
        "10B parameters on 20T tokens",
        "100B parameters on 2T tokens"
      ],
      "answer": 3,
      "explain": "With \\(D = 20N\\), \\(C = 120N^2\\), so \\(N = \\sqrt{10^{22}} = 10^{11}\\). The 245B run keeps the ratio of 20 but drops the factor of 6. The 447B and 10B runs fit the budget at the wrong ratio."
    },
    {
      "id": 10,
      "section": "Methods",
      "q": "Many models' training curves are overlaid as loss against compute. What does Chinchilla's Method 1 take from the plot?",
      "options": [
        "the lowest loss that any run has at each compute level",
        "the final loss that each run reaches at its full budget",
        "the average loss across all runs at each compute level",
        "the loss of the largest model at each compute level"
      ],
      "answer": 0,
      "explain": "Method 1 fits a power law to the lower envelope, so points partway through a run count too. Comparing models trained to a common fixed budget is the idea behind Method 2."
    },
    {
      "id": 11,
      "section": "Methods",
      "q": "On an IsoFLOP curve, why does loss rise again to the right of the minimum, where models are larger?",
      "options": [
        "They overfit the tokens they are trained on.",
        "They need more FLOPs than the budget allows.",
        "They are left with too few tokens to train on.",
        "They have too little capacity for the data."
      ],
      "answer": 2,
      "explain": "At fixed \\(C\\), \\(D = C/6N\\), so a larger model sees fewer tokens. Every point on the curve uses the same budget. Too little capacity explains the left side of the curve."
    },
    {
      "id": 12,
      "section": "Methods",
      "q": "Chinchilla's published Method 3 fit disagreed with Methods 1 and 2. What did Besiroglu et al. (2024) find to be the cause?",
      "options": [
        "The fitted formula left out an irreducible loss term.",
        "The optimizer stopped before the fit had converged.",
        "The formula was too simple to describe the runs.",
        "The runs covered too narrow a range of model sizes."
      ],
      "answer": 1,
      "explain": "Refitting the same formula to data reconstructed from the paper's plots gave \\(a \\approx 0.51\\) instead of 0.45, in line with the other methods. So neither the formula nor the range of runs was to blame, and the formula does include the floor \\(E\\)."
    },
    {
      "id": 13,
      "section": "Pitfalls",
      "q": "A model will generate far more tokens than it was trained on. To reach the same loss at lower lifetime cost, what should replace the compute-optimal design?",
      "options": [
        "a larger model with fewer tokens per parameter",
        "a larger model with the same tokens per parameter",
        "a smaller model with the same tokens per parameter",
        "a smaller model with more tokens per parameter"
      ],
      "answer": 3,
      "explain": "Extra training compute is paid once, while a smaller model saves on every generated token. Llama 3 70B, at about 215 tokens per parameter, sits far past 20. A smaller model at the same ratio would not reach the same loss."
    },
    {
      "id": 14,
      "section": "Pitfalls",
      "q": "You fit a data-scaling law on fresh tokens, then set \\(D\\) to all tokens processed in a run that repeats its corpus 10 times. How will the prediction err?",
      "options": [
        "It will be too optimistic about the loss.",
        "It will be too pessimistic about the loss.",
        "It will be right, since \\(D\\) counts every pass.",
        "It will be right until the second epoch starts."
      ],
      "answer": 0,
      "explain": "Repeated tokens teach less than fresh ones, so the run ends at a higher loss than the law predicts. The fix is to replace \\(D\\) with a smaller effective token count (Muennighoff et al. 2023)."
    },
    {
      "id": 15,
      "section": "Engineering",
      "q": "Kaplan et al. fit \\(L(N)\\) on non-embedding parameters only. Why leave the embeddings out?",
      "options": [
        "They receive gradients only for tokens present in the batch.",
        "They cost more FLOPs per token than other parameters do.",
        "They do not lower the loss the way other parameters do.",
        "They are counted twice when tied to the output layer."
      ],
      "answer": 2,
      "explain": "Embedding parameters scale differently, and they are a large share of a small model, so including them distorts the fitted exponent. Sparse gradients are real but are not the reason, and an embedding lookup costs almost no FLOPs."
    }
  ]
});
