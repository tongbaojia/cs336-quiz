/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 9,
  "estMinutes": 22,
  "topics": [
    "power laws",
    "Chinchilla",
    "IsoFLOP",
    "compute-optimal",
    "6ND"
  ],
  "overview": "Given 10,000 B200s for a month, tuning architecture, optimizer, data mix, and token-to-parameter ratios directly at full scale is unaffordable. Scaling laws convert that irreversible bet into a regression: fit power laws on cheap small runs, validate held-out extrapolation, and allocate compute via <strong>C &approx; 6ND</strong>, IsoFLOP profiles, and Chinchilla's <strong>D* &approx; 20N*</strong> optimum.",
  "sections": [
    {
      "id": "why-scale",
      "title": "Why scaling laws exist",
      "blocks": [
        {
          "p": "The motivating scenario: a friend hands you <strong>10,000 B200s for a month</strong> and asks for a good open-source language model. You put together an infrastructure team and distributed training framework (Assignment 2) and a pretraining dataset (Assignment 4), and then face the single highest-leverage decision: <em>which model to run</em>. Wide or deep? How many heads? Which nonlinearity and optimizer? How many parameters versus tokens? The old approach is tuning directly on big models (unaffordable); the scaling-law approach is to <strong>tune on small models and extrapolate</strong>."
        },
        {
          "callout": "A scaling law is a simple, <em>predictive</em> rule mapping a resource (data, parameters, or compute) to model loss. Its value is economic: you fit it across cheap small runs and use it to derisk a single multi-million-dollar run you can only execute once.",
          "kind": "key"
        },
        {
          "h": "Historical roots: empirical sample complexity"
        },
        {
          "p": "Theorists studied scaling long before modern LLMs via worst-case generalization bounds — for example \\(O(\\sqrt{(\\log |\\mathcal{H}| + \\log(1/\\delta))/n})\\) for finite hypothesis classes or smooth density rates (Hall 1989). Those are upper bounds rather than realized loss values. Empirical learning-curve extrapolation began with <strong>Cortes et al. (1993)</strong>, followed by <strong>Banko &amp; Brill (2001)</strong> (log-linear NLP gains with corpus size) and <strong>Kolachina et al. (2012)</strong> (power laws in machine translation). <strong>Hestness et al. (2017)</strong> delivered the first large-scale neural scaling study across translation, speech, and language modeling, identifying three curve regions (small-data random guess, power-law region, and irreducible floor) and foreshadowing thresholded “emergence,” compute scaling, and the principle that systems speed converts directly into accuracy."
        },
        {
          "h": "The scaling-law design procedure"
        },
        {
          "p": "Almost every engineering decision in this lecture uses the same three-step recipe, turning an irreversible gamble into a controlled regression:"
        },
        {
          "list": [
            "Train a few small models that vary the one knob you care about (optimizer, architecture, data mix, \\(N\\), or \\(D\\)).",
            "Fit a scaling law to the resulting loss-versus-resource curves across orders of magnitude.",
            "Read off the optimal choice at the target compute scale from the fitted curves."
          ],
          "ordered": true
        },
        {
          "callout": "To pick between Transformer and LSTM, or Adam and SGD, you do not need to run both at frontier scale. You need the curve with the better slope or lower offset — and you check whether two lines cross before your target budget.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "data-scaling",
      "title": "Data scaling and why it's a power law",
      "blocks": [
        {
          "p": "The core empirical finding (Kaplan et al. 2020): when model capacity is not the bottleneck, test loss versus dataset size is <strong>linear on a log–log plot</strong> — a “scale-free” power law. Including the irreducible floor gives:"
        },
        {
          "math": "L(X) = L_{\\infty} + \\left(\\frac{X_0}{X}\\right)^{\\alpha}"
        },
        {
          "p": "Here \\(X\\) is the resource (tokens \\(D\\), parameters \\(N\\), or compute \\(C\\)), \\(\\alpha\\) is the scaling exponent, and \\(L_{\\infty}\\) is the <strong>irreducible loss</strong> (the entropy of the data distribution no model can beat). The floor flattens the log–log curve as you approach it: the local slope is \\(-\\alpha\\,(L - L_{\\infty})/L\\). Fitting a pure power law near the floor therefore understates \\(\\alpha\\), while fitting far above the floor without \\(L_{\\infty}\\) extrapolates straight through the floor and predicts losses that are too low."
        },
        {
          "chart": "lossfloor"
        },
        {
          "h": "Why a power law? Estimation error decays polynomially"
        },
        {
          "p": "Monotonicity is obvious, but why linear in log–log? Because statistical estimation error naturally decays polynomially as \\(1/n^{\\alpha}\\). In the simplest parametric toy example — estimating the mean \\(\\mu\\) from \\(n\\) samples \\(x_i \\sim \\mathcal{N}(\\mu, \\sigma^2)\\) via \\(\\hat{\\mu} = \\frac{1}{n}\\sum_i x_i\\) — the squared error is:"
        },
        {
          "math": "\\mathbb{E}\\big[(\\hat{\\mu} - \\mu)^2\\big] = \\frac{\\sigma^2}{n} \\quad\\Longrightarrow\\quad \\log \\mathrm{Error} = -\\log n + 2\\log\\sigma"
        },
        {
          "p": "That is already a scaling law with log–log slope \\(-1\\), and most classical parametric estimators (such as linear regression) share this \\(1/n\\) rate. Measured neural exponents are <em>far shallower</em>: roughly \\(-0.13\\) for machine translation and \\(-0.3\\) for speech (Hestness et al. 2017), and in Kaplan et al. (2020) language modeling \\(\\alpha_D \\approx 0.095\\) (data), \\(\\alpha_N \\approx 0.076\\) (non-embedding parameters), and \\(\\alpha_C \\approx 0.050\\) (compute). At \\(\\alpha = 0.1\\), multiplying data by \\(10\\times\\) cuts excess loss by only \\(1 - 10^{-0.1} \\approx 21\\%\\)."
        },
        {
          "p": "Why so shallow? Neural nets behave like flexible <strong>nonparametric</strong> estimators. To estimate a smooth function \\(f(x)\\) on a 2D unit box from \\(n\\) noisy points, tiling into squares of side \\(n^{-1/4}\\) creates \\(\\sqrt{n}\\) bins with \\(\\sqrt{n}\\) samples each, giving \\(\\mathrm{Error} \\approx 1/\\sqrt{n}\\). In \\(d\\) dimensions this informal argument yields \\(\\mathrm{Error} \\approx n^{-1/d}\\), i.e. slope \\(-1/d\\) (the textbook squared-error rate for Lipschitz functions is \\(n^{-2/(d+2)}\\); both flatten as \\(d\\) grows). <strong>Bahri et al. (2021)</strong> link small neural exponents to the data's <strong>intrinsic dimensionality</strong>, though intrinsic-dimension estimators are fragile — treat this as intuition, not proof."
        }
      ]
    },
    {
      "id": "data-practice",
      "title": "Mixtures, repetition, and scale-aware filtering",
      "blocks": [
        {
          "p": "Dataset size is only half the data story. In practice you also choose dataset composition, decide how many epochs to repeat a finite corpus, and set quality-filtering thresholds."
        },
        {
          "h": "Distribution shift and data mixtures"
        },
        {
          "p": "Distribution-shift scaling laws (<strong>Hashimoto 2021</strong>) show that changing data composition primarily shifts the <strong>offset</strong>, leaving the slope nearly unchanged. Diverse mixtures push the intercept down. When two mixtures produce parallel log–log lines, they sit a fixed horizontal ratio apart: the mix that wins at small scale keeps the same multiplicative token advantage at large scale."
        },
        {
          "p": "In practice, however, selecting mixtures via full scaling laws is noisy. <strong>Data Mixing Laws</strong> (Ye et al. 2024) fits a three-stage scaling law across training steps, model sizes, and unseen mixtures. <strong>DataDecide</strong> (Magnusson et al. 2025) benchmarked 25 pretraining datasets and found that simply training 150M-parameter models and taking the small-scale winner predicts the better dataset of a pair at 1B roughly <strong>80% of the time</strong> — a tough baseline for fancier extrapolation."
        },
        {
          "h": "Repeating finite data and compute-unbounded limits"
        },
        {
          "p": "Standard scaling laws assume fresh unique tokens at every step. With a finite corpus of \\(U_D\\) unique tokens repeated \\(R_D\\) times (so \\(R_D = \\text{epochs} - 1\\)), <strong>Muennighoff et al. (2023)</strong> model the decay in marginal value through an effective token count \\(D'\\):"
        },
        {
          "math": "D' = U_D + U_D R_D^* \\left(1 - e^{-R_D / R_D^*}\\right)"
        },
        {
          "p": "Up to roughly <strong>4 epochs</strong>, repeated tokens behave nearly like fresh data. Beyond that, returns drop sharply, and by ~40 epochs additional passes add almost nothing (Lecture 11 unpacks the full data-constrained allocation law)."
        },
        {
          "callout": "<strong>Scaling laws can break in compute-unbounded settings — and they are recipe bounds, not ceilings.</strong> Kim, Kotha, Liang, and Hashimoto (<em>Pre-training under infinite compute</em>) show that pushing epochs past ~8 on a fixed dataset causes validation loss to <em>rise</em> from overfitting, while growing parameters past ~600M plateaus. At the same time, better recipes beat the standard curve: adding regularization or ensembling lowers the data-constrained asymptote (from \\(1.30/D^{0.23}+1.89\\) to \\(1.03/D^{0.23}+1.96\\) and \\(0.88/D^{0.24}+1.90\\)) with essentially the same slope.",
          "kind": "pitfall"
        },
        {
          "h": "Scale-aware data filtering"
        },
        {
          "p": "Because repeated tokens lose value, data curation cannot be compute-agnostic (<strong>Goyal et al. 2024</strong>). Think of a web pool stratified into quality buckets from highest (E) to lowest (A). At <strong>small compute</strong>, aggressive filtering (bucket E only) wins because you never exhaust the best pool. At <strong>medium compute</strong>, mildly aggressive filtering (E + D) wins. At <strong>large compute</strong>, strict filters force heavy repetition, so looser filters (E + D + C) overtake them by supplying fresh unique tokens."
        }
      ]
    },
    {
      "id": "engineering",
      "title": "Scaling laws for model engineering",
      "blocks": [
        {
          "p": "Small-scale scaling curves settle major architecture and optimization choices before a large run — turning architectural debates into measured intercepts and slopes."
        },
        {
          "table": {
            "head": [
              "Decision",
              "Scaling-law finding"
            ],
            "rows": [
              [
                "Architecture",
                "Transformers beat LSTMs at every non-embedding size Kaplan et al. plot (LSTMs match on early context tokens, not late ones). Across ~10 architectures, Tay et al. (2022) show curves can cross with scale."
              ],
              [
                "Optimizer",
                "Adam beats SGD with a similar slope and a clearly better offset (Hestness et al. 2017, pre-Transformer recurrent highway networks)."
              ],
              [
                "Depth vs. width",
                "1 → 2 layers yields a huge drop in loss; beyond that, aspect ratios have broad, flat optima across scale."
              ],
              [
                "Batch size",
                "Strong diminishing returns past the critical batch size \\(B_{\\text{crit}}\\), which grows as target loss falls."
              ],
              [
                "Learning rate",
                "Under standard parameterization the optimal LR shifts down with width; \\(\\mu\\)P rescales init and per-layer LRs so it transfers."
              ]
            ]
          }
        },
        {
          "callout": "<strong>Not all parameters scale alike.</strong> Embedding matrices behave differently from repeated Transformer-block parameters and dominate small models, so exclude embeddings when fitting dense \\(L(N)\\). In <strong>Mixture-of-Experts</strong> models, total parameters \\(N\\) and active parameters \\(N_a\\) decouple: Abnar et al. (2025) show that at fixed FLOPs, higher MoE sparsity shifts optimal total \\(N^*\\) upward and optimal active \\(N_a^*\\) downward while lowering loss.",
          "kind": "pitfall"
        },
        {
          "h": "Critical batch size"
        },
        {
          "p": "Larger batches unlock data parallelism, but once batch gradient noise falls below curvature limits, extra examples stop reducing optimizer steps. <strong>McCandlish et al. (2018)</strong> model the steps \\(S\\) versus examples \\(E = BS\\) trade-off to reach a target loss as a normalized hyperbola with its knee at the <strong>critical batch size</strong> \\(B_{\\text{crit}}\\):"
        },
        {
          "math": "\\frac{S}{S_{\\min}} - 1 = \\left(\\frac{E}{E_{\\min}} - 1\\right)^{-1}, \\qquad B_{\\text{crit}} = \\frac{E_{\\min}}{S_{\\min}} \\approx \\frac{\\mathrm{tr}(\\mathrm{Cov}[g])}{\\|\\mathbb{E}[g]\\|_2^2}"
        },
        {
          "p": "Operating at \\(B = B_{\\text{crit}}\\) balances step count and data efficiency, taking \\(2\\times\\) the minimum steps \\(S_{\\min}\\) and \\(2\\times\\) the minimum examples \\(E_{\\min}\\); minimum effective compute scales as \\(C_{\\min}(C) = C / (1 + B / B_{\\text{crit}}(L))\\). Crucially, Kaplan et al. measure \\(B_{\\text{crit}} \\approx 2.1\\times 10^8\\,\\text{tokens} \\cdot L^{-4.8}\\): a <em>lower</em> target loss yields a <em>larger</em> critical batch size, which is favorable for distributed training because bigger, higher-quality runs sustain wider data parallelism."
        },
        {
          "h": "Scale-aware learning rates and downstream caveats"
        },
        {
          "p": "Under naive width scaling, the optimal learning rate shifts downward roughly as \\(1/\\text{width}\\). <strong>Maximal-update parameterization (\\(\\mu\\)P)</strong> (Yang et al. 2022; Yao et al. 2024) rescales AdamW learning rates, initialization variance for matrix-like weights, and the output-layer multiplier by \\(1/r\\) when scaling width by \\(r\\), keeping the optimal learning rate stable across widths (covered in detail in Lecture 11)."
        },
        {
          "callout": "<strong>Caution — downstream scaling can diverge from perplexity.</strong> Tay et al. (2023) compare negative log-perplexity against SuperGLUE accuracy across T5 model shapes: perplexity falls smoothly with parameter count, while SuperGLUE accuracy is noisy and inverts rankings (for instance, a narrower deep model can beat a much larger wide model on SuperGLUE despite worse perplexity).",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "compute-optimal",
      "title": "Compute-optimal: Kaplan vs Chinchilla",
      "blocks": [
        {
          "p": "The central allocation question: given a fixed training compute budget, should you train a huge undertrained model or a smaller model on more tokens? For dense Transformers, training FLOPs tie parameters \\(N\\) and tokens \\(D\\) via the accounting identity from Lecture 2 (2 forward + 4 backward FLOPs per parameter per token):"
        },
        {
          "math": "C \\approx 6ND"
        },
        {
          "p": "Joint model–data scaling laws — <strong>Rosenfeld et al. (2020)</strong> (\\(L(N,D) = E + A N^{-\\alpha} + B D^{-\\beta}\\)) and <strong>Kaplan et al. (2020)</strong> (\\([(N_c/N)^{\\alpha_N/\\alpha_D} + D_c/D]^{\\alpha_D}\\)) — accurately predict loss across the \\((N, D)\\) grid from small-scale fits. Substituting \\(D = C/(6N)\\) and minimizing over \\(N\\) at fixed \\(C\\) yields power-law optima:"
        },
        {
          "math": "N^{*}(C) \\propto C^{a}, \\qquad D^{*}(C) \\propto C^{b}, \\qquad a = \\frac{\\beta}{\\alpha + \\beta}, \\quad b = \\frac{\\alpha}{\\alpha + \\beta}"
        },
        {
          "p": "Kaplan et al. (2020) and Hoffmann et al. (2022, <strong>Chinchilla</strong>) disagreed sharply on \\(a\\) and \\(b\\). Kaplan directed most added compute into model size (\\(a \\approx 0.73, b \\approx 0.27\\)), shrinking tokens per parameter as \\(C^{-0.46}\\) and encouraging undertrained giants like GPT-3. Chinchilla found balanced scaling (\\(a \\approx b \\approx 0.50\\)), keeping \\(D^*/N^*\\) roughly constant at about <strong>20 tokens per parameter</strong> (for example, a \\(100\\times\\) larger compute budget scales both \\(N^*\\) and \\(D^*\\) by \\(\\sqrt{100} = 10\\times\\))."
        },
        {
          "table": {
            "head": [
              "Quantity",
              "Kaplan et al. (2020)",
              "Chinchilla (Hoffmann et al. 2022)"
            ],
            "rows": [
              [
                "Parameter / FLOP count",
                "Non-embedding \\(N_{\\text{non-emb}}\\) (excludes input &amp; output head)",
                "Total \\(N\\) (includes embeddings &amp; output head)"
              ],
              [
                "Model-size exponent \\(a\\)",
                "\\(\\approx 0.73\\)",
                "\\(\\approx 0.50\\)"
              ],
              [
                "Data exponent \\(b\\)",
                "\\(\\approx 0.27\\)",
                "\\(\\approx 0.50\\)"
              ],
              [
                "Tokens per parameter \\(D^*/N^*\\)",
                "Shrinks as \\(C^{-0.46}\\)",
                "Roughly constant, measured at \\(\\approx 20\\)"
              ],
              [
                "Prescription",
                "Mostly bigger models",
                "Scale \\(N\\) and \\(D\\) together"
              ]
            ]
          }
        },
        {
          "chart": "recipes"
        },
        {
          "h": "Why did Kaplan and Chinchilla disagree?"
        },
        {
          "p": "Hoffmann et al. originally pointed to learning-rate decay: Kaplan read intermediate losses from a single long cosine schedule rather than matching the decay horizon to each run. Later controlled studies uncovered two sharper explanations."
        },
        {
          "p": "<strong>Explanation 1 — Experimental confounders (Porian et al. 2024).</strong> Starting from a reproduction of Kaplan's setup (\\(a = 0.835\\), projecting a 3T-parameter model at Chinchilla's \\(5.76\\times 10^{23}\\)-FLOP budget), Porian et al. removed confounders one by one: counting last-layer (output head) FLOPs dropped \\(a\\) to \\(0.706\\) (787B); shortening the overly long small-budget warmup dropped \\(a\\) to \\(0.602\\) (292B); adding matched cosine decay alone moved \\(a\\) only to \\(0.571\\) (183B); whereas tuning batch size, learning rate, and Adam \\(\\beta_2\\) per scale dropped \\(a\\) to <strong>\\(0.497\\) (77B) even without decay</strong>."
        },
        {
          "anim": "kaplanfix"
        },
        {
          "p": "<strong>Explanation 2 — Non-embedding accounting and local curvature (Pearce &amp; Song 2024).</strong> Generating synthetic training curves from the <em>exact same</em> Chinchilla loss surface (\\(482 N_T^{-0.35} + 2085 D^{-0.37} + 1.82\\)) across Kaplan's small-model range (1k to 1.5B parameters) yields \\(N_T^* \\propto C_T^{0.51}\\) when measured in total parameters, but a local slope of <strong>\\(N_{\\setminus E}^* \\propto C_{\\setminus E}^{0.78}\\)</strong> when plotted in non-embedding parameters — close to Kaplan's 0.73 because vocabulary matrices distort small models."
        },
        {
          "callout": "Equal exponents (\\(a \\approx b \\approx 0.5\\)) tell you only that the optimal ratio \\(D^*/N^*\\) is roughly independent of scale. The value ~20 comes from the fitted prefactors and changes with architecture, tokenizer, and data quality.",
          "kind": "key"
        }
      ]
    },
    {
      "id": "three-methods",
      "title": "Chinchilla's three estimation methods",
      "blocks": [
        {
          "p": "Hoffmann et al. (2022) estimated the compute-optimal frontier three independent ways and projected the optimal model size for Gopher's \\(5.76\\times 10^{23}\\)-FLOP budget:"
        },
        {
          "table": {
            "head": [
              "Method",
              "Coeff. \\(a\\) (\\(N^* \\propto C^a\\))",
              "Coeff. \\(b\\) (\\(D^* \\propto C^b\\))",
              "Gopher-budget projection"
            ],
            "rows": [
              [
                "1. Minimum over training curves",
                "0.50 (0.488, 0.502)",
                "0.50 (0.501, 0.512)",
                "67B params / 1.5T tokens"
              ],
              [
                "2. IsoFLOP profiles",
                "0.49 (0.462, 0.534)",
                "0.51 (0.483, 0.529)",
                "63B params / 1.4T tokens"
              ],
              [
                "3. Parametric joint fit (published)",
                "0.46 (0.454, 0.455)",
                "0.54 (0.542, 0.543)",
                "40B params (biased; see below)"
              ],
              [
                "Kaplan et al. (2020)",
                "0.73",
                "0.27",
                "~260B+ params"
              ]
            ]
          }
        },
        {
          "h": "Method 1 — Minimum over training curves"
        },
        {
          "p": "Train models spanning 70M to 10B parameters across four cosine cycle lengths, overlay every run's loss-versus-FLOPs curve, and extract the <strong>lower envelope</strong>. The envelope is nonparametric and needs no assumed loss formula, but it is noisy wherever training curves are sparse."
        },
        {
          "h": "Method 2 — IsoFLOP profiles"
        },
        {
          "p": "Pick several fixed compute budgets \\(C_k\\). Within each slice, sweep parameter count \\(N\\) while setting \\(D = C_k/(6N)\\) and matching the cosine decay length to that budget. Plotting terminal loss versus \\(\\log N\\) produces a convex <strong>U-curve</strong>: models to the left underfit; models to the right are starved of tokens. Fitting a parabola locates each valley minimum \\(N^*(C_k)\\), and log–log linear regression across budgets yields \\(N^* \\propto C^a\\) and \\(D^* \\propto C^b\\)."
        },
        {
          "anim": "isoflopfit"
        },
        {
          "callout": "<strong>IsoFLOPs are the recommended default</strong> (and the workflow you replicate in Assignment 3): every minimum is interpolated from runs bracketing both sides of the valley rather than extrapolated from a fragile global surface. The same recipe transfers cleanly across domains — including autoregressive vs. <strong>diffusion models</strong> (Gulrajani et al. 2023) and <strong>Mixture-of-Experts</strong> scaling over sparsity and active parameters (Abnar et al. 2025).",
          "kind": "insight"
        },
        {
          "h": "Method 3 — Parametric joint fit"
        },
        {
          "p": "Train across a grid of \\((N, D)\\) pairs and fit the full loss surface directly via Huber loss:"
        },
        {
          "math": "L(N, D) = E + \\frac{A}{N^{\\alpha}} + \\frac{B}{D^{\\beta}}"
        },
        {
          "p": "Hoffmann et al. published \\(E \\approx 1.69, A \\approx 406.4, B \\approx 410.7, \\alpha \\approx 0.34, \\beta \\approx 0.28\\), implying \\(a = \\beta/(\\alpha+\\beta) \\approx 0.45\\) and \\(b \\approx 0.55\\) (Table 2 prints 0.46 / 0.54 from unrounded values)."
        },
        {
          "callout": "<strong>Forensics on Method 3 (Besiroglu et al. 2024).</strong> Reconstructing the raw points from Chinchilla's published figures revealed systematic residuals (~\\(-0.05\\)) and implausibly tight confidence intervals: averaging the Huber loss over runs caused the optimizer to terminate early. Refitting the exact same formula gives \\(E = 1.82, A = 482, B = 2085, \\alpha = 0.35, \\beta = 0.37\\), which yields \\(a \\approx 0.51, b \\approx 0.49\\) — reconciling Method 3 with Methods 1 and 2.",
          "kind": "pitfall"
        },
        {
          "chart": "isoflop"
        }
      ]
    },
    {
      "id": "pitfalls",
      "title": "Deployment economics and where scaling laws break",
      "blocks": [
        {
          "p": "Even a clean scaling fit answers only the objective you wrote down. Three practical realities routinely override naive Chinchilla prescriptions."
        },
        {
          "h": "Train-optimal is not deployment-optimal"
        },
        {
          "p": "Chinchilla minimizes loss per unit of <em>training</em> compute while treating inference as free. A widely deployed model spends far more lifetime compute serving users than it ever spent training (Lecture 10). To lower total lifecycle compute \\(C_{\\text{train}} + C_{\\text{inference}}\\), labs deliberately <strong>over-train</strong> smaller models far past 20 tokens per parameter — paying upfront training FLOPs once to save inference FLOPs on every generated token (quantified in Lecture 11):"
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
                "\\(\\approx 2\\)"
              ],
              [
                "Chinchilla (70B)",
                "20"
              ],
              [
                "LLaMA 65B",
                "\\(\\approx 22\\)"
              ],
              [
                "Llama 2 70B",
                "\\(\\approx 29\\)"
              ],
              [
                "Mistral 7B",
                "\\(\\approx 110\\)"
              ],
              [
                "Llama 3 70B",
                "\\(\\approx 215\\)"
              ]
            ]
          }
        },
        {
          "callout": "<strong>More is different — and scaling laws are empirical, not laws of nature.</strong> A scaling law predicts what happens when <em>that specific recipe</em> scales inside the same regime. Over less than a decade of compute, polynomials and exponentials look nearly identical; repeating data past ~4 epochs bends the curve; downstream benchmarks can invert perplexity rankings; and an architecture or optimizer that wins at 100M parameters can lose at 100B.",
          "kind": "pitfall"
        },
        {
          "callout": "<strong>Experimental hygiene checklist:</strong> define exact parameter and FLOP accounting (total vs. non-embedding vs. active), tune nuisance hyperparameters (batch size, LR, warmup) per scale, span at least a decade of compute, always include \\(L_{\\infty}\\), prefer IsoFLOP sweeps for allocation, hold out the largest run to validate extrapolation, and verify downstream transfer.",
          "kind": "note"
        }
      ]
    }
  ],
  "takeaways": [
    "Scaling laws turn an irreversible frontier run (such as 10,000 B200s for a month) into a controlled regression: train across orders of magnitude at small scale, fit power laws, and validate on held-out scale.",
    "Loss follows \\(L(X) = L_{\\infty} + (X_0/X)^{\\alpha}\\); local log&ndash;log slope is \\(-\\alpha(L - L_{\\infty})/L\\), so omitting \\(L_{\\infty}\\) understates \\(\\alpha\\) near the floor and over-predicts gains on extrapolation.",
    "Neural LM exponents (\\(\\alpha_D \\approx 0.095, \\alpha_N \\approx 0.076, \\alpha_C \\approx 0.050\\)) are far shallower than classical \\(1/n\\) parametric rates, echoing nonparametric \\(n^{-1/d}\\) scaling in high intrinsic dimension (Bahri et al. 2021).",
    "Data mixtures mostly shift intercepts (Hashimoto 2021; DataDecide shows 150M predicts 1B pairwise winners ~80% of the time), repeated tokens decay past ~4 epochs (Muennighoff et al. 2023), and optimal quality filtering loosens as compute grows (Goyal et al. 2024).",
    "Under \\(C \\approx 6ND\\), Kaplan found \\(a \\approx 0.73\\) while Chinchilla found \\(a \\approx b \\approx 0.50\\) (\\(D^* \\approx 20N^*\\)). Porian et al. (2024) trace the gap to output-head FLOPs, overlong small-run warmup, and untuned batch/LR/\\(\\beta_2\\) rather than cosine decay; Pearce &amp; Song (2024) add non-embedding curvature (0.51 vs. 0.78).",
    "IsoFLOP profiles (Chinchilla Method 2, \\(a = 0.49\\)) are robust across dense LMs, diffusion models, and MoEs; Besiroglu et al. (2024) reconciled Method 3's drift (\\(0.45 \\to 0.51\\)) to early optimizer stopping. In production, heavy inference justifies over-training small models well past 20 tokens/param (e.g., Llama 3 70B at ~215)."
  ],
  "references": [
    {
      "label": "CS336 Lecture 9 slides — Scaling laws basics (Tatsu Hashimoto)",
      "url": "https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_09.pdf"
    },
    {
      "label": "Kaplan et al. 2020 — Scaling laws for neural language models",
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
      "label": "McCandlish et al. 2018 — An empirical model of large-batch training",
      "url": "https://arxiv.org/abs/1812.06162"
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
      "label": "Muennighoff et al. 2023 — Scaling data-constrained language models",
      "url": "https://arxiv.org/abs/2305.16264"
    },
    {
      "label": "Besiroglu et al. 2024 — Chinchilla scaling: a replication attempt",
      "url": "https://arxiv.org/abs/2404.10102"
    },
    {
      "label": "Porian et al. 2024 — Resolving discrepancies in compute-optimal scaling",
      "url": "https://arxiv.org/abs/2406.19146"
    },
    {
      "label": "Pearce & Song 2024 — Reconciling Kaplan and Chinchilla scaling laws",
      "url": "https://arxiv.org/abs/2406.12907"
    },
    {
      "label": "Goyal et al. 2024 — Scaling laws for data filtering",
      "url": "https://arxiv.org/abs/2404.07177"
    },
    {
      "label": "Ye et al. 2024 — Data mixing laws",
      "url": "https://arxiv.org/abs/2403.16952"
    },
    {
      "label": "Magnusson et al. 2025 — DataDecide",
      "url": "https://arxiv.org/abs/2504.11393"
    },
    {
      "label": "Abnar et al. 2025 — Parameters vs FLOPs: scaling laws for MoE sparsity",
      "url": "https://arxiv.org/abs/2501.12370"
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
      "explain": "Two straight lines with different slopes must cross, and past the crossing the steeper one sits lower. This is why the design procedure compares fitted curves rather than small-run losses alone."
    },
    {
      "id": 2,
      "section": "Data",
      "q": "Excess loss \\(L - L_{\\infty}\\) against tokens is a straight log–log line of slope \\(-0.1\\). What does \\(10\\times\\) more data do to the excess loss?",
      "options": [
        "cuts it by about 21%",
        "cuts it by about 10%",
        "cuts it by about 90%",
        "cuts it by about 0.1"
      ],
      "answer": 0,
      "explain": "\\(10^{-0.1} \\approx 0.794\\), roughly a 21% reduction. A 90% reduction would require the classical parametric slope of \\(-1\\)."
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
      "explain": "The local log–log slope is \\(-\\alpha(L - L_{\\infty})/L\\), which shrinks toward zero as \\(L\\) approaches \\(L_{\\infty}\\). A multiplicative offset cannot absorb an additive floor."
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
      "explain": "A nonparametric learner tiling \\(d\\) dimensions improves at roughly \\(n^{-1/d}\\), so a slope near \\(-0.1\\) resembles \\(d \\approx 10\\). Correlated tokens scale effective \\(n\\) by a constant, shifting the offset rather than the slope."
    },
    {
      "id": 5,
      "section": "Data practice",
      "q": "Data mixes A and B give parallel log–log loss lines. A needs half as many tokens as B to reach loss 3.0. What holds at loss 2.5?",
      "options": [
        "A needs less than half as many tokens.",
        "A needs more than half as many tokens.",
        "A saves the same number of tokens.",
        "A needs half as many tokens."
      ],
      "answer": 3,
      "explain": "Parallel lines stay a fixed horizontal distance apart in log space, which is a constant token ratio. The absolute token saving therefore grows with scale."
    },
    {
      "id": 6,
      "section": "Data practice",
      "q": "You fit a data-scaling law on fresh tokens, then plug total presented tokens \\(D\\) from a 10-epoch run on a fixed corpus into that law. How does the prediction err?",
      "options": [
        "It predicts a lower loss than the run achieves.",
        "It predicts a higher loss than the run achieves.",
        "It stays accurate because \\(D\\) counts every pass.",
        "It stays accurate until the tenth epoch finishes."
      ],
      "answer": 0,
      "explain": "Past roughly 4 epochs, repeated tokens teach much less than fresh ones, so the actual loss ends higher than the fresh-data law predicts. Replace raw \\(D\\) with effective data \\(D'\\) (Muennighoff et al. 2023)."
    },
    {
      "id": 7,
      "section": "Data practice",
      "q": "In Goyal et al. (2024), you curate a fixed web pool into quality tiers. As your training compute grows from small to very large, how should the quality filter change?",
      "options": [
        "Tighten the filter to keep only the highest-quality tier.",
        "Loosen the filter so fresh tokens displace heavy repetition.",
        "Hold the filter fixed since data quality is budget-invariant.",
        "Drop filtering entirely because quality affects only small runs."
      ],
      "answer": 1,
      "explain": "At small compute, aggressive filtering wins because you never exhaust the top tier. At large compute, strict filters force excessive repetition, so admitting lower tiers for unique tokens lowers loss."
    },
    {
      "id": 8,
      "section": "Engineering",
      "q": "Kaplan et al. fit \\(L(N)\\) on non-embedding parameters only. Why leave the embeddings out?",
      "options": [
        "They receive gradients only for tokens present in the batch.",
        "They cost more FLOPs per token than other parameters do.",
        "They do not lower the loss the way block parameters do.",
        "They are counted twice when tied to the output layer."
      ],
      "answer": 2,
      "explain": "Embedding parameters scale differently from Transformer blocks and dominate small models, so mixing them in distorts the fitted exponent."
    },
    {
      "id": 9,
      "section": "Engineering",
      "q": "Under McCandlish et al. (2018), what happens to the critical batch size \\(B_{\\text{crit}}\\) as you target a lower loss, and what does that imply for training?",
      "options": [
        "It shrinks, forcing large runs to rely on smaller micro-batches.",
        "It grows, allowing larger runs to sustain wider data parallelism.",
        "It stays constant, fixed solely by the model's parameter count.",
        "It drops to zero once gradient variance vanishes near the floor."
      ],
      "answer": 1,
      "explain": "Empirical fits find \\(B_{\\text{crit}} \\propto L^{-4.8}\\): lower target losses require resolving smaller gradient signals against noise, which raises \\(B_{\\text{crit}}\\) and helps data-parallel scaling."
    },
    {
      "id": 10,
      "section": "Engineering",
      "q": "Tay et al. (2023) plot pretraining negative log-perplexity alongside SuperGLUE accuracy across T5 shapes. What main caution does that comparison show?",
      "options": [
        "Downstream rankings can invert even when perplexity scales smoothly.",
        "SuperGLUE accuracy always improves faster than perplexity with size.",
        "Perplexity fails to track parameter count once depth exceeds six layers.",
        "Wider models always dominate deeper models on downstream benchmarks."
      ],
      "answer": 0,
      "explain": "Upstream perplexity scales predictably with parameter count, whereas thresholded downstream benchmarks like SuperGLUE are noisier and can reverse which architecture wins."
    },
    {
      "id": 11,
      "section": "Compute",
      "q": "Roughly how many training FLOPs does a 10B-parameter dense Transformer spend on 2T tokens?",
      "options": [
        "\\(1.2\\times 10^{23}\\)",
        "\\(2.0\\times 10^{22}\\)",
        "\\(4.0\\times 10^{22}\\)",
        "\\(8.0\\times 10^{22}\\)"
      ],
      "answer": 0,
      "explain": "\\(C \\approx 6ND = 6 \\cdot 10^{10} \\cdot 2\\times 10^{12} = 1.2\\times 10^{23}\\). Forward-only (\\(2ND\\)) gives \\(4\\times 10^{22}\\), and backward-only (\\(4ND\\)) gives \\(8\\times 10^{22}\\)."
    },
    {
      "id": 12,
      "section": "Compute",
      "q": "You have \\(1.2\\times 10^{24}\\) training FLOPs. Which run follows Chinchilla's 20-tokens-per-parameter rule of thumb and spends this budget?",
      "options": [
        "245B parameters on 4.9T tokens",
        "447B parameters on 447B tokens",
        "10B parameters on 20T tokens",
        "100B parameters on 2T tokens"
      ],
      "answer": 3,
      "explain": "With \\(D = 20N\\), \\(C = 6ND = 120N^2\\), so \\(N = \\sqrt{10^{22}} = 10^{11}\\) (100B) and \\(D = 2\\text{T}\\). The 245B option drops the factor of 6; the other two break the 20:1 ratio."
    },
    {
      "id": 13,
      "section": "Compute",
      "q": "Porian et al. (2024) replicated Kaplan's setup and removed confounders step by step. Which change moved the compute-optimal exponent \\(a\\) the least?",
      "options": [
        "counting the output layer's FLOPs and parameters",
        "matching cosine LR decay without tuning batch or LR",
        "shortening warmup length on small compute budgets",
        "tuning batch size, LR, and Adam \\(\\beta_2\\) per scale"
      ],
      "answer": 1,
      "explain": "Matched cosine decay moved \\(a\\) only from 0.602 to 0.571, whereas output-head accounting (0.835 → 0.706), warmup fixes (0.706 → 0.602), and per-scale optimizer tuning (0.602 → 0.497 without decay) drove the shift."
    },
    {
      "id": 14,
      "section": "Methods",
      "q": "On an IsoFLOP curve at fixed compute \\(C\\), why does final loss rise again to the right of the minimum?",
      "options": [
        "Larger models memorize the single-epoch training set.",
        "Larger models exceed the assigned compute budget.",
        "Larger models are left with too few tokens to train on.",
        "Larger models lack enough capacity to fit the corpus."
      ],
      "answer": 2,
      "explain": "Every point on an IsoFLOP slice spends the same \\(C = 6ND\\), so increasing \\(N\\) forces \\(D = C/(6N)\\) down and starves the model of tokens. Insufficient capacity explains the left arm."
    },
    {
      "id": 15,
      "section": "Methods",
      "q": "Chinchilla's published Method 3 fit (\\(a \\approx 0.45\\)) disagreed with Methods 1 and 2 (\\(a \\approx 0.50\\)). What did Besiroglu et al. (2024) identify as the cause?",
      "options": [
        "The parametric formula omitted the irreducible floor \\(E\\).",
        "The training grid spanned too few compute orders of magnitude.",
        "The optimizer stopped early before the Huber fit converged.",
        "The formula forced equal exponents for parameters and tokens."
      ],
      "answer": 2,
      "explain": "Averaging the Huber loss over runs caused early optimizer termination and biased residuals (~\\(-0.05\\)). Refitting the same formula gave \\(a \\approx 0.51, b \\approx 0.49\\), matching Methods 1 and 2."
    },
    {
      "id": 16,
      "section": "Pitfalls",
      "q": "A model will generate far more tokens in production than it sees during pretraining. To reach the same loss at lower lifetime compute, how should you shift from Chinchilla's point?",
      "options": [
        "train a larger model with fewer tokens per parameter",
        "train a larger model with the same tokens per parameter",
        "train a smaller model with the same tokens per parameter",
        "train a smaller model with more tokens per parameter"
      ],
      "answer": 3,
      "explain": "Extra training FLOPs are paid once, while a smaller model cuts inference FLOPs on every generated token. That is why heavily served models like Llama 3 70B train at ~215 tokens per parameter."
    }
  ]
});
