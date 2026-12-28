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
  "overview": "Suppose you have 10,000 B200s for a month. That pays for one full-size training run, so you cannot tune at full size. Scaling laws are the workaround: train many small models, fit how the loss falls as data, parameters and compute grow, and use the fit to choose the big run. This lecture builds that tool, then applies it to the largest decision: for a fixed compute budget, how big should the model be and how many tokens should it read?",
  "sections": [
    {
      "id": "why-scale",
      "title": "Why scaling laws exist",
      "blocks": [
        {
          "p": "A friend hands you <strong>10,000 B200s for a month</strong> and asks for a good open-source language model. You have training code (Assignment 2) and data (Assignment 4), and must decide <em>which model to run</em>: wide or deep, which optimizer, how many parameters, how many tokens. Tuning on big models, the old approach, is unaffordable when one run uses the whole budget. The scaling-law approach is to <strong>tune on small models and extrapolate</strong>."
        },
        {
          "callout": "A scaling law is a simple, <em>predictive</em> rule from a resource (data, parameters, or compute) to model loss, fitted on cheap small runs.",
          "kind": "key"
        },
        {
          "h": "Where the idea came from"
        },
        {
          "p": "Learning theory asked first how much data is enough, but its answers are worst-case bounds that say little about the loss you will actually get. Practitioners measured instead. They trained on growing subsets, plotted the error, and extended the curve; <strong>Cortes et al.</strong> did this for classifiers in 1993. <strong>Hestness et al. (2017)</strong> brought the method to deep networks for translation, speech, and language modeling, and described three regions: too little data, where the model barely beats guessing; a straight power-law stretch; and a floor where more data stops helping. Extrapolation works only from the middle region."
        },
        {
          "h": "The scaling-law design procedure"
        },
        {
          "p": "Most decisions in this lecture follow the same three steps:"
        },
        {
          "list": [
            "Train a few small models that vary the one knob you care about (optimizer, architecture, data mix, \\(N\\), or \\(D\\)).",
            "Fit a scaling law to the loss-versus-resource curves across orders of magnitude.",
            "Read off the best choice at the target scale from the fitted curves, and check the fit on a run you held out."
          ],
          "ordered": true
        },
        {
          "callout": "To choose between Adam and SGD you do not need either at full scale. You need to know which curve is lower, which is steeper, and whether they cross before your target budget.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "data-scaling",
      "title": "Data scaling and why it's a power law",
      "blocks": [
        {
          "p": "Take a model large enough that its size is not the bottleneck, and train it on more and more data. Kaplan et al. (2020) found that test loss against dataset size is a straight line on log–log axes. A straight line there means a <strong>power law</strong>: each time you multiply the data by the same factor, the loss shrinks by the same percentage. The line cannot stay straight forever, because text is partly unpredictable even to a perfect model. So the full form is a floor plus a part that shrinks:"
        },
        {
          "math": "L(X) = L_{\\infty} + \\left(\\frac{X_0}{X}\\right)^{\\alpha}"
        },
        {
          "p": "\\(X\\) is the resource: tokens \\(D\\), parameters \\(N\\), or compute \\(C\\). \\(L_{\\infty}\\) is the floor, called the <strong>irreducible loss</strong>. The exponent \\(\\alpha\\) says how fast the gap above the floor closes, and \\(X_0\\) sets the scale. Near the floor the curve flattens: its local log–log slope is \\(-\\alpha\\,(L - L_{\\infty})/L\\). If you fit a line without a floor, two things go wrong. The fitted slope is smaller than the true \\(\\alpha\\), and the line eventually promises losses below the floor."
        },
        {
          "chart": "lossfloor"
        },
        {
          "h": "Why a power law? Estimation error decays polynomially"
        },
        {
          "p": "Why a straight line on log–log axes? Because simple estimation problems already behave this way. Estimate a mean \\(\\mu\\) by averaging \\(n\\) samples \\(x_i \\sim \\mathcal{N}(\\mu, \\sigma^2)\\), and the squared error falls as \\(1/n\\):"
        },
        {
          "math": "\\mathbb{E}\\big[(\\hat{\\mu} - \\mu)^2\\big] = \\frac{\\sigma^2}{n} \\quad\\Longrightarrow\\quad \\log \\mathrm{Error} = -\\log n + 2\\log\\sigma"
        },
        {
          "p": "That is a scaling law with slope \\(-1\\), and classical models with a fixed number of parameters, such as linear regression, share it. Neural networks improve <em>far more slowly</em>. Hestness et al. measured about \\(-0.13\\) for translation and \\(-0.3\\) for speech. For language models, Kaplan et al. fit \\(\\alpha_D \\approx 0.095\\) for data, \\(\\alpha_N \\approx 0.076\\) for parameters, and \\(\\alpha_C \\approx 0.050\\) for compute, all without a floor. At \\(0.095\\), \\(10\\times\\) more data cuts the loss by only about 20%, where slope \\(-1\\) would cut it by 90%."
        },
        {
          "p": "Why so slow? One explanation is that a neural network can represent almost any function, so it has to learn the shape of the function region by region. Suppose you estimate a smooth function on a 2D square from \\(n\\) noisy points. Split the square into \\(\\sqrt{n}\\) tiles with \\(\\sqrt{n}\\) points each, average within each tile, and the error is about \\(1/\\sqrt{n}\\). In \\(d\\) dimensions the same argument gives about \\(n^{-1/d}\\), because the space to cover grows with \\(d\\). A slope of \\(-0.1\\) would match \\(d \\approx 10\\). <strong>Bahri et al. (2021)</strong> connect measured exponents to the data's <strong>intrinsic dimension</strong> in this way. That dimension is hard to estimate, so treat this as intuition."
        }
      ]
    },
    {
      "id": "data-practice",
      "title": "Mixtures, repetition, and scale-aware filtering",
      "blocks": [
        {
          "p": "Real corpora raise three questions: which sources to mix, how often to repeat them, and how strictly to filter."
        },
        {
          "h": "Distribution shift and data mixtures"
        },
        {
          "p": "Changing the data mix mostly moves the curve up or down (the <strong>offset</strong>) and leaves its slope almost unchanged (<strong>Hashimoto 2021</strong>). Two such lines are parallel on log–log axes, so they stay a fixed horizontal distance apart. If mix A needs half as many tokens as mix B to reach a loss at small scale, it needs half as many at large scale too. So the mix that wins in a small test should keep winning."
        },
        {
          "p": "<strong>Data Mixing Laws</strong> (Ye et al. 2024) fits scaling laws over steps, model size, and mixture weights. It can predict mixtures nobody has trained, but it needs many small runs and inherits their noise. The simple way is to train a small model on each candidate and pick the winner. <strong>DataDecide</strong> (Magnusson et al. 2025) tested this on 25 datasets: 150M-parameter models picked the better of two datasets for a 1B model about <strong>80% of the time</strong>, and no scaling-law fit they tried did better for the same compute. The simple test fails when two curves cross."
        },
        {
          "h": "Repeating finite data"
        },
        {
          "p": "Standard scaling laws assume every token is new. When the corpus runs out you repeat it, and each pass teaches less. <strong>Muennighoff et al. (2023)</strong> convert repeated tokens into an equivalent number of new ones, \\(D'\\). With \\(U_D\\) unique tokens repeated \\(R_D = \\text{epochs} - 1\\) times:"
        },
        {
          "math": "D' = U_D + U_D R_D^* \\left(1 - e^{-R_D / R_D^*}\\right)"
        },
        {
          "p": "The fitted constant is \\(R_D^* \\approx 15.4\\), so even endless repetition is worth at most about 16 times the unique data. Up to roughly <strong>4 epochs</strong>, repeated tokens are almost as good as new ones. By 40 epochs, another pass adds almost nothing. Lecture 11 turns this into an allocation rule."
        },
        {
          "callout": "<strong>A scaling law describes one recipe, and a better recipe can beat it.</strong> Kim et al. (2025) fix the data and let compute be free. With the usual recipe, more epochs eventually overfit and the loss <em>rises</em>, which no power law predicts. With weight decay up to about 30 times the usual value, plus ensembling (averaging the predictions of several models), the loss kept falling and matched the baseline with about 5 times less data.",
          "kind": "pitfall"
        },
        {
          "h": "Scale-aware data filtering"
        },
        {
          "p": "Because repeated tokens lose value, the best filter depends on compute. <strong>Goyal et al. (2024)</strong> showed this for image–text (CLIP) models trained from a pool of 128M samples. With little compute, keeping only the top tier wins, since you never have to repeat it. With more compute, that small tier gets repeated many times, and adding the next tiers wins because they are new. A popular filter that kept the top 10% lost to <em>no filter at all</em> once training passed 450M samples, about 35 passes over the filtered data."
        }
      ]
    },
    {
      "id": "engineering",
      "title": "Scaling laws for model engineering",
      "blocks": [
        {
          "p": "The same method settles engineering choices: plot loss against size for each option and compare the curves."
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
                "Transformers beat LSTMs at every size Kaplan et al. plot; LSTMs keep up only on early context tokens. Tay et al. (2022) compared ten architectures and found that the best one can change with scale."
              ],
              [
                "Optimizer",
                "Adam and SGD have nearly the same slope, with Adam's curve slightly lower (Hestness et al. 2017, on recurrent networks)."
              ],
              [
                "Depth vs. width",
                "Going from 1 to 2 layers helps a lot. Beyond that, a wide range of depth-to-width ratios does about equally well."
              ],
              [
                "Batch size",
                "Returns diminish past the critical batch size \\(B_{\\text{crit}}\\), which grows as the target loss falls."
              ],
              [
                "Learning rate",
                "With standard parameterization the best LR falls as models get wider. \\(\\mu\\)P rescales the model so one LR works at every width."
              ]
            ]
          }
        },
        {
          "callout": "<strong>Not all parameters scale alike.</strong> Embedding parameters do not lower the loss the way Transformer-block parameters do, and they dominate small models, so Kaplan et al. left them out of \\(L(N)\\). <strong>Mixture-of-Experts</strong> models need a similar split between total parameters \\(N\\) and the active parameters \\(N_a\\) used per token. At fixed FLOPs, Abnar et al. (2025) find that a sparser model does best with more total parameters and fewer active ones, and reaches a lower loss.",
          "kind": "pitfall"
        },
        {
          "h": "Critical batch size"
        },
        {
          "p": "Bigger batches use more GPUs in parallel, but how big is useful? Averaging more examples gives a less noisy gradient, so you need fewer steps. Once the gradient is accurate enough, extra examples add cost without saving steps. The turning point is the <strong>critical batch size</strong> \\(B_{\\text{crit}}\\). <strong>McCandlish et al. (2018)</strong> describe the trade between steps \\(S\\) and examples \\(E = BS\\) with one curve:"
        },
        {
          "math": "\\frac{S}{S_{\\min}} - 1 = \\left(\\frac{E}{E_{\\min}} - 1\\right)^{-1}, \\qquad B_{\\text{crit}} = \\frac{E_{\\min}}{S_{\\min}} \\approx \\frac{\\mathrm{tr}(\\mathrm{Cov}[g])}{\\|\\mathbb{E}[g]\\|_2^2}"
        },
        {
          "p": "The last expression is gradient noise divided by gradient signal. At \\(B = B_{\\text{crit}}\\) you take twice the minimum steps and process twice the minimum examples, a fair compromise. Kaplan et al. fit \\(B_{\\text{crit}} \\approx 2.1\\times 10^8 \\cdot L^{-4.8}\\) tokens: about 1.1M tokens at a loss of 3.0, and 2.6M at 2.5. So better models can use larger batches, which suits large clusters."
        },
        {
          "h": "Learning rates and downstream caveats"
        },
        {
          "p": "A learning rate tuned on a small model is usually too high for a wide one. You could fit the best LR against width and extrapolate. <strong>Maximal-update parameterization (\\(\\mu\\)P)</strong> (Yang et al. 2022) removes the need: when width grows by \\(r\\), it scales the AdamW learning rates and initialization variance of matrix-like weights, and the output multiplier, by \\(1/r\\). The best LR then stays about the same at every width. The cost is a more complicated setup (Lecture 11)."
        },
        {
          "callout": "<strong>Loss is not the final product.</strong> Tay et al. (2021, <em>Scale Efficiently</em>) compared T5 models of many shapes. Perplexity tracks parameter count, but SuperGLUE accuracy can reverse the ranking: a deep, narrow model can beat a shallow one with better perplexity.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "compute-optimal",
      "title": "Compute-optimal: Kaplan vs Chinchilla",
      "blocks": [
        {
          "p": "With a fixed compute budget, do you train a huge model on few tokens or a smaller model on many? For each token, every parameter costs about 2 FLOPs in the forward pass and 4 in the backward pass, so:"
        },
        {
          "math": "C \\approx 6ND"
        },
        {
          "p": "The budget is a seesaw: double the parameters and you halve the tokens. For example, \\(6\\times 10^{21}\\) FLOPs buys a 1B model on 1T tokens or a 10B model on 100B tokens."
        },
        {
          "p": "To find the balance, write the loss as a floor, plus a term \\(A/N^{\\alpha}\\) for a model that is too small, plus a term \\(B/D^{\\beta}\\) for too little data (<strong>Rosenfeld et al. 2020</strong>; Kaplan et al. used a related form with no floor). Minimize it along \\(D = C/(6N)\\), and the best size and token count are power laws in compute:"
        },
        {
          "math": "N^{*}(C) \\propto C^{a}, \\qquad D^{*}(C) \\propto C^{b}, \\qquad a = \\frac{\\beta}{\\alpha + \\beta}, \\quad b = \\frac{\\alpha}{\\alpha + \\beta}"
        },
        {
          "p": "The term that shrinks more slowly needs more of the new compute, and if \\(\\alpha = \\beta\\) both grow as \\(\\sqrt{C}\\). Two teams measured these exponents and disagreed. For \\(10\\times\\) more compute, <strong>Kaplan et al. (2020)</strong> advise a \\(5.4\\times\\) larger model on only \\(1.9\\times\\) more tokens. <strong>Hoffmann et al. (2022, Chinchilla)</strong> advise about \\(3.2\\times\\) more of each, which keeps the ratio near <strong>20 tokens per parameter</strong>. Large models built after Kaplan leaned toward size: GPT-3 read about 2 tokens per parameter and Gopher about 1."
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
          "p": "Hoffmann et al. blamed the learning-rate schedule. Kaplan trained every model on one fixed schedule and read losses partway through. A run stopped midway still has a high learning rate, so its loss looks worse than that of a run planned to end there, and short training looks less useful than it is. The problem is real, but it explains little of the gap."
        },
        {
          "p": "<strong>Explanation 1: unfair small runs (Porian et al. 2024).</strong> They repeated Kaplan's setup, got \\(a = 0.835\\), and fixed one problem at a time."
        },
        {
          "list": [
            "<strong>Output-layer FLOPs were not counted.</strong> They are a large share of a small model's compute. Counting them lowers \\(a\\) to 0.706.",
            "<strong>Warmup was too long.</strong> It lasted a fixed 1.6B tokens, more than some small runs should use in total. Scaling it with model size lowers \\(a\\) to 0.602.",
            "<strong>Batch size, learning rate, and Adam's \\(\\beta_2\\) were not tuned per size.</strong> Tuning them lowers \\(a\\) to <strong>0.497</strong>, even with no decay. Adding matched cosine decay without this tuning reaches only 0.571."
          ]
        },
        {
          "p": "Each error tilts the line a little, but the line is extended more than four orders of magnitude. At Chinchilla's budget of \\(5.88\\times 10^{23}\\) FLOPs, the first fit asks for 3T parameters and the last for 77B. (Their starting 0.835 is above the famous 0.73 because Kaplan's 0.73 includes a batch-size correction; Kaplan's uncorrected fit is 0.88.)"
        },
        {
          "anim": "kaplanfix"
        },
        {
          "p": "<strong>Explanation 2: what counts as a parameter (Pearce &amp; Song 2024).</strong> They applied one Chinchilla loss formula to models of the sizes Kaplan used, up to 1.5B parameters. Counting all parameters gives an exponent of 0.51. Counting only non-embedding parameters, as Kaplan did, gives <strong>0.78</strong>, because embeddings are a big share of a small model and a small share of a large one."
        },
        {
          "callout": "Equal exponents (\\(a \\approx b \\approx 0.5\\)) tell you only that the best ratio \\(D^*/N^*\\) does not change with scale. The value of about 20 comes from the fitted constants, and it changes with architecture, tokenizer, and data quality.",
          "kind": "key"
        }
      ]
    },
    {
      "id": "three-methods",
      "title": "Chinchilla's three estimation methods",
      "blocks": [
        {
          "p": "Hoffmann et al. (2022) estimated the best size in three ways, and predicted with each the best model for \\(5.76\\times 10^{23}\\) FLOPs, the training budget of Gopher (280B):"
        },
        {
          "table": {
            "head": [
              "Method",
              "Exponents (\\(a\\) / \\(b\\))",
              "Best model at Gopher's budget",
              "Pros &amp; cons in practice"
            ],
            "rows": [
              [
                "1. Lower envelope over curves",
                "0.50 / 0.50",
                "67B on 1.5T tokens",
                "<strong>Pro:</strong> no formula assumed. <strong>Con:</strong> noisy where curves are sparse; uses losses read partway through a schedule."
              ],
              [
                "2. IsoFLOP profiles (the usual default)",
                "0.49 / 0.51",
                "63B on 1.4T tokens",
                "<strong>Pro:</strong> each optimum has worse runs on both sides. <strong>Con:</strong> every point is a separate full run (WSD schedules in Lecture 11 cut this cost)."
              ],
              [
                "3. Parametric joint fit",
                "0.46 / 0.54 (published)<br>0.51 / 0.49 (refit)",
                "40B (published)<br>~72B on 1.3T (refit)",
                "<strong>Pro:</strong> uses every run and predicts any \\((N, D)\\). <strong>Con:</strong> a nonlinear fit that can go wrong without warning."
              ]
            ]
          }
        },
        {
          "h": "Method 1 — Minimum over training curves"
        },
        {
          "p": "Train models from 70M to 10B parameters, each with four schedule lengths. Plot every run's loss against FLOPs and trace the lowest loss at each FLOP count, the <strong>lower envelope</strong>. Whichever model sits on the envelope is the best size for that budget."
        },
        {
          "h": "Method 2 — IsoFLOP profiles (practical standard today)"
        },
        {
          "p": "Fix a compute budget. Train several sizes \\(N\\), giving each \\(D = C/(6N)\\) tokens so that every run costs the same, with a learning-rate schedule that ends when the run ends. Final loss against \\(\\log N\\) is a <strong>U-curve</strong>: models on the left are too small, and models on the right read too few tokens. Fit a parabola, and its bottom is \\(N^*\\) for that budget. Repeat at a few budgets, then fit a line through the bottoms on log–log axes to get \\(a\\)."
        },
        {
          "anim": "isoflopfit"
        },
        {
          "callout": "<strong>Use IsoFLOPs by default</strong> (you will in Assignment 3). Within each budget the best size is measured, with worse runs on both sides; only the step to the target budget is extrapolated. The same recipe has been used for <strong>diffusion language models</strong> (Gulrajani et al. 2023) and <strong>MoE</strong> sparsity (Abnar et al. 2025).",
          "kind": "insight"
        },
        {
          "h": "Method 3 — Parametric joint fit"
        },
        {
          "p": "Train a grid of \\((N, D)\\) pairs and fit the whole loss surface at once:"
        },
        {
          "math": "L(N, D) = E + \\frac{A}{N^{\\alpha}} + \\frac{B}{D^{\\beta}}"
        },
        {
          "p": "The published fit has \\(\\alpha \\approx 0.34\\) and \\(\\beta \\approx 0.28\\), so \\(a = \\beta/(\\alpha+\\beta) \\approx 0.45\\) (the paper's table prints 0.46). That did not match the other two methods."
        },
        {
          "callout": "<strong>What went wrong with Method 3.</strong> Besiroglu et al. (2024) recovered the data points from Chinchilla's figures and refit the same formula. The published fit missed the data and implied about 70 tokens per parameter for a Chinchilla-size run. One cause was rounding \\(\\beta\\) from 0.285 to 0.28 in print. The other, confirmed by the authors, was that averaging the loss over runs instead of summing it made the optimizer stop too early. The refit (\\(E = 1.82, A = 482, B = 2085, \\alpha = 0.35, \\beta = 0.37\\)) gives \\(a \\approx 0.51\\) and about 20 tokens per parameter, in line with Methods 1 and 2.",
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
          "p": "A scaling fit answers only the question you gave it. Chinchilla's question was: what is the lowest loss for a fixed amount of <em>training</em> compute? Change the question and 20 tokens per parameter is no longer the answer."
        },
        {
          "h": "Train-optimal is not deployment-optimal"
        },
        {
          "p": "Chinchilla treats inference as free. A popular model can spend far more compute serving users than it spent in training (Lecture 10), and that cost grows with model size. So labs <strong>over-train</strong>: they pick a smaller model and train it well past 20 tokens per parameter. They pay extra training FLOPs once and save on every token served. Lecture 11 works out the numbers."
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
                "\\(\\approx 110\\) (lecture's figure; Mistral has not published a token count)"
              ],
              [
                "Llama 3 70B",
                "\\(\\approx 214\\) (15T / 70B; slides round to 215)"
              ]
            ]
          }
        },
        {
          "callout": "<strong>Scaling laws are empirical, not laws of nature.</strong> A fit describes one recipe over the range you measured. Over less than a decade of compute, a wrong formula can fit well. Heavy data repetition bends the curve, benchmark scores can disagree with loss, and an architecture that wins at 100M parameters may lose at 100B.",
          "kind": "pitfall"
        },
        {
          "callout": "<strong>Checklist for your own fits:</strong> say exactly which parameters and FLOPs you count; tune batch size, learning rate, and warmup at each size; cover well over a decade of compute; include the floor \\(L_{\\infty}\\); use IsoFLOP sweeps to split compute between \\(N\\) and \\(D\\); hold out the largest run as a test; and check that lower loss improves the task you care about.",
          "kind": "note"
        }
      ]
    }
  ],
  "takeaways": [
    "When you can afford the big run only once, tune on small runs, fit how loss scales, check the fit on a held-out larger run, and extrapolate.",
    "Loss follows \\(L(X) = L_{\\infty} + (X_0/X)^{\\alpha}\\). Leave out the floor and you underestimate \\(\\alpha\\) near it, then predict losses that are too low.",
    "Language-model exponents are small: in Kaplan's fits, \\(10\\times\\) more data cuts the loss by only about 20%. Learning a flexible function in many dimensions is slow.",
    "The data mix mostly shifts the curve, so small tests usually pick the right mix. Repeated tokens lose value after about 4 epochs, so the best filter gets looser as compute grows.",
    "With \\(C \\approx 6ND\\), Kaplan put most new compute into size (\\(a \\approx 0.73\\)); Chinchilla splits it evenly (\\(a \\approx 0.50\\), about 20 tokens per parameter). The gap came mainly from uncounted output-layer and embedding parameters, long warmup, and untuned small runs.",
    "IsoFLOP profiles are the default way to find the best split. Models that will serve many users are trained well past 20 tokens per parameter, such as Llama 3 70B at about 214."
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
    },
    {
      "label": "Kim et al. 2025 — Pre-training under infinite compute",
      "url": "https://arxiv.org/abs/2509.14786"
    },
    {
      "label": "Tay et al. 2021 — Scale efficiently",
      "url": "https://arxiv.org/abs/2109.10686"
    },
    {
      "label": "Tay et al. 2022 — Scaling laws vs model architectures",
      "url": "https://arxiv.org/abs/2207.10551"
    },
    {
      "label": "Yang et al. 2022 — Tensor Programs V (μP)",
      "url": "https://arxiv.org/abs/2203.03466"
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
      "explain": "Two straight lines with different slopes must cross, and past the crossing the steeper one sits lower. Equal slopes would be needed for A to keep the same relative lead, so small-run losses alone can pick the wrong optimizer."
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
      "explain": "\\(10^{-0.1} \\approx 0.794\\), roughly a 21% reduction. The slope \\(-0.1\\) is an exponent rather than a 10% drop or a 0.1 subtraction; a 90% reduction would require the classical parametric slope of \\(-1\\)."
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
      "explain": "The local log–log slope is \\(-\\alpha(L - L_{\\infty})/L\\), which shrinks toward zero as \\(L\\) approaches \\(L_{\\infty}\\). The bias appears even with noise-free losses, and a multiplicative offset cannot absorb an additive floor."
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
      "explain": "A nonparametric learner tiling \\(d\\) dimensions improves at roughly \\(n^{-1/d}\\), so a slope near \\(-0.1\\) resembles \\(d \\approx 10\\). Correlation is tempting, but it shrinks the effective \\(n\\) by a roughly constant factor, which shifts the line without changing its slope."
    },
    {
      "id": 5,
      "section": "Data practice",
      "q": "Data mixes A and B give parallel log–log loss lines. A needs half as many tokens as B to reach loss 3.0. What holds at loss 2.5?",
      "options": [
        "A needs less than half as many tokens.",
        "A needs more than half as many tokens.",
        "A saves the same number of tokens.",
        "A still needs half as many tokens."
      ],
      "answer": 3,
      "explain": "Parallel lines stay a fixed horizontal distance apart in log space, which is a constant token ratio. The number of tokens saved is not constant: it grows as both runs get longer."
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
      "q": "Following Goyal et al. (2024), you sort a fixed web pool into quality tiers. As training compute grows from small to very large, how should the quality filter change?",
      "options": [
        "Tighten the filter to keep only the highest-quality tier.",
        "Loosen the filter so fresh tokens displace heavy repetition.",
        "Hold the filter fixed since data quality is budget-invariant.",
        "Reverse the filter since large runs learn more from low-quality data."
      ],
      "answer": 1,
      "explain": "At small compute, a strict filter wins because you never exhaust the top tier. At large compute it forces heavy repetition, and a repeated good sample ends up worth less than a new, slightly worse one. The best tier still goes in first, so the filter loosens rather than reverses."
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
      "explain": "Embeddings are a large share of a small model but do little for its loss compared with block parameters, so including them distorts the fitted exponent. Sparse gradients are real, but they are not the reason: what matters is how loss responds to the parameter count."
    },
    {
      "id": 9,
      "section": "Engineering",
      "q": "What did Kaplan et al. (2020) find about the critical batch size \\(B_{\\text{crit}}\\) as the target loss gets lower, and what does that imply for training?",
      "options": [
        "It shrinks, forcing large runs to rely on smaller micro-batches.",
        "It grows, allowing larger runs to sustain wider data parallelism.",
        "It stays constant, fixed solely by the model's parameter count.",
        "It drops to zero once gradient variance vanishes near the floor."
      ],
      "answer": 1,
      "explain": "Their fit is \\(B_{\\text{crit}} \\propto L^{-4.8}\\). At lower loss the gradient signal is small relative to its noise, so averaging over more examples keeps helping. Noise does not vanish near the floor, and the fit depends on the loss, not directly on the parameter count."
    },
    {
      "id": 10,
      "section": "Engineering",
      "q": "Tay et al. (2021) compare pretraining perplexity with SuperGLUE accuracy across T5 models of many shapes. What main caution does that comparison show?",
      "options": [
        "Downstream rankings can invert even when perplexity scales smoothly.",
        "SuperGLUE accuracy improves steadily whenever perplexity decreases.",
        "Perplexity fails to track parameter count once depth exceeds six layers.",
        "Wider models outperform deeper models of equal size on SuperGLUE."
      ],
      "answer": 0,
      "explain": "Perplexity improves predictably with parameter count whatever the shape, while SuperGLUE accuracy depends on shape and can reverse the ranking. In their plots, deep narrow models can beat larger shallow ones, the opposite of the claim about width."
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
      "explain": "Matched cosine decay moved \\(a\\) by only 0.03 (0.602 → 0.571), although the Chinchilla paper named the schedule as a main cause. Each of the other three changes moved it by 0.10 or more: output layer 0.835 → 0.706, warmup 0.706 → 0.602, tuning 0.602 → 0.497."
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
      "explain": "Averaging the Huber loss over runs instead of summing it made the optimizer stop early (yielding \\(\\beta \\approx 0.285\\) instead of \\(0.37\\)), which the authors confirmed, and rounding \\(\\beta\\) to \\(0.28\\) in print compounded the published misfit. Refitting the same formula gave \\(a \\approx 0.51\\), in line with Methods 1 and 2."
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
      "explain": "Extra training FLOPs are paid once, while a smaller model cuts inference FLOPs on every generated token. Keeping 20 tokens per parameter on a smaller model would save compute but miss the target loss. Llama 3 70B, for example, trained on about 214 tokens per parameter (15T tokens)."
    }
  ]
});
