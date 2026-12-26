/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 15,
  "estMinutes": 19,
  "topics": [
    "SFT",
    "RLHF",
    "Bradley-Terry",
    "PPO",
    "DPO"
  ],
  "overview": "Pretraining produces a next-token predictor (GPT-3), not a controllable assistant (InstructGPT). Lecture 15 covers the two-stage alignment pipeline — <strong>imitation</strong> (SFT to surface latent behaviors installed during pretraining) followed by <strong>optimization</strong> (RLHF: Bradley-Terry reward modeling + KL-regularized policy optimization via PPO/PPO-ptx or its closed-form reparametrization DPO) — alongside the failure modes that bound learned-reward optimization: Goodhart over-optimization and mode collapse.",
  "sections": [
    {
      "id": "base-to-instruct",
      "title": "From base model to instruction follower",
      "blocks": [
        {
          "p": "Pretraining maximizes likelihood of web text, giving a model that <em>continues</em> documents — not one that <em>follows instructions</em> or respects safety constraints. The goal of alignment is tighter, more reliable control over outputs. The standard pipeline (InstructGPT, Ouyang et al. 2022) is two stages: <strong>imitation</strong> (supervised finetuning, SFT) followed by <strong>reinforcement</strong> (RLHF)."
        },
        {
          "p": "SFT is just MLE on curated \\((x, y)\\) demonstration pairs: maximize the log-likelihood of the response \\(y\\) given the prompt \\(x\\), with the loss masked to the response tokens only (the prompt is conditioning, not a target)."
        },
        {
          "math": "\\mathcal{L}_{\\mathrm{SFT}}(\\theta) \\;=\\; -\\,\\mathbb{E}_{(x,y)\\sim\\mathcal{D}}\\!\\left[\\,\\sum_{t=1}^{|y|}\\log \\pi_\\theta\\!\\left(y_t \\mid x,\\, y_{<t}\\right)\\right]"
        },
        {
          "callout": "Mechanically SFT is identical to pretraining — same cross-entropy, just on instruction-formatted data. Conceptually it is closer to <em>format/persona conditioning</em> than to teaching new skills: it puts the base model into 'assistant mode' and surfaces capabilities the pretraining already installed.",
          "kind": "key"
        },
        {
          "h": "LIMA and the superficial alignment hypothesis"
        },
        {
          "p": "LIMA (Zhou et al. 2023) finetunes LLaMA-65B on only <strong>1,000</strong> carefully curated examples and reaches competitive instruction-following. Its <em>superficial alignment hypothesis</em>: a model's knowledge and abilities are learned almost entirely during pretraining; alignment mostly teaches which sub-distribution of formats and styles to use when interacting with users."
        },
        {
          "callout": "If alignment is largely surfacing latent ability, then for SFT <strong>data quality dominates quantity</strong> — LIMA's 1,000 examples beat a 65B Alpaca reproduction trained on 52,000 in human preference tests. The claim is about style and format; coverage of the long tail (rare tasks, safety edge cases) still benefits from more data.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "sft-data",
      "title": "What goes into SFT data (and what backfires)",
      "blocks": [
        {
          "p": "Instruction-tuning corpora vary enormously in length, style, structure (bullets, citations), scale, and safety coverage. Three canonical public datasets illustrate the spread:"
        },
        {
          "table": {
            "head": [
              "Dataset",
              "Origin",
              "Character"
            ],
            "rows": [
              [
                "FLAN",
                "academic NLP tasks reformatted as instructions",
                "huge, templated, terse; classification/QA flavor"
              ],
              [
                "Alpaca",
                "self-instruct distilled from a stronger LM",
                "52k synthetic, broad, uneven quality"
              ],
              [
                "OpenAssistant",
                "human volunteers",
                "long, conversational, citations and structure"
              ]
            ]
          }
        },
        {
          "h": "Do not finetune on knowledge the base model lacks"
        },
        {
          "p": "Schulman (2023, in a talk) argued that SFT on facts the base model does not already 'know' trains the <em>behavior</em> of hallucination: the model learns to emit confident, well-formatted answers it cannot retrieve. Gekhman et al. (2024) tested this on closed-book QA: examples with unknown facts are learned much more slowly than known ones, and as they are finally fitted, hallucination on other questions rises roughly linearly. SFT should aim at <em>extracting</em> latent knowledge, not injecting new tail knowledge."
        },
        {
          "callout": "Adding factually <strong>correct</strong> data can still hurt. If the base model does not know the fact, the easiest thing to learn from the example is its form (answer confidently, cite a source), and that form carries over to the next question the model cannot answer. Correct demonstrations can therefore lower truthfulness.",
          "kind": "pitfall"
        },
        {
          "h": "Safety and style: small data, big shifts"
        },
        {
          "p": "A few hundred safety examples (~500 Alpaca-style refusals) sharply move a model's safety profile (Bianchi et al. 2023) — the hard part is balancing this against <em>over-refusal</em>. Style matters a lot in evaluation: human and GPT-judge preferences both show strong <strong>length effects</strong> (Dubois et al. 2023, where humans preferred the longer output 62% of the time), which confound naive preference comparisons."
        },
        {
          "callout": "'Midtraining' (two-phase training): mix instruction data into the <em>pretraining</em> stream, then do a short dedicated SFT round. This scales instruction tuning without catastrophic forgetting and is widely used though rarely documented (publicized via MiniCPM, JetMoE).",
          "kind": "note"
        }
      ]
    },
    {
      "id": "imitation-to-optimization",
      "title": "Why reinforce at all: imitation vs. optimization",
      "blocks": [
        {
          "p": "SFT is pure imitation: fit \\(\\hat{p}(y\\mid x) \\approx p^{*}(y\\mid x)\\) for some reference policy \\(p^{*}\\). That requires <em>samples from</em> \\(p^{*}\\) (expensive expert demonstrations) and clones its mistakes: the optimum of the objective is \\(p^{*}\\) itself, so nothing in the loss rewards doing better. RLHF instead treats the LM as a <strong>policy</strong> and maximizes a measurable reward."
        },
        {
          "table": {
            "head": [
              "Axis",
              "Imitation (SFT)",
              "Optimization (RLHF)"
            ],
            "rows": [
              [
                "Objective",
                "match a reference distribution",
                "maximize \\(\\mathbb{E}_{\\pi}[R(x,y)]\\)"
              ],
              [
                "Supervision",
                "gold demonstrations (write the answer)",
                "scalar / pairwise feedback (judge answers)"
              ],
              [
                "What the optimum is",
                "the demonstrator distribution",
                "not tied to the demos; limited by the reward's quality"
              ],
              [
                "View of the LM",
                "a model of a distribution",
                "a policy to be steered"
              ]
            ]
          }
        },
        {
          "h": "Why bother with the RL machinery"
        },
        {
          "list": [
            "<strong>Cheaper feedback.</strong> A pairwise judgment is cheaper to collect than a gold demonstration: the lecture's example budget for a 7B model is $25k of annotation for SFT against $4k for pairwise feedback.",
            "<strong>Generation-verification gap.</strong> People do not always write the output they prefer. In Zhang et al. (2023), a freelance writer who had written reference summaries still preferred the LM's summaries 57% of the time. On some tasks (math proofs, for example) checking an answer is also much easier than producing it.",
            "<strong>Correctness feedback.</strong> A reward can penalize confident wrong answers, so RL can in principle teach a model when to abstain. SFT on fixed demonstrations gives no such signal."
          ]
        },
        {
          "callout": "The generation-verification gap is the main argument for preference data: where judging is easier than producing, comparisons give more signal per dollar than demonstrations, and a policy trained on them can produce outputs its labelers prefer to their own.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "reward-modeling",
      "title": "Reward modeling: Bradley-Terry + a KL leash",
      "blocks": [
        {
          "p": "Collect pairwise preferences: for a prompt \\(x\\), an annotator marks a winner \\(y_w\\) and loser \\(y_l\\). Fit a reward model \\(r_\\phi\\) under the <strong>Bradley-Terry</strong> choice model, where the probability one response beats another is a sigmoid of their reward difference:"
        },
        {
          "math": "P\\!\\left(y_w \\succ y_l \\mid x\\right) \\;=\\; \\sigma\\!\\left(r(x,y_w)-r(x,y_l)\\right) \\;=\\; \\frac{1}{1+\\exp\\!\\left(-\\left(r(x,y_w)-r(x,y_l)\\right)\\right)}"
        },
        {
          "p": "Maximum likelihood under this model is a logistic loss on preference pairs — a standard binary classifier on reward differences:"
        },
        {
          "math": "\\mathcal{L}_{\\mathrm{RM}}(\\phi) \\;=\\; -\\,\\mathbb{E}_{(x,\\,y_w,\\,y_l)\\sim\\mathcal{D}}\\!\\left[\\log \\sigma\\!\\left(r_\\phi(x,y_w)-r_\\phi(x,y_l)\\right)\\right]"
        },
        {
          "p": "Now optimize the policy against \\(r_\\phi\\). But \\(r_\\phi\\) is only trustworthy near the data it was trained on; unconstrained maximization drifts off-distribution and the reward becomes meaningless. The fix is a <strong>KL penalty</strong> to the (frozen) SFT reference policy, giving the canonical KL-regularized RLHF objective:"
        },
        {
          "math": "\\max_{\\pi_\\theta}\\;\\; \\mathbb{E}_{x\\sim\\mathcal{D}}\\!\\left[\\,\\mathbb{E}_{y\\sim\\pi_\\theta(\\cdot\\mid x)}\\!\\left[r_\\phi(x,y)\\right] \\;-\\; \\beta\\,\\mathbb{D}_{\\mathrm{KL}}\\!\\left(\\pi_\\theta(\\cdot\\mid x)\\;\\|\\;\\pi_{\\mathrm{ref}}(\\cdot\\mid x)\\right)\\right]"
        },
        {
          "callout": "\\(\\beta\\) is the global leash, and the KL direction matters: reverse KL \\(\\mathbb{D}_{\\mathrm{KL}}(\\pi_\\theta\\,\\|\\,\\pi_{\\mathrm{ref}})\\) is estimated on-policy from \\(y\\sim\\pi_\\theta\\) and is mode-seeking (zero-forcing), heavily penalizing mass placed where \\(\\pi_{\\mathrm{ref}}\\approx 0\\). Too small a \\(\\beta\\) lets the policy exploit off-distribution RM errors; too large pins it to the SFT model.",
          "kind": "key"
        },
        {
          "chart": "leash"
        }
      ]
    },
    {
      "id": "ppo",
      "title": "PPO: optimizing the objective on-policy",
      "blocks": [
        {
          "p": "Maximizing \\(\\mathbb{E}_{\\pi_\\theta}[r_\\phi]\\) is on-policy RL. The lineage: vanilla policy gradients are unbiased but high-variance; TRPO maximizes a linearized objective subject to a KL trust region; PPO (Schulman et al. 2017) approximates the trust region cheaply by <strong>clipping the importance ratio</strong>."
        },
        {
          "math": "\\nabla_\\theta\\,\\mathbb{E}_{z\\sim\\pi_\\theta}\\!\\left[R(z)\\right] \\;=\\; \\mathbb{E}_{z\\sim\\pi_\\theta}\\!\\left[\\,R(z)\\,\\nabla_\\theta \\log \\pi_\\theta(z)\\,\\right]"
        },
        {
          "math": "\\mathcal{L}_{\\mathrm{PPO}}(\\theta) = \\mathbb{E}_t\\!\\left[\\min\\!\\left(\\rho_t\\,\\hat{A}_t,\\; \\mathrm{clip}\\!\\left(\\rho_t,\\,1-\\epsilon,\\,1+\\epsilon\\right)\\hat{A}_t\\right)\\right], \\quad \\rho_t = \\frac{\\pi_\\theta(a_t\\mid s_t)}{\\pi_{\\theta_{\\mathrm{old}}}(a_t\\mid s_t)}"
        },
        {
          "p": "In the LM setting this is effectively a <em>contextual bandit</em>: one reward, given at the final token, for the whole response. In practice you add a <strong>per-token KL penalty</strong> to the reward (clipped where the new policy's log-prob falls below the reference, for stability) and estimate advantages with GAE — where \\(\\gamma=\\lambda=1\\) recovers reward-to-go minus a value baseline. InstructGPT stitches this together as SFT \\(\\rightarrow\\) RM \\(\\rightarrow\\) <strong>PPO-ptx</strong> (mixing in a pretraining log-likelihood term \\(\\gamma\\,\\mathbb{E}_{x\\sim\\mathcal{D}_{\\mathrm{pretrain}}}[\\log\\pi_\\theta(x)]\\) to curb the alignment tax on public NLP benchmarks), with the headline result that human raters preferred its <strong>1.3B</strong> model to the <strong>175B</strong> GPT-3."
        },
        {
          "callout": "Keep two distinct KL roles separate: \\(\\beta\\,\\mathbb{D}_{\\mathrm{KL}}(\\pi_\\theta\\,\\|\\,\\pi_{\\mathrm{ref}})\\) is a <strong>global</strong> leash to the frozen SFT model, whereas TRPO's \\(\\mathbb{D}_{\\mathrm{KL}}(\\pi_{\\theta_{\\mathrm{old}}}\\,\\|\\,\\pi_\\theta)\\) (approximated by PPO's clipped ratio \\(\\rho_t\\)) is a <strong>local</strong> step stabilizer against the rollout policy. PPO's operational pain — 4 models in memory (actor, critic, frozen ref, frozen RM) plus interacting KL/clip/GAE knobs — motivates DPO (next) and critic-free GRPO (Lecture 16).",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "dpo",
      "title": "DPO: RLHF without the reward model",
      "blocks": [
        {
          "p": "DPO (Rafailov et al. 2023) removes both the explicit reward model and the on-policy rollouts. The trick: under the nonparametric optimum of the KL-regularized objective, the optimal policy has a closed form — and you can invert it to write the reward as a log-ratio of the policy to the reference."
        },
        {
          "math": "\\pi^{\\star}(y\\mid x) = \\frac{1}{Z(x)}\\,\\pi_{\\mathrm{ref}}(y\\mid x)\\,\\exp\\!\\left(\\tfrac{1}{\\beta}\\,r(x,y)\\right) \\;\\;\\Longrightarrow\\;\\; r(x,y) = \\beta\\log\\frac{\\pi^{\\star}(y\\mid x)}{\\pi_{\\mathrm{ref}}(y\\mid x)} + \\beta\\log Z(x)"
        },
        {
          "p": "Substitute this 'implied reward' into the Bradley-Terry NLL. The intractable partition function \\(Z(x)\\) cancels in the <em>difference</em> \\(r(x,y_w)-r(x,y_l)\\), leaving a purely supervised loss on preference pairs — no sampling, no RM:"
        },
        {
          "math": "\\mathcal{L}_{\\mathrm{DPO}}(\\theta) = -\\,\\mathbb{E}_{(x,y_w,y_l)\\sim\\mathcal{D}}\\!\\left[\\log\\sigma\\!\\left(\\beta\\log\\frac{\\pi_\\theta(y_w\\mid x)}{\\pi_{\\mathrm{ref}}(y_w\\mid x)} - \\beta\\log\\frac{\\pi_\\theta(y_l\\mid x)}{\\pi_{\\mathrm{ref}}(y_l\\mid x)}\\right)\\right]"
        },
        {
          "math": "\\nabla_\\theta\\mathcal{L}_{\\mathrm{DPO}}(\\theta) = -\\,\\beta\\,\\mathbb{E}_{(x,y_w,y_l)\\sim\\mathcal{D}}\\!\\left[\\sigma\\!\\left(\\hat r_\\theta(x,y_l)-\\hat r_\\theta(x,y_w)\\right)\\!\\left(\\nabla_\\theta\\log\\pi_\\theta(y_w\\mid x)-\\nabla_\\theta\\log\\pi_\\theta(y_l\\mid x)\\right)\\right], \\quad \\hat r_\\theta(x,y)=\\beta\\log\\frac{\\pi_\\theta(y\\mid x)}{\\pi_{\\mathrm{ref}}(y\\mid x)}"
        },
        {
          "code": "import torch.nn.functional as F\n\n# per-sequence summed log-probs (COMPLETION tokens only; prompt & padding masked;\n# ref_logp_* computed under frozen pi_ref with torch.no_grad())\nlogr_w = policy_logp_w - ref_logp_w   # log [ pi_theta(y_w|x) / pi_ref(y_w|x) ]\nlogr_l = policy_logp_l - ref_logp_l   # log [ pi_theta(y_l|x) / pi_ref(y_l|x) ]\nmargin = beta * (logr_w - logr_l)     # implicit-reward margin (r_hat_w - r_hat_l)\nloss   = -F.logsigmoid(margin).mean() # init (pi == ref): -logsigmoid(0) == ln 2 ≈ 0.693",
          "lang": "python"
        },
        {
          "chart": "dpopush"
        },
        {
          "callout": "DPO is just MLE on the pairwise rewards under the nonparametric reparametrization — 'positive gradient on the chosen, negative on the rejected,' both scaled by how badly the implied reward currently ranks the pair. The lecture notes that most top open-source 'RLHF' models were trained with DPO. Comparisons with PPO go both ways depending on the setup, so treat any single result with caution.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "pitfalls",
      "title": "Reward over-optimization and mode collapse",
      "blocks": [
        {
          "p": "RLHF optimizes a <em>proxy</em>, and proxies obey Goodhart's law: once a measure becomes a target, it stops being a good measure. The reward model is a learned, imperfect stand-in for human preference, so pushing it hard eventually decouples reward from true quality."
        },
        {
          "callout": "<strong>Reward hacking / over-optimization.</strong> As you optimize \\(r_\\phi\\), true quality rises, then <em>falls</em>: the policy finds outputs the RM over-scores. Gao et al. (2023) fit scaling laws for this in a synthetic setup where a large 'gold' reward model generates noiseless labels: proxy and gold still diverge as KL grows (due to finite proxy RM capacity and data), the gap shrinks with RM size and data, and a KL penalty behaves like early stopping rather than improving the gold-vs-KL frontier. AlpacaFarm (Dubois et al. 2023) saw the same rise and fall with human labels and with noisy simulated labels, but not with noiseless single-prompt GPT-4 labels — showing label noise is an additional major driver.",
          "kind": "pitfall"
        },
        {
          "chart": "goodhart"
        },
        {
          "p": "A second failure is <strong>mode collapse</strong>: after RLHF the LM is a policy, not a probabilistic model of text. It can put its mass on a few high-reward outputs, so it loses diversity and entropy and is no longer calibrated by default. That hurts sampling-based use and exploration in later RL."
        },
        {
          "list": [
            "Keep the KL budget tight and <strong>early-stop</strong> on a held-out true metric, not on proxy reward.",
            "<strong>Ensemble</strong> reward models or add uncertainty penalties to resist exploiting any single RM's errors.",
            "Mix in some pretraining loss (InstructGPT's PPO-ptx) to limit regressions on other tasks."
          ]
        },
        {
          "callout": "Over-optimization here comes from error in a <em>learned</em> reward. With a <em>verifiable</em> reward (does the final answer match, do the unit tests pass) you can push RL much further before the reward and the goal come apart, though a checker can still be exploited. That is RLVR, the subject of Lecture 16.",
          "kind": "note"
        }
      ]
    }
  ],
  "takeaways": [
    "Alignment = imitation then optimization: SFT masks loss to response tokens to surface latent pretraining behaviors (LIMA: 1,000 curated examples beat 52k Alpaca on 65B); RLHF optimizes policy reward.",
    "SFT's nonparametric optimum is the demonstrator distribution \\(p^*(y\\mid x)\\); finetuning on facts the base model lacks induces hallucination (Gekhman et al. 2024), so SFT should extract rather than inject tail knowledge.",
    "RLHF surpasses demonstrations because pairwise judgments cost less ($4k vs $25k in the 7B budget), verification can beat generation (Zhang et al. 2023), and the optimum is set by reward rather than demos.",
    "RLHF pipeline: fit a Bradley-Terry RM \\(P(y_w\\succ y_l\\mid x)=\\sigma(r_\\phi(x,y_w)-r_\\phi(x,y_l))\\), then maximize \\(\\mathbb{E}_{x}\\big[\\mathbb{E}_{\\pi_\\theta}[r_\\phi]-\\beta\\,\\mathbb{D}_{\\mathrm{KL}}(\\pi_\\theta\\,\\|\\,\\pi_{\\mathrm{ref}})\\big]\\).",
    "PPO clips the importance ratio \\(\\rho_t\\) as a local trust region around \\(\\pi_{\\theta_{\\mathrm{old}}}\\); InstructGPT (PPO-ptx) had human raters prefer its 1.3B model to 175B GPT-3.",
    "DPO inverts the nonparametric optimum to \\(r=\\beta\\log(\\pi^*/\\pi_{\\mathrm{ref}})+\\beta\\log Z(x)\\), cancelling \\(Z(x)\\) in Bradley-Terry; its gradient weights \\(\\nabla\\log\\pi_\\theta(y_w)-\\nabla\\log\\pi_\\theta(y_l)\\) by \\(\\sigma(\\hat r_l-\\hat r_w)\\) (init loss \\(\\ln 2\\approx 0.693\\)).",
    "Learned-reward RLHF hits Goodhart over-optimization (driven by finite RM capacity/data in Gao et al. and label noise in AlpacaFarm) and mode collapse (lost entropy and calibration); guards are KL leashing/early stopping, RM ensembles, and PPO-ptx."
  ],
  "references": [
    {
      "label": "CS336 Lecture 15 trace (Hashimoto)",
      "url": "https://cs336.stanford.edu/lectures/?trace=lecture_15"
    },
    {
      "label": "Ouyang et al. 2022 — InstructGPT",
      "url": "https://arxiv.org/abs/2203.02155"
    },
    {
      "label": "Zhou et al. 2023 — LIMA: Less Is More for Alignment",
      "url": "https://arxiv.org/abs/2305.11206"
    },
    {
      "label": "Stiennon et al. 2020 — Learning to summarize from human feedback",
      "url": "https://arxiv.org/abs/2009.01325"
    },
    {
      "label": "Schulman et al. 2017 — Proximal Policy Optimization",
      "url": "https://arxiv.org/abs/1707.06347"
    },
    {
      "label": "Rafailov et al. 2023 — Direct Preference Optimization",
      "url": "https://arxiv.org/abs/2305.18290"
    },
    {
      "label": "Gao et al. 2023 — Scaling laws for reward model overoptimization",
      "url": "https://arxiv.org/abs/2210.10760"
    },
    {
      "label": "Dubois et al. 2023 — AlpacaFarm (length effects, over-optimization with noisy labels)",
      "url": "https://arxiv.org/abs/2305.14387"
    },
    {
      "label": "Gekhman et al. 2024 — Does fine-tuning LLMs on new knowledge encourage hallucinations?",
      "url": "https://arxiv.org/abs/2405.05904"
    },
    {
      "label": "Zhang et al. 2023 — Benchmarking LLMs for news summarization",
      "url": "https://arxiv.org/abs/2301.13848"
    },
    {
      "label": "Bianchi et al. 2023 — Safety-tuned LLaMAs",
      "url": "https://arxiv.org/abs/2309.07875"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "SFT",
      "q": "SFT maximizes \\(\\log p(y\\mid x)\\). For a pair with 40 prompt tokens and 60 response tokens, which tokens contribute loss terms?",
      "options": [
        "The 40 prompt tokens, each predicted from the response and earlier prompt",
        "The final response token, predicted from the prompt and rest of the response",
        "The 60 response tokens, each predicted from the prompt and earlier response",
        "All 100 tokens, each predicted from whatever precedes it in the sequence"
      ],
      "answer": 2,
      "explain": "\\(\\log p(y\\mid x)=\\sum_t \\log p(y_t\\mid x,y_{\\lt t})\\), so there is one term per response token and the prompt is conditioning only. Scoring all 100 tokens would maximize \\(\\log p(x,y)\\) instead."
    },
    {
      "id": 2,
      "section": "SFT",
      "q": "Which result would support LIMA's 'superficial alignment hypothesis'?",
      "options": [
        "1,000 curated examples beat 52,000 noisier ones on instruction following",
        "52,000 curated examples are needed before a model follows instructions",
        "52,000 noisier examples beat 1,000 curated ones on instruction following",
        "1,000 curated examples teach a model many facts missing from pretraining"
      ],
      "answer": 0,
      "explain": "The hypothesis says that knowledge and ability come from pretraining and alignment mostly teaches format and style, so a small curated set should go far. LIMA's 1,000 examples beat a 65B Alpaca reproduction trained on 52,000. Teaching new facts is the opposite of the claim."
    },
    {
      "id": 3,
      "section": "SFT data",
      "q": "A base model knows nothing about an obscure paper. Your SFT set contains a correct answer that cites it. What is the main risk?",
      "options": [
        "The model learns the paper quickly and then cites it for unrelated questions",
        "The model learns to refuse questions about papers that it does in fact know",
        "The model learns the new citation but forgets how to answer general queries",
        "The model learns to give confident citations even when it has none to recall"
      ],
      "answer": 3,
      "explain": "The form (answer confidently, add a citation) is easier to learn than the unknown fact, and it transfers to other questions the model cannot answer. Gekhman et al. found that unknown facts are learned slowly, not quickly, and that hallucination rises as they are fitted."
    },
    {
      "id": 4,
      "section": "SFT data",
      "q": "Two SFT models tie on MMLU, but one wins 60% of GPT-judge comparisons with answers twice as long. What is the best next step?",
      "options": [
        "Repeat the comparison with human raters, since length bias is a model artifact",
        "Repeat the comparison with length controlled, since judges favor long answers",
        "Drop MMLU from the evaluation, since it misses the quality that judges detect",
        "Call the winner more capable, since judge preferences track factual accuracy"
      ],
      "answer": 1,
      "explain": "Length is an obvious confounder: AlpacaFarm found that humans prefer the longer output 62% of the time and simulated GPT annotators 64%. Switching to human raters would therefore keep the bias."
    },
    {
      "id": 5,
      "section": "Why RL",
      "q": "Labelers write mediocre answers but can tell which of two answers is better. Why can RLHF end up above their writing, while the SFT objective gives no push beyond it?",
      "options": [
        "SFT has no KL penalty; RLHF's KL penalty pushes the policy away from the reference",
        "SFT's optimum is the labelers' own distribution; RLHF's optimum is set by a reward",
        "SFT learns from one labeler at a time; RLHF averages all labelers into one reference",
        "SFT weights every token equally; RLHF gives extra weight to tokens the labelers wrote"
      ],
      "answer": 1,
      "explain": "Cross-entropy is minimized by reproducing the demonstrators, mistakes included. RLHF maximizes a score learned from comparisons, so it can favor answers nobody wrote. The KL penalty does the reverse of pushing the policy away: it holds the policy near the reference."
    },
    {
      "id": 6,
      "section": "Why RL",
      "q": "Which observation is direct evidence of a generation-verification gap in people?",
      "options": [
        "A rater prefers the longer of two summaries whatever its content is",
        "A reward model ranks its training pairs well but fails on unseen pairs",
        "A policy takes longer to write a summary than a model takes to score it",
        "A writer prefers the model's summary to the one they wrote themselves"
      ],
      "answer": 3,
      "explain": "The gap means that people do not always write what they would prefer when judging. Zhang et al. (2023) saw this for news summarization. Preferring longer text is a judging bias, not a difference between writing and judging."
    },
    {
      "id": 7,
      "section": "Reward model",
      "q": "A reward model scores \\(r(x,y_w)=2\\) and \\(r(x,y_l)=1\\). What is \\(P(y_w\\succ y_l\\mid x)\\) under Bradley-Terry?",
      "options": [
        "About 0.73",
        "About 0.88",
        "About 0.27",
        "About 0.67"
      ],
      "answer": 0,
      "explain": "\\(\\sigma(2-1)=1/(1+e^{-1})\\approx 0.73\\). Using the score ratio \\(2/(2+1)\\) gives 0.67, \\(\\sigma(2)\\) alone gives 0.88, and reversing the difference gives 0.27."
    },
    {
      "id": 8,
      "section": "Reward model",
      "q": "You raise \\(\\beta\\) sharply in \\(\\mathbb{E}[r]-\\beta\\,\\mathrm{KL}(\\pi_\\theta\\,\\|\\,\\pi_{\\mathrm{ref}})\\). What should you expect?",
      "options": [
        "The reward model is pulled toward the reference and its scores shrink",
        "The policy moves further from the SFT model and gains more proxy reward",
        "The policy stays closer to the SFT model and gains less proxy reward",
        "The policy loses entropy faster and settles on a few high-scoring outputs"
      ],
      "answer": 2,
      "explain": "A larger \\(\\beta\\) makes leaving \\(\\pi_{\\mathrm{ref}}\\) more expensive, so the policy gives up some proxy reward to stay near it. The penalty acts on the policy; the reward model is frozen."
    },
    {
      "id": 9,
      "section": "PPO",
      "q": "A token has \\(\\hat{A}=+1\\), \\(\\epsilon=0.2\\), and its ratio \\(\\rho\\) has already reached 1.5. What does PPO's clipped term give?",
      "options": [
        "1.5, with a gradient raising \\(\\rho\\)",
        "1.2, with a gradient lowering \\(\\rho\\)",
        "1.5, with zero gradient",
        "1.2, with zero gradient"
      ],
      "answer": 3,
      "explain": "\\(\\min(1.5,\\,1.2)=1.2\\). The clipped branch is constant in \\(\\theta\\), so this term stops pushing \\(\\rho\\) up but does not pull it back."
    },
    {
      "id": 10,
      "section": "PPO",
      "q": "What problem with the vanilla policy gradient do TRPO and PPO mainly address?",
      "options": [
        "Large or repeated updates can carry the policy too far from its samples",
        "Rewards that depend on sampled tokens cannot be differentiated",
        "Rewards given only at the final token leave earlier tokens untrained",
        "Actions sampled from the policy make its gradient estimate biased"
      ],
      "answer": 0,
      "explain": "The gradient estimate is only valid near the policy that produced the samples, so TRPO adds a KL trust region and PPO a clipped ratio. Vanilla policy gradient is unbiased and never differentiates the reward, so those two are not problems it has."
    },
    {
      "id": 11,
      "section": "InstructGPT",
      "q": "Which finding did the InstructGPT paper report?",
      "options": [
        "Its 1.3B model matched the 175B GPT-3 by using SFT alone",
        "Human raters preferred the 175B GPT-3 to its 1.3B model",
        "Human raters preferred its 1.3B model to the 175B GPT-3",
        "Its 1.3B model beat the 175B GPT-3 on every NLP benchmark"
      ],
      "answer": 2,
      "explain": "Raters preferred the 1.3B PPO-ptx model to a GPT-3 over 100 times larger. The claim is about human preference, not benchmarks: RLHF lowered some benchmark scores, which is why the pretraining-loss mix (ptx) was added."
    },
    {
      "id": 12,
      "section": "DPO",
      "q": "You replace the PPO stage of an RLHF pipeline with DPO. Which parts can you delete?",
      "options": [
        "The reference model, the critic and the sampling loop",
        "The reward model, the critic and the sampling loop",
        "The reward model, the critic and the reference model",
        "The preference pairs, the critic and the reward model"
      ],
      "answer": 1,
      "explain": "DPO expresses the reward through \\(\\pi_\\theta/\\pi_{\\mathrm{ref}}\\) and trains on a fixed set of pairs. It therefore still needs the frozen reference and the preference data, but no reward model, critic or rollouts."
    },
    {
      "id": 13,
      "section": "DPO",
      "q": "Why does DPO never need to compute the partition function \\(Z(x)\\)?",
      "options": [
        "It does not depend on the prompt, so it is a constant with no gradient",
        "It equals the reference likelihood, so one forward pass already gives it",
        "It is close to 1 for the small values of \\(\\beta\\) used, so it can be dropped",
        "It is the same for both responses, so it cancels in the reward difference"
      ],
      "answer": 3,
      "explain": "The implied reward is \\(\\beta\\log(\\pi/\\pi_{\\mathrm{ref}})+\\beta\\log Z(x)\\), and Bradley-Terry uses only \\(r(x,y_w)-r(x,y_l)\\). \\(Z(x)\\) does depend on the prompt; what matters is that it does not depend on the response."
    },
    {
      "id": 14,
      "section": "DPO",
      "q": "DPO's implied rewards are 3 (chosen) and 0 (rejected) for pair 1, and 0 (chosen) and 3 (rejected) for pair 2. How do their gradient weights compare?",
      "options": [
        "Pair 2's weight is about 20 times pair 1's",
        "The two weights are equal, as both gaps are 3",
        "Pair 1's weight is about 20 times pair 2's",
        "Pair 2's weight is about 3 times pair 1's"
      ],
      "answer": 0,
      "explain": "The weight is \\(\\sigma(\\hat r_l-\\hat r_w)\\): \\(\\sigma(-3)\\approx 0.047\\) for pair 1 and \\(\\sigma(3)\\approx 0.953\\) for pair 2, a ratio of about 20. The mis-ranked pair dominates; the sign of the gap matters, not just its size."
    },
    {
      "id": 15,
      "section": "Pitfalls",
      "q": "Gao et al. train a proxy reward model on labels from a 'gold' one, then optimize the policy against the proxy. What happens as KL from the initial policy grows?",
      "options": [
        "Gold score keeps rising while proxy score peaks and then falls",
        "Proxy score keeps rising while gold score peaks and then falls",
        "Proxy and gold scores rise together and then level off together",
        "Proxy and gold scores fall together as the KL penalty takes over"
      ],
      "answer": 1,
      "explain": "The policy increasingly finds outputs that the proxy over-scores, so the two come apart (Goodhart's law). The gap grows with KL and shrinks with more reward-model data and parameters."
    },
    {
      "id": 16,
      "section": "Pitfalls",
      "q": "After RLHF, 100 samples for the same open-ended prompt come back nearly identical. Which explanation fits best?",
      "options": [
        "The reward model saw pairs, so it can score just two answers per prompt",
        "The SFT loss masked the prompts, so the policy learned to ignore them",
        "The objective favors high-reward outputs and does not ask for diversity",
        "The KL penalty was set too high, so the policy copied the reference model"
      ],
      "answer": 2,
      "explain": "Maximizing reward concentrates probability on a few high-scoring outputs, which costs entropy and calibration. A high KL penalty would have the opposite effect, because it keeps the policy near the more diverse reference."
    }
  ]
});
