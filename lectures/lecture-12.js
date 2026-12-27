/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 12,
  "estMinutes": 21,
  "topics": [
    "perplexity",
    "exam benchmarks",
    "Arena AI",
    "agent benchmarks",
    "ARC-AGI",
    "validity"
  ],
  "overview": "Before deciding what data to train on, you have to define what behavior you want. Given a fixed model, there is <strong>no one true evaluation</strong>: the core challenge is turning an abstract construct (capability, helpfulness, reasoning, safety) into a concrete metric that holds up under optimization pressure. Lecture 12 walks through perplexity and bits-per-byte, exam benchmarks (MMLU to HLE), open-ended chat and Arena AI, agentic benchmarks and scaffolds, ARC-AGI, safety, ecological validity, and contamination.",
  "sections": [
    {
      "id": "framing",
      "title": "What makes a model good?",
      "blocks": [
        {
          "p": "Previous lectures covered how to train and serve a language model. The missing piece is training data, and data determines behavior: code-heavy corpora produce coding skill, multilingual corpora broaden language coverage, and DNA sequences do not yield an English assistant. Before picking data, you have to state what good behavior looks like."
        },
        {
          "p": "Evaluation looks mechanical on the surface: pick prompts, collect model responses, compute accuracy. In practice, it is the control signal steering the whole field. The core problem is translating an <strong>abstract construct</strong> (intelligence, helpfulness, reasoning, safety) into a <strong>concrete metric</strong>."
        },
        {
          "p": "Different definitions of \"good\" produce different rankings, even on the same models:"
        },
        {
          "list": [
            "<strong>Aggregate benchmarks</strong>: composite capability scores across standardized tests (Artificial Analysis Intelligence Index).",
            "<strong>Capability per dollar</strong>: benchmark score plotted against inference cost (Artificial Analysis price-performance frontier).",
            "<strong>Human preference</strong>: which response people pick in blind head-to-head comparisons (Arena AI, formerly Chatbot Arena).",
            "<strong>Revealed usage</strong>: which models developers actually route traffic to and pay for (OpenRouter rankings)."
          ]
        },
        {
          "callout": "There is no one true evaluation. A benchmark score, a cost-adjusted frontier, a preference leaderboard, and live market share answer different questions. Every metric you optimize becomes a target and shapes what gets built next.",
          "kind": "key"
        },
        {
          "quote": "When a measure becomes a target, it ceases to be a good measure.",
          "cite": "Goodhart's law (Strathern's formulation)"
        }
      ]
    },
    {
      "id": "perplexity",
      "title": "Perplexity and bits-per-byte",
      "blocks": [
        {
          "p": "A language model is a probability distribution \\(p(x)\\) over token sequences. Its intrinsic metric is <strong>perplexity</strong>: the inverse geometric-mean probability assigned to a held-out dataset \\(D\\), equivalently the exponential of average per-token negative log-likelihood."
        },
        {
          "math": "\\text{PPL}(D) = \\left(\\frac{1}{p(D)}\\right)^{1/|D|} = \\exp\\!\\left(-\\frac{1}{|D|}\\sum_{i=1}^{|D|} \\ln p(x_i \\mid x_{1:i-1})\\right)"
        },
        {
          "p": "Perplexity acts as an effective branching factor: \\(\\text{PPL} = k\\) means the model is as uncertain as choosing uniformly among \\(k\\) tokens at each step. Classical language modeling used <strong>in-distribution</strong> splits on Penn Treebank (Wall Street Journal), WikiText-103 (Wikipedia), and the One Billion Word Benchmark (WMT11 news, EuroParl, UN). Pure CNN+LSTM models drove One Billion Word perplexity from 51.3 down to 30.0 (Jozefowicz et al., 2016)."
        },
        {
          "p": "<strong>GPT-2</strong> shifted the field to <strong>zero-shot out-of-distribution</strong> evaluation: trained on WebText (40 GB of web pages linked from Reddit) and evaluated without fine-tuning on those standard test sets. Broad transfer beat specialized in-domain models on small datasets like Penn Treebank (35.76 vs 46.54), while trailing on the much larger One Billion Word Benchmark (42.16 vs 21.8). Transfer helps most when in-domain training data is scarce."
        },
        {
          "h": "The case for perplexity, and its limits"
        },
        {
          "p": "The maximalist argument (\"perplexity is all you need\") rests on the cross-entropy decomposition \\(\\mathbb{E}_{x\\sim t}[-\\ln p(x)] = H(t) + D_{\\text{KL}}(t \\| p)\\). Perplexity reaches its unique floor \\(\\exp(H(t))\\) (with \\(H(t)\\) in nats; the lecture writes \\(H(t)\\) for short) if and only if \\(p = t\\). A model matching the true distribution \\(t\\) could solve any task by conditioning on \\(p(\\text{solution} \\mid \\text{problem})\\)."
        },
        {
          "p": "In practice, full-sequence perplexity penalizes every token equally. In <em>\"Stanford was founded in 1885\"</em>, predicting <em>1885</em> tests factual knowledge, while predicting <em>founded</em> may be irrelevant to the task. <strong>Conditional perplexity</strong> focuses probability mass on response tokens alone: \\(\\text{PPL}(y \\mid q) = p(y \\mid q)^{-1/|y|}\\) (note that the lecture script omits the minus sign in the exponent, which would give geometric-mean probability rather than perplexity)."
        },
        {
          "p": "Several classic benchmarks are perplexity in disguise: <strong>LAMBADA</strong> asks for a passage's final word using broad discourse context, and <strong>HellaSwag</strong> selects the most plausible continuation from four candidates by comparing likelihoods."
        },
        {
          "h": "Tokenizer comparability: bits-per-byte"
        },
        {
          "p": "Per-token perplexity depends on the vocabulary. A finer tokenizer splits the same text into more, lower-information tokens, lowering per-token perplexity without assigning any higher probability to the underlying text. Comparing models with different tokenizers requires normalizing by raw UTF-8 <strong>bytes</strong>:"
        },
        {
          "math": "\\text{bits-per-byte (BPB)} = \\frac{1}{n_{\\text{bytes}}}\\sum_{i=1}^{|D|} \\bigl(-\\log_2 p(x_i \\mid x_{1:i-1})\\bigr)"
        },
        {
          "code": "import math, torch\nimport torch.nn.functional as F\n\ndef bits_per_byte(logits, targets, n_bytes):\n    # logits: (T, V), targets: (T,) token ids; n_bytes: raw UTF-8 byte count\n    nll = F.cross_entropy(logits, targets, reduction='sum')   # nats (base e)\n    return (nll / n_bytes) / math.log(2), nll                 # base-2, per raw byte\n\nbpb, nll = bits_per_byte(logits, targets, n_bytes)\nppl = torch.exp(nll / targets.numel())   # tokenizer-dependent\n# BPB normalizes by bytes -> comparable across tokenizers (The Pile, Gopher)",
          "lang": "python"
        },
        {
          "callout": "Running a perplexity leaderboard carries a trust problem: you receive log-probabilities from a submitted model and must trust that its distribution is properly normalized (sums to 1). On downstream tasks, you simply send a prompt, inspect the returned text, and grade it externally. Perplexity still remains indispensable during training because it yields smooth scaling curves.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "multiple-choice",
      "title": "Exam benchmarks and scoring subtleties",
      "blocks": [
        {
          "p": "Like human exams, standardized benchmarks give evaluators control over subject and difficulty, with unambiguous answers that are easy to grade. As frontier models saturate each exam, the field builds a harder successor:"
        },
        {
          "table": {
            "head": [
              "Benchmark",
              "Format & construction",
              "Key numbers"
            ],
            "rows": [
              [
                "<strong>MMLU</strong> (2021)",
                "57 subjects (math, US history, law, morality), 4-choice MC from freely available online sources; evaluated few-shot on GPT-3",
                "Tests broad <em>knowledge</em> more than language understanding; 25% guess floor; now saturated"
              ],
              [
                "<strong>MMLU-Pro</strong> (2024)",
                "Removes noisy/trivial MMLU items, expands 4 choices to 10, evaluated with chain-of-thought (CoT)",
                "Drops contemporary model accuracy by <strong>16 to 33 percentage points</strong> relative to MMLU; ~10% guess floor"
              ],
              [
                "<strong>GPQA</strong> (2023)",
                "\"Google-proof\" 4-choice Q&amp;A written by 61 PhD contractors from Upwork",
                "PhD experts: <strong>65%</strong>; non-experts (30 min + Google): <strong>34%</strong>; GPT-4: <strong>39%</strong>"
              ],
              [
                "<strong>Humanity's Last Exam (HLE)</strong> (2025)",
                "2,500 multimodal, multi-subject MC + short-answer items; $500K prize pool + co-authorship; filtered by frontier LLMs across multiple review stages",
                "Designed for headroom where MMLU, MATH, and GPQA have saturated"
              ]
            ]
          }
        },
        {
          "h": "Multiple-choice and generative scoring subtleties"
        },
        {
          "p": "Even on a fixed multiple-choice exam, the scoring harness can shift results by several points:"
        },
        {
          "list": [
            "<strong>Answer-letter scoring</strong> compares <code>p('A')</code> through <code>p('D')</code>. It tests symbol binding and suffers from letter and position bias.",
            "<strong>Answer-text (cloze) scoring</strong> computes the likelihood of each full option string. Raw joint probability favors shorter options, so harnesses divide by token count, by UTF-8 bytes (<code>acc_norm</code> in EleutherAI's harness), or by unconditional likelihood (GPT-3's PMI normalization: \\(\\log p(a \\mid q) - \\log p(a \\mid \\text{ctx}_0)\\)).",
            "<strong>Generate-then-extract (CoT)</strong> lets the model reason before outputting a choice, trading extra compute for accuracy while introducing regex/parser brittleness."
          ]
        },
        {
          "code": "def score_choice(model, q, answer):\n    lp = logprob(model, prompt=q, cont=answer)   # sum_t log p(a_t | q, a_<t)\n    return {\n        'raw':        lp,                                     # biased toward short answers\n        'token_norm': lp / n_tokens(answer),                  # tokenizer-dependent\n        'byte_norm':  lp / n_bytes(answer),                   # harness acc_norm, tokenizer-agnostic\n        'pmi':        lp - logprob(model, 'Answer:', answer), # GPT-3 unconditional norm\n    }\n\npred = max(choices, key=lambda c: score_choice(model, q, c)['byte_norm'])",
          "lang": "python"
        },
        {
          "callout": "A 2023 Hugging Face audit traced multi-point MMLU gaps for the exact same weights to harness differences: HELM and the original MMLU code scored the answer letter, while the EleutherAI harness version then in use scored the full answer text. Report the harness, normalization, extraction rule, and shot count alongside any exam score.",
          "kind": "pitfall"
        },
        {
          "p": "Free-form verifiable exams (GSM8K's 1,319 test math problems, MATH, coding benchmarks) remove the recognition shortcut and guess floor. When sampling \\(n \\ge k\\) attempts per problem of which \\(c\\) pass, estimate \\(\\text{pass@}k\\) with the unbiased hypergeometric estimator of Chen et al. (2021) rather than the biased plug-in \\(1 - (1 - c/n)^k\\):"
        },
        {
          "math": "\\widehat{\\text{pass@}k} = \\mathbb{E}_{\\text{problems}}\\!\\left[1 - \\frac{\\binom{n - c}{k}}{\\binom{n}{k}}\\right] = \\mathbb{E}_{\\text{problems}}\\!\\left[1 - \\prod_{i=n-c+1}^{n}\\left(1 - \\frac{k}{i}\\right)\\right]"
        },
        {
          "callout": "Multiple-choice exams can be made arbitrarily hard (GPQA, HLE), yet they miss how people actually use AI assistants: real requests are open-ended and rarely have one canonical answer string.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "judges-arena",
      "title": "Open-ended chat, Arena AI, and LM judges",
      "blocks": [
        {
          "p": "Consider a realistic user prompt: <em>\"I would like to make a beet salad with goat cheese. What kind of herbs would work well and what would not work well?\"</em> Many well-organized, accurate answers exist. Exact-match grading breaks down, so chat benchmarks turn to pairwise preferences and automated judges."
        },
        {
          "h": "Arena AI (formerly Chatbot Arena) and Elo ratings"
        },
        {
          "p": "A live visitor types their own prompt, sees anonymized replies from two random models, and votes on which response is better. Arena fits a Bradley–Terry / Elo model to maximize the likelihood of all pairwise outcomes:"
        },
        {
          "math": "P(A \\text{ beats } B) = \\frac{1}{1 + 10^{(R_B - R_A)/400}} = \\sigma(\\beta_A - \\beta_B), \\qquad R = \\frac{400}{\\ln 10}\\,\\beta"
        },
        {
          "p": "Only rating differences matter: a 100-point gap corresponds to a ~64% win rate, and a 400-point gap to ~91%. Because any connected graph of comparisons determines all ratings, models do not have to answer the same prompts, making the leaderboard dynamic as new models arrive."
        },
        {
          "anim": "elovote"
        },
        {
          "chart": "elovotes"
        },
        {
          "p": "Arena captures real-world prompts because users get free access to frontier models, but its signal is noisy: the user base is uncontrolled and open to selection bias or spam; binary preference conflates style and correctness; and a user asking a question they cannot answer often cannot verify accuracy, rewarding confident tone and <strong>sycophancy</strong>."
        },
        {
          "code": "import numpy as np\n\ndef bootstrap_elo(battles, B=1000):\n    # battles: list of (model_a, model_b, winner)\n    ratings = []\n    for _ in range(B):\n        sample = resample(battles)                  # N battles with replacement\n        ratings.append(fit_bradley_terry(sample))   # one anchor model fixed\n    lo, hi = np.percentile(ratings, [2.5, 97.5], axis=0)\n    return lo, hi   # for a specific pair, bootstrap r_a - r_b directly",
          "lang": "python"
        },
        {
          "h": "LM-as-judge: AlpacaEval 2.0 and WildBench"
        },
        {
          "list": [
            "<strong>AlpacaEval</strong> (805 instructions): computes win rate against a GPT-4 Preview baseline judged by GPT-4 Preview. Early LM judges heavily favored longer responses, inviting leaderboard gaming. <strong>AlpacaEval 2.0</strong> fits a regression to debias length, raising Spearman correlation with Arena from 0.94 to 0.98.",
            "<strong>WildBench</strong> (1,024 prompts sampled from 1M real human-chatbot conversations): uses GPT-4 Turbo as a judge paired with a prompt-specific <strong>checklist</strong> — effectively chain-of-thought for judging — and correlates strongly with Arena.",
            "<strong>IFEval</strong> (verifiable format constraints such as paragraph counts or forbidden letters): fully automatic and cheap, though it checks surface form rather than semantic accuracy."
          ]
        },
        {
          "callout": "Pairwise comparisons between similar responses carry higher signal than absolute 1–10 scores, and checklists improve reliability for both human and LM judges. Still, audit LM judges for three standard biases: <strong>position bias</strong> (mitigate by swapping answer order and averaging), <strong>verbosity bias</strong> (control for length), and <strong>self-preference</strong> (avoid judging a contestant with its own model family without calibration).",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "agents",
      "title": "Agentic benchmarks and scaffolds",
      "blocks": [
        {
          "p": "Chat benchmarks evaluate what language models <strong>say</strong>. Agentic benchmarks evaluate what systems <strong>do</strong> when given tools, a persistent environment, and multiple turns to iterate."
        },
        {
          "math": "\\text{Agent} = \\text{Language Model} + \\text{Agent Scaffold}"
        },
        {
          "table": {
            "head": [
              "Benchmark",
              "Environment & tasks",
              "Grading & difficulty signal"
            ],
            "rows": [
              [
                "<strong>SWE-bench</strong> (2023)",
                "2,294 tasks across 12 Python repositories; given codebase + issue, submit a PR",
                "Hidden unit tests check whether the issue is fixed without regressions"
              ],
              [
                "<strong>Terminal-Bench</strong> (2026)",
                "Universal computer terminal environments; 229 tasks crowdsourced from 93 contributors (<strong>89 tasks</strong> in Terminal-Bench 2.0)",
                "End-state container tests; human solve times span ~1 hour to over a week"
              ],
              [
                "<strong>CyBench</strong> (2024)",
                "40 Capture the Flag (CTF) cybersecurity tasks",
                "Flag recovery; uses human first-solve time as a difficulty proxy"
              ],
              [
                "<strong>MLE-bench</strong> (2024)",
                "75 Kaggle machine learning competitions (data processing, training, tuning)",
                "Held-out competition metric / medal thresholds"
              ]
            ]
          }
        },
        {
          "anim": "agentrun"
        },
        {
          "h": "Why agent scaffolds move the needle"
        },
        {
          "p": "A naive agent loop appends every tool output into one growing prompt until the context fills up. Modern scaffolds dramatically expand what the same base model can solve using four mechanisms:"
        },
        {
          "list": [
            "<strong>Explicit planning</strong>: maintain a structured todo list and check off completed steps.",
            "<strong>Hierarchical delegation</strong>: spin up sub-agents with a clean, scoped context and return only their summary.",
            "<strong>Persistent memory</strong>: read and write notes or intermediate artifacts to files on disk rather than keeping everything in context.",
            "<strong>Extreme context engineering</strong>: detailed instructions specifying process, retries, verification, and tool usage."
          ]
        },
        {
          "callout": "Evaluating an agent evaluates the <strong>model and scaffold together</strong>. On Terminal-Bench and MLE-bench, the same model weights score substantially differently under different harnesses. Always report the model, scaffold, tool permissions, and token/time budget.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "reasoning-and-safety",
      "title": "Pure reasoning and safety evaluation",
      "blocks": [
        {
          "h": "Pure reasoning: ARC-AGI"
        },
        {
          "p": "Every benchmark above blends reasoning with linguistic and world knowledge. <strong>ARC-AGI</strong> tries to isolate fluid reasoning: tasks are intended to be 100% solvable by humans, and each puzzle is unique so memorizing facts does not help. (Do not confuse ARC-AGI with AI2's ARC grade-school science multiple-choice set.)"
        },
        {
          "list": [
            "<strong>ARC-AGI-1 (2019)</strong>: grid-transformation puzzles inferred from a few input-output examples. Standard pretrained language models barely moved the needle for years; reasoning models (o1, o3) drove a sharp takeoff.",
            "<strong>ARC-AGI-2 (March 2025)</strong>: demands deeper multi-step symbolic reasoning, pulling scores back down.",
            "<strong>ARC-AGI-3 (March 2026)</strong>: moves from static grids to interactive environments where the solver must explore and act."
          ]
        },
        {
          "p": "Even here, cleanly separating reasoning from priors is difficult, and ARC-AGI is bounded by human-solvable puzzles rather than superhuman tasks such as open research mathematics. Its strength is exposing clear capability gaps in current models."
        },
        {
          "h": "Safety evaluation and dual-use risks"
        },
        {
          "p": "Unlike automotive crash tests, AI safety has no single settled specification. Current benchmarks probe refusal, policy compliance, and adversarial robustness:"
        },
        {
          "list": [
            "<strong>HarmBench</strong> (2024): 510 harmful behaviors that violate laws or social norms.",
            "<strong>AIR-Bench</strong> (2024): built from regulatory frameworks and company policies, organized into <strong>314 risk categories</strong> and <strong>5,694 prompts</strong>.",
            "<strong>Jailbreaking via GCG</strong> (Greedy Coordinate Gradient, Zou et al. 2023): discrete optimization automatically finds adversarial prompt suffixes that bypass refusal training — and suffixes optimized on open-weight models (Llama) transfer to closed models (GPT-4)."
          ]
        },
        {
          "callout": "Safety is strongly contextual across countries, laws, and norms, and spans far more than refusal: medical or legal hallucinations, sycophancy, assisting crimes, inequality, and eroding critical thinking. It is also <strong>dual-use</strong>: a capable cybersecurity agent (such as Mythos) can both find vulnerabilities for defense and exploit them for attack.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "validity-and-compute",
      "title": "Realism, validity, compute, and rules of the game",
      "blocks": [
        {
          "h": "Ecological validity: realism vs. privacy"
        },
        {
          "p": "<strong>Ecological validity</strong> asks how closely an evaluation matches real deployment. Exams like GPQA are clean and controlled but far from everyday work; Arena prompts come from real visitors but from an uncontrolled population. Three efforts push closer to actual usage:"
        },
        {
          "list": [
            "<strong>GDPVal</strong> (OpenAI, 2025): tasks across <strong>44 occupations</strong> from the top <strong>9 US GDP sectors</strong>, authored by professionals averaging ~14 years of experience.",
            "<strong>MedHELM</strong> (2025): replaces standardized medical exams with <strong>121 clinical tasks</strong> sourced from <strong>29 clinicians</strong> across public and private datasets.",
            "<strong>Clio</strong> (Anthropic, 2024): uses language models to cluster and report aggregate patterns from real user traffic without exposing individual conversations."
          ]
        },
        {
          "p": "Realism and privacy pull in opposite directions: the highest-fidelity evaluation is a company's real query stream, which usually contains sensitive personal or proprietary data that cannot be released publicly."
        },
        {
          "h": "Validity: train-test overlap and dataset quality"
        },
        {
          "p": "Before foundation models, ImageNet and SQuAD enforced clear train-test splits. Today models train on undisclosed web-scale corpora, so benchmark items can leak into pretraining. On GSM1k — freshly written arithmetic problems matching GSM8K — some model families dropped by up to 8 percentage points, pointing to partial memorization (while many frontier models barely moved). Four defenses counter contamination:"
        },
        {
          "list": [
            "<strong>Infer overlap from the model</strong>: the <strong>exchangeability test</strong> (Oren et al., 2023) checks whether a model assigns unusually high likelihood to a benchmark's published example order compared with random shuffles.",
            "<strong>Reporting norms</strong>: model providers should publish train-test overlap checks and confidence intervals alongside scores.",
            "<strong>Fresh evals</strong>: LiveCodeBench and UncheatableEval collect newly created items after cutoffs (though timestamps are not airtight when content is copied from older sources).",
            "<strong>Private evals</strong>: internal codebases and personal writings stay off the web — especially practical for perplexity, which needs no labels."
          ],
          "ordered": true
        },
        {
          "p": "Sampling noise also bounds what any score can prove. For accuracy \\(p\\) on \\(n\\) independent questions, the 95% margin of error is roughly:"
        },
        {
          "math": "\\pm 1.96\\,\\sqrt{\\frac{p(1-p)}{n}}"
        },
        {
          "chart": "evalmargin"
        },
        {
          "p": "<strong>Dataset and harness quality</strong> is a separate validity failure. Audits of broken labels and ambiguous specs led to <strong>SWE-bench Verified</strong> and <strong>Platinum</strong> benchmark editions. Agentic benchmarks are even harder to vet: weak unit tests can let a trivial agent pass without solving the task. Tools like <strong>Docent</strong> use LMs to inspect agent execution traces and surface harness bugs or reward hacking."
        },
        {
          "h": "Test-time compute and stating the rules of the game"
        },
        {
          "p": "Spending more inference compute — chain-of-thought, <strong>self-consistency</strong> (sample \\(N\\) chains and majority-vote), or best-of-\\(N\\) — raises accuracy on the exact same weights. Any comparison must fix the test-time budget or plot accuracy against compute."
        },
        {
          "code": "from collections import Counter\n\ndef self_consistency(model, prompt, n=40, temperature=0.7):\n    answers = []\n    for _ in range(n):\n        cot = model.sample(prompt, temperature=temperature)\n        answers.append(extract_final_answer(cot))\n    return Counter(answers).most_common(1)[0][0]   # trades inference FLOPs for accuracy",
          "lang": "python"
        },
        {
          "chart": "voting"
        },
        {
          "p": "Every evaluation decision comes back to two questions: <strong>what is the purpose?</strong> and <strong>what entity are we evaluating?</strong>"
        },
        {
          "list": [
            "<strong>Four purposes</strong>: (1) a user or company making a purchase decision, (2) researchers measuring raw capabilities, (3) stakeholders weighing benefits and harms for business and policy, and (4) developers gathering diagnostic feedback to improve the next model.",
            "<strong>Methods vs. models/systems vs. agents</strong>: classic ML evaluated <em>methods</em> on fixed train-test splits; modern leaderboards mostly evaluate finished <em>models or systems</em> where training data and compute are unconstrained. Rare modern method-evals — such as the <strong>nanoGPT speedrun</strong> (fixed data, minimize wall-clock time to a target validation loss) and <strong>DataComp-LM</strong> (fixed training pipeline, optimize the data) — restore apples-to-apples algorithmic comparison."
          ]
        },
        {
          "callout": "Evaluating methods drives algorithmic research; evaluating models and agents helps downstream users. Both are valuable, provided you state the rules of the game explicitly: construct, data rules, scaffold, test-time budget, and validity checks.",
          "kind": "key"
        }
      ]
    }
  ],
  "takeaways": [
    "<strong>Construct to metric:</strong> there is no one true evaluation. Match the benchmark to the decision (purchase, research capability, policy/safety, developer feedback) and state whether you are comparing methods, models, or agents.",
    "<strong>Perplexity and BPB:</strong> \\(\\text{PPL} = \\exp(\\text{mean per-token NLL})\\) with floor \\(\\exp(H(t))\\) (nats). Conditional perplexity targets response tokens, perplexity leaderboards require trusting normalized probabilities, and cross-tokenizer comparisons require <strong>bits-per-byte</strong>.",
    "<strong>Exams and saturation:</strong> MMLU → MMLU-Pro (10 choices + CoT, −16 to −33 pts) → GPQA (PhD 65% vs non-expert + Google 34%) → HLE (2,500 items, $500K pool). Answer-letter vs cloze scoring and length/PMI normalization shift MMLU by several points.",
    "<strong>Open-ended chat &amp; judges:</strong> Arena AI fits Elo (100-point gap ≈ 64% win rate) to real pairwise votes but conflates style/sycophancy with accuracy; bootstrap rating <em>differences</em> for close pairs. AlpacaEval 2.0 debiases length via regression; WildBench adds prompt-specific checklists.",
    "<strong>Agentic evaluation:</strong> \\(\\text{Agent} = \\text{LM} + \\text{Scaffold}\\) (SWE-bench, Terminal-Bench, CyBench, MLE-bench). Planning checklists, sub-agent delegation, persistent file memory, and context engineering move scores without changing weights.",
    "<strong>Pure reasoning, safety &amp; realism:</strong> ARC-AGI 1–3 isolates reasoning from world knowledge; HarmBench, AIR-Bench, and GCG (open-to-closed transfer) probe safety amid dual-use risks; GDPVal, MedHELM, and Clio trade off ecological validity against privacy.",
    "<strong>Validity &amp; compute:</strong> defend against contamination with exchangeability tests, reporting norms, fresh evals, and private evals; audit benchmark bugs and agent traces (SWE-bench Verified, Platinum, Docent); match test-time compute (CoT, pass@k, majority voting)."
  ],
  "references": [
    {
      "label": "CS336 Lecture 12 source (Percy Liang)",
      "url": "https://github.com/stanford-cs336/lectures/blob/main/lecture_12.py"
    },
    {
      "label": "Hendrycks et al. 2021 — MMLU",
      "url": "https://arxiv.org/abs/2009.03300"
    },
    {
      "label": "Wang et al. 2024 — MMLU-Pro",
      "url": "https://arxiv.org/abs/2406.01574"
    },
    {
      "label": "Rein et al. 2023 — GPQA",
      "url": "https://arxiv.org/abs/2311.12022"
    },
    {
      "label": "Phan et al. 2025 — Humanity's Last Exam",
      "url": "https://arxiv.org/abs/2501.14249"
    },
    {
      "label": "Chiang et al. 2024 — Chatbot Arena",
      "url": "https://arxiv.org/abs/2403.04132"
    },
    {
      "label": "Dubois et al. 2024 — Length-Controlled AlpacaEval",
      "url": "https://arxiv.org/abs/2404.04475"
    },
    {
      "label": "Lin et al. 2024 — WildBench",
      "url": "https://arxiv.org/abs/2406.04770"
    },
    {
      "label": "Jimenez et al. 2023 — SWE-bench",
      "url": "https://arxiv.org/abs/2310.06770"
    },
    {
      "label": "Terminal-Bench (2026)",
      "url": "https://arxiv.org/abs/2601.11868"
    },
    {
      "label": "Zou et al. 2023 — Universal Adversarial Attacks (GCG)",
      "url": "https://arxiv.org/abs/2307.15043"
    },
    {
      "label": "Oren et al. 2023 — Proving Test Set Contamination",
      "url": "https://arxiv.org/abs/2310.17623"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Framing",
      "q": "A company is choosing a model for its customer-support chatbot. In the lecture's framing, what matters most when picking an evaluation?",
      "options": [
        "Whether its scores are published by most model providers",
        "Whether its questions span many graduate-level subjects",
        "Whether its rankings agree with held-out perplexity",
        "Whether its inputs and scoring match the intended use"
      ],
      "answer": 3,
      "explain": "There is no one true evaluation: every metric operationalizes a specific construct for a specific decision. A purchase decision requires inputs, cost accounting, and grading aligned with the deployment use case."
    },
    {
      "id": 2,
      "section": "Perplexity",
      "q": "A model assigns probabilities 1/2, 1/4, 1/8, and 1/4 to the four tokens of a test passage. What is its perplexity?",
      "options": [
        "2",
        "4",
        "8",
        "256"
      ],
      "answer": 1,
      "explain": "The sequence probability is 1/256, so perplexity is \\(256^{1/4} = 4\\). Here 2 is the average bits per token and 8 is the total bits."
    },
    {
      "id": 3,
      "section": "Perplexity",
      "q": "On the same 100-byte text, model A uses 25 tokens with per-token perplexity 5.0, while model B uses 50 tokens with per-token perplexity 2.5. Which model assigns higher probability to the text?",
      "options": [
        "A, because its total NLL across the text is lower",
        "B, because its per-token perplexity is much lower",
        "B, because its tokenizer splits text more finely",
        "Neither, because tokens times perplexity is equal"
      ],
      "answer": 0,
      "explain": "A's total NLL is \\(25 \\ln 5 \\approx 40.2\\) nats and B's is \\(50 \\ln 2.5 \\approx 45.8\\) nats, so A gives the text higher probability (lower bits-per-byte). B's lower per-token perplexity comes from predicting smaller pieces."
    },
    {
      "id": 4,
      "section": "Perplexity",
      "q": "Why does running a public perplexity leaderboard require more trust in submitted models than running a downstream accuracy leaderboard?",
      "options": [
        "Submitted probabilities must form a valid distribution",
        "Perplexity needs access to the model's training corpus",
        "Perplexity cannot be computed on text shorter than a page",
        "Submitted models can choose their own evaluation prompts"
      ],
      "answer": 0,
      "explain": "On a perplexity leaderboard, a dishonest submission could report inflated probabilities that do not sum to 1. Downstream accuracy only inspects generated text returned for a prompt."
    },
    {
      "id": 5,
      "section": "Exam benchmarks",
      "q": "Two evaluation harnesses report MMLU scores several points apart for the exact same weights. Which difference is the most likely cause?",
      "options": [
        "One batches the questions, the other evaluates them singly",
        "One keeps the question order fixed, the other shuffles it",
        "One scores the answer letter, the other the answer text",
        "One runs the weights in bf16, the other runs them in fp32"
      ],
      "answer": 2,
      "explain": "Answer-letter scoring tests symbol binding while cloze scoring evaluates the plausibility of the full option string. A 2023 Hugging Face audit traced multi-point MMLU gaps to this difference."
    },
    {
      "id": 6,
      "section": "Exam benchmarks",
      "q": "MMLU-Pro cut model accuracy by 16 to 33 points relative to MMLU. Which combination of changes drove that drop?",
      "options": [
        "Switching to open-ended grading and blocking chain-of-thought",
        "Expanding to 10 choices while filtering out trivial items",
        "Translating every question into code and adding a time limit",
        "Replacing academic topics with real customer-support logs"
      ],
      "answer": 1,
      "explain": "MMLU-Pro removed noisy or trivial MMLU questions, expanded from 4 options to 10 (lowering the guessing floor), and evaluated models with chain-of-thought."
    },
    {
      "id": 7,
      "section": "Chat & Arena",
      "q": "Two models on Arena AI have 95% bootstrap Elo intervals that overlap slightly. How should you test whether one truly outranks the other?",
      "options": [
        "Bootstrap the difference between the two models' ratings",
        "Compare the midpoints of the two individual intervals",
        "Rescale the Elo formula so that both intervals narrow",
        "Treat them as tied whenever their individual intervals touch"
      ],
      "answer": 0,
      "explain": "Two marginal 95% intervals can overlap slightly even when the 95% interval for the rating difference excludes zero. Always bootstrap the pairwise difference directly."
    },
    {
      "id": 8,
      "section": "Chat & Arena",
      "q": "Early LM judges on AlpacaEval rewarded verbose responses. How does AlpacaEval 2.0 mitigate length bias?",
      "options": [
        "By truncating every model response to a fixed token cap",
        "By instructing the judge prompt to ignore answer length",
        "By dropping prompts where response lengths differ sharply",
        "By fitting a regression to remove response-length bias"
      ],
      "answer": 3,
      "explain": "Length-controlled AlpacaEval models the judge's preference as a function of length difference and predicts win rate with the length difference set to zero, raising Spearman correlation with Arena to 0.98."
    },
    {
      "id": 9,
      "section": "Chat & Arena",
      "q": "WildBench pairs its GPT-4 Turbo judge with a prompt-specific checklist. What is the main benefit of adding that checklist?",
      "options": [
        "It replaces the judge model with exact string matching",
        "It guarantees the judge has no self-preference bias",
        "It breaks open-ended quality into concrete criteria",
        "It eliminates the need to collect real user prompts"
      ],
      "answer": 2,
      "explain": "A rubric or checklist acts like chain-of-thought for judging, breaking a vague prompt quality question into observable criteria for either human or LM judges."
    },
    {
      "id": 10,
      "section": "Agents",
      "q": "The same base model fails a Terminal-Bench task under a plain shell loop, then passes when a checklist prompt tells it to restore modified test data before finishing. What does this illustrate?",
      "options": [
        "Agent benchmarks grade model and scaffold together",
        "Terminal-Bench tests only syntax, not container state",
        "Shell tools cannot run reliably without fine-tuning",
        "Longer contexts always reduce agent task accuracy"
      ],
      "answer": 0,
      "explain": "An agent is a language model plus its scaffold (planning, delegation, file memory, context engineering). Changing the scaffold moves scores on the exact same weights."
    },
    {
      "id": 11,
      "section": "Agents",
      "q": "In modern agent scaffolds, why do systems delegate sub-tasks to hierarchical sub-agents instead of running everything in one loop?",
      "options": [
        "Sub-agents bypass hidden unit tests inside the container",
        "Sub-agents use smaller vocabularies with lower perplexity",
        "Sub-agents require fewer total tokens across all calls",
        "Sub-agents isolate noisy steps and return only results"
      ],
      "answer": 3,
      "explain": "Hierarchical delegation isolates noisy intermediate tool outputs inside a scoped sub-agent context and passes back only the distilled result to the main loop."
    },
    {
      "id": 12,
      "section": "Reasoning",
      "q": "What core construct is ARC-AGI designed to isolate, and why did each puzzle need to be unique?",
      "options": [
        "Broad factual recall, so web search cannot help",
        "Fluid reasoning, so memorization cannot solve it",
        "Multi-turn dialogue, so prompt templates cannot fit",
        "Code synthesis, so unit tests can grade it cleanly"
      ],
      "answer": 1,
      "explain": "ARC-AGI aims to separate reasoning from linguistic and world knowledge through unique puzzles solvable by humans where memorizing training facts does not help."
    },
    {
      "id": 13,
      "section": "Safety",
      "q": "Why does the transfer of GCG adversarial suffixes from open-weight models like Llama to closed models like GPT-4 matter for safety evaluation?",
      "options": [
        "Closed models cannot be evaluated on static prompt sets",
        "Open-weight models share identical tokenizers with closed APIs",
        "Regulatory frameworks prohibit testing closed models directly",
        "Refusal on plain harmful prompts does not guarantee robustness"
      ],
      "answer": 3,
      "explain": "Even without white-box access to a closed API, an attacker can optimize suffixes on an open-weight model and transfer them, so safety tests must look beyond straightforward harmful requests."
    },
    {
      "id": 14,
      "section": "Realism",
      "q": "Why do benchmarks like MedHELM and Clio struggle to be both completely realistic and completely public?",
      "options": [
        "Real tasks cannot be graded by either humans or LMs",
        "Real clinical and user queries carry private details",
        "Real prompts are too short to fit standard model contexts",
        "Real tasks always overlap with public pretraining dumps"
      ],
      "answer": 1,
      "explain": "Realism and privacy are directly in tension: authentic clinical records and live user chats carry private information, forcing hybrids of private subsets or aggregated patterns like Clio."
    },
    {
      "id": 15,
      "section": "Validity",
      "q": "Which observation does the exchangeability test of Oren et al. treat as evidence of test-set contamination?",
      "options": [
        "Benchmark prompts score higher than freshly written prompts",
        "Benchmark answers score higher than paraphrased answers",
        "The published example order beats most random shuffles",
        "Benchmark accuracy exceeds accuracy on a harder domain"
      ],
      "answer": 2,
      "explain": "Independent test examples should be exchangeable. Assigning unusually high likelihood to the dataset's canonical file order over random shuffles suggests the model saw that ordered artifact during training."
    },
    {
      "id": 16,
      "section": "Rules of the game",
      "q": "A lab reports its 7B model beats a rival 7B on MATH, using majority voting over 40 samples while the rival used one sample. What is the main flaw?",
      "options": [
        "Majority voting cannot be applied to numeric answers",
        "Forty samples are too noisy to form a stable majority",
        "The two scores used different test-time compute budgets",
        "Method comparisons require fixing the pretraining corpus only"
      ],
      "answer": 2,
      "explain": "Self-consistency trades extra inference compute for higher accuracy. Comparing models under mismatched sampling budgets confounds model quality with test-time compute."
    }
  ]
});
