/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 12,
  "estMinutes": 20,
  "topics": [
    "perplexity",
    "MMLU",
    "LM-as-judge",
    "Chatbot Arena",
    "contamination"
  ],
  "overview": "Given a <em>fixed</em> model, there is <strong>no one true evaluation</strong>: the core problem is mapping an abstract construct (capability, helpfulness, safety) to a concrete metric that survives optimization pressure. Lecture 12 dissects perplexity vs tokenizer-invariant bits-per-byte, multiple-choice harness sensitivity, verifiable and LM-judged open-ended evals, Bradley–Terry Elo with bootstrap CIs, contamination detection, and test-time compute accounting (pass@k, majority voting).",
  "sections": [
    {
      "id": "framing",
      "title": "How to think about evaluation",
      "blocks": [
        {
          "p": "Evaluation is not mechanical bookkeeping — it is the control signal steering model development: every benchmark optimized becomes a target, and every target distorts. Percy Liang's thesis is that there is no one true evaluation; the right metric follows directly from the decision you need to make."
        },
        {
          "p": "Four distinct goals, each demanding a different concrete eval:"
        },
        {
          "list": [
            "<strong>Purchase decision</strong> — pick model A vs B for a specific use case (e.g., a support chatbot).",
            "<strong>Raw capability</strong> — measure intelligence/skill for research.",
            "<strong>Benefits + harms</strong> — inform business and policy.",
            "<strong>Developer feedback</strong> — signal to improve the next checkpoint."
          ]
        },
        {
          "h": "A four-part framework"
        },
        {
          "list": [
            "<strong>Inputs</strong> — which use cases are covered? Is the difficult tail represented? Are inputs adapted to the model (multi-turn)?",
            "<strong>How you call the LM</strong> — prompt format, chain-of-thought, tools, RAG. Are you testing the model or an agentic <em>system</em>?",
            "<strong>How you score outputs</strong> — reference quality, the metric (pass@k), cost, asymmetric errors (medical hallucination), open-ended generation with no ground truth.",
            "<strong>How you interpret</strong> — is 91% deployable? How do you assess generalization under train-test overlap? Are you crediting the model or the method?"
          ],
          "ordered": true
        },
        {
          "callout": "A recurring fork: are you evaluating the <em>language model</em> or the <em>system</em> (model + scaffolding)? A model developer wants the former; a user wants the latter. SWE-bench, RAG pipelines, and agents all score the system — swap the scaffold and the number moves.",
          "kind": "connection"
        },
        {
          "callout": "Pre-foundation-model evals scored <em>methods</em> on fixed train/test splits (ImageNet, SQuAD): anyone could enter and the data was shared. Today we score <em>models/systems</em> where “anything goes” on the training side. The rare surviving method-evals — nanoGPT speedrun (fixed data, minimize the time to a target validation loss) and DataComp-LM (fixed training pipeline, optimize the data) — exist precisely to re-enable apples-to-apples comparison.",
          "kind": "insight"
        },
        {
          "quote": "When a measure becomes a target, it ceases to be a good measure.",
          "cite": "Goodhart's law (Strathern's formulation)"
        }
      ]
    },
    {
      "id": "perplexity",
      "title": "Perplexity: the textbook LM metric",
      "blocks": [
        {
          "p": "A language model is just a distribution \\(p(x)\\) over token sequences. The textbook intrinsic metric is <strong>perplexity</strong>: the inverse geometric-mean probability the model assigns to a held-out dataset \\(D\\) — equivalently, the exponentiated average per-token negative log-likelihood."
        },
        {
          "math": "\\text{PPL}(D) = \\left(\\prod_{i=1}^{|D|} \\frac{1}{p(x_i \\mid x_{1:i-1})}\\right)^{1/|D|} = \\exp\\!\\left(-\\frac{1}{|D|}\\sum_{i=1}^{|D|} \\log p(x_i \\mid x_{1:i-1})\\right)"
        },
        {
          "p": "It is the effective branching factor: PPL \\(=k\\) means the model is as uncertain as a uniform choice over \\(k\\) tokens. Pretraining minimizes it on the train split; you report it on a held-out test split. Classic corpora: Penn Treebank, WikiText-103, the One Billion Word Benchmark. GPT-2 reported these <em>zero-shot</em> (trained on WebText, evaluated out-of-distribution) and still beat in-domain models on the smaller corpora such as PTB, though not on the One Billion Word Benchmark: transfer helps most when the in-domain training set is small."
        },
        {
          "callout": "The maximalist view: if your model \\(p\\) matched the true distribution \\(t\\), perplexity would hit its floor, \\(\\exp(H(t))\\) with \\(H(t)\\) the per-token entropy of \\(t\\) in nats (the lecture calls the floor \\(H(t)\\) for short). It is reached only when \\(p=t\\), and a model that <em>is</em> \\(t\\) could solve every task, so pushing perplexity down is a path to general capability. The caveat is efficiency: much of the improvement can go to tokens that are irrelevant to the tasks you care about.",
          "kind": "key"
        },
        {
          "h": "Why cross-model perplexity comparisons are fraught"
        },
        {
          "p": "Perplexity is <em>per token</em>, and a token is not a fixed unit. A model with a coarser tokenizer segments the same text into fewer, higher-information tokens: its per-token NLL is larger but \\(|D|\\) is smaller. Two models with different vocabularies therefore report perplexities in incomparable units — a <em>finer</em> tokenizer (more, lower-information tokens) yields a lower per-token perplexity without the model being any better. The fix is to normalize by a tokenizer-independent denominator, raw UTF-8 <strong>bytes</strong> (or characters):"
        },
        {
          "math": "\\text{bits-per-byte} = \\frac{1}{n_{\\text{bytes}}}\\sum_{i=1}^{|D|} \\bigl(-\\log_2 p(x_i \\mid x_{1:i-1})\\bigr)"
        },
        {
          "code": "import math, torch\nimport torch.nn.functional as F\n\ndef bits_per_byte(logits, targets, n_bytes):\n    # logits (T,V), targets (T,) token ids; n_bytes = raw UTF-8 byte count\n    nll = F.cross_entropy(logits, targets, reduction='sum')   # nats (base e)\n    return (nll / n_bytes) / math.log(2), nll                 # base-2, per raw byte\n\nbpb, nll = bits_per_byte(logits, targets, n_bytes)\nppl = torch.exp(nll / targets.numel())   # per token -> tokenizer-dependent\n# bpb normalizes by bytes -> comparable across tokenizers (used by The Pile, Gopher)",
          "lang": "python"
        },
        {
          "callout": "Three ways perplexity lies: (1) different tokenizers ⇒ per-token PPL is apples-to-oranges (report bits-per-byte instead); (2) a perplexity leaderboard must <em>trust</em> the model's probabilities to be normalized (sum to 1), whereas task accuracy needs only the generated text; (3) in older word-level setups, mapping rare words to a single UNK token made prediction easier, so a smaller vocabulary lowered the reported perplexity.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "multiple-choice",
      "title": "Multiple-choice benchmarks and scoring subtleties",
      "blocks": [
        {
          "p": "Several benchmarks are perplexity in disguise. <strong>LAMBADA</strong> asks for the final word of a passage, and <strong>HellaSwag</strong> (adversarial commonsense sentence completion) ranks four candidate continuations by likelihood; <strong>MMLU</strong> (57 subjects, 4 choices — really a <em>knowledge</em> test, not language understanding) and <strong>ARC</strong> (the AI2 Reasoning Challenge, grade-school science) are multiple-choice. None of the multiple-choice sets require generation: you score the options. (Don't confuse ARC with ARC-AGI, Chollet's abstraction puzzles, which are a different beast.)"
        },
        {
          "h": "How do you actually score a multiple-choice question?"
        },
        {
          "list": [
            "<strong>Answer-letter</strong> — format the options as A/B/C/D and compare the probability on each letter token (<code>p('A')</code> vs <code>p('B')</code>). Tests whether the model binds the symbol; brittle to letter/position bias and ignores the answer content.",
            "<strong>Answer-text (cloze)</strong> — compute the likelihood of each full answer <em>string</em> and take the argmax. Tests whether the model finds the answer plausible. The two schemes can disagree by several points on the same model."
          ]
        },
        {
          "p": "Answer-text scoring has a length problem: longer answers tend to have lower joint probability, so raw likelihood is biased toward short options. Normalizations: per-token, per-byte (the <code>acc_norm</code> metric in EleutherAI's evaluation harness, commonly reported for HellaSwag), or <em>unconditional</em> PMI normalization (GPT-3) — divide the conditional likelihood \\(p(a \\mid q)\\) by the answer's probability under a neutral context \\(p(a \\mid \\text{ctx}_0)\\) to cancel raw surface frequency."
        },
        {
          "code": "def score_choice(model, q, answer):\n    # joint log-prob of the answer tokens given the question/prompt\n    lp = logprob(model, prompt=q, cont=answer)   # sum_t log p(a_t | q, a_<t)\n    return {\n        'raw':        lp,                              # biased toward short answers\n        'token_norm': lp / n_tokens(answer),           # per-token\n        'byte_norm':  lp / n_bytes(answer),            # the harness's acc_norm, tokenizer-agnostic\n        'pmi':        lp - logprob(model, 'Answer:', answer),  # GPT-3 unconditional norm\n    }\n\npred = max(choices, key=lambda c: score_choice(model, q, c)['byte_norm'])",
          "lang": "python"
        },
        {
          "table": {
            "head": [
              "Scoring scheme",
              "What it tests",
              "Failure mode"
            ],
            "rows": [
              [
                "Answer-letter <code>p('A')</code>",
                "symbol binding",
                "letter/position bias; ignores answer content"
              ],
              [
                "Cloze, raw likelihood",
                "answer plausibility",
                "length bias toward short answers"
              ],
              [
                "Length-normalized (token/byte)",
                "plausibility, length-fair",
                "per-token version still depends on the tokenizer"
              ],
              [
                "PMI / unconditional",
                "de-biased for surface frequency",
                "needs a sensible neutral baseline prompt"
              ],
              [
                "Generate-then-extract (CoT)",
                "reasoning, not recognition",
                "answer-parsing brittleness; more compute"
              ]
            ]
          }
        },
        {
          "callout": "Scoring choice is a reproducibility hazard: the <em>same</em> model on the <em>same</em> MMLU can move by several points between harnesses and between 0-shot and 5-shot. A 2023 Hugging Face analysis traced large leaderboard gaps to exactly this: HELM and the original MMLU code scored the answer letter, while the EleutherAI harness version then in use scored the full answer text (it was later changed). An MMLU number reported without the harness, normalization, and shot count is nearly meaningless.",
          "kind": "pitfall"
        },
        {
          "p": "Harder variants fight saturation: MMLU-Pro (up to 10 choices, noisy items removed, evaluated with chain-of-thought) lowers accuracy by 16–33 percentage points relative to MMLU. GPQA (PhD-written, “Google-proof”, still 4-choice) sits at ~65% for human experts vs ~34% for skilled non-experts with web access."
        },
        {
          "callout": "Multiple-choice over-credits <em>recognition</em>: a model can pick the right option without being able to produce it, and a 4-way item has a 25% guess floor. Ten options lower the floor to about 10% (MMLU-Pro), but only open-ended generation removes both the recognition shortcut and the guess floor. GPQA is hard because of its questions, not its format: it is still 4-way with a 25% floor.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "generative-instruction",
      "title": "Generative and instruction-following evals",
      "blocks": [
        {
          "p": "Multiple-choice hands the model the answer set. <strong>Generative</strong> tasks make it produce the answer. <strong>GSM8K</strong> (8.8K grade-school math problems: 7,473 train / 1,319 test) is scored by exact-match on the final numeric answer after a <code>####</code> delimiter; MATH and code (<code>pass@k</code>) are similar — the model writes a chain-of-thought or program and you parse or execute the output."
        },
        {
          "math": "\\widehat{\\text{pass@}k} = \\mathbb{E}_{\\text{problems}}\\!\\left[1 - \\frac{\\binom{n - c}{k}}{\\binom{n}{k}}\\right] = \\mathbb{E}_{\\text{problems}}\\!\\left[1 - \\prod_{i=n-c+1}^{n}\\left(1 - \\frac{k}{i}\\right)\\right]"
        },
        {
          "p": "For verifiable tasks where \\(c\\) out of \\(n \\ge k\\) independent samples pass, the hypergeometric form above (Chen et al. 2021) is the minimum-variance unbiased estimator of \\(\\text{pass@}k\\); the naive plug-in \\(1 - (1 - c/n)^k\\) is biased downward by concavity."
        },
        {
          "callout": "Exact-match on free-form generation is brittle: <code>#### 42</code> vs <code>42.0</code> vs “the answer is 42 dollars” can be the right reasoning scored wrong by a regex. Such cases are extraction failures, not reasoning failures. Read a sample of the wrong answers before you trust the number, and report which extraction rule you used.",
          "kind": "pitfall"
        },
        {
          "p": "Instruction following (popularized by ChatGPT) is harder still — open-ended responses with no ground truth. Three workhorses span the verifiable-to-judged spectrum:"
        },
        {
          "list": [
            "<strong>IFEval</strong> — synthetic, programmatically <em>verifiable</em> constraints (“reply in ≥3 paragraphs”, “use no commas”). Checks form, not semantics or quality.",
            "<strong>AlpacaEval</strong> — 805 instructions; metric = win-rate vs a GPT-4 baseline judged by GPT-4 (a potential self-preference bias; the length-controlled variant regresses out the effect of response length).",
            "<strong>WildBench</strong> — 1024 prompts mined from 1M real human-chatbot conversations, judged by GPT-4 with a checklist (CoT for judging); ~0.95 correlation with Chatbot Arena ratings, the usual sanity check for this kind of benchmark."
          ]
        },
        {
          "table": {
            "head": [
              "Eval family",
              "What it measures",
              "Characteristic failure mode"
            ],
            "rows": [
              [
                "Perplexity / bits-per-byte",
                "intrinsic fit to language",
                "tokenizer-dependent; not task-aligned"
              ],
              [
                "MMLU / ARC (multiple-choice)",
                "factual knowledge, recognition",
                "scoring + shot variance; 25% guess floor; contamination"
              ],
              [
                "HellaSwag / LAMBADA",
                "likelihood of a plausible continuation",
                "length-norm sensitivity; saturated"
              ],
              [
                "GSM8K / MATH (generative)",
                "multi-step reasoning",
                "answer-extraction brittleness; contamination"
              ],
              [
                "IFEval",
                "verifiable constraint-following",
                "ignores semantics + overall quality"
              ],
              [
                "AlpacaEval / WildBench (LM-judge)",
                "helpfulness vs a baseline",
                "judge bias: length, position, self-preference"
              ],
              [
                "Chatbot Arena (human Elo)",
                "aggregate human preference",
                "slow; uncontrolled users; style is mixed in with correctness"
              ],
              [
                "SWE-bench / agents",
                "end-to-end system task success",
                "scaffold-dependent; scores the system, not the model"
              ]
            ]
          }
        },
        {
          "callout": "Each family fails somewhere different: perplexity on tokenization, multiple-choice on the scoring rule, generative tasks on answer extraction, judged evals on judge bias, human votes on who votes and what they like, and agent evals on the scaffold. No single row is “the” evaluation.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "judges-arena",
      "title": "LM-as-judge and human preference (Elo)",
      "blocks": [
        {
          "p": "Open-ended quality has no reference answer, so you need a <em>judge</em>. Two options trade cost against fidelity: an LM-judge (cheap, scalable, instant) or human pairwise preference (closer to what you care about, but slow, expensive, and not bias-free). LM-judges have well-documented biases:"
        },
        {
          "list": [
            "<strong>Position bias</strong> — the judge favors whichever answer is shown first (or second), independent of content.",
            "<strong>Verbosity / length bias</strong> — longer answers are rated better regardless of substance.",
            "<strong>Self-preference (self-enhancement)</strong> — a judge scores its own family's outputs higher.",
            "Plus formatting and sycophancy biases — the judge rewards confident, well-formatted style."
          ]
        },
        {
          "p": "Mitigations: swap the two answers and average over both orderings (cancels position bias); length-control the metric (length-controlled AlpacaEval regresses out response length, lifting Spearman correlation with the Arena from 0.94 to 0.98); and <em>calibrate</em> — check the judge's agreement with humans (Zheng et al. report over 80% for GPT-4, about the human–human rate) rather than trusting raw scores."
        },
        {
          "callout": "Self-preference is a live conflict of interest: AlpacaEval's headline metric is win-rate against GPT-4 <em>as judged by GPT-4</em>. A judge that systematically rewards verbosity and its own style turns a “quality” leaderboard into a style leaderboard. Never let the judge share a family with a ranked contestant without a bias audit.",
          "kind": "pitfall"
        },
        {
          "h": "Chatbot Arena: Elo from human pairwise votes"
        },
        {
          "p": "The Arena shows a random user two anonymized model responses to their own prompt and records which they prefer. Ratings come from a Bradley–Terry / Elo model fit to the pairwise outcomes — live (not static) inputs, model-agnostic, and able to absorb new entrants."
        },
        {
          "math": "P(A \\succ B) = \\sigma(\\beta_A - \\beta_B) = \\frac{1}{1 + e^{-(\\beta_A - \\beta_B)}} \\quad\\Longleftrightarrow\\quad P(A \\text{ beats } B) = \\frac{1}{1 + 10^{-(R_A - R_B)/400}}, \\qquad R = \\frac{400}{\\ln 10}\\,\\beta"
        },
        {
          "p": "The two forms are the same model on different scales. A 100-point Elo gap means a win probability of about 64%, and a 400-point gap about 91%."
        },
        {
          "chart": "elovotes"
        },
        {
          "callout": "Elo scores are estimates, not truths. The Arena reports <strong>bootstrap confidence intervals</strong> — resample the battles with replacement, refit Bradley–Terry each time, take percentiles. When two intervals overlap heavily, the board does not support ranking one model above the other. Overlap is only a rough check, though: two 95% intervals can overlap a little while the difference is still significant, so for a specific pair compute the interval of the rating <em>difference</em>. The votes also reward style (length, formatting, sycophancy) alongside correctness.",
          "kind": "insight"
        },
        {
          "code": "import numpy as np\n\ndef bootstrap_elo(battles, B=1000):\n    # battles: list of (model_a, model_b, winner)\n    ratings = []\n    for _ in range(B):\n        sample = resample(battles)               # N battles, sampled with replacement\n        ratings.append(fit_bradley_terry(sample))   # one model's rating fixed as anchor\n    lo, hi = np.percentile(ratings, [2.5, 97.5], axis=0)\n    return lo, hi    # 95% CI per model; to compare two models, bootstrap r_a - r_b",
          "lang": "python"
        }
      ]
    },
    {
      "id": "validity-and-compute",
      "title": "Validity: contamination, brittleness, test-time compute",
      "blocks": [
        {
          "p": "A score is only as good as its validity. The dominant threat is <strong>contamination</strong>: ML 101 says don't train on the test set, but frontier models train on undisclosed Internet-scale corpora, so benchmark items can leak into pretraining, and the score then partly measures memorization instead of generalization."
        },
        {
          "callout": "Contamination inflates scores silently. GSM1k, a freshly written set in the style of GSM8K, showed accuracy drops of up to 8% for some model families, evidence of partial memorization; many frontier models showed little or no drop. A separate problem is <em>dataset quality</em>: SWE-bench Verified and the “Platinum” benchmarks exist because the originals had wrong labels, ambiguous questions, or inadequate tests.",
          "kind": "pitfall"
        },
        {
          "h": "Detecting leakage and reporting it"
        },
        {
          "list": [
            "<strong>Exchangeability test</strong> (Oren et al. 2023) — absent contamination, the test examples are exchangeable, so the dataset's log-probability is invariant to ordering; if the model saw the data <em>in order</em>, the canonical ordering scores higher than random shuffles, and a permutation test detects it.",
            "<strong>n-gram / substring overlap</strong> and planted <strong>canary strings</strong> for direct leakage checks.",
            "<strong>Reporting norms</strong> — providers should publish train-test overlap and confidence intervals, not just point estimates."
          ]
        },
        {
          "p": "The interval matters because a test set is a sample of questions. For accuracy \\(p\\) on \\(n\\) independent questions, the 95% margin is about"
        },
        {
          "math": "\\pm 1.96\\,\\sqrt{\\frac{p(1-p)}{n}}"
        },
        {
          "chart": "evalmargin"
        },
        {
          "h": "Brittleness: the score is a high-variance function of nuisance factors"
        },
        {
          "list": [
            "Prompt format and wording; the number of few-shot examples; option ordering and the answer-letter mapping; the scoring harness itself.",
            "Each can move results by several points with no change to the model — vary one factor at a time and report the spread, not a single number."
          ]
        },
        {
          "p": "Finally: what are you evaluating, the model or everything around it? <strong>Test-time compute</strong> changes the answer. Chain-of-thought prompting, <strong>self-consistency</strong> (sample \\(N\\) reasoning paths, majority-vote the answer), and best-of-\\(N\\) all spend extra inference compute for accuracy. <strong>System</strong> evals (RAG, SWE-bench agents) score model + scaffolding together."
        },
        {
          "code": "from collections import Counter\n\n# self-consistency: sample N chains-of-thought, then majority-vote the answer\ndef self_consistency(model, prompt, n=40, temperature=0.7):\n    answers = []\n    for _ in range(n):\n        cot = model.sample(prompt, temperature=temperature)\n        answers.append(extract_final_answer(cot))\n    return Counter(answers).most_common(1)[0][0]   # trades inference FLOPs for accuracy",
          "lang": "python"
        },
        {
          "chart": "voting"
        },
        {
          "callout": "This loops back to “state the rules of the game.” Is CoT allowed? How many samples? Tools and retrieval? pass@1 or pass@k? A benchmark number is meaningless until the test-time-compute budget and scaffold are fixed — which is exactly why method-evals pin them down.",
          "kind": "connection"
        },
        {
          "callout": "<strong>Spring 2026 evolution:</strong> S2026 centers the framing on mapping an <em>abstract construct</em> to a <em>concrete metric</em>; adds <strong>TerminalBench</strong> (229 tasks, 89 in v2.0) and an explicit agent-scaffold breakdown (planning, sub-agent delegation, persistent file memory, context engineering); adds <strong>ARC-AGI-3</strong> (interactive environments) and <strong>GDPVal</strong> (OpenAI, 44 occupations across 9 US GDP sectors); expands contamination defenses to four routes by adding <strong>fresh evals</strong> (LiveCodeBench, UncheatableEval) and <strong>private evals</strong>; and introduces <strong>Docent</strong> for LLM-assisted auditing of agent traces.",
          "kind": "connection",
          "title": "Spring 2026 update"
        }
      ]
    }
  ],
  "takeaways": [
    "<strong>No one true evaluation:</strong> match metric design to the goal (purchase, research, policy, developer feedback) and state the rules of the game (methods vs finished models vs agentic systems).",
    "<strong>Perplexity vs BPB:</strong> \\(\\text{PPL} = \\exp(\\text{mean per-token NLL})\\) with floor \\(\\exp(H(t))\\) (nats) / \\(2^{H(t)}\\) (bits). Because token granularity changes per-token PPL, cross-tokenizer comparisons require <strong>bits-per-byte</strong>.",
    "<strong>Multiple-choice sensitivity:</strong> answer-letter vs cloze scoring, length/PMI normalization, and shot count move the same model's MMLU by several points; MMLU-Pro expands to 10 choices (+CoT), dropping scores 16–33 points.",
    "<strong>Generative &amp; instruction evals:</strong> exact-match benchmarks (GSM8K, MATH) are parser-brittle, verifiable code/math use the unbiased \\(\\text{pass@}k\\) estimator \\(1 - \\binom{n-c}{k}/\\binom{n}{k}\\), and open-ended evals split into verifiable constraints (IFEval) vs LM-judged (AlpacaEval, WildBench).",
    "<strong>LM-judge biases:</strong> mitigate position bias (swap-and-average), length bias (AlpacaEval 2.0 regression lifts Arena Spearman \\(\\rho\\) from 0.94 to 0.98), and self-preference (avoid same-family judge/contestant without calibration).",
    "<strong>Human preference (Elo):</strong> Bradley–Terry / Elo maps a 100-point gap to ~64% win rate; test close pairs by bootstrapping the rating <em>difference</em>, and remember human votes conflate style/sycophancy with correctness.",
    "<strong>Validity &amp; test-time compute:</strong> contamination (Oren et al. exchangeability test; GSM1k drops up to 8%), prompt brittleness, and unmatched test-time compute (CoT, majority voting, agent scaffolds) invalidate raw score comparisons."
  ],
  "references": [
    {
      "label": "CS336 Lecture 12 trace, Spring 2025 (Percy Liang)",
      "url": "https://stanford-cs336.github.io/spring2025-lectures/?trace=var/traces/lecture_12.json"
    },
    {
      "label": "Hendrycks et al. 2021 — MMLU",
      "url": "https://arxiv.org/abs/2009.03300"
    },
    {
      "label": "Zellers et al. 2019 — HellaSwag",
      "url": "https://arxiv.org/abs/1905.07830"
    },
    {
      "label": "Cobbe et al. 2021 — GSM8K",
      "url": "https://arxiv.org/abs/2110.14168"
    },
    {
      "label": "Zheng et al. 2023 — Judging LLM-as-a-judge (MT-Bench / biases)",
      "url": "https://arxiv.org/abs/2306.05685"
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
      "label": "Oren et al. 2023 — Proving Test Set Contamination",
      "url": "https://arxiv.org/abs/2310.17623"
    },
    {
      "label": "Zhang et al. 2024 — A Careful Examination of LLM Performance on Grade School Arithmetic (GSM1k)",
      "url": "https://arxiv.org/abs/2405.00332"
    },
    {
      "label": "Hugging Face 2023 — What's going on with the Open LLM Leaderboard? (MMLU scoring)",
      "url": "https://huggingface.co/blog/open-llm-leaderboard-mmlu"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Framing",
      "q": "A company is choosing a model for its customer-support chatbot. In the lecture's framing, what matters most in an evaluation for this purpose?",
      "options": [
        "Whether its scores are reported by most model providers",
        "Whether its questions cover many academic subjects",
        "Whether its ranking agrees with a perplexity ranking",
        "Whether its inputs and scoring reflect the intended use"
      ],
      "answer": 3,
      "explain": "The lecture argues there is no one true evaluation: the right one depends on the question you need answered. A purchase decision calls for inputs, a calling setup, and scoring that match the use case."
    },
    {
      "id": 2,
      "section": "Framing",
      "q": "What do the nanoGPT speedrun and DataComp-LM have in common?",
      "options": [
        "Both fix part of the setup so that methods can be compared",
        "Both fix the model weights so that prompts can be compared",
        "Both hide the test set so that contamination can be ruled out",
        "Both fix the test-time budget so that agents can be compared"
      ],
      "answer": 0,
      "explain": "The speedrun fixes the data and minimizes time to a target validation loss; DataComp-LM fixes the training pipeline and varies the data. Most current benchmarks rank finished models, with no limits on how they were trained."
    },
    {
      "id": 3,
      "section": "Perplexity",
      "q": "A model assigns probabilities 1/2, 1/4, 1/8, and 1/4 to the four tokens of a test text. What is its perplexity?",
      "options": [
        "2",
        "4",
        "8",
        "256"
      ],
      "answer": 1,
      "explain": "The product is 1/256, and perplexity is its inverse to the power 1/4: \\(256^{1/4} = 4\\). The value 2 is the average number of bits per token, and 8 is the total number of bits."
    },
    {
      "id": 4,
      "section": "Perplexity",
      "q": "The true distribution over text has an entropy of 3 bits per token. What is the lowest perplexity any model can reach on a large sample of it?",
      "options": [
        "1",
        "3",
        "8",
        "20"
      ],
      "answer": 2,
      "explain": "The floor is the exponential of the entropy, in matching units: \\(2^3 = 8\\). It is reached only when the model equals the true distribution. A perplexity of 1 would need text with no uncertainty, and \\(e^3 \\approx 20\\) treats the 3 bits as nats."
    },
    {
      "id": 5,
      "section": "Perplexity",
      "q": "On the same 100-byte text, model A uses 25 tokens and has per-token perplexity 5.0. Model B uses 50 tokens and has per-token perplexity 2.5. Which model fits the text better?",
      "options": [
        "A, because its total negative log-likelihood is lower",
        "B, because its perplexity for each token is lower",
        "B, because its vocabulary splits the text more finely",
        "Neither, because perplexity times tokens is the same"
      ],
      "answer": 0,
      "explain": "A's total is \\(25 \\ln 5 \\approx 40\\) nats and B's is \\(50 \\ln 2.5 \\approx 46\\), so A assigns the text a higher probability. B's lower perplexity comes from smaller tokens, each of which is easier to predict."
    },
    {
      "id": 6,
      "section": "Perplexity",
      "q": "A model has a total negative log-likelihood of 60 nats on a text of 30 tokens and 120 bytes. What is its bits-per-byte?",
      "options": [
        "0.50",
        "0.72",
        "2.00",
        "2.89"
      ],
      "answer": 1,
      "explain": "\\(60 / \\ln 2 \\approx 86.6\\) bits, and 86.6 / 120 is about 0.72. The value 0.50 is nats per byte, and 2.89 is bits per token, which depends on the tokenizer."
    },
    {
      "id": 7,
      "section": "Multiple-choice",
      "q": "Two evaluation harnesses report MMLU scores several points apart for the same weights. Which difference is the most likely cause?",
      "options": [
        "One batches the questions, the other runs them one at a time",
        "One keeps the question order fixed, the other shuffles it",
        "One scores the answer letter, the other the full answer text",
        "One loads the weights in bf16, the other loads them in fp32"
      ],
      "answer": 2,
      "explain": "Scoring the letter tests whether the model links a symbol to an option; scoring the text tests how plausible the answer string is. A 2023 Hugging Face analysis traced large MMLU gaps to this kind of difference. Batching, question order, and bf16 should barely change the score."
    },
    {
      "id": 8,
      "section": "Multiple-choice",
      "q": "A harness picks the answer string with the highest total log-probability, without normalization. Which options does this favor?",
      "options": [
        "Longer ones",
        "Earlier-listed ones",
        "More detailed ones",
        "Shorter ones"
      ],
      "answer": 3,
      "explain": "Every extra token adds a negative log-probability, so long answers start at a disadvantage. Dividing by tokens or bytes, or subtracting the answer's unconditional log-probability, reduces this bias."
    },
    {
      "id": 9,
      "section": "Generative",
      "q": "A GSM8K score drops 6 points after a change to the prompt format, but the sampled reasoning looks as good as before. What should you check first?",
      "options": [
        "Whether the test problems leaked into training",
        "Whether the answer parser still finds the final number",
        "Whether the reference answers contain mistakes",
        "Whether the model has become worse at arithmetic"
      ],
      "answer": 1,
      "explain": "GSM8K scoring extracts a final number and compares it with the reference. If the new prompt changes how answers are written, correct solutions can be marked wrong. Leakage and wrong references were the same before and after the change."
    },
    {
      "id": 10,
      "section": "Instruction following",
      "q": "A response satisfies every constraint in an IFEval prompt but gives factually wrong advice. How does IFEval score it?",
      "options": [
        "Full marks, since it checks constraints by program",
        "Partial marks, since a judge model rates accuracy",
        "No marks, since an error overrides the constraints",
        "Low marks, since raters prefer correct responses"
      ],
      "answer": 0,
      "explain": "IFEval checks constraints that code can verify, such as length or forbidden words. It does not measure whether the content is right, so it should be paired with an evaluation that does."
    },
    {
      "id": 11,
      "section": "Judges",
      "q": "You suspect that an LM judge favors whichever answer it reads first. Which test isolates this bias?",
      "options": [
        "Shorten both answers and compare the new verdicts",
        "Use a second judge model and measure agreement",
        "Swap the two answers and count changed verdicts",
        "Repeat each comparison and count changed verdicts"
      ],
      "answer": 2,
      "explain": "Swapping changes only the order, so a changed verdict points to position. Repeating the same comparison measures sampling noise, and a second judge may share the bias. Averaging over both orders is also the usual fix."
    },
    {
      "id": 12,
      "section": "Judges",
      "q": "Length-controlled AlpacaEval raised the Spearman correlation with Chatbot Arena from 0.94 to 0.98. How does it control for length?",
      "options": [
        "It truncates both responses to the same number of tokens",
        "It tells the judge model to ignore the length of responses",
        "It drops the prompts where the response lengths differ most",
        "It predicts the win rate at equal length by regression"
      ],
      "answer": 3,
      "explain": "A regression models the judge's preference using the length difference, then predicts the outcome with that difference set to zero. It does not remove a GPT-4 judge's possible preference for GPT-4-like style."
    },
    {
      "id": 13,
      "section": "Arena",
      "q": "Two models on Chatbot Arena have 95% rating intervals that overlap slightly. How should you test whether they differ?",
      "options": [
        "Bootstrap the difference between the two models' ratings",
        "Check whether the midpoints of the intervals differ",
        "Rescale the ratings so that the intervals shrink",
        "Treat them as tied, since the intervals overlap"
      ],
      "answer": 0,
      "explain": "Two separate 95% intervals can overlap a little while the interval of the difference still excludes zero. Overlap warns you not to trust the ranking; it does not prove a tie."
    },
    {
      "id": 14,
      "section": "Validity",
      "q": "Which observation does the exchangeability test of Oren et al. treat as evidence of contamination?",
      "options": [
        "The benchmark's questions are likelier than freshly written questions",
        "The benchmark's answers are likelier than paraphrases of the answers",
        "The published example order is likelier than most shuffles",
        "The benchmark's accuracy is higher than that of a harder benchmark"
      ],
      "answer": 2,
      "explain": "Without contamination, a model has no reason to prefer one order of independent examples over another. A clear preference for the published order suggests it saw the file. Fresh questions can be less likely simply because they differ in style or difficulty."
    },
    {
      "id": 15,
      "section": "Validity",
      "q": "GSM1k was newly written to match GSM8K in style and difficulty. Some model families score up to 8% lower on it. What is the most likely reason?",
      "options": [
        "They were trained before GSM8K was released",
        "They reach their context limit on GSM1k",
        "They were given fewer samples on GSM1k",
        "They partly memorized GSM8K-like problems"
      ],
      "answer": 3,
      "explain": "With difficulty matched, a consistent drop on unseen problems points to contamination. The same study found little or no drop for many frontier models."
    },
    {
      "id": 16,
      "section": "Test-time compute",
      "q": "A lab claims its 7B model is better than a rival's 7B on MATH. It took a majority vote over 40 samples; the rival's score used one. What is the main flaw in the claim?",
      "options": [
        "Voting is invalid for tasks with numeric answers",
        "The two scores were produced with different test-time compute",
        "Forty samples are too few for a stable majority",
        "The two models should differ in parameter count"
      ],
      "answer": 1,
      "explain": "Self-consistency spends extra inference compute to raise accuracy, so the comparison mixes the model with the method. Give both models the same sampling budget, or report accuracy against compute."
    }
  ]
});
