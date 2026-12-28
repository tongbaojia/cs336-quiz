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
  "overview": "Before you choose training data, you have to say what behavior you want. That is harder than it sounds: \"good\" is an idea, and an evaluation has to turn it into a number that still means something once people optimize for it. Lecture 12 walks through the main ways to do that, from perplexity and exams to human votes, agent tasks, and realistic work, and shows where each one breaks.",
  "sections": [
    {
      "id": "framing",
      "title": "What makes a model good?",
      "blocks": [
        {
          "p": "Previous lectures covered how to train and serve a language model. The missing piece is training data, and data determines behavior: code-heavy corpora produce coding skill, multilingual corpora broaden language coverage, and DNA sequences do not yield an English assistant. Before picking data, you have to state what good behavior looks like."
        },
        {
          "p": "Evaluation looks mechanical: pick prompts, collect responses, compute accuracy. The hard part comes earlier. You want to know something abstract, such as intelligence, helpfulness, or safety (the <strong>construct</strong>). You can only measure something concrete, such as the share of exam questions answered correctly (the <strong>metric</strong>). Evaluations go wrong in the gap between the two."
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
          "callout": "There is no one true evaluation. A benchmark score, a cost-adjusted frontier, a preference leaderboard, and live market share answer different questions. Whichever one people optimize also shapes what gets built next.",
          "kind": "key"
        },
        {
          "quote": "When a measure becomes a target, it ceases to be a good measure.",
          "cite": "Goodhart's law (Strathern's formulation)"
        },
        {
          "h": "Why evaluation keeps moving"
        },
        {
          "p": "Each generation of benchmarks was built to cover a blind spot of the last one, and each has a weak point of its own. The rest of the lecture follows this table from top to bottom:"
        },
        {
          "table": {
            "head": [
              "Generation",
              "Why it was invented",
              "Where it breaks"
            ],
            "rows": [
              [
                "<strong>Likelihood</strong> (perplexity, then bits-per-byte)",
                "A smooth signal that needs no labels, so it works for tracking training and scaling",
                "Counts every token equally, whether or not it matters for the task"
              ],
              [
                "<strong>Exams</strong> (MMLU → MMLU-Pro → GPQA → HLE)",
                "Chosen subject and difficulty; one right answer, so grading is easy",
                "Models top out; questions leak into training data; the score depends on how answers are read"
              ],
              [
                "<strong>Human and LM judges</strong> (Arena AI, AlpacaEval, WildBench)",
                "Open-ended requests have no single right answer to check against",
                "Judges reward length, style, and flattery"
              ],
              [
                "<strong>Agent and real-work tasks</strong> (SWE-bench, Terminal-Bench, GDPval)",
                "People want finished work, and a passing test is stronger evidence than a good-looking answer",
                "Expensive to run; the score mixes the model with the software around it; the most realistic data is private"
              ]
            ]
          }
        }
      ]
    },
    {
      "id": "perplexity",
      "title": "Perplexity and bits-per-byte",
      "blocks": [
        {
          "p": "A language model is a probability distribution \\(p(x)\\) over token sequences, so the most direct test is to ask how probable it finds real text. <strong>Perplexity</strong> reports that as an <em>effective branching factor</em>: \\(\\text{PPL} = k\\) means the model is, on average, as uncertain at each step as if it were choosing among \\(k\\) equally likely tokens. It is the exponential of the average negative log-likelihood per token on a held-out dataset \\(D\\):"
        },
        {
          "math": "\\text{PPL}(D) = \\left(\\frac{1}{p(D)}\\right)^{1/|D|} = \\exp\\!\\left(-\\frac{1}{|D|}\\sum_{i=1}^{|D|} \\ln p(x_i \\mid x_{1:i-1})\\right)"
        },
        {
          "p": "Until about 2018, models were trained and tested on the same kind of text, such as Wall Street Journal articles (Penn Treebank) or Wikipedia (WikiText-103). This is <strong>in-distribution</strong> evaluation, and it did track progress: neural models cut perplexity on the One Billion Word Benchmark from 51.3 to 30.0 (Jozefowicz et al., 2016)."
        },
        {
          "p": "<strong>GPT-2</strong> changed the setup. It was trained on WebText, 40 GB of web pages linked from Reddit, and scored on those same test sets without any training on them (<strong>zero-shot</strong>, out of distribution). On the small Penn Treebank it beat the specialists, 35.76 to 46.54. On the much larger One Billion Word Benchmark it lost, 42.16 to 21.8. Broad training helps most where in-domain data is scarce."
        },
        {
          "h": "The case for perplexity, and its limits"
        },
        {
          "p": "The strongest case for perplexity (\"perplexity is all you need\") goes like this. If the true distribution of text is \\(t\\), the expected loss splits into two parts: \\(\\mathbb{E}_{x\\sim t}[-\\ln p(x)] = H(t) + D_{\\text{KL}}(t \\| p)\\). The entropy \\(H(t)\\) is fixed, and the KL term is zero only when \\(p = t\\). So perplexity has a floor of \\(\\exp(H(t))\\), and a model that reaches it knows the true distribution and can solve any task by conditioning on the problem: \\(p(\\text{solution} \\mid \\text{problem})\\)."
        },
        {
          "p": "Real models sit above that floor, and then it matters where the loss is. In <em>\"Stanford was founded in 1885\"</em>, predicting <em>1885</em> tests knowledge, while predicting <em>founded</em> mostly tests phrasing; perplexity counts both equally. <strong>Conditional perplexity</strong> scores only the tokens of the response \\(y\\) given the question \\(q\\): \\(\\text{PPL}(y \\mid q) = p(y \\mid q)^{-1/|y|}\\)."
        },
        {
          "p": "Several classic benchmarks are perplexity in disguise: <strong>LAMBADA</strong> asks for a passage's final word using broad discourse context, and <strong>HellaSwag</strong> selects the most plausible continuation from four candidates by comparing likelihoods."
        },
        {
          "h": "Tokenizer comparability: bits-per-byte"
        },
        {
          "p": "Per-token perplexity also depends on the tokenizer. Suppose a model gives a 12-byte string probability 1/256. Split into 2 tokens, its perplexity is 16; split into 4 tokens, it is 4. The probability of the text never changed. To compare models with different tokenizers, divide the total by raw UTF-8 <strong>bytes</strong> instead; here both come to 8 bits / 12 bytes ≈ 0.67:"
        },
        {
          "math": "\\text{bits-per-byte (BPB)} = \\frac{1}{n_{\\text{bytes}}}\\sum_{i=1}^{|D|} \\bigl(-\\log_2 p(x_i \\mid x_{1:i-1})\\bigr)"
        },
        {
          "code": "import math, torch\nimport torch.nn.functional as F\n\ndef bits_per_byte(logits, targets, n_bytes):\n    # logits: (T, V), targets: (T,) token ids; n_bytes: raw UTF-8 byte count\n    nll = F.cross_entropy(logits, targets, reduction='sum')   # nats (base e)\n    return (nll / n_bytes) / math.log(2), nll                 # base-2, per raw byte\n\nbpb, nll = bits_per_byte(logits, targets, n_bytes)\nppl = torch.exp(nll / targets.numel())   # tokenizer-dependent\n# BPB normalizes by bytes -> comparable across tokenizers (The Pile, Gopher)",
          "lang": "python"
        },
        {
          "callout": "<strong>Pros:</strong> smooth, needs no labels, runs on private text, and comparable across tokenizers once stated in bits-per-byte. <strong>Cons:</strong> it counts irrelevant tokens unless you condition on the answer, and a public leaderboard has to trust that the probabilities a model reports sum to 1. A task benchmark only reads the returned text and grades it.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "multiple-choice",
      "title": "Exam benchmarks and scoring subtleties",
      "blocks": [
        {
          "p": "Low perplexity does not tell a user whether the model can pass a chemistry exam, so the next idea was to give it one. Exams let you choose subject and difficulty, and each question has one right answer. As models saturate one exam, the field builds a harder one:"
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
                "57 subjects, 4 choices, collected from freely available online sources",
                "Tests <em>knowledge</em> more than language understanding; guessing scores 25%; now saturated"
              ],
              [
                "<strong>MMLU-Pro</strong> (2024)",
                "Removes noisy and trivial MMLU items, goes from 4 choices to 10, lets the model reason step by step (chain-of-thought, CoT)",
                "Models score <strong>16 to 33 percentage points</strong> lower than on MMLU; guessing scores about 10%"
              ],
              [
                "<strong>GPQA</strong> (2023)",
                "\"Google-proof\" 4-choice Q&amp;A written by 61 PhD contractors from Upwork",
                "PhD experts: <strong>65%</strong>; non-experts (30 min + Google): <strong>34%</strong>; GPT-4: <strong>39%</strong>"
              ],
              [
                "<strong>Humanity's Last Exam (HLE)</strong> (2025)",
                "2,500 multiple-choice and short-answer items, some with images; $500K prize pool and co-authorship for contributors",
                "Questions that frontier LLMs already answered were filtered out, to leave room above current models"
              ]
            ]
          }
        },
        {
          "h": "Multiple-choice and generative scoring subtleties"
        },
        {
          "p": "An exam still needs a rule for reading the model's answer, and the rule can move the score a lot. There are three common ones:"
        },
        {
          "list": [
            "<strong>Score the letter</strong>: compare <code>p('A')</code> through <code>p('D')</code>. It is cheap, but the model must link each letter to its option, and it may favor certain letters or positions.",
            "<strong>Score the answer text</strong>: compare the likelihood of each full option. Longer options have more factors below 1, so harnesses divide by tokens or bytes (<code>acc_norm</code> in EleutherAI's harness) or, as GPT-3 did, by how likely the option is without the question.",
            "<strong>Generate, then extract</strong>: let the model reason, then parse its choice. It is the usual way to test reasoning models. It costs more compute, and a parser that misses the format marks right answers wrong."
          ]
        },
        {
          "code": "def score_choice(model, q, answer):\n    lp = logprob(model, prompt=q, cont=answer)   # sum_t log p(a_t | q, a_<t)\n    return {\n        'raw':        lp,                                     # biased toward short answers\n        'token_norm': lp / n_tokens(answer),                  # tokenizer-dependent\n        'byte_norm':  lp / n_bytes(answer),                   # harness acc_norm, tokenizer-agnostic\n        'pmi':        lp - logprob(model, 'Answer:', answer), # GPT-3 unconditional norm\n    }\n\npred = max(choices, key=lambda c: score_choice(model, q, c)['byte_norm'])",
          "lang": "python"
        },
        {
          "callout": "In 2023, Hugging Face ran the same <strong>LLaMA-65B</strong> weights through three versions of MMLU. The original code gave <strong>63.6%</strong>, HELM <strong>63.7%</strong>, and the EleutherAI harness of the time <strong>48.8%</strong>. The first two looked for the answer letter; the third compared the likelihood of the letter plus the full answer text. The ranking of models changed too. Always report the harness, the scoring rule, and the number of examples in the prompt.",
          "kind": "pitfall"
        },
        {
          "p": "Exams with free-form answers, such as GSM8K (1,319 grade-school math test problems), MATH, and coding tests, remove lucky guesses among four options. Coding results are often given as <strong>pass@k</strong>: the chance that at least one of \\(k\\) attempts passes. Sample \\(n \\ge k\\) attempts, count the \\(c\\) that pass, and use the unbiased estimator below. With 3 passes in 10, it puts pass@5 at 0.92; the obvious shortcut \\(1 - (1 - c/n)^k\\) gives only 0.83."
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
          "p": "Consider a real prompt: <em>\"I would like to make a beet salad with goat cheese. What kind of herbs would work well and what would not work well?\"</em> Many different answers are good, so there is no string to match against. Asking \"which of these two answers is better?\" is still possible, and chat benchmarks are built on that question."
        },
        {
          "h": "Arena AI (formerly Chatbot Arena) and Elo ratings"
        },
        {
          "p": "A visitor types their own prompt, sees replies from two anonymous models, and votes for the better one. Votes on different pairs then have to become one ranking. Arena gives each model a rating \\(R\\), assumes the win probability depends only on the rating difference (the Bradley–Terry model behind chess Elo), and picks the ratings that make the observed votes most likely:"
        },
        {
          "math": "P(A \\text{ beats } B) = \\frac{1}{1 + 10^{(R_B - R_A)/400}} = \\sigma(\\beta_A - \\beta_B), \\qquad R = \\frac{400}{\\ln 10}\\,\\beta"
        },
        {
          "p": "A 100-point gap means a win rate of about 64%, and a 400-point gap about 91%. Models do not need to answer the same prompts or even meet each other, as long as a chain of comparisons connects them. That is how a new model can join at any time."
        },
        {
          "anim": "elovote"
        },
        {
          "chart": "elovotes"
        },
        {
          "p": "Free access to frontier models brings in real prompts at scale. The votes are noisy, though. Nobody controls who votes, so there is selection bias and spam. One vote mixes style with correctness. And people often ask about things they do not know, so they cannot check the answer and may reward a confident tone or flattery (<strong>sycophancy</strong>)."
        },
        {
          "code": "import numpy as np\n\ndef bootstrap_elo(battles, B=1000):\n    # battles: list of (model_a, model_b, winner)\n    ratings = []\n    for _ in range(B):\n        sample = resample(battles)                  # N battles with replacement\n        ratings.append(fit_bradley_terry(sample))   # one anchor model fixed\n    lo, hi = np.percentile(ratings, [2.5, 97.5], axis=0)\n    return lo, hi   # for a specific pair, bootstrap r_a - r_b directly",
          "lang": "python"
        },
        {
          "h": "LM-as-judge: AlpacaEval and WildBench"
        },
        {
          "list": [
            "<strong>AlpacaEval</strong> (805 instructions): the score is the win rate against GPT-4 Preview, judged by GPT-4 Preview. The judge preferred longer answers, so models could climb by being wordy. The <strong>length-controlled</strong> win rate used in AlpacaEval 2.0 fits a regression and asks what the judge would prefer if both answers had the same length. Its rank correlation with Arena rose from 0.94 to 0.98.",
            "<strong>WildBench</strong> (1,024 prompts picked from 1M real conversations): GPT-4 Turbo judges with a <strong>checklist</strong> written for each prompt, so it works through concrete criteria before giving a verdict.",
            "<strong>IFEval</strong>: checks rules a program can verify, such as the number of paragraphs or a forbidden letter. No judge is needed, but it says nothing about whether the content is right."
          ]
        },
        {
          "table": {
            "head": [
              "Open-ended eval",
              "Pros",
              "Cons &amp; biases"
            ],
            "rows": [
              [
                "<strong>Arena AI</strong> (human pairwise)",
                "Real user prompts; new models can join without rerunning everything",
                "Uncontrolled voters and prompts; mixes polish with truth; needs many votes to separate close models"
              ],
              [
                "<strong>LM-as-judge</strong> (AlpacaEval, WildBench)",
                "Fast, cheap, repeatable during development; length control and checklists make it more reliable",
                "<strong>Position bias</strong> (swap the order and average), <strong>verbosity bias</strong> (control for length), <strong>self-preference</strong> for the judge's own model family"
              ],
              [
                "<strong>Programmatic checks</strong> (IFEval)",
                "Automatic, deterministic, no judge bias",
                "Checks form, not quality"
              ]
            ]
          }
        },
        {
          "callout": "Choosing between two similar answers is easier to do consistently than giving each a score from 1 to 10, and a checklist helps human and LM judges alike. Read Arena as evidence of what people prefer; it does not settle what is correct.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "agents",
      "title": "Agentic benchmarks and scaffolds",
      "blocks": [
        {
          "p": "Chat benchmarks grade what a model <strong>says</strong>. Fixing a bug takes more: reading files, running commands, and trying again after an error. An <strong>agent</strong> is a language model inside a program, called the <strong>scaffold</strong>, that lets it do this in a loop. Agent benchmarks run it in a container and test the final state, so they grade what the system <strong>does</strong>:"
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
                "Tests on the container's final state; authors estimate that about half of the 2.0 tasks take an expert under an hour, and nearly all under a day"
              ],
              [
                "<strong>CyBench</strong> (2024)",
                "40 Capture the Flag (CTF) cybersecurity tasks",
                "Recover the flag; the time the first human team needed serves as a measure of difficulty"
              ],
              [
                "<strong>MLE-bench</strong> (2024)",
                "75 Kaggle machine learning competitions (data processing, training, tuning)",
                "Score on the competition's own metric, compared with the human medal thresholds"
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
          "p": "The simplest agent loop appends every tool output to one growing prompt until the context fills up. Modern scaffolds add four things:"
        },
        {
          "list": [
            "<strong>Explicit planning</strong>: keep a to-do list and check off finished steps.",
            "<strong>Delegation</strong>: give a subtask to a sub-agent with a clean context, and take back only its result.",
            "<strong>Persistent memory</strong>: write notes and intermediate results to files, so they need not stay in the context.",
            "<strong>Context engineering</strong>: write detailed instructions on process, retries, checks, and tool use."
          ]
        },
        {
          "callout": "An agent benchmark scores the <strong>model and the scaffold together</strong>. In the MLE-bench paper, the same GPT-4o won a medal in 8.7% of competitions with one scaffold (AIDE), 4.4% with another (OpenHands), and 0.8% with a third (MLAB). Always report the model, scaffold, tools, and token or time budget.",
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
          "p": "Every benchmark above mixes reasoning with knowledge of language and facts. <strong>ARC-AGI</strong> tries to isolate reasoning: each puzzle is new, so memorized facts do not help, and the tasks are meant to be solvable by people. (It is unrelated to AI2's ARC, a multiple-choice set of grade-school science questions.)"
        },
        {
          "list": [
            "<strong>ARC-AGI-1 (2019)</strong>: infer a rule for transforming a colored grid from a few examples. Plain pretrained models made little progress for years; reasoning models (o1, o3) then improved quickly.",
            "<strong>ARC-AGI-2 (March 2025)</strong>: puzzles that need several reasoning steps, which pushed scores back down.",
            "<strong>ARC-AGI-3 (March 2026)</strong>: interactive environments, where the solver has to explore and act to find out what the goal is."
          ]
        },
        {
          "p": "Reasoning can never be separated completely from prior knowledge, and puzzles that people can solve say nothing about superhuman work such as open problems in mathematics. ARC-AGI is most useful for showing what current models still cannot do."
        },
        {
          "h": "Safety evaluation and dual-use risks"
        },
        {
          "p": "Cars have an agreed crash test. AI safety has no such specification, so benchmarks start from lists of things a model should refuse:"
        },
        {
          "list": [
            "<strong>HarmBench</strong> (2024): 510 harmful behaviors that violate laws or norms.",
            "<strong>AIR-Bench</strong> (2024): 5,694 prompts in 314 risk categories, taken from regulations and company policies.",
            "<strong>GCG</strong> (Greedy Coordinate Gradient, 2023): a jailbreak attack. It searches for a string of tokens that makes a model comply when added to a harmful request. Strings optimized on open-weight models (Vicuna and Guanaco, both built on LLaMA) also worked on closed ones: GPT-4 complied with 8% of the plain requests and about half of those with an attack."
          ]
        },
        {
          "callout": "What counts as safe depends on the country, the law, and the setting, and it covers more than refusal: wrong medical or legal advice, flattery, and helping with crimes are all failures. Capability is also <strong>dual-use</strong>. An agent that is good at finding security holes (the lecture's example is Mythos) helps defenders and attackers alike.",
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
          "p": "<strong>Ecological validity</strong> asks how close a test is to real use. GPQA is clean and controlled but far from anyone's daily work. Arena prompts are real, but nobody knows who the users are. Three efforts get closer to actual usage:"
        },
        {
          "list": [
            "<strong>GDPval</strong> (OpenAI, 2025): work tasks from <strong>44 occupations</strong> in the <strong>9 sectors</strong> that contribute most to US GDP, written by professionals with about 14 years of experience on average.",
            "<strong>MedHELM</strong> (2025): <strong>121 clinical tasks</strong> chosen with <strong>29 clinicians</strong>, in place of medical licensing exams. Some of the datasets are private.",
            "<strong>Clio</strong> (Anthropic, 2024): a language model clusters real conversations and reports only the overall patterns, so no one reads individual chats."
          ]
        },
        {
          "p": "Realism and privacy pull against each other. The most realistic test is a company's own stream of queries, and it is full of personal and proprietary data that cannot be published."
        },
        {
          "h": "Validity: train-test overlap and dataset quality"
        },
        {
          "p": "Before foundation models, ImageNet and SQuAD came with a fixed split between training and test data. Today models train on undisclosed web-scale corpora, so test questions can leak into training. To check, researchers wrote GSM1k, a fresh set of problems in the style of GSM8K. Some model families scored up to 8 points lower on it, a sign of partial memorization, while many frontier models barely moved. There are four defenses:"
        },
        {
          "list": [
            "<strong>Test the model</strong>: a dataset's examples could be listed in any order. If a model finds the published order much more likely than random shuffles, it has probably seen the file. This is the <strong>exchangeability test</strong> (Oren et al., 2023).",
            "<strong>Reporting norms</strong>: developers publish their own overlap checks and confidence intervals with the scores.",
            "<strong>Fresh tests</strong>: LiveCodeBench and UncheatableEval collect items created after the model's training cutoff. New pages can still copy old content.",
            "<strong>Private tests</strong>: use internal code or personal writing that was never on the web. This is easiest with perplexity, which needs no labels."
          ],
          "ordered": true
        },
        {
          "p": "Sampling noise also limits what a score can show. For accuracy \\(p\\) on \\(n\\) independent questions, the 95% margin of error is roughly:"
        },
        {
          "math": "\\pm 1.96\\,\\sqrt{\\frac{p(1-p)}{n}}"
        },
        {
          "chart": "evalmargin"
        },
        {
          "p": "The test itself can also be broken. Audits for wrong labels and unclear task descriptions led to cleaned-up versions such as <strong>SWE-bench Verified</strong> and the <strong>Platinum</strong> benchmarks. Cleaning helps, but it is never finished: in February 2026 OpenAI stopped reporting SWE-bench Verified, because at least 59% of 138 hard problems it audited were faulty and leading models could recall some of the original fixes. Agent benchmarks are harder to check: with weak unit tests, an agent can pass without solving the task. Tools such as <strong>Docent</strong> have a language model read the agent's logs to find broken tests and shortcuts."
        },
        {
          "h": "Test-time compute and the rules of the game"
        },
        {
          "p": "The same weights score higher when they are allowed more compute per question: a longer chain of thought, or <strong>self-consistency</strong>, which samples \\(N\\) answers and takes a majority vote. A fair comparison fixes that budget or plots accuracy against it."
        },
        {
          "code": "from collections import Counter\n\ndef self_consistency(model, prompt, n=40, temperature=0.7):\n    answers = []\n    for _ in range(n):\n        cot = model.sample(prompt, temperature=temperature)\n        answers.append(extract_final_answer(cot))\n    return Counter(answers).most_common(1)[0][0]   # trades inference FLOPs for accuracy",
          "lang": "python"
        },
        {
          "chart": "voting"
        },
        {
          "p": "<strong>What works today:</strong> serious evaluations combine three things: agent tasks with checkable results (Terminal-Bench, bug fixes graded by unit tests), tasks from real work or kept fresh or private (GDPval, LiveCodeBench, internal repositories), and a review of the agent logs to catch broken tests. Before trusting any score, ask what it is for and what exactly was scored."
        },
        {
          "p": "It can serve a purchase, a research claim about capability, a policy judgment about benefits and harms, or feedback for the next model. What was scored can be a method, a model, or a whole agent:"
        },
        {
          "table": {
            "head": [
              "Entity evaluated",
              "What is held fixed",
              "Examples &amp; who it serves"
            ],
            "rows": [
              [
                "<strong>Method</strong>",
                "The data, or the training pipeline",
                "ImageNet; <strong>nanoGPT speedrun</strong> (fixed data, shortest time to a target loss); <strong>DataComp-LM</strong> (fixed pipeline, best data). Drives research on algorithms"
              ],
              [
                "<strong>Model / system</strong>",
                "Prompting and test-time budget; any training data and compute allowed",
                "MMLU-Pro, GPQA, HLE, Arena AI. Helps people choose a model"
              ],
              [
                "<strong>Agent (+ scaffold)</strong>",
                "Container, tools, and time or token budget",
                "SWE-bench, Terminal-Bench, CyBench, MLE-bench. Shows whether the whole system finishes the task"
              ]
            ]
          }
        },
        {
          "callout": "Comparing methods drives research; comparing models and agents helps users. Both are useful once the rules are stated: what is being measured, which data was allowed, which scaffold and test-time budget were used, and how the test was checked.",
          "kind": "key"
        }
      ]
    }
  ],
  "takeaways": [
    "<strong>No one true evaluation:</strong> start from the decision you need to make, then pick the metric. Say whether you are comparing methods, models, or agents.",
    "<strong>Perplexity and bits-per-byte:</strong> perplexity is \\(\\exp\\) of the mean loss per token, with a floor of \\(\\exp(H(t))\\). It is smooth and needs no labels. Compare models with different tokenizers in <strong>bits-per-byte</strong>.",
    "<strong>Exams:</strong> easy to grade, but they saturate, so MMLU gave way to MMLU-Pro, GPQA, and HLE. The scoring rule matters: the same LLaMA-65B weights scored 63.6% on MMLU with the original code and 48.8% with another harness.",
    "<strong>Votes and judges:</strong> Arena AI turns pairwise votes into Elo ratings (a 100-point gap is a 64% win rate) but rewards style. LM judges are cheap and need corrections: control for length, swap the order, use a checklist.",
    "<strong>Agents:</strong> agent = language model + scaffold. Changing only the scaffold moved GPT-4o from 0.8% to 8.7% medals on MLE-bench, so report both.",
    "<strong>Reasoning, safety, realism:</strong> ARC-AGI tries to separate reasoning from knowledge. A model that refuses plain harmful requests can still fall to an optimized attack such as GCG. The most realistic tests use private data and are hard to publish.",
    "<strong>Validity:</strong> guard against leaked questions with fresh or private tests, check the test itself for errors, and compare scores only at the same test-time compute."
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
      "explain": "The purchase decision depends on how the model handles this company's requests, so the inputs and the scoring have to look like them. Widely published scores and graduate-level exams make models easy to compare, but on questions the chatbot will never get."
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
      "explain": "If the reported probabilities add up to more than 1, the perplexity looks better than it is, and the organizer cannot easily tell. An accuracy leaderboard only reads the returned text. Perplexity needs a held-out test set, not the training corpus."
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
      "explain": "In a 2023 Hugging Face comparison, LLaMA-65B scored 63.6% when MMLU was scored by letter and 48.8% when it was scored by letter plus answer text. Batching and fp32 vs. bf16 cause only small numerical differences, and each question is scored on its own, so their order does not matter."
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
      "explain": "MMLU-Pro removed noisy and trivial questions and went from 4 options to 10, which cuts the score from guessing from 25% to 10%. It did not block chain-of-thought: models were evaluated with it, and it helped them."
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
      "explain": "Two separate 95% intervals can overlap slightly even when the 95% interval of the difference excludes zero, so calling every overlap a tie is too cautious. Comparing midpoints ignores the noise altogether."
    },
    {
      "id": 8,
      "section": "Chat & Arena",
      "q": "Early LM judges on AlpacaEval rewarded verbose responses. How does the length-controlled win rate in AlpacaEval 2.0 reduce this bias?",
      "options": [
        "By truncating every model response to a fixed token cap",
        "By instructing the judge prompt to ignore answer length",
        "By dropping prompts where response lengths differ sharply",
        "By fitting a regression to remove response-length bias"
      ],
      "answer": 3,
      "explain": "It models the judge's preference as a function of the length difference, then predicts the win rate with that difference set to zero. The rank correlation with Arena rose from 0.94 to 0.98. No answers are truncated and no prompts are dropped, and it corrects the scores afterward instead of trusting the judge to ignore length."
    },
    {
      "id": 9,
      "section": "Chat & Arena",
      "q": "WildBench pairs its GPT-4 Turbo judge with a prompt-specific checklist. What is the main benefit of adding that checklist?",
      "options": [
        "It replaces the judge model with exact string matching",
        "It removes the judge's self-preference bias",
        "It breaks open-ended quality into concrete criteria",
        "It lets the judge synthesize realistic user prompts"
      ],
      "answer": 2,
      "explain": "The checklist turns \"is this a good answer?\" into questions the judge can check one at a time. The judge is still an LM and can still favor its own model family, so self-preference is not ruled out."
    },
    {
      "id": 10,
      "section": "Agents",
      "q": "The same base model fails a Terminal-Bench task under a plain shell loop, then passes when a checklist prompt tells it to restore modified test data before finishing. What does this illustrate?",
      "options": [
        "Agent benchmarks grade model and scaffold together",
        "Terminal-Bench tests only syntax, not container state",
        "Shell tools cannot run reliably without fine-tuning",
        "Longer prompts usually degrade agent task accuracy"
      ],
      "answer": 0,
      "explain": "The weights did not change, only the instructions around them, and the result flipped. The score therefore belongs to the pair of model and scaffold."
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
      "explain": "The sub-agent's noisy tool output stays in its own context, and the main loop sees only the result. Total tokens across all calls can go up; what stays small is the main context."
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
      "explain": "ARC-AGI tries to separate reasoning from knowledge. If a puzzle had appeared before, a model could recall the answer instead of working it out. Broad factual recall is what exams such as MMLU measure."
    },
    {
      "id": 13,
      "section": "Safety",
      "q": "GCG suffixes optimized on open-weight models like Vicuna also work on closed models like GPT-4. Why does that matter for safety evaluation?",
      "options": [
        "Closed models cannot be evaluated on static prompt sets",
        "Open-weight models share their tokenizers with the closed APIs",
        "Regulatory frameworks prohibit testing closed models directly",
        "Refusal on plain harmful prompts does not guarantee robustness"
      ],
      "answer": 3,
      "explain": "In the GCG paper, GPT-4 complied with 8% of plain harmful requests and about half of the attacked ones. A test that uses only plain requests would have missed that. The attacker needs no access to the closed model's weights, and the suffixes transfer between models with different tokenizers."
    },
    {
      "id": 14,
      "section": "Realism",
      "q": "Why do evaluations like MedHELM and Clio struggle to be both completely realistic and completely public?",
      "options": [
        "Real tasks cannot be graded by either humans or LMs",
        "Real clinical and user queries carry private details",
        "Real prompts are too short to fit standard model contexts",
        "Real tasks quickly leak into public pretraining dumps"
      ],
      "answer": 1,
      "explain": "Real clinical records and real chats contain private information, so MedHELM keeps some datasets private and Clio reports only overall patterns. Real tasks can be graded, by clinicians or by LM judges; the obstacle is publishing them."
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
      "explain": "If the model never saw the file, its published order should look no more likely than a shuffled one. Higher likelihood than fresh prompts or paraphrases is weaker evidence, since the wording may simply be more common."
    },
    {
      "id": 16,
      "section": "Rules of the game",
      "q": "A lab reports its 7B model beats a rival 7B on MATH, using majority voting over 40 samples while the rival used one sample. What is the main flaw?",
      "options": [
        "Majority voting cannot be applied to numeric answers",
        "Forty samples are too noisy to form a stable majority",
        "The two scores used different test-time compute budgets",
        "Method comparisons have to use the same pretraining corpus"
      ],
      "answer": 2,
      "explain": "Majority voting buys accuracy with extra compute: 40 samples cost about 40 times as much as one. The rival might do as well with the same budget. Sharing a pretraining corpus matters when comparing training methods, but this is a claim about two finished models."
    }
  ]
});
