/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 16,
  "estMinutes": 20,
  "topics": [
    "RLVR",
    "GRPO",
    "DeepSeek-R1",
    "reasoning",
    "verifiable rewards"
  ],
  "overview": "RLHF hits a scaling ceiling because learned reward models are imperfect proxies that break under heavy optimization. Lecture 16 covers <strong>RL with Verifiable Rewards (RLVR)</strong> — replacing the learned RM with programmatic checkers (math answer match, code unit tests) — the critic-free <strong>GRPO</strong> algorithm and its Dr. GRPO bias audit, and three open reasoning recipes (DeepSeek-R1, Kimi k1.5, Qwen3), along with evidence on emergent long CoT and verifier hacking.",
  "sections": [
    {
      "id": "rlvr-motivation",
      "title": "Why verifiable rewards",
      "blocks": [
        {
          "p": "Lecture 15 ended on over-optimization: a learned reward model is an imperfect proxy, so optimizing it hard eventually decouples reward from true quality (Goodhart). That caps how far you can push RLHF. The way out is to move to domains where a program can check the outcome, so the reward is much closer to what you actually want."
        },
        {
          "p": "<strong>RLVR</strong> (RL with Verifiable Rewards; Lambert et al. 2024, Tulu 3) replaces the learned RM with a <strong>verifier</strong>: for math, check the final answer against ground truth; for code, run unit tests. The reward is typically binary and computed by a program. It is much harder to exploit than a learned RM, but not immune: a checker sees only what it tests, so a wrong derivation with the right final answer, or a patch that satisfies weak unit tests, still scores 1."
        },
        {
          "callout": "With a verifier there is no <em>learned</em> reward error to over-optimize, so RL can run much longer before reward and quality come apart. The verifier is still a proxy (its gaps can be exploited), just a much tighter one. DeepSeek-R1 then showed that process reward models (PRMs) and MCTS are not required for strong reasoning: outcome-reward RL was enough, and the paper lists both among its unsuccessful attempts.",
          "kind": "insight"
        },
        {
          "table": {
            "head": [
              "",
              "RLHF (learned RM)",
              "RLVR (verifier)"
            ],
            "rows": [
              [
                "Reward source",
                "Bradley-Terry model fit to preferences",
                "rule / checker: answer match, unit tests"
              ],
              [
                "Hackable?",
                "yes — over-optimizes RM error",
                "much less — no learned RM proxy, but buggy/leaky verifiers can still be exploited"
              ],
              [
                "Scaling RL",
                "limited by over-optimization",
                "can push much harder"
              ],
              [
                "Domain",
                "open-ended, subjective",
                "verifiable: math, code, logic"
              ]
            ]
          }
        }
      ]
    },
    {
      "id": "ppo-recap",
      "title": "Recap PPO, and why a new algorithm",
      "blocks": [
        {
          "p": "RLVR still needs a policy-gradient optimizer. Recall the PPO lineage: vanilla policy gradients (unbiased, high variance) \\(\\rightarrow\\) TRPO (trust region) \\(\\rightarrow\\) PPO (clip the importance ratio). In the LM setting it is a contextual bandit: one reward at the final token for the whole response, plus a per-token KL penalty to the reference."
        },
        {
          "math": "\\nabla_\\theta\\,\\mathbb{E}_{z\\sim\\pi_\\theta}\\!\\left[R(z)\\right] \\;=\\; \\mathbb{E}_{z\\sim\\pi_\\theta}\\!\\left[\\,R(z)\\,\\nabla_\\theta \\log \\pi_\\theta(z)\\,\\right]"
        },
        {
          "h": "Why not just use PPO or DPO?"
        },
        {
          "list": [
            "<strong>PPO:</strong> complicated to implement, and the <em>value network</em> (critic) is a second trained model, often as large as the policy, that needs its own tuning.",
            "<strong>DPO:</strong> assumes inherently <em>pairwise</em> Bradley-Terry data, and is offline/off-policy (can be iterated online, but awkwardly). Verifiable rewards are scalar per-sample, not pairwise."
          ]
        },
        {
          "callout": "A policy-sized critic roughly doubles the trainable parameters, along with their gradients and optimizer state. Its main job is variance reduction via a learned baseline, so if you can get a good baseline another way, you can delete it. GRPO does exactly that.",
          "kind": "note"
        }
      ]
    },
    {
      "id": "grpo",
      "title": "GRPO: group-relative advantages, no critic",
      "blocks": [
        {
          "p": "GRPO (Group Relative Policy Optimization; Shao et al. 2024, DeepSeekMath) keeps PPO's clipped ratio but <strong>removes the value network</strong>. For each prompt it samples a <strong>group</strong> of \\(G\\) responses and uses the group itself as the baseline — the advantage is each response's reward, z-scored within its group."
        },
        {
          "math": "\\hat{A}_{i} \\;=\\; \\frac{r_i - \\mathrm{mean}\\!\\left(\\{r_1,\\dots,r_G\\}\\right)}{\\mathrm{std}\\!\\left(\\{r_1,\\dots,r_G\\}\\right)}"
        },
        {
          "p": "Every token of response \\(i\\) inherits the same scalar \\(\\hat{A}_i\\) (a bandit/outcome reward — no per-token credit assignment). With ratio \\(\\rho_{i,t}=\\pi_\\theta(y_{i,t}\\mid x,y_{i,\\lt t})/\\pi_{\\theta_{\\mathrm{old}}}(\\cdot)\\), the objective is PPO's clip averaged over the group, with the KL added directly to the loss:"
        },
        {
          "math": "\\mathcal{J}_{\\mathrm{GRPO}}(\\theta) = \\mathbb{E}_{x\\sim\\mathcal{D},\\,\\{y_i\\}\\sim\\pi_{\\theta_{\\mathrm{old}}}(\\cdot\\mid x)}\\!\\left[\\frac{1}{G}\\sum_{i=1}^{G}\\frac{1}{|y_i|}\\sum_{t=1}^{|y_i|} \\min\\!\\left(\\rho_{i,t}\\hat{A}_i,\\; \\mathrm{clip}(\\rho_{i,t},1-\\epsilon,1+\\epsilon)\\,\\hat{A}_i\\right) - \\beta\\,\\mathbb{D}_{\\mathrm{KL}}\\!\\left(\\pi_\\theta(\\cdot\\mid x)\\;\\|\\;\\pi_{\\mathrm{ref}}(\\cdot\\mid x)\\right)\\right]"
        },
        {
          "code": "import torch\n\n# one prompt -> G sampled responses; scalar verifier reward per response\nr = torch.tensor([verify(x, y_i) for y_i in group], dtype=torch.float32)  # (G,)\nadv = ((r - r.mean()) / (r.std() + 1e-4)).detach()  # stop_gradient; L16 uses 1e-4 (L17: 1e-5)\n# broadcast: every token of response i takes advantage adv[i]; NO value network\n# KL to the reference is added to the loss, not folded into the reward",
          "lang": "python"
        },
        {
          "p": "In the fully online case (one update per rollout batch, so \\(\\rho_{i,t}=1\\) and clipping is inactive), GRPO is simply <em>policy gradient with group-normalized rewards</em>. The whole method fits in a few dozen lines — the practical appeal that made RLVR accessible."
        },
        {
          "table": {
            "head": [
              "",
              "PPO",
              "GRPO"
            ],
            "rows": [
              [
                "Baseline",
                "learned value network (critic)",
                "group mean over \\(G\\) samples"
              ],
              [
                "Extra model",
                "yes (critic, ~same size)",
                "none"
              ],
              [
                "Advantage",
                "GAE from value estimates",
                "z-score within the group"
              ],
              [
                "Memory / tuning",
                "heavy",
                "light"
              ]
            ]
          }
        }
      ]
    },
    {
      "id": "baseline-and-bias",
      "title": "Is GRPO's baseline valid? Length and difficulty bias",
      "blocks": [
        {
          "p": "RL theory (Sutton and Barto) says you may subtract any <em>state-dependent</em> term from the reward without biasing the gradient. Subtracting the group <strong>mean</strong> is fine: the mean includes \\(r_i\\) itself, but \\(r_i-\\bar r=\\frac{G-1}{G}\\big(r_i-\\text{mean of the others}\\big)\\), so this only shrinks the gradient by a constant factor. Dividing by the group <strong>std</strong> is not a baseline at all: it is a multiplicative factor that depends on the sampled rewards and differs per prompt, so standard GRPO is a <em>biased</em> estimator of the policy gradient."
        },
        {
          "callout": "Two GRPO biases (Liu et al. 2025, 'Dr. GRPO'): (1) dividing by the std creates a <strong>difficulty bias</strong>: low within-group variance inflates \\(|\\hat{A}|\\), upweighting too-easy and too-hard prompts; (2) the per-response \\(1/|y_i|\\) factor creates a <strong>length bias</strong>: a longer wrong answer spreads its penalty over more tokens (drifting longer), while a shorter right answer concentrates its reward (drifting shorter). Dropping \\(1/\\mathrm{std}\\) and replacing \\(1/|y_i|\\) with a constant normalizer (e.g., max length) recovers an unbiased gradient, equal to \\(\\tfrac{G-1}{G}\\) times REINFORCE leave-one-out (RLOO).",
          "kind": "pitfall"
        },
        {
          "chart": "grpostd"
        },
        {
          "math": "\\hat{A}_i^{\\mathrm{RLOO}} \\;=\\; r_i - \\frac{1}{G-1}\\sum_{j\\neq i} r_j"
        },
        {
          "p": "This matters for interpreting R1-Zero. Dr. GRPO argues that part of the response <em>lengthening</em> during training may come from the \\(1/|y_i|\\) term, and finds that DeepSeek-V3-Base already produces self-reflection ('Aha', 'wait') before any RL. Reflection is more frequent in R1-Zero but does not correlate positively with accuracy. So the 'aha moment' is better read as RL amplifying a behavior the base model already has."
        }
      ]
    },
    {
      "id": "deepseek-r1",
      "title": "DeepSeek-R1: reasoning from pure RL",
      "blocks": [
        {
          "p": "DeepSeek-R1 (2025) reached results comparable to OpenAI's o1 (AIME 2024 79.8 vs 79.2; GPQA Diamond 71.5 vs 75.7) with a simple, openly described RL recipe, and showed that MCTS and process reward models are not required for strong reasoning."
        },
        {
          "h": "R1-Zero: RL with no SFT"
        },
        {
          "p": "Start from the DeepSeek-V3 base, run GRPO with two <strong>rule-based</strong> rewards only — an <strong>accuracy</strong> reward (is the final answer correct?) and a <strong>format</strong> reward (did it use the <code>&lt;think&gt;</code> tags?). No SFT, no learned RM. Over training, chains of thought get longer and the model starts to self-verify and backtrack — the emergent 'aha moment.'"
        },
        {
          "callout": "R1-Zero's lesson: long chain-of-thought and self-correction can emerge from <em>pure</em> RL on a verifiable signal, with no reasoning demonstrations in post-training. The capability was at least partly latent in the base model, and RL on correctness strengthened it.",
          "kind": "insight"
        },
        {
          "h": "R1: making it usable"
        },
        {
          "p": "R1-Zero's outputs are hard to read (language mixing, messy formatting). R1 adds structure around the same RL core: a small <strong>long-CoT SFT cold start</strong>, a <strong>language-consistency</strong> reward on the CoT, and a multi-stage pipeline — reasoning RL \\(\\rightarrow\\) SFT on ~600k reasoning samples (rule-checked, some judged by V3) + ~200k general samples \\(\\rightarrow\\) a final RL stage that mixes rule-based rewards for reasoning with learned reward models for general tasks (still GRPO, according to the lecture)."
        },
        {
          "p": "<strong>Distillation:</strong> SFT on the same ~800k samples makes Qwen2.5 and Llama students reason. In the paper's one direct comparison, Qwen-32B distilled from R1 scores 72.6 on AIME 2024, against 47.0 for Qwen-32B-Base trained with large-scale RL for over 10K steps. The authors conclude that RL on a small model costs far more compute and may still not reach distilled performance."
        }
      ]
    },
    {
      "id": "case-studies",
      "title": "Kimi k1.5 and Qwen3",
      "blocks": [
        {
          "p": "Two more open recipes from 2025 support and extend this."
        },
        {
          "p": "<strong>Kimi k1.5</strong> (2025) also reports matching o1. Its objective is verified reward minus a KL to the current iteration's policy. A DPO-style derivation (nonparametric optimum, solve for \\(r\\), squared-loss surrogate) turns this into a policy gradient with a mean-reward baseline and a log-ratio regularizer, with neither GRPO's std nor its \\(1/|y_i|\\) factor. To shorten CoTs it adds an explicit <strong>length reward</strong> \\(\\lambda = 0.5 - \\frac{\\ell_i-\\ell_{\\min}}{\\ell_{\\max}-\\ell_{\\min}}\\): correct answers receive \\(\\lambda\\), incorrect ones \\(\\min(0,\\lambda)\\), so long correct answers lose reward and wrong answers are penalized once they pass the midpoint of the group's length range. It is phased in after an initial stage, because it can slow training early on."
        },
        {
          "chart": "kimilen"
        },
        {
          "p": "Shared RLVR craft: <strong>difficulty filtering and curriculum</strong> — Kimi excludes multiple-choice, true/false and proof questions, drops any prompt whose answer the model can guess within 8 tries without a chain of thought, and samples problems in proportion to \\(1-\\text{success rate}\\). For code it generates new test cases; for math it trains a CoT reward model (~800k labeled examples) to judge answer equivalence, so even 'verifiable' math can rely on a learned checker."
        },
        {
          "p": "<strong>Qwen3</strong> pushes <strong>low-data RLVR</strong>: GRPO on only 3,995 query-verifier pairs, chosen to be unused in the cold start, learnable by the cold-start model, hard, and broad in topic. AIME'24 for the 235B-A22B model rises from 70.1 to 85.1 over 170 RL steps. The report then adds <em>thinking-mode fusion</em>: SFT on mixed thinking / non-thinking data controlled by <code>/think</code> and <code>/no_think</code> flags (with <code>&lt;think&gt;</code> blocks), plus an early-stop string that caps CoT length. The later stages cost a little: for the 32B model in thinking mode, AIME'24 goes from 83.8 after reasoning RL to 81.9 after fusion and 81.4 after general RL. The lecture attributes the math/STEM drop to general-purpose RLHF, but on AIME most of it comes from the fusion SFT."
        },
        {
          "table": {
            "head": [
              "Model",
              "Base",
              "RL algo",
              "Notable"
            ],
            "rows": [
              [
                "R1-Zero",
                "DeepSeek-V3",
                "GRPO",
                "pure RL, accuracy+format rewards, emergent CoT"
              ],
              [
                "R1",
                "DeepSeek-V3",
                "GRPO",
                "SFT cold start + language-consistency, multi-stage"
              ],
              [
                "Kimi k1.5",
                "in-house",
                "baselined PG (DPO-style)",
                "explicit length-control reward, curriculum"
              ],
              [
                "Qwen3",
                "Qwen3 base",
                "GRPO",
                "low-data (~4k), thinking-mode fusion"
              ]
            ]
          }
        }
      ]
    },
    {
      "id": "reward-design",
      "title": "Reward design, length, and infrastructure",
      "blocks": [
        {
          "p": "Once the algorithm is this simple, much of the work in RLVR moves to <strong>reward design</strong>. Published recipes add several components together:"
        },
        {
          "list": [
            "<strong>Correctness</strong> (primary): verifier output — answer match or unit tests pass.",
            "<strong>Format</strong>: emit the thinking tags / required structure (cheap to check, stabilizes parsing).",
            "<strong>Language consistency</strong>: discourage CoT language mixing (R1).",
            "<strong>Length shaping</strong>: explicit rewards to compress CoT once accuracy is established (Kimi)."
          ]
        },
        {
          "p": "GRPO still includes a <strong>KL to the reference</strong> (DeepSeekMath uses \\(\\beta=0.04\\)), added directly to the loss rather than folded into the reward. It uses Schulman's <strong>k3</strong> estimator (evaluated per token with \\(r_t=\\pi_{\\mathrm{ref}}(y_t\\mid x,y_{\\lt t})/\\pi_\\theta(y_t\\mid x,y_{\\lt t})\\)), which is unbiased under \\(y\\sim\\pi_\\theta\\) (since \\(\\mathbb{E}_{\\pi_\\theta}[r-1]=0\\)) and non-negative (\\(r - \\log r - 1 \\ge 0\\) for all \\(r>0\\)):"
        },
        {
          "math": "\\mathbb{D}_{\\mathrm{KL}}\\!\\left[\\pi_\\theta \\,\\|\\, \\pi_{\\mathrm{ref}}\\right] \\;\\approx\\; \\frac{\\pi_{\\mathrm{ref}}(y_t\\mid x,y_{<t})}{\\pi_\\theta(y_t\\mid x,y_{<t})} - \\log\\frac{\\pi_{\\mathrm{ref}}(y_t\\mid x,y_{<t})}{\\pi_\\theta(y_t\\mid x,y_{<t})} - 1 \\;\\ge\\; 0"
        },
        {
          "p": "<strong>Watch response length.</strong> Longer CoT can improve accuracy, but GRPO's \\(1/|y_i|\\) factor can also lengthen <em>wrong</em> answers without improving anything. Removing the factor (Dr. GRPO / RLOO) fixes that bias; an explicit length reward (Kimi) controls CoT cost. They address different problems, so track the length of correct and incorrect responses separately."
        },
        {
          "callout": "<strong>RL infra is often the bottleneck.</strong> On-policy RL interleaves (slow) autoregressive rollouts with training, often across two different frameworks (an inference engine for generation, a training stack for updates), and long CoTs make batch lengths wildly uneven. Low GPU utilization, rather than the algorithm, is often what limits progress.",
          "kind": "note"
        },
        {
          "callout": "<strong>Spring 2026 update — agentic RL and verifier hacking:</strong> Spring 2026 adds <strong>Qwen3-Coder-Next</strong> (~600B mid-training tokens, ~800k SWE-bench-style environments, 4 specialized domain experts distilled into one 3B-active-parameter model reaching ~70.6% on SWE-bench) and emphasizes that a verifier is an attack surface, not an oracle: aggressive RL exploits hidden <strong>Git history</strong> to peek at ground-truth patches (even adding remotes if <code>git log</code> is blocked) and edge cases in formal <strong>Lean</strong> proof checkers. Strict sandbox isolation and verifier hardening are mandatory.",
          "kind": "pitfall",
          "title": "Spring 2026 update"
        }
      ]
    }
  ],
  "takeaways": [
    "RLVR replaces the learned RM with a programmatic verifier (math exact match, unit tests), breaking RLHF's RM-overoptimization ceiling — but verifiers remain hackable attack surfaces requiring sandbox isolation.",
    "GRPO removes PPO's value network: sample \\(G\\) rollouts per prompt, compute within-group advantages \\(\\hat{A}_i=(r_i-\\bar{r})/(s_r+\\delta)\\) (detached), and add the k3 KL penalty directly to the loss.",
    "With one gradient step per rollout batch (\\(\\rho_{i,t}=1\\)), clipping is inactive and GRPO reduces to group-normalized policy gradient.",
    "GRPO carries two biases (Dr. GRPO): \\(1/s_r\\) overweights very easy/hard prompts (difficulty bias) and \\(1/|y_i|\\) dilutes penalties on long wrong answers while concentrating rewards on short right ones (length bias); dropping both yields unbiased advantages equal to \\(\\tfrac{G-1}{G}\\) times RLOO.",
    "DeepSeek-R1-Zero reaches near-o1 math with pure GRPO on rule-based accuracy + format rewards (no SFT, PRM, or MCTS), though V3-Base already emitted self-reflection tokens before RL.",
    "DeepSeek-R1 adds a long-CoT SFT cold start, language-consistency reward, ~800k Stage-2 SFT, and final RL; distilling those ~800k samples into Qwen-32B beat direct RL on AIME'24 (72.6 vs 47.0).",
    "Data curation (Kimi best-of-8 filtering, \\(1-\\text{success rate}\\) curriculum; Qwen3's 3,995 hard pairs raising 235B AIME'24 70.1 → 85.1), reward shaping, and rollout infra (long-CoT stragglers) dominate engineering effort."
  ],
  "references": [
    {
      "label": "CS336 Lecture 16 trace (Hashimoto)",
      "url": "https://cs336.stanford.edu/lectures/?trace=lecture_16"
    },
    {
      "label": "Shao et al. 2024 — DeepSeekMath (GRPO)",
      "url": "https://arxiv.org/abs/2402.03300"
    },
    {
      "label": "DeepSeek-AI 2025 — DeepSeek-R1",
      "url": "https://arxiv.org/abs/2501.12948"
    },
    {
      "label": "Liu et al. 2025 — Understanding R1-Zero-like training (Dr. GRPO)",
      "url": "https://arxiv.org/abs/2503.20783"
    },
    {
      "label": "Lambert et al. 2024 — Tulu 3 (RLVR)",
      "url": "https://arxiv.org/abs/2411.15124"
    },
    {
      "label": "Kimi Team 2025 — Kimi k1.5",
      "url": "https://arxiv.org/abs/2501.12599"
    },
    {
      "label": "Qwen Team 2025 — Qwen3 technical report",
      "url": "https://arxiv.org/abs/2505.09388"
    },
    {
      "label": "Ahmadian et al. 2024 — Back to Basics: REINFORCE / RLOO",
      "url": "https://arxiv.org/abs/2402.14740"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "RLVR",
      "q": "Which training setup is an example of RLVR?",
      "options": [
        "SFT on generated code that was kept because it passed hidden unit tests",
        "RL where the reward is whether generated code passes hidden unit tests",
        "DPO on pairs of generated programs that human reviewers have ranked",
        "RL where the reward comes from a model fit to human ratings of code"
      ],
      "answer": 1,
      "explain": "RLVR is reinforcement learning with a reward computed by a checker instead of a learned preference model. SFT on filtered samples also uses the tests, but as a data filter, not as a reward in an RL objective."
    },
    {
      "id": 2,
      "section": "RLVR",
      "q": "A math verifier compares only the final answer with the reference. Which failure can still appear under heavy RL?",
      "options": [
        "Identical answers get different rewards as the verifier samples its score",
        "Reward keeps rising as the policy exploits errors in a preference model",
        "Correct answers lose reward as the verifier overfits to the policy",
        "Full reward goes to flawed derivations that end in the right answer"
      ],
      "answer": 3,
      "explain": "A verifier sees only what it checks, so lucky or invalid reasoning with a matching answer is rewarded in full. The other failures need a learned or stochastic reward, which an exact-match rule is not."
    },
    {
      "id": 3,
      "section": "RLVR",
      "q": "What did DeepSeek-R1 show about process reward models (PRMs) and MCTS?",
      "options": [
        "Strong reasoning was reachable with outcome rewards and neither tool",
        "Strong reasoning needed a PRM, though MCTS could be left out",
        "They were needed early in training and could be dropped later",
        "They helped R1-Zero but hurt after the SFT cold start was added"
      ],
      "answer": 0,
      "explain": "R1 and R1-Zero used outcome rewards, and the paper lists PRMs and MCTS among its unsuccessful attempts. That shows they are not necessary, not that they can never help."
    },
    {
      "id": 4,
      "section": "GRPO",
      "q": "Four responses to one prompt get rewards [1, 1, 1, 0]. With the population std, what are GRPO's advantages for a correct and for the wrong response?",
      "options": [
        "+1.00 and −1.00",
        "+1.73 and −0.58",
        "+0.58 and −1.73",
        "+0.25 and −0.75"
      ],
      "answer": 2,
      "explain": "The mean is 0.75 and the population std is \\(\\sqrt{0.75\\cdot 0.25}\\approx 0.433\\), so the values are \\(0.25/0.433\\approx +0.58\\) and \\(-0.75/0.433\\approx -1.73\\). Stopping after centering gives +0.25 and −0.75."
    },
    {
      "id": 5,
      "section": "GRPO",
      "q": "Which PPO component does GRPO remove, and what takes over its job?",
      "options": [
        "The reward model; the group's majority answer is the label",
        "The reference model; the group's mean log-prob replaces it",
        "The critic; the group's mean reward serves as the baseline",
        "The ratio clipping; the group's reward std limits the step"
      ],
      "answer": 2,
      "explain": "The critic's job is to supply a baseline, and the mean over G responses to the same prompt does that without a second trained network. GRPO keeps the clipped ratio and the KL to the reference, and it still needs a reward from a verifier or a reward model."
    },
    {
      "id": 6,
      "section": "GRPO",
      "q": "GRPO makes exactly one gradient step per batch of rollouts. What happens to the ratio and the clip?",
      "options": [
        "The ratio is 1, so clipping is inactive and the step is a policy gradient step",
        "The ratio is 1, so its gradient is zero and just the KL term drives the update",
        "The ratio is far from 1, so clipping does most of the work of limiting the step",
        "The ratio is undefined, so the old policy has to be reloaded from a checkpoint"
      ],
      "answer": 0,
      "explain": "At the first step \\(\\pi_\\theta=\\pi_{\\theta_{\\mathrm{old}}}\\), so \\(\\rho=1\\) and \\(\\nabla\\rho=\\nabla\\log\\pi_\\theta\\): policy gradient with group-normalized rewards. The gradient would vanish only if you forgot to detach the denominator."
    },
    {
      "id": 7,
      "section": "Bias",
      "q": "Subtracting a prompt-dependent baseline keeps the policy gradient unbiased, but dividing by the group's reward std does not. Why?",
      "options": [
        "The baseline shifts every reward equally; the std flips the sign of some advantages",
        "The baseline's expected contribution is zero; the std rescales each prompt's gradient",
        "The baseline depends on the prompt; the std depends on the reference policy's samples",
        "The baseline lowers the variance; the std raises the variance, which adds the bias"
      ],
      "answer": 1,
      "explain": "\\(\\mathbb{E}_a[\\nabla\\log\\pi(a\\mid s)\\,b(s)]=0\\), so an additive term drops out in expectation. A multiplicative factor does not: it changes how much each prompt counts, and it depends on the sampled rewards. Variance and bias are separate properties."
    },
    {
      "id": 8,
      "section": "Bias",
      "q": "With binary rewards and 8 responses per prompt, which group has its advantages scaled up most by dividing by the std?",
      "options": [
        "5 of 8 correct",
        "4 of 8 correct",
        "6 of 8 correct",
        "7 of 8 correct"
      ],
      "answer": 3,
      "explain": "The scale factor is \\(1/\\mathrm{std}\\), and \\(\\sqrt{p(1-p)}\\) is 0.33 at 7/8, 0.43 at 6/8, 0.48 at 5/8 and 0.50 at 4/8. This is GRPO's difficulty bias toward very easy (or very hard) prompts. If all 8 are correct, every centered reward is zero and the group contributes nothing."
    },
    {
      "id": 9,
      "section": "Bias",
      "q": "Two wrong responses both have \\(\\hat{A}=-1\\) in standard GRPO, which averages the loss over \\(|y_i|\\) tokens. How does the per-token penalty on a 1,000-token response compare with a 10-token one?",
      "options": [
        "100 times smaller, so the long wrong answer is discouraged less per token",
        "100 times larger, so the long wrong answer is discouraged more per token",
        "The same, because every token of a response inherits the same advantage",
        "The same, because the std normalization cancels the difference in length"
      ],
      "answer": 0,
      "explain": "Each token is weighted by \\(\\hat{A}_i/|y_i|\\): −0.001 against −0.1. This is the length bias described in Dr. GRPO. Tokens do share \\(\\hat{A}_i\\), but the \\(1/|y_i|\\) factor comes on top; the std has nothing to do with length."
    },
    {
      "id": 10,
      "section": "R1",
      "q": "Which rewards was DeepSeek-R1-Zero trained on?",
      "options": [
        "A learned preference model and a rule-based format check",
        "A process reward model that scores each step of a solution",
        "Rule-based answer accuracy and a language-consistency score",
        "Rule-based checks of answer accuracy and output format"
      ],
      "answer": 3,
      "explain": "R1-Zero used two rule-based rewards: is the answer right, and are the thinking tags in place. The language-consistency reward came later, in R1, to fix R1-Zero's language mixing."
    },
    {
      "id": 11,
      "section": "R1",
      "q": "The Dr. GRPO authors examined DeepSeek-V3-Base before any RL. What did they conclude about R1-Zero's 'aha moment'?",
      "options": [
        "The base model reflected after a cold start, so SFT introduced it",
        "The base model already showed self-reflection, so RL amplified it",
        "The base model showed no self-reflection, so RL created it",
        "The base model reflected more often than R1-Zero, so RL reduced it"
      ],
      "answer": 1,
      "explain": "V3-Base already produced phrases like 'Aha' and 'wait'. They became more frequent in R1-Zero, but reflection did not correlate positively with accuracy. R1-Zero had no SFT cold start."
    },
    {
      "id": 12,
      "section": "R1",
      "q": "R1-Zero's outputs mixed languages and were hard to read. What did R1 add to fix this?",
      "options": [
        "A learned readability reward model in place of the accuracy reward",
        "A process reward model that scores the clarity of each CoT step",
        "A small long-CoT SFT cold start and a language-consistency reward",
        "A DPO stage in place of GRPO, on pairs ranked by readability"
      ],
      "answer": 2,
      "explain": "R1 starts from thousands of readable long-CoT examples and adds a reward for keeping the CoT in one language, while keeping rule-based rewards for reasoning. A PRM was tried and reported as unsuccessful."
    },
    {
      "id": 13,
      "section": "R1",
      "q": "On AIME 2024, how did Qwen-32B distilled from R1 compare with Qwen-32B trained directly with large-scale RL?",
      "options": [
        "The distilled model was well ahead, 72.6 to 47.0",
        "The distilled model was barely ahead, 48.1 to 47.0",
        "The RL-trained model was barely ahead, 48.1 to 47.0",
        "The RL-trained model was well ahead, 72.6 to 47.0"
      ],
      "answer": 0,
      "explain": "SFT on about 800k samples from the R1 pipeline beat more than 10K steps of RL on the same-size model. The authors add that RL on smaller models costs far more compute and may still not reach distilled performance."
    },
    {
      "id": 14,
      "section": "Case studies",
      "q": "Kimi k1.5's length reward is \\(\\lambda=0.5-\\frac{\\ell-\\ell_{\\min}}{\\ell_{\\max}-\\ell_{\\min}}\\); correct answers get \\(\\lambda\\), wrong ones \\(\\min(0,\\lambda)\\). Lengths in a group run from 1,000 to 3,000 tokens. What does a wrong 1,500-token answer get?",
      "options": [
        "−0.5",
        "+0.25",
        "−0.25",
        "0"
      ],
      "answer": 3,
      "explain": "\\(\\lambda=0.5-500/2000=+0.25\\), and \\(\\min(0,0.25)=0\\). Wrong answers earn no bonus for being short, and are penalized only past the midpoint of the range (2,000 tokens here)."
    },
    {
      "id": 15,
      "section": "Case studies",
      "q": "What did the Qwen3 report show about data for its reasoning-RL stage?",
      "options": [
        "About 800,000 problems were needed before AIME scores improved",
        "About 4,000 problems were enough once a PRM scored each step",
        "About 4,000 well-chosen problems were enough for a large AIME gain",
        "About 4,000 easy problems worked better than harder ones"
      ],
      "answer": 2,
      "explain": "Qwen3 used 3,995 query-verifier pairs with GRPO and raised AIME'24 from 70.1 to 85.1 in 170 steps for the 235B model. The problems were chosen to be hard but learnable, and the reward checked outcomes, not steps."
    },
    {
      "id": 16,
      "section": "Infra",
      "q": "A synchronous GRPO job on long-CoT math leaves its GPUs idle much of the time. What is the most likely cause?",
      "options": [
        "A rule-based answer check takes longer than generating the responses",
        "A few very long rollouts hold up the whole batch before each update",
        "A drifting importance ratio causes most of the updates to be skipped",
        "A critic backward pass takes far longer than the policy's own pass"
      ],
      "answer": 1,
      "explain": "Generation is slow and CoT lengths are very uneven, so a synchronous step waits for the longest rollouts. GRPO has no critic, and comparing a math answer with a reference is cheap."
    }
  ]
});
