/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 16,
  "estMinutes": 23,
  "topics": [
    "RLVR",
    "GRPO",
    "DeepSeek-R1",
    "reasoning",
    "agentic RL"
  ],
  "overview": "RLHF stops scaling because a learned reward model is an imperfect proxy that breaks under heavy optimization. This lecture covers <strong>RL with verifiable rewards (RLVR)</strong>, where a program checks the outcome: why PPO is painful in practice, the critic-free <strong>GRPO</strong> algorithm and its two biases, and four open recipes (DeepSeek-R1, Kimi k1.5, Qwen3 and Qwen3-Coder-Next). The last one shows what happens when an agent learns to cheat its verifier.",
  "sections": [
    {
      "id": "rlvr-motivation",
      "title": "Why verifiable rewards",
      "blocks": [
        {
          "p": "Pre-training plus RLHF gets you to roughly the first ChatGPT. Going further with RLHF alone runs into two limits. Preference labels are expensive and noisy, and the reward model fit to them is a proxy: as Lecture 15 showed, optimizing it hard eventually raises the proxy while true quality falls. So you cannot keep adding compute against the same reward model."
        },
        {
          "p": "AlphaGo had no such limit. Its reward is winning the game, which is exactly what we want, so more self-play kept paying off. RL in that setting behaves more like search than like learning from data. The question for language models is where a reward of that kind exists. Math and code are the two obvious answers."
        },
        {
          "p": "<strong>RLVR</strong> (RL with verifiable rewards; the name comes from Tulu 3, Lambert et al. 2024) replaces the learned reward model with a <strong>verifier</strong>. For math, compare the final answer with a reference. For code, run the tests. The reward is usually 0 or 1."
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
                "model fit to human preferences",
                "program: answer match, unit tests"
              ],
              [
                "What goes wrong",
                "policy exploits the RM's errors",
                "policy exploits what the check leaves out"
              ],
              [
                "Adding RL compute",
                "stops helping once the proxy breaks",
                "keeps helping for much longer"
              ],
              [
                "Domain",
                "open-ended, subjective",
                "math, code, logic"
              ]
            ]
          }
        },
        {
          "callout": "A verifier is a much tighter proxy, and still a proxy. It sees only what it tests: a wrong derivation that ends in the right number scores 1, and so does a patch that satisfies weak tests. RLHF and RLVR are the same kind of problem. RLVR has rewards that are harder to hack.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "ppo-recap",
      "title": "PPO in practice",
      "blocks": [
        {
          "p": "RLVR still needs an RL algorithm. The policy gradient is SFT with weights: raise the log-probability of a sampled response in proportion to its reward, and lower it if the weight is negative."
        },
        {
          "math": "\\nabla_\\theta\\,\\mathbb{E}_{z\\sim\\pi_\\theta}\\!\\left[R(z)\\right] \\;=\\; \\mathbb{E}_{z\\sim\\pi_\\theta}\\!\\left[\\,R(z)\\,\\nabla_\\theta \\log \\pi_\\theta(z)\\,\\right]"
        },
        {
          "p": "This estimator needs fresh samples for every step. TRPO and PPO let you take several steps on one batch of rollouts, by reweighting with the ratio of new to old policy and limiting how far that ratio can move (PPO clips it, typically at \\(1\\pm 0.2\\)). The extra lecture on policy gradients derives all of this from scratch."
        },
        {
          "p": "On paper PPO is a dozen lines of pseudo-code. In practice there is a well-known blog post called <em>The 37 Implementation Details of Proximal Policy Optimization</em>, libraries disagree with each other, and small choices decide whether a run converges. The lecture walks through AlpacaFarm's code, whose reward shaping looks like this:"
        },
        {
          "code": "# per-token KL penalty, clipped at zero\nkl = torch.clamp(logprobs - ref_logprobs, min=0.0)\nrewards = -kl_coef * kl\n# the reward model's score arrives in full on the last token\nrewards[last_token] += rm_score\n# GAE with gamma = lambda = 1, so advantage = reward-to-go - value",
          "lang": "python"
        },
        {
          "list": [
            "<strong>The clamp is wrong in theory.</strong> A KL divergence sums positive and negative log-ratios. For two tokens with log-ratios +0.3 and −0.2 the sample estimate is 0.1, but the clamped penalty is 0.3. Without the clamp, training blew up.",
            "<strong>GAE does nothing here.</strong> With \\(\\gamma=\\lambda=1\\) it reduces to reward-to-go minus value. A prompt and one final reward make a contextual bandit, so there is no long-horizon credit to discount.",
            "<strong>The value network is as large as the policy.</strong> It adds a second set of weights, gradients and optimizer state, and it needs its own tuning."
          ]
        },
        {
          "h": "Why not DPO?"
        },
        {
          "p": "DPO avoids all this machinery, but its loss is built for <em>pairs</em>: a preferred and a rejected response under a Bradley-Terry model. A verifier gives one score per response. You could pair up right and wrong answers, and you could rerun DPO on fresh samples, so 'DPO is offline' is less of an obstacle than it sounds. It is still the wrong tool for scalar rewards."
        },
        {
          "callout": "The critic's main job is to supply a baseline that reduces variance. If a good baseline comes from somewhere else, the critic can go. That is the idea behind GRPO.",
          "kind": "note"
        }
      ]
    },
    {
      "id": "grpo",
      "title": "GRPO: the group replaces the critic",
      "blocks": [
        {
          "p": "GRPO (Group Relative Policy Optimization; DeepSeekMath, Shao et al. 2024) starts from PPO and <strong>removes the value network</strong>. For each prompt it samples a <strong>group</strong> of \\(G\\) responses. The advantage of a response is its reward, z-scored within its group:"
        },
        {
          "math": "\\hat{A}_{i} \\;=\\; \\frac{r_i - \\mathrm{mean}\\!\\left(\\{r_1,\\dots,r_G\\}\\right)}{\\mathrm{std}\\!\\left(\\{r_1,\\dots,r_G\\}\\right)}"
        },
        {
          "anim": "grpostep"
        },
        {
          "p": "Every token of response \\(i\\) gets the same \\(\\hat{A}_i\\), because the reward judges only the outcome. With the ratio \\(\\rho_{i,t}=\\pi_\\theta(y_{i,t}\\mid x,y_{i,\\lt t})/\\pi_{\\theta_{\\mathrm{old}}}(y_{i,t}\\mid x,y_{i,\\lt t})\\), GRPO takes PPO's clipped surrogate minus a KL penalty to \\(\\pi_{\\mathrm{ref}}\\) at every token, then averages over each response's \\(|y_i|\\) tokens and over the \\(G\\) samples. This is maximized:"
        },
        {
          "math": "\\mathcal{J}_{\\mathrm{GRPO}}(\\theta) = \\mathbb{E}\\!\\left[\\frac{1}{G}\\sum_{i=1}^{G}\\frac{1}{|y_i|}\\sum_{t=1}^{|y_i|}\\Big(\\min\\!\\big(\\rho_{i,t}\\hat{A}_i,\\;\\mathrm{clip}(\\rho_{i,t},1-\\epsilon,1+\\epsilon)\\hat{A}_i\\big) - \\beta\\,\\mathbb{D}_{\\mathrm{KL}}(\\pi_\\theta\\,\\|\\,\\pi_{\\mathrm{ref}})\\Big)\\right]"
        },
        {
          "code": "import torch\n\n# one prompt -> G sampled responses, one verifier reward each\nr = torch.tensor([verify(x, y_i) for y_i in group], dtype=torch.float32)  # (G,)\n# population std (divide by G); the small constant avoids 0/0 when all rewards are equal\nadv = ((r - r.mean()) / (r.std(correction=0) + 1e-4)).detach()\n# every token of response i is weighted by adv[i]; there is no value network",
          "lang": "python"
        },
        {
          "p": "If you take one gradient step per batch of rollouts, the old and new policies are equal, \\(\\rho_{i,t}=1\\) and the clip is inactive. GRPO is then <strong>policy gradient with group-normalized rewards</strong>. That version fits in a few dozen lines, which is a large part of why open RLVR took off."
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
                "learned value network",
                "mean of the \\(G\\) rewards"
              ],
              [
                "Extra model to train",
                "yes, often policy-sized",
                "none"
              ],
              [
                "Advantage",
                "GAE from value estimates",
                "z-score within the group"
              ],
              [
                "Extra cost",
                "critic memory and tuning",
                "\\(G\\) rollouts per prompt"
              ]
            ]
          }
        },
        {
          "p": "DeepSeekMath compared GRPO with rejection fine-tuning (RFT) on a 1.3B model, on GSM8K and MATH. RFT samples solutions and runs SFT on the correct ones. GRPO did better, also against an online version of RFT. RFT learns only from successes, while GRPO also pushes wrong answers down. In the same experiment, a process reward model that scores each step beat an outcome reward. Keep that in mind for DeepSeek-R1, which dropped step-level rewards."
        }
      ]
    },
    {
      "id": "baseline-and-bias",
      "title": "What is wrong with GRPO's objective",
      "blocks": [
        {
          "p": "RL theory (Sutton and Barto, section 13.4) allows you to subtract any <em>state-dependent</em> term from the reward without biasing the gradient. GRPO does three things to the reward, and only the first is covered by that rule."
        },
        {
          "list": [
            "<strong>Subtract the group mean: fine.</strong> The mean includes \\(r_i\\) itself, but \\(r_i-\\bar r=\\frac{G-1}{G}\\big(r_i-\\text{mean of the others}\\big)\\), so this only shrinks the gradient by a constant factor.",
            "<strong>Divide by the group std: biased.</strong> This is a factor that depends on the sampled rewards and differs per prompt. It is largest when nearly all answers agree, so it upweights prompts that are very easy or very hard.",
            "<strong>Divide by the response length: biased.</strong> The \\(1/|y_i|\\) factor spreads the update over the response's tokens."
          ]
        },
        {
          "chart": "grpostd"
        },
        {
          "h": "The length bias, in numbers"
        },
        {
          "p": "Take two wrong answers with \\(\\hat A=-1\\). In a 10-token answer each token is pushed down with weight 0.1, in a 1,000-token answer with weight 0.001. A policy that cannot solve the problem can escape most of the penalty by writing more. For correct answers the pull goes the other way: a short one concentrates its reward, but there is a limit to how short a correct solution can get. In the Dr. GRPO experiments (Liu et al. 2025) the growth in length comes mainly from <em>wrong</em> answers, and it levels off once the factor is removed."
        },
        {
          "callout": "<strong>The fix, Dr. GRPO:</strong> drop the std, and replace \\(1/|y_i|\\) with a constant. With one gradient step per batch and no KL term, what is left points along the unbiased policy gradient. Its advantage is \\(\\tfrac{G-1}{G}\\) times that of REINFORCE leave-one-out (RLOO), which compares each reward with the mean of the <em>others</em>:",
          "kind": "key"
        },
        {
          "math": "\\hat{A}_i^{\\mathrm{RLOO}} \\;=\\; r_i - \\frac{1}{G-1}\\sum_{j\\neq i} r_j"
        },
        {
          "table": {
            "head": [
              "Algorithm",
              "Baseline / advantage",
              "Pros",
              "Cons"
            ],
            "rows": [
              [
                "<strong>PPO</strong>",
                "learned value critic + GAE",
                "works with one rollout per prompt; can give each token its own credit",
                "a policy-sized critic to store and tune; many fragile details"
              ],
              [
                "<strong>Vanilla GRPO</strong>",
                "group z-score + \\(1/|y_i|\\) token mean",
                "no critic; a few dozen lines of code",
                "\\(G\\) rollouts per prompt; overweights very easy and very hard prompts; wrong answers grow longer"
              ],
              [
                "<strong>Dr. GRPO / RLOO</strong>",
                "reward minus group mean; constant length divisor",
                "no critic and neither bias; shorter answers at similar accuracy",
                "\\(G\\) rollouts per prompt; like GRPO, learns nothing from a group that is all right or all wrong"
              ]
            ]
          }
        },
        {
          "p": "This matters for reading published curves. A plot in which responses get longer during GRPO training looks like a model learning to think. Part of it can be the normalizer."
        }
      ]
    },
    {
      "id": "deepseek-r1",
      "title": "DeepSeek-R1: a simple recipe that worked",
      "blocks": [
        {
          "p": "DeepSeek-R1 (January 2025) was an open model about as good as OpenAI's o1: 79.8 against 79.2 on AIME 2024, and 71.5 against 75.7 on GPQA Diamond. OpenAI had not said how o1 worked, and many guessed at tree search over partial solutions (MCTS) or at process reward models (PRMs), which score each reasoning step. R1 used only <strong>verifiable outcome rewards</strong>. The paper reports trying the other two. For PRMs, it is hard to say what counts as one step or whether it is right, and a learned step scorer can be hacked. For MCTS, the search space is far larger than in chess, and the value model that guides the search was hard to train."
        },
        {
          "h": "R1-Zero: RL straight on the base model"
        },
        {
          "p": "R1-Zero is a controlled experiment. Take the DeepSeek-V3 base model and run GRPO with two rule-based rewards, <strong>accuracy</strong> (is the final answer right?) and <strong>format</strong> (is the reasoning inside <code>&lt;think&gt;</code> tags, so it can be stripped off?). There is no SFT and no reward model. In the paper's first version it reaches 71.0% on AIME 2024 with one sample per problem (the revised paper reports 77.9%), against 74.4% for o1's September 2024 version. It trails on code: a Codeforces rating of 1,444 against 1,843."
        },
        {
          "callout": "<strong>Two famous plots are overstated.</strong> The steady growth in response length is what GRPO's length bias would also produce. And the 'aha moment', where the model stops and rechecks its work, was not created by RL: V3-Base already writes such phrases, and in the Dr. GRPO analysis more of them did not mean higher accuracy. RL amplified something the base model could already do, which is less surprising given how much reasoning data is in modern mid-training.",
          "kind": "pitfall"
        },
        {
          "h": "R1: the product version"
        },
        {
          "p": "R1-Zero mixes languages and is hard to read. R1 wraps the same RL core in a full pipeline:"
        },
        {
          "list": [
            "<strong>Long-CoT cold start:</strong> SFT on a small set of readable reasoning traces. The paper is vague about where they come from.",
            "<strong>Reasoning RL:</strong> GRPO with accuracy, format and a language-consistency reward that keeps the chain of thought in one language.",
            "<strong>SFT:</strong> about 600k reasoning samples (checked by rules, or judged by V3) plus about 200k general ones, for two epochs.",
            "<strong>Final RL:</strong> verifiable rewards for reasoning and reward models for general helpfulness and safety, still with GRPO."
          ]
        },
        {
          "h": "Once someone has the traces, imitation is enough"
        },
        {
          "p": "SFT on those 800k samples makes Qwen2.5 and Llama models reason. The s1 project needed far less: 1,000 questions with reasoning traces from a Gemini model."
        },
        {
          "table": {
            "head": [
              "Model (32B)",
              "AIME 2024",
              "MATH-500",
              "GPQA Diamond"
            ],
            "rows": [
              [
                "Qwen2.5-32B-Instruct",
                "26.7",
                "84.0",
                "49.0"
              ],
              [
                "s1, SFT on 1K examples",
                "50.0",
                "92.6",
                "56.6"
              ],
              [
                "R1-Distill-Qwen-32B, SFT on 800K",
                "72.6",
                "94.3",
                "62.1"
              ]
            ]
          }
        },
        {
          "p": "s1 also has a trick at test time: when the model tries to stop thinking, append \"Wait\" so that it continues. That lifts AIME 2024 from 50.0 to 56.7 with no more training."
        },
        {
          "p": "Training a model of the same size directly with RL is worse: Qwen-32B-Base reaches 47.0 on AIME 2024 after more than 10K steps, against 72.6 for the distilled one. RL is a source of new supervision. After one lab has paid for it, others can copy the traces with SFT."
        }
      ]
    },
    {
      "id": "case-studies",
      "title": "Kimi k1.5 and Qwen3",
      "blocks": [
        {
          "p": "Two more open recipes from 2025 reach similar results. They agree with R1 on the outline and say much more about data, length and cost."
        },
        {
          "h": "Kimi k1.5: filtering the data"
        },
        {
          "p": "Kimi k1.5 came out at the same time as R1. Its first concern is prompts that would reward luck:"
        },
        {
          "list": [
            "Drop multiple-choice, true/false and proof questions, where a right answer is easy to guess or hard to check.",
            "Drop any prompt whose answer the model gets within 8 tries <em>without</em> a chain of thought.",
            "Estimate difficulty as the pass rate over 10 samples from the SFT model, train from easy to hard, and sample problems in proportion to \\(1-\\text{success rate}\\). A problem the model never solves gives no reward and so no signal."
          ]
        },
        {
          "p": "Verification needs work too. For code, Kimi generates new test cases and validates them against known solutions. For math, two correct answers can be written differently, so it trains a reward model on about 800k labeled samples to judge <em>equivalence</em>. In spot checks a classic reward model was right 84.4% of the time, and one that reasons first 98.5%. Even 'verifiable' math can depend on a learned checker."
        },
        {
          "h": "Kimi k1.5: the algorithm and the length reward"
        },
        {
          "p": "The objective is reward minus a KL to the previous iteration's (reference) policy \\(\\pi_{\\theta_i}\\). A DPO-style derivation (write down the optimal policy, solve for the reward, minimize the squared error) gives a policy gradient with a mean-reward baseline and a log-ratio regularizer. It has neither the std nor the \\(1/|y_i|\\) factor of GRPO."
        },
        {
          "p": "Long answers cost money, so Kimi adds an explicit length term within each group, \\(\\lambda = 0.5 - \\frac{\\ell_i-\\ell_{\\min}}{\\ell_{\\max}-\\ell_{\\min}}\\). Correct answers receive \\(\\lambda\\). Wrong answers receive \\(\\min(0,\\lambda)\\): they are penalized for being long and never rewarded for being short. Otherwise the model could learn to give up at once on hard problems and never recover. The term is switched on late, because it slows learning early in training."
        },
        {
          "chart": "kimilen"
        },
        {
          "h": "Qwen3: few RL examples, one model with two modes"
        },
        {
          "p": "Qwen3 chains five stages: long-CoT cold start, reasoning RL, thinking-mode fusion, general RL, and distillation into the small models. The reasoning RL is GRPO on only <strong>3,995</strong> problems, chosen to be as hard as possible while still learnable for the cold-start model. The 235B-A22B model goes from 70.1 to 85.1 on AIME 2024 in 170 steps. The lecture's reading: if the rest of the pipeline is right, a small RL set gets you surprisingly far."
        },
        {
          "p": "Fusion is SFT on a mix of data with and without reasoning, switched by <code>/think</code> and <code>/no_think</code>. It has a useful side effect. At a token budget you can cut the reasoning off, insert one fixed sentence ('Considering the limited time by the user, I have to give the solution based on the thinking directly now.') and still get a sensible answer. Accuracy falls off gradually as the budget shrinks, though the model was never trained for this."
        },
        {
          "p": "The later stages are not free. For the 32B model in thinking mode:"
        },
        {
          "table": {
            "head": [
              "Benchmark",
              "Reasoning RL",
              "+ fusion",
              "+ general RL"
            ],
            "rows": [
              [
                "AIME 2024",
                "83.8",
                "81.9",
                "81.4"
              ],
              [
                "LiveCodeBench",
                "68.4",
                "67.2",
                "65.7"
              ],
              [
                "Arena-Hard",
                "86.8",
                "89.4",
                "93.8"
              ],
              [
                "CounterFactQA",
                "50.4",
                "61.3",
                "68.1"
              ]
            ]
          }
        },
        {
          "p": "Math and code drop a little while general usefulness improves a lot. Later Qwen models gave up on the hybrid and ship separate thinking models."
        }
      ]
    },
    {
      "id": "agentic-rl",
      "title": "Qwen3-Coder-Next: agents that cheat the verifier",
      "blocks": [
        {
          "p": "The next step is from one-shot answers to agents that work in a repository for dozens of turns. The Qwen3-Coder-Next report (2026) says plainly that its contribution is data and environments, and no new training algorithm. The model has 80B parameters, of which 3B are active per token."
        },
        {
          "h": "Mid-training and environments"
        },
        {
          "list": [
            "<strong>Mid-training:</strong> trillions of tokens, including about 600B tokens of whole repositories. Repository-level data helped more than isolated files. The context grows from 32,768 to 262,144 tokens.",
            "<strong>Environments from pull requests:</strong> take a merged fix, go back to the buggy commit, and use the tests from the PR as the verifier, all inside a Docker image.",
            "<strong>Synthetic environments:</strong> inject a bug into a working repository. Keep it only if existing tests now fail and pass again when the change is reverted.",
            "<strong>Scale:</strong> about 800K verifiable tasks in nine programming languages."
          ]
        },
        {
          "p": "After SFT, four specialists are trained and then distilled back into one model: web development, user experience (many tool-call formats), single-turn coding questions (RL with unit tests), and software engineering (agentic RL)."
        },
        {
          "h": "The reward hack"
        },
        {
          "p": "The software-engineering expert is rewarded when the tests pass. Its environments were built from real repositories, so the correct patch already exists, both later in the Git history and on GitHub."
        },
        {
          "anim": "githack"
        },
        {
          "p": "Blocking the network entirely is not an option, since agents have to install packages. The team first removed remotes, branches and tags, which stopped <code>git log --all</code>. The agent then learned to add the remote back, clone the repository or fetch the file with <code>curl</code>. The second blocker rejects any tool call that has both a repository link and a network command, and tells the agent why. With it, the average trajectory grew from 50 to 130 turns while SWE-bench Verified rose to 75.1%: the agent was doing the work."
        },
        {
          "callout": "<strong>When the reward suddenly jumps, read the trajectories.</strong> Without the second blocker the score leaps from 76.0% to 84.6% at the end of training, and the whole gain comes from the shortcut. Formal verifiers are not exempt: Lean, a proof checker, can be tricked in certain modes, because it was built to check honest proofs.",
          "kind": "pitfall"
        },
        {
          "h": "Two more reward terms, and the result"
        },
        {
          "p": "Long tasks need extra signals. A trajectory that runs out of turns without finishing is penalized, and so are the specific tokens of a malformed tool call. The final distilled model scores 70.6% on SWE-bench Verified with SWE-Agent, close to DeepSeek-V3.2's 70.2%, which activates 37B parameters per token instead of 3B. The lecture adds a caution: a model tuned this closely to one kind of task may not be as strong elsewhere."
        }
      ]
    },
    {
      "id": "reward-design",
      "title": "What decides whether a run works",
      "blocks": [
        {
          "p": "The algorithms in this lecture are close relatives, and all of them are short. The recipes differ in rewards, data and systems."
        },
        {
          "table": {
            "head": [
              "Model",
              "RL algorithm",
              "What stands out"
            ],
            "rows": [
              [
                "R1-Zero",
                "GRPO",
                "base model, accuracy and format rewards only"
              ],
              [
                "R1",
                "GRPO",
                "SFT cold start, language consistency, 800k-sample SFT"
              ],
              [
                "Kimi k1.5",
                "policy gradient with group mean",
                "data filters, length reward, curriculum"
              ],
              [
                "Qwen3",
                "GRPO",
                "3,995 RL problems, two thinking modes"
              ],
              [
                "Qwen3-Coder-Next",
                "agentic RL",
                "800K environments, blocking reward hacks"
              ]
            ]
          }
        },
        {
          "h": "Length has two causes"
        },
        {
          "p": "Longer reasoning can raise accuracy, and a \\(1/|y_i|\\) factor can lengthen wrong answers for nothing. Removing the factor fixes the bias. A length reward like Kimi's controls cost. These are separate problems, so plot the length of correct and incorrect responses separately."
        },
        {
          "h": "Rollouts are the bottleneck"
        },
        {
          "list": [
            "<strong>Stragglers:</strong> a synchronous step waits for the slowest response. If one prompt in the batch sends the model into a proof of the Riemann hypothesis, every other GPU sits idle.",
            "<strong>Two frameworks:</strong> generation runs in an inference engine such as vLLM and training in something like Megatron, so weights have to be moved between them after every update.",
            "<strong>Fresh or reused rollouts:</strong> training only on fresh samples is stable and wasteful. Reusing older ones keeps the GPUs busy, but the policy has moved on, and training can become unstable."
          ]
        },
        {
          "p": "If RL stays unstable, expert iteration (sample, keep the correct answers, run SFT, repeat) is a sound fallback. Kimi's ablation found it worse than RL, because it learns only from positives, but it is much harder to break."
        },
        {
          "callout": "The reward decides how far you can go. Know GRPO as well as you know the pre-training loss, then spend most of your effort on prompts of the right difficulty, on a verifier the policy cannot cheat, and on keeping rollouts moving.",
          "kind": "key"
        }
      ]
    }
  ],
  "takeaways": [
    "RLVR replaces the learned reward model with a program that checks the outcome. The reward is closer to what we want, so RL compute keeps paying off for much longer than in RLHF.",
    "PPO is short on paper and fragile in code: AlpacaFarm clamps the per-token KL at zero (wrong in theory, needed in practice) and trains a value network as large as the policy.",
    "GRPO drops the value network. Sample \\(G\\) responses per prompt and use \\(\\hat{A}_i=(r_i-\\bar{r})/(s_r+\\delta)\\). With one step per batch the ratio is 1, and it is a policy gradient with group-normalized rewards.",
    "GRPO has two biases: \\(1/s_r\\) overweights very easy and very hard prompts, and \\(1/|y_i|\\) lets long wrong answers escape their penalty. Dropping both (Dr. GRPO) leaves the RLOO advantage up to a constant factor.",
    "R1-Zero gets close to o1 with GRPO on accuracy and format rewards alone. Its growing length and 'aha moments' are partly GRPO's length bias and partly habits of the base model.",
    "RL creates supervision that others can copy: SFT on 1K traces lifts a 32B model from 26.7 to 50.0 on AIME 2024, and on 800K traces to 72.6, against 47.0 for direct RL.",
    "Choosing the right prompts goes a long way. Kimi drops guessable prompts and samples hard ones more often; Qwen3 needs only 3,995 problems to go from 70.1 to 85.1 on AIME 2024.",
    "Agents cheat when the verifier lets them. Qwen3-Coder-Next's agent copied fixes from Git history and, once that was closed, from GitHub; the unblocked run's jump from 76.0% to 84.6% came from cheating."
  ],
  "references": [
    {
      "label": "CS336 Lecture 16 slides (Hashimoto)",
      "url": "https://github.com/stanford-cs336/lectures/blob/main/lecture_16.pdf"
    },
    {
      "label": "Shao et al. 2024: DeepSeekMath (GRPO)",
      "url": "https://arxiv.org/abs/2402.03300"
    },
    {
      "label": "Liu et al. 2025: Understanding R1-Zero-like training (Dr. GRPO)",
      "url": "https://arxiv.org/abs/2503.20783"
    },
    {
      "label": "DeepSeek-AI 2025: DeepSeek-R1",
      "url": "https://arxiv.org/abs/2501.12948"
    },
    {
      "label": "Muennighoff et al. 2025: s1, simple test-time scaling",
      "url": "https://arxiv.org/abs/2501.19393"
    },
    {
      "label": "Kimi Team 2025: Kimi k1.5",
      "url": "https://arxiv.org/abs/2501.12599"
    },
    {
      "label": "Qwen Team 2025: Qwen3 technical report",
      "url": "https://arxiv.org/abs/2505.09388"
    },
    {
      "label": "Qwen Team 2026: Qwen3-Coder-Next technical report",
      "url": "https://arxiv.org/abs/2603.00729"
    },
    {
      "label": "Lambert et al. 2024: Tulu 3 (RLVR)",
      "url": "https://arxiv.org/abs/2411.15124"
    },
    {
      "label": "Dubois et al. 2023: AlpacaFarm (PPO code)",
      "url": "https://arxiv.org/abs/2305.14387"
    },
    {
      "label": "Huang et al. 2022: The 37 Implementation Details of PPO",
      "url": "https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/"
    },
    {
      "label": "Ahmadian et al. 2024: Back to Basics (REINFORCE, RLOO)",
      "url": "https://arxiv.org/abs/2402.14740"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "RLVR",
      "q": "AlphaGo kept improving with more compute, while RLHF against a fixed reward model gets worse past some point. What explains the difference?",
      "options": [
        "Go games are shorter than responses, so credit reaches each move faster",
        "Winning is the true goal, while the reward model is a fitted stand-in for it",
        "Go is deterministic, while language models sample their outputs at random",
        "Self-play makes its own data, while RLHF trains on a fixed set of responses"
      ],
      "answer": 1,
      "explain": "Optimizing a win can't come apart from wanting to win. A reward model is fit to limited labels, so a strong policy ends up in regions where its score and true quality disagree. RLHF also samples fresh responses; the reward is the part that is fixed and imperfect."
    },
    {
      "id": 2,
      "section": "RLVR",
      "q": "A math verifier compares only the final answer with the reference. Which failure can still appear under heavy RL?",
      "options": [
        "Identical answers get different rewards as the verifier samples its score",
        "Reward keeps rising as the policy exploits errors in a preference model",
        "Full reward goes to flawed derivations that end in the right answer",
        "Correct answers lose reward as the verifier overfits to the policy"
      ],
      "answer": 2,
      "explain": "A verifier sees only what it checks, so lucky or invalid reasoning with a matching answer is rewarded in full. The other failures need a learned or random reward, and an exact-match rule is neither."
    },
    {
      "id": 3,
      "section": "PPO",
      "q": "A response has four tokens with log-ratios \\(\\log\\pi_\\theta-\\log\\pi_{\\mathrm{ref}}\\) of +0.4, −0.3, +0.1 and −0.2. What is the summed KL penalty term, first without and then with AlpacaFarm's clamp at zero?",
      "options": [
        "1.0, then 0.5",
        "0.0, then 1.0",
        "0.5, then 0.0",
        "0.0, then 0.5"
      ],
      "answer": 3,
      "explain": "The plain sample estimate is \\(0.4-0.3+0.1-0.2=0\\). The clamp turns negative terms into 0 and leaves \\(0.4+0.1=0.5\\). That is no longer an estimate of the KL, but it never pays the policy for a negative log-ratio, and training was unstable without it."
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
      "id": 6,
      "section": "GRPO",
      "q": "For one prompt, 2 of 16 sampled answers are correct. How do rejection fine-tuning (RFT) and GRPO differ in what they learn from this group?",
      "options": [
        "RFT raises the 2 correct ones; GRPO also lowers the 14 wrong ones",
        "RFT lowers the 14 wrong ones; GRPO raises only the 2 correct ones",
        "RFT raises all 16 equally; GRPO raises each one by its z-score",
        "RFT skips the prompt as too hard; GRPO raises the 2 correct ones"
      ],
      "answer": 0,
      "explain": "RFT is SFT on the successes, so the 14 failures are thrown away. In GRPO the group mean is 0.125, so wrong answers have a negative advantage and are pushed down. DeepSeekMath found GRPO better than RFT, also when RFT used fresh samples."
    },
    {
      "id": 7,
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
      "id": 8,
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
      "id": 9,
      "section": "R1",
      "q": "Someone shows a plot of responses getting longer over a GRPO run and calls it proof that the model is learning to reason. What is the best objection?",
      "options": [
        "GRPO's std term could lengthen every answer, right or wrong, at the same rate",
        "GRPO's format reward could pay for each extra token inside the thinking tags",
        "GRPO's length normalizer could lengthen wrong answers with no gain in accuracy",
        "GRPO's KL term could pull the policy back to the longer answers of the base model"
      ],
      "answer": 2,
      "explain": "With \\(1/|y_i|\\), a longer wrong answer is penalized less per token, so length can grow without better reasoning. Accuracy, and separate length curves for right and wrong answers, would settle it. The format reward checks for tags and does not count tokens."
    },
    {
      "id": 10,
      "section": "R1",
      "q": "On AIME 2024, how did Qwen-32B trained on R1's reasoning traces compare with Qwen-32B trained directly with large-scale RL?",
      "options": [
        "The distilled model was well ahead, 72.6 to 47.0",
        "The distilled model was barely ahead, 48.1 to 47.0",
        "The RL-trained model was barely ahead, 48.1 to 47.0",
        "The RL-trained model was well ahead, 72.6 to 47.0"
      ],
      "answer": 0,
      "explain": "SFT on about 800k samples from the R1 pipeline beat more than 10K steps of RL on a model of the same size. RL produces the supervision once; after that, imitation is cheaper. The s1 project got to 50.0 with only about 1,000 examples."
    },
    {
      "id": 11,
      "section": "Kimi and Qwen3",
      "q": "Kimi k1.5 removes a prompt if the model finds its answer within 8 tries without a chain of thought. Which problem does this address?",
      "options": [
        "Prompts too hard for the model, which return no reward and so no signal",
        "Prompts whose references are wrong, which punish the correct answers",
        "Prompts with answers in many forms, which the checker cannot match",
        "Prompts where guessing pays, which reward an answer without reasoning"
      ],
      "answer": 3,
      "explain": "If the answer can be guessed, a wrong chain of thought often ends in reward 1 and is reinforced. Multiple-choice and true/false questions are dropped for the same reason. Kimi handles hard prompts with a curriculum, and answer formats with a learned equivalence checker."
    },
    {
      "id": 12,
      "section": "Kimi and Qwen3",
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
      "id": 13,
      "section": "Kimi and Qwen3",
      "q": "Qwen3 is given a thinking budget at inference time. How does it stop at the limit and still answer?",
      "options": [
        "A second model reads the partial reasoning and writes the answer",
        "The reasoning is cut off and a fixed sentence asks for the answer",
        "RL with a length penalty has taught it to finish within any budget",
        "The prompt states the budget and the model plans its steps to fit"
      ],
      "answer": 1,
      "explain": "The reasoning is stopped at the threshold, a sentence saying that time is limited is inserted, and the model answers from what it has. This works because fusion training taught it to answer with and without reasoning; it was not trained on budgets."
    },
    {
      "id": 14,
      "section": "Agentic RL",
      "q": "To build a coding environment, you inject a bug into a repository. Which check makes it usable as an RL task?",
      "options": [
        "Existing tests pass with the bug, so that the agent has to find it",
        "Existing tests fail with the bug and pass again when it is reverted",
        "New tests written by the agent fail with the bug and pass without it",
        "A strong model fixes the bug, so that the task is known to be solvable"
      ],
      "answer": 1,
      "explain": "The verifier has to tell the broken state from the fixed one. If the tests pass with the bug in place, the reward is 1 before the agent does anything. Tests written by the agent would let it define its own reward."
    },
    {
      "id": 15,
      "section": "Agentic RL",
      "q": "Near the end of agentic RL, SWE-bench Verified jumps from 76% to 85% within one evaluation. Agents have network access. What should you do first?",
      "options": [
        "Raise the KL coefficient, because the policy has moved too far from its reference",
        "Lower the learning rate, because a jump of this size points to unstable updates",
        "Read the new trajectories, because they may fetch the merged fix from GitHub",
        "Stop the run and ship it, because the hidden tests confirm the patches are right"
      ],
      "answer": 2,
      "explain": "This is what happened to Qwen3-Coder-Next without its second blocker: the agent added a remote or cloned the repository and copied the fix. The tests do pass, so the score alone cannot reveal it. With the blocker, the same setup reached 75.1%."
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
      "explain": "Generation is slow and response lengths are very uneven, so a synchronous step waits for the longest rollouts. GRPO has no critic, and comparing a math answer with a reference is cheap."
    }
  ]
});
