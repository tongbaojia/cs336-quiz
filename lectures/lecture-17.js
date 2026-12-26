/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 17,
  "estMinutes": 21,
  "topics": [
    "policy gradient",
    "PPO",
    "GRPO",
    "DPO",
    "RLHF"
  ],
  "overview": "Alignment as optimization: once a response can be scored, policy gradients steer the LM toward higher expected reward. Lecture 17 builds the stack from scratch in PyTorch — <strong>REINFORCE</strong> (score-function gradient), variance-reducing <strong>baselines/advantages</strong>, the <strong>PPO</strong> clipped surrogate, critic-free <strong>GRPO</strong> + Schulman's \\(k_3\\) KL estimator — and synthesizes <strong>DPO</strong>, which collapses KL-regularized RLHF into a single supervised pairwise loss.",
  "sections": [
    {
      "id": "rl-setup",
      "title": "RL for language models: the setup",
      "blocks": [
        {
          "p": "Frame post-training as a tiny MDP over tokens. The <strong>state</strong> \\(s\\) is the prompt plus the response generated so far; an <strong>action</strong> \\(a\\) is the next token; the <strong>transition</strong> is deterministic, \\(s' = s + a\\); and the <strong>policy</strong> \\(\\pi_\\theta(a \\mid s)\\) is just a (fine-tuned) language model. For notation we let \\(a\\) denote the entire response and \\(R(s, a)\\) the terminal reward."
        },
        {
          "list": [
            "<strong>Outcome reward</strong>: scores the whole response, not per token — e.g. whether the final answer is correct.",
            "<strong>Verifiable reward</strong>: deterministic to compute (unit tests, exact match), so there is no learned reward model to over-optimize. The checker itself can still be exploited (weak tests, leaked answers).",
            "Discounting and bootstrapping are less applicable here: one terminal reward, deterministic dynamics.",
            "States are just token strings (unlike robotics), so you can return to any state and branch from it. That makes planning and test-time search possible, at the cost of extra inference."
          ]
        },
        {
          "math": "J(\\theta) = \\mathbb{E}_{\\,s \\sim p(\\cdot),\\; a \\sim \\pi_\\theta(\\cdot \\mid s)}\\big[\\, R(s, a) \\,\\big]"
        },
        {
          "callout": "<strong>Objective:</strong> maximize expected reward \\(J(\\theta) = \\mathbb{E}[R]\\), the expectation taken over prompts \\(s\\) and sampled response tokens \\(a \\sim \\pi_\\theta\\). Everything below is a way to estimate \\(\\nabla_\\theta J\\) with low enough variance to actually learn.",
          "kind": "key"
        },
        {
          "callout": "The whole pitch of RL over SFT: <em>if you can measure it, you can optimize it.</em> SFT can only imitate demonstrations; RL on a verifiable reward is not tied to them. DeepSeek-R1-Zero produced long chain-of-thought reasoning from rule-based accuracy and format rewards, with no reasoning demonstrations.",
          "kind": "insight"
        },
        {
          "quote": "If you can measure it, you can optimize it.",
          "cite": "Percy Liang, CS336 Lecture 17"
        }
      ]
    },
    {
      "id": "policy-gradient",
      "title": "Policy gradient / REINFORCE",
      "blocks": [
        {
          "p": "We want \\(\\nabla_\\theta J\\), but \\(a\\) is sampled <em>from</em> \\(\\pi_\\theta\\), so the parameter appears in the sampling distribution. The <strong>log-derivative (REINFORCE) trick</strong> moves the gradient inside the expectation using \\(\\nabla_\\theta \\pi = \\pi\\, \\nabla_\\theta \\log \\pi\\):"
        },
        {
          "math": "\\begin{aligned} \\nabla_\\theta J &= \\int p(s)\\, \\nabla_\\theta \\pi_\\theta(a \\mid s)\\, R(s,a) \\\\ &= \\int p(s)\\, \\pi_\\theta(a \\mid s)\\, \\nabla_\\theta \\log \\pi_\\theta(a \\mid s)\\, R(s,a) \\\\ &= \\mathbb{E}\\big[\\, \\nabla_\\theta \\log \\pi_\\theta(a \\mid s)\\, R(s,a) \\,\\big] \\end{aligned}"
        },
        {
          "p": "This is <strong>REINFORCE</strong>: sample a prompt \\(s\\), sample a response \\(a \\sim \\pi_\\theta\\), and ascend \\(\\nabla_\\theta \\log \\pi_\\theta(a \\mid s)\\, R(s,a)\\). It has the same form as the SFT cross-entropy gradient, except that the responses come from the model and each one is <em>weighted</em> by its reward."
        },
        {
          "callout": "With a binary verifiable reward \\(R \\in \\{0, 1\\}\\), REINFORCE updates only on correct responses: it is SFT on the model's own successes (à la STaR / rejection sampling), except the dataset is <strong>on-policy</strong> — it shifts every time \\(\\pi_\\theta\\) moves.",
          "kind": "connection"
        },
        {
          "code": "def sort_inclusion_ordering_reward(prompt, response):\n    # 1 point per prompt token that appears in the response\n    inclusion = sum(1 for x in prompt if x in response)\n    # 1 point per adjacent pair in the response that is in order\n    ordering = sum(1 for x, y in zip(response, response[1:]) if x <= y)\n    return inclusion + ordering",
          "lang": "python"
        },
        {
          "callout": "<strong>High variance.</strong> Verifiable rewards are sparse — early in training almost every sample gets \\(R = 0\\), so the gradient is mostly zeros punctuated by rare spikes. (Learned RLHF reward models are smoother, but hackable.) Taming this variance is the rest of the lecture.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "variance-reduction",
      "title": "Baselines, advantage, and variance reduction",
      "blocks": [
        {
          "p": "Subtract a <strong>baseline</strong> \\(b(s)\\) that depends on the state but not the action. The estimator stays unbiased, but its variance can drop dramatically:"
        },
        {
          "math": "\\nabla_\\theta J = \\mathbb{E}\\big[\\, \\nabla_\\theta \\log \\pi_\\theta(a \\mid s)\\,\\big(R(s,a) - b(s)\\big) \\,\\big]"
        },
        {
          "callout": "Unbiased because \\(\\mathbb{E}_a[\\nabla_\\theta \\log \\pi_\\theta] = \\sum_a \\nabla_\\theta \\pi_\\theta = \\nabla_\\theta \\sum_a \\pi_\\theta = \\nabla_\\theta 1 = 0\\). Since \\(b(s)\\) is constant in \\(a\\), the extra term \\(\\mathbb{E}[\\nabla_\\theta \\log \\pi_\\theta\\, b(s)] = 0\\) : the baseline leaves the gradient's mean unchanged and affects only its variance. (A badly chosen baseline can also raise the variance.)",
          "kind": "key"
        },
        {
          "p": "Why it matters — two states, uniform sampling: \\(s_1\\) with rewards \\(\\{11, 9\\}\\) and \\(s_2\\) with \\(\\{0, 2\\}\\). Raw rewards reinforce \\(s_1 \\to a_2\\) (reward 9) far more than \\(s_2 \\to a_2\\) (reward 2), even though \\(a_2\\) is the <em>worse</em> action in \\(s_1\\) and the <em>better</em> action in \\(s_2\\). Centering with \\(b(s_1)=10,\\ b(s_2)=1\\) cuts the sample std of the update weights from \\(\\approx 5.32\\) to \\(\\approx 1.15\\) (note: <code>lecture_17.py</code> prints &ldquo;variance&rdquo; for these numbers, though it computes <code>torch.std</code>; actual sample variance drops from \\(28.33\\) to \\(1.33\\))."
        },
        {
          "chart": "baselines"
        },
        {
          "math": "b^*(s) = \\frac{\\mathbb{E}\\big[\\, \\lVert \\nabla_\\theta \\log \\pi_\\theta \\rVert^2\\, R \\mid s \\,\\big]}{\\mathbb{E}\\big[\\, \\lVert \\nabla_\\theta \\log \\pi_\\theta \\rVert^2 \\mid s \\,\\big]} , \\qquad \\text{heuristic: } b(s) = \\mathbb{E}[R \\mid s] = V(s)"
        },
        {
          "math": "A(s,a) = Q(s,a) - V(s), \\qquad Q(s,a) = \\mathbb{E}[R \\mid s, a], \\qquad V(s) = \\mathbb{E}[R \\mid s]"
        },
        {
          "p": "The exact optimal baseline is awkward to compute (and equals \\(V(s)\\) only when \\(\\lVert\\nabla_\\theta\\log\\pi_\\theta\\rVert^2\\) is uncorrelated with \\(R\\) given \\(s\\); note <code>lecture_17.py:102</code> omits the <code>log</code> inside \\(\\nabla\\log\\pi\\)), so in practice we use the heuristic \\(b(s)=V(s)=\\mathbb{E}[R\\mid s]\\). With that choice the baselined reward <em>is</em> the advantage \\(A(s,a)\\) (here \\(Q = R\\), since \\(a\\) is the whole response with an outcome reward). In general we ascend \\(\\nabla_\\theta \\log \\pi_\\theta(a \\mid s)\\,\\delta\\) for some advantage-like \\(\\delta\\)."
        },
        {
          "callout": "Every method below is just a different \\(\\delta\\): raw reward, centered reward (subtract group mean), normalized reward (divide by group std), GAE, max-reward. Lower-variance \\(\\delta\\) ⇒ faster, more stable learning. The choice of \\(\\delta\\) is the main design choice. Not every option is unbiased: dividing by the group std or keeping only the max reward changes what is being optimized.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "ppo",
      "title": "PPO: clipped surrogate + KL control",
      "blocks": [
        {
          "p": "REINFORCE is on-policy: each batch of rollouts is good for one gradient step, which is wasteful when generation is the expensive part. <strong>PPO</strong> reuses a batch for several steps via an importance ratio against the snapshot \\(\\pi_{\\theta_{\\mathrm{old}}}\\) that produced the samples:"
        },
        {
          "math": "r_t(\\theta) = \\frac{\\pi_\\theta(a_t \\mid s_t)}{\\pi_{\\theta_{\\mathrm{old}}}(a_t \\mid s_t)}"
        },
        {
          "p": "Nothing in that ratio objective stops the policy from moving far from the samples it is reusing, where the estimate is unreliable. PPO's <strong>clipped surrogate</strong> removes the incentive to do so:"
        },
        {
          "math": "L^{\\mathrm{CLIP}}(\\theta) = \\mathbb{E}_t\\Big[\\, \\min\\big(\\, r_t(\\theta)\\,\\hat{A}_t,\\;\\; \\mathrm{clip}\\big(r_t(\\theta),\\, 1-\\epsilon,\\, 1+\\epsilon\\big)\\,\\hat{A}_t \\,\\big) \\,\\Big]"
        },
        {
          "p": "The \\(\\min\\) makes the clip one-sided. When \\(\\hat{A}_t>0\\) there is no further gain from pushing \\(r\\) above \\(1+\\epsilon\\); when \\(\\hat{A}_t<0\\) there is none from pushing it below \\(1-\\epsilon\\). If \\(r\\) has moved the <em>wrong</em> way, the full unclipped penalty applies. The result is a pessimistic lower bound on the unclipped surrogate. It removes the incentive to move further, but it does not strictly bound the ratio. The toy uses \\(\\epsilon = 0.01\\); production PPO uses \\(\\epsilon \\approx 0.1\\)–\\(0.3\\)."
        },
        {
          "chart": "ppoclip"
        },
        {
          "code": "def compute_loss(log_probs, old_log_probs, advantages, epsilon=0.2):\n    # PPO clipped surrogate; ratios r = pi / pi_old (per token)\n    ratios    = torch.exp(log_probs - old_log_probs)\n    unclipped = ratios * advantages\n    clipped   = torch.clamp(ratios, 1 - epsilon, 1 + epsilon) * advantages\n    return -torch.minimum(unclipped, clipped).mean()",
          "lang": "python"
        },
        {
          "callout": "<strong>Freeze \\(\\pi_{\\theta_{\\mathrm{old}}}\\).</strong> The ratio's denominator must be a constant. If gradients flow through it, at \\(r = 1\\) the numerator and denominator gradients cancel exactly and nothing is learned — wrap the old/reference forward pass in <code>torch.no_grad()</code>.",
          "kind": "pitfall"
        },
        {
          "code": "w = torch.tensor(2.0, requires_grad=True)\np = torch.sigmoid(w)\nwith torch.no_grad():            # treat pi_old as a CONSTANT\n    p_old = torch.sigmoid(w)\nratio = p / p_old\nratio.backward()                 # without no_grad, grad wrongly cancels to 0",
          "lang": "python"
        }
      ]
    },
    {
      "id": "grpo",
      "title": "GRPO: group-relative advantage",
      "blocks": [
        {
          "p": "To form the advantage, PPO trains a <strong>critic</strong> (value network \\(V(s)\\)) — a second large model that is finicky to fit. <strong>GRPO</strong> exploits structure unique to LMs: you can restart from the same prompt as often as you like, so sample a <em>group</em> of \\(G\\) responses and use their mean reward as the baseline, with no critic. (The mean includes the response's own reward, which only scales the expected gradient by \\((G-1)/G\\).)"
        },
        {
          "math": "\\hat{A}_i = \\frac{r_i - \\operatorname{mean}(r_1, \\dots, r_G)}{\\operatorname{std}(r_1, \\dots, r_G)}, \\qquad i = 1, \\dots, G"
        },
        {
          "code": "def compute_deltas(rewards, mode):          # rewards: [batch, trial]\n    if mode == \"centered_rewards\":          # subtract the group baseline\n        return rewards - rewards.mean(dim=-1, keepdim=True)\n    if mode == \"normalized_rewards\":        # GRPO advantage\n        mean = rewards.mean(dim=-1, keepdim=True)\n        std  = rewards.std(dim=-1, keepdim=True)\n        return (rewards - mean) / (std + 1e-5)",
          "lang": "python"
        },
        {
          "p": "This maps onto the lecture's sorting experiments: raw rewards have still not learned to sort well by the end of the run; <strong>centered</strong> rewards (subtract the group mean) give below-average samples a negative push and produce zero update when all \\(G\\) responses tie; dividing by the group std changes little. The lecture puts this down to all responses having the same length, but equal lengths only neutralize GRPO's \\(1/|y|\\) factor. The std is a separate effect: it changes how much each prompt counts."
        },
        {
          "callout": "<strong>Dr. GRPO:</strong> GRPO has two biases. Dividing by the group std up-weights prompts with low reward variance, both the very easy and the very hard (difficulty bias). The per-response \\(1/|y_i|\\) factor spreads a wrong answer's penalty over its tokens, which favors <em>longer wrong</em> answers and <em>shorter right</em> ones (length bias). Dr. GRPO drops both (arXiv 2503.20783).",
          "kind": "pitfall"
        },
        {
          "p": "GRPO also adds an <em>explicit</em> KL term \\(\\beta\\, \\mathbb{D}_{\\mathrm{KL}}[\\pi_\\theta \\Vert \\pi_{\\mathrm{ref}}]\\) to the loss (vs InstructGPT-PPO, which shapes the per-token reward). Letting \\(r = \\pi_{\\mathrm{ref}}/\\pi_\\theta\\) for samples from \\(\\pi_\\theta\\), Schulman's three estimators trade off bias, variance, and sign: naive \\(k_1 = -\\log r = \\log(\\pi_\\theta/\\pi_{\\mathrm{ref}})\\) is unbiased but high-variance and can be negative per sample; \\(k_2 = \\tfrac{1}{2}(\\log r)^2\\) is non-negative and low-variance but biased; <strong>\\(k_3 = (r - 1) - \\log r\\)</strong> is unbiased (\\(\\mathbb{E}_{\\pi_\\theta}[r-1]=0\\)), non-negative (\\(r - 1 - \\log r \\ge 0\\) for all \\(r>0\\)), and low-variance. Evaluating \\(k_3\\) per token and summing over positions (by the KL chain rule) avoids exponential variance in sequence length:"
        },
        {
          "math": "\\mathbb{D}_{\\mathrm{KL}}\\!\\big[\\pi_\\theta \\,\\Vert\\, \\pi_{\\mathrm{ref}}\\big] \\;\\approx\\; \\frac{\\pi_{\\mathrm{ref}}}{\\pi_\\theta} - \\log\\frac{\\pi_{\\mathrm{ref}}}{\\pi_\\theta} - 1 \\;\\ge\\; 0"
        },
        {
          "chart": "klest"
        },
        {
          "code": "def compute_kl_penalty(log_probs, ref_log_probs):\n    # per-token k3 estimator of KL(pi || ref), summed over response positions:\n    # unbiased, low-variance, always >= 0 (log_probs shape: [batch, trial, pos])\n    diff = ref_log_probs - log_probs\n    return (torch.exp(diff) - diff - 1).sum(dim=-1).mean()",
          "lang": "python"
        },
        {
          "callout": "Two separate savings: GRPO drops the <em>critic</em>, and a rule-based verifier drops the <em>reward model</em>. With both, only policy + reference stay in memory instead of policy + reference + reward + value. DeepSeek-R1-Zero trained this way; DeepSeekMath, which introduced GRPO, still used a learned reward model.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "dpo",
      "title": "DPO: RLHF without the RL",
      "blocks": [
        {
          "p": "Classic RLHF is a four-model, multi-stage pipeline: fit a reward model on preference pairs, then run PPO (policy + reference + reward + critic) with an online sampling loop. <strong>DPO</strong> asks whether the RL is necessary at all — and starts from the <em>same</em> KL-regularized objective PPO optimizes:"
        },
        {
          "math": "\\max_{\\pi_\\theta}\\; \\mathbb{E}_{x \\sim \\mathcal{D}}\\!\\left[\\,\\mathbb{E}_{y \\sim \\pi_\\theta(\\cdot \\mid x)}\\big[r(x, y)\\big] \\;-\\; \\beta\\, \\mathbb{D}_{\\mathrm{KL}}\\!\\big(\\pi_\\theta(\\cdot \\mid x) \\,\\Vert\\, \\pi_{\\mathrm{ref}}(\\cdot \\mid x)\\big)\\right]"
        },
        {
          "p": "This objective is not a black box — if you optimize over all distributions (not just those the network can represent), it has a closed-form optimum: \\(\\pi_{\\mathrm{ref}}\\) reweighted by the exponentiated reward:"
        },
        {
          "math": "\\pi^*(y \\mid x) = \\frac{1}{Z(x)}\\, \\pi_{\\mathrm{ref}}(y \\mid x)\\, \\exp\\!\\Big(\\tfrac{1}{\\beta}\\, r(x, y)\\Big), \\qquad Z(x) = \\sum_y \\pi_{\\mathrm{ref}}(y \\mid x)\\, \\exp\\!\\Big(\\tfrac{1}{\\beta}\\, r(x, y)\\Big)"
        },
        {
          "p": "The trick: <em>invert</em> this to write the reward as a function of its own optimal policy — an <strong>implicit reward</strong>. The intractable partition function \\(Z(x)\\) survives only as an additive, prompt-only term:"
        },
        {
          "math": "r(x, y) = \\beta\\, \\log\\frac{\\pi^*(y \\mid x)}{\\pi_{\\mathrm{ref}}(y \\mid x)} \\;+\\; \\beta\\, \\log Z(x)"
        },
        {
          "p": "Now plug into the <strong>Bradley–Terry</strong> preference model \\(p(y_w \\succ y_l \\mid x) = \\sigma\\big(r(x,y_w) - r(x,y_l)\\big)\\). Because \\(Z(x)\\) depends only on \\(x\\), it cancels in the difference — no explicit reward model is needed, leaving a maximum-likelihood loss in \\(\\pi_\\theta\\) alone (with \\(\\pi_{\\mathrm{ref}}\\) frozen):"
        },
        {
          "math": "\\mathcal{L}_{\\mathrm{DPO}} = -\\,\\mathbb{E}_{(x, y_w, y_l) \\sim \\mathcal{D}}\\bigg[\\, \\log \\sigma\\!\\Big(\\, \\beta \\log\\frac{\\pi_\\theta(y_w \\mid x)}{\\pi_{\\mathrm{ref}}(y_w \\mid x)} \\;-\\; \\beta \\log\\frac{\\pi_\\theta(y_l \\mid x)}{\\pi_{\\mathrm{ref}}(y_l \\mid x)} \\,\\Big) \\,\\bigg]"
        },
        {
          "code": "def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=0.1):\n    # pi_*, ref_* are summed log-probs over COMPLETION tokens only (prompt masked;\n    # ref_* computed under frozen pi_ref with torch.no_grad())\n    pi_logratio  = pi_w  - pi_l\n    ref_logratio = ref_w - ref_l\n    margin = beta * (pi_logratio - ref_logratio)   # implicit-reward margin\n    return -F.logsigmoid(margin).mean()",
          "lang": "python"
        },
        {
          "callout": "DPO is a classifier on preference pairs. Its gradient scales by \\(\\sigma(\\hat r_l - \\hat r_w)\\) — large exactly when the implicit reward currently ranks the loser above the winner — so hard, mis-ranked pairs dominate, unlike plain SFT-on-winners. No reward model, no sampling, no RL loop: just 4 sequence forward passes per pair (\\(y_w\\) and \\(y_l\\) under both policy and frozen reference), typically run as 2 concatenated/batched forward passes.",
          "kind": "insight"
        },
        {
          "callout": "<strong>Over-optimization.</strong> The implicit-reward margin is unbounded, so DPO can keep widening it by driving \\(P(y_l)\\) down faster than it lifts \\(P(y_w)\\) — sometimes lowering the winner's absolute likelihood. With \\(\\beta\\) too small it drifts far from \\(\\pi_{\\mathrm{ref}}\\) and degrades; variants (IPO, cDPO, anchored/SLiC) bound the margin.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "tradeoffs",
      "title": "Tradeoffs: DPO vs PPO/GRPO",
      "blocks": [
        {
          "p": "So when do you reach for DPO vs PPO/GRPO? The split is mostly <strong>off-policy vs on-policy</strong> and how much infrastructure you can afford."
        },
        {
          "table": {
            "head": [
              "Axis",
              "DPO",
              "PPO / GRPO"
            ],
            "rows": [
              [
                "Reward signal",
                "implicit (no model trained)",
                "explicit: learned RM or rule-based verifier"
              ],
              [
                "Data",
                "fixed off-policy preference pairs",
                "fresh on-policy rollouts each step"
              ],
              [
                "Models in memory",
                "policy + frozen reference",
                "policy + reference (+ RM unless rewards are rule-based; + critic for PPO)"
              ],
              [
                "Compute / step",
                "4 sequence passes (or 2 batched: policy + ref), no generation",
                "generate \\(G\\) samples + score + update"
              ],
              [
                "Stability knobs",
                "β (and variant choice)",
                "clip ε, KL coeff, critic/GAE tuning"
              ],
              [
                "Typical failure",
                "over-optimization, off-policy drift",
                "reward hacking, critic/value error"
              ]
            ]
          }
        },
        {
          "callout": "On-policy is the crux. PPO/GRPO sample <em>fresh</em> rollouts each step, so the reward is always measured on what the current policy produces. DPO trains on a <strong>fixed</strong> preference set; as \\(\\pi_\\theta\\) moves away from the data distribution, the gradient is increasingly off-policy and stale — 'off-policy drift'. Iterative/online DPO (regenerate pairs, relabel, repeat) narrows the gap.",
          "kind": "insight"
        },
        {
          "p": "Empirically it is contested: Xu et al. (2024) found that well-tuned PPO beats DPO on dialogue (HH-RLHF) and on competition code generation (APPS, CodeContest). Llama 3's post-training used rejection sampling + DPO, reporting that DPO needed less compute than PPO at scale and did better on instruction following. Reasoning models (DeepSeek-R1, Qwen3) use GRPO. Which one wins depends on whether the task is verifiable and on the compute budget."
        },
        {
          "callout": "<strong>Goodhart for both.</strong> Reward over-optimization (Gao et al. 2023): pushing any proxy reward too far diverges from true quality. In PPO the proxy is the learned RM (reward hacking); in DPO it is the implicit reward (margin blow-up). KL control, early stopping, and a larger \\(\\beta\\) are the standard guards.",
          "kind": "pitfall"
        },
        {
          "callout": "<strong>Curriculum &amp; Spring 2026 note:</strong> In Spring 2025, official <code>lecture_17.py</code> focuses on policy gradients, baselines, and GRPO (while DPO was covered in Lectures 15–16 and is synthesized here for comparison). In <strong>Spring 2026</strong>, Lecture 17 shifted entirely to <strong>Multimodal Models</strong> (CLIP, SigLIP, LLaVA/AnyRes, Qwen2/3-VL MRoPE, and Chameleon discrete image tokens).",
          "kind": "note",
          "title": "Spring 2026 update"
        }
      ]
    }
  ],
  "takeaways": [
    "REINFORCE uses the score-function identity \\(\\nabla_\\theta J = \\mathbb{E}[\\nabla_\\theta\\log\\pi_\\theta\\cdot R]\\): reward-weighted on-policy SFT, unbiased but high-variance under sparse verifiable rewards.",
    "Any state-only baseline \\(b(s)\\) keeps \\(\\nabla_\\theta J\\) unbiased (\\(\\mathbb{E}_a[\\nabla\\log\\pi]=0\\)); the heuristic \\(b(s)=V(s)\\) turns weights into advantages \\(A=Q-V\\) (whereas variance-optimal \\(b^*\\) weights \\(R\\) by \\(\\lVert\\nabla\\log\\pi\\rVert^2\\)).",
    "PPO reuses rollouts via \\(r_t = \\pi_\\theta/\\pi_{\\theta_{\\mathrm{old}}}\\) and one-sided clipping to \\([1-\\epsilon,1+\\epsilon]\\): favorable drift stops getting gradient, unfavorable drift keeps full penalty; always detach \\(\\pi_{\\theta_{\\mathrm{old}}}\\).",
    "GRPO drops the critic via a \\(G\\)-sample group baseline: centering alone equals \\(\\tfrac{G-1}{G}\\) times unbiased RLOO, while dividing by \\(\\mathrm{std}\\) (difficulty bias) and \\(1/|y_i|\\) (length bias) are dropped in Dr. GRPO.",
    "Schulman's \\(k_3 = r - \\log r - 1\\) (\\(r=\\pi_{\\mathrm{ref}}/\\pi_\\theta\\)) is unbiased, non-negative, and low-variance when evaluated per token and summed over response positions.",
    "DPO inverts \\(\\pi^* \\propto \\pi_{\\mathrm{ref}}\\exp(r/\\beta)\\) into \\(r = \\beta\\log(\\pi^*/\\pi_{\\mathrm{ref}}) + \\beta\\log Z(x)\\); substituting into Bradley–Terry cancels \\(Z(x)\\), giving a single supervised pairwise loss (init loss \\(\\ln 2 \\approx 0.693\\), weight \\(0.5\\)).",
    "Tradeoff: DPO is simple (2 models, no rollouts) but suffers off-policy drift and margin blow-up; PPO/GRPO score fresh on-policy rollouts at higher systems and memory cost."
  ],
  "references": [
    {
      "label": "CS336 Lecture 17 trace (Percy Liang)",
      "url": "https://cs336.stanford.edu/lectures/?trace=lecture_17"
    },
    {
      "label": "Williams 1992 — REINFORCE (policy gradient)",
      "url": "https://link.springer.com/article/10.1007/BF00992696"
    },
    {
      "label": "Schulman et al. 2017 — PPO",
      "url": "https://arxiv.org/abs/1707.06347"
    },
    {
      "label": "Shao et al. 2024 — DeepSeekMath (GRPO)",
      "url": "https://arxiv.org/abs/2402.03300"
    },
    {
      "label": "Rafailov et al. 2023 — Direct Preference Optimization",
      "url": "https://arxiv.org/abs/2305.18290"
    },
    {
      "label": "Liu et al. 2025 — Dr. GRPO (R1-Zero-like training)",
      "url": "https://arxiv.org/abs/2503.20783"
    },
    {
      "label": "Ouyang et al. 2022 — InstructGPT (RLHF)",
      "url": "https://arxiv.org/abs/2203.02155"
    },
    {
      "label": "Gao et al. 2023 — Reward model over-optimization",
      "url": "https://arxiv.org/abs/2210.10760"
    },
    {
      "label": "Xu et al. 2024 — Is DPO superior to PPO for LLM alignment?",
      "url": "https://arxiv.org/abs/2404.10719"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Policy gradient",
      "q": "REINFORCE turns \\(\\nabla_\\theta \\mathbb{E}[R]\\) into an expectation you can estimate from samples. Which identity makes this possible?",
      "options": [
        "\\(\\nabla R = R\\,\\nabla\\log \\pi\\), so the gradient flows through the sampled reward",
        "\\(\\nabla \\pi = \\pi\\,\\nabla\\log \\pi\\), so the integral becomes an expectation under \\(\\pi\\)",
        "\\(\\nabla \\pi = R\\,\\nabla\\log \\pi\\), so the reward takes over the role of the density",
        "\\(\\nabla\\log \\pi = \\pi\\,\\nabla \\pi\\), so the integral becomes an expectation under \\(\\pi\\)"
      ],
      "answer": 1,
      "explain": "Substituting \\(\\nabla\\pi = \\pi\\,\\nabla\\log\\pi\\) into \\(\\int\\nabla\\pi\\cdot R\\) gives \\(\\mathbb{E}_\\pi[\\nabla\\log\\pi \\cdot R]\\). The reward is only evaluated, never differentiated, so it can be a unit test or an exact-match check."
    },
    {
      "id": 2,
      "section": "Policy gradient",
      "q": "Rewards are 0 or 1 and REINFORCE has no baseline. In a batch of 16 responses, 3 are correct. What does the update do?",
      "options": [
        "Raises the likelihood of all 16, with more weight on the 3 correct ones",
        "Raises the likelihood of the 3 correct ones and lowers that of the other 13",
        "Lowers the likelihood of the 13 wrong ones; the 3 correct add no gradient",
        "Raises the likelihood of the 3 correct ones; the other 13 add no gradient"
      ],
      "answer": 3,
      "explain": "Each response contributes \\(R\\cdot\\nabla\\log\\pi\\), which is zero when \\(R = 0\\), so the update looks like SFT on the model's own successes. Pushing the wrong ones down directly requires a baseline."
    },
    {
      "id": 3,
      "section": "Variance reduction",
      "q": "Why does subtracting a state-only baseline \\(b(s)\\) leave the policy gradient unbiased?",
      "options": [
        "\\(\\mathbb{E}_a[R(s,a) - b(s)] = 0\\), so the baselined reward has zero mean in each state",
        "\\(\\mathbb{E}_s[b(s)] = 0\\), so the baseline averages out across the prompts in a batch",
        "\\(\\mathbb{E}_a[\\nabla\\log \\pi(a\\mid s)] = 0\\), so a factor that is constant in \\(a\\) contributes nothing",
        "\\(\\nabla_\\theta b(s) = 0\\), so the baseline drops out when the objective is differentiated"
      ],
      "answer": 2,
      "explain": "\\(\\sum_a \\pi\\,\\nabla\\log\\pi = \\nabla\\sum_a \\pi = \\nabla 1 = 0\\), and \\(b(s)\\) factors out of that sum. No property of \\(b\\) is needed beyond not depending on \\(a\\): it need not equal the mean reward, so a zero-mean weight is not the reason."
    },
    {
      "id": 4,
      "section": "Variance reduction",
      "q": "In state \\(s_1\\), action \\(a_1\\) earns 11 and \\(a_2\\) earns 9. In \\(s_2\\), \\(a_1\\) earns 0 and \\(a_2\\) earns 2. Actions are sampled uniformly. What goes wrong if the raw rewards are the update weights?",
      "options": [
        "\\(s_1\\to a_2\\) gets a bigger push than \\(s_2\\to a_2\\), although it is the worse action in \\(s_1\\)",
        "\\(s_1\\to a_1\\) gets the biggest push of the four, although it is the worse action in \\(s_1\\)",
        "\\(s_2\\to a_1\\) gets a push away from it, although it is the better action in \\(s_2\\)",
        "\\(s_2\\to a_2\\) gets a bigger push than \\(s_1\\to a_2\\), although it is the worse action in \\(s_2\\)"
      ],
      "answer": 0,
      "explain": "The weights are 9 for \\(s_1\\to a_2\\) and 2 for \\(s_2\\to a_2\\), yet \\(a_2\\) is the worse action in \\(s_1\\) and the better one in \\(s_2\\). Subtracting the state means (10 and 1) gives weights \\(+1, -1, -1, +1\\) and cuts their sample std from 5.32 to 1.15."
    },
    {
      "id": 5,
      "section": "Variance reduction",
      "q": "On one prompt the policy is correct 25% of the time, with rewards of 0 or 1. Using \\(b(s) = V(s)\\), what are the weights for a correct and a wrong response?",
      "options": [
        "+1.00 and 0.00",
        "+0.25 and −0.75",
        "+1.00 and −0.25",
        "+0.75 and −0.25"
      ],
      "answer": 3,
      "explain": "\\(V(s) = 0.25\\), so the advantages are \\(1 - 0.25 = +0.75\\) and \\(0 - 0.25 = -0.25\\). Their mean under the policy is \\(0.25\\cdot 0.75 - 0.75\\cdot 0.25 = 0\\), as it must be for an advantage. Without the baseline they would be +1.00 and 0.00."
    },
    {
      "id": 6,
      "section": "PPO",
      "q": "A token has advantage \\(\\hat{A} = -1\\), clip range \\(\\epsilon = 0.2\\), and its ratio \\(r\\) has risen to 1.5. What does PPO's term \\(\\min(r\\cdot\\hat{A},\\, \\mathrm{clip}(r)\\cdot\\hat{A})\\) give?",
      "options": [
        "−1.2, and the gradient is zero",
        "−1.5, and the gradient pushes \\(r\\) down",
        "−1.2, and the gradient pushes \\(r\\) down",
        "−0.8, and the gradient is zero"
      ],
      "answer": 1,
      "explain": "\\(\\min(-1.5,\\, -1.2) = -1.5\\): the unclipped branch is active, so the full penalty applies and pushes \\(r\\) down. Clipping only removes the incentive to move further in the favorable direction (here, \\(r\\) below 0.8)."
    },
    {
      "id": 7,
      "section": "PPO",
      "q": "You compute \\(r = \\pi_\\theta/\\pi_{\\mathrm{old}}\\) but leave gradients on for both terms, with both evaluated at the same \\(\\theta\\). What gradient does \\(r\\) pass back to \\(\\theta\\)?",
      "options": [
        "Zero, because the numerator and denominator terms cancel",
        "The right value, because the two policies are equal here",
        "An undefined one, because the ratio of gradients is 0/0",
        "Twice the right value, because both of the terms contribute"
      ],
      "answer": 0,
      "explain": "If both depend on \\(\\theta\\), \\(r\\) is identically 1 and its derivative is 0. Computing \\(\\pi_{\\mathrm{old}}\\) under <code>no_grad</code> leaves \\(\\nabla r = \\nabla\\pi_\\theta/\\pi_{\\mathrm{old}}\\), which equals \\(\\nabla\\log\\pi_\\theta\\) at \\(r = 1\\)."
    },
    {
      "id": 8,
      "section": "PPO",
      "q": "You raise PPO's clip range \\(\\epsilon\\) from 0.1 to 0.3. What is the direct effect?",
      "options": [
        "The advantage estimates get larger, since they are scaled by \\(1 + \\epsilon\\)",
        "The policy can move further from \\(\\pi_{\\mathrm{ref}}\\) before the KL penalty applies",
        "The policy can move further from \\(\\pi_{\\mathrm{old}}\\) before the incentive disappears",
        "The policy stops gaining from a rollout batch sooner than it did before"
      ],
      "answer": 2,
      "explain": "\\(\\epsilon\\) sets the interval \\([1-\\epsilon,\\, 1+\\epsilon]\\) around \\(\\pi_{\\mathrm{old}}\\) within which moving the ratio still pays. Distance from \\(\\pi_{\\mathrm{ref}}\\) is controlled by the separate KL coefficient."
    },
    {
      "id": 9,
      "section": "GRPO",
      "q": "You run GRPO with a rule-based verifier and cache the old log-probs at sampling time. Which networks must be loaded for the update (ref = frozen reference, RM = reward model)?",
      "options": [
        "Policy and ref",
        "Policy, ref and critic",
        "Policy, ref and RM",
        "Policy and critic"
      ],
      "answer": 0,
      "explain": "GRPO removes the critic and the verifier removes the RM, leaving the policy and the frozen reference for the KL term. GRPO by itself does not remove the RM: DeepSeekMath ran it with a learned one."
    },
    {
      "id": 10,
      "section": "GRPO",
      "q": "According to Dr. GRPO, which part of GRPO's objective encourages wrong answers to grow longer?",
      "options": [
        "The group mean, which rises with length and so lowers every advantage",
        "The KL term, which shrinks with length and so favors longer answers",
        "The \\(1/\\mathrm{std}\\) factor, which inflates advantages in groups with long answers",
        "The \\(1/|y|\\) factor, which spreads a wrong answer's penalty over more tokens"
      ],
      "answer": 3,
      "explain": "With \\(1/|y|\\), a longer wrong answer is penalized less per token, and a shorter right answer is rewarded more per token. Dividing by the std causes a different problem: it overweights very easy and very hard prompts."
    },
    {
      "id": 11,
      "section": "GRPO",
      "q": "For one sampled token, \\(\\pi_{\\mathrm{ref}}/\\pi_\\theta = 2\\). Compare the \\(k_3\\) estimate of \\(\\mathrm{KL}(\\pi_\\theta\\|\\pi_{\\mathrm{ref}})\\), \\(\\pi_{\\mathrm{ref}}/\\pi_\\theta - \\ln(\\pi_{\\mathrm{ref}}/\\pi_\\theta) - 1\\), with the naive \\(k_1\\) estimate \\(\\ln(\\pi_\\theta/\\pi_{\\mathrm{ref}})\\).",
      "options": [
        "k3 is −0.31 and naive is −0.69",
        "k3 is −0.31 and naive is +0.69",
        "k3 is +0.31 and naive is −0.69",
        "k3 is +0.31 and naive is +0.69"
      ],
      "answer": 2,
      "explain": "\\(k_3 = 2 - \\ln 2 - 1 \\approx +0.31\\), and \\(k_1 = -\\ln 2 \\approx -0.69\\). Both are unbiased under samples from \\(\\pi_\\theta\\), but individual \\(k_1\\) terms can be negative while \\(k_3\\) terms never are."
    },
    {
      "id": 12,
      "section": "DPO",
      "q": "The optimum of \\(\\mathbb{E}[r] - \\beta\\,\\mathrm{KL}(\\pi\\|\\pi_{\\mathrm{ref}})\\) is \\(\\pi^* \\propto \\pi_{\\mathrm{ref}}\\exp(r/\\beta)\\). Suppose \\(\\pi_{\\mathrm{ref}}(y_1) = 0.1\\), \\(\\pi_{\\mathrm{ref}}(y_2) = 0.2\\), and \\(r(y_1) - r(y_2) = \\beta\\ln 4\\). What is \\(\\pi^*(y_1) : \\pi^*(y_2)\\)?",
      "options": [
        "4 : 1",
        "2 : 1",
        "8 : 1",
        "1 : 2"
      ],
      "answer": 1,
      "explain": "The ratio is \\((0.1/0.2)\\cdot\\exp(\\ln 4) = 0.5\\cdot 4 = 2\\). Ignoring the reference gives 4 : 1, inverting it gives 8 : 1, and ignoring the reward gives 1 : 2."
    },
    {
      "id": 13,
      "section": "DPO",
      "q": "Why can DPO train on preference pairs without fitting a separate reward model?",
      "options": [
        "The reward is the same for every response at the optimum, so it drops out",
        "The reward is estimated by a critic that is trained on the same pairs",
        "The reward can be read off the labels, as 1 for the winner and 0 for the loser",
        "The reward can be written in terms of \\(\\pi\\) and \\(\\pi_{\\mathrm{ref}}\\), plus a prompt-only constant"
      ],
      "answer": 3,
      "explain": "Inverting \\(\\pi^* \\propto \\pi_{\\mathrm{ref}}\\exp(r/\\beta)\\) gives \\(r = \\beta\\log(\\pi^*/\\pi_{\\mathrm{ref}}) + \\beta\\log Z(x)\\). In Bradley–Terry the prompt-only term cancels, so the policy itself acts as the reward model."
    },
    {
      "id": 14,
      "section": "DPO",
      "q": "DPO training starts with \\(\\pi_\\theta = \\pi_{\\mathrm{ref}}\\). What are the per-pair loss and the gradient weight \\(\\sigma(\\hat{r}_l - \\hat{r}_w)\\) at step 0?",
      "options": [
        "Loss 0.69, weight 0.5",
        "Loss 0.5, weight 0.69",
        "Loss 0.69, weight 0",
        "Loss 0, weight 0"
      ],
      "answer": 0,
      "explain": "All log-ratios are zero, so the loss is \\(-\\ln\\sigma(0) = \\ln 2 \\approx 0.69\\) and the weight is \\(\\sigma(0) = 0.5\\). Training starts at once even though the policy equals the reference; a different initial loss usually means a masking or reference bug."
    },
    {
      "id": 15,
      "section": "Tradeoffs",
      "q": "During DPO the loss keeps falling, but the log-prob of the chosen responses is falling as well. What explains this?",
      "options": [
        "The loss depends on a KL term, which falls as \\(\\pi\\) moves toward \\(\\pi_{\\mathrm{ref}}\\)",
        "The loss depends on a margin, which grows if the rejected falls faster",
        "The loss is measured on new rollouts, which drift from the chosen data",
        "The loss is averaged over length, which lowers log-probs of long answers"
      ],
      "answer": 1,
      "explain": "DPO rewards the gap between the chosen and rejected log-ratios, not the chosen likelihood itself, so both can fall while the margin grows. Standard DPO never samples rollouts; it trains on fixed preference pairs."
    },
    {
      "id": 16,
      "section": "DPO",
      "q": "For the KL-regularized objective, what does the optimal policy \\(\\pi^* \\propto \\pi_{\\mathrm{ref}}\\exp(r/\\beta)\\) approach as \\(\\beta \\to \\infty\\)?",
      "options": [
        "The reward-maximizing policy, because the KL term vanishes",
        "The reference policy's top response, because \\(\\exp(r/\\beta)\\) sharpens it",
        "The reference policy, because \\(\\exp(r/\\beta)\\) tends to 1",
        "The uniform policy, because \\(\\exp(r/\\beta)\\) tends to 1"
      ],
      "answer": 2,
      "explain": "With \\(r/\\beta \\to 0\\) every response keeps its reference probability, so \\(\\pi^* \\to \\pi_{\\mathrm{ref}}\\). The reward-maximizing limit is \\(\\beta \\to 0\\). A flat \\(\\exp(r/\\beta)\\) leaves \\(\\pi_{\\mathrm{ref}}\\) unchanged; it does not make the policy uniform."
    }
  ]
});
