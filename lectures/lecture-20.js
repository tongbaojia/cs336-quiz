/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 20,
  "estMinutes": 21,
  "topics": [
    "policy gradient",
    "PPO",
    "GRPO",
    "DPO",
    "RLHF"
  ],
  "overview": "Once a response can be scored, how do you train on the score? You can't differentiate through a unit test, so policy gradients sample responses and make the high-scoring ones more likely. This extra lecture builds that up in steps: <strong>REINFORCE</strong> is the basic estimator, <strong>baselines</strong> make it less noisy, <strong>PPO</strong> reuses expensive samples, and <strong>GRPO</strong> gets its baseline without a second network. It ends with <strong>DPO</strong>, which skips sampling altogether when all you have is preference pairs.",
  "sections": [
    {
      "id": "rl-setup",
      "title": "RL for language models: the setup",
      "blocks": [
        {
          "p": "Reinforcement learning describes a problem with a few pieces, and a language model fits them easily. The <strong>state</strong> \\(s\\) is the prompt plus the response so far. An <strong>action</strong> \\(a\\) is the next token. The <strong>transition</strong> just appends it, \\(s' = s + a\\). The <strong>policy</strong> \\(\\pi_\\theta(a \\mid s)\\) is the language model itself. From here on, \\(a\\) stands for the entire response and \\(R(s, a)\\) for its score, given once at the end."
        },
        {
          "list": [
            "<strong>Outcome reward</strong>: scores the whole response, for example whether the final answer is correct.",
            "<strong>Verifiable reward</strong>: deterministic to compute (unit tests, exact match), so there is no learned reward model to over-optimize. The checker itself can still be exploited (weak tests, leaked answers).",
            "Much of classical RL (discounting, estimating future rewards along the way) matters less here, because there is one reward, at the end, and nothing random in the environment.",
            "States are just token strings (unlike robotics), so you can return to any state and branch from it. That makes planning and test-time search possible, at the cost of extra inference."
          ]
        },
        {
          "math": "J(\\theta) = \\mathbb{E}_{\\,s \\sim p(\\cdot),\\; a \\sim \\pi_\\theta(\\cdot \\mid s)}\\big[\\, R(s, a) \\,\\big]"
        },
        {
          "callout": "<strong>Objective:</strong> maximize the expected reward \\(J(\\theta) = \\mathbb{E}[R]\\), averaged over prompts \\(s\\) and responses \\(a \\sim \\pi_\\theta\\). The work is in estimating \\(\\nabla_\\theta J\\) from few samples.",
          "kind": "key"
        },
        {
          "callout": "Percy Liang's summary: <em>if you can measure it, you can optimize it.</em> SFT can only imitate demonstrations, so someone has to write good answers first. RL needs only a way to score answers. DeepSeek-R1-Zero produced long chain-of-thought reasoning from rule-based accuracy and format rewards, with no reasoning demonstrations.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "policy-gradient",
      "title": "Policy gradient / REINFORCE",
      "blocks": [
        {
          "p": "The obvious move is gradient ascent on \\(J\\). The difficulty is that \\(\\theta\\) affects \\(J\\) only through which responses get sampled, and you can't differentiate through a sampling step or a unit test. The <strong>log-derivative trick</strong> gets around this with the identity \\(\\nabla_\\theta \\pi = \\pi\\, \\nabla_\\theta \\log \\pi\\), which turns the gradient back into an average over samples:"
        },
        {
          "math": "\\begin{aligned} \\nabla_\\theta J &= \\int p(s)\\, \\nabla_\\theta \\pi_\\theta(a \\mid s)\\, R(s,a) \\\\ &= \\int p(s)\\, \\pi_\\theta(a \\mid s)\\, \\nabla_\\theta \\log \\pi_\\theta(a \\mid s)\\, R(s,a) \\\\ &= \\mathbb{E}\\big[\\, \\nabla_\\theta \\log \\pi_\\theta(a \\mid s)\\, R(s,a) \\,\\big] \\end{aligned}"
        },
        {
          "p": "This is <strong>REINFORCE</strong>: sample a prompt \\(s\\), sample a response \\(a \\sim \\pi_\\theta\\), and take a step along \\(\\nabla_\\theta \\log \\pi_\\theta(a \\mid s)\\, R(s,a)\\). The reward is only evaluated, never differentiated, so any checker will do. The update has the same form as SFT's, except that the responses come from the model and each one is <em>weighted</em> by its reward."
        },
        {
          "callout": "With a reward of 0 or 1, wrong responses contribute nothing. REINFORCE is then SFT on the model's own correct answers, with a dataset that changes every time \\(\\pi_\\theta\\) does. Training on samples from the current model is called <strong>on-policy</strong>.",
          "kind": "connection"
        },
        {
          "p": "The course script's toy task is sorting a short list, with partial credit. For the prompt [3, 1, 0, 2], the response [0, 3, 1, 2] earns 4 + 2 = 6 points out of 7:"
        },
        {
          "code": "def sort_inclusion_ordering_reward(prompt, response):\n    # 1 point per prompt token that appears in the response\n    inclusion = sum(1 for x in prompt if x in response)\n    # 1 point per adjacent pair in the response that is in order\n    ordering = sum(1 for x, y in zip(response, response[1:]) if x <= y)\n    return inclusion + ordering",
          "lang": "python"
        },
        {
          "callout": "<strong>The catch is noise.</strong> With a strict checker, almost every response early in training scores 0, so the gradient depends on a few lucky successes. Learned reward models give smoother scores but can be gamed.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "variance-reduction",
      "title": "Baselines, advantage, and variance reduction",
      "blocks": [
        {
          "p": "A raw reward says how good a response was, but not whether it beat the alternatives. Take two states with two actions each. In \\(s_1\\), action \\(a_1\\) earns 11 and \\(a_2\\) earns 9; in \\(s_2\\) they earn 0 and 2. Weighted by raw reward, \\(a_2\\) gets a push of 9 in \\(s_1\\), where it is the <em>worse</em> action, and only 2 in \\(s_2\\), where it is the <em>better</em> one. With enough samples this evens out, because \\(a_1\\) is pushed even harder in \\(s_1\\). With a few samples it often doesn't."
        },
        {
          "p": "The fix is to subtract a <strong>baseline</strong> \\(b(s)\\), a number that may depend on the state but not on the action:"
        },
        {
          "math": "\\nabla_\\theta J = \\mathbb{E}\\big[\\, \\nabla_\\theta \\log \\pi_\\theta(a \\mid s)\\,\\big(R(s,a) - b(s)\\big) \\,\\big]"
        },
        {
          "callout": "<strong>Why this is allowed.</strong> \\(\\mathbb{E}_a[\\nabla_\\theta \\log \\pi_\\theta] = \\sum_a \\nabla_\\theta \\pi_\\theta = \\nabla_\\theta \\sum_a \\pi_\\theta = \\nabla_\\theta 1 = 0\\). Since \\(b(s)\\) is constant in \\(a\\), the extra term averages to zero: the baseline leaves the gradient's mean unchanged and affects only its variance. (A badly chosen baseline can also raise the variance.)",
          "kind": "key"
        },
        {
          "p": "Here is how much it helps. Let the policy pick each action with probability ½ using a single logit, so \\(\\nabla_\\theta\\log\\pi\\) is \\(+\\tfrac12\\) for \\(a_1\\) and \\(-\\tfrac12\\) for \\(a_2\\). In \\(s_1\\), one sample of the gradient is \\(11\\cdot\\tfrac12 = 5.5\\) or \\(9\\cdot(-\\tfrac12) = -4.5\\). The average, 0.5, is the true gradient, but every single sample misses it by 5. Subtract \\(b(s_1)=10\\) and the two samples become \\((+1)(+\\tfrac12)\\) and \\((-1)(-\\tfrac12)\\): both are exactly 0.5. In \\(s_2\\), \\(b(s_2)=1\\) makes both samples \\(-0.5\\)."
        },
        {
          "chart": "baselines"
        },
        {
          "anim": "pgbaseline"
        },
        {
          "p": "Which \\(b(s)\\) is best? The one with the lowest variance, \\(b^*\\), weights each reward by the squared size of its gradient, which is awkward to compute. In practice people use the plain average reward \\(V(s)\\). The two agree when the gradient's size is unrelated to the reward, as in the example above."
        },
        {
          "math": "b^*(s) = \\frac{\\mathbb{E}\\big[\\, \\lVert \\nabla_\\theta \\log \\pi_\\theta \\rVert^2\\, R \\mid s \\,\\big]}{\\mathbb{E}\\big[\\, \\lVert \\nabla_\\theta \\log \\pi_\\theta \\rVert^2 \\mid s \\,\\big]} , \\qquad \\text{heuristic: } b(s) = \\mathbb{E}[R \\mid s] = V(s)"
        },
        {
          "p": "With \\(b(s)=V(s)\\), the weight has a name, the <strong>advantage</strong>: how much better this response did than the policy's average. \\(Q(s,a)\\) is the expected reward after choosing \\(a\\). Here \\(a\\) is the whole response, so \\(Q = R\\)."
        },
        {
          "math": "A(s,a) = Q(s,a) - V(s), \\qquad Q(s,a) = \\mathbb{E}[R \\mid s, a], \\qquad V(s) = \\mathbb{E}[R \\mid s]"
        },
        {
          "callout": "The methods below differ mainly in the weight \\(\\delta\\) that multiplies \\(\\nabla_\\theta\\log\\pi_\\theta\\): the raw reward, the reward minus the group mean, the same divided by the group's std, or a learned network's estimate of the advantage. Subtracting a baseline keeps the gradient unbiased. Dividing by the group std, or keeping only the best response, changes what is being optimized.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "ppo",
      "title": "PPO: clipped surrogate + KL control",
      "blocks": [
        {
          "p": "REINFORCE needs fresh samples for every step, because its formula assumes the responses came from the current policy. That wastes expensive generation. <strong>PPO</strong> takes several steps on one batch. To correct for the samples getting stale, it weights each token by the ratio between the current policy and \\(\\pi_{\\theta_{\\mathrm{old}}}\\), the snapshot that produced the batch:"
        },
        {
          "math": "r_t(\\theta) = \\frac{\\pi_\\theta(a_t \\mid s_t)}{\\pi_{\\theta_{\\mathrm{old}}}(a_t \\mid s_t)}"
        },
        {
          "p": "The correction is reliable only while the two policies are close, and nothing in the objective \\(r_t(\\theta)\\hat{A}_t\\) keeps them close. A few lucky samples can pull the policy far from the data it is learning from. TRPO, an earlier method, put a hard limit on the KL divergence of each update, which needs more than ordinary gradient descent. PPO's <strong>clipped surrogate</strong> aims for the same effect with a simple loss, by no longer rewarding the policy for moving too far:"
        },
        {
          "math": "L^{\\mathrm{CLIP}}(\\theta) = \\mathbb{E}_t\\Big[\\, \\min\\big(\\, r_t(\\theta)\\,\\hat{A}_t,\\;\\; \\mathrm{clip}\\big(r_t(\\theta),\\, 1-\\epsilon,\\, 1+\\epsilon\\big)\\,\\hat{A}_t \\,\\big) \\,\\Big]"
        },
        {
          "p": "Take \\(\\epsilon = 0.2\\) and a good token, \\(\\hat{A}_t=+1\\). Once \\(r\\) passes 1.2 the objective stays flat at 1.2, so there is nothing to gain from pushing further. For a bad token the same happens below 0.8. The \\(\\min\\) makes the clip one-sided: if \\(r\\) has moved the <em>wrong</em> way, say to 0.5 for the good token, the objective is 0.5 and its gradient still pushes \\(r\\) back up. Clipping removes the incentive to move further, but it does not cap the ratio. A common setting is \\(\\epsilon = 0.2\\); the course script uses a very tight 0.01."
        },
        {
          "chart": "ppoclip"
        },
        {
          "code": "def compute_loss(log_probs, old_log_probs, advantages, epsilon=0.2):\n    # PPO clipped surrogate; ratios r = pi / pi_old (per token)\n    ratios    = torch.exp(log_probs - old_log_probs)\n    unclipped = ratios * advantages\n    clipped   = torch.clamp(ratios, 1 - epsilon, 1 + epsilon) * advantages\n    return -torch.minimum(unclipped, clipped).mean()",
          "lang": "python"
        },
        {
          "callout": "<strong>Freeze \\(\\pi_{\\theta_{\\mathrm{old}}}\\).</strong> It must be a constant. If gradients flow through it too, then at \\(r = 1\\) the two gradients cancel exactly and nothing is learned. Compute the old log-probs under <code>torch.no_grad()</code>.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "grpo",
      "title": "GRPO: group-relative advantage",
      "blocks": [
        {
          "p": "PPO gets its advantage from a <strong>critic</strong>, a second network of about the policy's size that is trained to predict \\(V(s)\\). It costs memory, and it is hard to train when the only reward arrives at the end. <strong>GRPO</strong> uses something language models make easy: you can answer the same prompt as often as you like. Sample a <em>group</em> of \\(G\\) responses and use their mean reward as the baseline:"
        },
        {
          "math": "\\hat{A}_i = \\frac{r_i - \\operatorname{mean}(r_1, \\dots, r_G)}{\\operatorname{std}(r_1, \\dots, r_G)}, \\qquad i = 1, \\dots, G"
        },
        {
          "p": "With rewards 1, 1, 0, 0, the mean is 0.5 and the std is 0.58, so the weights are +0.87 for the right answers and −0.87 for the wrong ones. If all four rewards are equal, every weight is 0 and the prompt teaches nothing. (Without dividing by the std, including the response's own reward in the mean only scales the expected gradient by \\((G-1)/G\\) compared with leaving it out, known as <strong>RLOO</strong>.)"
        },
        {
          "code": "def compute_deltas(rewards, mode):          # rewards: [batch, trial]\n    if mode == \"centered_rewards\":          # subtract the group baseline\n        return rewards - rewards.mean(dim=-1, keepdim=True)\n    if mode == \"normalized_rewards\":        # GRPO advantage\n        mean = rewards.mean(dim=-1, keepdim=True)\n        std  = rewards.std(dim=-1, keepdim=True)\n        return (rewards - mean) / (std + 1e-5)",
          "lang": "python"
        },
        {
          "p": "In the script's sorting runs, raw rewards had still not learned to sort well by the end. <strong>Centering</strong> helped, though the run still got stuck in a local optimum. Dividing by the std changed little."
        },
        {
          "callout": "<strong>Dr. GRPO:</strong> GRPO has two biases. Dividing by the group std gives extra weight to prompts whose rewards are almost all the same, the very easy and the very hard ones (difficulty bias). GRPO also averages the loss over each response's \\(|y_i|\\) tokens, which spreads a wrong answer's penalty thinner the longer it is. That favors <em>longer wrong</em> answers and <em>shorter right</em> ones (length bias). Dr. GRPO drops both (Liu et al. 2025).",
          "kind": "pitfall"
        },
        {
          "p": "The clip limits how far one batch can move the policy. It does not stop slow drift over many batches, and a model that drifts can forget what it used to know. So GRPO also subtracts a KL penalty \\(\\beta\\, \\mathbb{D}_{\\mathrm{KL}}[\\pi_\\theta \\Vert \\pi_{\\mathrm{ref}}]\\) from the objective, measured against a frozen reference model. (InstructGPT's PPO puts the penalty inside the reward instead.)"
        },
        {
          "p": "That KL has to be estimated from the sampled tokens. Write \\(r = \\pi_{\\mathrm{ref}}/\\pi_\\theta\\) for the sampled token (this is a different ratio from PPO's). Three formulas are common:"
        },
        {
          "list": [
            "\\(k_1 = -\\log r\\) is the definition of KL applied to one sample. It is unbiased, but noisy, and a single sample can be negative.",
            "\\(k_2 = \\tfrac{1}{2}(\\log r)^2\\) is never negative and less noisy, but biased.",
            "\\(k_3 = (r - 1) - \\log r\\) is unbiased, because \\(r\\) averages to 1 under \\(\\pi_\\theta\\). It is never negative, and it is less noisy than \\(k_1\\) while the two policies are close. GRPO uses this one."
          ]
        },
        {
          "p": "If the reference is half as likely as the policy to pick a token, \\(r = 0.5\\), then \\(k_1 = 0.69\\) and \\(k_3 = 0.19\\). The estimate is made per token and then added up. One ratio for the whole response would multiply hundreds of ratios and be far noisier."
        },
        {
          "math": "\\mathbb{D}_{\\mathrm{KL}}\\!\\big[\\pi_\\theta \\,\\Vert\\, \\pi_{\\mathrm{ref}}\\big] \\;\\approx\\; \\frac{\\pi_{\\mathrm{ref}}}{\\pi_\\theta} - \\log\\frac{\\pi_{\\mathrm{ref}}}{\\pi_\\theta} - 1 \\;\\ge\\; 0"
        },
        {
          "chart": "klest"
        },
        {
          "code": "def compute_kl_penalty(log_probs, ref_log_probs):\n    # per-token k3 estimator of KL(pi || ref), summed over response positions:\n    # unbiased, always >= 0, low-variance while pi stays close to ref\n    # (log_probs shape: [batch, trial, pos])\n    diff = ref_log_probs - log_probs\n    return (torch.exp(diff) - diff - 1).sum(dim=-1).mean()",
          "lang": "python"
        },
        {
          "callout": "Two separate savings: GRPO drops the <em>critic</em>, and a rule-based verifier drops the <em>reward model</em>. With both, only the policy and the reference stay in memory, instead of policy, reference, reward model and critic. DeepSeek-R1-Zero trained this way. DeepSeekMath, which introduced GRPO, still used a learned reward model. The price is more generation: every prompt needs a whole group of responses.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "dpo",
      "title": "DPO: RLHF without the RL",
      "blocks": [
        {
          "p": "Everything so far assumes you can score a fresh response. For a quality like helpfulness, what you usually have is pairs of responses and a person's preference between them. Classic RLHF fits a reward model to those pairs, then runs PPO with four models and a sampling loop. <strong>DPO</strong> asks whether the RL is needed at all. It starts from the <em>same</em> KL-regularized objective:"
        },
        {
          "math": "\\max_{\\pi_\\theta}\\; \\mathbb{E}_{x \\sim \\mathcal{D}}\\!\\left[\\,\\mathbb{E}_{y \\sim \\pi_\\theta(\\cdot \\mid x)}\\big[r(x, y)\\big] \\;-\\; \\beta\\, \\mathbb{D}_{\\mathrm{KL}}\\!\\big(\\pi_\\theta(\\cdot \\mid x) \\,\\Vert\\, \\pi_{\\mathrm{ref}}(\\cdot \\mid x)\\big)\\right]"
        },
        {
          "p": "If \\(\\pi\\) could be any distribution, this objective has an exact solution. It is the reference policy with each response reweighted by its exponentiated reward, so a response worth \\(\\beta\\ln 2\\) more than another has its odds against it doubled:"
        },
        {
          "math": "\\pi^*(y \\mid x) = \\frac{1}{Z(x)}\\, \\pi_{\\mathrm{ref}}(y \\mid x)\\, \\exp\\!\\Big(\\tfrac{1}{\\beta}\\, r(x, y)\\Big), \\qquad Z(x) = \\sum_y \\pi_{\\mathrm{ref}}(y \\mid x)\\, \\exp\\!\\Big(\\tfrac{1}{\\beta}\\, r(x, y)\\Big)"
        },
        {
          "p": "Now read this backwards. Given a policy, you can work out the reward it is optimal for, its <strong>implicit reward</strong>. The sum \\(Z(x)\\) runs over every possible response and can't be computed, but it depends only on the prompt:"
        },
        {
          "math": "r(x, y) = \\beta\\, \\log\\frac{\\pi^*(y \\mid x)}{\\pi_{\\mathrm{ref}}(y \\mid x)} \\;+\\; \\beta\\, \\log Z(x)"
        },
        {
          "p": "The <strong>Bradley–Terry</strong> model of preferences says that \\(y_w\\) beats \\(y_l\\) with probability \\(\\sigma\\big(r(x,y_w) - r(x,y_l)\\big)\\). Only the difference in reward matters, so \\(Z(x)\\) cancels. What is left is an ordinary supervised loss in \\(\\pi_\\theta\\), with \\(\\pi_{\\mathrm{ref}}\\) frozen:"
        },
        {
          "math": "\\mathcal{L}_{\\mathrm{DPO}} = -\\,\\mathbb{E}_{(x, y_w, y_l) \\sim \\mathcal{D}}\\bigg[\\, \\log \\sigma\\!\\Big(\\, \\beta \\log\\frac{\\pi_\\theta(y_w \\mid x)}{\\pi_{\\mathrm{ref}}(y_w \\mid x)} \\;-\\; \\beta \\log\\frac{\\pi_\\theta(y_l \\mid x)}{\\pi_{\\mathrm{ref}}(y_l \\mid x)} \\,\\Big) \\,\\bigg]"
        },
        {
          "code": "def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=0.1):\n    # pi_*, ref_* are summed log-probs over COMPLETION tokens only (prompt masked;\n    # ref_* computed under frozen pi_ref with torch.no_grad())\n    pi_logratio  = pi_w  - pi_l\n    ref_logratio = ref_w - ref_l\n    margin = beta * (pi_logratio - ref_logratio)   # implicit-reward margin\n    return -F.logsigmoid(margin).mean()",
          "lang": "python"
        },
        {
          "callout": "DPO is a classifier on preference pairs. Its gradient scales with \\(\\sigma(\\hat r_l - \\hat r_w)\\), where \\(\\hat r\\) is the implicit reward, so pairs it currently ranks wrong count most. With no sampling, each pair needs just four sequence passes (\\(y_w\\) and \\(y_l\\) under the policy and under the reference), usually batched into two.",
          "kind": "insight"
        },
        {
          "callout": "<strong>What can go wrong.</strong> The loss only asks for a bigger margin between winner and loser, and it always wants more. DPO can widen the margin by pushing the loser down faster than the winner, even while the winner's own probability falls. A small \\(\\beta\\) lets the policy drift far from \\(\\pi_{\\mathrm{ref}}\\). IPO, a variant, aims for a fixed margin with a squared loss.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "tradeoffs",
      "title": "Tradeoffs: DPO vs PPO/GRPO",
      "blocks": [
        {
          "p": "DPO is simpler and cheaper. PPO and GRPO learn from what the current policy actually produces. Most of the choice comes down to that, and to how much infrastructure you can afford."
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
                "Typical failure",
                "over-optimization, off-policy drift",
                "reward hacking, critic/value error"
              ]
            ]
          }
        },
        {
          "callout": "PPO and GRPO sample <em>fresh</em> responses, so the reward is always measured on what the policy writes now. DPO trains on a <strong>fixed</strong> set of pairs. As \\(\\pi_\\theta\\) moves away from the model that wrote them, the pairs say less and less about its current mistakes. Generating and labeling new pairs every few rounds narrows the gap.",
          "kind": "insight"
        },
        {
          "p": "The evidence is mixed. Xu et al. (2024) found that well-tuned PPO beats DPO on dialogue and on competitive programming. The Llama 3 team chose rejection sampling plus DPO, and reported that DPO needed less compute than PPO at scale and did better on instruction following. For reasoning, where answers can be checked, DeepSeek-R1 and Qwen3 use GRPO."
        },
        {
          "callout": "<strong>Both can over-optimize.</strong> Pushing a proxy reward too far stops improving true quality and then hurts it (Gao et al. 2023). In PPO the proxy is the learned reward model; in DPO it is the implicit reward. The usual guards are a KL penalty (a larger \\(\\beta\\)) and early stopping.",
          "kind": "pitfall"
        }
      ]
    }
  ],
  "takeaways": [
    "REINFORCE estimates \\(\\nabla_\\theta J = \\mathbb{E}[\\nabla_\\theta\\log\\pi_\\theta\\cdot R]\\) from samples. It looks like SFT on the model's own responses, weighted by reward: unbiased, but very noisy.",
    "Subtracting any state-only baseline \\(b(s)\\) keeps the gradient unbiased, because \\(\\mathbb{E}_a[\\nabla\\log\\pi]=0\\). With \\(b(s)=V(s)\\) the weight becomes the advantage, \"better or worse than usual\".",
    "PPO reuses a batch through the ratio \\(r_t = \\pi_\\theta/\\pi_{\\theta_{\\mathrm{old}}}\\) and clips it one-sidedly: moving too far in the favorable direction stops paying, moving the wrong way keeps its full penalty. Always detach \\(\\pi_{\\theta_{\\mathrm{old}}}\\).",
    "GRPO replaces the critic with the mean of a \\(G\\)-sample group. Centering alone equals \\(\\tfrac{G-1}{G}\\) times the leave-one-out (RLOO) advantage. Dividing by the std and by \\(|y_i|\\) adds a difficulty bias and a length bias, which Dr. GRPO removes.",
    "The KL estimator \\(k_3 = r - \\log r - 1\\), with \\(r=\\pi_{\\mathrm{ref}}/\\pi_\\theta\\), is unbiased and never negative, and less noisy than \\(-\\log r\\) while the policies are close.",
    "DPO inverts \\(\\pi^* \\propto \\pi_{\\mathrm{ref}}\\exp(r/\\beta)\\) to write the reward in terms of the policy. In Bradley–Terry the unknown \\(Z(x)\\) cancels, which leaves one supervised loss on pairs.",
    "DPO needs two models and no sampling, but its fixed pairs go stale. PPO and GRPO score fresh responses, at a higher cost in compute and memory."
  ],
  "references": [
    {
      "label": "CS336 Policy Gradients script (Percy Liang, Spring 2025)",
      "url": "https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_17.py"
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
        "\\(\\mathbb{E}_a[\\nabla\\log \\pi(a\\mid s)] = 0\\), so a state-only term adds zero in expectation",
        "The baseline rescales every gradient by one factor, so the expected direction stays fixed"
      ],
      "answer": 2,
      "explain": "\\(\\sum_a \\pi\\,\\nabla\\log\\pi = \\nabla\\sum_a \\pi = \\nabla 1 = 0\\), and \\(b(s)\\) factors out of that sum over actions. It need not equal the mean reward or average to zero across prompts, and subtracting it shifts weights rather than rescaling them."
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
      "explain": "The weights are 9 for \\(s_1\\to a_2\\) and 2 for \\(s_2\\to a_2\\), yet \\(a_2\\) is the worse action in \\(s_1\\) and the better one in \\(s_2\\). The 11 for \\(s_1\\to a_1\\) is the biggest push, but \\(a_1\\) is the better action there. Subtracting the state means (10 and 1) gives weights \\(+1, -1, -1, +1\\), which have the right signs."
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
      "explain": "\\(\\epsilon\\) sets the interval \\([1-\\epsilon,\\, 1+\\epsilon]\\) around \\(\\pi_{\\mathrm{old}}\\) within which moving the ratio still pays, so a wider one lets the policy use a batch for longer. Distance from \\(\\pi_{\\mathrm{ref}}\\) is controlled by the separate KL coefficient."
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
