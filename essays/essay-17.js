/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(17, {
  "read": 3,
  "blocks": [
    {
      "p": "Strip the acronyms and every RL method here is the same gradient: \\(\\nabla_\\theta \\mathbb{E}[R] = \\mathbb{E}[\\nabla_\\theta \\log \\pi_\\theta(a \\mid s)\\, R(s, a)]\\). Sample a completion from your current policy and push probability <em>toward</em> it in proportion to its reward — good answers get upweighted, and once a baseline is subtracted, bad ones get pushed down. That is <strong>REINFORCE</strong>: structurally identical to SFT cross-entropy, except the data comes on-policy from \\(\\pi_\\theta\\) itself and each example is weighted by how well it scored."
    },
    {
      "p": "The enemy is variance. With binary verifiable rewards, naive REINFORCE gets zero gradient from every wrong answer, so it learns only from rare successes and the estimate is noisy. The cure is a <strong>baseline</strong>: subtract any state-only \\(b(s)\\) and the gradient stays unbiased (since \\(\\mathbb{E}_a[\\nabla \\log \\pi(a\\mid s)] = 0\\)); pick one close to the expected reward and the noise collapses. In Percy's two-state toy (rewards <code>[11, 9, 0, 2]</code> centered to <code>[1, -1, -1, 1]</code>), sample <strong>std</strong> drops from <code>5.323</code> to <code>1.155</code> — and actual sample <strong>variance</strong> plummets from <code>28.333</code> to <code>1.333</code> (a classic catch: the lecture script calls <code>torch.std</code> while printing 'variance'). Subtract \\(V(s) = \\mathbb{E}[R\\mid s]\\) and what remains is the <em>advantage</em>. Every algorithm after this is just a different recipe for that one number."
    },
    {
      "p": "<strong>PPO</strong> is disciplined bookkeeping on top so you can reuse expensive rollouts across multiple gradient steps. It weights updates by the importance ratio \\(\\rho = \\pi_\\theta / \\pi_{\\theta_{\\mathrm{old}}}\\) — and crucially <em>detaches</em> \\(\\pi_{\\theta_{\\mathrm{old}}}\\) under <code>torch.no_grad()</code>, because differentiating through both numerator and denominator makes the gradient cancel to exact zero at \\(\\pi_\\theta = \\pi_{\\theta_{\\mathrm{old}}}\\). PPO then applies one-sided <strong>clipping</strong> to \\(\\rho\\) at \\([1{-}\\epsilon, 1{+}\\epsilon]\\), removing the incentive to push further in the favorable direction while keeping the full penalty if the policy drifts the wrong way. A KL penalty is the other common leash; the lecture code estimates \\(D_{\\mathrm{KL}}(\\pi_\\theta\\,\\|\\,\\pi_{\\mathrm{ref}})\\) per token with Schulman's unbiased, non-negative, low-variance <strong>k3 estimator</strong> \\(\\mathbb{E}_{\\pi_\\theta}[\\pi_{\\mathrm{ref}}/\\pi_\\theta - \\log(\\pi_{\\mathrm{ref}}/\\pi_\\theta) - 1]\\)."
    },
    {
      "p": "<strong>GRPO</strong> keeps PPO's clipping, adds a KL penalty to a reference policy, and deletes the memory-hungry critic: sample a group of \\(G\\) completions per prompt and let the group mean act as the baseline. And as <strong>Dr. GRPO</strong> showed, cleaning up the two subtle biases in vanilla GRPO — dropping the \\(1/s_R\\) group-std division (which overweights extreme easy/hard prompts) and dropping per-response \\(1/|y_i|\\) length normalization (which dilutes penalties on long wrong answers and concentrates reward on short right ones) — recovers a clean, unbiased policy gradient equal to RLOO up to the constant factor \\((G-1)/G\\)."
    },
    {
      "p": "<strong>DPO</strong> asks the heretical question: for pairwise preferences, do you need the RL loop at all? Invert the closed-form optimum \\(\\pi^* \\propto \\pi_{\\mathrm{ref}}\\exp(r/\\beta)\\), substitute the implied reward into Bradley-Terry, and the intractable normalizer \\(Z(x)\\) cancels clean away. What survives is a supervised classification loss on preference pairs — four sequence log-prob passes (typically two batched forward passes), no reward model, no rollouts."
    },
    {
      "callout": "It is all one gradient: upweight the good, downweight the bad. REINFORCE, PPO, GRPO, and Dr. GRPO just argue over how to estimate that weight with less variance, less memory, and zero bias; DPO observes that for preference pairs the optimal policy was a closed form hiding inside the objective all along. The algorithm zoo is one idea wearing different amounts of bookkeeping.",
      "kind": "insight"
    },
    {
      "callout": "<strong>Spring 2026 curriculum note:</strong> While policy-gradient mechanics stay the backbone of Assignment 5, Spring 2026 gave the Lecture 17 slot to <strong>Multimodal Models</strong> — tracing vision–language architectures from contrastive encoders (CLIP, SigLIP) and connector-based VLMs (LLaVA, Qwen2/3-VL with dynamic resolution and MRoPE) to early-fusion models over discrete image tokens like Chameleon.",
      "kind": "note",
      "title": "Spring 2026 Update"
    }
  ]
});
