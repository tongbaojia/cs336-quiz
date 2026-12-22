/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(17, {
  "read": 3,
  "blocks": [
    {
      "p": "Strip the acronyms and every RL method here is the same gradient: \\(\\nabla_\\theta \\mathbb{E}[R] = \\mathbb{E}[\\nabla_\\theta \\log \\pi_\\theta(a \\mid s)\\, R(s, a)]\\). Sample a completion from your current policy and push probability <em>toward</em> it in proportion to its reward — good answers upweighted, bad ones pushed down. That is <strong>REINFORCE</strong>: structurally identical to SFT cross-entropy, except the data comes on-policy from \\(\\pi_\\theta\\) itself and each example is weighted by how well it scored."
    },
    {
      "p": "The enemy is variance. With binary verifiable rewards, naive REINFORCE only learns from rare successes, drowning the gradient in noise. The cure is a <strong>baseline</strong>: subtract any state-only \\(b(s)\\) and the expectation stays mathematically unbiased (since \\(\\mathbb{E}_a[\\nabla \\log \\pi(a\\mid s)] = 0\\)) while noise collapses. In Percy's two-state toy (<code>[11, 9, 0, 2]</code> centered to <code>[1, -1, -1, 1]</code>), sample <strong>std</strong> drops from <code>5.323</code> to <code>1.155</code> — and actual sample <strong>variance</strong> plummets from <code>28.333</code> to <code>1.333</code> (a classic catch: the lecture script calls <code>torch.std</code> while printing 'variance'). Subtract \\(V(s) = \\mathbb{E}[R\\mid s]\\) and what remains is the <em>advantage</em>. Every algorithm after this is just a different recipe for that one number."
    },
    {
      "p": "<strong>PPO</strong> is disciplined bookkeeping on top so you can reuse expensive rollouts across multiple gradient steps. It weights updates by the importance ratio \\(\\rho = \\pi_\\theta / \\pi_{\\theta_{\\mathrm{old}}}\\) — and crucially <em>detaches</em> \\(\\pi_{\\theta_{\\mathrm{old}}}\\) under <code>torch.no_grad()</code>, because differentiating through both numerator and denominator makes the gradient cancel to exact zero at \\(\\pi_\\theta = \\pi_{\\theta_{\\mathrm{old}}}\\). PPO then <strong>clips</strong> \\(\\rho\\) to \\([1{-}\\epsilon, 1{+}\\epsilon]\\) so no step leaps too far, paired with the non-negative, low-variance <strong>k3 KL estimator</strong> \\(\\mathbb{E}_p[q/p - \\log(q/p) - 1]\\)."
    },
    {
      "p": "<strong>GRPO</strong> keeps PPO's clipping and k3 KL while deleting its memory-hungry critic: sample a group of \\(G\\) completions per prompt and let the group mean act as the baseline. And as <strong>Dr. GRPO</strong> proved, cleaning up the two subtle biases in vanilla GRPO — dropping the \\(1/s_R\\) group-std division (which overweights extreme easy/hard prompts) and dropping per-response \\(1/|y_i|\\) length normalization (which dilutes penalties on long wrong answers) — recovers a clean, unbiased, RLOO-style policy gradient."
    },
    {
      "p": "<strong>DPO</strong> asks the heretical question: for pairwise preferences, do you need the RL loop at all? Invert the closed-form optimum \\(\\pi^* \\propto \\pi_{\\mathrm{ref}}\\exp(r/\\beta)\\), substitute the implied reward into Bradley-Terry, and the intractable normalizer \\(Z(x)\\) cancels clean away. What survives is a supervised classification loss on preference pairs — four sequence log-prob passes (typically two batched forward passes), no reward model, no rollouts."
    },
    {
      "callout": "It is all one gradient: upweight the good, downweight the bad. REINFORCE, PPO, GRPO, and Dr. GRPO just argue over how to estimate that weight with less variance, less memory, and zero bias; DPO observes that for preference pairs the optimal policy was a closed form hiding inside the objective all along. The algorithm zoo is one idea wearing different amounts of bookkeeping.",
      "kind": "insight"
    },
    {
      "callout": "<strong>Spring 2026 curriculum note:</strong> While policy-gradient mechanics stay the backbone of Assignment 5, Spring 2026 expanded Lecture 17 into <strong>Multimodal Models</strong> — tracing vision–language architectures from contrastive encoders (CLIP, SigLIP) and connector-based VLMs (LLaVA, Qwen2/3-VL with dynamic resolution and MRoPE) to native early-fusion discrete tokenizers like Chameleon.",
      "kind": "note",
      "title": "Spring 2026 Update"
    }
  ]
});
