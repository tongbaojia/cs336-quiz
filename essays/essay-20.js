/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(20, {
  "read": 3,
  "blocks": [
    {
      "p": "Suppose you can score a model's answer with a unit test or an exact-match checker. How do you train the model to get higher scores? You cannot differentiate through sampling tokens or running a test suite. <strong>REINFORCE</strong> gets around that with the log-derivative identity \\(\\nabla_\\theta \\pi = \\pi\\,\\nabla_\\theta \\log \\pi\\):"
    },
    {
      "math": "\\nabla_\\theta\\,\\mathbb{E}[R(s, a)] = \\mathbb{E}\\big[\\nabla_\\theta \\log \\pi_\\theta(a \\mid s)\\, R(s, a)\\big]"
    },
    {
      "p": "Sample an answer from the current policy, score it, and raise its log-probability in proportion to that score. It looks like SFT on the model's own answers, weighted by reward."
    },
    {
      "p": "The trouble is noise. With a 0/1 checker, every wrong answer contributes zero gradient, so learning rests on a few lucky hits. Even with continuous scores, raw rewards confuse a good state with a good action. Take a two-state example (rewards 11 and 9 in \\(s_1\\); 0 and 2 in \\(s_2\\)): raw weights push the worse action in \\(s_1\\) by 9 and the better action in \\(s_2\\) by 2. Subtracting any state-only <strong>baseline</strong> \\(b(s)\\) keeps the gradient unbiased, because \\(\\mathbb{E}_a[\\nabla_\\theta \\log \\pi(a \\mid s)] = 0\\). Using the state's expected reward \\(V(s)\\) turns scores into <em>advantages</em> (subtracting 10 and 1 gives <code>[1, -1, -1, 1]</code>), cutting sample standard deviation from 5.323 to 1.155 (variance from 28.333 to 1.333)."
    },
    {
      "p": "REINFORCE also needs fresh rollouts after every step, wasting expensive generation. <strong>PPO</strong> reuses one batch across several updates by weighting each token with \\(r_t = \\pi_\\theta / \\pi_{\\theta_{\\mathrm{old}}}\\). The denominator must stay frozen under <code>torch.no_grad()</code>; differentiating through both cancels the gradient to zero at \\(r_t = 1\\). Even then, stale samples can pull the policy too far, so PPO adds one-sided <strong>clipping</strong> at \\([1-\\epsilon, 1+\\epsilon]\\): it stops rewarding further movement in the favorable direction while keeping full penalty for moving the wrong way."
    },
    {
      "p": "Across batches, a KL penalty to a frozen reference model prevents slow drift. It is estimated per token with Schulman's <strong>k3</strong> formula \\(\\pi_{\\mathrm{ref}}/\\pi_\\theta - \\log(\\pi_{\\mathrm{ref}}/\\pi_\\theta) - 1\\), which is unbiased, never negative, and low-variance while the policies stay close."
    },
    {
      "p": "PPO estimates \\(V(s)\\) with a critic network about as big as the policy, which costs memory and trains poorly when reward arrives only at the end. <strong>GRPO</strong> drops the critic: sample \\(G\\) answers per prompt and use their mean reward as the baseline. Mean-centering alone (without dividing by standard deviation) equals \\((G-1)/G\\) times the unbiased leave-one-out (<strong>RLOO</strong>) advantage. Vanilla GRPO also divides by the group standard deviation (difficulty bias, overweighting prompts that are almost always or almost never solved) and averages each answer by \\(1/|y_i|\\) (length bias, diluting penalties on long wrong answers); <strong>Dr. GRPO</strong> drops both. The price of dropping the critic is more generation, and groups where every answer ties teach nothing."
    },
    {
      "p": "When you only have preference pairs, <strong>DPO</strong> asks whether you need RL at all. Inverting the KL-regularized optimum \\(\\pi^* \\propto \\pi_{\\mathrm{ref}}\\exp(r/\\beta)\\) writes reward in terms of the policy; plugging it into Bradley-Terry cancels the unknown normalizer \\(Z(x)\\). What remains is a supervised loss on pairs needing two models and no rollouts. The price is staleness: fixed pairs fall behind the policy's current mistakes, and the margin loss can push chosen and rejected probabilities down together."
    },
    {
      "callout": "Every method here builds on one idea: compare an answer against a baseline and update without moving too far. REINFORCE, PPO, GRPO, and Dr. GRPO trade variance, memory, and generation cost against each other; DPO skips generation altogether at the cost of going off-policy.",
      "kind": "insight"
    }
  ]
});
