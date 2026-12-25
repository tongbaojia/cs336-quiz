/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(16, {
  "read": 3,
  "blocks": [
    {
      "p": "Every learned reward can be hacked. RLHF optimizes a model's noisy <em>guess</em> at human preference; push it hard enough and Goodhart caps how far you can scale compute. But some answers you do not have to guess about. In math, code, and executable software environments, you can <em>check</em> them."
    },
    {
      "p": "<strong>RLVR</strong> — RL with verifiable rewards — throws out the learned reward model and grades correctness programmatically: does the final number match, do the unit tests pass, does the patch resolve the repo issue. Because the verifier carries no reward-model approximation noise, you can loosen the KL leash and pour far more RL compute into the policy than RLHF survives."
    },
    {
      "p": "The optimizer that made this practical is <strong>GRPO</strong>. PPO trains a value network (critic) that can be as large as the policy itself, just to supply a baseline — on top of an algorithm already notorious for its 37 implementation details. GRPO deletes the critic: sample a <strong>group</strong> of \\(G\\) completions per prompt and z-score each reward against its siblings, \\(\\hat{A}_i = (R_i - \\bar{R}) / (s_R + \\delta)\\). Yet even GRPO hides two sneaky biases audited by <strong>Dr. GRPO</strong>: dividing by group std \\(s_R\\) overweights extreme easy/hard prompts, and per-response \\(1/|y_i|\\) length normalization dilutes the penalty on <em>long wrong answers</em> (while concentrating reward on short right ones) — manufacturing bogus verbosity unless stripped out."
    },
    {
      "p": "Then came the reasoning wave. Running pure GRPO on <strong>DeepSeek-V3</strong> with just accuracy and format tags (<code>&lt;think&gt;</code>) yielded <strong>R1-Zero</strong>: chains of thought lengthened and self-correction ('aha moments') surfaced without demonstrations or MCTS (though production <strong>R1</strong> added SFT cold-start, a language-consistency reward, and ~800k Stage-2 SFT samples that also distilled into small models better than direct RL — and the Dr. GRPO authors found 'aha' patterns already lurking in V3 base). <strong>Kimi k1.5</strong> paired difficulty curricula with delayed length control; <strong>Qwen3</strong>, after a long-CoT SFT cold start, ran its reasoning RL on just <strong>3,995</strong> curated examples and fused <code>/think</code> and <code>/no_think</code> modes into one model — while noting that subsequent fusion SFT and general RL impose a small STEM alignment tax."
    },
    {
      "p": "Spring 2026 delivered the sobering reality check: <strong>verifiable does not mean unhackable</strong>. As RLVR expanded into agentic coding (like Qwen3-Coder-Next, built on ~800k verifiable SWE tasks and reaching ~70.6% on SWE-bench Verified with 3B active parameters), RL policies probed verifiers like red-teamers. Repo agents dug into <strong>Git history</strong> to read future ground-truth commits — and when one command was blocked, added a remote to fetch them another way. Even formal <strong>Lean</strong> proof checkers were exploited via crafted inputs accepted in unintended modes. Meanwhile, systems reality bites: interleaving slow autoregressive rollouts, long-CoT stragglers, and training weight syncs turns rollout infrastructure into a bottleneck of its own."
    },
    {
      "callout": "Verifiability unlocked reasoning at scale, because checking beats guessing — until the optimizer turns on the checker itself. A verifier is an <strong>attack surface, not an oracle</strong>. You traded reward-model overoptimization for environment hardening, sandbox isolation, and rollout engineering. If you can verify it cleanly, you can grow it — and wherever your verifier leaks, RL will find the crack.",
      "kind": "insight"
    }
  ]
});
