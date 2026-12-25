/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(3, {
  "read": 3,
  "blocks": [
    {
      "p": "Line up the model cards from the past few years and something strange jumps out: dozens of teams, training behind closed doors, converged on the <em>same</em> LLaMA-like decoder. Pre-norm, RMSNorm, no biases, SwiGLU, RoPE, GQA. The 2017 Transformer was quietly rebuilt part by part — and everyone landed on almost the same answer."
    },
    {
      "p": "Start with normalization, where <strong>FLOPs ≠ runtime</strong>. <strong>Pre-norm</strong> moves the norm inside each sublayer so the residual highway stays an unnormalized identity — gradients flow without attenuation, letting you raise learning rates and stabilize deep runs (even Gemma 2 and Grok's \"double norm\" stays off the residual path). <strong>RMSNorm</strong> drops mean-centering and the additive bias. In a BERT-large training profile (Ivanov et al., 2020), normalization ops — LayerNorm and softmax together — were only <strong>~0.17% of FLOPs</strong>, yet because they are bound by memory bandwidth they took <strong>~25.5% of runtime</strong>. Cutting cheap-looking memory traffic beats shaving FLOPs."
    },
    {
      "p": "The other three edits answer capacity, position, and serving physics. <strong>SwiGLU</strong> adds a third gating matrix to the FFN, shrinking hidden width from \\(4d_{\\text{model}}\\) to <strong>\\(\\frac{8}{3}d_{\\text{model}}\\)</strong> to hold parameter count constant for a small, steady gain. <strong>RoPE</strong> rotates 2-D coordinate pairs of \\(Q\\) and \\(K\\) at <em>every</em> attention layer so the inner product sees only the relative offset \\(i-j\\), with no additive cross-terms. And <strong>GQA</strong> (generalizing MQA) shares \\(G\\) KV heads across \\(H\\) query heads to cut the memory-bound decoding KV cache by \\(H/G\\times\\) — an 8× drop on LLaMA-2 70B (~10.7&nbsp;GB down to ~1.34&nbsp;GB per 4K-token sequence in bf16) with negligible quality loss."
    },
    {
      "math": "d_{\\text{ff}} = \\frac{8}{3} d_{\\text{model}}, \\qquad (R_i q)^{\\top}(R_j k) = q^{\\top} R_{j-i} k"
    },
    {
      "p": "Scale also introduces a quieter killer: <strong>exploding softmaxes</strong>. Modern runs tame logit blow-ups with <strong>QK-norm</strong> (normalizing \\(Q\\) and \\(K\\) before the attention softmax), <strong>output z-loss</strong> (penalizing \\((\\log Z)^2\\) so logits don't drift), or logit soft-capping. Meanwhile, single-epoch pretraining over trillions of tokens usually sets dropout to 0 while keeping weight decay (~0.1) — not to fight overfitting, but to regulate optimization dynamics alongside cosine learning-rate decay."
    },
    {
      "p": "Notice what justifies almost none of it: theory. On <em>why</em> SwiGLU and its GLU siblings work, Shazeer's paper offers \"no explanation\" and credits \"divine benevolence.\" Separate what is truly load-bearing — pre-norm stability, GQA's hard KV-cache win, QK-norm/z-loss — from wide, flat basins like exact \\(d_{\\text{ff}}\\) or aspect ratios (100–200), where convergence is half validation and half safe imitation."
    },
    {
      "callout": "Convergence across independent teams is strong evidence — but not a derivation. Your intuitions about what <em>should</em> work don't reliably transfer to budgets you cannot rerun. The frontier architecture isn't a theorem; it's a graveyard of ablations with the survivors left standing.",
      "kind": "insight"
    }
  ]
});
