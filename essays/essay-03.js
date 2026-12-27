/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(3, {
  "read": 3,
  "blocks": [
    {
      "p": "Line up the dense model cards from the past few years and one pattern jumps out: dozens of teams, training independently on different stacks, converged on the <em>same</em> LLaMA-like decoder. Pre-norm, RMSNorm, no biases, SwiGLU, RoPE, and GQA rebuilt the 2017 Transformer piece by piece, joined more recently by two clear trends: <strong>QK-norm</strong> and <strong>hybrid attention</strong>."
    },
    {
      "p": "Start with normalization, where <strong>FLOPs &ne; runtime</strong>. <strong>Pre-norm</strong> moves the norm onto the sublayer branch so the residual stream stays an unnormalized identity, letting gradients reach early layers without attenuation and allowing larger learning rates. Even newer variants such as Grok and Gemma 2's double norm, \\(x + \\mathrm{Norm}(F(\\mathrm{Norm}(x)))\\), and OLMo 2 and 3's post-sublayer norm, \\(x + \\mathrm{Norm}(F(x))\\), keep the residual path untouched. <strong>RMSNorm</strong> drops mean-centering and the additive bias. In a BERT-large training profile (Ivanov et al., 2020), normalization ops (LayerNorm and softmax together) took only <strong>0.17% of FLOPs</strong> yet consumed <strong>25.5% of runtime</strong> because they are memory-bandwidth-bound. Cutting data movement beats shaving FLOPs."
    },
    {
      "p": "The next three changes address capacity, position, and inference memory. <strong>SwiGLU</strong> and <strong>GeGLU</strong> add a third gating matrix to the FFN, shrinking hidden width from \\(4d_{\\text{model}}\\) to <strong>\\(\\frac{8}{3}d_{\\text{model}}\\)</strong> at equal parameter count for a small, consistent gain. <strong>RoPE</strong> rotates 2-D coordinate pairs of \\(Q\\) and \\(K\\) in <em>every</em> attention layer so scores depend only on the offset \\(i - j\\), with no additive cross-terms; newer global layers sometimes rotate only the fastest pairs (Gemma 4's p-RoPE) or drop positions altogether (Command A's NoPE). <strong>GQA</strong> shares \\(G\\) KV heads across \\(H\\) query heads to cut the decoding KV cache by \\(H/G\\times\\) (an 8&times; drop on LLaMA-2 70B, from 10.7&nbsp;GB to 1.34&nbsp;GB per 4K-token sequence in bf16). Interleaving local sliding-window or linear layers with periodic full attention (OLMo 3, Command A, Gemma 4, Qwen 3.5) cuts it further: OLMo 3 shrinks its 65,536-token cache by another 3.4&times;."
    },
    {
      "math": "d_{\\text{ff}} = \\frac{8}{3} d_{\\text{model}}, \\qquad (R_i q)^{\\top}(R_j k) = q^{\\top} R_{j-i} k"
    },
    {
      "p": "Scale also exposes a specific failure mode: <strong>exploding softmaxes</strong>. Modern runs stabilize the output softmax with <strong>z-loss</strong>, adding \\(\\alpha\\log^2 Z\\) so shift-invariant logits cannot drift, and stabilize the attention softmax with <strong>QK-norm</strong>. In Rybakov et al. (2024), both QK-norm and logit soft-capping survived higher learning rates, yet only QK-norm also lowered perplexity (11.19 down to 10.84), which is why Gemma 3 replaced Gemma 2's attention cap with QK-norm. Meanwhile, single-epoch pretraining over trillions of tokens drops dropout to 0 while keeping weight decay (~0.1), because weight decay interacts with cosine learning-rate decay to reach a lower training loss (Andriushchenko et al., 2023)."
    },
    {
      "p": "Very little of this comes from theory. On <em>why</em> gated FFNs work, Shazeer's paper offers \"no explanation\" and credits \"divine benevolence.\" Separate the load-bearing choices (clean residual paths, GQA and hybrid KV-cache savings, QK-norm and z-loss) from wide, flat basins such as exact \\(d_{\\text{ff}}\\) ratios (1&times; to 10&times;) or aspect ratios (100 to 200), where teams copy defaults because systems constraints and safe habits dominate."
    },
    {
      "callout": "Convergence across independent teams is strong evidence, though far from a derivation. Intuitions formed at small scale rarely transfer directly to runs you cannot afford to repeat. The standard decoder is an ablation record with the survivors left standing.",
      "kind": "insight"
    }
  ]
});
