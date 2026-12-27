/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(4, {
  "read": 3,
  "blocks": [
    {
      "p": "Every layer in a dense Transformer makes two expensive promises: every token attends to every previous token (\\(O(n^2)\\) FLOPs, plus a KV cache that grows linearly with \\(n\\)), and every token executes every parameter in the FFN. At million-token contexts and trillion-parameter scales, both promises break down. Modern frontier architectures replace them with conditional, budgeted computation in both sublayers: <strong>attention alternatives</strong> for the sequence axis, and <strong>Mixture of Experts (MoE)</strong> for the parameter axis."
    },
    {
      "p": "On the attention side, the trick starts with matrix associativity. Drop the row-wise softmax in \\(\\rho(QK^\\top)V\\), and \\((QK^\\top)V\\) rewrites as \\(Q(K^\\top V)\\): the \\(n\\times n\\) score grid disappears, and the history collapses into a fixed-size recurrent state \\(S_t = S_{t-1} + k_t v_t^\\top\\) that trains in parallel on GPUs and decodes in \\(O(1)\\) per token. Plain linear attention can only add, so newer recurrences add input-dependent gates: <strong>Mamba-2</strong> decays old memory with \\(\\gamma_t = f(x_t)\\), and <strong>Gated DeltaNet</strong> adds a write/erase gate \\(\\beta_t\\) that clears what was stored along \\(k_t\\) before writing \\(v_t\\):"
    },
    {
      "math": "S_t = \\gamma_t\\big(I - \\beta_t k_t k_t^\\top\\big) S_{t-1} + \\beta_t k_t v_t^\\top, \\qquad y_t = q_t^\\top S_t"
    },
    {
      "p": "Any fixed state eventually runs out of room and loses exact retrieval, so winning recurrent designs at scale are <strong>hybrids</strong> that interleave periodic full softmax layers — MiniMax M1 at 7:1, Qwen 3.5 at 3:1, Nemotron 3 with Mamba-2. <strong>DeepSeek Sparse Attention (DSA)</strong> skips fixed-state compression altogether: a tiny FP8 indexer still scores every past token (quadratic, with negligible constants), picks the top-\\(k\\), and hands only that bounded slice to exact softmax attention — adaptable post-hoc onto a dense short-context checkpoint."
    },
    {
      "p": "MoE makes the symmetric bet on the FFN: <strong>capacity is cheap, compute is expensive</strong>. Replace one dense FFN with \\(N\\) parallel experts and a tiny router that activates only top-\\(k\\) per token, decoupling total parameters (\\(\\propto N\\)) from per-token FLOPs (\\(\\propto k\\)). Mixtral (47B total, 13B active) opened the open-weight wave; <strong>DeepSeek-V3</strong> pushes to <strong>671B total and 37B active</strong> (~5.5%) using 256 fine-grained routed experts (top-8) plus 1 always-on shared expert."
    },
    {
      "p": "Discrete top-\\(k\\) selection brings a familiar bill. Unchecked, routing collapses onto a few favorite experts while the rest starve. Switch Transformer added an auxiliary balance loss \\(\\alpha N \\sum_i f_i P_i\\), which fights the language-modeling objective; DeepSeek-V3 steers selection with an online per-expert bias \\(b_i\\) added only when picking top-\\(k\\) (paired with a light sequence-wise safeguard), leaving gate weights untouched, and runs the tiny router in fp32 for stability:"
    },
    {
      "math": "\\mathcal{T}(x) = \\mathrm{TopK}_k\\big(s(x) + b\\big), \\qquad b_i \\leftarrow b_i + \\gamma\\,\\mathrm{sign}(\\bar{c} - c_i)"
    },
    {
      "p": "Neither half is a free lunch. Fixed-state hybrids trade long-range recall against throughput; MoE saves FLOPs and never VRAM (all 671B parameters stay resident in HBM), and expert parallelism pays two bandwidth-bound <strong>all-to-all</strong> collectives per layer that stall on stragglers — motivating dropless block-sparse kernels (MegaBlocks) and activation down-projection before dispatch (Nemotron 3's LatentMoE)."
    },
    {
      "callout": "Attention alternatives and MoE are two halves of one shift: stop paying full price for every past token and every stored weight. Frontier labs pay the hybrid and systems tax anyway, because the cheapest token or parameter is the one you never have to compute.",
      "kind": "insight"
    }
  ]
});
