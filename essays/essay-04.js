/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(4, {
  "read": 3,
  "blocks": [
    {
      "p": "Every parameter in a dense Transformer is a parameter every token pays for. <strong>Mixture-of-Experts (MoE)</strong> tears up that contract: replace the single FFN with \\(N\\) parallel experts plus a tiny router that activates only the top \\(k\\) per token, decoupling total capacity (\\(N\\)) from per-token FLOPs (\\(k\\)). Mixtral (47B total, 13B active) opened the open-weight wave; <strong>DeepSeek-V3</strong> pushes the ratio to an extreme — <strong>671B total parameters, only 37B active</strong> (~5.5% per token) — by splitting the FFN into <strong>256 fine-grained routed experts</strong> (top-8) plus <strong>1 always-on shared expert</strong> for common knowledge, multiplying routing combinations per FLOP."
    },
    {
      "p": "The bet is simple: <strong>capacity is cheap, compute is expensive</strong>. Parameters cost memory, and memory you buy by the rack; FLOPs sit on the critical path of every forward pass. MoE spends the cheap resource to spare the expensive one — knowledge a token can look up without forcing every token to execute it."
    },
    {
      "p": "Nothing is free. Discrete top-\\(k\\) selection is non-differentiable, and left alone the router collapses onto a few favorite experts while the rest starve (RL is the principled fix; gradient variance and complexity keep it out of practice). Switch Transformer bolted on an auxiliary load-balancing loss \\(\\mathcal{L}_{\\text{bal}} = \\alpha N \\sum_i f_i P_i\\) that pushes overused experts down — at the cost of fighting your language-modeling objective. DeepSeek-V3's <strong>aux-loss-free balancing</strong> sidesteps most of that tug-of-war: add an online per-expert bias \\(b_i\\) to the routing <em>selection</em> score only (not the final gate weight), and pair it with a light sequence-wise balance term. (Numerical stability is a separate fix: compute the tiny router in fp32.)"
    },
    {
      "math": "\\mathcal{T}(x) = \\mathrm{TopK}_k\\big(s(x) + b\\big), \\qquad b_i \\leftarrow b_i + \\gamma\\,\\mathrm{sign}(\\bar{c} - c_i)"
    },
    {
      "p": "And the experts scatter across GPUs under expert parallelism. Every MoE layer ships each token to its expert's device and gathers the result back — two bandwidth-bound <strong>all-to-all</strong> collectives that stall on overloaded experts (and can trigger batch-dependent token drops). Memory never shrinks either: all \\(N\\) experts must stay resident in VRAM (offload them and you pay in latency), so a 671B MoE still demands 671B-worth of HBM. You save FLOPs, never footprint."
    },
    {
      "p": "FFN sparsity is only half the frontier. As CS336's Spring 2026 edition highlights, the same decoupling mindset now targets attention's \\(O(n^2)\\) cost and growing KV cache: <strong>linear attention</strong> drops the softmax and uses associativity to rewrite \\((QK^{\\top})V\\) as \\(Q(K^{\\top}V)\\), folding the KV history into a fixed-size recurrent state; gated recurrences like <strong>Mamba-2</strong> and <strong>Gated DeltaNet</strong> add input-dependent decay and, in DeltaNet, a write/erase gate; and <strong>DeepSeek Sparse Attention</strong> uses a cheap low-dim indexer to pick the top-\\(k\\) past tokens and attends only to those. Pure fixed-state recurrence still hurts sharp long-context retrieval, so recurrent designs at scale are mostly <strong>hybrids</strong> — interleaving linear/SSM layers with periodic full softmax attention."
    },
    {
      "callout": "MoE is a free lunch with a systems bill — and paired with linear/SSM attention hybrids, it marks the shift from uniform dense blocks to conditional, budgeted computation. Frontier labs pay the systems tax anyway: the cheapest parameter is the one you never have to run.",
      "kind": "insight"
    }
  ]
});
