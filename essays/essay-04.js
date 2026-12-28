/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(4, {
  "read": 3,
  "blocks": [
    {
      "p": "Every layer of a standard Transformer pays full price twice for each token. Attention compares the token with every earlier token, which takes \\(O(n^2)\\) arithmetic and a KV cache that grows with the context length \\(n\\). Then the feed-forward layer (FFN) runs every stored weight on that token. At long contexts and hundreds of billions of parameters, both bills get out of hand. How do you stop paying full price in either half?"
    },
    {
      "p": "Start with attention. Softmax sits on the whole \\(n\\times n\\) table of scores \\(QK^\\top\\), so you have to build that table. Drop softmax, and causal attention folds history into a fixed-size state \\(S_t = S_{t-1} + k_t v_t^\\top\\). Decoding then takes \\(O(1)\\) time and memory per token. You cannot simply regroup into unmasked \\(Q(K^\\top V)\\) during training, because the causal mask forbids future keys from leaking backward; instead, training stays fast on GPUs through <strong>chunkwise parallel/recurrent duality</strong>, doing parallel matrix multiplications inside each chunk and passing \\(S\\) only between chunks. Plain addition still breaks, because new writes collide with old ones. <strong>Mamba-2</strong> adds an input-dependent decay gate \\(\\gamma_t\\) to fade old state, and <strong>Gated DeltaNet</strong> adds a write gate \\(\\beta_t\\) that erases the old value along \\(k_t\\) before writing \\(v_t\\):"
    },
    {
      "math": "S_t = \\gamma_t\\big(I - \\beta_t k_t k_t^\\top\\big) S_{t-1} + \\beta_t k_t v_t^\\top, \\qquad y_t = q_t^\\top S_t"
    },
    {
      "p": "Even Gated DeltaNet hits a hard limit: a \\(d_k\\times d_v\\) state can separate at most \\(d_k\\) orthogonal keys, so exact copying and recall fade on long inputs. Today's models answer this in two ways. <strong>Hybrids</strong> mix cheap layers with periodic full attention to restore recall: Gemma 3 uses 5:1 local-to-global attention, Qwen 3.5 uses 3:1 Gated DeltaNet, and MiniMax M1 used 7:1 to cut compute to roughly 25% of DeepSeek-R1 at 100K–128K tokens (though MiniMax M2 returned to full attention after hitting multi-hop reasoning and software limits). <strong>DeepSeek Sparse Attention (DSA)</strong> skips state compression: a tiny FP8 indexer scores every past token and sends only the top \\(k = 2{,}048\\) (in DeepSeek-V3.2) to exact softmax attention. DSA adapts onto dense checkpoints, at the price of keeping the full KV cache."
    },
    {
      "p": "<strong>Mixture of Experts (MoE)</strong> makes the matching move on the FFN. Weights cost memory, which you can buy by adding GPUs, while FLOPs sit on every token's clock. Replace one wide FFN with \\(N\\) smaller experts and a small router that runs only the top \\(k\\) per token. Early coarse models like Switch (top-1) and Mixtral 8×7B (47B total, 13B active) proved the savings. Newer models split finer: <strong>DeepSeek-V3</strong> has 671B total parameters and only 37B active, using 256 routed experts (top-8) plus 1 shared expert."
    },
    {
      "p": "Left alone, top-\\(k\\) routing collapses: popular experts train faster, pull in more tokens, and starve the rest. Switch added an auxiliary balance loss, which fought the language-modeling objective, and capacity caps dropped overflow tokens. DeepSeek-V3 instead nudges top-\\(k\\) selection with an online per-expert bias \\(b_i\\) (leaving the gate weights unbiased, with only a tiny sequence-wise safeguard), keeps the small router in fp32 for stability, and pairs with dropless block-sparse kernels such as MegaBlocks:"
    },
    {
      "math": "\\mathcal{T}(x) = \\mathrm{TopK}_k\\big(s(x) + b\\big), \\qquad b_i \\leftarrow b_i + \\gamma\\,\\mathrm{sign}(\\bar{c} - c_i)"
    },
    {
      "p": "Neither half is free. Fixed-state hybrids trade recall for speed, and DSA keeps the full KV cache. MoE saves FLOPs, never HBM: all 671B weights still live in memory. Sharding experts across GPUs also adds two bandwidth-bound <strong>all-to-all</strong> exchanges per layer that wait on the slowest card, which is why designs like Nemotron 3 Super's <strong>LatentMoE</strong> compress each token's activations (from 4,096 to 1,024) before sending them."
    },
    {
      "callout": "Cheap attention and MoE apply the same idea to both halves of a block: do a small amount of work to decide what matters, and run the expensive math only there. Every lab pays the hybrid, memory, or communication cost because skipping work beats speeding it up.",
      "kind": "insight"
    }
  ]
});
