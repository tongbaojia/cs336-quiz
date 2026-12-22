/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(10, {
  "read": 3,
  "blocks": [
    {
      "p": "An H100 can push ~989 TFLOP/s in BF16; while generating text it mostly sits idle, waiting on memory. That — not arithmetic — is the entire subject of inference, which splits into two phases with opposite personalities, and only one is hard."
    },
    {
      "p": "<strong>Prefill</strong> ingests the whole prompt at once: one fat matmul, just like training, compute-bound, setting <strong>time-to-first-token</strong> (TTFT). <strong>Decode</strong> then emits one token at a time, and token \\(t{+}1\\) needs token \\(t\\), so you cannot parallelize across time. Every step hauls the <em>entire</em> model from HBM for a single matrix-vector product — arithmetic intensity ~1 against an H100 roofline ridge of ~295 FLOPs/byte. Worse, batching rescues MLP intensity (\\(I \\approx B\\)), because every sequence shares the weights, but leaves decode attention stuck at \\(S/(S{+}1) < 1\\), because every sequence owns its own cache."
    },
    {
      "p": "What you actually stream is the <strong>KV cache</strong>: keys and values for every layer, KV head, and past token, stored so you avoid \\(O(T^3)\\) recomputation. For Llama 2 13B at batch 64 and 1,024 context, the KV cache alone is <strong>53.7 GB</strong> (50.0 GiB) — more than double the <strong>26.0 GB</strong> of weights, totaling 79.7 GB right at the cliff of an 80 GB H100. Decode latency is just bytes read over HBM bandwidth, so the cache — not the parameter count — sets the bill."
    },
    {
      "p": "Every lossy shortcut attacks those bytes. <strong>GQA</strong> and <strong>MQA</strong> share KV heads across queries; DeepSeek's <strong>MLA</strong> projects keys and values into a compact low-rank latent (512 dims plus 64 decoupled RoPE dims); <strong>quantization</strong> (FP8, INT4, AWQ keeping the 0.1–1% salient weights sharp) shrinks every weight read. And one <em>lossless</em> trick exploits the prefill/decode asymmetry directly: <strong>speculative decoding</strong> lets a cheap draft model guess \\(k\\) tokens, then has the target verify all \\(k\\) in one parallel compute-bound pass — modified rejection sampling guarantees the exact target distribution \\(q(x)\\) with zero quality loss."
    },
    {
      "p": "Real traffic adds a final twist: requests arrive asynchronously with ragged lengths and shared prefixes. Serving engines turn inference into an operating system. <strong>Continuous batching</strong> re-forms the batch every single decode step, evicting finished sequences immediately. <strong>PagedAttention</strong> borrows virtual-memory paging to pack KV blocks without fragmentation and share system prompts via copy-on-write. And <strong>prefill/decode disaggregation</strong> splits compute-heavy prefill and bandwidth-heavy decode onto separate worker pools so one giant prompt never stalls live generation."
    },
    {
      "callout": "Training is paid once; inference is paid on every token, forever. Summed over a model's deployed life — especially with reasoning traces and unbounded agentic rollouts — inference compute dwarfs training: frontier labs serve trillions of tokens a day (OpenAI ~8.6T/day against a 32T-token pretraining run). The phase nobody finds elegant is, in dollars, the product. It really is all about the memory.",
      "kind": "insight"
    }
  ]
});
