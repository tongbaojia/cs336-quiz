/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(10, {
  "read": 3,
  "blocks": [
    {
      "p": "An H100 can push ~989 TFLOP/s in BF16; while generating text it mostly sits idle, waiting on memory. Moving bytes, rather than doing arithmetic, governs inference, which splits into two phases with opposite bottlenecks, and only one is hard."
    },
    {
      "p": "<strong>Prefill</strong> ingests the whole prompt at once: one fat matmul, just like training, compute-bound, setting <strong>time-to-first-token</strong> (TTFT). <strong>Decode</strong> then emits one token at a time, and token \\(t{+}1\\) needs token \\(t\\), blocking parallelism across time. Every step hauls the <em>entire</em> model from HBM for a single matrix-vector product, yielding arithmetic intensity ~1 against the ~295 FLOPs/byte an H100 needs to stay busy. Worse, batching rescues MLP intensity (\\(I \\approx B\\)), because every sequence shares the weights, yet leaves MHA decode attention stuck at \\(S/(S{+}1) < 1\\) (and even under GQA with group size \\(G\\), still \\(< G\\)), because every sequence owns its own cache."
    },
    {
      "p": "Alongside the weights, what soon dominates that stream is the <strong>KV cache</strong>: keys and values for every layer, KV head, and past token, stored so you avoid \\(O(T^3)\\) recomputation. For Llama 2 13B at batch 64 and 1,024 context, the KV cache alone is <strong>53.7 GB</strong> (50.0 GiB), more than double the <strong>26.0 GB</strong> of weights, totaling 79.7 GB right at the edge of an 80 GB H100. Memory-bound decode latency scales with bytes read over HBM bandwidth, so at serving batch sizes the cache sets the bill."
    },
    {
      "p": "Every lossy shortcut attacks those bytes. <strong>GQA</strong> and <strong>MQA</strong> share KV heads across queries; DeepSeek's <strong>MLA</strong> projects keys and values into a compact 512-dim latent plus 64 decoupled RoPE dims, while DeepSeek-V4 adds sparse and compressed attention for 1M contexts; <strong>quantization</strong> (FP8, INT4, GPTQ) shrinks every weight read, with AWQ making uniform INT4 accurate by scaling up the ~0.1–1% of activation-salient weight channels and inversely scaling input activations; and structured <strong>pruning plus distillation</strong> rips out redundant structure and repairs it. One <em>lossless</em> trick exploits the prefill/decode asymmetry directly: <strong>speculative sampling</strong> lets a cheap draft model guess \\(k\\) tokens, then has the target verify all \\(k\\) in one parallel pass that reads the weights once, with modified rejection sampling guaranteeing the exact target distribution \\(q(x)\\)."
    },
    {
      "p": "Live traffic adds a final twist: requests arrive asynchronously with ragged lengths and shared prefixes. Serving engines turn inference into an operating system. <strong>Continuous batching</strong> re-forms the batch every decode step, evicting finished sequences immediately, while <strong>selective batching</strong> concatenates ragged tokens for shared MLP matmuls. <strong>PagedAttention</strong> (vLLM) borrows virtual-memory paging to pack KV blocks with almost no fragmentation and share prompts via copy-on-write, while SGLang's <strong>RadixAttention</strong> extends prefix reuse across agentic trees. Splitting compute-heavy prefill and bandwidth-heavy decode onto separate worker pools keeps a giant prompt from stalling live generation."
    },
    {
      "callout": "Training is paid once; inference is paid on every token, forever. Summed over a model's deployed life, especially with agentic traces where internal tokens grow unbounded, inference compute dwarfs training: OpenAI serves ~8.6T tokens/day against DeepSeek-V4's 32T training tokens (~11 days of equivalent compute once the backward pass is counted). The phase nobody finds elegant is, in dollars, the product. It really is all about the memory.",
      "kind": "insight"
    }
  ]
});
