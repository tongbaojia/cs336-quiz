/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(18, {
  "read": 3,
  "blocks": [
    {
      "p": "Training hands you a static pile of weights; <strong>inference</strong> is the live engine that turns electricity into intelligence. Dan Fu's Spring 2026 guest lecture makes one bracing argument: frontier serving can no longer optimize a single layer in isolation. Every bottleneck leaks across the stack — from multi-node traffic routing down to individual GPU streaming multiprocessors and right back up into the model architecture itself."
    },
    {
      "p": "Start at the cluster. Production never sends an 'average request'; it sends ragged multi-turn sessions where hidden reasoning tokens, shared prefixes, and long prompts collide. Modern serving separates compute-heavy prefill from bandwidth-heavy decode via <strong>disaggregated serving</strong> and treats the KV cache like an OS memory hierarchy (hot GPU HBM, warm CPU DRAM, cold SSD). Even then, mixing cold, low-hit prefills with warm, high-hit follow-ups on the same prefill pool causes brutal head-of-line blocking — simply adding <strong>cache-aware prefill routing</strong> to split cold and warm traffic delivers <strong>up to 40% faster serving</strong> (measured by Together as sustainable QPS over an already disaggregated baseline). And at production scale, autoregression amplifies bugs unit tests never see: a single off-by-one kernel read of uninitialized GPU memory can emit one stray Chinese character, after which the model coherently finishes the entire response in Chinese."
    },
    {
      "p": "Now zoom inside one GPU. Standard operator-per-kernel execution bleeds speed to launch gaps, HBM round-trips for intermediates, and tail effects across <strong>132 H100 SMs</strong> (148 on B200). A persistent <strong>megakernel</strong> (built with ThunderKittens) treats the GPU itself like a distributed system of SMs: one fused kernel schedules sub-operator tasks dynamically, loading the KV cache while Q/K/V projections and RoPE are still running and prefetching output weights before attention finishes. The payoff is near hardware speed of light: <strong>30–70% speedups</strong> on attention inference kernels and <strong>72% H100 memory-bandwidth utilization</strong> on decode in the talk (78% in the original Llama-1B blog post)."
    },
    {
      "p": "Speed of light is never free. Megakernels trade generality for raw efficiency at a sobering engineering cost: one talented kernel engineer working for <strong>an entire year</strong> covers roughly <strong>1 hardware generation, 2–3 models, and batch sizes 1–16</strong> — step to batch size 17 and you start over. And even if you fuse NCCL collectives straight into a megakernel, you are often still bounded by the latency of the collective itself. Knowing when <em>not</em> to write a full-model megakernel — or when to fuse just one hot layer like an MoE block — is half the craft."
    },
    {
      "p": "When schedulers and kernels hit silicon ceilings, you change the model itself. <strong>Parcae</strong> attacks the weight footprint by stabilizing <strong>looped transformers</strong> — reapplying a shared block \\(T\\) times to add recurrence \\(T\\) as a third scaling axis alongside parameters \\(N\\) and data \\(D\\) (roughly \\(C_{\\mathrm{train}} \\propto NDT\\) when most parameters sit in the loop). Naive looping often blows up under normal learning rates; Parcae writes the loop as \\(h_{t+1} = Ah_t + Bx + R(h_t, x)\\), drops the nonlinear \\(R\\) to analyze stability, and parameterizes \\(A\\) so its <strong>spectral radius</strong> \\(\\rho(A) = \\max_j |\\lambda_j(A)|\\) stays below 1 and powers \\(A^T\\) stay tame. Decoupling effective depth from unique parameter count can buy outsized inference wins: fewer weights to store, more HBM headroom for KV cache, fewer GPUs, and less cross-GPU communication."
    },
    {
      "callout": "Full-stack inference is the refusal to respect org-chart boundaries. Cluster routing eliminates traffic interference, persistent megakernels wring bandwidth out of every SM, and recurrent architectures like Parcae rewrite the memory footprint before a single kernel launches. Hardware, kernels, schedulers, and model weights are one coupled machine — optimize any one layer blind to the others, and the rest of the stack will hand you the bill.",
      "kind": "insight"
    }
  ]
});
