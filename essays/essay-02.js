/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(2, {
  "read": 3,
  "blocks": [
    {
      "p": "A frontier training run sounds like it needs a supercomputer to forecast. It needs a napkin. A handful of constants govern the cost of everything, and the only operation that matters for FLOPs is the matmul. Multiplying \\(A_{m\\times k}\\) by \\(B_{k\\times n}\\) costs \\(2mnk\\) FLOPs (one multiply, one add). Chain it through a network of \\(N\\) parameters over \\(D\\) tokens: forward is \\(2ND\\), and backward is <em>two</em> matmuls per weight (the weight gradient and the relayed input gradient) for \\(4ND\\)."
    },
    {
      "math": "C_{\\text{train}} \\approx 6ND, \\qquad C_{\\text{infer}} \\approx 2N\\text{ FLOPs/token}"
    },
    {
      "p": "Add them and you get the <strong>rule of six</strong>: \\(6ND\\) to train, \\(2N\\) per token to serve (forward-only, a third the cost). Turning FLOPs into wall-clock time is one division — \\(6ND / (n_{\\text{gpu}} \\times \\text{peak} \\times \\text{MFU})\\) — with two traps. First, read the dense spec: an H100's dense bf16 peak is <strong>989.5 TFLOP/s</strong>, half the 1,979 TFLOP/s 2:4 sparse headline. Second, memory bandwidth caps MFU. The hardware's roofline ridge sits at \\(989.5\\text{ TFLOP/s} / 3.35\\text{ TB/s} \\approx \\mathbf{295\\text{ FLOP/byte}}\\), and a kernel that does only \\(I\\) FLOPs per byte moved cannot exceed \\(I/295\\) of peak. Elementwise ops (ReLU at 0.25) and mat-vecs (1.0) stall on memory; only large matmuls (\\(\\approx 341\\) FLOP/byte at \\(n=1024\\)) keep the tensor cores fed. That is why an MFU of 0.5 already counts as good."
    },
    {
      "p": "Memory is a second, equally fixed tax. Mixed precision keeps weights, gradients and activations in bf16, which has fp32's 8-bit exponent, so a tiny gradient like \\(10^{-8}\\) doesn't underflow as it would in fp16. That halves them and buys ~15× fp32's peak throughput (989.5 vs 67 TFLOP/s). The optimizer's running averages stay in fp32, because rounding errors there pile up over many steps. AdamW therefore costs <strong>12 bytes/param</strong>: 2 for the weight, 2 for its gradient, 8 for two moments. Eight 80&nbsp;GB H100s, with that state sharded evenly across them, top out at <strong>53B parameters</strong> before storing a single activation. Many recipes also keep an fp32 master copy of the weights so small updates don't round away. That makes 16 bytes/param and a ceiling of <strong>40B</strong>."
    },
    {
      "p": "And activations scale with batch size, sequence length, and depth \\(L\\). Two escapes keep you under the memory ceiling. <strong>Gradient accumulation</strong> splits the batch into micro-batches, runs them one after another and adds up their gradients before a single optimizer step. Four micro-batches hold a quarter of the activations at a time, for the same FLOPs and the same update. <strong>Activation checkpointing</strong> discards intermediate activations during forward and recomputes them during backward: checkpointing every \\(\\sqrt{L}\\) layers slashes activation memory from \\(O(L)\\) to <strong>\\(O(\\sqrt{L})\\)</strong> for at most one extra forward pass, nudging training compute from \\(6ND\\) toward \\(8ND\\)."
    },
    {
      "callout": "Now the napkin pays off: a 70B model on 15T tokens is \\(6\\cdot 70\\text{e}9\\cdot 15\\text{e}12 = 6.3\\times 10^{24}\\) FLOPs — about <strong>144 days</strong> on 1,024 H100s at 0.5 MFU (dense 989.5 TFLOP/s). You just scoped a frontier run on a napkin: two laws, one 295 FLOP/byte ridge, and two divisions.",
      "kind": "insight"
    }
  ]
});
