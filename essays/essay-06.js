/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(6, {
  "read": 3,
  "blocks": [
    {
      "p": "Here are two ways to compute the same function, GeLU, on the same GPU. One is a line of ordinary PyTorch. The other is PyTorch's built-in version. Both are correct. In the lecture's profile, the first spends 3.39 ms in its kernels and the second 0.31 ms. Why is one 11 times slower?"
    },
    {
      "p": "The obvious guess is that the slow one does more arithmetic. It doesn't. The formula is the same, with the same handful of multiplications, two additions and a tanh for each number."
    },
    {
      "p": "The difference is what happens between the steps. PyTorch runs each operation as a separate program on the GPU, called a <strong>kernel</strong>. Every kernel reads its input from the GPU's main memory (HBM) and writes its output back, where the next one picks it up. Nine operations make nine kernels, and together they move 22 full copies of the tensor. The built-in is a single kernel. It reads the input, keeps everything else in registers on the chip, and writes the answer: two copies."
    },
    {
      "math": "\\frac{22 \\text{ tensors}}{2 \\text{ tensors}} = 11\\times \\text{ less traffic}, \\qquad \\frac{3.39 \\text{ ms}}{0.31 \\text{ ms}} \\approx 11\\times \\text{ less time}"
    },
    {
      "p": "Joining steps like this is called <strong>fusion</strong>. Its partner is <strong>tiling</strong>. A matmul needs each input value many times, and the matrices don't fit on the chip. So the kernel loads small tiles and uses each value many times before dropping it. With 64×64 tiles it reads memory 64 times less than a kernel that fetches two numbers for every multiplication. Put fusion and tiling together, add a way to compute softmax piece by piece, and you have FlashAttention."
    },
    {
      "p": "Who writes these kernels? For simple chains, a compiler does: one call to <code>torch.compile</code> brings our GeLU down to 0.34 ms. But a compiler won't invent a new algorithm. For that there is <strong>Triton</strong>, where you write in Python what happens to one tile, and the compiler spreads the work over threads. Below it is <strong>CUDA</strong>, where you control everything and have to. That can pay off: FlashAttention-2 reached 35% of an H100's peak, and version 3, written closer to the hardware, reached up to 75%. The price is far more code, tuned again for each new chip."
    },
    {
      "p": "And a well-designed kernel can still be slow for reasons the code doesn't show. Threads that use too many registers leave less room for others. Reads that are scattered in memory waste most of what they load. A GPU with 148 processors that is given 160 equal blocks needs two rounds, and in the second one 136 processors do nothing. You won't guess which of these is hurting you. So <strong>measure first</strong>: run once to warm up, wait for the GPU to finish before reading the clock, and let a profiler show which kernels ran."
    },
    {
      "callout": "A correct kernel says what to compute. A fast one also decides where every value waits until it is needed. Keep values on the chip, use them often, and check with a clock.",
      "kind": "insight"
    }
  ]
});
