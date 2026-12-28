/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(5, {
  "read": 3,
  "blocks": [
    {
      "p": "An H100 can do about 990 trillion bf16 operations per second. When it generates text for a single user, it may use 0.3% of that. The chip isn't broken, and the code may be correct. Where do the other 99.7% go?"
    },
    {
      "p": "The obvious answer is that we need a faster chip. That has been tried. In 20 years the peak FLOP/s of server chips grew about 60,000×. The bandwidth of the memory that feeds them grew about 100×. Horace He's picture explains what this does: the chip is a <strong>factory</strong>, and its main memory (HBM) is a <strong>warehouse</strong> at the end of a narrow road. A faster factory doesn't help if it is waiting for trucks."
    },
    {
      "p": "So count what the road can carry. An H100 loads 3.35 TB per second. Divide 990 by 3.35: it has to do about <strong>295 operations on every byte it loads</strong>, or it waits. This is the <strong>roofline</strong> model:"
    },
    {
      "math": "\\text{FLOP/s you can reach} = \\min(\\text{peak FLOP/s},\\ \\text{bandwidth} \\times \\text{FLOPs per byte})"
    },
    {
      "p": "Now most slow code explains itself. A 16-bit ReLU does one operation for four bytes moved, about 1,200 times too few. Generating one token for one user reads every weight, two bytes, for one multiply and one add. That is 1 operation per byte, and \\(1/295\\) is the 0.3%. Large matrix multiplications are the exception: they use each number many times, so they can keep the factory busy. This is why GPUs have tensor cores and Google's TPUs have even larger matmul units, and why models are built mostly out of matmuls."
    },
    {
      "p": "The idea that works is to <strong>move fewer bytes for the same result</strong>. Store numbers in fewer bits. Fuse several steps into one kernel, so that nothing in between goes back to the warehouse. Compute a value again when that is cheaper than fetching it. Cut large matrices into tiles that fit on the chip, and use each tile many times before letting it go."
    },
    {
      "p": "<strong>FlashAttention</strong> is the proof. Standard attention writes a large table of scores to HBM, one for every pair of tokens, only to read it back and throw it away. FlashAttention works tile by tile and never stores the table. On GPT-2 medium it does 13% <em>more</em> arithmetic, moves 9× fewer bytes, and runs 5.7× faster. The answer is the same."
    },
    {
      "p": "None of this is free. Tiles make speed depend on shape: in a simple model of an A100, a matmul of side 1,793 needs two rounds of work where 1,792 needs one. Very low precision needs a scale factor for every small group of values, which makes something as simple as a transpose awkward. And a kernel like FlashAttention had to be invented by people who knew both the math and the chip. It didn't remove the quadratic cost of attention either: twice the context is still four times the traffic."
    },
    {
      "callout": "When a kernel is slow, count the bytes before the FLOPs. If it does far fewer than a few hundred operations per byte, a faster chip won't help. Moving less will.",
      "kind": "key"
    }
  ]
});
