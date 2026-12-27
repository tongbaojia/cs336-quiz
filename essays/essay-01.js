/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(1, {
  "read": 3,
  "blocks": [
    {
      "p": "Strip the mystique and a language model is a bet about how to spend money. You have a compute budget and a data budget; accuracy is what you buy with them. The course's whole equation is <strong>accuracy = efficiency × resources</strong>. The models have changed what they are, from something you fine-tuned in 2018 to agents that work on their own in 2026, but the equation has not. There is still more text than anyone can afford to train on, so every component from the tokenizer up is someone refusing to burn a FLOP."
    },
    {
      "p": "Efficiency feels optional at toy scale and turns existential at the frontier: a 2× inefficiency on a $100M run is $50M set on fire. That is the honest reading of the bitter lesson: <em>algorithms that scale are what matter</em> (algorithmic progress alone cut the compute needed for AlexNet-level ImageNet accuracy by ~44× in seven years). It is also why small models teach you <strong>mechanics</strong> and <strong>mindset</strong> that transfer cleanly, while small-scale <strong>intuitions</strong> can betray you: in Meta's OPT family, attention takes half of the FLOPs at 760M parameters and a fifth at 175B, and some capabilities show up only at scale."
    },
    {
      "p": "Before the model sees a single token, you must choose its alphabet, and every obvious option is a trap. <strong>Characters</strong> (Unicode code points) saddle you with a ~150K vocabulary full of rare glyphs. <strong>Bytes</strong> (256 UTF-8 values) are clean and universal, but their compression ratio is exactly 1.0, so sequences explode, and attention cost grows as \\(O(N^2)\\) in sequence length. <strong>Words</strong> leave you with an unbounded vocabulary and an <code>UNK</code> token that quietly poisons your perplexity."
    },
    {
      "math": "\\text{compression\\_ratio} = \\frac{\\text{UTF-8 bytes}}{\\text{tokens}}"
    },
    {
      "p": "<strong>BPE</strong> refuses to decide up front. Start from the 256 raw bytes and repeatedly glue the most frequent adjacent pair into a new symbol. On <code>the cat in the hat</code>, three merges learn <code>th</code>, <code>the</code> and <code>the␣</code>, and 18 tokens become 12. On English text at full scale you get about 4 bytes per token: sequences 4× shorter, attention scores 16× fewer, at the price of a larger embedding and softmax table (\\(|V| \\times d_{\\text{model}}\\)). It is a hack, with quirks on whitespace, numbers and non-English scripts, and tokenizer-free challengers (ByT5, BLT, H-Net) have not yet been scaled to the frontier. Whatever replaces it must keep what it gets right: the model works on chunks, and the chunks vary in size, so the common word costs one step and the rare one gets more thought."
    },
    {
      "callout": "The tokenizer is the one component everyone wishes they could delete, and at the frontier no one has. It is the seam where elegance lost to efficiency, and the rest of the course is that same fight, run again at every layer of the stack.",
      "kind": "insight"
    }
  ]
});
