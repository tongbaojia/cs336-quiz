/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(1, {
  "read": 3,
  "blocks": [
    {
      "p": "Strip the mystique and a language model is a bet about how to spend money. You have a compute budget and a data budget; accuracy is what you buy with them. The course's whole equation is <strong>accuracy = efficiency × resources</strong> — and in the modern <strong>single-epoch regime</strong>, where a frontier model sees trillions of fresh tokens once and never gets a second pass to forgive waste, every component from the tokenizer up is someone refusing to burn a FLOP."
    },
    {
      "p": "Efficiency feels optional at toy scale and turns existential at the frontier: a 2× inefficiency on a $100M run is $50M set on fire. That is the honest reading of the bitter lesson — not <em>scale is all that matters</em>, but <em>algorithms that scale are what matter</em> (algorithmic progress alone cut the compute needed for AlexNet-level ImageNet accuracy by ~44× in seven years). It is also why small models teach you <strong>mechanics</strong> and <strong>mindset</strong> that transfer cleanly, while small-scale <strong>intuitions</strong> can betray you: the attention-versus-MLP split of FLOPs shifts as you scale up, and some capabilities show up only at scale."
    },
    {
      "p": "Before the model sees a single token, you must choose its alphabet — and every obvious option is a trap. <strong>Characters</strong> (Unicode code points) saddle you with a ~150K vocabulary full of rare glyphs. <strong>Bytes</strong> (256 UTF-8 values) are clean and universal, but their compression ratio is exactly 1.0, so sequences explode — and Transformer attention cost grows as \\(O(N^2)\\) in sequence length. <strong>Words</strong> leave you with an unbounded vocabulary and an <code>UNK</code> token that quietly poisons your perplexity."
    },
    {
      "math": "\\text{compression\\_ratio} = \\frac{\\text{UTF-8 bytes}}{\\text{tokens}}"
    },
    {
      "p": "<strong>BPE</strong> refuses to decide up front. Start from the 256 raw UTF-8 bytes, split text with a pre-tokenization regex so merges never smear across word or punctuation boundaries, and repeatedly glue the most frequent adjacent pair into a new symbol. Pushing compression from 1 to ~4 bytes per token on English text shrinks sequences 4× — cutting downstream \\(O(N^2)\\) attention compute by roughly 16× — at the price of a larger embedding and softmax table (\\(|V| \\times d_{\\text{model}}\\)). It is undeniably a hack, full of quirks on whitespace, numbers, and non-English scripts; yet tokenizer-free challengers (ByT5, BLT, H-Net) have still not dethroned it at the frontier."
    },
    {
      "callout": "The tokenizer is the one component everyone wishes they could delete, and at the frontier no one has. It is the seam where elegance lost to efficiency — and the rest of the course is that same fight, run again at every layer of the stack.",
      "kind": "insight"
    }
  ]
});
