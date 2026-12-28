/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(3, {
  "read": 3,
  "blocks": [
    {
      "p": "Dozens of teams train language models with their own data, code and hardware. Open up their models and you find nearly the same block: norms kept off the residual path, <strong>RMSNorm</strong>, a gated feed-forward layer (SwiGLU), rotary positions, and keys and values shared among heads. Why did they all end up there?"
    },
    {
      "p": "The obvious answer is that somebody worked out the best design. Nobody did. When Noam Shazeer tested gated feed-forward layers in 2020, he measured a small gain, had no explanation for it, and credited “divine benevolence”. Perhaps, then, each team tried every option and kept the one with the lowest loss? For many options the loss hardly moves. A feed-forward layer can be 1 to 10 times as wide as the model and do almost equally well. A loss curve alone can't make everyone agree."
    },
    {
      "p": "A better question is what breaks when the model grows. Start with depth. The 2017 Transformer normalized the stream after every sublayer (<strong>post-norm</strong>). That kept its size fixed, but it put a norm on the one path that gradients could otherwise travel untouched. In a simple model of training's first step, each norm on that path cuts the gradient to 0.71 of its size, and after the 24 sublayers of a 12-layer model 1/4,096 is left. <strong>Pre-norm</strong> moves the norm onto the branch and leaves the path alone. In one study post-norm gave the better model in 7 of the 8 settings where it trained at all, but in 7 others it diverged. If you can afford only one run, you take the design that finishes."
    },
    {
      "p": "Next comes memory. A GPU multiplies numbers much faster than it can load them, so counting operations misleads. In a profile of BERT training, normalization and softmax did 0.17% of the arithmetic and took 25.5% of the time. RMSNorm loads and computes less than LayerNorm, and the model is just as good. Generating text has the same problem on a larger scale: for each new token the model rereads the keys and values of all earlier ones. With <strong>GQA</strong>, 8 query heads in Llama 2 70B share one key head and one value head. A conversation of 4,096 tokens then takes 1.34 GB of cache instead of 10.7 GB, and in tests quality hardly changes."
    },
    {
      "p": "Positions are the one part with a short proof. Adding a position vector to a word's vector makes the attention score depend on where the words stand in the text, when it mostly matters how far apart they are. <strong>RoPE</strong> turns queries and keys by an angle proportional to their position. Turning both by the same extra angle changes nothing, so only the distance is left:"
    },
    {
      "math": "(R_i q)^{\\top}(R_j k) = q^{\\top} R_{j-i} k"
    },
    {
      "p": "Every fix has a price. Without a norm on the path, the stream grows with depth, so models need a final norm, and some also normalize what each sublayer writes. RoPE meets angles it never saw once the text is longer than in training, so long-context models have to adjust it. And longer runs exposed a new weak spot, the attention softmax, where one very large score can upset training. The popular fix is again a norm, this time on the queries and keys (<strong>QK-norm</strong>)."
    },
    {
      "callout": "Read the standard block as a list of repairs. Where a part fixes something that breaks at scale, keep it until you have a better fix. Where the loss is flat, as with exact widths and head counts, the shared value is mostly habit: teams copy a model that is known to train, because testing every choice at full size costs too much.",
      "kind": "insight"
    }
  ]
});
