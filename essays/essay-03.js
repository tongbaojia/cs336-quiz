/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(3, {
  "read": 3,
  "blocks": [
    {
      "p": "Take a number and multiply it by 0.9, eighty times. You get 0.0002. Now multiply by 1.1 instead, eighty times. You get about 2,000. That small exercise explains more of the modern Transformer than any diagram."
    },
    {
      "p": "A big model has something like eighty layers, and a learning signal has to come back through all of them. If each layer shrinks it by a tenth, the first layer hears nothing. If each layer grows it by a tenth, it hears a scream. You could try to tune every layer to exactly 1.0 and keep it there for the whole run. Or you could do something cleverer: run a straight wire from top to bottom, and let each layer <em>add</em> its contribution to the wire instead of replacing what's on it."
    },
    {
      "math": "x_{l+1} = x_l + f(x_l)"
    },
    {
      "p": "Now the signal has a path that multiplies it by exactly 1 every time. This is the residual connection, and it is the backbone of the whole design."
    },
    {
      "p": "Once you see the wire, you can judge the rest of the block by asking what it does to the wire. The original Transformer of 2017 put a normalization <em>on</em> it, after every layer. Normalization is a volume control: it sets the numbers back to a standard size. But on the wire it touches the signal at every layer, and we are back to our exercise. In one study of six-layer models at the start of training, the gradient at the first layer came out under 0.1 while the last layer's was about 1.25. Move the volume control onto the branch, so each layer normalizes only what it reads, and all six layers sit near 0.2. That is pre-norm."
    },
    {
      "p": "People did not get the first version wrong out of carelessness. In a set of small translation experiments, the old arrangement gave slightly <em>better</em> models in 7 of the 8 cases where it trained at all. The trouble is that it blew up in 7 of 15. If a run costs you an afternoon, you try again. If it costs millions of dollars, you take the one that doesn't blow up."
    },
    {
      "p": "Several other parts turn out to be plumbing of the same sort. RMSNorm is a volume control with fewer moves. That matters because in one profile of an older model, normalization (softmax included) was 0.17% of the arithmetic and 25% of the time: it waits on memory. QK-norm puts a volume control inside attention, where two vectors that have grown too large can make the model stare at a single word."
    },
    {
      "p": "One part is worth it for the idea alone. How should the model know where a word is? You could stamp each word with its position. But what matters is usually how far apart two words are, and \"3 and 5\" should look just like \"103 and 105\". So inside attention, turn each word's vector like the hand of a clock, 30 degrees per position, say. Word 3 turns by 90° and word 5 by 150°, which is 60° more. Word 103 and word 105 have gone around many times, and the difference is 60° again. Attention scores two vectors by their lengths and the angle between them. Turning changes no lengths, so the score sees the distance and never the address. That is RoPE. Real models use many clocks at different speeds, so that far-apart words don't get confused with near ones."
    },
    {
      "p": "How do we know all these choices are the best ones? We don't. Around 2023 one good open model, LLaMA, was published with its recipe, and a great many teams started from it. When ten models agree, some of that is evidence and some of it is copying, and from outside you can't tell which is which."
    },
    {
      "p": "And lately even the wire is up for discussion. If one is good, why not several? DeepSeek-V4 runs <a href=\"https://arxiv.org/abs/2606.19348\" target=\"_blank\" rel=\"noopener\">parallel wires</a> that mix at each layer, with the mixing arranged so that it can never amplify; you will recognize the exercise from the first paragraph. Kimi K3 lets a layer <a href=\"https://arxiv.org/abs/2607.24653\" target=\"_blank\" rel=\"noopener\">choose which earlier layers</a> to listen to. Both teams report gains. The DeepSeek team also needed two extra tricks to keep training stable, and their report says of them that the \"underlying principles remain insufficiently understood.\" That is what an honest report looks like when a field is still moving."
    },
    {
      "callout": "For each part of the block, ask what it does to a signal that has to survive eighty layers. The parts nearly everyone kept leave the wire alone.",
      "kind": "insight"
    }
  ]
});
