/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(11, {
  "read": 4,
  "blocks": [
    {
      "p": "Now you know how big your model should be. Somebody asks: what learning rate? How do you find out for a run you can only do once?"
    },
    {
      "p": "You could find the best setting on a small model and use that. Let's see if that is safe. Take the simplest piece of a network: \\(n\\) inputs, each multiplied by a weight, all added up. The optimizer (Adam, say) moves each weight by about \\(\\eta\\), the learning rate, in whichever direction helps. All the nudges help, so they add up, and the output moves by about"
    },
    {
      "math": "\\Delta \\approx \\eta \\times n"
    },
    {
      "p": "when the inputs are about 1 in size. The output is about 1 in size too, at any width. With \\(\\eta=0.001\\) and a width of 256, it shifts by 0.26. A gentle correction. With the same setting and a width of 4,096, it shifts by 4, several times its own size. Nothing about the learning rate changed; there were simply more hands pushing in the same direction. So for these layers, the learning rate should go down as the width goes up, in proportion. Work that out for every layer and you have a recipe called <strong>μP</strong>. In one test, going from width 128 to 2,048, the best setting under the ordinary recipe fell 16-fold. Under μP it stayed put."
    },
    {
      "p": "It would be nice if the story ended there. The other way is to give up on theory, do a few thousand small runs, and fit a formula to how the best setting drifts. When one group in 2026 <a href=\"https://arxiv.org/abs/2601.05049\" target=\"_blank\" rel=\"noopener\">tried both</a> on mixture-of-experts models, the fitted formula did better, even with μP extended to cover depth and weight decay. The argument is right about the thing it describes. But the group's guess is that newer models have normalization inside that already softens those jolts, which leaves μP less to fix. You can find out where you stand without paying for the big run: try the recipe at one size in between and see if it still holds."
    },
    {
      "p": "The next knob is the schedule. You start with big steps and must end with small ones. The usual way is to follow a cosine curve down to near zero at the end, which means you have to know when the end is. That's awkward for experiments: to know what you'd get with 10, 20, 30, and 40 billion tokens, you need four separate runs, 100 billion tokens in all. Another schedule holds the rate steady and drops it only in the last tenth. Then you do one long run and branch off a short landing wherever you like: 46 billion tokens for the same four answers. This is called WSD, for warmup, stable, decay, and it made scaling studies much cheaper."
    },
    {
      "p": "Which one gives the better model? For some years the answer was \"about the same\". Then the Kimi K3 team <a href=\"https://arxiv.org/abs/2607.24653\" target=\"_blank\" rel=\"noopener\">tuned each separately</a>, found that the two want quite different learning rates, and that cosine consistently won. So they went back to cosine. Perhaps some of the older comparisons used a setting that suited one side. It's an easy mistake to make, and you might keep it in mind for the next knob."
    },
    {
      "p": "That one is the optimizer. Adam treats each weight as if it had nothing to do with its neighbors. But the weights form matrices, and a newer method called <strong>Muon</strong> treats the update as a matrix and evens it out, so a few strong directions don't drown the rest. Kimi, GLM, and DeepSeek all now train their largest models with it, and say it converges faster. How much faster? In one careful comparison the advantage was 1.4 times on a small model and 1.1 times on one about ten times bigger, where a well-tuned relative of Adam did as well. At the giant sizes, I know of no one who has published the same run done both ways. I don't blame them, at that price. But you should know that it's missing."
    },
    {
      "p": "The last correction is about what you're trying to minimize. If the model will be used, count the using too: about \\(6ND\\) operations to train and \\(2N\\) for every token served. One small experiment shows the trade. A model with 36 million parameters matched one of 170 million, after about four times as much training compute. It's about five times cheaper to run, and it pays back the extra training once you serve about 11 tokens for each token the larger one trained on. For a popular model that's soon. So the models people actually use tend to be smaller and better read than Chinchilla would advise."
    },
    {
      "p": "And what if you run out of things to read? You can read the same thing again. Up to four times is nearly as good as new. By about the sixteenth, a further pass is worth less than half a fresh one."
    },
    {
      "callout": "An argument from first principles tells you which way a knob should turn. A comparison is only fair if both sides were tuned. Whichever you rely on, test your guess at a size between the small runs and the big one.",
      "kind": "key"
    }
  ]
});
