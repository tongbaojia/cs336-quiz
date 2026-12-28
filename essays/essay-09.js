/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(9, {
  "read": 3,
  "blocks": [
    {
      "p": "You are given 10,000 GPUs for one month. You may train one model. How big should it be?"
    },
    {
      "p": "First, what have you got? B200s at half their promised speed for thirty days give about \\(2.9\\times10^{25}\\) operations. From chapter 2, that is 6 × parameters × tokens. So it's a seesaw. You can have 100 billion parameters and read 48 trillion tokens, or a trillion parameters and read a tenth as much. A model that's too small can't hold what it reads. One that's too big hasn't read enough. Somewhere between them is the best, and you can't look for it by trying, because you have one try."
    },
    {
      "p": "What do you do in engineering when you can't afford to test the real bridge? You test small ones and see how things change with size. So train a lot of little models and plot their loss against their size, or their data, on logarithmic paper. And here nature is very kind: you get straight lines, over many factors of ten."
    },
    {
      "p": "Why should that be? One case is easy. Average \\(n\\) noisy measurements and the squared error goes down as \\(1/n\\): ten times the data, a tenth of the error. That is a straight line on log paper, with slope −1. But for language models the slope is more like −0.1. Ten times the data lowers the loss about 20%. By the same line, cutting the loss in <em>half</em> would take over a thousand times the data. Why so slow?"
    },
    {
      "p": "Here's one way to think about it. Suppose you're mapping an unknown country, and you can only find out about a spot by going there. If the country is a line, a few visits will do. If it's a square, you need many more to get the same detail, and in ten dimensions the visits are spread so thin that you need about a thousand times as many just to see twice as finely. A slope of −0.1 is what you'd get from about ten dimensions. That is a story that fits, and nobody has derived the number for language from it."
    },
    {
      "p": "Now draw a line and extend it. In 2020 a team at OpenAI did, and concluded that with ten times the compute you should make the model 5.4 times bigger and give it only 1.9 times more data. Two years later DeepMind did it again, with a model called Chinchilla, and got 3.2 and 3.2: grow both together, and use about 20 tokens for every parameter. How could two good groups disagree?"
    },
    {
      "p": "It took years to clear up, and the answer is wonderful, because it's so ordinary. Another group <a href=\"https://arxiv.org/abs/2406.19146\" target=\"_blank\" rel=\"noopener\">repeated the OpenAI experiment</a> and found that the small runs had been treated a little unfairly. Some computation in the last layer hadn't been counted, which matters only when the model is small. The warmup, the gentle start of a run, was too long for the short ones. The batch size and learning rate hadn't been tuned for each size. Each of these tilted the line a little. But the line was then extended by a factor of more than ten thousand! At the budget DeepMind had used, the tilted line from the repeat asks for 3 trillion parameters. With all three put right, it asks for 77 billion. (DeepMind had a slip of its own. One of its three fits missed its own data points.)"
    },
    {
      "p": "So let's use the 20 and answer the question. With \\(20\\) tokens per parameter, compute is \\(6\\times20\\times N^2\\), and \\(N\\) comes to about 490 billion parameters, reading 9.8 trillion tokens. There's your model."
    },
    {
      "p": "Would anybody build it? Probably not. The 20 answers one question: what gives the lowest loss for this much <em>training</em>? If millions of people are going to use the model, you'd rather have a smaller one that has read more, because you pay for its size every time somebody asks it something. Llama 3 70B read 214 tokens per parameter, and the 8B version read 1,875. And 20 belongs to a particular recipe. The team behind Kimi K3 changed the architecture and the optimizer, and so <a href=\"https://arxiv.org/abs/2607.24653\" target=\"_blank\" rel=\"noopener\">ran the whole study again</a> before choosing its size."
    },
    {
      "callout": "A small experiment can tell you about a big one if the line stays straight. Before you extend it, make sure the little models had a fair chance, because a small tilt gets multiplied by the distance.",
      "kind": "insight"
    }
  ]
});
