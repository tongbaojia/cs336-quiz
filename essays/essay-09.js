/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(9, {
  "read": 3,
  "blocks": [
    {
      "p": "You have 10,000 B200s for a month, enough for one full-size training run. How many parameters should the model have, and how many tokens should it read? The obvious way is to try a few combinations and keep the best. But each try at full size costs the whole month."
    },
    {
      "p": "So people train small models and look for a pattern, and there is a very regular one. Part of the loss can never be removed, because text is partly unpredictable. The rest shrinks by the same percentage each time you multiply the data, the parameters, or the compute by ten. On log–log axes that is a straight line, and you can extend a straight line to sizes you never trained. You do have to subtract the unavoidable part, the floor \\(L_{\\infty}\\), or the line will promise losses no model can reach."
    },
    {
      "math": "L(X) = L_{\\infty} + \\left(\\frac{X_0}{X}\\right)^{\\alpha}, \\qquad C \\approx 6ND"
    },
    {
      "p": "The second formula is the budget. Compute \\(C\\) is about six times parameters \\(N\\) times tokens \\(D\\), so if you double the model you must halve its reading. In 2022 the <strong>Chinchilla</strong> paper found the balance this way: fix a small budget and train several model sizes that each spend exactly that much. The smallest models lack capacity and the largest barely see any data, so the loss traces a U, and its bottom is the best size. Repeat at a few larger budgets and draw a line through the bottoms. This is the <strong>IsoFLOP</strong> method. Its answer was to grow model and data together, at about 20 tokens per parameter."
    },
    {
      "p": "Two years earlier, <strong>Kaplan et al.</strong> had also fit lines to small runs and concluded that most new compute should go into a bigger model. GPT-3, from the same year, read fewer than 2 tokens per parameter. What went wrong? In 2024, <strong>Porian et al.</strong> repeated the experiment and found that the small runs had been slightly unfair. The output layer's compute was left out. The learning-rate warmup was too long for the shortest runs. Batch size and learning rate were not tuned for each size. Each error tilts the line a little. But the line was being extended by more than four orders of magnitude, and at that distance the tilt decides whether you build a model with 3 trillion parameters or one with 77 billion."
    },
    {
      "p": "There is a second price: a fit answers only the question you asked. Chinchilla asked for the lowest loss per unit of <em>training</em> compute, as if serving were free. A popular model answers users for months, and a smaller one is cheaper on every token. So labs choose a smaller model and train it far past the Chinchilla point. Llama 3 70B read about 214 tokens per parameter, over ten times Chinchilla's ratio. The line also belongs to the recipe you measured. If you repeat data many times, change the architecture, or care about a benchmark score instead of loss, you have to measure again."
    },
    {
      "callout": "A scaling law does not make the big run any cheaper. It lets you make your mistakes on small runs, as long as you set those up as carefully as the big one.",
      "kind": "insight"
    }
  ]
});
