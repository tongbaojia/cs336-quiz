/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(11, {
  "read": 3,
  "blocks": [
    {
      "p": "Chinchilla tells you how large a model to train and on how many tokens. You still have to choose a learning rate, a batch size, and an optimizer, and you can afford the big run only once. How do you choose settings for a run you can't rehearse?"
    },
    {
      "p": "The obvious answer is to tune a small model and copy its settings. That fails because the best settings move with size. With Adam, each weight moves by about the learning rate at every step, and in a layer 16 times wider those moves can add up to a change 16 times larger. A rate that suits the small model can wreck the big one. Even extrapolating a trend can fail. The team behind the Delphi models fitted neat curves up to \\(3\\times10^{20}\\) FLOPs, and the same recipe diverged at \\(10^{23}\\)."
    },
    {
      "p": "What works is to run many small experiments, use them to handle the drift, and test the forecast at a larger size before the final run. The first need is cheap experiments. A cosine schedule is planned around its end point, so every token budget needs its own run. <strong>WSD</strong> (warmup–stable–decay) keeps the learning rate constant and lowers it only in the last 10% or so. One long run can then serve every budget: save checkpoints along the way and finish each with a short decay. For five budgets from 20B to 100B tokens, the bill falls from 300B tokens to 120B."
    },
    {
      "p": "The second need is a rule for the drift, and there are two. <strong>μP</strong> rescales the initialization and the learning rate of each layer with width, so the best base rate stays put and you tune it once on a small model. The alternative is to let it move and fit the trend, as DeepSeek and StepFun did. μP needs changes to the model code, and its basic form covers only width. Fitted laws need a grid of small runs, and they hold only for the setup they came from. StepFun's law says the learning rate should <em>rise</em> with more data, because its batch size grows too. Another group kept the batch fixed and found that it should <em>fall</em>."
    },
    {
      "p": "Optimizers need the same caution. <strong>Muon</strong> balances the strong and weak directions of each weight matrix's update, at close to Adam's cost per step. In one careful comparison it needed about 1.4 times fewer tokens than AdamW at 130M parameters, but only about 1.1 times fewer at 1.2B. Kimi K2 later trained a 1T-parameter model with a modified Muon, which shows that it can work at that size. Nobody ran AdamW alongside, so the gain there is unknown."
    },
    {
      "p": "All these methods aim at the lowest loss for a given training budget, and that may be the wrong goal. If you will serve the model heavily, a smaller model trained for longer costs less overall. Llama 3 8B saw 1,875 tokens per parameter, about 94 times Chinchilla's 20. And if fresh data runs out, about four passes over it are nearly as good as new data, but later passes are worth less and less."
    },
    {
      "callout": "Settings don't copy from small to large, but their trends can be measured. Sweep cheaply, handle the drift with μP or a fitted law, and test the forecast at a size between your experiments and the real run. The price is that every law carries the schedule, batch rule, data, and goal it was fitted with. Change one of them and you have to check again.",
      "kind": "insight"
    }
  ]
});
