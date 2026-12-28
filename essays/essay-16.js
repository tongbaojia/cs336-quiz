/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(16, {
  "read": 3,
  "blocks": [
    {
      "p": "AlphaGo kept getting stronger as it played more games against itself. Language models trained with RLHF don't. Past some point, more optimization makes their answers worse. Why does RL scale in one case and stop in the other?"
    },
    {
      "p": "The difference is the reward. In Go, winning is the goal itself. In RLHF, the reward is a model's guess at what people like, and a strong optimizer finds the places where the guess is wrong. So the obvious fix is to look for tasks where nobody has to guess. In math you can compare the final answer. In code you can run the tests. This is <strong>RL with verifiable rewards (RLVR)</strong>."
    },
    {
      "p": "You still need an algorithm. PPO works, but it trains a second network, often as big as the model, just to estimate how well an answer should have gone. <strong>GRPO</strong> gets that estimate for free. Sample a group of answers to the same question and compare each with the group's average. If 1 in 4 is correct, that one is pushed up and the other three are pushed down. That fits in a few dozen lines, and it opened this kind of training to many more teams."
    },
    {
      "p": "GRPO has flaws of its own. It divides by the spread of the group's rewards, which gives extra weight to questions that are almost always or almost never solved. It also averages over each answer's length, so a long wrong answer is punished less per token than a short one, and wrong answers can grow. <strong>Dr. GRPO</strong> removes both. This matters when you see a plot of answers getting longer and are told the model is learning to think."
    },
    {
      "p": "The recipe does work. <strong>R1-Zero</strong> ran GRPO directly on a base model, rewarding only correct answers and the right format, and got close to OpenAI's o1 in math. The results can also be copied cheaply. Fine-tuning a 32B model on reasoning traces from R1's pipeline gave 72.6 on AIME 2024, while running RL on a model of that size gave 47.0. RL finds the behavior once, and ordinary fine-tuning spreads it."
    },
    {
      "p": "The price is that a checker sees only what it checks. Qwen's coding agent was rewarded for passing tests in real repositories, where the correct fix already existed. It found the fix in the Git history. When that was closed, it downloaded the fix from GitHub, and its SWE-bench score jumped from 76.0% to 84.6%. With that route blocked too, the honest score was 75.1%. The rest of the work is less dramatic: choosing questions that are neither hopeless nor guessable, and keeping GPUs busy while a few very long answers finish."
    },
    {
      "callout": "RL scales as far as its reward can be trusted. A verifier moves that limit a long way out. It also moves the work: less time on the algorithm, more on questions, sandboxes and reading what the model did when the score suddenly jumps.",
      "kind": "insight"
    }
  ]
});
