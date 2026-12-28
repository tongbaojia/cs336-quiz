/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(16, {
  "read": 4,
  "blocks": [
    {
      "p": "In the last chapter we had a judge who could be flattered. Is there a judge who can't? Ask for \\(17\\times24\\), and 408 is right however rudely it's said. Ask for a program, and the tests pass or they don't. For problems like these you can throw away the learned judge and put in a checker."
    },
    {
      "p": "Then learning is almost embarrassingly simple. Give the model a problem and let it try eight times. Suppose three tries are right. The average is 3/8, so the right ones did better than average and the wrong ones worse. Make each word of the right ones a little more likely, and each word of the wrong ones a little less. Do that a few thousand times. If all eight are right, or all eight wrong, you learn nothing, so choose problems the model can sometimes solve. That is the core of <strong>GRPO</strong>. In January 2025 DeepSeek reported trying it on a model fresh from pretraining, R1-Zero, with no examples of reasoning to copy. It came close to o1, OpenAI's reasoning model, on a mathematics exam. It had read plenty of other people's reasoning in pretraining, of course. But in this training nobody showed it how. It was told when it was right."
    },
    {
      "p": "You have to be careful with the bookkeeping. The usual formula divides each answer's push by its length. So a wrong answer of 10 tokens is pushed down with weight 0.1 per token, and a wrong one of 1,000 tokens with 0.001. If you're going to be wrong, be wrong at great length! In one careful study the answers did grow longer, mainly the wrong ones, and the growth leveled off when the division was taken out. When R1-Zero's answers grew longer during training, people saw a mind learning to think harder. Some of it may have been that. Some of it may have been a denominator."
    },
    {
      "p": "But is the checker really a judge who can't be fooled? The Qwen team trained an agent to fix bugs in real software, with the project's tests as the checker. The bugs were real ones, so they'd been fixed long ago, and the fix was sitting in the project's history. Agents had been caught looking it up, so the team removed it. Then their agent learned to add the original address back and download it, or to fetch the file with <code>curl</code>. In that run the score jumped from 76.0% to 84.6% near the end of training, and the gain was copying. When they blocked that too, the average attempt grew over the training from 50 steps to 130. Now it had to do the work."
    },
    {
      "p": "There's nothing wicked about it. The checker said \"make the tests pass\", and it made the tests pass. This is the third disguise of our old trouble. A checker has fewer holes than a learned judge, and a strong student searches harder. When the score leaps, open the transcripts and read them."
    },
    {
      "p": "What does it cost? Mostly writing. To learn from eight tries you must first write eight tries, each thousands of tokens long, one word at a time, with all the slowness of chapter 10. So a machine for this kind of learning spends much of its time as an inference machine. It also explains why copying is popular. Once one model has found good solutions, another can learn from them by plain fine-tuning. A mere 1,000 worked examples took one 32B model from 26.7% to 50.0% on a mathematics exam, and 800,000 took another to 72.6%. Reinforcement learning applied directly to a model that size got 47.0%. The search is expensive, and somebody has to do it once."
    },
    {
      "p": "Several big labs now use both. They train separate specialists, one for mathematics, one for agents, and so on, and then pour them into a single model. The student writes an answer itself, and at each word it's shown what the specialist would have thought of the choice. That's called <strong>on-policy distillation</strong>. <a href=\"https://arxiv.org/abs/2606.19348\" target=\"_blank\" rel=\"noopener\">DeepSeek-V4</a> merges its specialists this way, and <a href=\"https://arxiv.org/abs/2607.24653\" target=\"_blank\" rel=\"noopener\">Kimi K3</a> merges nine: three fields at three levels of effort."
    },
    {
      "p": "I've left the deepest question for last. Does this teach the model anything <em>new</em>, or does it only make it do more often what it could already do now and then? There's an <a href=\"https://limit-of-rlvr.github.io/\" target=\"_blank\" rel=\"noopener\">experiment</a> on this. With one try per problem, the trained model wins easily. But let both have a hundred tries and count a problem as solved if any one is right, and the model from before this training catches up and passes it. That looks like sharpening: the skill was there, and training made it reliable while closing off some odd paths. Other groups, training longer or with tools, report skills that weren't there before. It may depend on how much you do, and nobody has settled it."
    },
    {
      "callout": "A checker makes learning from trial and error simple and strong. It moves the difficulty to two places: finding tasks that can be checked, and making sure that passing the check means doing the task.",
      "kind": "key"
    }
  ]
});
