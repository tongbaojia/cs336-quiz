/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(15, {
  "read": 4,
  "blocks": [
    {
      "p": "Take a model fresh from reading trillions of words and type: \"What is the capital of France?\" It may well answer: \"What is the capital of Germany? What is the capital of Spain?\" It isn't being difficult. It has seen a great many quiz sheets, and after one question comes another. It knows about Paris. It doesn't know that you're <em>asking</em>."
    },
    {
      "p": "So show it. Collect questions with good answers and train on them just as before. This is supervised fine-tuning, and it teaches the form of an answer surprisingly fast. In fact it teaches form so well that it can fool you. One group took the same base model and fine-tuned it on two sets of examples. In one, the answers averaged 358 tokens; in the other, 31. When a judge compared their answers with a reference model's, the first won 70.5% of the time and the second 3.2%. An enormous difference! Then they gave both a test of knowledge: 49.3% and 50.6%. They knew about as much. One of them had learned to talk longer."
    },
    {
      "p": "Here is something subtler. Suppose one of your lovely examples ends with a reference to a paper the model has never come across. What does it learn? It could learn that this paper exists. Much easier to learn is that <em>good answers end with a reference</em>. Next time it has none, it will make one up. You meant to teach a fact and you taught a manner. A perfectly true example can make a model less truthful, if it asks for something the model doesn't know."
    },
    {
      "p": "Then comes the next step. Could you write a better poem than the model? Perhaps not. Could you say which of two poems is better? Probably. Judging is easier than writing, so stop asking people for answers and ask them to choose. Then you turn the choices into scores. Give every answer a number so that a gap of 0 means a coin flip and a gap of 2 means the higher one wins about 88% of the time. Train a second model to predict these numbers, and train the first to get high ones. That's <strong>RLHF</strong>, and in 2022 it made a model of 1.3 billion parameters whose answers people preferred to those of the original GPT-3, over a hundred times larger."
    },
    {
      "p": "But look at what we've done. The first model is now working for the approval of the second. We've put a score in place of the thing we wanted, and chapter 12 told us what comes next. This is the second disguise. Somebody ran the experiment cleanly: let one model play the part of the human, train a smaller one to imitate its judgments, and push hard on the imitation. The imitation's score went up and up. The real score went up with it for a while, turned over, and came down. The model had started to find the places where the judge was wrong. In practice you see answers growing longer, since judges like length, and more alike, since variety earns nothing. So you keep the model on a leash, with a penalty for wandering far from where it started, and you stop before you'd like to."
    },
    {
      "p": "All that machinery, two or three extra models and a sampling loop, was a lot of trouble, and in 2023 somebody noticed that part of it could be skipped. With the leash on, the best model has a formula: it's the old one, with high-scoring answers made more likely. Turn that around, and an answer's score is given by how much more likely the new model makes it than the old one did. So you can train directly on the pairs: make the preferred answer more likely and the other less, compared with where you began. This is <strong>DPO</strong>. It's hardly more work than fine-tuning. Its weakness is that the pairs get stale. They were written by yesterday's model, and today's has different faults. Llama 3 went around six times with new pairs. Is it as good as the full machinery? Two studies from the same institute disagree, and in both the data and the tuning seem to matter as much as the method."
    },
    {
      "p": "Where has this got to at the end of 2026? The order has settled into a pattern. Instruction-like text gets mixed in before pretraining ends, so the change isn't sudden, which people call mid-training. Then come examples, then a great deal of reinforcement learning, more and more of it on tasks a program can check. That's the next chapter. Human taste hasn't gone away, because no program can check whether a letter is kind. For such things <a href=\"https://arxiv.org/abs/2606.19348\" target=\"_blank\" rel=\"noopener\">DeepSeek-V4</a> and <a href=\"https://arxiv.org/abs/2607.24653\" target=\"_blank\" rel=\"noopener\">Kimi K3</a> use a judge that is itself a reasoning language model and works through its reasons before it decides. That's a better judge. It is still a judge."
    },
    {
      "callout": "Pretraining gives the model what it knows, and this stage mostly decides what it does with it. Whatever you reward, look at the answers themselves, because the score will be the last to tell you that something went wrong.",
      "kind": "insight"
    }
  ]
});
