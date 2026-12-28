/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(15, {
  "read": 3,
  "blocks": [
    {
      "p": "Ask a base model for the capital of France, and it may answer with “What is the capital of Germany?” Plenty of web pages are lists of questions, and continuing web pages is what it was trained to do. The knowledge is in there. The habit of answering is missing. How do you add it?"
    },
    {
      "p": "The obvious way is to show it. Collect prompts with good answers and keep training with the same next-token loss. This is <strong>supervised fine-tuning (SFT)</strong>, and it works surprisingly fast, because the model already has the ability and only has to learn when to use it. About 500 safety examples are enough to cut harmful answers sharply. With much more data, you mix it into the end of pretraining (<strong>mid-training</strong>) so the model doesn't forget the rest."
    },
    {
      "p": "But imitation copies everything, including habits you didn't mean to teach. If an example cites a paper the model has never seen, the easy lesson is “end with a citation”, and it starts inventing them. Imitation also aims no higher than the person who wrote the answers, and writing is hard. In one study, a rater who had also written summaries still picked the model's over human ones 57% of the time. People judge better than they write."
    },
    {
      "p": "So ask for a judgment. Show two answers and ask which is better. This is <strong>RLHF</strong>. A reward model turns the votes into a score, and reinforcement learning raises the score. The catch is that the score is a guess, reliable only near the answers it was trained on. Let the model wander, and it finds nonsense that scores well. So you charge it for moving away from the SFT model: \\(\\max\\,\\mathbb{E}[r]-\\beta\\,D_{\\mathrm{KL}}(\\pi\\,\\|\\,\\pi_{\\mathrm{ref}})\\)."
    },
    {
      "p": "The standard algorithm, <strong>PPO</strong>, needs four large models in memory and constantly generates new text. <strong>DPO</strong> found a shortcut. The best policy for that objective has a known formula: the reference, tilted by the reward. Read it backwards and the policy itself tells you the reward. Now you can train on the pairs directly, raising the preferred answer and lowering the other, with no reward model and no sampling. That simplicity made DPO popular in open models. Its cost is stale data: the pairs come from an older model. Llama 3 got around this by collecting new pairs and repeating DPO over several rounds."
    },
    {
      "p": "One price remains whichever algorithm you pick. You are optimizing a stand-in for what people want. Push too hard, and the score keeps rising while the answers get worse. They also get longer, because judges like length, and more alike, because one high-scoring answer is all the objective asks for. The model's confidence stops matching its accuracy. So you stop early, and check with something other than the reward."
    },
    {
      "callout": "Post-training mostly decides which of the model's existing abilities show up. Examples set the habits, comparisons sharpen them, and the leash is there because the score is only a guess. The next lecture asks what happens when it isn't.",
      "kind": "insight"
    }
  ]
});
