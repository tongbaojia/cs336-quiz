/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(12, {
  "read": 3,
  "blocks": [
    {
      "p": "In 2023, somebody took one model, LLaMA-65B, and gave it one exam, MMLU, a set of multiple-choice questions. They used three different programs to give the exam. The scores were 63.6, 63.7, and 48.8. Same model, same weights, same questions. Which is its score?"
    },
    {
      "p": "Look at what the programs did. Two of them asked, in effect, \"A, B, C or D?\", and took whichever letter the model thought most likely. The third added up how likely the model found the letter <em>and</em> the full text of each answer. Those sound like the same thing. They are two different experiments, and they gave two different results. A score is a measurement made with an instrument, and the instrument belongs in the report."
    },
    {
      "p": "Then there's plain luck. Suppose a model gets 70 out of 100. Give it another 100 questions of the same kind and it might get 64, or 77. The margin is roughly"
    },
    {
      "math": "\\pm\\,1.96\\sqrt{\\frac{p(1-p)}{n}}"
    },
    {
      "p": "which here is ±9 points. With 1,000 questions it's still nearly ±3. So when you see one model beat another by a point on a small test, you have learned very little."
    },
    {
      "p": "Suppose you do both of these properly. Now there's a harder question: does the test measure what you think? There is a sad and instructive story about that. SWE-bench gives a model real bug reports from real software and runs the project's tests to see if the bug got fixed. It's a splendid idea, close to actual work and graded by a machine. People went over about 1,700 of the problems by hand, kept 500, called that set Verified, and for about a year and a half everybody quoted it."
    },
    {
      "p": "In February 2026 OpenAI <a href=\"https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/\" target=\"_blank\" rel=\"noopener\">stopped using it</a>. They had gone over 138 problems that one of their models kept failing, and found that 59% were faulty, mostly because the tests rejected correct answers or demanded things the question never mentioned. And every leading model they tried could reproduce some of the original fixes or problem text from memory. So the wrong answers were partly the test's fault, and the right ones were partly recall. OpenAI recommended a harder successor, and a few months later withdrew that advice too, after finding that <a href=\"https://www.vals.ai/content/swe-bench-verified-vs-pro\" target=\"_blank\" rel=\"noopener\">about 30%</a> of the new set's public problems were broken."
    },
    {
      "p": "Making a good test is as hard as making a good instrument in physics, and here the thing being measured has read the internet, probably including your test."
    },
    {
      "p": "You might say: forget exams, let people vote. Show them two answers and ask which is better. This gives you what people like, which is worth knowing. But people like long, confident, nicely formatted answers. If you let a model be the judge it likes them too. In one leaderboard, correcting for nothing but length brought the ranking noticeably closer to what humans chose."
    },
    {
      "p": "With agents there's yet another difficulty. An agent is a model plus a program around it that hands it tools and tells it when to stop. The same GPT-4o, on the same set of machine-learning competitions, won medals in 8.7% of them with one such program and 0.8% with another. When you read that number, you're reading about both."
    },
    {
      "p": "So should we throw the scores away? No. You can't improve what you can't measure at all. But ask a better question. \"How good is this model?\" has no answer. \"Should I use this model to sort my mail?\" has one, and you can find it: take two hundred of your own letters, sort them yourself, and count. Then read the ones it got wrong. You'll learn more from twenty mistakes than from the average, and sometimes you'll learn that the mistake was yours."
    },
    {
      "p": "There's one more thing to watch. As soon as a score is worth something, people start working on the score. Whatever slack there was between the test and the thing you cared about, that's where the effort goes. It will come back in chapters 14, 15, and 16, each time in different clothes."
    },
    {
      "callout": "Before you trust a number, ask how it was measured, how much it would move if you did it again, and whether the model could have seen the answers. Then ask what you were going to decide with it.",
      "kind": "key"
    }
  ]
});
