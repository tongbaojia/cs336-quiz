/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(12, {
  "read": 3,
  "blocks": [
    {
      "p": "You have trained a language model. Is it any good? The obvious answer is to give it an exam and report the score. In 2023, Hugging Face looked into why published scores for the same models did not match. On MMLU, a multiple-choice exam in 57 subjects, <strong>LLaMA-65B</strong> scored <strong>63.6%</strong> with the original scoring code and <strong>48.8%</strong> with another popular one. The weights and the questions were the same. One program checked which answer letter the model preferred; the other compared the probability of each full answer."
    },
    {
      "p": "So a score measures the model and the way you asked, together. It also ages badly. Once an exam is popular, models improve until nearly all of them do well, and the questions spread across the web and into training data. When researchers wrote new problems in the style of the math test GSM8K, some model families dropped by up to 8 points: part of the old score was memory. Harder exams such as GPQA and Humanity's Last Exam buy time, but the cycle starts again."
    },
    {
      "p": "The way out is to reverse the order. <strong>First say what you want to know, then pick the measurement.</strong> There is no one true evaluation because people ask different questions. If you are training a model and want to know whether the last change helped, use <strong>perplexity</strong>, which measures how surprised the model is by real text. It is smooth and needs no answer key. It does depend on how the tokenizer cuts the text, so compare different models in <strong>bits per byte</strong>."
    },
    {
      "p": "If you want to know whether people like the answers, no answer key exists, because a question about beet salad has many good replies. <strong>Arena AI</strong> shows people two anonymous replies, asks which is better, and turns the votes into ratings. Voters also reward confidence, length, and flattery. A language model can replace the voters at low cost, but it has similar biases, so good setups correct for length and give the judge a checklist."
    },
    {
      "p": "If you want to know whether the model can do a job, let it do one. <strong>SWE-bench</strong> gives it a real code repository and a bug report; <strong>Terminal-Bench</strong> gives it a command line. Tests then check the result, however good the explanation sounds. Now you are grading an <strong>agent</strong>, meaning the model plus the program that feeds it files and tools. In one benchmark of machine learning competitions, the same GPT-4o won medals in 0.8% of them with one such program and in 8.7% with another."
    },
    {
      "p": "Each step toward reality has a price. Agent tasks are slow, expensive, and few: with 89 tasks, a score of 70% has a margin of error of almost 10 points. Tests can be broken, so somebody has to read the logs. The most realistic data, such as patient records or a company's own requests, is private, so outsiders cannot check the result. Serious evaluation today therefore mixes several imperfect tools: agent tasks with checkable results, fresh or private questions, human votes, and some reading of what the model actually did."
    },
    {
      "callout": "When you see a score, ask three things. What question was it meant to answer? What exactly was scored: a training method, a model, or a model with its tools? Under what rules: how the answer was read, how much compute was allowed, and whether the questions could have leaked? A number without those answers cannot be compared with any other number.",
      "kind": "insight"
    }
  ]
});
