/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(12, {
  "read": 3,
  "blocks": [
    {
      "p": "There is no one true evaluation. Every benchmark is an attempt to turn a fuzzy construct — intelligence, helpfulness, safety — into a concrete number, and every proxy leaks. The score moves when you change something that has nothing to do with the model. Your job isn't to worship the leaderboard; it's to know exactly how each metric lies."
    },
    {
      "p": "Start with <strong>perplexity</strong>, the textbook intrinsic metric: \\(\\exp\\) of the mean per-token negative log-likelihood. It is smooth enough to anchor scaling laws (and conditional perplexity \\(p(\\text{response}\\mid\\text{prompt})^{-1/|\\text{response}|}\\) bridges to downstream tasks), yet it is <em>not comparable across tokenizers</em>. A finer tokenizer chops the same text into more, easier pieces and quietly lowers per-token perplexity; a coarser vocabulary packs more bits per token and inflates it. Report <strong>bits-per-byte (BPB)</strong> instead — and remember that perplexity weights every token equally, spending model capacity on filler tokens that no downstream task cares about."
    },
    {
      "p": "Exams look safer — just check the answer — until benchmarks saturate and harnesses diverge. Score a multiple-choice letter <code>p('A')</code> and you test brittle symbol-binding; score the full answer string and you must length- or PMI-normalize, and those choices move the <em>same</em> model a long way: in 2023, LLaMA-65B scored 63.7% on MMLU under HELM and 48.8% under the EleutherAI harness. Meanwhile frontier models rapidly outgrow static tests. <strong>MMLU-Pro</strong> drops noisy and trivial questions and goes from 4 choices to up to 10, costing models 16–33 points, and the treadmill rolls on to PhD-level <strong>GPQA</strong> and <strong>Humanity's Last Exam</strong>. <strong>ARC-AGI</strong> steps off it, testing reasoning that needs almost no knowledge."
    },
    {
      "p": "Real work rarely looks like a standardized exam. Percy draws the line between <em>quizzing</em> (you already know the answer) and <em>asking</em> (you actually want help — clinical tasks in <strong>MedHELM</strong>, real occupations in <strong>GDPval</strong>), where realism collides head-on with privacy. And once models act in terminals or repos (<strong>SWE-bench</strong>, <strong>Terminal-Bench</strong>), you are no longer grading weights alone: \\(\\text{Agent} = \\text{LM} + \\text{Scaffold}\\). Swap the planning loop or file memory and the score can move without touching a parameter."
    },
    {
      "p": "No reference answer? Reach for an <strong>LM-as-judge</strong> — and inherit its quirks: position bias, verbosity bias, and self-preference. AlpacaEval 2.0 scores win rate against GPT-4 Turbo <em>as judged by GPT-4 Turbo</em>, and it quietly paid out for length until a regression-based length correction became the default in 2024. Even human pairwise voting in <strong>Arena Elo</strong> (\\(P(A\\succ B) = 1/(1 + 10^{(R_B - R_A)/400})\\)) ships with bootstrap confidence intervals — close pairs require bootstrapping the rating <em>difference</em> rather than trusting point ranks or rough CI overlap — and live crowds reward style and sycophancy as much as accuracy."
    },
    {
      "callout": "Underneath everything sits <strong>contamination</strong>. Frontier models ingest undisclosed web-scale corpora, so public benchmarks leak into pretraining and scores partly measure memorization, not skill — on GSM1k, a freshly written GSM8K look-alike, some model families dropped by up to 8% (many frontier models barely moved). Fresh evals (LiveCodeBench), private test suites, permutation tests, and disclosure norms all help, yet none is airtight. Buying a model, measuring research capability, auditing safety, and guiding the next checkpoint are four different jobs — which is why no single metric can ever suffice. Evaluation is adversarial measurement, not a scoreboard.",
      "kind": "insight"
    }
  ]
});
