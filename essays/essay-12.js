/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(12, {
  "read": 3,
  "blocks": [
    {
      "p": "There is no one true evaluation. Every benchmark is an attempt to turn a fuzzy construct — intelligence, helpfulness, safety — into a concrete number, and every proxy leaks. The score moves when you change something that has nothing to do with the model. Your job isn't to worship the leaderboard; it's to know exactly how each metric lies."
    },
    {
      "p": "Start with <strong>perplexity</strong>, the textbook intrinsic metric: \\(\\exp\\) of the mean per-token negative log-likelihood. It is smooth enough to anchor scaling laws (and conditional perplexity \\(p(\\text{response}\\mid\\text{prompt})^{-1/|\\text{response}|}\\) bridges to downstream tasks), yet it is <em>not comparable across tokenizers</em>. A finer tokenizer chops the same text into more, easier pieces and quietly lowers per-token perplexity; a coarser vocabulary packs more bits per token and inflates it. Report <strong>bits-per-byte (BPB)</strong> instead — and remember that perplexity still spends probability mass predicting filler tokens that no downstream task cares about."
    },
    {
      "p": "Exams look safer — just check the answer — until benchmarks saturate and harnesses diverge. Score a multiple-choice letter <code>p('A')</code> and you test brittle symbol-binding; score the full answer string and you must length- or PMI-normalize, swinging the <em>same</em> model on MMLU by several points across harnesses and shot counts. Meanwhile frontier models rapidly outgrow static tests: expanding MMLU from 4 to 10 choices in <strong>MMLU-Pro</strong> drops accuracy 16–33%, forcing a constant treadmill toward PhD-level <strong>GPQA</strong>, <strong>Humanity's Last Exam</strong>, and <strong>ARC-AGI</strong>."
    },
    {
      "p": "Real work rarely looks like a standardized exam. Percy draws the line between <em>quizzing</em> (you already know the answer) and <em>asking</em> (you actually want help — clinical tasks in <strong>MedHELM</strong>, real occupations in <strong>GDPVal</strong>), where realism collides head-on with privacy. And once models act in terminals or repos (<strong>SWE-Bench</strong>, <strong>TerminalBench</strong>), you are no longer grading weights alone: \\(\\text{Agent} = \\text{LM} + \\text{Scaffold}\\). Swap the planning loop or file memory and the score jumps without touching a parameter."
    },
    {
      "p": "No reference answer? Reach for an <strong>LM-as-judge</strong> — and inherit its quirks: position bias, verbosity bias, and self-preference. Early AlpacaEval scored win-rate against GPT-4 <em>as judged by GPT-4</em>, quietly paying out for length until AlpacaEval 2.0 added regression-based length debiasing. Even human pairwise voting in <strong>Arena Elo</strong> (\\(P(A\\succ B) = 1/(1 + 10^{(R_B - R_A)/400})\\)) ships with bootstrap confidence intervals where overlapping bars are ties — and live crowds reward style and sycophancy as much as truth."
    },
    {
      "callout": "Underneath everything sits <strong>contamination</strong>. Frontier models ingest undisclosed web-scale corpora, so public benchmarks leak into pretraining and scores measure memorization, not skill — a freshly built GSM8K clone exposed drops up to ~13%. Fresh evals (LiveCodeBench), private test suites, permutation tests, and disclosure norms all help, yet none is airtight. Buying a model, measuring research capability, auditing safety, and guiding the next checkpoint are four different jobs — which is why no single metric can ever suffice. Evaluation is adversarial measurement, not a scoreboard.",
      "kind": "insight"
    }
  ]
});
