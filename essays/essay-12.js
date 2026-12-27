/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(12, {
  "read": 3,
  "blocks": [
    {
      "p": "There is no one true evaluation. Every benchmark is an attempt to turn an abstract construct — intelligence, helpfulness, reasoning, safety — into a concrete metric, and every proxy leaks. Aggregate leaderboards, capability-per-dollar frontiers, human preference votes, and paid API usage on OpenRouter rank the same models differently. Your job is not to worship one scoreboard; it is to know how each metric breaks under optimization pressure."
    },
    {
      "p": "Start with <strong>perplexity</strong>, the intrinsic metric of a probability model: \\(\\exp\\) of mean per-token negative log-likelihood. It is smooth enough to anchor scaling laws, and conditional perplexity \\(p(\\text{response}\\mid\\text{prompt})^{-1/|\\text{response}|}\\) narrows attention to the tokens that matter. Yet per-token perplexity is <em>not comparable across tokenizers</em>: a finer vocabulary splits the same text into easier pieces and quietly lowers the number. Report <strong>bits-per-byte (BPB)</strong> instead — and remember that a perplexity leaderboard must trust submitted models to output properly normalized probabilities."
    },
    {
      "p": "Exams look cleaner — check the answer and move on — until models saturate them and harnesses diverge. Score a multiple-choice letter <code>p('A')</code> and you test brittle symbol binding; score the full answer string and you must length- or PMI-normalize. In 2023, LLaMA-65B scored 63.7% on MMLU under HELM and 48.8% under the EleutherAI harness on identical weights. As static exams top out, <strong>MMLU-Pro</strong> expands from 4 choices to 10 (costing models 16–33 points), <strong>GPQA</strong> recruits PhDs for Google-proof questions, and <strong>Humanity's Last Exam</strong> pools 2,500 multimodal problems. <strong>ARC-AGI</strong> steps sideways — from grid puzzles to interactive environments in ARC-AGI-3 — to test reasoning with minimal world knowledge."
    },
    {
      "p": "Real deployment rarely resembles a multiple-choice test. Ecological validity demands real professional and clinical work — 44 occupations in <strong>GDPVal</strong>, 121 clinician tasks in <strong>MedHELM</strong>, aggregate usage patterns in <strong>Clio</strong> — where realism collides directly with privacy. Safety benchmarks (<strong>HarmBench</strong>, <strong>AIR-Bench</strong>, and open-to-closed <strong>GCG</strong> jailbreaks) face contextual norms and dual-use capabilities. And once systems act in repos or shells (<strong>SWE-bench</strong>, <strong>Terminal-Bench</strong>, <strong>CyBench</strong>, <strong>MLE-bench</strong>), you stop grading weights alone: \\(\\text{Agent} = \\text{LM} + \\text{Scaffold}\\). Swap the planning checklist, sub-agent delegation, or file memory and scores shift without touching a single weight."
    },
    {
      "p": "For open-ended chat with no ground truth, you pick between human votes and an <strong>LM-as-judge</strong>. <strong>Arena AI</strong> fits Bradley–Terry Elo (\\(P(A\\succ B) = 1/(1 + 10^{(R_B - R_A)/400})\\)) to live pairwise votes, requiring bootstrap intervals on rating <em>differences</em> for close pairs while still conflating style and sycophancy with truth. LM judges scale cheaply yet carry position bias, verbosity bias, and self-preference: <strong>AlpacaEval 2.0</strong> regresses out length to raise Arena Spearman correlation from 0.94 to 0.98, and <strong>WildBench</strong> adds prompt-specific checklists."
    },
    {
      "callout": "Underneath every leaderboard sits <strong>validity</strong>. Web-scale pretraining leaks public benchmarks (some families dropped up to 8% on freshly written GSM1k), defended only partially by exchangeability permutation tests, overlap disclosure, fresh evals (LiveCodeBench), and private test suites. Even uncontaminated suites fail through broken tests or harness shortcuts, which trace auditors like <strong>Docent</strong> now inspect directly. Buying a model, studying capability, auditing safety, and guiding the next run are four different jobs — state whether you are evaluating a method, a model, or an agent, and state the rules of the game.",
      "kind": "insight"
    }
  ]
});
