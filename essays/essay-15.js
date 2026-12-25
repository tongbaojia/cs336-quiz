/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(15, {
  "read": 3,
  "blocks": [
    {
      "p": "A base model is a vast library with no librarian. Pretraining makes it <em>know</em> the web and <em>do</em> nothing you ask — it continues documents rather than following instructions. And look at the economics of a typical 7B stack: base pretraining burns <strong>$300k</strong> of compute, while SFT, pairwise preference modeling, and RL each cost around <strong>$100</strong> of compute. What actually dominates the post-training bill is human labor — <strong>$25k</strong> for SFT demonstrations and <strong>$4k</strong> for pairwise rankings. Post-training is artisanal, and the data is the moat."
    },
    {
      "p": "<strong>SFT</strong> comes first and is almost embarrassingly plain: teacher-forced cross-entropy masked to assistant tokens only. LIMA aligned a 65B model with <strong>1,000</strong> curated examples, and ~500 targeted safety examples sharply cut harmful compliance — the <em>superficial alignment hypothesis</em>: pretraining builds capability, SFT selects the persona and format. That cuts both ways: fine-tuning on facts the base model doesn't know (Gekhman et al.) generalizes the <em>format</em> faster than the <em>fact</em>, training confident hallucination. Modern labs blur the boundary with <strong>mid-training</strong> (mixing instruction data into the LR decay phase, which doubles as a fast data-mixture lab) and 2026 <strong>agentic SFT</strong> traces (e.g., Nemotron) supervising structured tool calls, plans, and state transitions."
    },
    {
      "p": "Imitation hits two walls: it caps at the demonstrator, and writing ideal answers is far harder than spotting them (the <strong>generator–validator gap</strong> — in one news-summarization study, a freelance writer even preferred the LM's summaries to their own). <strong>RLHF</strong> flips the ask from 'write it' to 'which of these two is better?' A <strong>Bradley-Terry</strong> reward model turns pairwise comparisons into scalar scores, \\(P(y_w \\succ y_l \\mid x) = \\sigma(r_w - r_l)\\). Feeding it has evolved into a two-tier <strong>specialist annotator pyramid</strong>: domain experts in medicine, law, and science, some paid over $100 an hour, alongside scalable crowdwork and RLAIF judges."
    },
    {
      "p": "A learned reward is only honest near its training distribution; push hard and the policy discovers high-scoring nonsense — <strong>reward-model overoptimization</strong> (Goodhart's Law — driven both by finite RM capacity and data, as Gao et al. showed even with noiseless gold labels, and by preference noise, as AlpacaFarm saw with human and noisy LM labels but not a noiseless LM judge). So you leash the policy to the SFT reference with a KL penalty, \\(\\max\\,\\mathbb{E}[r] - \\beta\\,D_{\\mathrm{KL}}(\\pi\\,\\|\\,\\pi_{\\mathrm{ref}})\\). Tuned right, InstructGPT's <strong>1.3B</strong> PPO-ptx model beat <strong>175B</strong> GPT-3 on human preference — at the silent cost of mode collapse, lower entropy, and degraded probability calibration."
    },
    {
      "p": "<strong>DPO</strong> asks whether you need the RL loop at all. Because the KL-regularized objective has a closed-form optimum \\(\\pi^* \\propto \\pi_{\\mathrm{ref}}\\exp(r/\\beta)\\), you can invert for the implied reward, plug it into Bradley-Terry, cancel the partition function \\(Z(x)\\), and optimize a simple logistic loss over preference pairs — no reward model, no rollouts, starting at \\(\\ln 2 \\approx 0.693\\). Its gradient upweights \\(y_w\\) and downweights \\(y_l\\) scaled by the implied-reward error. Clean enough to dominate open weights, though offline by default (it can be iterated online, and well-tuned PPO still matches or beats it)."
    },
    {
      "callout": "Alignment is taste, not knowledge. The capable assistant was already latent in the base model; SFT surfaces its voice and tool-use structure, and RLHF or DPO sharpens it by preferring the better of two completions rather than dictating one. You are not teaching the model what to know — you are teaching it what good looks like, and paying mostly in human judgment.",
      "kind": "insight"
    }
  ]
});
