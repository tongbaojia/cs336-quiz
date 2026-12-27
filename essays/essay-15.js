/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(15, {
  "read": 3,
  "blocks": [
    {
      "p": "A base model is a vast library with no librarian. Pretraining makes it <em>know</em> the web and <em>do</em> nothing you ask — it continues documents rather than following instructions. Post-training bridges GPT-3 to ChatGPT, and unlike architecture or kernels, it is still artisanal. The algorithms are public; the real leverage is in the training data, rubrics, and quality control that frontier labs keep close to the chest."
    },
    {
      "p": "<strong>SFT</strong> comes first and looks embarrassingly plain: teacher-forced cross-entropy, usually masked to assistant tokens only. Open instruction data evolved from terse NLP templates (FLAN) through chat distillation (Alpaca, ShareGPT) and community detail (OpenAssistant) to <strong>agentic SFT</strong> traces (Nemotron) supervising parallel tool calls and plans. The core lesson is that SFT extracts latent pretraining behaviors rather than building skills from scratch. Style fools preference judges without moving capability benchmarks — Flan V2 beat ShareGPT on MMLU yet lost 3% to 71% on AlpacaEval, and both humans and GPT judges strongly favor longer, bulleted answers. Worse, fine-tuning on tail facts the base model lacks (Gekhman et al.) generalizes the <em>format</em> faster than the <em>fact</em>, training confident hallucination. Safety tuning shows the upside of that same lever: ~500 targeted examples sharply cut unsafe compliance, though separating harmful queries from benign ones ('how do I kill a Python process?') still requires careful scale. To scale instruction data without forgetting, labs now blend it into the learning-rate decay phase — <strong>mid-training</strong> (MiniCPM, JetMoE), which doubles as a ~10× cheaper lab for data-mixture ablations."
    },
    {
      "p": "Imitation hits two walls: it caps at the demonstrator, and writing ideal answers is harder than spotting them (the <strong>generation–verification gap</strong> — in Zhang et al., a freelance writer preferred an LM's summaries 57% of the time over human reference summaries). <strong>RLHF</strong> flips the ask from 'write it' to 'which of these two is better?' and turns the LM from a generative model into a reward-maximizing policy. Feeding that loop now relies on a two-tier <strong>specialist annotator pyramid</strong> — educated generalists plus doctors, lawyers, and engineers earning $50–$120/hr alongside low-wage crowdwork — plus <strong>AI feedback</strong> (GPT-4 hits 0.98 Spearman rank correlation with humans at ~10× lower cost), while guarding against covert AI use, demographic shifts, and crowdworkers missing factuality errors on assertive prose."
    },
    {
      "p": "A <strong>Bradley-Terry</strong> reward model converts pairwise votes into scalar scores, \\(P(y_w \\succ y_l \\mid x) = \\sigma(r_w - r_l)\\). Because any learned reward is only honest near its training support, pushing it hard triggers <strong>reward-model over-optimization</strong> (Goodhart's law — driven by finite RM capacity and data in Gao et al. and by preference noise in AlpacaFarm). So you leash the policy to the frozen SFT reference with a reverse-KL penalty, \\(\\max\\,\\mathbb{E}[r] - \\beta\\,D_{\\mathrm{KL}}(\\pi\\,\\|\\,\\pi_{\\mathrm{ref}})\\), and optimize on-policy with PPO (or PPO-ptx, where InstructGPT's 1.3B model beat 175B GPT-3 on human preference). The quiet price is <strong>mode collapse</strong>: output entropy drops and calibration degrades sharply (GPT-4's ECE rose tenfold from 0.007 to 0.074 after PPO), starving the exploration that later reasoning RL needs."
    },
    {
      "p": "<strong>DPO</strong> asks whether you need the reward model and rollout loop at all. Because the KL-regularized objective has a closed-form nonparametric optimum \\(\\pi^* \\propto \\pi_{\\mathrm{ref}}\\exp(r/\\beta)\\), you can invert for the implied reward, plug it into Bradley-Terry, cancel the partition function \\(Z(x)\\), and optimize one supervised logistic loss over preference pairs (starting at \\(\\ln 2 \\approx 0.693\\)). Its gradient pushes \\(y_w\\) up and \\(y_l\\) down, weighted by how badly the implied reward mis-ranks the pair. Paired with iterative rejection sampling (Llama 3) or length-normalized variants (Tulu 3, SimPO), it is clean enough to anchor open post-training — though careful PPO still matches or beats it depending on the setup."
    },
    {
      "callout": "Post-training is mostly taste and interface, not raw knowledge. The capable assistant was already latent in the base model; mid-training and SFT surface its voice and tool-use structure, and RLHF or DPO sharpens it by choosing the better of two completions rather than dictating one. You are steering what good looks like — and every shortcut in the data shows up in the policy.",
      "kind": "insight"
    }
  ]
});
