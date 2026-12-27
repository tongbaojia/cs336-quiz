/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 15,
  "estMinutes": 21,
  "topics": [
    "mid-training",
    "SFT",
    "RLHF",
    "Bradley-Terry",
    "PPO",
    "DPO"
  ],
  "overview": "Pretraining produces a broad next-token predictor (GPT-3), not a controllable assistant (ChatGPT). Lecture 15 covers the artisanal data and optimization stack that bridges that gap — <strong>supervised fine-tuning (SFT)</strong> from FLAN to agentic tool-use traces, <strong>mid-training</strong> in the learning-rate decay phase, <strong>RLHF preference data</strong> across human experts and AI judges, <strong>PPO</strong> and its closed-form supervised sibling <strong>DPO</strong>, and the twin hazards of <strong>reward over-optimization</strong> and <strong>mode collapse</strong>.",
  "sections": [
    {
      "id": "base-to-instruct",
      "title": "From base model to instruction follower",
      "blocks": [
        {
          "p": "Pretraining maximizes likelihood over web text, giving a model that <em>continues</em> documents rather than following complex instructions or respecting safety boundaries. Post-training does not manufacture intelligence from a weak base model; it extracts and steers behaviors already latent in pretraining. This lecture moves from a GPT-3-style base model to an instruction-following assistant; Lecture 16 takes the next step to reasoning models."
        },
        {
          "p": "Unlike architecture or systems design, frontier post-training is artisanal and poorly documented. Algorithms are public, while data mixtures, rubrics, and quality-control pipelines are trade secrets — and most open-source recipes rely heavily on distillation from stronger models. Older pre-ChatGPT papers such as Stiennon et al. (2020), Anthropic HH (Bai et al. 2022), and InstructGPT (Ouyang et al. 2022) therefore still provide the clearest public look at annotation instructions and RLHF mechanics."
        },
        {
          "p": "The canonical pipeline (InstructGPT) has two stages: <strong>imitation</strong> (supervised fine-tuning, SFT) followed by <strong>optimization</strong> (RLHF). Mechanically, SFT is standard teacher-forced cross-entropy on curated \\((x, y)\\) pairs, usually with the loss masked to assistant tokens only so the prompt acts purely as conditioning:"
        },
        {
          "math": "\\mathcal{L}_{\\mathrm{SFT}}(\\theta) \\;=\\; -\\,\\mathbb{E}_{(x,y)\\sim\\mathcal{D}}\\!\\left[\\,\\sum_{t=1}^{|y|}\\log \\pi_\\theta\\!\\left(y_t \\mid x,\\, y_{<t}\\right)\\right]"
        },
        {
          "callout": "Because SFT uses the exact same next-token loss as pretraining, almost all leverage lives in the <strong>training data</strong>. Conceptually, SFT works best as persona, format, and interface selection — pulling out capabilities the base model already acquired during pretraining.",
          "kind": "key"
        }
      ]
    },
    {
      "id": "sft-data",
      "title": "SFT data: evolution, style, hallucinations, and safety",
      "blocks": [
        {
          "p": "Open instruction-tuning corpora trace three clear shifts: from terse NLP benchmarks to conversational prose (<em>chattiness</em>), toward richer expert <em>detail</em>, and most recently toward structured <em>tool use</em> and agent traces:"
        },
        {
          "table": {
            "head": [
              "Dataset",
              "Origin",
              "Character & trade-off"
            ],
            "rows": [
              [
                "FLAN",
                "academic NLP benchmarks reformatted as prompts",
                "massive, templated, terse; unnatural prompts and source-benchmark artifacts"
              ],
              [
                "Self-Instruct / Alpaca / Vicuna",
                "bootstrapped or distilled from stronger LMs + shared chats",
                "natural chat style that surfaced ChatGPT-like behavior on LLaMA; uneven quality"
              ],
              [
                "OpenAssistant",
                "crowdsourced community volunteers",
                "long, structured, detailed answers with citations; costly to scale"
              ],
              [
                "WizardLM / Tulu 3",
                "multi-stage synthetic generation and filtering",
                "complex prompts, broad skill mixes, strong open-recipe baseline"
              ],
              [
                "Nemotron (OpenCode)",
                "agentic software-engineering traces",
                "supervises prose alongside parallel <code>tool_calls</code>, plans (<code>todowrite</code>), and skills"
              ]
            ]
          }
        },
        {
          "p": "On modern multi-turn agent traces, the assistant writes only a small fraction of the context while system prompts, tool lists, and file outputs make up the rest. Masking the loss to assistant turns (including tool calls and turn-ending tokens) stops the model from spending most of its gradient practicing to hallucinate user requests and file contents:"
        },
        {
          "anim": "lossmask"
        },
        {
          "h": "Style is not capability"
        },
        {
          "p": "Instruction corpora differ dramatically in verbosity: in Wang et al. (2023), average completion length spans <strong>31.2</strong> for Flan V2 and <strong>64.6</strong> for Alpaca up to <strong>212.5</strong> for OpenAssistant and <strong>357.8</strong> for ShareGPT. Preference evaluations are heavily confounded by style — Dubois et al. (2023) found humans preferred longer outputs <strong>62%</strong> of the time (simulated GPT judges <strong>64%</strong>) and outputs with bulleted lists <strong>69%</strong> of the time. On LLaMA 13B, Flan V2 achieved <strong>50.6%</strong> MMLU (0-shot) but only <strong>3.2%</strong> AlpacaEval win rate, whereas ShareGPT got <strong>49.3%</strong> MMLU and <strong>70.5%</strong> AlpacaEval. Separate style control from capability control when evaluating post-training."
        },
        {
          "h": "Tail knowledge and hallucination"
        },
        {
          "p": "Consider an OpenAssistant answer about monopsony that ends with an academic citation (<em>Bivens &amp; Mishel 2013</em>). Training on it teaches two things at once: that specific fact, and the behavioral template 'emit a formal citation when asked.' Schulman (2023) argued that cloning answers the base model does not know teaches the <em>behavior</em> of hallucination. Gekhman et al. (2024; cited as 2023 on the slides) confirmed this on closed-book QA: unknown facts are fitted much more slowly than known ones, and once training pushes past ~10 epochs to fit them, dev accuracy drops as hallucination rises. Policy-dependent RL feedback can in principle reward citations only when the model's internal state knows the fact, though RL cannot create knowledge that is absent."
        },
        {
          "callout": "Adding factually <strong>correct</strong> SFT demonstrations can still lower truthfulness. When the base model lacks the tail fact, it generalizes the confident citation format faster than the knowledge, and applies that format to future questions it cannot answer.",
          "kind": "pitfall"
        },
        {
          "h": "Safety tuning: violation rate vs. false refusal"
        },
        {
          "p": "Safety SFT navigates a Pareto trade-off between <strong>violation rate</strong> (complying with malicious prompts) and <strong>false refusal rate</strong> (refusing benign queries such as 'how do I kill a Python process?'). Larger models separate adversarial from borderline prompts more cleanly (Llama 3 70B dominates 8B across the curve). Tulu 3 exposes a full open safety pipeline: mining real user interactions from <strong>WildChat</strong> (1M chat logs) and jailbreak tactics (WildTeaming) to build ~64k safety examples across CoCoNot (10,983), WildJailbreak (26,356), and WildGuardMix (26,356). Yet first-order steering is remarkably data-efficient: Bianchi et al. (2023) showed just <strong>~500</strong> targeted safety examples sharply cut unsafe compliance across malicious, hate-speech, and harm benchmarks, even though fine-grained long-tail policies still demand scale."
        }
      ]
    },
    {
      "id": "mid-training",
      "title": "Mid-training: scaling instruction data in the decay phase",
      "blocks": [
        {
          "p": "At small academic scale, SFT is a standard gradient-descent loop. When you have large compute and want to scale up instruction, math, and code supervision without catastrophic forgetting, the modern solution is <strong>mid-training</strong> (or two-phase training), publicized in MiniCPM and JetMoE and now standard across frontier models:"
        },
        {
          "list": [
            "<strong>Stage 1 (stable pretraining):</strong> train on broad web and code corpora at the peak learning rate.",
            "<strong>Stage 2 (mid-training / LR decay):</strong> mix curated high-quality data and instruction corpora directly into the pretraining stream during learning-rate annealing, typically with <em>unmasked</em> next-token prediction.",
            "<strong>Stage 3 (final SFT):</strong> run a short, focused response-masked SFT round."
          ]
        },
        {
          "p": "MiniCPM's published mixture shows the shift clearly. Its stable stage is bulk web and code (25% CommonCrawl Chinese, 25% Code Pretrain, 24% Dolma, 15% C4, 8% Pile, 1% each Open Web Math, ArXiv, and peS2o). Its decay stage cuts raw web share and injects Wikipedia (6.7%), mixed SFT (4.8%), Baidu Baike (4.5%), Code SFT (3.8%), Knowledge SFT, UltraChat, Math SFT, and Stack Exchange QA. Because modern 'base' models already train on chat corpora during decay, the line between pretraining and post-training has largely blurred."
        },
        {
          "callout": "<strong>Decay as a data-mixture lab.</strong> Because the decay stage is far shorter than full pretraining (teams can run roughly 10 decay ablations for the cost of one full pretraining run) and sits closest to deployment at low learning rate, labs ablate candidate domains during decay, rank downstream gains, and feed those quality signals back into the main pretraining mix. You still cannot pretrain solely on high-quality sources like Wikipedia or Stack Exchange because they run out of tokens.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "rlhf-data",
      "title": "From imitation to optimization, and RLHF data",
      "blocks": [
        {
          "p": "SFT is generative modeling: fit \\(\\hat{p}(y\\mid x) \\approx p^*(y\\mid x)\\) to imitate a demonstrator distribution, errors included. RLHF shifts to <strong>optimization</strong>: treat the LM as a policy and maximize expected reward \\(\\mathbb{E}_{y\\sim\\pi}[R(x,y)]\\). A reward-maximizing policy no longer has to preserve the full distribution — it can put all its mass on a single high-scoring answer."
        },
        {
          "table": {
            "head": [
              "Axis",
              "Imitation (SFT)",
              "Optimization (RLHF)"
            ],
            "rows": [
              [
                "Objective",
                "match a reference distribution \\(p^*(y\\mid x)\\)",
                "maximize \\(\\mathbb{E}_{\\pi}[R(x,y)]\\)"
              ],
              [
                "Supervision",
                "gold demonstrations (write the answer)",
                "pairwise or scalar preferences (judge answers)"
              ],
              [
                "Optimum",
                "the demonstrator distribution itself",
                "concentrated on highest-reward outputs"
              ],
              [
                "View of the LM",
                "a probabilistic model of text",
                "a policy steered by reward"
              ]
            ]
          }
        },
        {
          "h": "Why optimize: the generation–verification gap"
        },
        {
          "p": "People do not always write the output they prefer when judging. In Zhang et al. (2023) on news summarization, overall preference split evenly (<strong>50.4%</strong> freelance writers vs. <strong>49.6%</strong> Instruct Davinci, with low inter-annotator agreement \\(\\alpha=0.07\\)), and one annotator who had written reference summaries still preferred the LM's summaries <strong>57.0%</strong> of the time. In domains such as mathematical proofs (e.g., DeepSeekMath-V2), verifying an answer is also dramatically easier than generating it."
        },
        {
          "h": "Collecting preference data: rubrics, experts, and pitfalls"
        },
        {
          "p": "A standard RLHF pipeline samples multiple completions from the SFT model (often at temperature 1) and asks raters to compare them. InstructGPT asked raters to balance <em>helpful, truthful, and harmless</em>; leaked Google Bard guidelines scored <em>helpfulness</em> and <em>presentation</em> on a Likert scale (and sparked a labor dispute over fact-checking long answers in under a minute)."
        },
        {
          "p": "Modern annotation is a two-tier <strong>pyramid</strong> rather than purely low-wage crowdwork. An Oxford Economics survey of ScaleAI/Outlier workers (\\(n\\approx 911\\)) found <strong>44%</strong> held bachelor's degrees, <strong>32%</strong> master's, and <strong>9%</strong> PhDs, with modal age 35–44. For white-collar tasks, labs recruit bespoke specialists — OpenAI's Project Stagecraft (via Handshake AI) hired 3,000–4,000 freelancers at \\(\\ge\\)$50/hr, with highly skilled legal, medical, and engineering experts earning midpoints around <strong>$115–$120/hr</strong> — even as low-paid overseas crowdwork (<$2/hr for toxicity filtering) persists."
        },
        {
          "list": [
            "<strong>Verification &amp; covert AI use:</strong> preventing remote raters from pasting prompts into an LLM is notoriously hard, and inter-annotator agreement measures <em>variance</em>, not <em>bias</em> (if everyone uses the same LLM, agreement is high while bias is hidden).",
            "<strong>Demographic imprint:</strong> Santurkar et al. (2023) showed base models aligned closest to Protestant/Catholic poll distributions, whereas RLHF models shifted toward Buddhist, Hindu, and atheist opinions — mirroring InstructGPT's annotator pool (heavily Southeast Asian and US West Coast). Subtle preferences can also transfer subliminally through synthetic data.",
            "<strong>Experts vs. crowdworkers:</strong> Hosking, Blunsom, and Bartolo (2024) found crowdworkers missed <strong>16.2%–22.3%</strong> more factuality errors than experts on assertive responses, while overweighting surface formatting."
          ]
        },
        {
          "h": "AI feedback (RLAIF) and length amplification"
        },
        {
          "p": "Strong LMs are surprisingly effective pairwise judges: GPT-4 reached <strong>0.98</strong> Spearman rank correlation (\\(R^2=0.87\\)) with human system rankings at roughly <strong>10× lower cost</strong>. Open projects catching up to the frontier — UltraFeedback, Zephyr 7B (after human vendor labeling proved too slow and costly), and Tulu 3 (scoring 4 criteria with GPT-4o) — rely heavily on AI feedback, while Constitutional AI (Bai et al. 2022) bootstraps safety via self-critique, revision, and RLAIF. Pushing <em>beyond</em> the frontier still requires human specialists or verifiable environments. Both human and AI preferences also drive severe <strong>length amplification</strong> (Chen et al. 2024; Singhal et al. 2024, where RLHF expanded a 59-token SFT answer into a 243-token one)."
        }
      ]
    },
    {
      "id": "reward-modeling",
      "title": "Reward modeling, KL leash, and PPO",
      "blocks": [
        {
          "p": "Given pairwise preferences \\((x, y_w, y_l)\\), we fit a scalar reward model \\(r_\\phi\\) under the <strong>Bradley-Terry</strong> choice model (Stiennon et al. 2020), turning reward differences into preference probabilities via a sigmoid:"
        },
        {
          "math": "P\\!\\left(y_w \\succ y_l \\mid x\\right) \\;=\\; \\sigma\\!\\left(r_\\phi(x,y_w)-r_\\phi(x,y_l)\\right) \\;=\\; \\frac{1}{1+\\exp\\!\\left(-\\left(r_\\phi(x,y_w)-r_\\phi(x,y_l)\\right)\\right)}"
        },
        {
          "math": "\\mathcal{L}_{\\mathrm{RM}}(\\phi) \\;=\\; -\\,\\mathbb{E}_{(x,\\,y_w,\\,y_l)\\sim\\mathcal{D}}\\!\\left[\\log \\sigma\\!\\left(r_\\phi(x,y_w)-r_\\phi(x,y_l)\\right)\\right]"
        },
        {
          "p": "Next, optimize the LM policy \\(\\pi_\\theta\\) against \\(r_\\phi\\). Because \\(r_\\phi\\) is only reliable near the SFT data it was trained on, unconstrained maximization quickly drifts off-distribution and exploits RM blind spots. Adding a <strong>reverse-KL penalty</strong> to the frozen SFT reference policy \\(\\pi_{\\mathrm{ref}}\\) keeps the policy on a leash:"
        },
        {
          "math": "\\max_{\\pi_\\theta}\\;\\; \\mathbb{E}_{x\\sim\\mathcal{D}}\\!\\left[\\,\\mathbb{E}_{y\\sim\\pi_\\theta(\\cdot\\mid x)}\\!\\left[r_\\phi(x,y)\\right] \\;-\\; \\beta\\,\\mathbb{D}_{\\mathrm{KL}}\\!\\left(\\pi_\\theta(\\cdot\\mid x)\\;\\|\\;\\pi_{\\mathrm{ref}}(\\cdot\\mid x)\\right)\\right]"
        },
        {
          "callout": "\\(\\beta\\) sets the leash tightness. Reverse KL \\(\\mathbb{D}_{\\mathrm{KL}}(\\pi_\\theta\\,\\|\\,\\pi_{\\mathrm{ref}})\\) is estimated on-policy from \\(y\\sim\\pi_\\theta\\) and is mode-seeking: it heavily penalizes putting mass where \\(\\pi_{\\mathrm{ref}}\\approx 0\\). Too small a \\(\\beta\\) lets the policy exploit RM errors; too large pins it to SFT.",
          "kind": "key"
        },
        {
          "chart": "leash"
        },
        {
          "p": "In iterative RLHF, sampling from the updated policy exposes those blind spots so new human labels can close them:"
        },
        {
          "anim": "rlhfloop"
        },
        {
          "h": "Optimizing on-policy: Policy Gradients → TRPO → PPO"
        },
        {
          "p": "Maximizing \\(\\mathbb{E}_{\\pi_\\theta}[r_\\phi]\\) treats generation as a contextual bandit with a terminal reward (plus a per-token KL penalty). Vanilla policy gradients are unbiased but high-variance and demand fresh, expensive rollouts on every step. <strong>TRPO</strong> reuses a rollout batch for multiple updates using importance ratios \\(\\rho_t = \\pi_\\theta/\\pi_{\\theta_{\\mathrm{old}}}\\) subject to a local KL trust region \\(\\le \\delta\\). <strong>PPO</strong> (Schulman et al. 2017) replaces that constrained step with a cheap clipped surrogate:"
        },
        {
          "math": "\\nabla_\\theta\\,\\mathbb{E}_{z\\sim\\pi_\\theta}\\!\\left[R(z)\\right] \\;=\\; \\mathbb{E}_{z\\sim\\pi_\\theta}\\!\\left[\\,R(z)\\,\\nabla_\\theta \\log \\pi_\\theta(z)\\,\\right]"
        },
        {
          "math": "\\mathcal{L}_{\\mathrm{PPO}}(\\theta) = \\mathbb{E}_t\\!\\left[\\min\\!\\left(\\rho_t\\,\\hat{A}_t,\\; \\mathrm{clip}\\!\\left(\\rho_t,\\,1-\\epsilon,\\,1+\\epsilon\\right)\\hat{A}_t\\right)\\right], \\quad \\rho_t = \\frac{\\pi_\\theta(a_t\\mid s_t)}{\\pi_{\\theta_{\\mathrm{old}}}(a_t\\mid s_t)}"
        },
        {
          "p": "Stiennon et al. (2020) initialize a separate value network (critic) from the RM so value updates do not corrupt the policy early in training. InstructGPT adds a pretraining log-likelihood mix \\(+\\gamma\\,\\mathbb{E}_{x\\sim\\mathcal{D}_{\\mathrm{pretrain}}}[\\log\\pi_\\theta(x)]\\) (<strong>PPO-ptx</strong>) to curb regressions on public NLP benchmarks, achieving the landmark result that human raters preferred its <strong>1.3B</strong> model to <strong>175B</strong> GPT-3."
        },
        {
          "callout": "Keep the two KL roles distinct: \\(\\beta\\,\\mathbb{D}_{\\mathrm{KL}}(\\pi_\\theta\\,\\|\\,\\pi_{\\mathrm{ref}})\\) is a <strong>global</strong> anchor to the frozen SFT model, whereas TRPO's trust region (approximated by PPO's clip \\(\\epsilon\\)) is a <strong>local</strong> step bound around the rollout policy \\(\\pi_{\\theta_{\\mathrm{old}}}\\). PPO's operational pain — 4 models in memory (actor, critic, ref, RM), rollouts, and sensitive hyperparameters — motivates DPO (next) and critic-free GRPO (Lecture 16; full PyTorch mechanics in the Extra policy-gradients lecture).",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "dpo",
      "title": "DPO: RLHF without the reward model",
      "blocks": [
        {
          "p": "Can we drop PPO and on-policy rollouts altogether? Simple shortcuts underperform: prepending <code>[GOOD]</code>/<code>[BAD]</code> control tokens in SFT, training only on preferred answers, or sampling 1,024 completions and taking the best under an RM either ignore the winner–loser contrast or burn huge inference compute. <strong>DPO</strong> (Rafailov et al. 2023) removes both the explicit reward model and the rollout loop with one clean assumption: let \\(\\pi\\) range <em>nonparametrically</em> over all distributions. The KL-regularized objective then has a closed-form maximizer (the same exponential-tilting identity used in Kimi k1.5), which we invert for the <strong>implied reward</strong>:"
        },
        {
          "math": "\\pi^{\\star}(y\\mid x) = \\frac{1}{Z(x)}\\,\\pi_{\\mathrm{ref}}(y\\mid x)\\,\\exp\\!\\left(\\tfrac{1}{\\beta}\\,r(x,y)\\right) \\;\\;\\Longrightarrow\\;\\; r(x,y) = \\beta\\log\\frac{\\pi^{\\star}(y\\mid x)}{\\pi_{\\mathrm{ref}}(y\\mid x)} + \\beta\\log Z(x)"
        },
        {
          "p": "Plug this implied reward into the Bradley-Terry likelihood. Because the intractable partition function \\(Z(x)\\) depends only on the prompt \\(x\\), it cancels in \\(r(x,y_w)-r(x,y_l)\\), leaving a supervised logistic loss directly in \\(\\pi_\\theta\\):"
        },
        {
          "math": "\\mathcal{L}_{\\mathrm{DPO}}(\\theta) = -\\,\\mathbb{E}_{(x,y_w,y_l)\\sim\\mathcal{D}}\\!\\left[\\log\\sigma\\!\\left(\\beta\\log\\frac{\\pi_\\theta(y_w\\mid x)}{\\pi_{\\mathrm{ref}}(y_w\\mid x)} - \\beta\\log\\frac{\\pi_\\theta(y_l\\mid x)}{\\pi_{\\mathrm{ref}}(y_l\\mid x)}\\right)\\right]"
        },
        {
          "math": "\\nabla_\\theta\\mathcal{L}_{\\mathrm{DPO}}(\\theta) = -\\,\\beta\\,\\mathbb{E}_{(x,y_w,y_l)\\sim\\mathcal{D}}\\!\\left[\\sigma\\!\\left(\\hat r_\\theta(x,y_l)-\\hat r_\\theta(x,y_w)\\right)\\!\\left(\\nabla_\\theta\\log\\pi_\\theta(y_w\\mid x)-\\nabla_\\theta\\log\\pi_\\theta(y_l\\mid x)\\right)\\right], \\quad \\hat r_\\theta(x,y)=\\beta\\log\\frac{\\pi_\\theta(y\\mid x)}{\\pi_{\\mathrm{ref}}(y\\mid x)}"
        },
        {
          "p": "The gradient form is the clearest way to read DPO: take a positive step on \\(y_w\\) and a negative step on \\(y_l\\), scaled by how badly the implied reward currently mis-ranks the pair:"
        },
        {
          "code": "import torch.nn.functional as F\n\n# per-sequence summed log-probs (COMPLETION tokens only; prompt & padding masked;\n# ref_logp_* computed under frozen pi_ref with torch.no_grad())\nlogr_w = policy_logp_w - ref_logp_w   # log [ pi_theta(y_w|x) / pi_ref(y_w|x) ]\nlogr_l = policy_logp_l - ref_logp_l   # log [ pi_theta(y_l|x) / pi_ref(y_l|x) ]\nmargin = beta * (logr_w - logr_l)     # implicit-reward margin (r_hat_w - r_hat_l)\nloss   = -F.logsigmoid(margin).mean() # init (pi == ref): -logsigmoid(0) == ln 2 ≈ 0.693",
          "lang": "python"
        },
        {
          "anim": "dpostep"
        },
        {
          "chart": "dpopush"
        },
        {
          "h": "DPO in practice: outer loops, variants, and PPO comparisons"
        },
        {
          "p": "Production open models such as Llama 3 pair DPO with an <strong>expert-iteration outer loop</strong>: generate \\(K\\) candidates per prompt, rejection-sample with an RM into fresh SFT data, run DPO on pairwise preferences, and repeat across rounds. Two notable variants evaluated in Tulu 3 adjust the margin: <strong>SimPO</strong> drops \\(\\pi_{\\mathrm{ref}}\\) entirely, using length-averaged log-probabilities \\(\\frac{\\beta}{|y|}\\log\\pi_\\theta(y\\mid x)\\) minus a target margin \\(\\gamma\\); <strong>length-normalized DPO</strong> keeps \\(\\pi_{\\mathrm{ref}}\\) but divides each log-ratio by \\(|y|\\) to curb length hacking."
        },
        {
          "callout": "<strong>Empirical results are fragile.</strong> Even from the same research group (AI2), Ivison et al. (2024) found well-tuned PPO (<strong>62.8</strong>) beat DPO (<strong>61.0</strong>), whereas Tulu 3's sweep put length-normalized DPO (<strong>57.3</strong>) ahead of PPO (<strong>55.5</strong>), standard DPO (<strong>55.2</strong>), and SimPO (<strong>52.9</strong>). The practical takeaway: contrastive preference gradients are a strong, simple default, and tuning details often outweigh the choice of optimizer.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "pitfalls",
      "title": "Reward over-optimization, mode collapse, and calibration",
      "blocks": [
        {
          "p": "RLHF optimizes a learned <em>proxy</em>, and proxies obey Goodhart's law: push hard enough and proxy reward keeps climbing while true quality turns downward."
        },
        {
          "callout": "<strong>Reward-model over-optimization.</strong> Gao et al. (2023) measured scaling laws across 3M–3B proxy RMs trained on noiseless labels from a synthetic 'gold' RM: proxy and gold still diverge as KL grows (due to finite RM capacity and data), larger RMs delay the turn, and a KL penalty behaves like early stopping rather than lifting the gold-vs-KL frontier. AlpacaFarm (Dubois et al. 2023) observed the same rise-and-fall across Expert Iteration, Best-of-\\(n\\), and PPO under human preferences and noisy LM judges, but not under a noiseless single-prompt GPT-4 judge — confirming preference noise is a second major driver.",
          "kind": "pitfall"
        },
        {
          "chart": "goodhart"
        },
        {
          "h": "Mode collapse, entropy loss, and uncalibration"
        },
        {
          "p": "Because RLHF turns a generative model into a reward-maximizing policy, probability mass collapses onto a few high-scoring responses. Models lose diversity, drop sharply in output entropy (Santurkar et al. showed <code>text-davinci-003</code> spiking near zero entropy), and lose calibration by default. In the GPT-4 technical report, RLHF PPO cut accuracy slightly from <strong>0.82</strong> to <strong>0.78</strong> while degrading expected calibration error (ECE) tenfold from <strong>0.007</strong> to <strong>0.074</strong>; Anthropic's 52B RLHF model similarly became severely overconfident at \\(T=1\\) and required temperature scaling (\\(T=2.5\\)) to recover calibration."
        },
        {
          "list": [
            "Keep the KL budget tight and <strong>early-stop</strong> on an independent evaluation metric, not proxy reward.",
            "<strong>Ensemble</strong> reward models or add length/uncertainty controls to resist exploiting any single RM's blind spots.",
            "Mix in pretraining loss (PPO-ptx) to limit regressions on general capabilities."
          ]
        },
        {
          "callout": "Over-optimization here comes from optimizing a <em>learned</em> reward, and mode collapse starves exploration. If we replace the learned RM with a <em>verifiable</em> reward (exact math answers, unit tests), we can scale RL compute much further — provided we preserve enough entropy to explore hard solutions. That is RLVR, the subject of Lecture 16.",
          "kind": "note"
        }
      ]
    }
  ],
  "takeaways": [
    "Post-training is artisanal and data-dominated: SFT uses response-masked cross-entropy to surface latent pretraining behaviors across chat, detail, and agentic tool-use traces (Nemotron).",
    "Style confounds preference evals (Flan V2: 50.6% MMLU / 3.2% AlpacaEval vs. ShareGPT: 49.3% / 70.5%; humans prefer longer answers 62% and lists 69% of the time); SFT on unknown tail facts induces hallucination (Gekhman et al.); ~500 targeted safety examples sharply cut unsafe compliance, balancing violation rate against false refusal.",
    "Mid-training mixes high-quality and instruction data into the LR decay stage (unmasked, as in MiniCPM/JetMoE) before a short SFT round, scaling instruction tuning without forgetting and giving labs a ~10× cheaper ablation testbed for data mixtures.",
    "RLHF shifts from imitation to reward maximization, exploiting the generation–verification gap (Zhang et al. 2023; proof checking) with preference data from a two-tier specialist pyramid ($50–$120/hr experts alongside crowdwork) and RLAIF judges (GPT-4 Spearman 0.98) — while guarding against demographic shifts, expert-vs-crowd gaps, and length inflation.",
    "Bradley-Terry RM + reverse-KL leash \\(\\max\\,\\mathbb{E}[r_\\phi] - \\beta\\,\\mathbb{D}_{\\mathrm{KL}}(\\pi_\\theta\\,\\|\\,\\pi_{\\mathrm{ref}})\\) is optimized on-policy with PPO/PPO-ptx (1.3B beat 175B GPT-3 on human preference), keeping the global \\(\\pi_{\\mathrm{ref}}\\) leash distinct from PPO's local clip around \\(\\pi_{\\theta_{\\mathrm{old}}}\\).",
    "DPO inverts the nonparametric optimum \\(\\pi^*\\propto\\pi_{\\mathrm{ref}}\\exp(r/\\beta)\\), cancelling \\(Z(x)\\) in Bradley-Terry for a supervised pairwise loss (init \\(\\ln 2\\approx 0.693\\)) whose gradient weights \\(\\nabla\\log\\pi(y_w)-\\nabla\\log\\pi(y_l)\\) by \\(\\sigma(\\hat r_l-\\hat r_w)\\); Llama 3 iterates it with rejection sampling, and Tulu 3 highlights SimPO and length-normalized DPO.",
    "Learned-reward RLHF hits Goodhart over-optimization (Gao et al.; AlpacaFarm) and mode collapse — slashing entropy and degrading calibration (GPT-4 ECE 0.007 → 0.074) — setting up verifiable rewards in Lecture 16."
  ],
  "references": [
    {
      "label": "CS336 Spring 2026 Lecture 15 slides (Hashimoto)",
      "url": "https://github.com/stanford-cs336/lectures/blob/main/lecture_15.pdf"
    },
    {
      "label": "Ouyang et al. 2022 — InstructGPT",
      "url": "https://arxiv.org/abs/2203.02155"
    },
    {
      "label": "Stiennon et al. 2020 — Learning to summarize from human feedback",
      "url": "https://arxiv.org/abs/2009.01325"
    },
    {
      "label": "Wang et al. 2023 — How Far Can Camels Go? (Tülu / SFT data comparison)",
      "url": "https://arxiv.org/abs/2306.04751"
    },
    {
      "label": "Lambert et al. 2024 — Tülu 3: Pushing Frontiers in Open LM Post-Training",
      "url": "https://arxiv.org/abs/2411.15124"
    },
    {
      "label": "Hu et al. 2024 — MiniCPM (WSD & mid-training decay mixture)",
      "url": "https://arxiv.org/abs/2404.06395"
    },
    {
      "label": "Gekhman et al. 2024 — Does fine-tuning LLMs on new knowledge encourage hallucinations?",
      "url": "https://arxiv.org/abs/2405.05904"
    },
    {
      "label": "Bianchi et al. 2023 — Safety-tuned LLaMAs",
      "url": "https://arxiv.org/abs/2309.07875"
    },
    {
      "label": "Zhang et al. 2023 — Benchmarking LLMs for news summarization",
      "url": "https://arxiv.org/abs/2301.13848"
    },
    {
      "label": "Santurkar et al. 2023 — Whose opinions do language models reflect?",
      "url": "https://arxiv.org/abs/2303.17548"
    },
    {
      "label": "Hosking, Blunsom & Bartolo 2024 — Human feedback is not gold standard",
      "url": "https://arxiv.org/abs/2309.16349"
    },
    {
      "label": "Schulman et al. 2017 — Proximal Policy Optimization",
      "url": "https://arxiv.org/abs/1707.06347"
    },
    {
      "label": "Rafailov et al. 2023 — Direct Preference Optimization",
      "url": "https://arxiv.org/abs/2305.18290"
    },
    {
      "label": "Ivison et al. 2024 — Unpacking DPO and PPO",
      "url": "https://arxiv.org/abs/2406.09279"
    },
    {
      "label": "Gao et al. 2023 — Scaling laws for reward model overoptimization",
      "url": "https://arxiv.org/abs/2210.10760"
    },
    {
      "label": "Dubois et al. 2023 — AlpacaFarm",
      "url": "https://arxiv.org/abs/2305.14387"
    },
    {
      "label": "Singhal et al. 2024 — Investigating length correlations in RLHF",
      "url": "https://arxiv.org/abs/2310.03716"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "SFT",
      "q": "An agentic SFT trace has 900 system tokens, 20 user tokens, 650 tool-output tokens, and 190 assistant tokens (prose + tool calls). Which tokens normally carry loss in final SFT?",
      "options": [
        "All 1,760 tokens, so the model learns how files and users look",
        "The 840 tool-output and assistant tokens after the user prompt",
        "Only the 190 assistant tokens, including tool calls and turn ends",
        "Only the prose tokens inside the assistant turns, masking tool calls"
      ],
      "answer": 2,
      "explain": "Final SFT masks system, user, and tool-output tokens so the model conditions on them without learning to invent file contents or user turns. Assistant tool calls and turn-ending tokens must carry loss because the model generates them."
    },
    {
      "id": 2,
      "section": "SFT data",
      "q": "On LLaMA 13B, two SFT mixes score ~50% on MMLU, yet one wins 70% on AlpacaEval while the other wins 3%, with completions 10× longer. What is the main lesson?",
      "options": [
        "AlpacaEval measures deeper reasoning that MMLU fails to capture",
        "Style and verbosity strongly sway preference judges without raising capability",
        "Longer completions always improve factual accuracy on open-ended tasks",
        "Human raters are immune to length effects, unlike GPT-based judges"
      ],
      "answer": 1,
      "explain": "Wang et al. saw Flan V2 (50.6% MMLU, 3.2% AlpacaEval) vs. ShareGPT (49.3% MMLU, 70.5% AlpacaEval), and Dubois et al. showed both humans (62%) and GPT judges (64%) favor longer outputs. Evaluate style separately from capability."
    },
    {
      "id": 3,
      "section": "SFT data",
      "q": "A base model knows nothing about an obscure paper, yet your SFT set includes a correct answer citing it. What is the primary risk?",
      "options": [
        "The model learns the citation fast and repeats it on unrelated topics",
        "The model refuses future questions about papers it actually knows",
        "The model absorbs the new fact but forgets general formatting rules",
        "The model generalizes the confident citation format and invents references"
      ],
      "answer": 3,
      "explain": "The template ('emit a formal citation') generalizes faster than an unknown tail fact. Gekhman et al. showed unknown facts are learned slowly and that fitting them drives up hallucination on other questions."
    },
    {
      "id": 4,
      "section": "SFT data",
      "q": "Adding ~500 targeted safety examples sharply reduces unsafe compliance on a capable base model. What competing failure mode must be tracked alongside it?",
      "options": [
        "False refusals on benign prompts that share sensitive keywords",
        "Loss of all coding and math ability from updating on 500 examples",
        "A sudden jump in output length across all non-safety prompts",
        "Complete failure to refuse any jailbreak not seen verbatim in training"
      ],
      "answer": 0,
      "explain": "Safety SFT balances violation rate against false refusal rate (for example, refusing 'how do I kill a Python process?'). Bianchi et al. showed ~500 examples give broad safety gains, while fine-grained boundaries still need broader data."
    },
    {
      "id": 5,
      "section": "Mid-training",
      "q": "Why do teams mix high-quality and instruction data into the learning-rate decay phase (mid-training) and run ablations there?",
      "options": [
        "Decay runs mask prompt tokens, which cuts memory cost by half",
        "Decay runs are ~10× shorter and curb forgetting while scaling SFT",
        "High-quality corpora like Wikipedia have enough tokens for full pretraining",
        "Mid-training removes the need for any preference optimization afterward"
      ],
      "answer": 1,
      "explain": "Mixing instruction and curated data with pretraining text during decay scales instruction tuning without catastrophic forgetting, and shorter decay runs make data-mixture ablations affordable. Mid-training is unmasked and Wikipedia lacks tokens for full pretraining."
    },
    {
      "id": 6,
      "section": "Why RL",
      "q": "Labelers write mediocre answers but reliably judge which of two answers is better. Why can RLHF surpass their writing while SFT's objective does not?",
      "options": [
        "SFT's optimum is the demonstrator distribution; RLHF optimizes a reward",
        "SFT lacks a KL penalty; RLHF's KL term pushes the policy above SFT",
        "SFT trains on one example per prompt; RLHF averages all prompt losses",
        "SFT masks prompt tokens; RLHF scores both prompts and completions"
      ],
      "answer": 0,
      "explain": "SFT cross-entropy is minimized by cloning the demonstrator distribution, flaws included. RLHF maximizes a reward learned from comparisons, so it can favor outputs stronger than any demonstration. The KL term holds the policy back rather than pushing it forward."
    },
    {
      "id": 7,
      "section": "Why RL",
      "q": "Which empirical finding is direct evidence of a generation–verification gap in humans?",
      "options": [
        "Crowdworkers prefer bulleted lists over plain paragraphs in summaries",
        "A reward model fits its training pairs well but fails on new prompts",
        "A writer prefers the language model's summary to the one they wrote",
        "A policy takes more compute to sample a summary than to score one"
      ],
      "answer": 2,
      "explain": "In Zhang et al. (2023), a freelance writer who had written reference summaries preferred Instruct Davinci's summaries 57% of the time, showing judging can outstrip writing."
    },
    {
      "id": 8,
      "section": "RLHF data",
      "q": "Your crowdsourced preference pool has high inter-annotator agreement on assertive model answers. Why is that still not proof of factual accuracy?",
      "options": [
        "Agreement only works for Likert scales and fails on pairwise rankings",
        "High agreement implies annotators had too much time per comparison",
        "Crowdworkers always disagree with experts on formatting and style",
        "Agreement measures variance, not shared bias or covert LLM use"
      ],
      "answer": 3,
      "explain": "Inter-annotator agreement tracks consistency, not truth: all raters can share formatting bias, miss factuality errors on assertive outputs (Hosking et al. found 16–22% gaps vs. experts), or consult the same LLM."
    },
    {
      "id": 9,
      "section": "Reward model",
      "q": "A Bradley-Terry reward model gives \\(r(x,y_w)=2\\) and \\(r(x,y_l)=1\\). What is \\(P(y_w\\succ y_l\\mid x)\\)?",
      "options": [
        "About 0.73",
        "About 0.88",
        "About 0.27",
        "About 0.67"
      ],
      "answer": 0,
      "explain": "\\(\\sigma(2-1)=1/(1+e^{-1})\\approx 0.73\\). The ratio \\(2/(2+1)\\) gives 0.67, \\(\\sigma(2)\\) alone gives 0.88, and reversing the sign gives 0.27."
    },
    {
      "id": 10,
      "section": "Reward model",
      "q": "You increase \\(\\beta\\) sharply in \\(\\mathbb{E}[r_\\phi]-\\beta\\,\\mathbb{D}_{\\mathrm{KL}}(\\pi_\\theta\\,\\|\\,\\pi_{\\mathrm{ref}})\\). What happens to the optimal policy?",
      "options": [
        "The reward model's weights shrink toward the SFT reference policy",
        "The policy drifts further from SFT and achieves higher proxy reward",
        "The policy stays closer to SFT and gives up some proxy reward",
        "The policy collapses faster onto a single high-scoring completion"
      ],
      "answer": 2,
      "explain": "A larger \\(\\beta\\) tightens the KL leash to \\(\\pi_{\\mathrm{ref}}\\), trading away proxy reward to stay close to the SFT model. The reward model \\(r_\\phi\\) is frozen during policy optimization."
    },
    {
      "id": 11,
      "section": "PPO",
      "q": "A token has \\(\\hat{A}=+1\\), \\(\\epsilon=0.2\\), and probability ratio \\(\\rho=1.5\\). What does PPO's clipped term produce?",
      "options": [
        "1.5, with a gradient pushing \\(\\rho\\) higher",
        "1.2, with a gradient pulling \\(\\rho\\) lower",
        "1.5, with zero gradient",
        "1.2, with zero gradient"
      ],
      "answer": 3,
      "explain": "\\(\\min(1.5,\\,1.2)=1.2\\). Because the clipped branch is constant in \\(\\theta\\), this term removes the incentive to raise \\(\\rho\\) further without actively pulling it back."
    },
    {
      "id": 12,
      "section": "DPO",
      "q": "When you replace PPO with DPO in an alignment pipeline, which components are removed?",
      "options": [
        "The reference model, the critic, and the rollout loop",
        "The reward model, the critic, and the rollout loop",
        "The reward model, the reference model, and the critic",
        "The preference pairs, the critic, and the reward model"
      ],
      "answer": 1,
      "explain": "DPO trains directly on preference pairs using \\(\\pi_\\theta\\) and the frozen \\(\\pi_{\\mathrm{ref}}\\), removing the explicit reward model, value critic, and on-policy sampling loop."
    },
    {
      "id": 13,
      "section": "DPO",
      "q": "Why does DPO never have to evaluate the partition function \\(Z(x)\\) from \\(\\pi^*(y\\mid x)\\)?",
      "options": [
        "It equals 1 whenever \\(\\pi_\\theta\\) is initialized from \\(\\pi_{\\mathrm{ref}}\\)",
        "It is independent of the prompt, so its gradient with respect to \\(\\theta\\) is zero",
        "It depends only on the prompt \\(x\\), so it cancels in \\(r(x,y_w)-r(x,y_l)\\)",
        "It is approximated by a single Monte Carlo sample from \\(\\pi_{\\mathrm{ref}}\\)"
      ],
      "answer": 2,
      "explain": "The implied reward is \\(\\beta\\log(\\pi^*/\\pi_{\\mathrm{ref}})+\\beta\\log Z(x)\\). Because \\(Z(x)\\) is identical for \\(y_w\\) and \\(y_l\\) on the same prompt, it cancels in the Bradley-Terry difference."
    },
    {
      "id": 14,
      "section": "DPO",
      "q": "DPO assigns implied rewards (chosen, rejected) of (3, 0) to pair 1 and (0, 3) to pair 2. How do their gradient weights compare?",
      "options": [
        "Pair 2's weight is about 20× larger than pair 1's",
        "Both weights are equal because both pairs have magnitude gap 3",
        "Pair 1's weight is about 20× larger than pair 2's",
        "Pair 2's weight is about 3× larger than pair 1's"
      ],
      "answer": 0,
      "explain": "The weight is \\(\\sigma(\\hat r_l-\\hat r_w)\\): \\(\\sigma(-3)\\approx 0.047\\) for pair 1 versus \\(\\sigma(3)\\approx 0.953\\) for pair 2, a ratio of ~20. Mis-ranked pairs dominate the update."
    },
    {
      "id": 15,
      "section": "Pitfalls",
      "q": "In Gao et al.'s synthetic gold-RM experiment, what happens as the policy moves further in KL from the initial model?",
      "options": [
        "Gold score keeps rising while proxy score peaks and falls",
        "Proxy score keeps rising while gold score peaks and falls",
        "Proxy and gold scores rise together and plateau together",
        "Both scores fall immediately because the KL term dominates"
      ],
      "answer": 1,
      "explain": "Even with noiseless gold labels, finite proxy RM capacity and data let the policy find outputs the proxy over-scores (Goodhart's law): proxy reward keeps climbing while gold quality turns down."
    },
    {
      "id": 16,
      "section": "Pitfalls",
      "q": "GPT-4's expected calibration error jumped from 0.007 (pretrained) to 0.074 after RLHF PPO, and RLHF models show sharp entropy drops. Why does this happen?",
      "options": [
        "Bradley-Terry rewards only accept two tokens per prompt, shrinking the vocabulary",
        "The KL leash forces the model to copy the SFT distribution with lower confidence",
        "Masking prompt tokens during SFT removes the model's ability to estimate probabilities",
        "Maximizing reward concentrates mass on high-scoring modes rather than modeling a distribution"
      ],
      "answer": 3,
      "explain": "RLHF optimizes a policy for expected reward rather than matching a data distribution, causing mode collapse, lower entropy, and overconfident, uncalibrated probabilities — which also hurts exploration in later RLVR."
    }
  ]
});
