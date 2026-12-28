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
  "overview": "A pretrained model continues text. This lecture turns it into an assistant that follows instructions. <strong>Supervised fine-tuning (SFT)</strong> trains on example answers, and <strong>mid-training</strong> moves some of that data into the end of pretraining. <strong>RLHF</strong> learns from human comparisons instead, through <strong>PPO</strong> or the simpler <strong>DPO</strong>. The last section shows what goes wrong when a learned reward is optimized too hard.",
  "sections": [
    {
      "id": "base-to-instruct",
      "title": "From base model to instruction follower",
      "blocks": [
        {
          "p": "Ask a base model a question and it may answer it. It may also write three more questions, because both are plausible web text. Pretraining taught it to <em>continue</em> documents. Post-training draws out and steers abilities that pretraining already put there, so that the model does what you ask. This lecture gets from GPT-3 to something like ChatGPT; Lecture 16 goes on to reasoning models."
        },
        {
          "p": "The algorithms are public. The data mixtures, rating instructions and quality control mostly are not, and many open recipes lean on answers from stronger models. That is why the lecture still uses papers from 2020 to 2022, such as InstructGPT: they show how the labeling was actually done."
        },
        {
          "p": "InstructGPT set the basic order. First <strong>imitate</strong> good answers (SFT), then <strong>optimize</strong> for what people prefer (RLHF). Newer recipes start feeding in instruction data at the end of pretraining (mid-training) and add RL for reasoning (Lecture 16). SFT itself is the pretraining loss on pairs of a prompt \\(x\\) and a good answer \\(y\\), usually counted only on the answer's tokens:"
        },
        {
          "math": "\\mathcal{L}_{\\mathrm{SFT}}(\\theta) \\;=\\; -\\,\\mathbb{E}_{(x,y)\\sim\\mathcal{D}}\\!\\left[\\,\\sum_{t=1}^{|y|}\\log \\pi_\\theta\\!\\left(y_t \\mid x,\\, y_{<t}\\right)\\right]"
        },
        {
          "callout": "SFT uses the same next-token loss as pretraining, so nearly everything depends on the <strong>data</strong>. It is best at choosing persona, format and interface, and works with abilities the base model already has.",
          "kind": "key"
        }
      ]
    },
    {
      "id": "sft-data",
      "title": "SFT data: style, hallucination and safety",
      "blocks": [
        {
          "p": "Open instruction data has moved from terse academic tasks to chat, then to longer and more detailed answers, and recently to tool use and agent traces:"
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
          "p": "In an agent trace, the assistant writes only a small part of the text. The rest is system prompt, tool lists and file contents. So the loss is counted only on the assistant's turns, including tool calls and the token that ends a turn. Without this mask, most of the gradient would teach the model to invent user requests and file contents:"
        },
        {
          "anim": "lossmask"
        },
        {
          "h": "Style is not capability"
        },
        {
          "p": "Longer answers win comparisons. In AlpacaFarm (Dubois et al. 2023), people preferred the longer answer <strong>62%</strong> of the time, and simulated GPT judges <strong>64%</strong>. Now fine-tune LLaMA 13B on two datasets (Wang et al. 2023). ShareGPT's answers average 358 tokens, Flan V2's only 31. On AlpacaEval, where a GPT judge compares answers, the ShareGPT model wins 70.5% and the Flan model 3.2%. On MMLU, a knowledge test, they score 49.3% and 50.6%. A preference score alone cannot tell you which model knows more, so measure style and capability separately."
        },
        {
          "h": "Tail knowledge and hallucination"
        },
        {
          "p": "One OpenAssistant answer about monopsony ends with a citation, <em>Bivens &amp; Mishel 2013</em>. Training on it teaches two things: that one fact, and the habit of ending with a citation. If the base model has never seen the paper, the habit is the easier one to learn. Gekhman et al. (2024) measured this on closed-book questions. Unknown facts were learned much more slowly than known ones, and once training ran long enough to fit them, the model got worse at other questions. RL can do better in principle, since it rewards a citation only when the model gets it right, but it cannot supply missing knowledge."
        },
        {
          "callout": "A factually <strong>correct</strong> example can still make a model less truthful. If the base model lacks the fact, it learns the confident format and uses it on questions it cannot answer.",
          "kind": "pitfall"
        },
        {
          "h": "Safety tuning: violation rate vs. false refusal"
        },
        {
          "p": "Safety tuning has two error rates. The <strong>violation rate</strong> counts harmful requests the model helps with. The <strong>false refusal rate</strong> counts harmless ones it declines, such as 'how do I kill a Python process?'. Lowering one tends to raise the other, and larger models separate the two kinds of request better. The first gains are cheap: about <strong>500</strong> safety examples sharply cut harmful answers in Bianchi et al. (2023). The borderline cases take more. Tulu 3 uses about 64,000 examples, many of them built from jailbreak tactics found in real chat logs."
        }
      ]
    },
    {
      "id": "mid-training",
      "title": "Mid-training: scaling instruction data in the decay phase",
      "blocks": [
        {
          "p": "Suppose you have far more instruction, math and code data than a short SFT run can use. Training on it alone for a long time makes the model forget what pretraining taught it. <strong>Mid-training</strong> mixes this data into the last part of pretraining instead, while the learning rate is falling. MiniCPM and JetMoE described it in 2024, and it is now common practice:"
        },
        {
          "list": [
            "<strong>Stable pretraining:</strong> broad web text and code at the peak learning rate.",
            "<strong>Mid-training (learning-rate decay):</strong> the same stream, with curated and instruction data mixed in. The loss usually covers every token.",
            "<strong>Final SFT:</strong> a short run on conversations, with the loss only on the assistant's turns."
          ]
        },
        {
          "p": "MiniCPM published both mixtures. The stable stage is web text, code and a little math and science. In the decay stage the raw web share shrinks, and Wikipedia (6.7%), mixed SFT data (4.8%) and code SFT data (3.8%) come in. So a modern 'base' model has already seen chat data, and the line between pretraining and post-training is blurry."
        },
        {
          "callout": "<strong>The decay stage is also a cheap data lab.</strong> It is much shorter than pretraining, so a team can test roughly 10 mixtures for the price of one full run, and use the results to improve the main pretraining mix too. Training on the best sources alone is not an option, because there is not enough Wikipedia.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "rlhf-data",
      "title": "From imitation to optimization, and RLHF data",
      "blocks": [
        {
          "p": "SFT imitates. Its target is the distribution of answers that people wrote, mistakes included. RLHF optimizes. It treats the model as a <strong>policy</strong>, something that acts and gets a score, and maximizes the expected reward \\(\\mathbb{E}_{y\\sim\\pi}[R(x,y)]\\). Nothing in that goal asks it to keep the whole distribution: it may put all its mass on one high-scoring answer."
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
                "demonstrations (write the answer)",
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
          "h": "Why optimize: judging is easier than writing"
        },
        {
          "p": "People can recognize a better answer than they can write, and they don't always write what they would prefer. In a news-summarization study (Zhang et al. 2023), raters compared summaries by paid freelance writers with a language model's and split almost evenly, 50.4% to 49.6%. One of the raters had also written summaries for the study, and still chose the model's 57% of the time. In math the gap is clearer: checking a proof is usually much easier than finding one. This is the <strong>generation–verification gap</strong>."
        },
        {
          "h": "Collecting preference data"
        },
        {
          "p": "The usual setup samples several answers from the SFT model and asks raters which is better. InstructGPT's raters looked for <em>helpful, truthful and harmless</em> answers. Working conditions limit what such labels can say: Google Bard's raters protested that they had to fact-check long answers in under a minute."
        },
        {
          "p": "Cheap crowdwork still exists, but more of the work now goes to educated and specialist raters. In a survey of one platform, Scale AI's Outlier, 44% had a bachelor's degree, 32% a master's and 9% a doctorate. Highly skilled legal, medical and engineering raters in the US earn roughly $115 to $120 an hour. Three problems remain:"
        },
        {
          "list": [
            "<strong>Hidden AI use:</strong> raters can paste the task into a chatbot, and it is hard to stop them. High agreement does not rule it out. Agreement measures <em>variance</em>, and raters who all ask the same model share its <em>bias</em>.",
            "<strong>Who the raters are:</strong> on opinion polls, base models answered most like Protestant and Catholic respondents, while RLHF models moved toward Buddhist, Hindu and atheist ones (Santurkar et al. 2023). About half of InstructGPT's labelers were Southeast Asian.",
            "<strong>Confident errors:</strong> crowdworkers reported fewer factual errors than experts did, by 16 percentage points on normal answers and 22 points on answers written in an assertive tone (Hosking et al. 2024)."
          ]
        },
        {
          "h": "AI feedback (RLAIF)"
        },
        {
          "p": "Human labels are slow and expensive, so many projects let a strong model be the judge. In AlpacaFarm, ranking systems by simulated GPT votes gave nearly the same order as human votes (Spearman correlation 0.98) at roughly a tenth of the cost. Zephyr 7B and Tulu 3 were trained on AI preferences. Constitutional AI also has the model critique and revise its own answers against written principles. This is a good way to catch up with a stronger model. Getting past it needs human experts or tasks a program can check."
        },
        {
          "p": "Human and AI judges share one weakness: both like length. In one example, RLHF turned a 59-token answer into a 243-token one (Singhal et al. 2024)."
        }
      ]
    },
    {
      "id": "reward-modeling",
      "title": "Reward model, KL leash and PPO",
      "blocks": [
        {
          "p": "You cannot maximize a pile of comparisons directly. The <strong>Bradley-Terry</strong> model turns them into scores. Each answer gets a scalar reward \\(r_\\phi\\), and the chance that one answer beats another depends only on the difference. A gap of 0 is a coin flip; a gap of 2 means the better answer wins about 88% of the time:"
        },
        {
          "math": "P\\!\\left(y_w \\succ y_l \\mid x\\right) \\;=\\; \\sigma\\!\\left(r_\\phi(x,y_w)-r_\\phi(x,y_l)\\right) \\;=\\; \\frac{1}{1+\\exp\\!\\left(-\\left(r_\\phi(x,y_w)-r_\\phi(x,y_l)\\right)\\right)}"
        },
        {
          "p": "The <strong>reward model</strong> is a language model with a scalar output, trained to make the observed choices likely:"
        },
        {
          "math": "\\mathcal{L}_{\\mathrm{RM}}(\\phi) \\;=\\; -\\,\\mathbb{E}_{(x,\\,y_w,\\,y_l)\\sim\\mathcal{D}}\\!\\left[\\log \\sigma\\!\\left(r_\\phi(x,y_w)-r_\\phi(x,y_l)\\right)\\right]"
        },
        {
          "p": "Now train the policy to maximize \\(r_\\phi\\). The reward model has only seen answers close to what the SFT model writes, so a policy that wanders off finds answers it scores far too high. The remedy is to charge for wandering. The <strong>KL divergence</strong> measures how far the policy's distribution is from a reference, here the frozen SFT model \\(\\pi_{\\mathrm{ref}}\\):"
        },
        {
          "math": "\\max_{\\pi_\\theta}\\;\\; \\mathbb{E}_{x\\sim\\mathcal{D}}\\!\\left[\\,\\mathbb{E}_{y\\sim\\pi_\\theta(\\cdot\\mid x)}\\!\\left[r_\\phi(x,y)\\right] \\;-\\; \\beta\\,\\mathbb{D}_{\\mathrm{KL}}\\!\\left(\\pi_\\theta(\\cdot\\mid x)\\;\\|\\;\\pi_{\\mathrm{ref}}(\\cdot\\mid x)\\right)\\right]"
        },
        {
          "callout": "\\(\\beta\\) sets how tight the leash is: too small and the policy exploits the reward model's errors, too large and it stays the SFT model. The policy comes first in this KL (the 'reverse' direction). It can therefore be estimated from the policy's own samples, and it punishes answers that \\(\\pi_{\\mathrm{ref}}\\) finds very unlikely.",
          "kind": "key"
        },
        {
          "chart": "leash"
        },
        {
          "p": "The other remedy is fresh labels. Samples from the updated policy show where the reward model is wrong, and new comparisons correct it:"
        },
        {
          "anim": "rlhfloop"
        },
        {
          "h": "Policy gradient, TRPO, PPO"
        },
        {
          "p": "The reward scores finished text, and you cannot backpropagate through the sampling step that produced it. The <strong>policy gradient</strong> avoids this: sample answers, then raise the log-probability of each in proportion to its reward."
        },
        {
          "math": "\\nabla_\\theta\\,\\mathbb{E}_{z\\sim\\pi_\\theta}\\!\\left[R(z)\\right] \\;=\\; \\mathbb{E}_{z\\sim\\pi_\\theta}\\!\\left[\\,R(z)\\,\\nabla_\\theta \\log \\pi_\\theta(z)\\,\\right]"
        },
        {
          "p": "This is noisy, and every update needs new samples, which are slow to generate. <strong>TRPO</strong> reuses one batch for several updates. It reweights by the ratio \\(\\rho_t\\) of new to old probability and limits the KL between the old and new policies. Enforcing that limit is complicated, so <strong>PPO</strong> (Schulman et al. 2017) clips the ratio instead. It maximizes:"
        },
        {
          "math": "L^{\\mathrm{CLIP}}(\\theta) = \\mathbb{E}_t\\!\\left[\\min\\!\\left(\\rho_t\\,\\hat{A}_t,\\; \\mathrm{clip}\\!\\left(\\rho_t,\\,1-\\epsilon,\\,1+\\epsilon\\right)\\hat{A}_t\\right)\\right], \\quad \\rho_t = \\frac{\\pi_\\theta(a_t\\mid s_t)}{\\pi_{\\theta_{\\mathrm{old}}}(a_t\\mid s_t)}"
        },
        {
          "p": "The <strong>advantage</strong> \\(\\hat{A}_t\\) says how much better things went than expected. The expectation comes from a second network, the <strong>critic</strong>. For a good token (\\(\\hat{A}_t>0\\)), raising \\(\\rho_t\\) above \\(1+\\epsilon\\) earns nothing more, so the gradient there is zero."
        },
        {
          "p": "InstructGPT also mixes the pretraining loss back in (<strong>PPO-ptx</strong>), because RLHF alone made the model worse at standard NLP tasks. Raters preferred the resulting 1.3B model to the 175B GPT-3."
        },
        {
          "callout": "<strong>What PPO gives and what it costs.</strong> It scores fresh answers from the current policy, and it works with any scalar reward. In return you hold four large models in memory (policy, critic, reference, reward model), wait for slow generation and tune sensitive hyperparameters. Note the two separate limits: the KL penalty is a <strong>global</strong> anchor to the frozen SFT model, and the clip is a <strong>local</strong> limit around the policy that generated the batch. These costs led to DPO (next) and to GRPO, which has no critic (Lecture 16).",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "dpo",
      "title": "DPO: RLHF without the reward model",
      "blocks": [
        {
          "p": "Can you skip RL? People tried simpler routes. Put a <code>[GOOD]</code> or <code>[BAD]</code> token in front of answers and run SFT, or run SFT on the preferred answers only: neither worked well. Sample 1,024 answers and keep the one the reward model likes best: this works, but you pay for 1,024 generations on every request."
        },
        {
          "p": "<strong>DPO</strong> (Rafailov et al. 2023) removes the reward model and the sampling loop. Assume the policy can be any distribution at all (<em>nonparametric</em>). The KL-regularized objective then has an exact solution: take the reference and multiply each answer's probability by \\(e^{r/\\beta}\\), then normalize. Read the formula backwards and every policy has an <strong>implied reward</strong>:"
        },
        {
          "math": "\\pi^{\\star}(y\\mid x) = \\frac{1}{Z(x)}\\,\\pi_{\\mathrm{ref}}(y\\mid x)\\,\\exp\\!\\left(\\tfrac{1}{\\beta}\\,r(x,y)\\right) \\;\\;\\Longrightarrow\\;\\; r(x,y) = \\beta\\log\\frac{\\pi^{\\star}(y\\mid x)}{\\pi_{\\mathrm{ref}}(y\\mid x)} + \\beta\\log Z(x)"
        },
        {
          "p": "Put this reward into Bradley-Terry. The normalizer \\(Z(x)\\) sums over all possible answers and cannot be computed, but it depends only on the prompt, so it cancels in \\(r(x,y_w)-r(x,y_l)\\). What remains is a supervised loss on preference pairs:"
        },
        {
          "math": "\\mathcal{L}_{\\mathrm{DPO}}(\\theta) = -\\,\\mathbb{E}_{(x,y_w,y_l)\\sim\\mathcal{D}}\\!\\left[\\log\\sigma\\!\\left(\\beta\\log\\frac{\\pi_\\theta(y_w\\mid x)}{\\pi_{\\mathrm{ref}}(y_w\\mid x)} - \\beta\\log\\frac{\\pi_\\theta(y_l\\mid x)}{\\pi_{\\mathrm{ref}}(y_l\\mid x)}\\right)\\right]"
        },
        {
          "p": "The gradient shows what this does. Raise the winner \\(y_w\\), lower the loser \\(y_l\\), and weight the pair by how badly the implied reward ranks it now:"
        },
        {
          "math": "\\nabla_\\theta\\mathcal{L}_{\\mathrm{DPO}}(\\theta) = -\\,\\beta\\,\\mathbb{E}_{(x,y_w,y_l)\\sim\\mathcal{D}}\\!\\left[\\sigma\\!\\left(\\hat r_\\theta(x,y_l)-\\hat r_\\theta(x,y_w)\\right)\\!\\left(\\nabla_\\theta\\log\\pi_\\theta(y_w\\mid x)-\\nabla_\\theta\\log\\pi_\\theta(y_l\\mid x)\\right)\\right], \\quad \\hat r_\\theta(x,y)=\\beta\\log\\frac{\\pi_\\theta(y\\mid x)}{\\pi_{\\mathrm{ref}}(y\\mid x)}"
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
          "h": "DPO in practice"
        },
        {
          "p": "DPO needs two models and an ordinary training loop, so it spread quickly. Two variants change the score. <strong>Length-normalized DPO</strong> divides each log-ratio by the answer's length \\(|y|\\), so a long answer no longer gets a large score from its length alone. <strong>SimPO</strong> also drops the reference model: it compares \\(\\frac{\\beta}{|y|}\\log\\pi_\\theta(y\\mid x)\\) for the two answers and asks for a margin \\(\\gamma\\)."
        },
        {
          "p": "The weakness is stale data. The pairs came from an earlier model, and as the policy moves it trains on answers it would no longer write. The loss also sees only the margin, which can grow while <em>both</em> answers become less likely. Llama 3 therefore ran DPO in an outer loop of six rounds: sample from the current model, add the best answers to the SFT data, collect new preference pairs, train again."
        },
        {
          "table": {
            "head": [
              "Method",
              "Models in memory",
              "Pros",
              "Cons"
            ],
            "rows": [
              [
                "<strong>PPO</strong>",
                "4 (policy, critic, reference, reward model)",
                "trains on its own fresh answers; works with any scalar reward",
                "memory, slow generation, delicate tuning"
              ],
              [
                "<strong>Offline DPO</strong> and its variants",
                "2 (policy, reference); 1 for SimPO",
                "one supervised loss; no reward model, critic or sampling",
                "pairs go stale; margin can grow while \\(\\pi_\\theta(y_w\\mid x)\\) falls"
              ],
              [
                "<strong>Iterated DPO</strong> (Llama 3)",
                "2 during DPO, plus a reward model between rounds",
                "pairs come from a recent policy, without PPO's machinery",
                "needs new samples and new preference labels each round"
              ]
            ]
          }
        },
        {
          "callout": "<strong>Which one wins?</strong> Two studies from the same institute (AI2) disagree. In Ivison et al. (2024), PPO beat DPO on a 13B model, 62.2 to 61.0. In Tulu 3's comparison, SimPO (at most 52.9), DPO (55.2) and PPO (at most 55.5) all scored below the 55.7 of the model they started from. Only length-normalized DPO beat it, with 57.3, and it was also tuned the most. Data and tuning can matter more than the choice of algorithm.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "pitfalls",
      "title": "Over-optimization, mode collapse and calibration",
      "blocks": [
        {
          "p": "The reward model stands in for what people want. Push on it hard enough and its score keeps rising while real quality falls. This is Goodhart's law: a measure that becomes a target stops being a good measure."
        },
        {
          "callout": "<strong>Measured in a controlled setting.</strong> Gao et al. (2023) let a 6B 'gold' reward model play the human, trained smaller proxies on its labels, and optimized against the proxies. As the policy moved away from its start, the proxy's score kept rising while the gold score rose and then fell. Larger proxies delayed the fall. A KL penalty only acted like stopping early. AlpacaFarm saw the same rise and fall with human labels, and with simulated labels that had noise added, but not with a clean GPT-4 judge. So label noise is a second cause.",
          "kind": "pitfall"
        },
        {
          "chart": "goodhart"
        },
        {
          "h": "Mode collapse and lost calibration"
        },
        {
          "p": "A policy that maximizes reward has no reason to stay varied. Its probability piles up on a few high-scoring answers, and its output becomes repetitive. It also loses <strong>calibration</strong>. A calibrated model that says 80% is right 80% of the time. On an MMLU subset, GPT-4's expected calibration error (the average gap between confidence and accuracy) went from 0.007 before post-training to 0.074 after it. For Anthropic's 52B RLHF model, raising the temperature to 2.5 repaired most of the damage."
        },
        {
          "list": [
            "Limit the KL, and <strong>stop early</strong> using a measure that is independent of the reward model.",
            "Combine several reward models, or penalize length, so that one model's blind spot pays less.",
            "Mix in the pretraining loss (PPO-ptx) to protect general skills."
          ]
        },
        {
          "callout": "Over-optimization happens because the reward is <em>learned</em>. When a program can check the answer, the reward is much harder to fool and RL can use far more compute, as long as the policy stays varied enough to explore. That is RLVR, the subject of Lecture 16.",
          "kind": "note"
        }
      ]
    }
  ],
  "takeaways": [
    "Post-training steers abilities the base model already has. SFT uses the pretraining loss on example answers, counted on the assistant's tokens only, so the data decides the result.",
    "Judges, human or AI, like long answers. A model can win 70.5% on AlpacaEval and know no more than one that wins 3.2%.",
    "SFT on facts the base model doesn't know teaches the confident format without the fact. About 500 safety examples cut harmful answers sharply; watch false refusals at the same time.",
    "Mid-training mixes curated and instruction data into the learning-rate decay stage. It adds much more of this data without forgetting, and makes data experiments about 10 times cheaper.",
    "RLHF fits a Bradley-Terry reward model to comparisons, then maximizes \\(\\mathbb{E}[r_\\phi]-\\beta\\,\\mathbb{D}_{\\mathrm{KL}}(\\pi_\\theta\\,\\|\\,\\pi_{\\mathrm{ref}})\\). It can beat the demonstrators because judging is easier than writing.",
    "PPO reuses samples safely by clipping the probability ratio. It needs four large models; the KL leash to \\(\\pi_{\\mathrm{ref}}\\) and the clip around \\(\\pi_{\\theta_{\\mathrm{old}}}\\) are different limits.",
    "DPO inverts \\(\\pi^*\\propto\\pi_{\\mathrm{ref}}\\exp(r/\\beta)\\), so \\(Z(x)\\) cancels and a supervised loss on pairs is left. Its weakness is stale pairs, which is why Llama 3 repeats it over several rounds.",
    "A learned reward optimized too hard goes up while quality goes down. RLHF also narrows the outputs and hurts calibration."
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
        "Style and length sway preference judges without adding capability",
        "Longer completions reliably boost factual accuracy on open-ended tasks",
        "Human raters are immune to length effects, unlike GPT-based judges"
      ],
      "answer": 1,
      "explain": "ShareGPT and Flan V2 score 49.3% and 50.6% on MMLU, yet 70.5% and 3.2% on AlpacaEval. Equal knowledge and very different length point to style. It is tempting to say AlpacaEval sees deeper reasoning, but both humans (62%) and GPT judges (64%) are known to prefer the longer answer."
    },
    {
      "id": 3,
      "section": "SFT data",
      "q": "A base model knows nothing about an obscure paper, yet your SFT set includes a correct answer citing it. What is the primary risk?",
      "options": [
        "The model learns the citation fast and repeats it on unrelated topics",
        "The model refuses future questions about papers it actually knows",
        "The model absorbs the new fact but forgets general formatting rules",
        "The model picks up the citing habit and makes up other references"
      ],
      "answer": 3,
      "explain": "'End with a citation' is easier to learn than a fact the base model has never seen. Claiming the citation is learned fast has it backwards: Gekhman et al. found that unknown facts are learned slowly, and that fitting them makes the model hallucinate more on other questions."
    },
    {
      "id": 4,
      "section": "SFT data",
      "q": "Adding ~500 targeted safety examples sharply reduces unsafe compliance on a capable base model. What competing failure mode must be tracked alongside it?",
      "options": [
        "False refusals on benign prompts that share sensitive keywords",
        "Loss of all coding and math ability from updating on 500 examples",
        "A sudden jump in output length across all non-safety prompts",
        "Failure to refuse any jailbreak not seen word for word in training"
      ],
      "answer": 0,
      "explain": "The two error rates pull against each other: a model that refuses more also refuses questions such as 'how do I kill a Python process?'. Refusals do carry over to new harmful prompts, since Bianchi et al. saw broad gains from about 500 examples."
    },
    {
      "id": 5,
      "section": "Mid-training",
      "q": "Why do teams mix high-quality and instruction data into the learning-rate decay phase (mid-training) and run ablations there?",
      "options": [
        "The loss skips prompt tokens there, which cuts memory cost by half",
        "It adds instruction data with less forgetting, and tests cost ~10× less",
        "High-quality sources like Wikipedia are large enough for all of pretraining",
        "It teaches preferences directly, so RLHF or DPO is no longer needed"
      ],
      "answer": 1,
      "explain": "Mixed with pretraining text at a falling learning rate, instruction data can grow without catastrophic forgetting, and the stage is short enough to compare mixtures. The loss usually covers all tokens there, Wikipedia is far too small, and final SFT and preference training still follow."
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
        "A rater who also wrote summaries mostly picks the model's instead",
        "A policy takes more compute to sample a summary than to score one"
      ],
      "answer": 2,
      "explain": "In Zhang et al. (2023), one annotator who had also written summaries for the study preferred the model's over human ones 57% of the time: people can prefer what they would not write. The bulleted-list result shows a style bias in judging, and the sampling-versus-scoring compute gap is about models, not humans."
    },
    {
      "id": 8,
      "section": "RLHF data",
      "q": "Your crowdsourced preference pool has high inter-annotator agreement on assertive model answers. Why is that still not proof of factual accuracy?",
      "options": [
        "Agreement only works for Likert scales and fails on pairwise rankings",
        "High agreement implies annotators had too much time per comparison",
        "Crowdworkers mostly disagree with experts on formatting and style",
        "Agreement measures variance, not shared bias or covert LLM use"
      ],
      "answer": 3,
      "explain": "Agreement measures consistency. Raters can share the same bias, such as trusting a confident tone, or all ask the same chatbot. On assertive answers, crowdworkers reported 22 percentage points fewer factual errors than experts did (Hosking et al. 2024)."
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
      "explain": "\\(\\min(1.5,\\,1.2)=1.2\\). The clipped branch is a constant, so its gradient is zero. Clipping removes the incentive to raise \\(\\rho\\) further; it does not pull \\(\\rho\\) back, which is why 'pulling lower' is wrong."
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
      "explain": "DPO trains on preference pairs with the policy and the frozen \\(\\pi_{\\mathrm{ref}}\\). The reference stays because the loss compares each answer's probability with it. Only variants such as SimPO drop it too."
    },
    {
      "id": 13,
      "section": "DPO",
      "q": "Why does DPO never have to evaluate the partition function \\(Z(x)\\) from \\(\\pi^*(y\\mid x)\\)?",
      "options": [
        "It equals 1 whenever \\(\\pi_\\theta\\) is initialized from \\(\\pi_{\\mathrm{ref}}\\)",
        "It is independent of the prompt, so its gradient in \\(\\theta\\) is zero",
        "It depends only on the prompt \\(x\\), so it cancels in \\(r(x,y_w)-r(x,y_l)\\)",
        "It is approximated by a single Monte Carlo sample from \\(\\pi_{\\mathrm{ref}}\\)"
      ],
      "answer": 2,
      "explain": "The implied reward is \\(\\beta\\log(\\pi^*/\\pi_{\\mathrm{ref}})+\\beta\\log Z(x)\\). \\(Z(x)\\) does change with the prompt, but both answers in a pair share the same prompt, so it cancels in the difference."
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
      "explain": "The policy finds answers the proxy scores too high, so the proxy keeps climbing while the gold score turns down (Goodhart's law). Claiming the gold score keeps rising while the proxy falls swaps the two. The gold labels had no noise here, so a small proxy with limited data is enough to cause it."
    },
    {
      "id": 16,
      "section": "Pitfalls",
      "q": "GPT-4's expected calibration error jumped from 0.007 (pretrained) to 0.074 after RLHF PPO, and RLHF models show sharp entropy drops. Why does this happen?",
      "options": [
        "Bradley-Terry scores two answers at a time, which shrinks the vocabulary",
        "The KL leash makes the model copy the SFT distribution less confidently",
        "Masking prompt tokens in SFT removes the ability to estimate probabilities",
        "Maximizing reward piles mass on a few answers, whatever their true odds"
      ],
      "answer": 3,
      "explain": "Pretraining rewards honest probabilities. RLHF rewards only the score, so mass moves to the highest-scoring answers and confidence stops matching accuracy. The KL leash works against this by holding the policy near the SFT model."
    }
  ]
});
