# Lecture 9: Scaling Laws — Basics

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture** | 9 (`s2025-L09`) |
| **Title** | Scaling laws (Basics) |
| **Unit** | [Unit 3: Scaling Laws](../units/03-scaling-laws.md) |
| **Instructor** | Tatsunori Hashimoto |
| **Editions** | Spring 2025 (2025-04-29, 53-page PDF slides) · Spring 2026 ("Scaling Laws I", 1:17:57) |
| **Type** | Slides (non-executable) |
| **Videos** | [Spring 2025](https://www.youtube.com/watch?v=6Q-ESEmDf4Q) ([playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_)) · [Spring 2026](https://www.youtube.com/watch?v=Q15rhEWZPQ4&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=9) ([playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)) |
| **Official Source** | [Lecture 9 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%209%20-%20Scaling%20laws%20basics.pdf) |
| **Related Assignments** | [Assignment 3: Scaling](../assignments.md) ([repo](https://github.com/stanford-cs336/assignment3-scaling/tree/spring2025)) |

---

## 2. Core Thesis & Big Picture

Suppose you are handed **10,000 H100s for a month** (updated to 10,000 B200s in Spring 2026) and asked to build a strong open-source language model. Distributed infrastructure ([Assignment 2](../assignments.md)) and data curation ([Assignment 4](../assignments.md)) are necessary foundations, but the single highest-stakes question is *which model* to run: wide or deep, how many heads, which optimizer, and how to split compute between model size $N$ and training tokens $D$.

The old answer — tuning directly on the final model — is financially infeasible. **Scaling laws** turn an irreversible multi-million-dollar bet into a regression:

1. Train a handful of inexpensive small models spanning orders of magnitude in compute.
2. Fit a simple predictive relationship (typically a power law on log–log axes).
3. Validate stability and extrapolate to select architecture, optimizer, hyperparameters, and $(N, D)$ allocation at target scale.

Scaling laws are **empirical regularities**, not laws of nature. Their authority comes from careful experimental hygiene and accurate held-out extrapolation.

---

## 3. Key Concepts & Mechanics

### 3.1 Historical Roots: From Sample Complexity to Neural Scaling
Empirical scaling curves predate modern LLMs by decades:
- **Statistical generalization bounds** give worst-case upper bounds — e.g., $O(\sqrt{(\log |\mathcal{H}| + \log(1/\delta))/n})$ for finite hypothesis classes, or $C n^{-\beta/(2\beta+1)}$ for smooth density estimation (Hall 1989). Scaling laws measure *realized* loss rather than worst-case bounds.
- **Cortes et al. (1993)** (*Learning Curves: Asymptotic Values and Rate of Convergence*): earliest data-scaling procedure fitting $E = A + B n^{-\beta}$ from subsets to predict large-scale classifier error.
- **Banko & Brill (2001)**: showed log-linear accuracy improvements with data size across NLP algorithms.
- **Kolachina et al. (2012)**: compared functional forms (including power laws) for machine-translation learning curves.
- **Hestness et al. (2017)**: first large-scale neural scaling study (MT, LM, speech), identifying three curve regions — **small-data (random-guess) region**, **power-law region**, and **irreducible-error region** — and foreshadowing emergence (thresholded metrics over smooth loss), compute scaling, and "speed = accuracy."

### 3.2 Why Power Laws Appear (and Why Exponents Are Small)
A power law $L(X) = L_\infty + (X_0 / X)^\alpha$ is linear on log–log axes once the irreducible floor $L_\infty$ (data entropy) is subtracted.

- **Parametric intuition (mean estimation):** Estimating $\mu$ from $n$ samples $x_i \sim \mathcal{N}(\mu, \sigma^2)$ gives $\mathbb{E}[(\hat{\mu} - \mu)^2] = \sigma^2 / n$, i.e. $\log(\text{Error}) = -\log n + 2\log\sigma$ (slope $-1$). Most classical parametric estimators share this $1/n$ rate.
- **Nonparametric intuition:** Tiling a $d$-dimensional unit box to estimate a smooth function $f(x)$ gives $\text{Error} \approx n^{-1/d}$ (log–log slope $-1/d$). **Bahri et al. (2021)** connect small neural exponents to the data's *intrinsic dimensionality*, though intrinsic-dimension estimators are fragile — treat this as intuition, not proof.
- **Empirical neural exponents** are much shallower than $-1$: e.g., machine translation $\approx -0.13$, speech $\approx -0.3$, language modeling (Kaplan et al. 2020) $\approx -0.095$ ([Qihong Ruan's notes](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec09.md)).

### 3.3 Data Composition, Repetition, and Scale-Aware Filtering
- **Distribution shift & mixtures:** Changing data composition primarily shifts the **offset** (intercept / $L_\infty$), not the slope (Kaplan et al. 2021; Hashimoto 2021). When lines are parallel, the mixture that wins at small scale transfers to large scale (further tested by **DataDecide**, Kang et al. 2024, in Spring 2026). Always check for curve crossings.
- **Data repetition (finite corpora):** Repeating data diminishes its marginal value. In Muennighoff et al. (2023), up to ~4 epochs behaves nearly like fresh tokens; beyond that, returns decay rapidly and saturate. Effective data $D'$ replaces raw tokens $D$ (detailed in [Lecture 11](11-scaling-laws-details.md)).
- **Adaptive data selection:** At small compute, aggressive quality filtering maximizes offset. At large compute, overly strict filtering causes excessive repetition, shifting the optimum toward looser filters with more unique tokens.

### 3.4 Scaling Laws for Model Engineering
Small-scale loss-vs-compute curves resolve major engineering choices before launching a large run:
- **Architecture:** Transformers beat LSTMs by a large, consistent compute-efficiency factor across scales (Kaplan et al. 2020). Cross-architecture scaling (Tay et al. 2022/2023) found GLU variants and sparse MoEs (Switch Transformer) consistently beat standard T5 baselines.
- **Optimizer:** Adam outperforms SGD with a similar slope but a substantially better offset (Hestness et al. 2017, pre-Transformer RHNs).
- **Depth / width & parameter accounting:** Moving from 1 to 2 layers gives a huge jump; beyond that, aspect ratios exhibit broad, flat optima below extreme shapes. **Crucial:** not all parameters scale alike — **embedding parameters** behave differently from non-embedding Transformer-block parameters and distort $L(N)$ if mixed in (same caution applies to active vs. total parameters in MoEs; see [Lecture 4](04-mixture-of-experts.md)).
- **Critical batch size:** Past a knee (critical batch size $B_{\text{crit}} = E_{\min}/S_{\min}$), larger batches give diminishing returns in reducing steps to a target loss. Crucially, $B_{\text{crit}}$ **grows as target loss falls** — good news for data parallelism.
- **Learning rate:** Under standard parameterization, optimal LR shifts downward as width grows; $\mu$P (Yang et al. 2022) rescales initialization and per-layer LRs to keep optimal LR stable across width (covered in depth in [Lecture 11](11-scaling-laws-details.md)).

### 3.5 Kaplan (2020) vs. Chinchilla (2022) & The Three Fitting Methods
For a fixed compute budget $C \approx 6ND$, Kaplan et al. (2020) and Hoffmann et al. (2022, Chinchilla) disagreed dramatically on how to allocate extra compute:

| Quantity | Kaplan et al. (2020) | Chinchilla (Hoffmann et al. 2022) |
|---|---|---|
| $N^* \propto C^a$ | $a \approx 0.73$ | $a \approx 0.50$ |
| $D^* \propto C^b$ | $b \approx 0.27$ | $b \approx 0.50$ |
| Tokens / param ($D^*/N^*$) | Shrinks/varies with scale (GPT-3: ~2) | $\approx 20$ (scale-invariant) |
| Prescription | Mostly larger (undertrained) models | Scale $N$ and $D$ equally |

**Why they disagreed:**
- **Learning-rate schedule mismatch (S2025 slide emphasis):** Kaplan truncated runs using a fixed cosine horizon, penalizing shorter runs that had not decayed their LR. Chinchilla matched each run's cosine decay length to its exact token budget.
- **Additional confounders (Porian et al. 2024, emphasized in S2026):** Parameter counting (excluding embeddings/output softmax skews small models), warmup length fraction, and using one fixed batch size across scales also shifted Kaplan's exponents toward bigger models.

**Chinchilla's three estimation methods:**
1. **Method 1 — Minimum over training curves (lower envelope):** Overlay loss-vs-compute curves for all model sizes; take the lower envelope. Intuitive and nonparametric, but noisy where runs are sparse.
2. **Method 2 — IsoFLOP profiles:** Fix several compute budgets $C_k$, vary $N$ (with $D = C_k / 6N$), fit the U-shaped loss-vs-$N$ curve to find $N_{\text{opt}}(C_k)$, then fit power laws to $(C_k, N_{\text{opt}})$ and $(C_k, D_{\text{opt}})$. Most robust and easiest to replicate (e.g., Gulrajani et al. 2023 on diffusion models).
3. **Method 3 — Joint parametric fit:** Train a grid over $(N, D)$ and fit $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$. Original Chinchilla Method 3 gave slightly inconsistent constants; **Besiroglu et al. (2024)** recovered the digitized data and showed the published fit was numerically flawed — refitting reconciled it with Methods 1 and 2.

### 3.6 Train-Optimal vs. Deployment-Optimal
Chinchilla minimizes **training** FLOPs for a target loss, ignoring **inference**. Because deployed models serve vastly more tokens than they train on, modern labs deliberately **over-train** smaller models (tokens per parameter from [Lecture 9 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%209%20-%20Scaling%20laws%20basics.pdf)):

| Model | Tokens / param (S2025 slides) |
|---|---|
| GPT-3 | 2 |
| Chinchilla | 20 |
| LLaMA 65B | 22 |
| Llama 2 70B | 29 |
| Mistral 7B | 110 |
| Llama 3 70B | 215 |

*(S2026 notes also cite GPT-3 as roughly 2–3 tokens/param depending on counting convention.)*

---

## 4. Equations & Back-of-the-Envelope Rules

1. **Power law with irreducible floor:**
   $$L(X) = L_\infty + \left(\frac{X_0}{X}\right)^\alpha$$
   - $X$: resource ($D$, $N$, or $C$); $L_\infty$: irreducible data entropy; $\alpha$: scaling exponent; $X_0$: scale constant.
   - *Rule of thumb:* If $\alpha = 0.1$, multiplying resource $X$ by $10\times$ multiplies the scalable excess loss by $10^{-0.1} \approx 0.794$ (a **~20.6% reduction**).

2. **Gaussian mean-estimation toy law:**
   $$\mathbb{E}[(\hat{\mu} - \mu)^2] = \frac{\sigma^2}{n} \implies \log(\text{Error}) = -\log n + 2\log\sigma$$

3. **Nonparametric $d$-dimensional rate:**
   $$\text{Error}(n) \propto n^{-1/d} \implies \log(\text{Error}) = -\frac{1}{d}\log n + C$$
   - *Worked check:* A neural slope of $\approx -0.1$ corresponds schematically to $d_{\text{eff}} \approx 10$.

4. **Dense Transformer training compute identity:**
   $$C \approx 6ND \qquad (2 \text{ fwd} + 4 \text{ bwd FLOPs per param per token})$$

5. **Joint model–data scaling laws:**
   - Rosenfeld et al. (2020): $\text{Error}(N, D) = A_N N^{-\alpha} + A_D D^{-\beta} + L_\infty$ (slide writes $n^{-\alpha} + m^{-\beta} + C$).
   - Kaplan et al. (2020): $\text{Error}(N, D) = (m^{-\alpha} + n^{-1})^\beta$.
   - Substituting $D = C/(6N)$ and setting $\partial L / \partial N = 0$ yields:
     $$N^*(C) \propto C^{a}, \quad D^*(C) \propto C^{b}, \qquad a = \frac{\beta}{\alpha+\beta}, \quad b = \frac{\alpha}{\alpha+\beta}$$
   - *Worked example (Chinchilla $a \approx b \approx 0.5$):* Increasing compute by $100\times$ scales both $N^*$ and $D^*$ by $\sqrt{100} = 10\times$. A 1B model on 20B tokens maps to a 10B model on 200B tokens.

6. **Critical batch size (McCandlish et al. 2018):**
   $$\left(\frac{S}{S_{\min}} - 1\right)\left(\frac{E}{E_{\min}} - 1\right) = 1, \qquad B_{\text{crit}} = \frac{E_{\min}}{S_{\min}} \approx \frac{\mathrm{tr}(\mathrm{Cov}[g])}{\|\mathbb{E}[g]\|_2^2}$$
   - At $B = B_{\text{crit}}$, both steps $S/S_{\min}$ and examples $E/E_{\min}$ equal $2$.

---

## 5. Code & Implementation Patterns

*Lecture 9 is a slide deck with no official code. The snippet below is **illustrative**, based on the IsoFLOP workflow in Assignment 3 and [Qihong Ruan's notes](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/deep-dives/scaling.md).*

```python
import numpy as np

# Illustrative IsoFLOP (Chinchilla Method 2) fitting workflow
def fit_isoflop(budgets_flops, eval_loss_fn):
    """
    budgets_flops: list of fixed compute budgets C (e.g., [1e20, 1e21, 1e22])
    eval_loss_fn(N, D): trains model of size N on D tokens from scratch, returns val loss
    """
    C_list, N_opt_list, D_opt_list = [], [], []

    for C in budgets_flops:
        # Sweep N on a log grid covering ~2 orders of magnitude
        N_grid = np.geomspace(1e7, 1e9, num=7)
        losses = []
        for N in N_grid:
            D = C / (6.0 * N)  # Maintain fixed IsoFLOP budget C = 6ND
            losses.append(eval_loss_fn(N, D))

        # Fit parabola in (log N, loss) space to smooth noise and locate minimum
        log_N = np.log(N_grid)
        coef = np.polyfit(log_N, losses, deg=2)  # a*x^2 + b*x + c
        log_N_opt = -coef[1] / (2.0 * coef[0])
        N_opt = np.exp(log_N_opt)
        D_opt = C / (6.0 * N_opt)

        C_list.append(C)
        N_opt_list.append(N_opt)
        D_opt_list.append(D_opt)

    # Power-law fit in log-log space: log(N_opt) = a * log(C) + const
    a, log_kN = np.polyfit(np.log(C_list), np.log(N_opt_list), deg=1)
    b, log_kD = np.polyfit(np.log(C_list), np.log(D_opt_list), deg=1)
    return {"a": a, "kN": np.exp(log_kN), "b": b, "kD": np.exp(log_kD)}
```

---

## 6. Spring 2025 -> Spring 2026 Delta

- **Motivating hardware:** 10,000 H100s for a month (S2025) $\to$ 10,000 B200s for a month (S2026).
- **Kaplan vs. Chinchilla explanation broadened:** S2025 emphasizes the cosine LR schedule truncation bug. S2026 explicitly adds **Porian et al. (2024)** (*Resolving Discrepancies in Compute-Optimal Scaling of Language Models*, arXiv:2406.19146), showing parameter-counting conventions (embeddings/softmax), warmup fraction, and fixed batch size also drove the gap.
- **Additional data-mixing evidence:** S2026 cites **DataDecide** (Kang et al. 2024, arXiv:2404.16808) and **Data Mixing Laws** (Ye et al. 2024, arXiv:2403.16952) as evidence that mixture selection is noisy but small-scale winners often transfer.
- **Stronger experimental hygiene emphasis:** S2026 formalizes the 10-step defensible workflow (define objective/axes, tune nuisance HPs per scale, check residuals/crossings, hold out largest run, report raw data and uncertainty).

---

## 7. Common Pitfalls, Gotchas & Subtle Facts

- **Truncating a cosine run biases the curve.** A checkpoint at step $t$ of a long cosine run still has a high LR, so it looks artificially worse than a run *scheduled* to end at $t$. Every `(N, D)` point must be trained to completion with its own schedule (or use WSD branching — see [Lecture 11](11-scaling-laws-details.md)).
- **Omitting $L_\infty$ distorts the slope.** Over narrow ranges, ignoring the irreducible floor yields overly optimistic exponents; polynomial and exponential fits can also look indistinguishable over <1 decade of scale.
- **Counting embeddings distorts $L(N)$.** Vocabulary matrices scale differently from Transformer blocks and dominate small models. For MoEs, distinguish total vs. active parameters.
- **Upstream perplexity $\ne$ downstream accuracy.** Tay et al. (2023) show downstream metrics (e.g., SuperGLUE) can scale erratically and even invert rankings relative to perplexity.
- **Parametric fits are numerically fragile.** Poor optimizer convergence or bad initial guesses in `curve_fit` produce biased exponents (as Besiroglu et al. 2024 showed for Chinchilla Method 3). Always cross-check with IsoFLOPs (Method 2) and fit exponents in log–log space.
- **Single-epoch assumption.** Standard laws assume fresh tokens; once you repeat data past ~4 epochs, swap in effective data $D'$ (see [Lecture 11](11-scaling-laws-details.md)).

---

## 8. Cross-Lecture Connections & Assignments

- **Direct follow-on:** [Lecture 11: Scaling Laws — Details](11-scaling-laws-details.md) covers practical recipes (Cerebras-GPT, MiniCPM, DeepSeek), $\mu$P, WSD schedules, data-constrained repetition, and inference-aware over-training.
- **Unit synthesis:** [Unit 3: Scaling Laws](../units/03-scaling-laws.md).
- **Resource accounting & FLOPs:** [Lecture 2: PyTorch & Resource Accounting](02-pytorch-resource-accounting.md) derives $C \approx 6ND$ and parameter counts.
- **Architecture & schedule knobs:** [Lecture 3: Architectures & Hyperparameters](03-architectures-hyperparameters.md) covers Transformer structure, parameter allocation, and LR schedules behind Kaplan vs. Chinchilla.
- **MoE scaling:** [Lecture 4: Mixture of Experts](04-mixture-of-experts.md) decouples total vs. active parameters.
- **Why over-training matters:** [Lecture 10: Inference](10-inference.md) quantifies serving compute and shows why lifetime inference dominates one-time training.
- **Evaluation & data composition:** [Lecture 12: Evaluation](12-evaluation.md) explains why perplexity/BPB yields smoother scaling curves than accuracy; [Lecture 13: Data Curation](13-data-curation.md) and [Lecture 14: Data Processing](14-data-processing.md) govern the data quality and uniqueness that shift scaling-law intercepts and effective data $D'$.
- **Assignment:** [Assignment 3: Scaling](../assignments.md) replicates Chinchilla Method 2 (IsoFLOP) via a training API.
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).

---

## 9. Sources & References

- **Spring 2025 lecture:** [slides (PDF)](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%209%20-%20Scaling%20laws%20basics.pdf)
- **Spring 2026 lecture:** [slides (PDF)](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_09.pdf)
- **Community notes:** [Qihong Ruan, Spring 2025](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec09.md), [Qihong Ruan, scaling deep dive](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/deep-dives/scaling.md), [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-09.md)
- **Companion lesson and quiz:** [Lecture 9](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=9)
- **Key Papers:**
  - Hestness et al. (2017) — *Deep Learning Scaling is Predictable, Empirically* ([arXiv:1712.00409](https://arxiv.org/abs/1712.00409))
  - Rosenfeld et al. (2020) — *A Constructive Prediction of the Generalization Error Across Scales* ([arXiv:1909.12673](https://arxiv.org/abs/1909.12673))
  - Kaplan et al. (2020) — *Scaling Laws for Neural Language Models* ([arXiv:2001.08361](https://arxiv.org/abs/2001.08361))
  - Bahri et al. (2021) — *Explaining Neural Scaling Laws* ([arXiv:2102.06701](https://arxiv.org/abs/2102.06701))
  - Hoffmann et al. (2022) — *Training Compute-Optimal Large Language Models* ([arXiv:2203.15556](https://arxiv.org/abs/2203.15556))
  - Tay et al. (2022/2023) — *Scale Efficiently: Insights from Pretraining and Finetuning Transformers* ([arXiv:2109.10686](https://arxiv.org/abs/2109.10686))
  - Muennighoff et al. (2023) — *Scaling Data-Constrained Language Models* ([arXiv:2305.16264](https://arxiv.org/abs/2305.16264))
  - Besiroglu et al. (2024) — *Chinchilla Scaling: A Replication Attempt* ([arXiv:2404.10102](https://arxiv.org/abs/2404.10102))
  - Porian et al. (2024) — *Resolving Discrepancies in Compute-Optimal Scaling of Language Models* ([arXiv:2406.19146](https://arxiv.org/abs/2406.19146))
  - Ye et al. (2024) — *Data Mixing Laws* ([arXiv:2403.16952](https://arxiv.org/abs/2403.16952))
  - Kang et al. (2024) — *DataDecide* ([arXiv:2404.16808](https://arxiv.org/abs/2404.16808))
