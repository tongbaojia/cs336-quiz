# Lecture 9: Scaling Laws — Basics

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture** | 9 (`s2026-L09`) |
| **Title** | Scaling laws (Basics) |
| **Unit** | [Unit 3: Scaling Laws](../units/03-scaling-laws.md) |
| **Instructor** | Tatsunori Hashimoto |
| **Editions** | Spring 2026 ("Scaling Laws I", 57-page PDF slides, 1:17:57) · Spring 2025 (53-page PDF slides) |
| **Type** | Slides (non-executable) |
| **Videos** | [Spring 2026](https://www.youtube.com/watch?v=Q15rhEWZPQ4&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=9) ([playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)) · [Spring 2025](https://www.youtube.com/watch?v=6Q-ESEmDf4Q) ([playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_)) |
| **Official Source** | [Lecture 9 slides](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_09.pdf) |
| **Related Assignments** | [Assignment 3: Scaling](../assignments.md) ([repo](https://github.com/stanford-cs336/assignment3-scaling/tree/spring2025)) |

---

## 2. Core Thesis & Big Picture

With a fixed frontier allocation — **10,000 B200s for a month** — distributed infrastructure ([Assignment 2](../assignments.md)) and data curation ([Assignment 4](../assignments.md)) set the foundation, while model architecture, optimizer, hyperparameters, data mix, and the $(N, D)$ compute split decide how well you use it. Direct hyperparameter search at full scale is financially prohibitive.

**Scaling laws** replace full-scale trial-and-error with controlled regression:
1. Train small models spanning orders of magnitude in compute under a matched recipe.
2. Fit a predictive curve (typically a power law with irreducible floor $L_\infty$ on log–log axes).
3. Validate on held-out scale and extrapolate architecture, optimizer, hyperparameters, and $(N, D)$ allocation to the target budget.

Scaling laws are **empirical regularities**, not laws of nature; their predictive power depends strictly on experimental hygiene, consistent parameter/FLOP accounting, and held-out verification.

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
- **Nonparametric intuition:** Tiling a 2D unit box into cells of side $n^{-1/4}$ gives $\sqrt{n}$ boxes with $\sqrt{n}$ samples each ($\text{Error} \approx 1/\sqrt{n}$); in $d$ dimensions this yields roughly $\text{Error} \approx n^{-1/d}$ (log–log slope $-1/d$). This is the lecture's informal rate; the textbook squared-error rate for Lipschitz functions is $n^{-2/(d+2)}$. Both flatten as $d$ grows. **Bahri et al. (2021)** connect small neural exponents to the data's *intrinsic dimensionality*, though intrinsic-dimension estimators are fragile — treat this as intuition, not proof.
- **Empirical neural exponents** are much shallower than $-1$: e.g., machine translation $\approx -0.13$ and speech $\approx -0.3$ (Hestness et al. 2017); Kaplan et al. (2020) language modeling reports $\alpha_D \approx 0.095$ (data), $\alpha_N \approx 0.076$ (non-embedding parameters), and $\alpha_C \approx 0.050$ (compute).

### 3.3 Data Composition, Repetition, and Scale-Aware Filtering
- **Distribution shift & mixtures:** Changing data composition primarily shifts the **offset** (intercept), not the slope (Hashimoto 2021). When lines are parallel, the mixture that wins at small scale keeps the same multiplicative token advantage at large scale. In practice, fitting full mixture scaling laws is noisy: the lecture contrasts **Data Mixing Laws** (Ye et al. 2024, three-stage scaling laws over steps, size, and unseen mixtures) against **DataDecide** (Magnusson et al. 2025), which tests 25 datasets and shows that simply picking the small-scale winner at 150M predicts the better of a pair at 1B roughly **80% of the time**. Always check for curve crossings.
- **Data repetition (finite corpora):** Repeating data diminishes its marginal value. **Muennighoff et al. (2023)** replace raw tokens $D$ with effective data $D' = U_D + U_D R_D^*(1 - e^{-R_D/R_D^*})$ where $U_D$ is unique tokens and $R_D$ is repetitions ($\text{epochs} - 1$). Up to ~4 epochs behaves nearly like fresh tokens; beyond that returns decay rapidly, and by ~40 epochs extra passes add almost nothing (detailed in [Lecture 11](11-scaling-laws-details.md)).
- **Compute-unbounded limits:** **Kim, Kotha, Liang, and Hashimoto** (*Pre-training under infinite compute*) show two caveats: (1) scaling laws can *break* if applied blindly — pushing epochs past ~8 on a fixed dataset makes validation loss *rise* (overfitting), while scaling parameters past ~600M plateaus; (2) scaling laws are recipe bounds you can beat — regularization and ensembling lower the data-constrained asymptote ($1.30/D^{0.23}+1.89 \to 1.03/D^{0.23}+1.96 \to 0.88/D^{0.24}+1.90$) at essentially the same slope.
- **Scale-aware / adaptive data filtering:** **Goyal et al. (2024)** (*Scaling Laws for Data Filtering—Data Curation cannot be Compute Agnostic*) formalize the quality–quantity tradeoff (QQT). At small compute, aggressive quality filtering (top tier E only) gives the best offset. At medium compute, mildly aggressive filtering (E + D) wins. At large compute, overly strict filtering forces costly repetition, shifting the optimum toward looser filters (E + D + C) with more unique tokens.

### 3.4 Scaling Laws for Model Engineering
Small-scale scaling curves settle major engineering choices before a large run:
- **Architecture:** At equal non-embedding parameter count, Transformers reach lower loss than LSTMs at every size Kaplan et al. (2020) plot; LSTMs keep up on early context tokens but not on later ones. **Tay et al. (2022)** compare about ten architectures this way and find that curves can cross with scale.
- **Optimizer:** Adam outperforms SGD with a similar slope but a substantially better offset (Hestness et al. 2017, pre-Transformer recurrent highway networks).
- **Depth / width & parameter accounting:** Moving from 1 to 2 layers gives a huge jump; beyond that, aspect ratios exhibit broad, flat optima. **Crucial:** not all parameters scale alike — **embedding parameters** behave differently from non-embedding Transformer-block parameters and distort $L(N)$ if mixed in. For **Mixture-of-Experts** models, **Abnar et al. (2025)** show that decoupling total parameters $N$ and active parameters $N_a$ via sparsity $S$ lets higher sparsity grow $N^*$ while shrinking $N_a^*$ and lowering loss at fixed FLOPs (see [Lecture 4](04-attention-alternatives-moe.md)).
- **Critical batch size:** Past a knee (critical batch size $B_{\text{crit}} = E_{\min}/S_{\min}$, McCandlish et al. 2018), larger batches give diminishing returns in reducing steps to a target loss. Crucially, Kaplan et al. measure $B_{\text{crit}} \approx 2.1 \times 10^8\text{ tokens} \cdot L^{-4.8}$ and $C_{\min}(C) = C / (1 + B / B_{\text{crit}}(L))$: $B_{\text{crit}}$ **grows as target loss falls** — favorable for data parallelism.
- **Learning rate:** Under standard parameterization, optimal LR shifts downward as width grows; **$\mu$P** (Yang et al. 2022; Yao et al. 2024) rescales AdamW LRs and initialization variance for matrix-like weights and the output-layer multiplier by $1/r$ (for width multiplier $r$) to keep optimal LR stable across width (covered in depth in [Lecture 11](11-scaling-laws-details.md)).
- **Downstream caution:** **Tay et al. (2023)** show that negative log-perplexity scales cleanly with parameter count while SuperGLUE accuracy is noisy and scrambles model rankings.

### 3.5 Kaplan (2020) vs. Chinchilla (2022) & The Three Fitting Methods
For a fixed compute budget $C \approx 6ND$, Kaplan et al. (2020) and Hoffmann et al. (2022, Chinchilla) disagreed dramatically on how to allocate extra compute:

| Quantity | Kaplan et al. (2020) | Chinchilla (Hoffmann et al. 2022) |
|---|---|---|
| Parameter & FLOP accounting | Non-embedding $N_{\text{non-emb}}$ (excludes input & output head) | Total $N$ (includes embeddings & output head) |
| $N^* \propto C^a$ | $a \approx 0.73$ | $a \approx 0.50$ |
| $D^* \propto C^b$ | $b \approx 0.27$ | $b \approx 0.50$ |
| Tokens / param ($D^*/N^*$) | Shrinks as $C^{-0.46}$ | Roughly constant, measured at $\approx 20$ |
| Prescription | Mostly larger (undertrained) models | Scale $N$ and $D$ equally |

**Why they disagreed — two complementary explanations:**
- **Explanation 1 — Experimental confounders (Porian et al. 2024):** Starting from a reproduction of Kaplan ($a = 0.835$, projecting $N^*(C_C) = 3\text{T}$ at Chinchilla's $5.76\times 10^{23}$-FLOP budget), Porian et al. removed confounders step by step: counting last-layer FLOPs dropped $a$ to $0.706$ (787B); shortening the fixed warmup that starved small budgets dropped $a$ to $0.602$ (292B); adding matched cosine decay alone moved $a$ only to $0.571$ (183B); whereas tuning batch size, LR, and Adam $\beta_2$ per scale dropped $a$ to **$0.497$ (77B) even without decay**.
- **Explanation 2 — Non-embedding accounting & local curvature (Pearce & Song 2024):** Generating curves from the *exact same* Chinchilla loss surface ($482 N_T^{-0.35} + 2085 D^{-0.37} + 1.82$) over Kaplan's small-model range (1k to 1.5B params) produces $N_T^* \propto C_T^{0.51}$ in total parameters but a local slope of **$N_{\setminus E}^* \propto C_{\setminus E}^{0.78}$** in non-embedding parameters, close to Kaplan's 0.73.

**Chinchilla's three estimation methods** (Gopher budget $= 5.76 \times 10^{23}$ FLOPs):
1. **Method 1 — Minimum over training curves (lower envelope):** Overlay loss-vs-compute curves across models from 70M to 10B (four cosine lengths each); take the lower envelope ($a = 0.50\,[0.488, 0.502], b = 0.50\,[0.501, 0.512]$, predicting **67B / 1.5T**). Intuitive and nonparametric, but noisy where runs are sparse.
2. **Method 2 — IsoFLOP profiles:** Fix several compute budgets $C_k$, vary $N$ (with $D = C_k / 6N$ and matched cosine length), fit the U-shaped loss-vs-$\log N$ curve to find $N_{\text{opt}}(C_k)$, then fit power laws to $(C_k, N_{\text{opt}})$ and $(C_k, D_{\text{opt}})$ ($a = 0.49\,[0.462, 0.534], b = 0.51\,[0.483, 0.529]$, predicting **63B / 1.4T**). Most robust and easiest to replicate across domains — including diffusion models (**Gulrajani et al. 2023**) and MoEs (**Abnar et al. 2025**).
3. **Method 3 — Joint parametric fit:** Train a grid over $(N, D)$ and fit $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$. Chinchilla published $E \approx 1.69, A \approx 406.4, B \approx 410.7, \alpha \approx 0.34, \beta \approx 0.28$, implying $a = \beta/(\alpha+\beta) \approx 0.45$ and $b = \alpha/(\alpha+\beta) \approx 0.55$ (Table 2 prints $0.46 / 0.54$ from unrounded exponents, predicting 40B). **Besiroglu et al. (2024)** reconstructed the data from the paper's plots and showed that the published fit had systematic residuals (~$-0.05$) and overly tight CIs because averaging the Huber loss over runs caused early optimizer termination. Refitting ($E = 1.82, A = 482, B = 2085, \alpha = 0.35, \beta = 0.37 \implies a \approx 0.51, b \approx 0.49$) reconciled Method 3 with Methods 1 and 2.

### 3.6 Train-Optimal vs. Deployment-Optimal
Chinchilla minimizes **training** FLOPs for a target loss, ignoring **inference**. Because a widely used model spends most of its lifetime compute on inference, labs deliberately **over-train** smaller models (tokens per parameter from [Lecture 9 slides](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_09.pdf)):

| Model | Tokens / param |
|---|---|
| GPT-3 | 2 |
| Chinchilla | 20 |
| LLaMA 65B | 22 |
| Llama 2 70B | 29 |
| Mistral 7B | 110 |
| Llama 3 70B | 215 |

*(Exact ratios vary slightly with counting conventions — e.g. GPT-3 is 300B / 175B $\approx 1.7$–2 tokens/param — but the upward trend with expected serving volume is clear.)*

---

## 4. Equations & Back-of-the-Envelope Rules

1. **Power law with irreducible floor:**
   $$L(X) = L_\infty + \left(\frac{X_0}{X}\right)^\alpha$$
   - $X$: resource ($D$, $N$, or $C$); $L_\infty$: irreducible data entropy; $\alpha$: scaling exponent; $X_0$: scale constant.
   - Local log–log slope: $-\alpha (L - L_\infty)/L$.
   - *Example:* If $\alpha = 0.1$, multiplying $X$ by $10\times$ multiplies excess loss $L - L_\infty$ by $10^{-0.1} \approx 0.794$ (a **~20.6% reduction**).

2. **Gaussian mean-estimation toy law:**
   $$\mathbb{E}[(\hat{\mu} - \mu)^2] = \frac{\sigma^2}{n} \implies \log(\text{Error}) = -\log n + 2\log\sigma$$

3. **Nonparametric $d$-dimensional rate:**
   $$\text{Error}(n) \propto n^{-1/d} \implies \log(\text{Error}) = -\frac{1}{d}\log n + C$$
   - *Worked check:* A neural slope of $\approx -0.1$ corresponds to $d_{\text{eff}} \approx 10$ under this informal rate (18 under $n^{-2/(d+2)}$).

4. **Data-constrained effective tokens (Muennighoff et al. 2023):**
   $$D' = U_D + U_D R_D^* \left(1 - e^{-R_D / R_D^*}\right)$$
   - $U_D$: unique tokens; $R_D = \text{epochs} - 1$; $R_D^* \approx 15.4$ (ceiling $\approx 16.4\,U_D$).

5. **Dense Transformer training compute identity:**
   $$C \approx 6ND \qquad (2 \text{ fwd} + 4 \text{ bwd FLOPs per param per token})$$

6. **Joint model–data scaling laws:**
   - Rosenfeld et al. (2020) / Chinchilla Approach 3: $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$.
   - Kaplan et al. (2020): $L(N, D) = \left[\left(\frac{N_c}{N}\right)^{\alpha_N/\alpha_D} + \frac{D_c}{D}\right]^{\alpha_D}$.
   - Substituting $D = C/(6N)$ and setting $\partial L / \partial N = 0$ yields:
     $$N^*(C) \propto C^{a}, \quad D^*(C) \propto C^{b}, \qquad a = \frac{\beta}{\alpha+\beta}, \quad b = \frac{\alpha}{\alpha+\beta}$$
   - *Worked example (Chinchilla $a \approx b \approx 0.5$):* Increasing compute by $100\times$ scales both $N^*$ and $D^*$ by $\sqrt{100} = 10\times$. A 1B model on 20B tokens maps to a 10B model on 200B tokens.

7. **Critical batch size (McCandlish et al. 2018; Kaplan et al. 2020):**
   $$\frac{S}{S_{\min}} - 1 = \left(\frac{E}{E_{\min}} - 1\right)^{-1}, \qquad B_{\text{crit}} = \frac{E_{\min}}{S_{\min}} \approx \frac{\mathrm{tr}(\mathrm{Cov}[g])}{\|\mathbb{E}[g]\|_2^2}$$
   $$C_{\min}(C) \equiv \frac{C}{1 + B / B_{\text{crit}}(L)}, \qquad B_{\text{crit}}(L) \approx 2.1 \times 10^8\text{ tokens} \cdot L^{-4.8}$$
   - At $B = B_{\text{crit}}$, both steps $S/S_{\min}$ and examples $E/E_{\min}$ equal $2$.

---

## 5. Code & Implementation Patterns

*Lecture 9 is a slide deck with no official code. The snippet below is **illustrative**, based on the IsoFLOP workflow in Assignment 3.*

```python
import numpy as np

# Illustrative IsoFLOP (Chinchilla Method 2) fitting workflow
def fit_isoflop(budgets_flops, eval_loss_fn):
    """
    budgets_flops: list of fixed compute budgets C (e.g., [1e19, 1e20, 1e21])
    eval_loss_fn(N, D): trains model of size N on D tokens from scratch, returns val loss
    """
    C_list, N_opt_list, D_opt_list = [], [], []

    for C in budgets_flops:
        # Sweep N over ~2 orders of magnitude, centred on D = 20N (C = 120 N^2)
        N_guess = np.sqrt(C / 120.0)
        N_grid = N_guess * np.geomspace(0.25, 4.0, num=7)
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

## 6. Common Pitfalls, Gotchas & Subtle Facts

- **Truncating a cosine run biases the curve.** A checkpoint partway through a long cosine run still has a high LR, so it looks worse than a run scheduled to end there. Give every `(N, D)` point its own schedule (or use WSD branching — see [Lecture 11](11-scaling-laws-details.md)). Note that Porian et al. (2024) found decay alone shifts the exponent less than parameter accounting, warmup, and per-scale HP tuning.
- **Omitting $L_\infty$ distorts the slope.** The local log–log slope is $-\alpha (L - L_\infty)/L$, so a pure power-law fit near the floor understates $\alpha$, and one fitted far above the floor extrapolates to losses that are too low. Polynomial and exponential fits also look nearly identical over less than a decade of scale.
- **Counting embeddings distorts $L(N)$ — and changes the local frontier.** Vocabulary matrices behave differently from Transformer blocks and dominate small models (Pearce & Song 2024 show non-embedding accounting tilts Chinchilla's surface locally from 0.51 to 0.78). For MoEs, separate total vs. active parameters.
- **Upstream perplexity $\ne$ downstream accuracy.** Tay et al. (2023) show downstream metrics (SuperGLUE) can scale erratically and invert rankings relative to perplexity.
- **Parametric fits are numerically fragile.** Poor optimizer convergence or bad initial guesses produce biased exponents (Besiroglu et al. 2024). Cross-check with IsoFLOPs (Method 2) and fit exponents in log–log space.
- **Single-epoch & fixed-filter assumptions.** Past ~4 epochs, swap in effective data $D'$ (Muennighoff et al. 2023); past ~8 epochs on fixed data, loss can actually rise (Kim et al.). As compute grows, loosen quality filters to avoid heavy repetition (Goyal et al. 2024).

---

## 7. Cross-Lecture Connections & Assignments

- **Direct follow-on:** [Lecture 11: Scaling Laws — Details](11-scaling-laws-details.md) covers practical recipes (Cerebras-GPT, MiniCPM, DeepSeek), $\mu$P, WSD schedules, Muon, data-constrained repetition, and inference-aware over-training.
- **Unit synthesis:** [Unit 3: Scaling Laws](../units/03-scaling-laws.md).
- **Resource accounting & FLOPs:** [Lecture 2: PyTorch & Resource Accounting](02-pytorch-resource-accounting.md) derives $C \approx 6ND$ and parameter counts.
- **Architecture & schedule knobs:** [Lecture 3: Architectures & Hyperparameters](03-architectures-hyperparameters.md) covers Transformer structure, parameter allocation, and LR schedules.
- **MoE scaling:** [Lecture 4: Attention Alternatives & MoE](04-attention-alternatives-moe.md) decouples total vs. active parameters.
- **Why over-training matters:** [Lecture 10: Inference](10-inference.md) quantifies serving compute and shows why lifetime inference dominates one-time training.
- **Evaluation & data composition:** [Lecture 12: Evaluation](12-evaluation.md) explains why perplexity/BPB yields smoother scaling curves than accuracy; [Lecture 13: Data I — Sources](13-data-curation.md) and [Lecture 14: Data II — Processing](14-data-processing.md) govern the data quality, mixing, and uniqueness that shift scaling-law intercepts and effective data $D'$.
- **Assignment:** [Assignment 3: Scaling](../assignments.md) replicates Chinchilla Method 2 (IsoFLOP) via a training API.
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).

---

## 8. What Changed from 2025

- **Motivating cluster:** 10,000 H100s for a month (2025) $\to$ 10,000 B200s for a month (2026).
- **Kaplan vs. Chinchilla discrepancy:** 2025 attributed the gap mainly to unmatched cosine LR decay. 2026 presents two explanations: **Porian et al. (2024)** (output-head FLOPs, overlong small-budget warmup, and per-scale batch/LR/$\beta_2$ tuning recover $a = 0.497$ without decay; decay alone gives $0.571$) and **Pearce & Song (2024)** (non-embedding accounting bends Chinchilla's surface locally from 0.51 to 0.78 on small models).
- **Data-scaling additions:** Contrasts **Data Mixing Laws** (Ye et al. 2024) with **DataDecide** (Magnusson et al. 2025, 150M predicts 1B pairwise winner ~80% of the time); adds **Kim, Kotha, Liang, and Hashimoto** (*Pre-training under infinite compute*) on epoch overfitting and regularization/ensembling asymptotes; adds **Goyal et al. (2024)** on scale-aware data filtering.
- **MoE & $\mu$P additions:** Adds **Abnar et al. (2025)** on MoE sparsity / total vs. active parameter IsoFLOP surfaces (alongside Gulrajani et al. 2023 on diffusion) and **Yao et al. (2024)**'s $\mu$P width-scaling table.

---

## 9. Sources & References

- **Spring 2026 lecture:** [slides (PDF)](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_09.pdf)
- **Spring 2025 lecture:** [slides (PDF)](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%209%20-%20Scaling%20laws%20basics.pdf)
- **Community notes:** [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-09.md), [Qihong Ruan, Spring 2025](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec09.md), [Qihong Ruan, scaling deep dive](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/deep-dives/scaling.md)
- **Companion lesson and quiz:** [Lecture 9](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=9)
- **Key Papers:**
  - Hestness et al. (2017) — *Deep Learning Scaling is Predictable, Empirically* ([arXiv:1712.00409](https://arxiv.org/abs/1712.00409))
  - McCandlish et al. (2018) — *An Empirical Model of Large-Batch Training* ([arXiv:1812.06162](https://arxiv.org/abs/1812.06162))
  - Rosenfeld et al. (2020) — *A Constructive Prediction of the Generalization Error Across Scales* ([arXiv:1909.12673](https://arxiv.org/abs/1909.12673))
  - Kaplan et al. (2020) — *Scaling Laws for Neural Language Models* ([arXiv:2001.08361](https://arxiv.org/abs/2001.08361))
  - Bahri et al. (2021) — *Explaining Neural Scaling Laws* ([arXiv:2102.06701](https://arxiv.org/abs/2102.06701))
  - Hoffmann et al. (2022) — *Training Compute-Optimal Large Language Models* ([arXiv:2203.15556](https://arxiv.org/abs/2203.15556))
  - Tay et al. (2022) — *Scaling Laws vs Model Architectures* ([arXiv:2207.10551](https://arxiv.org/abs/2207.10551))
  - Tay et al. (2023) — *Scale Efficiently: Insights from Pre-training and Fine-tuning Transformers* ([arXiv:2109.10686](https://arxiv.org/abs/2109.10686))
  - Yang et al. (2022) — *Tensor Programs V: $\mu$P* ([arXiv:2203.03466](https://arxiv.org/abs/2203.03466))
  - Muennighoff et al. (2023) — *Scaling Data-Constrained Language Models* ([arXiv:2305.16264](https://arxiv.org/abs/2305.16264))
  - Besiroglu et al. (2024) — *Chinchilla Scaling: A Replication Attempt* ([arXiv:2404.10102](https://arxiv.org/abs/2404.10102))
  - Goyal et al. (2024) — *Scaling Laws for Data Filtering* ([arXiv:2404.07177](https://arxiv.org/abs/2404.07177))
  - Porian et al. (2024) — *Resolving Discrepancies in Compute-Optimal Scaling of Language Models* ([arXiv:2406.19146](https://arxiv.org/abs/2406.19146))
  - Pearce & Song (2024) — *Reconciling Kaplan and Chinchilla Scaling Laws* ([arXiv:2406.12907](https://arxiv.org/abs/2406.12907))
  - Ye et al. (2024) — *Data Mixing Laws* ([arXiv:2403.16952](https://arxiv.org/abs/2403.16952))
  - Abnar et al. (2025) — *Parameters vs FLOPs: Scaling Laws for Optimal Sparsity for MoE LMs* ([arXiv:2501.12370](https://arxiv.org/abs/2501.12370))
  - Magnusson et al. (2025) — *DataDecide: How to Predict Best Pretraining Data with Small Experiments* ([arXiv:2504.11393](https://arxiv.org/abs/2504.11393))
