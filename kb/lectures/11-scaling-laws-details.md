# Lecture 11: Scaling Laws — Details & Practice

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture** | 11 (`s2025-L11`) |
| **Title** | Scaling laws (Details) |
| **Unit** | [Unit 3: Scaling Laws](../units/03-scaling-laws.md) |
| **Instructor** | Tatsunori Hashimoto |
| **Editions** | Spring 2025 (2025-05-06, 55-page PDF slides) · Spring 2026 ("Scaling Laws II", 1:17:04, 58-page slides) |
| **Type** | Slides (non-executable) |
| **Videos** | [Spring 2025](https://www.youtube.com/watch?v=OSYuUqGBQxw) ([playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_)) · [Spring 2026](https://www.youtube.com/watch?v=vTfEyOyzV9E&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=11) ([playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)) |
| **Official Source** | [Lecture 11 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%2011%20-%20Scaling%20details.pdf) |
| **Related Assignments** | [Assignment 3: Scaling](../assignments.md) ([repo](https://github.com/stanford-cs336/assignment3-scaling/tree/spring2025)) |

---

## 2. Core Thesis & Big Picture

Chinchilla (2022) tells you *in principle* how to trade off model size $N$ and data size $D$. In the wild, three practical problems dominate:
1. **Architecture hyperparameters:** Setting width, depth, and aspect ratio at target scale.
2. **Optimizer hyperparameters:** Setting learning rate $\eta$ and batch size $B$, which drift with scale under naive parameterization.
3. **Sweep compute cost:** Running independent from-scratch runs for every point on a Chinchilla grid turns an $O(n)$ sweep into $O(n^2)$.

Modern labs stake out two complementary philosophies:
- **Enforce invariance via $\mu$P** (Cerebras-GPT, MiniCPM): reparameterize initialization and per-layer LRs so the optimal LR transfers zero-shot across width.
- **Fit the drift directly** (DeepSeek): skip $\mu$P, assume architecture ratios are roughly stable, and empirically extrapolate $B^*(C)$ and $\eta^*(C)$ from small runs.

Both pair well with **WSD (warmup–stable–decay)** schedules to make Chinchilla sweeps cheap by reusing a single constant-LR backbone run.

---

## 3. Key Concepts & Mechanics

### 3.1 Real-World Scaling Recipes Compared

| Model / Lab | HP Transfer Strategy | LR Schedule / Sweep Trick | Chinchilla Method & Key Ratio |
|---|---|---|---|
| **Cerebras-GPT (2023)** (0.1–13B) | $\mu$P (`scale_emb=10, lr=6e-3, init_base=0.08`) | Direct Chinchilla formula | Standard Chinchilla (20:1) |
| **MiniCPM (2024)** (1–2.5B) | $\mu$P (`scale_emb=12, scale_depth=1.4, init_std=0.1, lr=0.01`); ~5× jump from ladder to final | **WSD** (~10% decay) to branch checkpoints cheaply | Method 1 & Method 3 joint fit (**192:1** tokens/param) |
| **DeepSeek LLM (2024)** (7B, 67B) | No $\mu$P; grid small runs within 0.25% of min loss, fit $B^*(C)$ and $\eta^*(C)$ | WSD-style (fast warmup + two 10% decay steps) | **IsoFLOP** (Method 2) |
| **Llama 3 (2024)** | Sparse public HP details | — | **IsoFLOP** (**39:1** ratio); sigmoid compute$\to$downstream curve |
| **Hunyuan-Large (2024)** (MoE) | Sparse public HP details | — | **IsoFLOP** on active params (**96:1** data-to-active-param) |
| **MiniMax-01 (2025)** | Architecture comparison (linear vs. hybrid vs. softmax) | — | Method 1 (lower envelope) |

### 3.2 WSD (Warmup–Stable–Decay) Schedules
Because cosine schedules tie the entire curve to a fixed terminal horizon $T$, early checkpoints from a long cosine run are not valid scaling-law data points. **WSD** breaks the schedule into three phases:
1. **Warmup:** Linear ramp to peak LR over a fixed step count.
2. **Stable:** Long plateau at constant peak LR.
3. **Decay:** Short, rapid cooldown (typically ~10% of steps; MiniCPM/DeepSeek report matching cosine endpoints).

**Why it cuts sweep cost from $O(n^2)$ toward $O(n)$:** Train *one* long warmup+stable trunk, save checkpoints along the stable phase, and branch short decay tails at each target token budget $D_i$. The decay tail is also a natural slot to anneal in higher-quality data.

### 3.3 Maximum Update Parameterization ($\mu$P)
$\mu$P (Yang et al. 2022) enables **$\mu$Transfer** — tuning LR on a cheap narrow proxy model and transferring it zero-shot to a much wider model — by enforcing two width-scaling invariants on $h_l = W_l h_{l-1}$ ($W_l \in \mathbb{R}^{n_l \times n_{l-1}}$):
- **A1 (Stable init activations):** Each coordinate of $h_l$ stays $\Theta(1)$ at init ($\|h_l\|_2 = \Theta(\sqrt{n_l})$).
- **A2 (Feature learning):** After one gradient step, each coordinate of $\Delta h_l$ stays $\Theta(1)$ ($\|\Delta h_l\|_2 = \Theta(\sqrt{n_l})$), avoiding the vanishing-update NTK limit.

| Component | Standard Parameterization (SP) | $\mu$P ("baby $\mu$P" from L11 slides) |
|---|---|---|
| Weight init std $\sigma_l$ | $\Theta(1/\sqrt{n_{l-1}})$ | $\Theta\big(\frac{1}{\sqrt{n_{l-1}}}\min(1, \sqrt{n_l/n_{l-1}})\big)$ |
| Hidden LR (SGD) | $\Theta(1)$ | $\Theta(n_l / n_{l-1})$ |
| Hidden LR (Adam) | $\Theta(1)$ | $\Theta(1 / n_{l-1})$ |
| Unembedding init (pre-softmax) | $1/M$ (slide note) | $1/M^2$ (slide note) |
| Optimal LR vs. width | Drifts downward | $\approx$ constant ($\mu$Transfer) |

**Empirical stress tests (L11 slides, Lingle replication):**
- **Robust to:** SwiGLU / squared-ReLU nonlinearities, varying batch sizes (though not in original derivation), zero-query init, SP-unembedding tweaks.
- **NOT robust to / breaks $\mu$P:** **RMSNorm learnable gains** (removable with little loss), **sign-based exotic optimizers** (e.g., Lion), and **strong decoupled weight decay (0.1)** — called "maybe the only significant $\mu$P failure" in the S2025 [Lecture 11 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%2011%20-%20Scaling%20details.pdf).

### 3.4 Data-Constrained Scaling & Inference-Aware Over-Training
- **Data repetition (Muennighoff et al. 2023):** Repeating unique tokens $U_D$ for up to **~4 epochs** is nearly as valuable as fresh tokens; past ~4–16 epochs returns decay steeply, saturating at $D' \le U_D(1 + R_D^*)$.
- **Inference-aware over-training (Sardana & Frankle 2023):** Minimizing total lifecycle cost $C_{\text{total}} = 6ND + 2ND_{\text{inf}}$ shifts the optimum to **smaller $N$, larger $D$** as expected inference volume $D_{\text{inf}}$ grows. Canonical example: **Llama 3 8B** trained on 15T tokens (**1,875 tokens/param**, ~94× Chinchilla's 20:1) vs. **Llama 3 70B** (~214 tokens/param).

---

## 4. Equations & Back-of-the-Envelope Rules

1. **$\mu$P Condition A1 (init std via matrix concentration):**
   $$\|W_l\|_* \approx \sigma_l(\sqrt{n_{l-1}} + \sqrt{n_l}), \qquad \sigma_l = \frac{\sqrt{n_l / n_{l-1}}}{\sqrt{n_{l-1}} + \sqrt{n_l}} = \Theta\!\left(\frac{1}{\sqrt{n_{l-1}}}\min\!\left\{1, \sqrt{\frac{n_l}{n_{l-1}}}\right\}\right)$$
   - *Note from L11 slides (`:278, :338`):* The slide displays the variance/std factor without the square root in one shorthand recap; the dimensionally consistent std gives $\|W_l\|_* \approx \sqrt{n_l/n_{l-1}}$, so $\|h_l\|_2 \approx \|W_l\|_* \|h_{l-1}\|_2 = \Theta(\sqrt{n_l})$.

2. **$\mu$P Condition A2 (layerwise LR scaling):**
   - Rank-1 SGD update $\Delta W_l = -\eta_l (\nabla_{h_l} \ell) h_{l-1}^\top$.
   - Requiring $\|\Delta W_l h_{l-1}\|_2 = \Theta(\sqrt{n_l})$ yields $\|\Delta W_l\|_* = \Theta(\sqrt{n_l / n_{l-1}})$.
   - With $\Delta \ell = O(1)$, $\|\nabla_{W_l} \ell\|_* = \Theta(\sqrt{n_{l-1} / n_l})$, giving:
     $$\eta_l^{\text{SGD}} = \Theta\!\left(\frac{n_l}{n_{l-1}}\right), \qquad \eta_l^{\text{Adam}} = \Theta\!\left(\frac{1}{n_{l-1}}\right)$$
   - *Worked check:* Doubling model width ($n_l, n_{l-1} \to 2\times$) keeps SGD hidden LR constant, halves Adam hidden LR.

3. **Data-constrained effective tokens (Muennighoff et al. 2023):**
   $$D' = U_D + U_D R_D^* \left(1 - e^{-R_D / R_D^*}\right), \qquad R_D^* \approx 15$$
   - $U_D$: unique tokens; $R_D$: number of repetitions; saturation ceiling: $U_D(1 + R_D^*) \approx 16 U_D$.

4. **Total lifecycle compute (Sardana & Frankle 2023):**
   $$C_{\text{total}} \approx \underbrace{6ND}_{\text{train}} + \underbrace{2ND_{\text{inf}}}_{\text{inference}}$$
   - *Worked example:* For **Llama 3 8B** ($N=8\text{B}, D=15\text{T}$), $D/N = 15\text{T}/8\text{B} = \mathbf{1{,}875}$ tokens/param (93.75× Chinchilla's 20:1).

5. **Spring 2026 empirical hyperparameter scaling laws (StepFun study):**
   $$B^*(D) \approx k_B D^{1/2}, \qquad \eta^*(N, D) \approx k_\eta D^p N^{-q} \quad (p, q > 0)$$

---

## 5. Code & Implementation Patterns

*Lecture 11 is a slide deck with no official code. The WSD schedule below is **illustrative**, following the MiniCPM/DeepSeek schedule described in [Lecture 11 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%2011%20-%20Scaling%20details.pdf).*

```python
import math

def wsd_lr(step: int, warmup: int, stable_end: int, total: int, peak_lr: float, min_lr: float = 0.0, decay: str = "linear") -> float:
    """Illustrative Warmup-Stable-Decay (WSD) schedule.
    Branch from any checkpoint in [warmup, stable_end] with a short decay (~10% of steps).
    """
    if step < warmup:
        return peak_lr * (step / warmup)
    if step < stable_end:
        return peak_lr
    frac = min(1.0, (step - stable_end) / max(1, total - stable_end))
    if decay == "cosine":
        return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * frac))
    return min_lr + (peak_lr - min_lr) * (1.0 - frac)
```

---

## 6. Spring 2025 -> Spring 2026 Delta

From [narain1's notes](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-11.md) (S2026 slides expand from 55 to 58 pages):
- **New optimizer scaling section — Muon:** S2026 adds a full discussion of **Muon** (orthogonalizing momentum matrix updates $B_t = USV^\top \to UV^\top$ via 5 Newton–Schulz iterations on tensor cores; AdamW for vectors). Emphasizes optimizer comparison hygiene: tune LR and weight decay independently per optimizer, and compare across *both* compute scale $C$ and Chinchilla ratio $D/N$. Notes Kimi K2 trained with Muon, proving workability at scale without a matched AdamW ablation.
- **StepFun empirical HP study:** Adds $B^*(D) \approx k_B D^{1/2}$ and $\eta^*(N, D) \approx k_\eta D^p N^{-q}$.
- **Kimi K2 MoE sparsity scaling:** Selects sparsity ratio $s = E/k = 48$ near the bend of the loss-vs-FLOPs curve.
- **Cautious AdamC / Marin-Delphi failure case:** Illustrates sudden blow-up after orders of magnitude of clean linear scaling.
- **Post-training scaling gap:** Explicitly notes there is still no mature joint scaling law integrating pretraining, SFT, and RLVR.

---

## 7. Common Pitfalls, Gotchas & Subtle Facts

- **Confusing LR transfer with batch-size invariance:** $\mu$P stabilizes the optimal *base LR* across width, NOT the critical batch size (which still grows as target loss decreases).
- **Applying $\mu$P blindly with strong weight decay or RMSNorm gains:** Strong decoupled weight decay (0.1) and learnable RMSNorm gains break $\mu$P transfer. Validate at one intermediate width before committing the final run.
- **Ignoring grid quantization error in DeepSeek-style sweeps:** Coarse $(\eta, B)$ grids produce noisy optima and questionable fitted slopes (explicitly flagged in [Lecture 11 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%2011%20-%20Scaling%20details.pdf): "Learning rate fit looks a bit questionable").
- **Assuming 20:1 is a universal law:** Public studies span 20:1 (Chinchilla), 39:1 (Llama 3 IsoFLOP), 96:1 (Hunyuan active params), and 192:1 (MiniCPM joint fit). Optimal ratio depends on architecture, data quality, and inference objective.
- **Confusing MiniCPM's 192:1 with DeepSeek:** 192:1 is MiniCPM's fitted tokens-per-parameter ratio, not DeepSeek's.

---

## 8. Cross-Lecture Connections & Assignments

- **Predecessor:** [Lecture 9: Scaling Laws — Basics](09-scaling-laws-basics.md) (power laws, Kaplan vs. Chinchilla, 3 fitting methods).
- **Unit synthesis:** [Unit 3: Scaling Laws](../units/03-scaling-laws.md).
- **FLOPs & optimizer accounting:** [Lecture 2: PyTorch & Resource Accounting](02-pytorch-resource-accounting.md) ($C \approx 6ND$, memory footprint of Adam vs. Muon/StepFun-style optimizers).
- **Why over-training pays off:** [Lecture 10: Inference](10-inference.md) (memory-bound decoding, lifetime serving cost); see also [Lecture 18: Full-Stack Inference (S2026)](18-guest-dan-fu-inference-2026.md).
- **Architecture & MoE knobs:** [Lecture 3: Architectures & Hyperparameters](03-architectures-hyperparameters.md), [Lecture 4: Mixture of Experts](04-mixture-of-experts.md).
- **Evaluation & data-constrained scaling:** [Lecture 12: Evaluation](12-evaluation.md) (perplexity vs. downstream metrics); [Lecture 13: Data Curation](13-data-curation.md) and [Lecture 14: Data Processing](14-data-processing.md) (unique token budgets, repetition, RegMix, simulated epoching).
- **Assignment:** [Assignment 3: Scaling](../assignments.md).
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).

---

## 9. Sources & References

- **Spring 2025 lecture:** [slides (PDF)](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%2011%20-%20Scaling%20details.pdf)
- **Spring 2026 lecture:** [slides (PDF)](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_11.pdf)
- **Community notes:** [Qihong Ruan, Spring 2025](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec11.md), [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-11.md)
- **Companion lesson and quiz:** [Lecture 11](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=11)
- **Key Papers:**
  - McCandlish et al. (2018) — *An Empirical Model of Large-Batch Training* ([arXiv:1812.06162](https://arxiv.org/abs/1812.06162))
  - Yang et al. (2022) — *Tensor Programs V: $\mu$Transfer* ([arXiv:2203.03466](https://arxiv.org/abs/2203.03466))
  - Dey et al. (2023) — *Cerebras-GPT* ([arXiv:2304.03208](https://arxiv.org/abs/2304.03208))
  - Muennighoff et al. (2023) — *Scaling Data-Constrained Language Models* ([arXiv:2305.16264](https://arxiv.org/abs/2305.16264))
  - Sardana & Frankle (2023) — *Beyond Chinchilla-Optimal* ([arXiv:2401.00448](https://arxiv.org/abs/2401.00448))
  - DeepSeek-AI (2024) — *DeepSeek LLM* ([arXiv:2401.02954](https://arxiv.org/abs/2401.02954))
  - Hu et al. (2024) — *MiniCPM* ([arXiv:2404.06395](https://arxiv.org/abs/2404.06395))
  - Llama 3 Team (2024) — *The Llama 3 Herd of Models* ([arXiv:2407.21783](https://arxiv.org/abs/2407.21783))
  - Hunyuan-Large (2024) — ([arXiv:2411.02265](https://arxiv.org/abs/2411.02265))
  - Muon Optimizer — [Keller Jordan blog post](https://kellerjordan.github.io/posts/muon/)
