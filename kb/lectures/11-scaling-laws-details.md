# Lecture 11: Scaling Laws — Details & Practice

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture** | 11 (`s2026-L11`) |
| **Title** | Scaling — Case Study and Details |
| **Unit** | [Unit 3: Scaling Laws](../units/03-scaling-laws.md) |
| **Instructor** | Tatsunori Hashimoto |
| **Edition** | Spring 2026 ("Scaling Laws II", 1:17:04, 58-page PDF slides) |
| **Type** | Slides (non-executable) |
| **Videos** | [Spring 2026](https://www.youtube.com/watch?v=vTfEyOyzV9E&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=11) ([playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)) · [Spring 2025](https://www.youtube.com/watch?v=OSYuUqGBQxw) ([playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_)) |
| **Official Source** | [Lecture 11 slides (Spring 2026)](https://github.com/stanford-cs336/lectures/blob/main/lecture_11.pdf) |
| **Related Assignments** | [Assignment 3: Scaling](../assignments.md) ([repo](https://github.com/stanford-cs336/assignment3-scaling/tree/main)) |

---

## 2. Core Thesis & Big Picture

Chinchilla (2022) fixes the compute-optimal $(N, D)$ tradeoff in principle, leaving three operational bottlenecks in practice:
1. **Architecture hyperparameters:** Setting width, depth, aspect ratio, and MoE sparsity at target scale.
2. **Optimizer & training hyperparameters:** Setting learning rate $\eta$, batch size $B$, weight decay, and optimizer choice — all of which can drift with scale.
3. **Sweep compute cost:** Training a fresh cosine run for every token budget inflates Chinchilla sweep cost from $n$ to $n^2$ (the slides' shorthand).

Production recipes divide into two philosophies:
- **Enforce width invariance via $\mu$P** (Cerebras-GPT, MiniCPM): rescale initialization and per-layer LRs so $\eta^*$ transfers zero-shot across width.
- **Fit hyperparameter drift empirically** (DeepSeek, Qwen, StepFun): skip $\mu$P, map the $(B, \eta)$ loss basin at small scale, and extrapolate power laws in $C$ or $(N, D)$.

Three more ideas support either route. **WSD (warmup–stable–decay)** schedules let one run serve every token budget. **Optimizer claims** must be checked across both compute $C$ and data ratio $D/N$ (Wen et al., Marin/Delphi, Kimi K2). And two corrections from Lecture 9 change the target itself: **repeated data** (Muennighoff et al.) and **inference-aware over-training** (Sardana & Frankle).

---

## 3. Key Concepts & Mechanics

### 3.1 Real-World Scaling Recipes Compared

| Model / Lab | HP Transfer Strategy | LR Schedule / Sweep Trick | Scaling Focus & Key Ratio |
|---|---|---|---|
| **Cerebras-GPT (2023)** (111M–13B) | $\mu$P on 111M–2.7B (`scale_emb=10, lr=6e-3, init_base=0.08`) | Direct Chinchilla formula | Standard Chinchilla (20:1); loss 0.43% lower on average and easier to predict than with SP; 6.7B and 13B used SP |
| **MiniCPM (2024)** (1–2.5B) | $\mu$P (`scale_emb=12, scale_depth=1.4, init_std=0.1, lr=0.01`); ~5× ladder jump; fits $B_{\text{opt}}(L)$ | **WSD** (exponential decay over ~10% of tokens) to branch checkpoints cheaply | Method 1 & Method 3 joint fit (**95.6:1** on Ultratext slide; **192:1** average in paper) |
| **DeepSeek LLM (2024)** (7B, 67B) | No $\mu$P; grid small runs within 0.25% of min loss, fit $B^*(C)$ and $\eta^*(C)$ | Multi-step WSD (constant to 80%, drop to 31.6% at 80% and 10% at 90%) | **IsoFLOP** (Method 2); accurately predicts 7B & 67B losses |
| **Qwen 2.5 / 3 (2024–25)** | Empirical $(\eta^*, B^*)$ fits across dense (44M–14B) & MoE (44M–1B active), 0.8B–600B tokens | Multi-stage pretraining schedules | Few public quantitative details; guides MoE parity with dense models |
| **Llama 3 (2024)** | Sparse public HP details | — | **IsoFLOP** $6\times 10^{18}\text{–}10^{22}$ FLOPs (**39:1** ratio); compute $\to$ NLL $\to$ sigmoid accuracy |
| **Hunyuan-Large (2024)** (MoE) | Sparse public HP details | — | **IsoFLOP** on active params (**96:1** tokens per active param) |
| **MiniMax-01 (2025)** | Architecture scaling (70M–7B) | — | Method 1 envelope: Softmax vs. Lightning vs. Hybrid-lightning attention |
| **Kimi K2 (2025)** (1.04T / 32B MoE) | **MuonClip** (Muon + weight decay + QK-Clip) on 15.5T tokens | WSD: 10T tokens at constant LR, then 5.5T of cosine decay | **MoE sparsity scaling law**: $s = E/k = 48$ (8/384 active + 1 shared) cuts FLOPs 1.69×/1.39×/1.15× vs. $s = 8, 16, 32$ at loss 1.5 |

### 3.2 WSD (Warmup–Stable–Decay) Schedules
Because cosine schedules tie the entire curve to a fixed terminal horizon $T$, early checkpoints from a long cosine run are not valid scaling-law data points. **WSD** breaks the schedule into three phases:
1. **Warmup:** Linear ramp to peak LR over a fixed step count.
2. **Stable:** Long plateau at constant peak LR.
3. **Decay:** Short drop in LR. MiniCPM found 10% of the tokens sufficient and 2.5% too short. MiniCPM and DeepSeek both report matching cosine's final loss. Kimi K3 (2026, [arXiv:2607.24653](https://arxiv.org/abs/2607.24653)) tuned each schedule separately, found cosine consistently better, and returned to it. GLM-4.5 ([arXiv:2508.06471](https://arxiv.org/abs/2508.06471)) also chose cosine.

**Why it cuts sweep cost from $O(n^2)$ toward $O(n)$:** Train *one* long warmup+stable trunk, save checkpoints along the plateau, and branch short decay tails at each target token budget $D_i$. *Worked check:* five budgets of 20–100B tokens cost 300B with cosine and 90B + 30B = 120B with WSD. The decay is also a natural place for higher-quality data. **Costs:** checkpoints must be decayed before they can be compared, and the decay's length and shape are extra choices.

### 3.3 Batch Size, Learning Rate, and StepFun's Step Law
- **Critical batch size (McCandlish et al. 2018):** Larger batches average away gradient noise until signal dominates. As loss falls, true gradients shrink relative to per-example noise, so $B_{\text{crit}}$ grows. MiniCPM fits $\log B_{\text{opt}} = -6.24\log L + 20.91$ across 9M, 30M, and 170M models.
- **DeepSeek empirical laws (2024):** Collects runs within 0.25% of minimum loss across small grids and fits $B_{\text{opt}}(C)$ and $\eta_{\text{opt}}(C)$ in non-embedding FLOPs. Coarse grid quantization leaves the LR slope noisy ("looks a bit questionable" in the slides).
- **StepFun "Step Law" (Li et al. 2025, [arXiv:2503.04715](https://arxiv.org/abs/2503.04715)):** High-resolution $(B, \eta)$ grid search across 59M–1B dense models up to 100B tokens:
  1. **Convexity:** Pretraining loss over $(\log B, \log \eta)$ is smooth and nearly convex along each coordinate, so optima are cleanly identifiable.
  2. **Separate roles for $N$ and $D$:** The optimal batch depends mainly on $D$ ($B^* \propto D^{0.571}$). The optimal LR falls with $N$ and rises with $D$ ($\eta^* \propto N^{-0.713} D^{0.307}$). Both were fitted at their joint optimum under cosine decay, so the likely reason for the $+D$ exponent is that the batch grows too.
  3. **Fixed batch gives the opposite sign:** Zhou et al. (2026, [arXiv:2601.05049](https://arxiv.org/abs/2601.05049)) fit $\eta = 38.46\,N^{-0.222}D^{-0.351}$ on Qwen3-style MoEs (550M–3B) at a fixed 4M-token batch in WSD's constant-LR phase. Delphi's second recipe also lowers LR as $(T_0/T)^{0.3}$ at a fixed batch. The slides cite Zhou et al. for the warning that the $+D$ trend is fragile under WSD.
  4. **Robustness:** Generalizes reasonably across MoE sparsity ratios ($N_a/N = 0.27, 0.58$) and bilingual/code corpora, though data mix shifts the exact minimum.

### 3.4 Optimizer Scaling Hygiene & Muon
**Why optimizer benchmarks mislead (Wen et al. 2025, [arXiv:2509.02046](https://arxiv.org/abs/2509.02046)):**
- **Problem 1 — unequal HP tuning:** On 130M models, tuning AdamW's LR from `6e-4` to `8e-3` yields a **2× speedup**, matching Mars and NAdamW. Optimal weight decay differs sharply across optimizers (e.g., Lion peaks at `wd ≈ 0.6` vs. AdamW at `0.1`).
- **Problem 2 — scale and $D/N$ dependence:** The study covers eleven optimizers including AdamW, on 130M–1.2B models at 1×–8× Chinchilla. Speedup means tokens needed to reach a given loss, not time. At 8× Chinchilla, the lead of Muon and SOAP over tuned AdamW shrinks from **~1.4× at 130M to ~1.1× at 1.2B**. Matrix-based optimizers (Muon, SOAP, Kron) led scalar ones up to 520M; at 1.2B, NAdamW also reached ~1.1×. Muon was best at 1× Chinchilla, and SOAP overtook it on small models at 8×–16×. Shampoo was not tested. Comparing checkpoints before the decay ends can flip rankings.
- **Problem 2.5 — sudden extrapolation failure (Marin / Delphi, [Held 2026](https://openathena.ai/blog/delphi/)):** Cautious AdamC with $\sqrt{B}$ LR scaling fit seven IsoFLOP buckets cleanly from $3\times 10^{18}$ to $3\times 10^{20}$ FLOPs, then missed by 0.8% at $10^{21}$, missed by 2.5% at $10^{22}$, and **diverged at $10^{23}$ FLOPs**. Adding a token-horizon LR correction and switching to **AdamH** (constraining projection weights to a Frobenius-norm sphere, eliminating weight decay) brought the $10^{23}$ run within 0.2% of prediction.

**Muon (Jordan 2024):**
- Applies to 2-D matrix parameters (hidden attention/MLP weights); 1-D norm gains/biases, embeddings, and readout head stay on AdamW.
- Forms momentum $B_t = \mu B_{t-1} + G_t$ and approximately orthogonalizes its spectrum ($B_t = USV^\top \mapsto UV^\top = (B_t B_t^\top)^{-1/2} B_t$) via **5 Newton–Schulz iterations** ($p(s) = 3.4445s - 4.7750s^3 + 2.0315s^5$), using only tensor-core-friendly matrix multiplications (no SVD).
- Sits in the matrix-preconditioner family alongside **Shampoo** (Kronecker factors $L_t, R_t$ applying $L_t^{-1/4} G_t R_t^{-1/4}$) and **SOAP** (Adam in Shampoo's periodically updated eigenbasis), but drops persistent second-order buffers — costing **142 ms/step** vs. **139 ms** for Adam on the 8×H100 NanoGPT speedrun (vs. 154–179 ms for DistributedShampoo and 301 ms for an early SOAP implementation; a good implementation can cut matrix-method overhead below 10%).
- **At scale (Kimi K2):** Pre-trained a 1.04T total / 32B active MoE on 15.5T tokens with no loss spikes using **MuonClip** (Muon + weight decay + a rule matching Adam's update size + QK-Clip). QK-Clip was needed because plain Muon let attention logits pass 1,000 in a 53B-parameter test MoE. The run shows that Muon with safeguards works at 1T; any speedup over AdamW there is unmeasured, since there was no matched AdamW run.

### 3.5 Maximum Update Parameterization ($\mu$P)
$\mu$P (Yang et al. 2022; spectral derivation in Yang, Simon, Bernstein 2023) enables **$\mu$Transfer** — tuning base LR on a cheap narrow proxy and transferring zero-shot to a wide model — by enforcing two width-scaling invariants on $h_l = W_l h_{l-1}$ ($W_l \in \mathbb{R}^{n_l \times n_{l-1}}$):
- **A1 (Stable init activations):** Each coordinate of $h_l$ stays $\Theta(1)$ at init ($\|h_l\|_2 = \Theta(\sqrt{n_l})$).
- **A2 (Feature learning):** After one gradient step, each coordinate of $\Delta h_l$ stays $\Theta(1)$ ($\|\Delta h_l\|_2 = \Theta(\sqrt{n_l})$), avoiding the vanishing-update NTK limit.

| Layer / Component (width $n$, fixed $d_{\text{in}}, d_{\text{out}} = O(1)$) | Standard Parameterization (SP) | $\mu$P (Yang et al. 2022 / Lingle 2024) |
|---|---|---|
| **General rule** ($n_{l-1} \to n_l$) | $\sigma_l^2 = \Theta(1/n_{l-1})$; $\eta^{\text{SGD}}, \eta^{\text{Adam}} = \Theta(1)$ | $\sigma_l^2 = \Theta\!\big(\frac{1}{n_{l-1}}\min(1, \frac{n_l}{n_{l-1}})\big)$; $\eta^{\text{SGD}} = \Theta(\frac{n_l}{n_{l-1}})$; $\eta^{\text{Adam}} = \Theta(\frac{1}{n_{l-1}})$ |
| **Input / Embedding** ($O(1) \to n$) | Init var $\Theta(1)$; SGD $\Theta(1)$; Adam $\Theta(1)$ | Init var $\Theta(1)$; SGD $\Theta(n)$; Adam $\Theta(1)$ |
| **Hidden layers (Q/K/V/O, MLP)** ($n \to n$) | Init var $\Theta(1/n)$; SGD $\Theta(1)$; Adam $\Theta(1)$ | Init var $\Theta(1/n)$; SGD $\Theta(1)$; Adam $\Theta(1/n)$ |
| **Output / Unembedding** ($n \to O(1)$) | Init var $\Theta(1/n)$; SGD $\Theta(1)$; Adam $\Theta(1)$ | Init var $\Theta(1/n^2)$; SGD $\Theta(1/n)$; Adam $\Theta(1/n)$ *(tied equivalent in Cerebras-GPT: init var $\Theta(1)$, Adam LR $\Theta(1)$, logits $\times 1/n$)* |
| **Attention logits** (if $d_{\text{head}}$ scales) | $Q K^\top / \sqrt{d_{\text{head}}}$ | $Q K^\top / d_{\text{head}}$ *(identical to SP when $d_{\text{head}}$ is fixed)* |
| **Optimal base LR vs. width** | Drifts as $1/n$ | $\approx$ constant ($\mu$Transfer) |

**Why SP drifts:** SP's $1/\text{fan-in}$ init already satisfies A1. What breaks is A2: Adam moves each weight by about $\eta$, aligned with incoming activations, so $\Delta h$ per coordinate sums across the fan-in and grows like $\eta \cdot \text{width}$.

**Replication & stress tests ([Lingle 2024](https://arxiv.org/abs/2404.05728)):**
- **24-layer models, widths 128–2,048:** under $\mu$P the best base LR stays at $2^{-6}$; under SP it falls 16-fold, from $2^{-6}$ (width 128) to $2^{-8}$ (512) to $2^{-10}$ (2,048). The LR grid is 4× apart.
- **12-layer models, widths 128 (2M) to 8,192 (10B), with weight decay 0.1:** $2^{-6}$ stays best on the coarse grid; a finer 2× grid shows a slight drift.
- **Still transfers with:** SwiGLU / squared-ReLU, projection biases, 4× larger or smaller batches, zero-query init, standard unembedding init.
- **Problems:** **learnable RMSNorm gains** (vector or scalar) break transfer and can be dropped with little loss. **Lion** failed with one seed but transferred when the small model was averaged over three. In the ablation, **decoupled weight decay (`0.1`)** lowered the best LR of the smallest model 4× — "maybe the only significant $\mu$P failure" in the slides.
- **Beyond width:** depth, batch size, and training length need extensions such as Complete(d)P. Zhou et al. (2026) found a fitted LR gave better 4B and 12B MoEs than extended $\mu$Transfer, so the choice between the two routes is not settled.

### 3.6 Data-Constrained Scaling, Over-Training & Post-Training Gap
*(Data-constrained and inference-aware scaling are introduced in Lecture 9 and grouped here with the operational Chinchilla corrections.)*
- **Data repetition (Muennighoff et al. 2023):** Up to **~4 epochs** matches ~93% of fresh tokens; by ~40 epochs further passes add almost nothing. Effective data saturates at $D' \le U_D(1 + R_D^*) \approx 16.4\,U_D$, so filtering must loosen as token budgets grow.
- **Inference-aware over-training (Sardana & Frankle 2023):** Minimizing total lifecycle compute $C_{\text{total}} = 6ND + 2ND_{\text{inf}}$ shifts designs to **smaller $N$, larger $D$** (e.g., **Llama 3 8B** on 15T tokens = **1,875 tokens/param**, ~94× Chinchilla's 20:1, vs. **Llama 3 70B** at ~214).
- **Post-training scaling gap:** No mature joint scaling law yet allocates compute across pretraining, mid-training, SFT, and RLVR together.

---

## 4. Equations & Back-of-the-Envelope Rules

1. **$\mu$P Condition A1 (init std via matrix concentration):**
   $$\|W_l\|_* \approx \sigma_l(\sqrt{n_{l-1}} + \sqrt{n_l}), \qquad \sigma_l = \frac{\sqrt{n_l / n_{l-1}}}{\sqrt{n_{l-1}} + \sqrt{n_l}} = \Theta\!\left(\frac{1}{\sqrt{n_{l-1}}}\min\!\left\{1, \sqrt{\frac{n_l}{n_{l-1}}}\right\}\right)$$
   giving variance $\sigma_l^2 = \Theta\big(\frac{1}{n_{l-1}}\min(1, \frac{n_l}{n_{l-1}})\big)$, $\|W_l\|_* \approx \sqrt{n_l/n_{l-1}}$, and $\|h_l\|_2 = \Theta(\sqrt{n_l})$.

2. **$\mu$P Condition A2 (layerwise LR scaling):**
   - Rank-1 SGD update $\Delta W_l = -\eta_l (\nabla_{h_l} \ell) h_{l-1}^\top$; requiring $\|\Delta W_l h_{l-1}\|_2 = \Theta(\sqrt{n_l})$ yields $\|\Delta W_l\|_* = \Theta(\sqrt{n_l / n_{l-1}})$.
   - With $\Delta \ell = O(1)$, $\|\nabla_{W_l} \ell\|_* = \Theta(\sqrt{n_{l-1} / n_l})$, giving **$\eta_l^{\text{SGD}} = \Theta(n_l / n_{l-1})$**.
   - For **Adam**, aligned entrywise moves of size $\Theta(\eta_l)$ give $\|\Delta W_l\|_* = \Theta(\eta_l \sqrt{n_l n_{l-1}})$, yielding **$\eta_l^{\text{Adam}} = \Theta(1 / n_{l-1})$**.
   - *Worked check:* Widening a layer 16× (width 256 $\to$ 4,096) keeps SGD hidden LR unchanged and divides Adam hidden LR by 16 (`0.008` $\to$ `0.0005`).

3. **Critical batch size** (McCandlish et al. 2018):
   $$\left(\frac{S}{S_{\min}} - 1\right)\!\left(\frac{E}{E_{\min}} - 1\right) = 1, \qquad B_{\text{crit}} = \frac{E_{\min}}{S_{\min}}$$
   - At $B = B_{\text{crit}}$, both cost twice their minimum: $S = 2S_{\min}$ and $E = 2E_{\min}$.

4. **DeepSeek LLM's fitted batch/LR laws** ([arXiv:2401.02954](https://arxiv.org/abs/2401.02954), Eq. 1; $C$ in non-embedding FLOPs, $B_{\text{opt}}$ in tokens):
   $$\eta_{\text{opt}} = 0.3118\,C^{-0.1250}, \qquad B_{\text{opt}} = 0.2920\,C^{0.3271}$$

5. **StepFun "Step Law" empirical HP scaling** (Li et al. 2025, [arXiv:2503.04715](https://arxiv.org/abs/2503.04715)):
   $$B^*(D) = 0.58\,D^{0.571} \approx k_B D^{1/2}, \qquad \eta^*(N, D) = 1.79\,N^{-0.713}\,D^{0.307}$$
   - Use the two together. At a fixed batch, Zhou et al. (2026) find the LR falling as $D^{-0.35}$.
   - *Worked check:* 10× the tokens gives a batch 3.7× larger and an LR 2.0× higher; 10× the parameters gives an LR 5.2× lower.

6. **Muon orthogonalization** (Jordan 2024):
   $$B_t = \mu B_{t-1} + G_t = USV^\top, \qquad O_t = \mathrm{NewtonSchulz}_5(B_t) \approx UV^\top, \qquad \theta_t = \theta_{t-1} - \eta O_t$$
   - Standard 5-iteration odd polynomial: $p(s) = 3.4445s - 4.7750s^3 + 2.0315s^5$ applied to $B_t / \|B_t\|_F$.

7. **Data-constrained effective tokens** (Muennighoff et al. 2023):
   $$D' = U_D + U_D R_D^* \left(1 - e^{-R_D / R_D^*}\right), \qquad R_D^* \approx 15.4$$
   - $U_D$: unique tokens; $R_D = \text{epochs} - 1$; saturation ceiling $U_D(1 + R_D^*) \approx 16.4\,U_D$.
   - *Worked values:* 4 epochs ($R_D=3$) $\Rightarrow 3.73\,U_D$ (93% fresh, marginal 82%); 16 epochs ($R_D=15$) $\Rightarrow 10.59\,U_D$ (66% fresh, marginal 38%); 40 epochs ($R_D=39$) $\Rightarrow 15.18\,U_D$ (38% fresh, marginal 8%).

8. **Total lifecycle compute** (Sardana & Frankle 2023):
   $$C_{\text{total}} \approx \underbrace{6ND}_{\text{train}} + \underbrace{2ND_{\text{inf}}}_{\text{inference}}$$
   - *Worked check:* MiniCPM's 36M model matched a 170M model after ~4× the training compute, at ~5× cheaper inference. The extra training pays off after serving about $6 \cdot 3 / (2 \cdot 0.8) \approx 11$ tokens per training token of the larger model.
   - *Worked check:* Llama 3 8B ($N=8\text{B}, D=15\text{T}$) $\Rightarrow D/N = \mathbf{1{,}875}$ tokens/param (93.75× Chinchilla's 20:1).

---

## 5. Code & Implementation Patterns

*Lecture 11 is a slide deck with no official executable code. Both snippets below are **illustrative**, matching the WSD schedule (MiniCPM / DeepSeek) and Muon pseudocode on the slides.*

```python
import math
import torch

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

def newton_schulz_5(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Illustrative 5-step Newton-Schulz orthogonalization used in Muon for 2-D weights."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(5):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transposed else X
```

---

## 6. Common Pitfalls, Gotchas & Subtle Facts

- **Confusing LR transfer with batch-size invariance:** $\mu$P stabilizes the optimal *base LR* across width, not the critical batch size (which still grows as target loss falls).
- **Applying $\mu$P blindly with strong weight decay or RMSNorm gains:** Learnable RMSNorm gains break transfer, and decoupled weight decay (`0.1`) can shift the optimum of a small proxy model. Validate at one intermediate width before the final run.
- **Misreading Step Law's $+0.307$ exponent on $D$:** $\eta^*(N, D)$ is the LR to use together with the larger batch $B^*(D) \propto D^{0.571}$ under cosine decay. At a fixed batch, longer runs need a lower LR (Zhou et al. 2026).
- **Unfair optimizer comparisons:** Comparing a newly tuned optimizer against an under-tuned AdamW baseline or sharing one weight decay exaggerates gains; the fairly measured lead of Muon and SOAP shrinks from ~1.4× (130M) to ~1.1× (1.2B).
- **Over-interpreting a single frontier run:** Kimi K2's clean 1T MuonClip run shows that the method works at that size. It says nothing about speedup, because there was no matched AdamW run.
- **Trusting linear extrapolation indefinitely:** Marin/Delphi's Cautious AdamC + $\sqrt{B}$ LR recipe fit cleanly from $3\times 10^{18}$ to $3\times 10^{20}$ FLOPs and still diverged at $10^{23}$ FLOPs.
- **Assuming 20:1 is universal:** Published training-compute optima span 20:1 (Chinchilla), 39:1 (Llama 3), 96:1 (Hunyuan active params), and 96–192:1 (MiniCPM); inference-aware deployment ratios go far higher.

---

## 7. Cross-Lecture Connections & Assignments

- **Predecessor:** [Lecture 9: Scaling Laws — Basics](09-scaling-laws-basics.md) (power laws, Kaplan vs. Chinchilla, 3 fitting methods).
- **Unit synthesis:** [Unit 3: Scaling Laws](../units/03-scaling-laws.md).
- **FLOPs & optimizer memory:** [Lecture 2: PyTorch & Resource Accounting](02-pytorch-resource-accounting.md) ($C \approx 6ND$, memory footprint of AdamW vs. Muon).
- **Why over-training pays off:** [Lecture 10: Inference](10-inference.md) (memory-bound decoding, lifetime serving cost); see also [Lecture 18: Full-Stack Inference](18-guest-dan-fu-inference-2026.md).
- **Architecture & MoE knobs:** [Lecture 3: Architectures & Hyperparameters](03-architectures-hyperparameters.md), [Lecture 4: Attention Alternatives & MoE](04-attention-alternatives-moe.md).
- **Evaluation, data & post-training:** [Lecture 12: Evaluation](12-evaluation.md) (loss-to-downstream sigmoids); [Lecture 13: Data I](13-data-curation.md) and [Lecture 14: Data II](14-data-processing.md) (unique token budgets, repetition, filtering); [Lecture 15: SFT & RLHF](15-alignment-sft-rlhf.md) and [Lecture 16: RLVR](16-alignment-rlvr.md) (unresolved joint pretraining + post-training scaling).
- **Assignment:** [Assignment 3: Scaling](../assignments.md).
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).

---

## 8. Sources & References

- **Official slides:** [Spring 2026 Lecture 11 slides (PDF)](https://github.com/stanford-cs336/lectures/blob/main/lecture_11.pdf) · [Spring 2025 archive](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%2011%20-%20Scaling%20details.pdf)
- **Community notes:** [narain1 (Spring 2026)](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-11.md) · [Qihong Ruan (Spring 2025)](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec11.md)
- **Companion lesson and quiz:** [Lecture 11](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=11)
- **Key Papers & Posts:**
  - Hu et al. (2024) — *MiniCPM* ([arXiv:2404.06395](https://arxiv.org/abs/2404.06395))
  - DeepSeek-AI (2024) — *DeepSeek LLM* ([arXiv:2401.02954](https://arxiv.org/abs/2401.02954))
  - Li et al. (2025) — *Predictable Scale: Part I, Step Law* ([arXiv:2503.04715](https://arxiv.org/abs/2503.04715))
  - Zhou et al. (2026) — *How to Set the Learning Rate for Large-Scale Pre-training?* ([arXiv:2601.05049](https://arxiv.org/abs/2601.05049))
  - Wen et al. (2025) — *Fantastic Pretraining Optimizers and Where to Find Them* ([arXiv:2509.02046](https://arxiv.org/abs/2509.02046))
  - Jordan (2024) — *Muon: An optimizer for hidden layers in neural networks* ([blog post](https://kellerjordan.github.io/posts/muon/))
  - Kimi Team (2025) — *Kimi K2: Open Agentic Intelligence* ([arXiv:2507.20534](https://arxiv.org/abs/2507.20534))
  - Held (2026) — *Scaling Laws That Extrapolate 300× past the Fit* ([Marin / Delphi blog](https://openathena.ai/blog/delphi/))
  - Yang et al. (2022) — *Tensor Programs V: $\mu$Transfer* ([arXiv:2203.03466](https://arxiv.org/abs/2203.03466))
  - Yang, Simon & Bernstein (2023) — *A Spectral Condition for Feature Learning* ([arXiv:2310.17813](https://arxiv.org/abs/2310.17813))
  - Lingle (2024) — *An Empirical Study of $\mu$P Learning Rate Transfer* (first titled *A Large-Scale Exploration of $\mu$-Transfer*; [arXiv:2404.05728](https://arxiv.org/abs/2404.05728))
  - Dey et al. (2023) — *Cerebras-GPT* ([arXiv:2304.03208](https://arxiv.org/abs/2304.03208))
  - McCandlish et al. (2018) — *An Empirical Model of Large-Batch Training* ([arXiv:1812.06162](https://arxiv.org/abs/1812.06162))
  - Muennighoff et al. (2023) — *Scaling Data-Constrained Language Models* ([arXiv:2305.16264](https://arxiv.org/abs/2305.16264))
  - Sardana & Frankle (2023) — *Beyond Chinchilla-Optimal* ([arXiv:2401.00448](https://arxiv.org/abs/2401.00448))
  - Llama 3 Team (2024) — *The Llama 3 Herd of Models* ([arXiv:2407.21783](https://arxiv.org/abs/2407.21783))
  - Hunyuan-Large (2024) — ([arXiv:2411.02265](https://arxiv.org/abs/2411.02265))

---

## 9. What Changed from 2025

Spring 2026 expanded the slide deck from 55 to 58 pages, keeping the MiniCPM, DeepSeek, WSD, and $\mu$P core while adding a substantial middle block on modern recipes and optimizer scaling:
- **Recent model reports:** Added Qwen 2.5 / Qwen 3 HP scaling summaries and Kimi K2's MoE sparsity scaling law ($s = E/k = 48$, 8/384 active experts).
- **StepFun Step Law:** Added high-resolution empirical $(B, \eta)$ grid results ($B^*(D) = 0.58\,D^{0.571}$, $\eta^*(N, D) = 1.79\,N^{-0.713}D^{0.307}$), convex loss basin evidence, MoE/corpus transfer, and the InternLM (Zhou+ 2026) WSD caveat.
- **Optimizer scaling & Muon:** Added Wen et al.'s fair-tuning and scale-decay findings (~1.4× at 130M $\to$ ~1.1× at 1.2B), Marin/Delphi's $10^{23}$-FLOP divergence case study (Cautious AdamC $\to$ AdamH), the Muon algorithm (5 Newton–Schulz iterations on 2-D matrices), and Kimi K2's 1T MuonClip run.
- **Open gap:** Explicitly noted that no mature joint scaling law yet integrates pretraining, SFT, and RLVR.
