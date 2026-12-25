# Lecture 04: Mixture of Experts

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture #** | 4 (`s2025-L04`) |
| **Title** | Mixture of experts (Spring 2026: *Attention Alternatives and Mixture of Experts*) |
| **Unit** | Unit 1: Basics |
| **Instructor** | Tatsunori Hashimoto |
| **Date (Spring 2025)** | 2025-04-10 |
| **Type** | Slides |
| **Editions** | Spring 2025 (2nd offering), Spring 2026 (3rd offering) |
| **Spring 2025 Video** | https://www.youtube.com/watch?v=LPv1KfUXLCo |
| **Spring 2026 Video** | https://www.youtube.com/watch?v=cKSwj_qZ8Jg&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=4 (1:26:21) |
| **Spring 2025 Playlist** | https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_ |
| **Spring 2026 Playlist** | https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV |
| **Assignment** | None directly assigned (conceptual frontier architecture lecture) |

---

## 2. Core Thesis & Big Picture

A **Mixture of Experts (MoE)** replaces a Transformer's dense FFN with $N$ parallel expert FFNs $E_1, \dots, E_N$ and a lightweight **router** that activates only a small subset ($k \ll N$) per token. This **decouples total parameter count (capacity) from per-token FLOPs (compute)**.

Why MoEs dominate modern open frontier models:
1. **Same FLOPs, more parameters → lower loss** (Fedus et al. 2021).
2. **Faster training to target perplexity** (Switch: up to ~7× pretraining speedup over T5-Base; OLMoE: ~3× fewer FLOPs / ~2× faster wall-clock).
3. **Competitive vs. dense peers** at matched *active* parameters (e.g., Mixtral, DeepSeek-V2/V3, Grok, Llama 4 Maverick).
4. **Natural multi-device parallelism** (each expert fits on a device via **expert parallelism**).

*Trade-offs:* MoEs reduce per-token **FLOPs**, never **VRAM**—all $N$ experts must remain resident in HBM. They add routing complexity, **all-to-all communication**, heuristic load-balancing objectives, and training instability.

---

## 3. Key Concepts & Mechanics

### 3.1 Anatomy & Routing Variants
Almost all production MoEs replace the **FFN/MLP** sublayer (routing attention heads, as in ModuleFormer/JetMoE, is rare and harder to stabilize).

Three axes vary across MoE designs: **routing function**, **expert size/count**, and **training objective**.

| Routing Type | Mechanism | Load Balance | Failure Mode |
|---|---|---|---|
| **Token-choice top-k** *(dominant)* | Each token picks its top-$k$ experts | None by construction → needs aux loss or bias | Routing collapse; overflow token drops |
| **Expert-choice** | Each expert picks its top tokens | Exact by construction | Some tokens receive **0 experts**; breaks causality |
| **Global / linear assignment** | Solve a matching problem (e.g., Clark 2022) | Balanced | Expensive matching overhead |
| **Hashing** | Fixed deterministic hash route | Reasonably even baseline | Cannot learn routing |

**Where softmax sits in Top-$k$ gating:**
- **Softmax-then-TopK:** DeepSeek V1–V2, Grok, Qwen.
- **TopK-then-Softmax:** Mixtral, DBRX. Same result as softmax over all $N$ followed by renormalizing the selected $k$ weights.
- **Sigmoid + TopK + normalized:** DeepSeek-V3.

### 3.2 Fine-Grained & Shared Experts
| Model | Routed Experts ($N$) | Active ($k$) | Shared Experts | Fine-grained Ratio |
|---|---|---|---|---|
| **GShard** | 2048 | 2 | 0 | — |
| **Switch Transformer** (XXL, 395B; the 1.6T Switch-C has 2048 experts) | 64 | 1 | 0 | — |
| **ST-MoE** | 64 | 2 | 0 | — |
| **Mixtral** | 8 | 2 | 0 | — |
| **DBRX** | 16 | 4 | 0 | — |
| **Grok** | 8 | 2 | 0 | — |
| **DeepSeek-V1** | 64 | 6 | 2 | `1/4` |
| **Qwen 1.5 MoE** | 60 | 4 | 4 | `1/8` |
| **DeepSeek-V3** | 256 | 8 | 1 | `1/14` |
| **OLMoE** | 64 | 8 | 0 | `1/8` |
| **MiniMax** | 32 | 2 | 0 | `~1/4` |
| **Llama 4 (Maverick)** | 128 | 1 | 1 | `1/2` |

- **Fine-grained experts:** Split each expert into smaller sub-experts and activate more of them → combinatorially more routing paths per FLOP.
- **Shared experts:** Always-on experts every token passes through (originally DeepSpeed-MoE, popularized by DeepSeek/Qwen) to capture common knowledge so routed experts can specialize. *Note:* OLMoE ablations found gains from fine-grained experts but **none** from shared experts.

### 3.3 Training Non-Differentiable Sparse Routing
Because discrete top-$k$ selection is non-differentiable, three approaches exist:
1. **RL (REINFORCE):** Principled (Bengio 2013; Clark et al. 2020), but high gradient variance and complexity keep it out of widespread use.
2. **Stochastic perturbations:** Gaussian noise (Shazeer et al. 2017) or uniform multiplicative jitter (Switch, later removed in ST-MoE).
3. **Heuristic load-balancing losses *(dominant)*:** Penalize uneven expert usage so devices aren't idle or overloaded.

**DeepSeek-V3 "aux-loss-free" balancing:** Add a per-expert bias $b_i$ to the routing *selection* score only (not the final gate weight), updated online toward balanced load. *(Slides note: not 100% aux-loss-free—still pairs with a light sequence-wise auxiliary loss.)*

### 3.4 Systems, Stability, Fine-Tuning & Upcycling
- **Expert parallelism (EP):** Place different experts on different GPUs. Requires **all-to-all** collectives to dispatch tokens to experts and combine outputs back—bandwidth-bound and vulnerable to stragglers if one expert is overloaded.
- **Block-sparse kernels:** Libraries like **MegaBlocks** (used in many open MoEs) eliminate capacity-factor padding waste and token drops.
- **Nondeterminism / batch-level token dropping:** With a hard capacity limit, tokens overflowing an expert's capacity are dropped (pass through on residual only). Because capacity is computed per **batch**, other users' queries sharing a batch can change whether your token is dropped. The lecture mentions speculation that this explained GPT-4's run-to-run variability; it was never confirmed.
- **Stability:** Compute the tiny **router in fp32** even during bf16 training (Fedus et al. 2021), and optionally add a **router z-loss** (Zoph et al. 2022) to keep logits bounded.
- **Fine-tuning overfitting:** Sparse MoEs can overfit small SFT datasets. Fixes: freeze experts / fine-tune non-MoE MLPs (Zoph et al. 2022), or use much more SFT data (DeepSeek: ~1.4M examples).
- **Upcycling:** Initialize an MoE from a pretrained dense model by cloning its FFN into $N$ experts and continuing training (e.g., MiniCPM: top-2, 8 experts, ~4B active, +520B tokens; Qwen-MoE from Qwen-1.8B: top-4, 60 routed + 4 shared). Komatsuzaki et al. 2022 report upcycled T5/ViT models beating their dense starting checkpoints with ~50% of the original pretraining compute.

### 3.5 Case Study: DeepSeek-MoE V1 → V2 → V3 (+ MLA & MTP)
| Feature | DeepSeek-V1 | DeepSeek-V2 | DeepSeek-V3 |
|---|---|---|---|
| **Total / Active params** | 16B / 2.8B | 236B / 21B | 671B / 37B |
| **Routed / Active $k$ / Shared** | 64 / 6 / 2 | 160 / 6 / 2 | 256 / 8 / 1 |
| **Balancing** | Expert + device aux loss | Top-$M$ device routing + comm-balance loss | Aux-loss-free bias + seq-wise aux |
| **Gating** | Softmax | Softmax | Sigmoid, normalized over the selected top-$k$ |
| **Companion innovations** | Fine-grained + shared | **MLA** (Multi-Head Latent Attention) | **MLA + MTP** (Multi-Token Prediction, 1 step ahead) |

- **MLA (orthogonal to MoE):** Compresses $K, V$ into a low-rank latent vector $c_t^{KV}$ for tiny KV caches ($W^{UK}$ merges into $W^Q$). Because RoPE breaks that matrix merge, DeepSeek allocates a few *decoupled* non-latent dimensions for RoPE.
- **MTP (orthogonal to MoE):** Lightweight head predicting 1 additional token ahead for denser training signal / speculative decoding.

---

## 4. Equations & Back-of-the-Envelope Rules

1. **MoE layer forward:**
   $$y(x) = \sum_{i \in \mathrm{TopK}_k(h(x))} g_i(x)\, E_i(x), \qquad h(x) = W_r x$$

2. **Switch Transformer load-balancing auxiliary loss ([Lecture 4 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%204%20-%20MoEs.pdf)):**
   $$\mathcal{L}_{\text{bal}} = \alpha N \sum_{i=1}^{N} f_i P_i, \qquad f_i = \frac{1}{T}\sum_x \mathbf{1}\{\arg\max p(x) = i\}, \qquad P_i = \frac{1}{T}\sum_x p_i(x)$$
   - Gradient flows strictly through $P_i$ (since $f_i$ is an argmax indicator with zero gradient almost everywhere):
     $$\frac{\partial \mathcal{L}_{\text{bal}}}{\partial p_i(x)} = \frac{\alpha N}{T^2} \sum_{x'} \mathbf{1}\{\arg\max p(x') = i\} = \frac{\alpha N}{T} f_i$$
     Heavily used experts get pushed down hardest.
   - When $P \approx f$, the loss is approximately $\alpha N \sum_i f_i^2$: $\alpha$ at uniform load, $\alpha N$ at full collapse. Uniform is not the global minimum over all valid routing distributions; the gradient is what balances load.

3. **Per-expert capacity limit:**
   $$\text{capacity} = f_{\text{cap}} \cdot \frac{kT}{N}\ \text{tokens/expert}$$
   Overflow tokens are dropped and pass through on the residual connection only.

4. **DeepSeek-V3 aux-loss-free bias update:**
   $$\mathcal{T}(x) = \mathrm{TopK}_k(s(x) + b), \qquad g_i \propto s_i(x), \qquad b_i \leftarrow b_i + \gamma\,\mathrm{sign}(\bar c - c_i)$$

5. **Router z-loss:**
   $$\mathcal{L}_z = \frac{1}{T} \sum_x \left(\log \sum_{j=1}^N e^{h_j(x)}\right)^2$$

6. **Decoupled capacity vs. compute worked example:**
   - **DeepSeek-V3:** `671B` total params (VRAM footprint) vs. `37B` active params (~`5.5%` active per token; ~`18×` more total than active parameters).

---

## 5. Code & Implementation Patterns

Note: Lecture 4 is a **slides-only** lecture with no official code. The snippet below was written for these notes to illustrate top-$k$ routing and dispatch:

```python
def moe_layer(x, W_r, experts, k):
    # x: (T, D); N experts; token-choice top-k
    h = x @ W_r                                # (T, N) router logits (run in fp32!)
    p = softmax(h, dim=-1)
    gate, idx = p.topk(k, dim=-1)
    gate = gate / gate.sum(-1, keepdim=True)   # renormalize selected gates
    y = zeros_like(x)
    for j in range(k):
        y += gate[:, j, None] * apply_per_token_expert(experts, idx[:, j], x)
    return y
```

---

## 6. Spring 2025 → Spring 2026 Delta

In Spring 2025, Lecture 4 covered **Mixture of Experts** exclusively. In Spring 2026 ([narain1's notes](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-04.md)), it was retitled **Attention Alternatives and Mixture of Experts**, adding a first half on sub-quadratic long-context attention:
1. **Linear Attention via associativity:** Dropping softmax turns $(QK^\top)V$ ($O(n^2 d)$) into $Q(K^\top V)$ ($O(n d_k d_v)$; $4 n d_k d_v$ FLOPs), yielding a **parallel training / recurrent inference duality** ($S_t = S_{t-1} + k_t v_t^\top$, $y_t = q_t^\top S_t$).
2. **Mamba-2 (gated linear attention):** Adds an input-dependent retention gate $\gamma_t = f(x_t)$: $S_t = \gamma_t S_{t-1} + k_t v_t^\top$ (used in hybrids like Nemotron 3).
3. **Gated DeltaNet:** Adds a write/erase gate $\beta_t = g(x_t)$: $S_t = \gamma_t(I - \beta_t k_t k_t^\top)S_{t-1} + \beta_t k_t v_t^\top$ (Qwen 3.5 / Qwen Next ~3:1 hybrid with full attention).
4. **DeepSeek Sparse Attention (DSA):** Cheap low-dim quadratic indexer selects top-$k$ past tokens, then exact attention runs on that bounded subset (DeepSeek-V3.2, GLM-5).
5. **Hybrid dominance:** Pure fixed-state recurrence loses long-context retrieval accuracy; winning frontier models interleave linear/local layers with periodic full softmax attention (e.g., MiniMax M1 7:1 ratio).

The MoE half (routing, aux losses, EP/all-to-all, stability, DeepSeek-V1→V3) remained substantively unchanged.

---

## 7. Common Pitfalls, Gotchas & Subtle Facts

1. **MoE does NOT save VRAM:** A 671B MoE with 37B active still needs memory to store all 671B parameters.
2. **Don't conflate MLA or MTP with MoE:** They ship alongside DeepSeek-V3, but they are orthogonal attention/objective optimizations.
3. **Batch-level token dropping causes nondeterminism (when capacity is enforced):** Other users' tokens in the same batch can trigger overflow on an expert and drop your token.
4. **"Aux-loss-free" in DeepSeek-V3 isn't completely free of aux losses:** It still uses a light sequence-wise auxiliary loss alongside the online per-expert bias.
5. **OLMoE vs. DeepSeek on shared experts:** Evidence is mixed—fine-grained experts consistently help, while shared experts helped DeepSeek but showed no gain in OLMoE.

---

## 8. Cross-Lecture Connections & Assignments

- **Prev:** [Lecture 03: Architectures, Hyperparameters](03-architectures-hyperparameters.md) covers the dense FFN that MoE replaces, and the GQA/SWA baselines that S2026 L04's attention alternatives extend.
- **Next:** [Unit 2: Systems](../units/02-systems.md) ([L05: GPUs](05-gpus.md)–[L08: Parallelism (Implementation)](08-parallelism-implementation.md), [L10: Inference](10-inference.md)) explains how to execute all-to-all collectives and block-sparse matmuls efficiently.
- **Downstream Across Units:** [Lecture 07: Parallelism (Basics)](07-parallelism-basics.md) & [Lecture 08: Parallelism (Implementation)](08-parallelism-implementation.md) (expert parallelism & `all-to-all` token routing), [Lecture 10: Inference](10-inference.md) (MLA KV-cache compression & MoE VRAM/decode economics), [Lecture 11: Scaling Laws (Details)](11-scaling-laws-details.md) (sparse vs. dense capacity/compute scaling), and [Lecture 18: Guest — Dan Fu (S2026)](18-guest-dan-fu-inference-2026.md) (production serving of MoE & hybrid architectures).
- **Unit Synthesis:** [Unit 1: Basics](../units/01-basics.md).
- **Holistic Maps & References:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
- **Assignment:** No standalone assignment for L04 (see [Assignments](../assignments.md)); concepts directly inform frontier open-weight architectures.

---

## 9. Errata in the Official Materials

- S2025 slides, DeepSeek-V3 gating ("Sigmoid+Softmax topK + topM"): the [V3 paper](https://arxiv.org/abs/2412.19437) uses a per-expert sigmoid affinity normalized over the selected top-$k$, with no softmax.
- S2025 slides, DeepSeek summary: the 671B-parameter (37B active) model is headed "V2" and given 258 fine-grained experts. It is V3, with 256 routed experts, as the table earlier in the same deck shows.
- S2025 slides, routing overview: "DeepSeek (7)" for top-$k$ does not match the deck's own table (6 active routed experts for V1, 8 for V3), so it is probably a typo.

---

## 10. Sources & References

- **Spring 2025 lecture:** [slides (PDF)](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%204%20-%20MoEs.pdf)
- **Spring 2026 lecture:** [slides (PDF)](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_04.pdf)
- **Community notes:** [Qihong Ruan, Spring 2025](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec04.md), [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-04.md)
- **Companion lesson and quiz:** [Lecture 4](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=4)
- Key papers cited: Shazeer et al. 2017 (`arxiv:1701.06538`), Lepikhin et al. 2020 (GShard, `arxiv:2006.16668`), Fedus et al. 2022 (Switch, `arxiv:2101.03961`), Zoph et al. 2022 (ST-MoE, `arxiv:2202.08906`), Zhou et al. 2022 (Expert Choice, `arxiv:2202.09368`), Dai et al. 2024 (DeepSeekMoE, `arxiv:2401.06066`), DeepSeek-V3 (`arxiv:2412.19437`), Gale et al. 2022 (MegaBlocks), Komatsuzaki et al. 2022 (Upcycling, `arxiv:2212.05055`).
