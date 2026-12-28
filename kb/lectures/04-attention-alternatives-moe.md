# Lecture 04: Attention Alternatives and Mixture of Experts

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture #** | 4 (`s2026-L04`) |
| **Title** | Attention Alternatives and Mixture of Experts |
| **Unit** | Unit 1: Basics |
| **Instructor** | Tatsunori Hashimoto |
| **Type** | Slides (60 slides) |
| **Editions** | Spring 2026 (3rd offering; expanded from Spring 2025 *Mixture of Experts*) |
| **Spring 2026 Video** | https://www.youtube.com/watch?v=cKSwj_qZ8Jg&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=4 (1:26:21) |
| **Spring 2025 Video** | https://www.youtube.com/watch?v=LPv1KfUXLCo |
| **Spring 2026 Playlist** | https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV |
| **Assignment** | None directly assigned (conceptual frontier architecture lecture) |

---

## 2. Core Thesis & Big Picture

Lecture 4 replaces full computation in both sublayers of a dense Transformer with budgeted, selective computation:

1. **Attention alternatives** address full self-attention's $O(n^2)$ arithmetic and $O(n)$ KV-cache growth as contexts stretch toward 1M–10M tokens—either by dropping softmax for an associative fixed-size recurrence (**linear attention**, **Mamba-2**, **Gated DeltaNet**, deployed in **hybrids** with periodic full attention) or by using a lightweight quadratic indexer to restrict exact attention to top-$k$ past tokens (**DeepSeek Sparse Attention, DSA**).
2. **Mixture of Experts (MoE)** replaces the dense FFN with $N$ parallel expert FFNs $E_1, \dots, E_N$ and a lightweight **router** activating only $k \ll N$ per token—**decoupling total parameter count (capacity, $\propto N$) from per-token FLOPs (compute, $\propto k$)**.

Why MoEs dominate open frontier models:
1. **Same FLOPs, more parameters → lower loss** (Fedus et al. 2021).
2. **Less compute to target quality** (Switch: up to ~7× pretraining speedup over T5-Base; OLMoE: ~3× fewer FLOPs / ~2× faster wall-clock vs. dense peers).
3. **Strong vs. dense peers at matched active parameters** (Mixtral 8×7B matches or beats Llama 2 70B using ~13B of 47B parameters per token; DeepSeek-V3 runs 37B of 671B).
4. **Natural multi-device sharding** via **expert parallelism**.

*Trade-offs:* Pure fixed-state recurrence loses exact long-context retrieval (motivating hybrids, though MiniMax M2 returned to full attention). MoEs cut per-token **FLOPs**, never **VRAM**—all $N$ experts stay resident in HBM—and add **all-to-all communication**, load-balancing heuristics, and router stability issues.

---

## 3. Key Concepts & Mechanics

### 3.1 Long-Context Bottleneck & Linear Attention
Context windows expanded from 512 (GPT-1) and 2K (GPT-3) to 1M+ (Gemini 1.5) and 10M (Llama 4 Scout). Per token, a standard FFN takes about $8 d_{\text{model}}^2$ multiply-adds (independent of $n$), while scoring and mixing over an $n\times n$ attention grid takes $2 n\, d_{\text{model}}$ (half that with causal masking). Attention overtakes the FFN once $n$ reaches $4$ to $8$ times $d_{\text{model}}$ (~16K–32K tokens at width 4,096), while decoding also carries an $O(n)$ KV cache.

- **Basic toolkit:** Local + global hybrid attention (e.g., Gemma 3 uses 5 local layers per global one) and kernel engineering (**FlashAttention** computes attention in on-chip SRAM blocks and avoids materializing the $n\times n$ matrix in HBM for large constant-factor speedups, though arithmetic stays $O(n^2)$).
- **Linear attention via associativity** (Shen et al. 2018; Katharopoulos et al. 2020 for kernel feature maps): write $\mathrm{Attn}(Q, K, V) = \rho(QK^\top)V$ with $Q, K \in \mathbb{R}^{n\times d_k}$, $V \in \mathbb{R}^{n\times d_v}$. Dropping row-wise softmax ($\rho = \mathrm{id}$) allows reordering $(QK^\top)V = Q(K^\top V)$, reducing multiply-adds from $n^2 d_k + n^2 d_v$ to $2 n d_k d_v$ (an $n/d$ speedup when $d_k = d_v = d$, e.g., $1{,}000\times$ at $n=128\text{K}, d=128$).
- **Parallel/recurrent duality:** Causally accumulating $S_t = S_{t-1} + k_t v_t^\top$ with readout $y_t = q_t^\top S_t$ gives a fixed $d_k \times d_v$ fast-weight memory. Training uses the causally masked or chunkwise parallel matrix form on GPUs; autoregressive decoding updates $S_t$ in $O(1)$ per token with constant state size. Adding a fixed scalar decay $\gamma S_{t-1}$ gives **RetNet**.
- **Critical qualification:** Dropping softmax is the lossy architectural change; once dropped, the causal parallel form and recurrent form are exact duals.
- **Example — MiniMax M1** (and MiniMax-Text-01): 7:1 hybrid (7 Lightning/linear layers per 1 full softmax layer) + MoE; generation FLOPs scale nearly linearly, using ~25% of DeepSeek-R1's FLOPs at 100K–128K generation length. MiniMax later returned to full attention in **MiniMax M2** after finding multi-hop reasoning deficits at large scale and less mature linear-attention software; [M3](https://www.minimax.io/blog/minimax-m3) (June 2026) moved to block-sparse attention.

### 3.2 Gated Recurrences, Hybrids & DeepSeek Sparse Attention (DSA)
Plain linear attention only adds to $S_t$, so old entries never decay or get overwritten.

- **Mamba-2 (gated linear attention; Dao & Gu 2024):** Adds an input-dependent retention gate $\gamma_t = f(x_t)$ and direct value pass-through $D$. Because $\gamma_t$ depends on $x_t$ rather than recursively on $S_{t-1}$, gates compute in parallel and preserve the parallel/recurrent duality.
  - **Nemotron 3 Nano** (30B-A3B): 52 layers total—23 Mamba-2, 23 MoE, and 6 full attention—reporting ~3.3× throughput vs. Qwen3-30B-A3B at 8K input / 16K output tokens, with larger gains at longer contexts.
- **Gated DeltaNet (Yang et al. 2024):** Adds a second input-dependent write/erase gate $\beta_t = g(x_t)$: $\beta_t = 0$ skips writing, and $(I - \beta_t k_t k_t^\top)$ selectively erases what was stored along $k_t$ before writing $v_t$ (an exact orthogonal projection when $\|k_t\|=1, \beta_t=1$; connected to fast-weight programming and test-time training).
  - **Qwen3-Next / Qwen 3.5:** 3:1 Gated DeltaNet / full-attention hybrid + MoE; Qwen3-Next-80B-A3B reaches >10× the decode throughput of dense Qwen3-32B beyond 32K tokens (combining ~3× from ~3B active MoE vs. 32B dense—comparable to full-attention Qwen3-30B-A3B—with another ~3×+ from hybrid attention at long context).
- **Why hybrids dominate (and their limits):** A fixed $d_k \times d_v$ state can keep at most $d_k$ keys mutually orthogonal; beyond that, earlier values degrade. Controlled ablations (Wang et al. 2025, up to 1.3B params, 4,096 context) show LM loss barely varies with hybrid ratio while RULER recall drops sharply for pure linear stacks and mostly catches up at 3:1–6:1. Even so, MiniMax M2 returned to full attention citing multi-hop reasoning gaps at scale and software maturity.
- **DeepSeek Sparse Attention (DSA; DeepSeek-V3.2, GLM-5):** Keeps the full KV cache and avoids state compression. A lightweight **lightning indexer** (few heads $H^I$, low dim $d^I$, ReLU, FP8) scores every query against every past key (still $O(n^2)$ asymptotically, with tiny constants), selects the top-$k$ entries (`2,048` in DeepSeek-V3.2), and runs exact softmax attention only on that bounded subset.
  - **Post-hoc adaptation & trade-offs:** Can be grafted onto a pretrained dense short-context checkpoint during long-context extension. On DeepSeek-V3.2, 128K decode cost drops from ~$2.20 to ~$0.30/M tokens (prefill ~$0.68 to ~$0.19/M). On GLM-4.7-Flash (RULER 128K), dense scores `79.21`; indexer-only warmup (frozen base) drops to `71.35`; joint DSA training (150B tokens) recovers `78.86`. By comparison, converting half the layers of a 9B GLM-5 ablation model to Gated DeltaNet dropped 128K RULER from `75.28` to `64.00`.

| Mechanism | Sequence Scaling | Decode State | Key Trade-off & Example |
|---|---|---|---|
| **Full softmax** | $O(n^2 d)$ | Growing KV cache $O(n)$ | Exact retrieval; quadratic cost |
| **Linear attention** | $O(n d^2)$ | Fixed $d_k \times d_v$ | Additive only; MiniMax M1 (7:1 hybrid) |
| **Mamba-2** | $O(n d^2)$ | Fixed $d_k \times d_v$ | Input-gated decay; Nemotron 3 Nano hybrid |
| **Gated DeltaNet** | $O(n d^2)$ | Fixed $d_k \times d_v$ | Write/erase gate; Qwen 3.5 (3:1 hybrid) |
| **DSA (sparse)** | Cheap $O(n^2)$ index + $O(n k d)$ | Full KV cache | Post-hoc adaptable; DeepSeek-V3.2, GLM-5 |

### 3.3 MoE Anatomy & Routing Variants
Almost all production MoEs replace the **FFN/MLP** sublayer (routing attention heads, as in ModuleFormer/JetMoE, is rare and harder to stabilize). Observed expert specialization varies: Mixtral's routing showed no obvious pattern by topic but some by syntax (code indentation always went to the same experts), whereas OLMoE found domain-specialized experts (e.g., arXiv) and notes Mixtral's weaker domain specialization may reflect sparse upcycling from a single dense model.

Three axes vary across MoE designs: **routing function**, **expert size/count**, and **training objective**.

| Routing Type | Mechanism | Load Balance | Failure Mode |
|---|---|---|---|
| **Token-choice top-k** *(dominant)* | Each token picks its top-$k$ experts | None by construction → needs aux loss or bias | Routing collapse; overflow token drops |
| **Expert-choice** | Each expert picks its top tokens | Exact by construction | Some tokens receive **0 experts**; breaks causality |
| **Global / linear assignment** | Solve a matching problem (e.g., Clark 2022) | Balanced | Expensive matching overhead |
| **Hashing** | Fixed deterministic hash route | Reasonably even baseline | Cannot learn routing |

**Where normalization sits in Top-$k$ gating:**
- **Softmax-then-TopK:** DeepSeek V1–V2, Grok, Qwen (weights sum to $<1$).
- **TopK-then-Softmax:** Mixtral, DBRX (equivalent to softmax over all $N$ followed by renormalizing the kept $k$ weights to sum to 1).
- **Sigmoid + TopK + normalized:** DeepSeek-V3.

### 3.4 Fine-Grained & Shared Experts
| Model | Model Width ($d$) | Routed ($N$) | Active ($k$) | Shared | Expert Width (Ratio to $d$) |
|---|---|---|---|---|---|
| **GShard** | — | 2048 | 2 | 0 | standard FFN |
| **Switch Transformer** (XXL, 395B; 1.6T Switch-C has 2048) | — | 64 | 1 | 0 | standard FFN |
| **Mixtral 8×7B** | 4,096 | 8 | 2 | 0 | 14,336 (`3.5×`) |
| **DBRX** | 6,144 | 16 | 4 | 0 | 10,752 (`1.75×`) |
| **DeepSeekMoE 16B (V1)** | 2,048 | 64 | 6 | 2 | 1,408 (`0.69×`, ~1/4 SwiGLU) |
| **Qwen 1.5 MoE** | 2,048 | 60 | 4 | 4 | 1,408 (`0.69×`) |
| **Qwen3-235B** | 4,096 | 128 | 8 | 0 | 1,536 (`0.38×`) |
| **DeepSeek-V3** | 7,168 | 256 | 8 | 1 | 2,048 (`0.29×`) |
| **Kimi K2** | 7,168 | 384 | 8 | 1 | 2,048 (`0.29×`) |
| **OLMoE** | 2,048 | 64 | 8 | 0 | 1,024 (`0.50×`) |
| **Llama 4 Maverick** | 5,120 | 128 | 1 | 1 | 8,192 (`1.6×`) |

- **Fine-grained experts:** Split each expert into smaller sub-experts and activate more of them at matched FLOPs → combinatorially more routing paths per FLOP (e.g., $\binom{8}{2} = 28$ vs. $\binom{32}{8} \approx 10.5\text{M}$). Consistently improves quality in both DeepSeekMoE and OLMoE.
- **Shared experts:** Always-on experts every token passes through (DeepSpeed-MoE, popularized by DeepSeek/Qwen) to capture common knowledge so routed experts specialize. *Note:* Evidence is mixed—DeepSeek measured gains, whereas OLMoE measured slightly worse performance when replacing 1 of 32 routed experts with a shared one (cutting combinations from $\binom{32}{4} = 35{,}960$ to $\binom{31}{3} = 4{,}495$).

### 3.5 Training Non-Differentiable Sparse Routing
Because discrete top-$k$ selection is non-differentiable and prone to rich-get-richer **expert collapse** (OLMoE's no-balancing ablation collapsed first-layer tokens onto 1–2 of 8 experts), three approaches exist:
1. **RL (REINFORCE):** Principled (Bengio 2013; Clark et al. 2020), yet high gradient variance and complexity keep it out of widespread use.
2. **Stochastic perturbations:** Gaussian noise (Shazeer et al. 2017) or uniform multiplicative jitter (Switch, later removed in ST-MoE after hurting XL-scale quality).
3. **Heuristic load-balancing objectives *(dominant)*:** Penalize uneven expert usage (Switch aux loss with $\alpha = 0.01$).

**DeepSeek-V3 "aux-loss-free" balancing:** Adds a per-expert bias $b_i$ to the routing *selection* score only (leaving gate weights untouched), updated online by $\gamma = 0.001$ (0 for the final 500B tokens) toward balanced load—paired with a tiny sequence-wise auxiliary safeguard ($\alpha = 0.0001$). In V3's 229B ablation, this raised GSM8K from `70.7` to `74.5` while nudging MMLU from `68.3` to `67.2`.

### 3.6 Systems, LatentMoE, Stability, Fine-Tuning & Upcycling
- **Expert parallelism (EP):** Place experts on different GPUs. Requires two **all-to-all** collectives per MoE layer (dispatch + combine)—bandwidth-bound and vulnerable to stragglers.
- **Block-sparse kernels:** **MegaBlocks** (Gale et al. 2022) recasts MoE as grouped block-sparse matmuls, eliminating capacity-factor padding waste and token drops.
- **LatentMoE (Nemotron 3 Super):** Down-projects activations from width `4,096` to `1,024` before all-to-all dispatch (1/4 traffic per routed copy), runs routed experts in that latent space, and up-projects after combine (keeping the shared expert at full hidden width). NVIDIA spends the saving on `512` routed / `22` active experts (vs. `128` / `6` in Nemotron 3 Nano).
- **Nondeterminism / batch-level token dropping:** Under hard capacity limits (GShard, Switch), overflow tokens pass through on the residual only. Because capacity is enforced per **batch**, other users' queries can cause your token to drop (speculated for GPT-4, never confirmed). Dropless kernels largely remove this source of stochasticity.
- **Stability:** Run the tiny **router in fp32** even under bf16 training (Fedus et al. 2021), and add a **router z-loss** (Zoph et al. 2022; OLMoE shows visibly spikier training without it).
- **Fine-tuning overfitting:** Sparse MoEs overfit small SFT datasets. Fixes: freeze routed experts / tune non-MoE layers (Zoph et al. 2022), or use large SFT sets (DeepSeek: ~1.4M examples).
- **Upcycling:** Initialize an MoE from a pretrained dense model by cloning its FFN into $N$ experts and continuing sparse training (Komatsuzaki et al. 2022 beat dense T5/ViT checkpoints at ~50% original pretraining compute; used in early MiniCPM-MoE and Qwen-MoE). Upcycling wins mainly under modest extra compute: when OLMoE upcycled OLMo-1B (2T tokens), a scratch MoE caught up after `500B` tokens (25% of dense tokens) and then passed it.

### 3.7 Case Study: DeepSeek-MoE V1 → V2 → V3 (+ MLA & MTP)
| Feature | DeepSeek-V1 | DeepSeek-V2 | DeepSeek-V3 |
|---|---|---|---|
| **Total / Active params** | 16B / 2.8B | 236B / 21B | 671B / 37B |
| **Routed / Active $k$ / Shared** | 64 / 6 / 2 | 160 / 6 / 2 | 256 / 8 / 1 |
| **Balancing** | Expert + device aux loss | Top-$M$ device routing + comm-balance loss | Aux-loss-free bias + seq-wise aux + top-4 node cap |
| **Gating** | Softmax | Softmax | Sigmoid, normalized over selected top-$k$ |
| **Companion innovations** | Fine-grained + shared | **MLA** (Multi-Head Latent Attention) | **MLA + MTP** (Multi-Token Prediction, 1 step ahead) |

- **MLA (orthogonal to MoE):** Compresses $K, V$ into a low-rank latent $c_t^{KV}$ for tiny KV caches ($W^{UK}$ merges into $W^Q$). Because position-dependent RoPE rotations prevent a static matrix merge, DeepSeek keeps a few *decoupled* non-latent dimensions for RoPE.
- **MTP (orthogonal to MoE):** Lightweight head predicting 1 extra token ahead for denser training signal and speculative decoding drafts.

---

## 4. Equations & Back-of-the-Envelope Rules

1. **Linear attention associativity & recurrent duality:**
   $$(QK^\top)V = Q(K^\top V), \qquad n^2(d_k + d_v) \longrightarrow 2 n d_k d_v \text{ multiply-adds } (4 n d_k d_v \text{ FLOPs})$$
   $$S_t = S_{t-1} + k_t v_t^\top, \qquad y_t = q_t^\top S_t$$
   Speedup factor for $d_k = d_v = d$: $n / d$ (at $n = 128\text{K}, d = 128$, $1{,}000\times$).

2. **Mamba-2 (input-gated linear attention):**
   $$S_t = \gamma_t S_{t-1} + k_t v_t^\top, \qquad y_t = q_t^\top S_t + v_t^\top D, \qquad \gamma_t = f(x_t)$$

3. **Gated DeltaNet (retention + selective erase/write):**
   $$S_t = \gamma_t(I - \beta_t k_t k_t^\top)S_{t-1} + \beta_t k_t v_t^\top, \qquad y_t = q_t^\top S_t, \qquad \gamma_t = f(x_t),\ \beta_t = g(x_t)$$

4. **DeepSeek Sparse Attention (DSA) lightning indexer & top-$k$ selection:**
   $$I_{t,s} = \sum_{j=1}^{H^I} w_{t,j}^I \cdot \mathrm{ReLU}\big(q_{t,j}^I \cdot k_s^I\big), \qquad u_t = \mathrm{Attn}\big(h_t,\ \{c_s \mid I_{t,s} \in \mathrm{TopK}_k(I_{t,:})\}\big)$$

5. **MoE layer forward:**
   $$y(x) = \sum_{i \in \mathrm{TopK}_k(h(x))} g_i(x)\, E_i(x), \qquad h(x) = W_r x$$

6. **Switch Transformer load-balancing auxiliary loss:**
   $$\mathcal{L}_{\text{bal}} = \alpha N \sum_{i=1}^{N} f_i P_i, \qquad f_i = \frac{1}{T}\sum_x \mathbf{1}\{\arg\max p(x) = i\}, \qquad P_i = \frac{1}{T}\sum_x p_i(x)$$
   - Gradient flows strictly through $P_i$:
     $$\frac{\partial \mathcal{L}_{\text{bal}}}{\partial p_i(x)} = \frac{\alpha N}{T} f_i$$
   - When $P \approx f$, the loss is $\approx \alpha N \sum_i f_i^2$: $\alpha$ at uniform load, $\alpha N$ at full collapse ($N\times$ larger).

7. **Per-expert capacity limit:**
   $$\text{capacity} = f_{\text{cap}} \cdot \frac{kT}{N}\ \text{tokens/expert}$$

8. **DeepSeek-V3 aux-loss-free bias update:**
   $$\mathcal{T}(x) = \mathrm{TopK}_k(s(x) + b), \qquad g_i \propto s_i(x), \qquad b_i \leftarrow b_i + \gamma\,\mathrm{sign}(\bar c - c_i)$$

9. **Router z-loss:**
   $$\mathcal{L}_z = \frac{1}{T} \sum_x \left(\log \sum_{j=1}^N e^{h_j(x)}\right)^2$$

10. **Decoupled capacity vs. compute worked example:**
    - **DeepSeek-V3:** `671B` total params (VRAM footprint) vs. `37B` active params (~`5.5%` active per token; ~`18×` more total than active).

---

## 5. Code & Implementation Patterns

Lecture 4 is a **slides-only** lecture with no official code. Illustrative sketches of the two core primitives:

```python
# 1. Gated DeltaNet recurrent step (single head; k_t, q_t: (d_k,), v_t: (d_v,), S: (d_k, d_v))
def gated_deltanet_step(S, q_t, k_t, v_t, gamma_t, beta_t):
    old_v = k_t @ S                              # value currently stored along k_t
    S = gamma_t * (S - beta_t * outer(k_t, old_v)) + beta_t * outer(k_t, v_t)
    y_t = q_t @ S
    return y_t, S

# 2. Token-choice top-k MoE forward (x: (T, D); N experts)
def moe_layer(x, W_r, experts, k):
    h = x.float() @ W_r.float()                  # (T, N) router logits in fp32
    p = softmax(h, dim=-1)
    gate, idx = p.topk(k, dim=-1)
    gate = gate / gate.sum(-1, keepdim=True)     # renormalize selected gates
    y = zeros_like(x)
    for j in range(k):
        y += gate[:, j, None].to(x.dtype) * apply_per_token_expert(experts, idx[:, j], x)
    return y
```

---

## 6. What Changed from 2025

In Spring 2025, Lecture 4 covered **Mixture of Experts** only. Spring 2026 retitled it **Attention Alternatives and Mixture of Experts**, adding a 13-slide first half covering linear attention associativity and parallel/recurrent duality (MiniMax M1 7:1), Mamba-2 (Nemotron 3 Nano), Gated DeltaNet (Qwen 3.5 / Qwen3-Next 3:1), hybrid recall ablations (Wang et al. 2025), and DeepSeek Sparse Attention (DeepSeek-V3.2, GLM-5), plus **LatentMoE** (Nemotron 3 Super activation down-projection before all-to-all dispatch) in the MoE systems section. The rest of the MoE deck remained substantively unchanged.

---

## 7. Common Pitfalls, Gotchas & Subtle Facts

1. **Linear attention is NOT mathematically equivalent to softmax attention:** Dropping softmax is the lossy step; once removed, the causal parallel form and recurrent $S_t$ form are exact duals.
2. **DSA is still asymptotically $O(n^2)$:** Its lightning indexer scores every query-key pair; speedups come from tiny constants (low dim, few heads, ReLU, FP8) plus bounding full attention to top-$k$ tokens (`2,048` in DeepSeek-V3.2).
3. **Pure fixed-state recurrence loses sharp retrieval:** Successful large models (MiniMax M1, Nemotron 3 Nano, Qwen 3.5) keep periodic full-attention layers, and MiniMax M2 returned to full attention citing multi-hop reasoning and software limits.
4. **MoE does NOT save VRAM:** A 671B MoE with 37B active still needs HBM to store all 671B parameters.
5. **Don't conflate MLA or MTP with MoE:** They ship alongside DeepSeek-V3, yet they are orthogonal attention/objective optimizations.
6. **"Aux-loss-free" in DeepSeek-V3 still keeps a tiny sequence-wise aux loss ($\alpha = 0.0001$)** alongside the online per-expert bias ($\gamma = 0.001$).
7. **Shared experts have mixed evidence:** Fine-grained experts consistently help across DeepSeek and OLMoE; shared experts helped DeepSeek while performing slightly worse in OLMoE's ablation (by reducing routing combinations).

---

## 8. Cross-Lecture Connections & Assignments

- **Prev:** [Lecture 03: Architectures & Hyperparameters](03-architectures-hyperparameters.md) covers the dense FFN that MoE replaces, plus GQA and sliding-window attention baselines that L04's attention alternatives extend.
- **Next:** [Unit 2: Systems](../units/02-systems.md) ([L05: GPUs & TPUs](05-gpus.md)–[L08: Parallelism at Scale](08-parallelism-at-scale.md), [L10: Inference](10-inference.md)) explains the hardware, kernels, and collectives underneath FlashAttention, grouped block-sparse matmuls, and all-to-all token routing.
- **Downstream Across Units:** [Lecture 07: Parallelism in Code](07-parallelism-in-code.md) & [Lecture 08: Parallelism at Scale](08-parallelism-at-scale.md) (expert parallelism & `all-to-all` collectives), [Lecture 10: Inference](10-inference.md) (MLA KV-cache compression, hybrid decode throughput, MoE VRAM economics), [Lecture 11: Scaling Laws (Details)](11-scaling-laws-details.md) (sparse vs. dense scaling), and [Lecture 18: Guest — Dan Fu](18-guest-dan-fu-inference-2026.md) (production serving of MoE & hybrid architectures).
- **Unit Synthesis:** [Unit 1: Basics](../units/01-basics.md).
- **Holistic Maps & References:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
- **Assignment:** No standalone assignment for L04 (see [Assignments](../assignments.md)); concepts inform frontier open-weight architectures.

---

## 9. Errata in the Official Materials

- **DeepSeek-V3 gating (slides 31 and 57):** Slide 31 lists DeepSeek-V3 under "softmaxes after the TopK" and slide 57 writes "Sigmoid+Softmax topK + topM". The [DeepSeek-V3 paper](https://arxiv.org/abs/2412.19437) uses a per-expert sigmoid affinity normalized over the selected top-$k$, with no softmax.
- **DeepSeek-V3 summary slide (slide 57):** Headed "V2 (671B – 37 active)" with "258" fine-grained experts. It is **V3**, with **256** routed experts (matching slide 35's table).
- **Routing overview (slide 29):** Lists "DeepSeek (7)" for top-$k$, contradicting the deck's own table (6 active routed experts for V1, 8 for V3).
- **Linear attention multiply count (slide 4):** Writes $n^2 d_k + n^2 d_v \to 2 n d_v d_k$, which consistently counts multiply-adds (MACs); multiply by 2 for FLOPs ($2n^2(d_k+d_v) \to 4 n d_k d_v$).

---

## 10. Sources & References

- **Spring 2026 lecture:** [slides (PDF)](https://github.com/stanford-cs336/lectures/blob/8b59b50730766695c2ffedd1a79c50cd09b9eb91/lecture_04.pdf)
- **Spring 2025 lecture:** [slides (PDF)](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%204%20-%20MoEs.pdf)
- **Community notes:** [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-04.md), [Qihong Ruan, Spring 2025](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec04.md)
- **Companion lesson and quiz:** [Lecture 4](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=4)
- **Key papers & reports cited:** Shen et al. 2018 (`arxiv:1812.01243`), Katharopoulos et al. 2020 (`arxiv:2006.16236`), Dao & Gu 2024 (Mamba-2, `arxiv:2405.21060`), Yang et al. 2024 (Gated DeltaNet, `arxiv:2412.06464`), Wang et al. 2025 (`arxiv:2507.06457`), DeepSeek-V3.2 / DSA (`arxiv:2512.02556`), GLM-5 (`arxiv:2602.15763`), MiniMax M2 blog (`minimax.io/news/why-did-m2-end-up-as-a-full-attention-model`), Shazeer et al. 2017 (`arxiv:1701.06538`), Lepikhin et al. 2020 (GShard, `arxiv:2006.16668`), Fedus et al. 2022 (Switch, `arxiv:2101.03961`), Zoph et al. 2022 (ST-MoE, `arxiv:2202.08906`), Zhou et al. 2022 (Expert Choice, `arxiv:2202.09368`), Gale et al. 2022 (MegaBlocks), Komatsuzaki et al. 2022 (Upcycling, `arxiv:2212.05055`), Dai et al. 2024 (DeepSeekMoE, `arxiv:2401.06066`), Muennighoff et al. 2024 (OLMoE, `arxiv:2409.02060`), DeepSeek-V2 (`arxiv:2405.04434`), DeepSeek-V3 (`arxiv:2412.19437`), Auxiliary-Loss-Free Balancing (`arxiv:2408.15664`).
