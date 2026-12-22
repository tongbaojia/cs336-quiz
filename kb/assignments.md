# CS336 Assignments Guide (Spring 2025)

Reference for the **5 Spring 2025 assignments** (plus the optional Assignment 5 Part 2). Dates and links come from the [course site](https://cs336.stanford.edu/spring2025/); components and pitfalls draw on [Qihong Ruan's assignment guides](https://github.com/QihongRuan/stanford-cs336-notes/tree/main/assignments).

---

## Master Schedule & Official Links

| # | Assignment | Out | Due | Code Repo | Handout PDF | Leaderboard | Mapped Lectures |
|---:|---|---|---|---|---|---|---|
| **1** | Basics | Tues Apr 1 | Tues Apr 15 | [assignment1-basics](https://github.com/stanford-cs336/assignment1-basics/tree/spring2025) | [PDF](https://github.com/stanford-cs336/assignment1-basics/blob/spring2025/cs336_spring2025_assignment1_basics.pdf) | [leaderboard](https://github.com/stanford-cs336/assignment1-basics-leaderboard/tree/master) | L01, L02, L03 |
| **2** | Systems | Tues Apr 15 | Wed Apr 30 | [assignment2-systems](https://github.com/stanford-cs336/assignment2-systems/tree/spring2025) | [PDF](https://github.com/stanford-cs336/assignment2-systems/blob/spring2025/cs336_spring2025_assignment2_systems.pdf) | [leaderboard](https://github.com/stanford-cs336/assignment2-systems-leaderboard/tree/main) | L05, L06, L07, L08 |
| **3** | Scaling | Tues Apr 29 | Tues May 6 | [assignment3-scaling](https://github.com/stanford-cs336/assignment3-scaling/tree/spring2025) | [PDF](https://github.com/stanford-cs336/assignment3-scaling/blob/spring2025/cs336_spring2025_assignment3_scaling.pdf) | — | L09, L11 |
| **4** | Data | Tues May 6 | Fri May 23 | [assignment4-data](https://github.com/stanford-cs336/assignment4-data/tree/spring2025) | [PDF](https://github.com/stanford-cs336/assignment4-data/blob/spring2025/cs336_spring2025_assignment4_data.pdf) | [leaderboard](https://github.com/stanford-cs336/assignment4-data-leaderboard) | L13, L14 |
| **5** | Alignment & Reasoning RL | Fri May 23 | Fri June 6 | [assignment5-alignment](https://github.com/stanford-cs336/assignment5-alignment/tree/spring2025) | [PDF](https://github.com/stanford-cs336/assignment5-alignment/blob/spring2025/cs336_spring2025_assignment5_alignment.pdf) | — | L15, L16, L17 |
| **5 (Opt.)** | Optional Part 2: Safety & RLHF | — | — | [assignment5-alignment](https://github.com/stanford-cs336/assignment5-alignment/tree/spring2025) | [Supplement PDF](https://github.com/stanford-cs336/assignment5-alignment/blob/spring2025/cs336_spring2025_assignment5_supplement_safety_rlhf.pdf) | — | L15 |

*(Note: The course site schedule also links `spring2025-assignment1-basics-leaderboard` for A1.)*

---

## Assignment 1: Basics
- **Objective:** Build an end-to-end decoder-only LM training pipeline from scratch (no high-level wrappers).
- **Components built from scratch:**
  1. **GPT-2–style Byte-Pair Encoding (BPE) tokenizer** (`train`, `encode`, `decode` with pre-tokenization).
  2. **Decoder-only Transformer (`nn.Module`)**: multi-head self-attention with causal masking, **RoPE**, **SwiGLU** FFN, and **RMSNorm**.
  3. **AdamW optimizer** (`torch.optim.Optimizer` subclass): first/second moments, bias correction, decoupled weight decay.
  4. **Training harness**: data loading, cross-entropy loss, optimizer loop (e.g., on TinyStories).
- **Key algorithms & math:** Pair-frequency updates avoiding $O(\text{CorpusSize} \times \text{NumMerges})$ naive re-scanning; scaled dot-product attention $\mathrm{softmax}(QK^\top / \sqrt{d_k})$; fp32 memory accounting of **16 bytes/parameter** (4 B weights + 4 B grads + 8 B AdamW moments) before activations.
- **Top pitfalls:**
  - Causal mask off-by-one or adding `0` instead of `-inf` before softmax.
  - Silent tensor-shape bugs in `(batch, heads, seq_len, head_dim)` transposes.
  - Non-deterministic BPE tie-breaking (must pick earliest-learned merge / lowest rank, then leftmost).
  - Implementing L2 regularization instead of **decoupled** weight decay.
  - Skipping the **single-batch overfit test** before scaling up.
- **Mapped lectures:** L01 (Tokenization), L02 (PyTorch & resource accounting), L03 (Architectures).

---

## Assignment 2: Systems
- **Objective:** Profile bottlenecks, write hardware-aware GPU kernels, and scale training across multiple GPUs.
- **Components built from scratch:**
  1. **Transformer profiler/benchmark** using `torch.profiler` to expose attention/memory bottlenecks.
  2. **Custom FlashAttention-2 forward & backward pass in Triton** (tiled SRAM execution, online softmax, recomputation).
  3. **Multi-GPU training loop with PyTorch FSDP** (`torch.distributed.fsdp.FullyShardedDataParallel`).
- **Key algorithms & math:** Online softmax rescaling $l_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}} l_{\text{old}} + e^{s_i - m_{\text{new}}}$; saving only `O` and final logsumexp statistics `L` for backward recomputation (never materializing the $N \times N$ matrix $S$ in HBM).
- **Top pitfalls:**
  - Missing `torch.cuda.synchronize()` or warmup iterations when timing async GPU kernels.
  - Unmasked `tl.load`/`tl.store` failing when sequence length is not divisible by `BLOCK_SIZE`.
  - Forgetting to subtract the running max before `tl.exp()`.
  - Storing the full `S` matrix for backward instead of recomputing from `Q, K, V, O, L`.
  - **FSDP deadlocks** when ranks take divergent branches around collective calls (`all_reduce`, etc.).
- **Tip:** Use `TRITON_INTERPRET=1` with `print()` for pointer debugging, and compare every kernel step against `torch.nn.functional.scaled_dot_product_attention` with `torch.allclose`.
- **Mapped lectures:** L05 (GPUs), L06 (Kernels & Triton), L07–L08 (Parallelism). Also relevant to Spring 2026 [L18 Dan Fu](lectures/18-guest-dan-fu-inference-2026.md).

---

## Assignment 3: Scaling
- **Objective:** Conduct a small-scale replication of Chinchilla's **IsoFLOP** scaling-law methodology using a provided training API.
- **Components built from scratch:**
  1. **Experiment runner** sweeping `(N, D)` configurations via the training API.
  2. **IsoFLOP analyzer** fixing compute budget $C$ and finding $N_{\text{opt}}(C)$ across U-shaped curves.
  3. **Power-law fitter** estimating exponents $a, b$ in $N_{\text{opt}}(C) \propto C^a$ and $D_{\text{opt}}(C) \propto C^b$.
  4. **Predictor** extrapolating optimal $(N, D)$ for a large unseen compute budget.
- **Key algorithms & math:** Compute approximation $C \approx 6ND$; fitting parabolas to $(\log N, \text{loss})$ to locate smoothed IsoFLOP minima; log-log linear regression to extract exponents robustly.
- **Top pitfalls:**
  - **Taking intermediate checkpoints from one long run** instead of independent from-scratch runs with properly matched LR schedules (biases exponents).
  - Sampling `N` over too narrow a range (needs ~2 orders of magnitude to see both sides of the U-curve).
  - Forgetting the factor of `6` in $C \approx 6ND$.
  - Nonlinear `scipy.optimize.curve_fit` instability without good `p0` guesses (prefer log-space linear fits first).
  - Plotting on linear instead of log-log axes.
- **Mapped lectures:** L09 (Scaling Laws I), L11 (Scaling Laws II).

---

## Assignment 4: Data
- **Objective:** Build a multi-stage, streaming Common Crawl web-data curation pipeline producing clean pretraining text.
- **Components built from scratch:**
  1. **WARC/HTML Extractor** removing boilerplate (nav bars, ads, scripts).
  2. **Language & Quality Filter** (`fastText` language ID + C4-inspired heuristics).
  3. **Scalable Near-Duplicate Deduplicator** using **shingling**, **MinHash**, and **LSH banding**.
- **Key algorithms & math:** MinHash Jaccard property $P(h_{\min}(A) = h_{\min}(B)) = \frac{|A \cap B|}{|A \cup B|}$; LSH candidate-pair collision probability $1 - (1 - s^R)^B$ for $B$ bands and $R$ rows per band (signature length $k = BR$).
- **Top pitfalls:**
  - Falling back to $O(N^2)$ pairwise comparison instead of hash-bucket candidate lookup.
  - Holding full document text or shingle sets in RAM instead of compact signatures / Bloom filters (for exact dedup).
  - Over-aggressive heuristics (e.g., dropping pages with `{` removes code).
  - Writing regex HTML parsers instead of using robust libraries like `trafilatura`.
  - Mis-tuning LSH `(B, R)` and missing duplicates or generating excessive false candidates.
- **Mapped lectures:** L13 (Data I), L14 (Data II).

---

## Assignment 5: Alignment & Reasoning RL (+ Optional Part 2: Safety & RLHF)

> **What this section covers:** The main Assignment 5 is **Alignment and Reasoning RL**; **Safety & RLHF** (SFT + DPO) is the optional Part 2. [Qihong Ruan's guide](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/assignments/a5.md) covers SFT + DPO only, so the details below are for that part. For the main assignment, read the handout.

- **Official Main Assignment 5 (Alignment & Reasoning RL):**
  - Repo: [assignment5-alignment](https://github.com/stanford-cs336/assignment5-alignment/tree/spring2025)
  - Handout PDF: [`cs336_spring2025_assignment5_alignment.pdf`](https://github.com/stanford-cs336/assignment5-alignment/blob/spring2025/cs336_spring2025_assignment5_alignment.pdf)
  - Mapped lectures: L15 (Alignment — SFT/RLHF), L16 (Alignment — RL), L17 (Alignment — RL).
- **Optional Part 2 (SFT + DPO, from the guide above):**
  - Supplement PDF: [`cs336_spring2025_assignment5_supplement_safety_rlhf.pdf`](https://github.com/stanford-cs336/assignment5-alignment/blob/spring2025/cs336_spring2025_assignment5_supplement_safety_rlhf.pdf)
  - **Components:**
    1. **SFT model** fine-tuned on math problem–solution pairs (also serves as frozen reference policy $\pi_{\text{ref}}$).
    2. **DPO model** trained on preference pairs $(x, y_w, y_l)$.
  - **Key equation:**
    $$\mathcal{L}_{\text{DPO}} = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right) \right]$$
  - **Top pitfalls:**
    - Forgetting to freeze $\pi_{\text{ref}}$ (`.eval()`, excluded from optimizer).
    - Computing $\log P(y|x)$ over **prompt + padding tokens** instead of completion tokens $y$ only.
    - Mis-setting or omitting temperature $\beta$.
    - Skipping the initial-loss sanity check: when $\pi_\theta = \pi_{\text{ref}}$, initial DPO loss must be $-\log \sigma(0) \approx 0.693$.
    - Monitoring only DPO loss instead of separate winner/loser log-prob margins and downstream math accuracy.

---

## Sources & References
- [Spring 2025 course site](https://cs336.stanford.edu/spring2025/)
- [Qihong Ruan's assignment guides](https://github.com/QihongRuan/stanford-cs336-notes/tree/main/assignments)
