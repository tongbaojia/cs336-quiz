# CS336 Assignments Guide

> **Edition.** The detailed guide below still describes the **Spring 2025** handouts. The Spring 2026 versions changed enough to matter, so read this section first and work from the 2026 handouts if you are doing the assignments now.

## What changed in Spring 2026

| # | Assignment | 2026 handout | What is different |
|---:|---|---|---|
| **1** | Basics | [code](https://github.com/stanford-cs336/assignment1-basics/tree/main) · [PDF](https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf) | Same project. Time budgets are now given for one B200 instead of an H100, and the leaderboard limit is 45 minutes on one B200, using only the provided OpenWebText data. |
| **2** | Systems | [code](https://github.com/stanford-cs336/assignment2-systems/tree/main) · [PDF](https://github.com/stanford-cs336/assignment2-systems/blob/main/cs336_assignment2_systems.pdf) | Adds activation checkpointing and a full FSDP implementation. Bucketing gradients for DDP is no longer required. |
| **3** | Scaling | [code](https://github.com/stanford-cs336/assignment3-scaling/tree/main) · [PDF](https://github.com/stanford-cs336/assignment3-scaling/blob/main/cs336_assignment3_scaling.pdf) | The API runs real training jobs. You get 12 B200-hours of experiments to choose a model for a 48 B200-hour run. |
| **4** | Data | [code](https://github.com/stanford-cs336/assignment4-data/tree/main) · [PDF](https://github.com/stanford-cs336/assignment4-data/blob/main/cs336_assignment4_data.pdf) | You filter WET files that were already reduced to English, then train on the result with 8 B200s for 16,384 steps. |
| **5** | Alignment & Reasoning RL | [code](https://github.com/stanford-cs336/assignment5-alignment/tree/main) · [PDF](https://github.com/stanford-cs336/assignment5-alignment/blob/main/cs336_spring2026_assignment5_alignment.pdf) | The required part is prompting and then GRPO for OLMo-2-1B on GSM8K. SFT and DPO are both in the [optional supplement](https://github.com/stanford-cs336/assignment5-alignment/blob/main/cs336_spring2026_assignment5_supplement_safety_rlhf.pdf). |

---

# Spring 2025 guide

Schedule dates and links come from the [Spring 2025 course site](https://cs336.stanford.edu/spring2025/). Deliverables and pitfalls draw on the lectures and [Qihong Ruan's assignment guides](https://github.com/QihongRuan/stanford-cs336-notes/tree/main/assignments).

---

## Master Schedule & Official Links

| # | Assignment | Out | Due | Code Repo | Handout PDF | Leaderboard | Mapped Lectures |
|---:|---|---|---|---|---|---|---|
| **1** | [Basics](#assignment-1-basics) | Tues Apr 1 | Tues Apr 15 | [assignment1-basics](https://github.com/stanford-cs336/assignment1-basics/tree/spring2025) | [PDF](https://github.com/stanford-cs336/assignment1-basics/blob/spring2025/cs336_spring2025_assignment1_basics.pdf) | [leaderboard](https://github.com/stanford-cs336/assignment1-basics-leaderboard/tree/master) | [L01](lectures/01-overview-tokenization.md), [L02](lectures/02-pytorch-resource-accounting.md), [L03](lectures/03-architectures-hyperparameters.md) |
| **2** | [Systems](#assignment-2-systems) | Tues Apr 15 | Wed Apr 30 | [assignment2-systems](https://github.com/stanford-cs336/assignment2-systems/tree/spring2025) | [PDF](https://github.com/stanford-cs336/assignment2-systems/blob/spring2025/cs336_spring2025_assignment2_systems.pdf) | [leaderboard](https://github.com/stanford-cs336/assignment2-systems-leaderboard/tree/main) | [L05](lectures/05-gpus.md), [L06](lectures/06-kernels-triton.md), [L07](lectures/07-parallelism-in-code.md), [L08](lectures/08-parallelism-at-scale.md) |
| **3** | [Scaling](#assignment-3-scaling) | Tues Apr 29 | Tues May 6 | [assignment3-scaling](https://github.com/stanford-cs336/assignment3-scaling/tree/spring2025) | [PDF](https://github.com/stanford-cs336/assignment3-scaling/blob/spring2025/cs336_spring2025_assignment3_scaling.pdf) | — | [L02](lectures/02-pytorch-resource-accounting.md), [L09](lectures/09-scaling-laws-basics.md), [L11](lectures/11-scaling-laws-details.md) |
| **4** | [Data](#assignment-4-data) | Tues May 6 | Fri May 23 | [assignment4-data](https://github.com/stanford-cs336/assignment4-data/tree/spring2025) | [PDF](https://github.com/stanford-cs336/assignment4-data/blob/spring2025/cs336_spring2025_assignment4_data.pdf) | [leaderboard](https://github.com/stanford-cs336/assignment4-data-leaderboard) | [L12](lectures/12-evaluation.md), [L13](lectures/13-data-curation.md), [L14](lectures/14-data-processing.md) |
| **5** | [Alignment & Reasoning RL](#assignment-5-alignment-reasoning-rl) | Fri May 23 | Fri June 6 | [assignment5-alignment](https://github.com/stanford-cs336/assignment5-alignment/tree/spring2025) | [PDF](https://github.com/stanford-cs336/assignment5-alignment/blob/spring2025/cs336_spring2025_assignment5_alignment.pdf) | — | [L15](lectures/15-alignment-sft-rlhf.md), [L16](lectures/16-alignment-rlvr.md), [Extra](lectures/20-policy-gradients-2025.md) |
| **5 (Opt.)** | [Optional Part 2: Safety & RLHF](#optional-part-2-safety-rlhf) | — | — | [assignment5-alignment](https://github.com/stanford-cs336/assignment5-alignment/tree/spring2025) | [Supplement PDF](https://github.com/stanford-cs336/assignment5-alignment/blob/spring2025/cs336_spring2025_assignment5_supplement_safety_rlhf.pdf) | — | [L15](lectures/15-alignment-sft-rlhf.md) |

*(The Spring 2025 course schedule also links `spring2025-assignment1-basics-leaderboard` for A1. In Spring 2026, compute migrated from Together AI to Modal and the A1 leaderboard constraint tightened from **90 min on 1× H100** to **45 min on 1× B200**; see [editions-2025-vs-2026.md](editions-2025-vs-2026.md).)*

---

## Assignment 1: Basics

- **Objective:** Build an end-to-end decoder-only LM training stack from scratch without high-level model or optimizer wrappers, and perform explicit FLOP and memory resource accounting.
- **Core deliverables:**
  1. **GPT-2–style Byte-Pair Encoding (BPE) tokenizer** (`train`, `encode`, `decode` with regex pre-tokenization so merges never cross word/punctuation/space chunk boundaries).
  2. **Pre-norm decoder-only Transformer (`nn.Module`)** without linear biases: causal multi-head self-attention with **RoPE**, **SwiGLU** FFN ($d_{ff} \approx \frac{8}{3} d_{\text{model}}$), and **RMSNorm**.
  3. **Training primitives:** numerically stable cross-entropy loss, **AdamW** (`torch.optim.Optimizer` subclass with first/second moments, bias correction, and decoupled weight decay), cosine LR schedule with warmup, gradient clipping, and checkpointing.
  4. **Training harness & accounting:** train on **TinyStories** and **OpenWebText**; leaderboard minimizes OpenWebText validation perplexity in **90 min on 1× H100** (Spring 2025; **45 min on 1× B200** in Spring 2026).
- **Key algorithms & math:**
  - Incremental pair-frequency updates avoiding $O(\text{CorpusSize} \times \text{NumMerges})$ naive re-scanning.
  - Scaled dot-product attention $\mathrm{softmax}(QK^\top / \sqrt{d_k})V$ and SwiGLU $\big(\mathrm{SiLU}(xW_1) \odot xV\big)W_2$.
  - Training compute $C \approx 6ND$ (non-embedding matmuls: $2ND$ fwd + $4ND$ bwd) and static AdamW memory of **16 B/param** in FP32 (4 B weights + 4 B grads + 8 B moments; same 16 B/param under mixed precision with an FP32 master copy in S2025 L02, before activations).
- **Top pitfalls:**
  - Causal mask off-by-one or masking with `0` instead of $-\infty$ prior to softmax.
  - Silent dimension/transpose bugs across `(batch, heads, seq_len, head_dim)` views.
  - **BPE tie-breaking mismatch:** *training* breaks frequency ties lexicographically by byte pair (unlike the lecture's toy `max(counts, key=counts.get)` insertion-order break), while *encoding* applies the earliest-learned (lowest-rank) merge left-to-right without overlap.
  - Adding L2 regularization to the gradient instead of applying **decoupled** weight decay directly to weights.
  - Scaling up before passing a **single-batch overfit test** (loss $\to 0$).
- **Mapped lectures:** [L01 (Overview & Tokenization)](lectures/01-overview-tokenization.md), [L02 (PyTorch & Resource Accounting)](lectures/02-pytorch-resource-accounting.md), [L03 (Architectures & Hyperparameters)](lectures/03-architectures-hyperparameters.md).

---

## Assignment 2: Systems

- **Objective:** Profile GPU bottlenecks, write hardware-aware fused kernels in Triton, and build multi-GPU distributed training primitives.
- **Core deliverables:**
  1. **Benchmarking & profiling harness:** measure forward/backward latency with warmup and synchronization, and profile Transformer blocks with `torch.profiler` and Nsight (`nvtx`) to isolate memory-bound vs. compute-bound ops.
  2. **FlashAttention-2 forward & backward in Triton:** tiled SRAM execution, online softmax, and backward recomputation ($O(N)$ HBM memory, $\Theta(N^2 d^2 / M)$ HBM IO) without materializing the $N \times N$ score matrix $S$ in HBM.
  3. **Multi-GPU distributed training (`torch.distributed`):** benchmark NCCL collectives (`all_reduce`, `reduce_scatter`), then build **naive DDP**, **overlapped / bucketed DDP**, and **ZeRO-1 optimizer state sharding** from scratch. *(Note: Qihong Ruan's community guide summarizes distributed sharding via PyTorch's `FullyShardedDataParallel` / FSDP; the official S2025 assignment builds DDP, gradient bucketing, and optimizer sharding directly over `torch.distributed`.)*
- **Key algorithms & math:**
  - Online softmax tile update: given tile row-max $\tilde{m}$ and new running max $m_{\text{new}} = \max(m_{\text{old}}, \tilde{m})$, rescale both the denominator $l_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}} l_{\text{old}} + \sum_j e^{s_{ij} - m_{\text{new}}}$ and running output tile $O$ by $e^{m_{\text{old}} - m_{\text{new}}}$ before accumulating $\tilde{P}V$.
  - Backward pass saves only output $O$ and per-row logsumexp $L = m + \log l$ (length $N$), recomputing $S, P$ on the fly inside tiled loops.
  - Ring all-reduce volume $\approx 2\frac{p-1}{p}P$ bytes; ZeRO-1 cuts per-rank static state from $4 + K$ to $4 + K/D$ bytes/param at the same $2\times$ parameter communication volume as DDP.
- **Top pitfalls:**
  - Timing asynchronous GPU launches without warmup iterations and `torch.cuda.synchronize()` (or CUDA Events).
  - Unmasked `tl.load`/`tl.store` causing out-of-bounds reads or garbage when sequence length is not divisible by `BLOCK_SIZE`.
  - Exponentiating raw scores without subtracting the current running max before `tl.exp()`.
  - Saving the full $N \times N$ matrix $S$ instead of recomputing from $Q, K, V, O, L$.
  - **Collective deadlocks** when ranks take divergent branches around `all_reduce` / `barrier` calls.
- **Debugging tip:** Debug Triton pointer math with `TRITON_INTERPRET=1` and `print()`, and verify every forward/backward kernel stage against `torch.nn.functional.scaled_dot_product_attention` using `torch.allclose`.
- **Mapped lectures:** [L05 (GPUs & TPUs)](lectures/05-gpus.md), [L06 (Kernels & Triton)](lectures/06-kernels-triton.md), [L07 (Parallelism in Code)](lectures/07-parallelism-in-code.md), [L08 (Parallelism at Scale)](lectures/08-parallelism-at-scale.md). Connects conceptually to [L10 (Inference)](lectures/10-inference.md) and Spring 2026 [L18 (Dan Fu — Full-Stack Inference)](lectures/18-guest-dan-fu-inference-2026.md).

---

## Assignment 3: Scaling

- **Objective:** Replicate Chinchilla's **IsoFLOP** scaling-law methodology (Method 2) under a fixed compute budget via a provided training API, and extrapolate optimal $(N^*, D^*)$ and predicted validation loss to a large unseen budget.
- **Core deliverables:**
  1. **Budgeted experiment runner:** submit `(N, D)` configurations to the training API (`hyperparameters -> loss`) without exceeding the allocated FLOPs budget.
  2. **IsoFLOP analyzer:** for multiple fixed budgets $C_1, C_2, \dots$, sample `(N, D)` pairs along $C \approx 6ND$ and locate $N_{\text{opt}}(C)$ at the minimum of each U-shaped loss curve.
  3. **Power-law fitter:** regress $\log N_{\text{opt}}(C)$ and $\log D_{\text{opt}}(C)$ against $\log C$ to estimate exponents $a, b$ in $N_{\text{opt}}(C) \propto C^a$ and $D_{\text{opt}}(C) \propto C^b$.
  4. **Extrapolator:** submit predicted optimal hyperparameters and expected loss at the target large-scale FLOPs budget.
- **Key algorithms & math:**
  - Compute constraint $C \approx 6ND$ (so $a + b \approx 1$ when $N_{\text{opt}}D_{\text{opt}} \propto C$).
  - Fit a quadratic (parabola) to $(\log N, \text{loss})$ per IsoFLOP slice to smooth noise when extracting $N_{\text{opt}}(C)$, then run log-log linear regression rather than fragile raw nonlinear fits.
- **Top pitfalls:**
  - **Using intermediate checkpoints from one long cosine run** instead of independent from-scratch runs with matched LR schedules (under-decayed LR biases intermediate losses upward; see [L09](lectures/09-scaling-laws-basics.md) and WSD branching in [L11](lectures/11-scaling-laws-details.md)).
  - Sampling $N$ too narrowly (span ~2 orders of magnitude per budget to bracket both arms of the U-curve).
  - Dropping the factor of `6` in $C \approx 6ND$ or mis-checking $6ND \approx C$.
  - Nonlinear `scipy.optimize.curve_fit` divergence without sound `p0` initialization (e.g., $L_\infty$ must sit below all observed losses; prefer log-space linear fits for exponents).
  - Inspecting power laws on linear axes instead of **log-log** plots.
- **Mapped lectures:** [L02 (PyTorch & Resource Accounting)](lectures/02-pytorch-resource-accounting.md), [L09 (Scaling Laws I)](lectures/09-scaling-laws-basics.md), [L11 (Scaling Laws II)](lectures/11-scaling-laws-details.md). Also connects to 3D $(N, D, T)$ scaling in [L18 (Dan Fu)](lectures/18-guest-dan-fu-inference-2026.md).

---

## Assignment 4: Data

- **Objective:** Build a streaming, multi-stage Common Crawl curation pipeline converting raw WARC captures into clean, filtered, deduplicated pretraining text.
- **Core deliverables:**
  1. **WARC/HTML extractor:** parse raw WARC payloads and strip boilerplate (navigation, ads, scripts) using a dedicated extractor (e.g., `resiliparse` / `trafilatura`).
  2. **Language, safety & quality filters:** `fastText` language ID (`lid.176`), PII masking and harmful-content/NSFW filtering, C4/Gopher-style heuristics, and trained quality classifiers distinguishing high-quality references from raw Common Crawl.
  3. **Scalable deduplication:** exact deduplication (hash / Bloom filter) plus near-duplicate deduplication via $n$-gram **shingling**, **MinHash**, and **LSH banding**.
  4. **Leaderboard:** minimize validation perplexity under a fixed training token budget.
- **Key algorithms & math:**
  - MinHash Jaccard identity: $P\big(h_{\min}(A) = h_{\min}(B)\big) = \dfrac{|A \cap B|}{|A \cup B|}$.
  - LSH banding over $n = b \cdot r$ MinHashes ($b$ bands of $r$ rows): candidate collision probability and approximate S-curve threshold:
    $$P_{\text{collide}}(s) = 1 - (1 - s^r)^b, \qquad s^\star \approx \left(\frac{1}{b}\right)^{1/r}$$
- **Top pitfalls:**
  - Accidentally falling back to $O(N^2)$ pairwise comparisons instead of querying LSH hash buckets.
  - Holding full document text or shingle sets in RAM instead of streaming compact signatures (or Bloom filters for exact dedup).
  - Over-aggressive heuristic rules (e.g., stripping pages with `{` wipes out source code).
  - Hand-rolling regex HTML parsers instead of using battle-tested extraction libraries.
  - Mis-tuning $(b, r)$ so $s^\star$ either misses near-duplicates or floods candidate buckets with false positives.
- **Mapped lectures:** [L12 (Evaluation)](lectures/12-evaluation.md), [L13 (Data I — Curation)](lectures/13-data-curation.md), [L14 (Data II — Processing)](lectures/14-data-processing.md).

---

## Assignment 5: Alignment & Reasoning RL

The main Spring 2025 Assignment 5 covers **Alignment and Reasoning RL** (SFT + verifiable-reward RL / GRPO); **Safety & RLHF (SFT + DPO)** is the optional Part 2 supplement.

### Main Assignment: Reasoning SFT & GRPO
- **Repo & handout:** [assignment5-alignment](https://github.com/stanford-cs336/assignment5-alignment/tree/spring2025) · [`cs336_spring2025_assignment5_alignment.pdf`](https://github.com/stanford-cs336/assignment5-alignment/blob/spring2025/cs336_spring2025_assignment5_alignment.pdf)
- **Core deliverables:**
  1. **Zero-shot evaluation & SFT** on mathematical reasoning traces, with completion-only cross-entropy masking.
  2. **Expert Iteration / GRPO (Group Relative Policy Optimization):** sample $G$ on-policy rollouts per prompt (accelerated via an inference engine such as vLLM), score with a deterministic math verifier, compute group-centered/normalized advantages, and optimize the clipped policy-gradient surrogate with optional KL regularization.
- **Key algorithms & math:**
  - Clipped importance ratio $\rho_{i,t}(\theta) = \pi_\theta(y_{i,t} \mid x, y_{i,<t}) / \pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})$ with detached denominator (`torch.no_grad()`).
  - Group advantage $\hat{A}_i = (R_i - \bar{R}) / (s_R + \varepsilon)$ (or Dr. GRPO's unbiased unnormalized $R_i - \bar{R}$, which equals $\frac{G-1}{G}\hat{A}_i^{\mathrm{RLOO}}$) and Schulman's $k_3$ KL estimator $(r - 1) - \log r$ with $r = \pi_{\text{ref}} / \pi_\theta$.
- **Top pitfalls:**
  - Forgetting `torch.no_grad()` on `old_log_probs` or `ref_log_probs` (ratio gradients cancel to `0` at $\pi_\theta = \pi_{\theta_{\text{old}}}$).
  - Failing to mask prompt and padding tokens when summing completion log-probabilities.
  - Mistaking GRPO's $1/|y_i|$ length-bias inflation of incorrect responses for genuine reasoning depth.
- **Mapped lectures:** [L15 (SFT & RLHF)](lectures/15-alignment-sft-rlhf.md), [L16 (RLVR)](lectures/16-alignment-rlvr.md), [Extra (Policy Gradients)](lectures/20-policy-gradients-2025.md); rollout throughput connects to [L10 (Inference)](lectures/10-inference.md) and verifier design to [L12 (Evaluation)](lectures/12-evaluation.md).

### Optional Part 2: Safety & RLHF
- **Supplement PDF:** [`cs336_spring2025_assignment5_supplement_safety_rlhf.pdf`](https://github.com/stanford-cs336/assignment5-alignment/blob/spring2025/cs336_spring2025_assignment5_supplement_safety_rlhf.pdf) *(covered in [Qihong Ruan's A5 guide](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/assignments/a5.md))*
- **Core deliverables:**
  1. **SFT model** fine-tuned on instruction/demonstration data (also serves as the frozen reference policy $\pi_{\text{ref}}$).
  2. **DPO model** trained on pairwise preference data $(x, y_w, y_l)$.
- **Key equation:**
  $$\mathcal{L}_{\mathrm{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}\right) \right]$$
- **Top pitfalls:**
  - Leaving $\pi_{\mathrm{ref}}$ unfrozen (must set `.eval()`, wrap in `torch.no_grad()`, and exclude from the optimizer).
  - Including prompt or padding tokens in $\log P(y \mid x)$ instead of summing strictly over completion tokens $y$.
  - Mis-scaling or omitting temperature $\beta$.
  - Skipping the step-0 sanity check: at $\pi_\theta = \pi_{\mathrm{ref}}$, initial DPO loss must equal $-\log \sigma(0) = \ln 2 \approx 0.693$.
  - Tracking scalar loss alone instead of separate winner/loser implied-reward margins and downstream accuracy.
- **Mapped lectures:** [L15 (SFT & RLHF)](lectures/15-alignment-sft-rlhf.md).

---

## Sources & References
- [Spring 2025 course site](https://cs336.stanford.edu/spring2025/) · [Spring 2026 course site](https://cs336.stanford.edu/)
- Official lecture syllabus: [`spring2025-lectures/lecture_01.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_01.py) · [`lectures/lecture_01.py` (Spring 2026)](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_01.py)
- [Qihong Ruan's assignment guides](https://github.com/QihongRuan/stanford-cs336-notes/tree/main/assignments)
- Related maps: [Big Picture](big-picture.md) · [Dependency Graph](dependency-graph.md) · [Editions 2025 vs. 2026](editions-2025-vs-2026.md)
