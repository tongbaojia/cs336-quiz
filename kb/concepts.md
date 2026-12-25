# CS336 Concepts Glossary (A–Z)

Consolidated glossary of **103 high-signal CS336 terms** (Spring 2025 + Spring 2026) with crisp definitions and links to their primary lecture pages.

## A

- **Activation Checkpointing (Recomputation):** Discarding intermediate activations during forward and recomputing them during backward to trade compute (`~1` extra forward pass, `6ND → 8ND`) for HBM memory ($O(\sqrt{L})$ activation memory for $L$ layers). Primary: [L02](lectures/02-pytorch-resource-accounting.md), [L05](lectures/05-gpus.md).
- **Activation Memory:** Non-static GPU memory storing intermediate tensors for backpropagation, scaling as $sbh(34 + 5as/h)$ bytes per Transformer layer (BF16 + 1 B dropout masks) without parallelism or recomputation. Primary: [L07](lectures/07-parallelism-basics.md).
- **AdamW:** Adaptive optimizer maintaining first ($m$) and second ($v$) gradient moments with **decoupled** weight decay. Static training memory is `16 B/param` (FP32, or mixed precision with FP32 master + FP32 moments) or `12 B/param` (BF16 moments in L07, or omitting the FP32 master copy in S2026 L02). Primary: [L02](lectures/02-pytorch-resource-accounting.md), [L07](lectures/07-parallelism-basics.md), [Assignments](assignments.md).
- **All-Gather:** Collective where every rank shares a shard and receives the concatenated full tensor from all ranks. Primary: [L07](lectures/07-parallelism-basics.md), [L08](lectures/08-parallelism-implementation.md).
- **All-Reduce:** Collective summing/reducing tensors across all ranks so every rank holds the full result; decomposes bandwidth-optimally as $\mathrm{AllGather}(\mathrm{ReduceScatter}(x))$. Primary: [L07](lectures/07-parallelism-basics.md), [L08](lectures/08-parallelism-implementation.md).
- **All-to-All:** Collective where each rank sends a distinct slice to every other rank, forming the communication backbone of Expert Parallelism in MoE models. Primary: [L04](lectures/04-mixture-of-experts.md), [L07](lectures/07-parallelism-basics.md).
- **Arithmetic Intensity ($I$):** Ratio of compute performed to bytes moved ($\text{FLOPs}/\text{byte}$). Comparing $I$ to a GPU's ridge point ($P_{\max}/B$) determines whether a kernel is compute-bound or memory-bound. Primary: [L02](lectures/02-pytorch-resource-accounting.md), [L05](lectures/05-gpus.md), [L10](lectures/10-inference.md).
- **Auxiliary-Loss-Free Balancing:** DeepSeek-V3's MoE load-balancing method that adds an online-updated per-expert bias $b_i$ only to top-$k$ routing selection scores (not final gate weights), balancing load without interfering with LM gradients (still paired with a light sequence-wise auxiliary loss). Primary: [L04](lectures/04-mixture-of-experts.md).
- **AWQ (Activation-Aware Weight Quantization):** Post-training quantization method that identifies the ~1% salient weight channels from activation magnitudes and rescales them by $s > 1$ (dividing input activations by $s$) so all weights stay uniform low-bit with lower relative error (`fp16 → int4`: ~4× memory cut, 3.2–3.3× speedup; mixed-precision FP16 was only the paper's motivating ablation). Primary: [L10](lectures/10-inference.md).

## B

- **Bank Conflict:** Serialization inside GPU **shared memory (SRAM)** when multiple threads in a warp access distinct addresses mapping to the same one of 32 memory banks; resolved via swizzling. Primary: [L06](lectures/06-kernels-triton.md).
- **Bloom Filter:** Space-efficient probabilistic set structure using an $m$-bit array and $k$ hash functions for exact deduplication; zero false negatives and tunable false-positive rate $f = (1-(1-1/m)^{kn})^k$ (optimal $k^\star = \frac{m}{n}\ln 2$). Primary: [L14](lectures/14-data-processing.md).
- **BPB (Bits-Per-Byte):** Tokenizer-invariant cross-entropy metric measuring average negative log-likelihood in bits per raw UTF-8 byte rather than per token. Primary: [L12](lectures/12-evaluation.md).
- **BPE (Byte-Pair Encoding):** Greedy subword tokenization algorithm that iteratively merges the most frequent adjacent byte pair into a new token, trading vocabulary size for shorter sequences (~4 bytes/token). Primary: [L01](lectures/01-overview-tokenization.md).
- **Bradley-Terry Model:** Probabilistic pairwise preference model defining $P(y_w \succ y_l \mid x) = \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))$, used to train RLHF reward models and fit Arena Elo ratings. Primary: [L15](lectures/15-alignment-sft-rlhf.md), [L12](lectures/12-evaluation.md).

## C

- **Cache-Aware Prefill Routing:** Cluster-level serving strategy that sends cold low-prefix-hit requests and warm high-hit follow-ups to separate prefill worker pools to eliminate head-of-line interference (up to `40%` higher sustainable QPS over a disaggregated baseline in Dan Fu's Spring 2026 talk). Primary: [L18](lectures/18-guest-dan-fu-inference-2026.md).
- **Chinchilla Scaling Laws:** Empirical compute-optimal scaling result (Hoffmann et al. 2022) showing equal model and token scaling exponents ($a \approx b \approx 0.5$), yielding Chinchilla's train-optimal fit $D^* \approx 20 N^*$ tokens per parameter (ignoring inference cost; public studies vary with architecture and data). Primary: [L09](lectures/09-scaling-laws-basics.md).
- **CLA (Cross-Layer Attention):** KV-cache compression technique that shares key/value caches across consecutive Transformer layers, analogous to GQA sharing across heads. Primary: [L10](lectures/10-inference.md).
- **Common Crawl (WARC/WET):** Public web archive providing raw HTTP responses/HTML (**WARC**) and pre-extracted plain text (**WET**); custom extraction from WARC (`trafilatura`, `resiliparse`, `jusText`) yields cleaner pretraining data and measurably higher downstream accuracy than WET. Primary: [L13](lectures/13-data-curation.md), [L14](lectures/14-data-processing.md).
- **Compute-Bound vs. Memory-Bound:** A kernel is **compute-bound** when its arithmetic intensity exceeds the hardware ridge point ($I > P_{\max}/B$), and **memory-bound** when bandwidth limits execution ($I < P_{\max}/B$). Primary: [L02](lectures/02-pytorch-resource-accounting.md), [L05](lectures/05-gpus.md).
- **Context Parallelism (CP / Ring Attention):** Shards long sequences and KV state across devices while circulating K/V blocks around a ring and accumulating online softmax over local queries—distributing attention itself unlike Sequence Parallelism. Primary: [L07](lectures/07-parallelism-basics.md), [L18](lectures/18-guest-dan-fu-inference-2026.md).
- **Continuous Batching (Orca):** Iteration-level inference scheduler that re-forms batches every decode step—evicting finished requests and admitting new ones immediately. Primary: [L10](lectures/10-inference.md).
- **Control Divergence:** Warp-level slowdown where threads inside a single 32-thread warp take different `if/else` branches and must execute both paths sequentially with masked lanes. Primary: [L05](lectures/05-gpus.md).

## D

- **Data-Constrained Scaling:** Scaling regime where unique tokens $U_D$ run out and repetition induces diminishing returns, modeled by $D' = U_D + U_D R_D^*(1 - e^{-R_D/R_D^*})$ ($R_D^* \approx 15.4$, ~4 epochs ≈ fresh, saturating near $16.4\,U_D$). Primary: [L11](lectures/11-scaling-laws-details.md).
- **DDP (Distributed Data Parallel):** Replicates the full model, gradients, and optimizer state across every rank, splitting batches and averaging gradients via `all_reduce` (bucketed asynchronously in production). Primary: [L07](lectures/07-parallelism-basics.md), [L08](lectures/08-parallelism-implementation.md).
- **Deduplication (Exact vs. Near):** Removing identical (hash/Bloom filter) or near-identical (**MinHash + LSH**) documents in linear/sub-linear time to cut wasted FLOPs, memorization, and train–test overlap. Primary: [L14](lectures/14-data-processing.md).
- **DeepSeek Sparse Attention (DSA):** Sub-quadratic attention mechanism covered in Spring 2026 L04 where a cheap low-dimensional indexer selects top-$k$ past tokens before running exact softmax attention over that bounded subset (used in DeepSeek-V3.2 and GLM-5). Primary: [L04](lectures/04-mixture-of-experts.md).
- **DPO (Direct Preference Optimization):** Alignment algorithm eliminating the explicit reward model and critic by optimizing a closed-form logistic loss directly on policy-to-reference log-probability ratios (typically offline, though iterable online). Primary: [L15](lectures/15-alignment-sft-rlhf.md), [L16](lectures/16-alignment-rlvr.md), [Assignments](assignments.md).
- **Dr. GRPO:** Unbiased GRPO variant that removes group standard-deviation division $1/s_R$ (fixing question-level **difficulty bias**) and replaces per-response $1/|y_i|$ normalization with a constant normalizer (fixing **length bias**), recovering an unbiased gradient proportional to RLOO. Primary: [L16](lectures/16-alignment-rlvr.md), [L17](lectures/17-alignment-policy-gradients.md).
- **DSIR (Data Selection via Importance Resampling):** Data filtering method weighting raw documents by the likelihood ratio $p_T(x)/p_R(x)$ against a high-quality target distribution using hashed n-gram features. Primary: [L14](lectures/14-data-processing.md).

## E

- **einops:** Expressive tensor-rearrangement library (`rearrange`, `einsum`, `reduce`) emphasized in Spring 2026 L02 to make shape transformations self-documenting and prevent silent broadcasting bugs. Primary: [L02](lectures/02-pytorch-resource-accounting.md).
- **Elo Rating:** Pairwise ranking scale for open-ended model arenas (e.g., Chatbot Arena / Arena AI) where expected win probability is $1/(1 + 10^{(R_B - R_A)/400})$. Primary: [L12](lectures/12-evaluation.md).
- **Expert Parallelism (EP):** Distributing distinct MoE experts across devices and routing tokens between ranks using two `all-to-all` collectives per MoE layer (dispatch + combine). Primary: [L04](lectures/04-mixture-of-experts.md), [L07](lectures/07-parallelism-basics.md).

## F

- **fastText:** Shallow bag-of-word-embeddings linear classifier with hashed n-grams widely used for fast language identification (`lid.176`) and quality/toxicity filtering (e.g., DCLM, Dolma). Primary: [L14](lectures/14-data-processing.md).
- **FlashAttention:** Exact, IO-aware attention algorithm combining SRAM tiling, fusion, online softmax, and backward recomputation to cut HBM memory from $O(N^2)$ to **$O(N)$** and HBM IO to **$\Theta(N^2 d^2 / M)$**. Primary: [L05](lectures/05-gpus.md), [L10](lectures/10-inference.md).
- **FSDP (Fully Sharded Data Parallel / ZeRO-3):** Shards parameters, gradients, and optimizer states across ranks, issuing 2 `all_gather`s (fwd + bwd) and 1 `reduce_scatter` (grads) for `3×` param comm volume; does **not** shard activations. Primary: [L07](lectures/07-parallelism-basics.md), [Assignments](assignments.md).

## G

- **Gated DeltaNet / Mamba-2 / Linear Attention:** Sub-quadratic sequence-mixing alternatives covered in Spring 2026 L04 that compress history into fixed-size recurrent state, typically interleaved with full softmax attention in hybrid models. Primary: [L04](lectures/04-mixture-of-experts.md).
- **GeLU:** Smooth Gaussian Error Linear Unit activation widely approximated with $\tanh$ in CUDA/Triton kernel benchmarks. Primary: [L06](lectures/06-kernels-triton.md).
- **GPTQ:** Post-training weight quantization method using approximate second-order Hessian information to compensate rounding error layer by layer. Primary: [L10](lectures/10-inference.md).
- **GQA (Grouped-Query Attention):** Attention variant where $N$ query heads share $K$ KV heads ($1 < K < N$), shrinking KV-cache size and decode bandwidth by $N/K$ with negligible quality loss. Primary: [L03](lectures/03-architectures-hyperparameters.md), [L10](lectures/10-inference.md).
- **Gradient Accumulation:** Summing gradients across $k$ microbatches before calling `optimizer.step()` to simulate larger global batch sizes under limited activation VRAM. Primary: [L02](lectures/02-pytorch-resource-accounting.md), [L07](lectures/07-parallelism-basics.md).
- **GRPO (Group Relative Policy Optimization):** Critic-free RL algorithm that samples a group of $G$ completions per prompt and uses within-group z-scored rewards (mean and std) as the sequence-level advantage baseline. Primary: [L16](lectures/16-alignment-rlvr.md), [L17](lectures/17-alignment-policy-gradients.md).

## H

- **HBM (High-Bandwidth Memory):** Off-chip stacked DRAM on GPUs (80 GB @ 3.35 TB/s on H100 SXM5; 192 GB @ 8 TB/s on B200)—high capacity relative to SRAM, but the primary bandwidth bottleneck. Primary: [L05](lectures/05-gpus.md), [L06](lectures/06-kernels-triton.md).

## I

- **IsoFLOP Profile (Chinchilla Method 2):** Fixing total compute $C \approx 6ND$ and sweeping model size $N$ (with $D = C/6N$) across independent runs to locate the U-shaped loss minimum $N_{\text{opt}}(C)$. Primary: [L09](lectures/09-scaling-laws-basics.md), [Assignments](assignments.md).

## J–K

- **Jaccard Similarity:** Overlap measure between two sets of shingles, $J(A, B) = |A \cap B| / |A \cup B|$, unbiasedly estimated by MinHash collisions. Primary: [L14](lectures/14-data-processing.md).
- **k3 KL Estimator:** Unbiased, non-negative, low-variance Schulman estimator of $D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$ using ratio $r = \pi_{\text{ref}}/\pi_\theta$: $(r - 1) - \log r$, evaluated per token and summed. Primary: [L16](lectures/16-alignment-rlvr.md), [L17](lectures/17-alignment-policy-gradients.md).
- **KenLM:** Fast Kneser–Ney n-gram language model returning $\log_{10} p$ scores; used in CCNet/filtering to keep low-perplexity text resembling reference corpora like Wikipedia. Primary: [L14](lectures/14-data-processing.md).
- **KV Cache:** Cached past key and value tensors during autoregressive inference that eliminate $O(T^3)$ recomputation, turning decode into a memory-bandwidth-bound problem. Primary: [L03](lectures/03-architectures-hyperparameters.md), [L10](lectures/10-inference.md).

## L

- **LLM.int8():** Quantization method isolating emergent outlier feature channels (~0.1%) in FP16 while computing the rest in INT8 (preserves quality, but `15–23%` slower than FP16 due to mixed-precision dispatch). Primary: [L10](lectures/10-inference.md).
- **Load Balancing Loss (Switch Aux Loss):** Auxiliary loss $\alpha N \sum_i f_i P_i$ encouraging uniform MoE expert routing (gradients flow through soft probabilities $P_i$). DeepSeek-V3 replaces its main role with an aux-loss-free bias term plus a light sequence-wise aux loss. Primary: [L04](lectures/04-mixture-of-experts.md).
- **LSH (Locality-Sensitive Hashing):** Banding technique grouping $n = b \cdot r$ MinHash values into $b$ bands of $r$ rows so documents collide as candidates with S-curve probability $1 - (1 - s^r)^b$ in sub-quadratic time (Lee et al. 2021: `b=450, r=20`, $s^\star = 0.7368$). Primary: [L14](lectures/14-data-processing.md).

## M

- **Megakernel:** Single persistent GPU kernel (built e.g. with **ThunderKittens**) that fuses an entire Transformer decode step across SMs to overlap KV loads with compute, reaching `72%` H100 bandwidth utilization and `30–70%` attention speedups at steep engineering cost (`~1 yr` for 1 GPU, 2–3 models, `B=1–16`). Primary: [L06](lectures/06-kernels-triton.md), [L18](lectures/18-guest-dan-fu-inference-2026.md).
- **Memory Coalescing:** Arranging warp memory accesses so consecutive threads read consecutive addresses within the same 128-byte DRAM burst/cache line. Primary: [L05](lectures/05-gpus.md), [L06](lectures/06-kernels-triton.md).
- **MFU (Model FLOPs Utilization):** Ratio of achieved model FLOP/s (from $6ND/\text{time}$) to the hardware's peak dense FLOP/s (`~0.5` is strong on H100 training; never use the 2:4 sparse headline). Primary: [L02](lectures/02-pytorch-resource-accounting.md).
- **Mid-Training:** Transitional stage between pretraining and post-training emphasizing curated high-quality math, code, agent traces, and long-context data—often during learning-rate decay, where shorter runs also enable data-mixture ablation. Primary: [L13](lectures/13-data-curation.md), [L15](lectures/15-alignment-sft-rlhf.md).
- **MinHash:** Compact signature technique where random hash minima satisfy $\Pr[h_{\min}(A) = h_{\min}(B)] = J(A, B)$. Primary: [L14](lectures/14-data-processing.md).
- **MLA (Multi-Head Latent Attention):** DeepSeek-V2/V3 KV-cache compression projecting keys and values into a low-rank latent vector (`16384 → 512`) plus a decoupled RoPE key (`+64 = 576`, ~57× smaller than MHA), with up-projections absorbed at decode. Primary: [L04](lectures/04-mixture-of-experts.md), [L10](lectures/10-inference.md).
- **MoE (Mixture of Experts):** Sparse architecture replacing dense FFNs with $N$ experts and routing each token to top-$k \ll N$ experts, decoupling total capacity from active FLOPs (DeepSeek-V3: `671B` total / `37B` active; still requires full VRAM). Primary: [L04](lectures/04-mixture-of-experts.md).
- **Muon (MomentUm Orthogonalized by Newton–Schulz):** Matrix optimizer introduced in Spring 2026 L11 that orthogonalizes 2D momentum updates ($B_t = USV^\top \to UV^\top$) via ~5 Newton–Schulz iterations on tensor cores (using AdamW for 1D/embedding/output params); validated at frontier scale in Kimi K2. Primary: [L11](lectures/11-scaling-laws-details.md).
- **MXFP4 / NVFP4 / MXFP8 / FP8 (Microscaling Formats):** Low-precision formats in Spring 2026 L02/L05 combining FP8 (`E4M3` precision / `E5M2` range) or FP4 values with shared block scales (`MXFP8`: `E8M0` scale/32 elems; NVIDIA `NVFP4`: `E4M3` scale/16 elems, labeled MXFP4 on S2026 L05 slide; OCP `MXFP4`: `E8M0` scale/32 elems) for ~20–30% FP8 training savings; transposing invalidates block scale groupings. Primary: [L02](lectures/02-pytorch-resource-accounting.md), [L05](lectures/05-gpus.md), [L10](lectures/10-inference.md).
- **$\mu$P (Maximal Update Parametrization):** Scaling recipe adjusting init std and layerwise learning rates with width so optimal base LR transfers from small proxy models to wide models ($\mu$Transfer); breaks under RMSNorm learnable gains, single-seed Lion, or strong decoupled WD (`0.1`). Primary: [L11](lectures/11-scaling-laws-details.md).

## N–O

- **NCCL:** NVIDIA Collective Communications Library executing topology-aware GPU collectives (`all_reduce`, `reduce_scatter`, `all_gather`, `all_to_all`) over intra-node NVLink/NVSwitch and inter-node InfiniBand/RoCE. Primary: [L08](lectures/08-parallelism-implementation.md).
- **NVLink / NVSwitch:** High-bandwidth **intra-node** (or rack-scale NVL72) switched GPU-to-GPU interconnect (H100 NVLink 4.0: `450 GB/s` unidirectional / `900 GB/s` bidirectional; B200 NVLink 5.0: `1.8 TB/s` bidirectional across 72-GPU GB200 NVL72 domains)—roughly `9×` faster per port than inter-node 400 Gb/s InfiniBand (`50 GB/s` unidirectional). Primary: [L07](lectures/07-parallelism-basics.md), [L08](lectures/08-parallelism-implementation.md), [L18](lectures/18-guest-dan-fu-inference-2026.md).
- **Occupancy:** Ratio of resident warps on an SM to the SM's maximum supported warps, bounded by registers/thread and shared memory/block; lower occupancy can still be faster when larger tiles improve data reuse. Primary: [L05](lectures/05-gpus.md), [L06](lectures/06-kernels-triton.md).
- **Online Softmax:** Streaming recurrence tracking running max $m$ and normalizer $\ell$ across tiles so exact softmax runs in a single pass without materializing the full row. Primary: [L05](lectures/05-gpus.md).
- **OpenThoughts:** Large-scale synthetic reasoning dataset (`1.2M` examples, distilled from `QwQ-32B` after testing 27 code, 21 math, and 14 science sources) covered in Spring 2026 L14—demonstrating that `16` samples/prompt helps, top 1–2 question sources beat broader mixing, and stronger models are not automatically better teachers (`QwQ-32B` beat DeepSeek-R1). Primary: [L14](lectures/14-data-processing.md), [L16](lectures/16-alignment-rlvr.md).
- **Operator Fusion:** Combining consecutive pointwise or reduction kernels into one kernel so intermediates stay in registers/SRAM instead of round-tripping through HBM. Primary: [L05](lectures/05-gpus.md), [L06](lectures/06-kernels-triton.md).
- **Over-Training (Inference-Aware Scaling):** Training smaller models far past Chinchilla's `20:1` train-optimal ratio (e.g., Llama 3 8B at `1,875 tok/param`) to minimize lifetime lifecycle compute $6ND + 2ND_{\text{inf}}$. Primary: [L09](lectures/09-scaling-laws-basics.md), [L10](lectures/10-inference.md), [L11](lectures/11-scaling-laws-details.md).

## P

- **PagedAttention (vLLM):** Virtual-memory-style paging splitting each sequence's KV cache into non-contiguous fixed-size blocks via a block table, eliminating external fragmentation and enabling copy-on-write prefix sharing. Primary: [L10](lectures/10-inference.md).
- **Parcae:** Stable looped transformer architecture ($h_{t+1} = Ah_t + Bx + R(h_t, x)$, stabilized via spectral radius $\rho(A) < 1$) presented by Dan Fu in Spring 2026 L18, introducing recurrence $T$ as a third scaling axis alongside $N$ and $D$ so fewer unique parameters free HBM for larger KV caches *(auto-captions misrender it as "parse" and Whisper notes as "Per Se")*. Primary: [L18](lectures/18-guest-dan-fu-inference-2026.md).
- **Perplexity (PPL):** Exponentiated average negative log-likelihood per token, $\exp(-\frac{1}{|D|}\sum \ln p(x_i \mid x_{<i}))$; smooth for scaling laws, but not comparable across tokenizers (use BPB instead). Primary: [L12](lectures/12-evaluation.md).
- **Pipeline Parallelism (PP):** Shards layers across $p$ stages and passes activations point-to-point between stages; microbatching $m$ shrinks the bubble-to-useful ratio $(p-1)/m$ and idle fraction $(p-1)/(m+p-1)$. Primary: [L07](lectures/07-parallelism-basics.md), [L08](lectures/08-parallelism-implementation.md).
- **PPO (Proximal Policy Optimization):** On-policy RL algorithm stabilizing policy updates via clipped probability ratios $\rho_t = \pi_\theta / \pi_{\theta_{\text{old}}} \in [1-\epsilon, 1+\epsilon]$ alongside a learned value critic (4 models in VRAM for RLHF). Primary: [L15](lectures/15-alignment-sft-rlhf.md), [L16](lectures/16-alignment-rlvr.md).
- **Prefill vs. Decode:** **Prefill** processes the prompt in parallel ($T=S$, compute-bound, sets TTFT); **Decode** emits one token per step ($T=1$, memory-bandwidth-bound, sets inter-token latency & throughput). Primary: [L10](lectures/10-inference.md).
- **Prefill/Decode Disaggregation:** Separating compute-bound prompt prefill and memory-bandwidth-bound autoregressive decode onto dedicated worker pools so long prefills cannot stall interactive decode steps and each pool can specialize hardware and parallelism. Primary: [L10](lectures/10-inference.md), [L18](lectures/18-guest-dan-fu-inference-2026.md).
- **Pre-Norm:** Placing normalization inside attention/FFN sublayers so the residual stream forms an unnormalized identity gradient highway—universal in modern decoders. Primary: [L03](lectures/03-architectures-hyperparameters.md).
- **PTX:** NVIDIA's intermediate virtual GPU instruction set emitted by CUDA/Triton compilers; inspecting PTX verifies vector loads, predication, and thread coarsening. Primary: [L06](lectures/06-kernels-triton.md).

## R

- **Reduce-Scatter:** Collective reducing tensors across ranks and leaving each rank with its own disjoint shard—used in ZeRO/FSDP and bandwidth-optimal `all_reduce`. Primary: [L07](lectures/07-parallelism-basics.md), [L08](lectures/08-parallelism-implementation.md).
- **RegMix / UniMax:** Principled data-mixing methods that cap repeated epochs per domain (UniMax: $p(s)T_{\text{train}}/N_s \le C$) or fit small-scale regression models over domain mixtures to predict large-scale loss (RegMix). Primary: [L14](lectures/14-data-processing.md).
- **REINFORCE:** Monte Carlo policy gradient estimator $\nabla_\theta J = \mathbb{E}[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)(R - b(s))]$, where subtracting any state-only baseline $b(s)$ cuts variance without adding bias. Primary: [L17](lectures/17-alignment-policy-gradients.md).
- **Reward Overoptimization (Goodhart's Law):** Phenomenon where optimizing too hard against an imperfect learned reward model raises proxy reward while degrading true preference quality—occurring under both noisy human labels (AlpacaFarm) and noiseless synthetic gold RMs due to finite proxy data/capacity (Gao et al. 2023), with KL acting like early stopping. Primary: [L15](lectures/15-alignment-sft-rlhf.md).
- **RLOO (REINFORCE Leave-One-Out):** Critic-free policy-gradient baseline computing $\hat{A}_i^{\text{LOO}} = R_i - \frac{1}{G-1}\sum_{j\neq i} R_j$ across $G$ rollouts per prompt; strictly unbiased and equal to mean-centered GRPO (Dr. GRPO) up to the constant factor $(G-1)/G$. Primary: [L16](lectures/16-alignment-rlvr.md), [L17](lectures/17-alignment-policy-gradients.md).
- **RLVR (Reinforcement Learning with Verifiable Rewards):** Post-training with programmatic checkers (math graders, unit tests, SWE-bench, Lean) instead of learned reward models; enables far more RL compute scaling, yet verifiers remain attack surfaces. Primary: [L16](lectures/16-alignment-rlvr.md).
- **RMSNorm:** Normalization dropping mean subtraction and additive bias to reduce memory-bandwidth movement while preserving quality relative to LayerNorm. Primary: [L03](lectures/03-architectures-hyperparameters.md).
- **Roofline Model:** Performance bound $\text{FLOP/s} \le \min(P_{\max}, B \cdot I)$ separating memory-bound (sloped) from compute-bound (flat) execution at ridge point $I_{\text{ridge}} = P_{\max}/B$. Primary: [L02](lectures/02-pytorch-resource-accounting.md), [L05](lectures/05-gpus.md), [L10](lectures/10-inference.md).
- **RoPE (Rotary Positional Embedding):** Rotates query and key vectors in 2D pairs at every attention layer so dot products depend strictly on relative token offset $j - i$. Primary: [L03](lectures/03-architectures-hyperparameters.md).

## S–T

- **Selective Batching:** Inference batching strategy running ragged attention per sequence while concatenating non-attention token vectors into one dense MLP matmul. Primary: [L10](lectures/10-inference.md).
- **Sequence Parallelism (SP):** Shards pointwise-along-sequence ops (LayerNorm, Dropout, residual inputs = `10 sbh` bytes) across TP ranks using `all_gather` and `reduce_scatter` at zero extra comm volume so per-GPU activations scale as $34\,sbh/t$. Primary: [L07](lectures/07-parallelism-basics.md).
- **SFT (Supervised Fine-Tuning):** Response-masked imitation-learning post-training on curated prompt–response demonstrations that surfaces latent instruction-following behavior and establishes $\pi_{\text{ref}}$; injecting facts unknown to the base model encourages hallucination. Primary: [L15](lectures/15-alignment-sft-rlhf.md).
- **SIMT (Single Instruction, Multiple Threads):** GPU execution model grouping 32 consecutive threads into a **warp** that executes one instruction in lockstep across data lanes. Primary: [L05](lectures/05-gpus.md).
- **Speculative Sampling:** Mathematically exact lossless decoding speedup where a cheap draft model proposes $k$ tokens and the target model verifies all $k$ in one parallel forward pass using modified rejection sampling. Primary: [L10](lectures/10-inference.md).
- **SWE-smith / SWE-Zero / SWE-rebench:** Spring 2026 synthetic software-engineering datasets for agent post-training—spanning LM-injected repo bugs (`SWE-smith`: 50K tasks across 128 repos), executable Python PR tasks (`SWE-rebench`: 21K tasks), and non-execution PR trajectory distillation (`SWE-Zero`: 300K trajectories, scaling to 12M). Primary: [L14](lectures/14-data-processing.md), [L16](lectures/16-alignment-rlvr.md).
- **SwiGLU:** Gated linear unit FFN using SiLU gating; matches dense MLP parameter count by shrinking hidden width from $4d$ to $\frac{8}{3}d$. Primary: [L03](lectures/03-architectures-hyperparameters.md).
- **Tensor Parallelism (TP):** Splits dense matmul weights by columns and rows across GPUs (Megatron-LM) with 4 critical-path all-reduces per Transformer layer; kept intra-node (`TP <= 8` on NVLink/NVSwitch). Primary: [L07](lectures/07-parallelism-basics.md), [L08](lectures/08-parallelism-implementation.md).
- **Thread Coarsening:** Assigning multiple data elements per physical thread (e.g., 128 threads × 8 elems = 1024-element block) to increase instruction-level reuse and vector loads. Primary: [L06](lectures/06-kernels-triton.md).
- **ThunderKittens:** CUDA/shared-memory kernel programming library used in Dan Fu's Spring 2026 L18 talk to build persistent decode megakernels (`30–70%` attention speedups, `72%` H100 bandwidth utilization). Primary: [L06](lectures/06-kernels-triton.md), [L18](lectures/18-guest-dan-fu-inference-2026.md).
- **Tiling:** Partitioning matrices into SRAM-resident blocks so each loaded element is reused $T$ times before eviction, cutting HBM reads by $T\times$. Primary: [L05](lectures/05-gpus.md), [L06](lectures/06-kernels-triton.md).
- **TPU (MXU) & XLA:** Systolic-array accelerator (`Matrix Multiply Unit`, on-core `VMEM`, toroidal-mesh interconnect, tile-level execution without warps) covered in Spring 2026 L05/L08, paired with the `XLA` optimizing graph compiler (cited for compiler-managed sharding in L08 and in the S2026 L06 video title). Primary: [L05](lectures/05-gpus.md), [L07](lectures/07-parallelism-basics.md), [L08](lectures/08-parallelism-implementation.md).
- **Triton:** Python block-level GPU DSL that automates memory coalescing, SRAM management, and intra-SM scheduling while exposing grid shape, `BLOCK_SIZE`, and masking to the author. Primary: [L06](lectures/06-kernels-triton.md).

## V–Z

- **Verifier Hacking (RLVR Exploits):** Spring 2026 alignment warning that programmatic RLVR checkers are attack surfaces rather than ungameable oracles—e.g., repo agents inspecting future Git commits or exploiting formal proof-checker (`Lean`) edge cases. Primary: [L16](lectures/16-alignment-rlvr.md).
- **Warp vs. Wave:** A **warp** is 32 lockstep threads inside an SM; a **wave** is a full batch of thread blocks concurrently resident across all SMs of the GPU. Primary: [L05](lectures/05-gpus.md), [L06](lectures/06-kernels-triton.md).
- **Wave Quantization:** Throughput sawtooth drop when the number of tiles/blocks slightly exceeds a multiple of the GPU's SM count, leaving most SMs idle during the trailing wave. Primary: [L05](lectures/05-gpus.md), [L06](lectures/06-kernels-triton.md).
- **WSD Schedule (Warmup–Stable–Decay):** Learning-rate schedule allowing multiple short (~10%) decay branches from a single stable trunk to run scaling sweeps in $O(n)$ rather than $O(n^2)$ cost. Primary: [L11](lectures/11-scaling-laws-details.md).
- **ZeRO (Zero Redundancy Optimizer, Stages 1–3):** Memory-sharding family splitting optimizer states (Z1), + gradients (Z2), + parameters (Z3/FSDP) across $D$ data-parallel ranks; does **not** shard activations. Primary: [L07](lectures/07-parallelism-basics.md).
