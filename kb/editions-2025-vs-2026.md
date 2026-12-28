# CS336 Edition Comparison: Spring 2025 vs. Spring 2026

Verified comparison of the two public Stanford CS336 offerings, reconciled against the official repositories, course sites, YouTube playlists, and [lecture notes L01–L19](README.md).

---

## High-Level Summary

| Dimension | Spring 2025 (2nd offering) | Spring 2026 (3rd offering) |
|---|---|---|
| **Official Lectures Repo** | [stanford-cs336/spring2025-lectures](https://github.com/stanford-cs336/spring2025-lectures) | [stanford-cs336/lectures](https://github.com/stanford-cs336/lectures) |
| **Course Site** | [cs336.stanford.edu/spring2025](https://cs336.stanford.edu/spring2025/) | [cs336.stanford.edu](https://cs336.stanford.edu/) |
| **Official YouTube Playlist** | [`PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_`](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_) (17 videos) | [`PLoROMvodv4rMqXOcazWaTUHhq-yembLCV`](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) (18 videos) |
| **Core Lectures** | 17 (L01–L17) | 17 (L01–L17; **L17 replaced Policy Gradients with Multimodal Models**) |
| **Guest Lectures** | L18 Junyang Lin (Qwen), L19 Mike Lewis (Llama); **no public materials** | Schedule L18 Daniel Selsam (not in playlist); Schedule L19 **Dan Fu** (Full-Stack Inference; **playlist video 18**) |
| **Executable `.py` vs. PDF** | 9 executable `.py`, 8 PDF slide decks | 9 executable `.py`, 8 PDF slide decks (**L07 & L08 swapped**) |
| **Compute & Execution Infra** | Together AI cluster (SSH/Slurm); A1 leaderboard = **90 min on H100**; `requirements.txt` + `execute_util` | **Modal** (`modal_execute.py`, CUDA 13.2); A1 leaderboard = **45 min on B200**; `pyproject.toml`/`uv.lock` + `edtrace` |
| **Community Notes** | [Qihong Ruan](https://github.com/QihongRuan/stanford-cs336-notes) (notes, assignment guides, deep dives) | [narain1](https://github.com/narain1/stanford-cs336-2026-notes) (timestamped notes), [hqhq1025](https://github.com/hqhq1025/ai-course-notes/tree/main/cs336-2026) (transcripts & ledgers) |

---

## Major Curriculum & Structural Shifts

1. **L07 ↔ L08 Executable/PDF Swap:** Parallelism theory (slides) and distributed implementation (`.py`) swapped order between editions so Spring 2026 introduces `torch.distributed`/NCCL in code first (L07) and hardware topology / 3D parallelism theory second (L08).
2. **L17 Full Topic Replacement:** Spring 2025's executable *Policy Gradients* lecture (`lecture_17.py`) was replaced in Spring 2026 by an executable **Multimodal Models** lecture (CLIP, SigLIP, LLaVA/OneVision, Qwen-VL/2-VL/3-VL, Chameleon).
3. **Architecture, Data & Post-Training Rebalancing:** Long-context attention alternatives (linear attention, Mamba-2, Gated DeltaNet, DSA) moved into **L04** (out of L10); mid/post-training datasets and synthetic trajectories (OpenThoughts, SWE-smith/Zero) moved from L13 into **L14** alongside data mixing (UniMax, RegMix); **L15** expanded mid-training decay and absorbed all DPO slides (previously split across L15–L16).
4. **Hardware & Tooling Modernization:** Reference hardware shifted from H100s to **B200 / GB200 NVL72** and TPUs (with FP8/MXFP8/NVFP4), and lecture execution moved from Together AI Slurm/SSH scripts to **Modal** + `uv` + `edtrace`.

---

## Key Structural Change: L07 / L08 Executable ↔ PDF Swap

| Lecture Slot | Spring 2025 Format & Source | Spring 2026 Format & Source |
|---|---|---|
| **L07** | **PDF slides** (`2025 Lecture 7 - Parallelism basics.pdf`, 60 pp., T. Hashimoto) → see [L08: Parallelism at Scale](lectures/08-parallelism-at-scale.md) | **Executable `.py`** ([`lecture_07.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_07.py) + `lecture_07_stdout.txt`, P. Liang) → [L07: Parallelism in Code](lectures/07-parallelism-in-code.md) |
| **L08** | **Executable `.py`** ([`lecture_08.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_08.py) + helpers + `lecture_08_stdout.txt`, P. Liang) → see [L07: Parallelism in Code](lectures/07-parallelism-in-code.md) | **PDF slides** ([`lecture_08.pdf`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_08.pdf), T. Hashimoto) → [L08: Parallelism at Scale](lectures/08-parallelism-at-scale.md) |

All other 15 core lectures kept the same format across both editions:
- **Executable `.py` in both:** L01, L02, L06, L10, L12, L13, L14, L17
- **PDF slides in both:** L03, L04, L05, L09, L11, L15, L16

---

## Topic-by-Topic Evolution & Video Crosswalk

| # | Spring 2025 Topic (Instructor) | S2025 Video ID | Spring 2026 Topic | S2026 Video ID | Verified Technical Delta |
|---:|---|---|---|---|---|
| 1 | [Overview, tokenization](lectures/01-overview-tokenization.md) (P. Liang) | `SQ3fZ1sAqXI` | Overview, Tokenization | `JuoVZkPBiKk` | Modal + **45 min B200** A1 leaderboard (was 90 min H100); `o200k_base` (200,019 tok) replaces `gpt2`; `AGENTS.md` AI policy; explicit `6ND` snippet; frontier agentic models |
| 2 | [PyTorch, resource accounting](lectures/02-pytorch-resource-accounting.md) (P. Liang) | `msHyYioAyNE` | PyTorch, **einops**, Resource Accounting | `kuYAsz7zspQ` | Adds **roofline/intensity**, grad accumulation, $O(\sqrt{L})$ activation checkpointing, **NVFP4**; AdamW napkin math 16→12 B/param (omits FP32 master); fixes 2-week FLOP bug (`4.79e21`→`9.58e21`); drops storage/memmap/checkpointing |
| 3 | [Architectures, hyperparameters](lectures/03-architectures-hyperparameters.md) (T. Hashimoto) | `ptFiH_bHnJw` | Architectures and Hyperparameters | `lVynu4bo1rY` | Core scope unchanged (PDF slides `lecture_03.pdf`); long-context attention alternatives placed in S2026 L04 |
| 4 | [Mixture of experts](lectures/04-attention-alternatives-moe.md) (T. Hashimoto) | `LPv1KfUXLCo` | **Attention Alternatives** and Mixtures of Experts | `cKSwj_qZ8Jg` | Adds first half on sub-quadratic attention: linear attention ($Q(K^\top V)$), **Mamba-2**, **Gated DeltaNet**, **DSA**, and hybrid interleaving (3:1 / 7:1) |
| 5 | [GPUs](lectures/05-gpus.md) (T. Hashimoto) | `6OBtO9niT00` | GPUs, **TPUs** | `izZba4UA7iY` | Adds **TPU systolic MXUs**, explicit roofline equations, **FP8** (E4M3/E5M2), **MXFP8**, and **MXFP4** (slide uses 16-elem E4M3 scale matching NVFP4 vs. OCP 32-elem E8M0) |
| 6 | [Kernels, Triton](lectures/06-kernels-triton.md) (T. Hashimoto) | `E8Mju53VB00` | Kernels, Triton *(P. Liang; video adds **XLA**)* | `xnDHaNUvHBg` | Adds **B200** (`sm_100a`, 148 SMs, 8 TB/s), register-pressure occupancy, bank conflicts/swizzling, CUDA Events, tiled matmul+ReLU; drops inline `gelu.cu` CUDA flow & companion `.py` helpers |
| 7 | [Parallelism](lectures/08-parallelism-at-scale.md) (T. Hashimoto) — PDF | `l1RJcDjzK8M` | [Parallelism in Code](lectures/07-parallelism-in-code.md) — **Executable `.py`** (P. Liang) | `SzpOcwdIL0Y` | **Swapped PDF → `.py`**; adds `all-to-all`, RDMA, GB200/GB300 NVL72; Modal/CUDA 13.2 runs measure **366–426 GiB/s** (`all_reduce`) & **450–490 GiB/s** (`reduce_scatter`), fixing S2025's 4× `reduce_scatter` undercount |
| 8 | [Parallelism](lectures/07-parallelism-in-code.md) (P. Liang) — `.py` | `LHpr5ytssLo` | [Parallelism at Scale](lectures/08-parallelism-at-scale.md) — **PDF slides** (T. Hashimoto) | `6-cXp-aOmdg` | **Swapped `.py` → PDF**; expands TPU toroidal mesh vs. GPU fat-tree, $\alpha$-$\beta$ ring model, **Expert Parallelism**, and **Context Parallelism / Ring Attention** |
| 9 | [Scaling laws](lectures/09-scaling-laws-basics.md) (T. Hashimoto) | `6Q-ESEmDf4Q` | Scaling Laws I | `Q15rhEWZPQ4` | 10K H100s → 10K B200s; revises Kaplan vs. Chinchilla via **Porian et al. (2024)**; adds Data Mixing Laws vs. **DataDecide** (Magnusson et al. 2025) and MoE IsoFLOP (Abnar et al. 2025) |
| 10 | [Inference](lectures/10-inference.md) (P. Liang) | `fcgPYo3OtV0` | Inference | `EfM546A79aM` | Cites OpenAI ~8.6T tok/day vs. 32T **DeepSeek-V4**, agentic serving & SGLang RadixAttention, affine quantization + **GPTQ**; removes standalone Transformer-alternatives section (moved to L04); `execute_util` → `edtrace` |
| 11 | [Scaling laws](lectures/11-scaling-laws-details.md) (T. Hashimoto) | `OSYuUqGBQxw` | Scaling Laws II | `vTfEyOyzV9E` | Slides 55 → 58 pp.; adds **Muon** (Newton–Schulz vs. Shampoo/SOAP), **Step Law** HP scaling, **Kimi K2** MoE sparsity ($s = E/k = 48$), and Cautious AdamC failure case |
| 12 | [Evaluation](lectures/12-evaluation.md) (P. Liang) | `x-R5l2HsXqM` | Evaluation | `JpAxdTWQJxM` | Explicit construct → metric framing; Arena AI + Elo formula; adds **TerminalBench**, **ARC-AGI-3**, **GDPVal**, and fresh/private eval routes (LiveCodeBench, Docent) |
| 13 | [Data](lectures/13-data-curation.md) (P. Liang) | `WePxmeXU1xg` | Data I — Sources & Datasets | `-qm0ln33G24` | Focused strictly on sources/corpora/copyright (mid/post-training data moved to L14); adds `raw_sources()` & Decline of Consent, 2025–2026 copyright rulings (*Bartz* $1.5B final approval July 2026, *Kadrey*, *ROSS* 3d Cir. Sept 2026), **CommonPile** (8 TB), **Stack v2**, and April 2026 CC stats (`2.19B` pages / `379.2 TiB`) |
| 14 | [Data](lectures/14-data-processing.md) (P. Liang) | `9Cd0THLS1t0` | Data II — Processing, **Mixing & Synthetic Data** | `5sxHosTLPF8` | Adds `transformation()` (FinePDFs/RolmOCR/Docling), scale-dependent filtering, **`data_mixing()`** (UniMax, RegMix, simulated epoching), and **`post_training_data()`** (OpenThoughts, SWE-smith/Zero/rebench); drops Bloom filter demo |
| 15 | [Alignment — SFT/RLHF](lectures/15-alignment-sft-rlhf.md) (T. Hashimoto) | `Dfu7vC9jo4w` | **Mid/Post-Training**: SFT & RLHF | `2oH6PWPrYFo` | Expands **mid-training decay** as data-mixture lab, adds agentic SFT traces (Nemotron) & specialist annotator pyramid; pulls all DPO slides into L15 |
| 16 | [Alignment — RL](lectures/16-alignment-rlvr.md) (T. Hashimoto) | `46f2QTDB08Q` | Post-Training — **RLVR** | `dIFAi87Ws4E` | Starts directly on RLVR; adds **Qwen3-Coder-Next** (~70.6% SWE-bench, 3B active), verifier-exploit warnings (Git-history/Lean), and online iterated DPO nuance |
| 17 | [Alignment — RL (Policy Gradients)](lectures/20-policy-gradients-2025.md) (P. Liang) | `JdGFdViaOJk` | [**Multimodal Models**](lectures/17-multimodal.md) *(playlist: Alignment - Multimodality)* | `26FtD08ZpOU` | **Full replacement:** replaces Policy Gradients with omni/vision-language models (CLIP, SigLIP, LLaVA/OneVision, Qwen-VL/2-VL/3-VL, Chameleon) |
| 18 | [Guest: Junyang Lin (Qwen)](lectures/19-guests-without-recordings.md) | *(unrecorded)* | Schedule L18: Daniel Selsam *(not in playlist)* | *(unrecorded)* | Different guest slot; playlist video #18 is Dan Fu (schedule L19) |
| 19 | [Guest: Mike Lewis (Llama)](lectures/19-guests-without-recordings.md) | *(unrecorded)* | [Guest: **Dan Fu** (Full-Stack Inference)](lectures/18-guest-dan-fu-inference-2026.md) | `9EEm4iMAF5s` | Published as **playlist video #18** (no `.py`/`.pdf` in repo); covers cache-aware routing, ThunderKittens megakernels, and Parcae looped transformers |

---

## Helper Scripts & Execution Infrastructure Delta

Comparing `stanford-cs336/spring2025-lectures` against `stanford-cs336/lectures` (Spring 2026):

- **New helpers in Spring 2026 (2):**
  - `gpu_util.py`
  - `modal_execute.py` (runs GPU lectures on Modal instead of remote SSH/Slurm)
- **Retained/updated files:** `README.md`, `facts.py`, `lecture_util.py`, `references.py`, plus `lecture_07_stdout.txt` (replacing S2025's `lecture_08_stdout.txt`).
- **Execution & packaging shift:** `execute_util` → `edtrace`; `requirements.txt` → `pyproject.toml` + `uv.lock`.
- **Removed or consolidated from Spring 2025 (19 files):**
  - Lecture companions (4): `lecture_06_mlp.py`, `lecture_06_utils.py`, `lecture_08_utils.py`, `lecture_08_remote_execute.sh`
  - Remote/Slurm scripts (3): `remote_execute.sh`, `slurm_run.sh`, `slurm_script.sh`
  - Standalone CUDA & utility modules (12): `gelu.cu`, `reference.py`, `execute.py`, `execute_util.py`, `data.py`, `model_util.py`, `torch_util.py`, `arxiv_util.py`, `basic_util.py`, `file_util.py`, `sample.py`, `requirements.txt`

---

## Sources & References
- Official repos: [spring2025-lectures](https://github.com/stanford-cs336/spring2025-lectures) · [lectures (Spring 2026)](https://github.com/stanford-cs336/lectures)
- Course sites: [Spring 2025](https://cs336.stanford.edu/spring2025/) · [Spring 2026](https://cs336.stanford.edu/)
- Community notes: [Qihong Ruan](https://github.com/QihongRuan/stanford-cs336-notes) · [narain1](https://github.com/narain1/stanford-cs336-2026-notes) · [hqhq1025](https://github.com/hqhq1025/ai-course-notes)
- Related maps: [Big Picture](big-picture.md) · [Dependency Graph](dependency-graph.md) · [Assignments Guide](assignments.md) · [S2025 Guest Status](lectures/19-guests-without-recordings.md)
