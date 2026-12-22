# CS336 Edition Comparison: Spring 2025 vs. Spring 2026

What changed between the two public offerings of the course, based on the official repos, course sites and YouTube playlists.

---

## High-Level Summary

| Dimension | Spring 2025 | Spring 2026 |
|---|---|---|
| **Official Lectures Repo** | [stanford-cs336/spring2025-lectures](https://github.com/stanford-cs336/spring2025-lectures) | [stanford-cs336/lectures](https://github.com/stanford-cs336/lectures) |
| **Course Site** | [cs336.stanford.edu/spring2025](https://cs336.stanford.edu/spring2025/) | [cs336.stanford.edu](https://cs336.stanford.edu/) |
| **Official YouTube Playlist** | [`PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_`](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_) | [`PLoROMvodv4rMqXOcazWaTUHhq-yembLCV`](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) |
| **Core Lectures** | 17 (L01–L17) | 17 (L01–L17) |
| **Guest Lectures** | L18 Junyang Lin (Qwen), L19 Mike Lewis (Llama); **no public materials** | L18 Daniel Selsam (not in the playlist), L19 Dan Fu (Full-Stack Inference; **video 18 in the playlist**) |
| **Executable `.py` vs. PDF** | 9 executable `.py`, 8 PDF slide decks | 9 executable `.py`, 8 PDF slide decks (**L07 & L08 swapped!**) |
| **Community Notes** | [Qihong Ruan](https://github.com/QihongRuan/stanford-cs336-notes) (lecture notes, assignment guides, deep dives) | [narain1](https://github.com/narain1/stanford-cs336-2026-notes) (timestamped notes), [hqhq1025](https://github.com/hqhq1025/ai-course-notes/tree/main/cs336-2026) (transcripts) |

---

## Key Structural Change: L07 / L08 Executable ↔ PDF Swap

| Lecture | Spring 2025 Format & Source | Spring 2026 Format & Source |
|---|---|---|
| **L07 (Parallelism I)** | **PDF slides** (`2025 Lecture 7 - Parallelism basics.pdf`, 60 pp.) | **Executable `.py`** ([`lecture_07.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_07.py)) |
| **L08 (Parallelism II)** | **Executable `.py`** ([`lecture_08.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_08.py) + helpers) | **PDF slides** ([`lecture_08.pdf`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_08.pdf)) |

All other 15 core lectures kept the same format across both editions:
- **Executable in both:** L01, L02, L06, L10, L12, L13, L14, L17
- **PDF slides in both:** L03, L04, L05, L09, L11, L15, L16

---

## Topic-by-Topic Evolution & Video Crosswalk

| # | Spring 2025 Topic (Instructor) | Spring 2025 Video ID | Spring 2026 Topic | Spring 2026 Video ID | Key Delta |
|---:|---|---|---|---|---|
| 1 | [Overview, tokenization](lectures/01-overview-tokenization.md) (Percy Liang) | `SQ3fZ1sAqXI` | Overview, Tokenization | `JuoVZkPBiKk` | Same core scope |
| 2 | [PyTorch, resource accounting](lectures/02-pytorch-resource-accounting.md) (Percy Liang) | `msHyYioAyNE` | PyTorch, **einops**, and Resource Accounting | `kuYAsz7zspQ` | **New emphasis on `einops`** |
| 3 | [Architectures, hyperparameters](lectures/03-architectures-hyperparameters.md) (Tatsunori Hashimoto) | `ptFiH_bHnJw` | Architectures and Hyperparameters | `lVynu4bo1rY` | PDF slides (`lecture_03.pdf`) |
| 4 | [Mixture of experts](lectures/04-mixture-of-experts.md) (Tatsunori Hashimoto) | `LPv1KfUXLCo` | **Attention Alternatives** and Mixtures of Experts | `cKSwj_qZ8Jg` | **Added Attention Alternatives** (Mamba-2, Gated DeltaNet, DSA) |
| 5 | [GPUs](lectures/05-gpus.md) (Tatsunori Hashimoto) | `6OBtO9niT00` | GPUs, **TPUs**, and Hardware-Aware Performance | `izZba4UA7iY` | **Added TPUs**, FP8 / MXFP8 / MXFP4 |
| 6 | [Kernels, Triton](lectures/06-kernels-triton.md) (Tatsunori Hashimoto) | `E8Mju53VB00` | Kernels, Triton, and **XLA** | `xnDHaNUvHBg` | **Added XLA**; `lecture_06_mlp.py` / `utils.py` removed/consolidated |
| 7 | [Parallelism](lectures/07-parallelism-basics.md) (Tatsunori Hashimoto) — PDF | `l1RJcDjzK8M` | Parallelism I — **Executable `.py`** | `SzpOcwdIL0Y` | **Swapped PDF → `.py`** |
| 8 | [Parallelism](lectures/08-parallelism-implementation.md) (Percy Liang) — `.py` | `LHpr5ytssLo` | Parallelism II — **PDF slides** | `6-cXp-aOmdg` | **Swapped `.py` → PDF** |
| 9 | [Scaling laws](lectures/09-scaling-laws-basics.md) (Tatsunori Hashimoto) | `6Q-ESEmDf4Q` | Scaling Laws I | `Q15rhEWZPQ4` | PDF slides (`lecture_09.pdf`); Porian et al., DataDecide |
| 10 | [Inference](lectures/10-inference.md) (Percy Liang) | `fcgPYo3OtV0` | Inference | `EfM546A79aM` | Same core scope; adds DeepSeek-V4, GPTQ |
| 11 | [Scaling laws](lectures/11-scaling-laws-details.md) (Tatsunori Hashimoto) | `OSYuUqGBQxw` | Scaling Laws II | `vTfEyOyzV9E` | PDF slides (`lecture_11.pdf`); **Muon**, StepFun HP laws, Kimi K2 |
| 12 | [Evaluation](lectures/12-evaluation.md) (Percy Liang) | `x-R5l2HsXqM` | Evaluation | `JpAxdTWQJxM` | Same core scope; adds TerminalBench, ARC-AGI-3 |
| 13 | [Data](lectures/13-data-curation.md) (Percy Liang) | `WePxmeXU1xg` | Data I — Sources and Datasets | `-qm0ln33G24` | Same core scope; adds CommonPile, Stack v2, lawsuits |
| 14 | [Data](lectures/14-data-processing.md) (Percy Liang) | `9Cd0THLS1t0` | Data II — Processing, Mixing, and **Synthetic Data** | `5sxHosTLPF8` | **Added Synthetic Data** (OpenThoughts, SWE-smith/Zero) |
| 15 | [Alignment — SFT/RLHF](lectures/15-alignment-sft-rlhf.md) (Tatsunori Hashimoto) | `Dfu7vC9jo4w` | **Mid-Training**, SFT, and RLHF | `2oH6PWPrYFo` | **Added Mid-Training** & agentic SFT |
| 16 | [Alignment — RL](lectures/16-alignment-rlvr.md) (Tatsunori Hashimoto) | `46f2QTDB08Q` | Post-Training and **RLVR** | `dIFAi87Ws4E` | Explicit **RLVR** framing, Qwen3-Coder-Next, verifier exploits |
| 17 | [Alignment — RL](lectures/17-alignment-policy-gradients.md) (Percy Liang) | `JdGFdViaOJk` | **Multimodal Models** | `26FtD08ZpOU` | **Replaces Policy Gradients with Multimodal Models** (CLIP/SigLIP/omni) |
| 18 | [Guest Lecture: Junyang Lin (Qwen)](lectures/19-guest-qwen-llama-status.md) | *(no public recording)* | [Guest Lecture: **Dan Fu** (Full-Stack Inference)](lectures/18-guest-dan-fu-inference-2026.md) | `9EEm4iMAF5s` | **Different guest speaker**; listed as L19 on the S2026 schedule |
| 19 | [Guest Lecture: Mike Lewis (Llama)](lectures/19-guest-qwen-llama-status.md) | *(no public recording)* | — | — | No 19th video in the Spring 2026 playlist |


---

## Helper Scripts & Execution Infrastructure Delta

Comparing the two official repos:

- **New helpers in Spring 2026 (2):**
  - `gpu_util.py`
  - `modal_execute.py`, which runs lectures on Modal instead of over SSH/Slurm
- **Retained/updated helpers:** `README.md`, `facts.py`, `lecture_util.py`, `references.py`.
- **Removed or consolidated from Spring 2025 (19 files):**
  - Lecture companions: `lecture_06_mlp.py`, `lecture_06_utils.py`, `lecture_08_utils.py`, `lecture_08_remote_execute.sh`
  - Remote/Slurm scripts: `remote_execute.sh`, `slurm_run.sh`, `slurm_script.sh`
  - Standalone CUDA/utility modules: `gelu.cu`, `reference.py`, `execute.py`, `execute_util.py`, `data.py`, `model_util.py`, `torch_util.py`, `arxiv_util.py`, `basic_util.py`, `file_util.py`, `sample.py`, `requirements.txt` (Spring 2026 uses `pyproject.toml` + `uv.lock`).

---

## Sources & References
- Official repos: [spring2025-lectures](https://github.com/stanford-cs336/spring2025-lectures), [lectures (Spring 2026)](https://github.com/stanford-cs336/lectures)
- Course sites: [Spring 2025](https://cs336.stanford.edu/spring2025/), [Spring 2026](https://cs336.stanford.edu/)
- Community notes: [Qihong Ruan](https://github.com/QihongRuan/stanford-cs336-notes), [narain1](https://github.com/narain1/stanford-cs336-2026-notes), [hqhq1025](https://github.com/hqhq1025/ai-course-notes)
