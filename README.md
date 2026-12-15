# Chunkwise-Recurrent Transformer (`yam_v3_cuda`)

Native, 100% JAX-free **PyTorch/CUDA + Triton** implementation and FLOPs-matched ablation study for **Chunkwise-Recurrent Post-Loop Global MQA** on the **Loom-YAM v3 (`K = 2`)** architecture — part of the modular synthesis line alongside [Yet_Another_Model](https://github.com/xiayicheng3-code/Yet_Another_Model) and [LoomPythia-2.8B-Splice](https://github.com/xiayicheng3-code/LoomPythia-2.8B-Splice).

- **Pretrained Checkpoints (Hugging Face):** [YichengXia/Chunkwise-Recurrent-Transformer-76M-E68M-A103M-N20B](https://huggingface.co/YichengXia/Chunkwise-Recurrent-Transformer-76M-E68M-A103M-N20B) (`control/` and `post_loop/` safetensors + pruned 16K BPE)

![Loom-YAM v3 K=2 Control vs Post-Loop MQA A/B](figures/yam_v3_k2_mqa_ab.png)

## Core Question

In a looped hybrid trunk (`Prologue B0 -> ExternalEngram@L02 -> (B1, B2, B3) × K=2 -> 4-layer Pure YOCO Coda`, `12` physical / `18` effective layers, `76.22M` params), when should the `6`-group Global MQA cache (`H_kv = 1`, `3.00 KiB/tok` BF16) be written for each `W = 256` chunk?

- **Control — First-Need MQA (`kv_write_after_exec_blocks = (0, 1, 2, 3, 6, 6)`):** Writes trunk MQA groups `g0..g3` immediately after Pass 1 (`exec 0..3`) and Coda groups `g4..g5` after the loop (`exec 6`).
- **Experiment — Post-Loop MQA (`kv_write_after_exec_blocks = (6, 6, 6, 6, 6, 6)`):** Writes all 6 MQA groups from the twice-refined post-loop `(x, M)` state (`exec 6`) and carries them chunk-by-chunk across `W = 256` boundaries.

Both arms have **exact parameter parity** (`76,224,832` total; `59,447,616` backbone; `16,777,216` untied `16,384`-vocab embed + SVD-512 `lm_head`) and **identical FLOPs**.

---

## Key Results (RTX PRO 6000 Blackwell 96 GB, `163.84M` Section-6 Tokens/Arm)

Both arms trained from identical initialization, seed (`42`), data order (`1,250` steps × `131,072` tok/step, Section-6 mix: FinePDFs-Edu 30% + ClimbMix 25% + Stack-v2-Edu 25% + FineMath-4+ 15% + Gutenberg 5% with exact 4-point `<EOS>` document isolation), frozen GPU-resident **Qwen4-35B-A3B Layer-2 NF4_g32 Engram** (`160M × 128`, `10.88 GB`) + FP16 donor embeddings, and stabilized **Muon (`2.0e-3`, `WD = 0.05`) + AdamW (`5.0e-4`)** WSD schedule (`5%` warmup, `15%` cosine cooldown to `0.01×`, `ffn_act_cap = 30.0`, zero spikes, final `grad_norm = 0.13`).

### 1. Paired Final Evaluation (`n = 512` Held-Out Windows = `1.05M` Tokens + `n = 64` T=2048 Passkey)

| Position Band / Probe | Control `(0,1,2,3,6,6)` | Post-Loop `(6,6,6,6,6,6)` | Paired Δ (`Post − Ctrl`) | Paired Two-Sided `t`-Test |
|---|---:|---:|---:|---:|
| **Local `t < 256` (SWA-256 negative control)** | `3.29069` | `3.29201` | `+0.00133 ± 0.00177` | `t = +0.75, p = 0.454` (null) |
| **All positions (`0–2048`)** | `2.99718` | **`2.99585`** | `-0.00133 ± 0.00068` | `t = -1.94, p = 0.053` |
| **Global MQA active (`t ≥ 256`)** | `2.95525` | **`2.95354`** | **`-0.00171 ± 0.00074`** | **`t = -2.31, p = 0.0215`** |
| **Long-range (`t ≥ 1024`)** | `2.92444` | **`2.92152`** | **`-0.00293 ± 0.00094`** | **`t = -3.11, p = 0.00196`** |
| **T=2048 Chunk-0 Passkey (`n = 64`)** | `84.4%` (`54/64`), **NLL `0.2274`** | `84.4%` (`54/64`), NLL `0.3087` | `0.0%` exact acc, `+0.0813` NLL | Exact accuracy tied |

**Takeaway:**
- The local `t < 256` band shows exact null parity (`p = 0.454`), while Post-Loop MQA delivers a **statistically significant, monotonically distance-growing gain** on `t ≥ 256` (`-1.71` millinats, `p = 0.0215`) and `t ≥ 1024` (`-2.93` millinats, `p = 0.00196`).
- On synthetic verbatim 5-digit passkey retrieval, exact accuracy ties at `84.4%`, while early-layer Control keys maintain sharper verbatim copy NLL (`0.227` vs. `0.309`), motivating a hybrid tap schedule such as `(0, 6, 6, 6, 6, 6)` or deeper `K = 3..4` looping.

### 2. Honest Hardware Throughput Tradeoff (`B = 64 × T = 2048 = 131,072 tok/step`)

Because Control's Pass-1 blocks can run layer-by-layer across full `T = 2048` without chunking (`M = 1`), we benchmarked a **native full-`T` (`M = 1`) Control** (`yam_v3_cuda/bench_native_control.py`) directly against **chunked `W = 256` (`M = 8`) Post-Loop** on the same RTX PRO 6000 Blackwell GPU:

| Stack / Layout | Batch (`131K` tok/step) | Steady Throughput | Step Time | Peak VRAM | Notes |
|---|---:|---:|---:|---:|---|
| Reference JAX-CUDA (`yam/loom_v3.py`, TPU-targeted) | `16 × 4` | `8,232 tok/s` | `15.92 s` | — | Unfused FP32 SDPA + nested `lax.scan` |
| PyTorch/CUDA + Triton eager (`YAM_FAST=1`) | `64 × 1` | `23,046 tok/s` | `5.69 s` | `69.9 GB` | Fused Triton attention/SSD/MWrite/PLE |
| **Native Full-`T` (`M = 1`) Control (compiled)** | **`64 × 1`** | **`40,003 tok/s`** | **`3.28 s`** | **`64.6 GB`** | Zero chunk loop; `1.07 GB` FP32 `M`-stream |
| **Chunked `W = 256` (`M = 8`) Post-Loop (compiled)** | **`64 × 1`** | **`42,007–44,276 tok/s`** | **`2.96–3.12 s`** | **`67.6 GB`** | **`0.952×` (`4.8%` faster) at `B=64` via 8× smaller L2 working set (`134 MB`)** |

*Caveat:* At large training batch `B = 64`, one `W = 256` chunk (`16,384` tokens) saturates Blackwell SMs while keeping the FP32 `M`-stream `8×` smaller in L2 cache (`134 MB` vs. `1.07 GB`), so chunk recurrence incurs **zero training slowdown**. At small-batch prefill (`B = 1–4`), native `M = 1` still has lower kernel launch overhead; single-token autoregressive decode is identical between both arms.

### 3. WSD + Muon Stability Finding
A short 160-step sweep initially preferred `muon_lr = 6.0e-3 / adamw_lr = 1.5e-3` (`val_ge256 = 3.8936`, `gn = 0.13`), but on a longer flat WSD plateau with `WD = 0.01` and `ffn_act_cap = 0.0`, FFN weights drifted into a cubic `SwiGLU` blowup at step `420` (`FFN rms = 140–167`, `max = 1,480`, `grad_norm = 7,537`). Switching to `muon_lr = 2.0e-3 / adamw_lr = 5.0e-4`, `muon_wd = 0.05`, and `ffn_act_cap = 30.0` kept `grad_norm` flat (`0.13–0.29`) through all `1,250` steps across both arms.

---

## Repository Layout

```text
yam_v3_cuda/
├── model.py                   # LoomYAMv3CUDAModel: FP32 dual streams (x, M), Depth-Scaled Sandwich Norm,
│                              #   Mamba-3 MIMO, External Engram @L02, 6-Group MQA, LSE sink, ReLU XSA+, YOCO Coda
├── attention_kernels.py       # Fused tiled Triton Joint-Softmax FlashAttention + YOCO Coda MQA (fwd + bwd)
├── ssd_kernels.py             # Batched Mamba-3 MIMO SSD with exact doc-boundary reset (fwd + bwd)
├── kernels.py                 # Fused Triton 16-head NF4_g32 PLE Engram gather-dequant + normalized MRead/MWrite
├── batched_muon.py            # Grouped 5-step BF16 Newton-Schulz Muon optimizer
├── chunked_loss.py            # Flat-token tiled exact linear Cross-Entropy
├── muon_and_data.py           # GPU-resident Qwen4 NF4 donor loader, RAM-preloaded memmap dataset, Muon+AdamW WSD
├── over_tokenizer.py          # Standalone ByteLevelBPE, OverTokenizer, NF4_g32 codebook, Qwen4 PLE hash
├── train_yam_v3_ab.py         # Unified LR sweep + FLOPs-matched Control vs Post-Loop A/B trainer + passkey probe
├── bench_native_control.py    # Native M=1 Control vs Chunked M=8 Post-Loop head-to-head throughput benchmark
├── benchmark_training.py      # Correctness-gated fixed-budget B16/B32/B64 benchmark harness
├── verify_cuda_stack.py       # Dual-arm eager-vs-fast gradient parity & chunk-0 invariance suite
├── test_attention_kernels.py  # Attention Triton kernel parity + offline SM120 PTX compile tests
├── test_ssd_kernels.py        # Mamba-3 SSD gradient + doc-isolation tests
├── test_memory_compile.py     # Offline SM120 compile test for fused PLE/MRead/MWrite kernels
└── run_cuda_pilot.sh          # Single-command GPU parity + throughput gate
scripts/
├── prep_qwen4_donor.py        # Free-CPU Qwen4-35B-A3B NF4_g32 Engram extraction + 8-core Section-6 pretokenization
└── plot_yam_v3_ab.py          # 3-panel A/B comparison figure generator (curves, deltas, paired t-test)
results/                       # Exact JSON summaries, paired n=512 t-test, LR sweep, throughput & JSONL curves
figures/                       # Publication PNG & SVG figures
```

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Free-CPU verification (zero GPU needed)
OMP_NUM_THREADS=2 python -m yam_v3_cuda.verify_cuda_stack --device cpu
python yam_v3_cuda/test_ssd_kernels.py --device cpu
python -m yam_v3_cuda.test_attention_kernels --device cpu

# 2. Extract frozen Qwen4-35B-A3B NF4_g32 Engram + pretokenize Section-6 splits on CPU
python -u scripts/prep_qwen4_donor.py --val-tokens 4194304 --train-tokens 320000000

# 3. GPU hardware parity & B16/B32/B64 benchmark (1x RTX PRO 6000 / H100)
sh yam_v3_cuda/run_cuda_pilot.sh

# 4. Run FLOPs-matched Control vs Post-Loop A/B
YAM_FAST=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -u -m yam_v3_cuda.train_yam_v3_ab --mode ab --run-name ab_control --arm control \
  --batch-size 64 --grad-accum 1 --total-steps 1250 --muon-lr 2e-3 --adamw-lr 5e-4 \
  --muon-wd 0.05 --ffn-act-cap 30.0 --run-passkey

YAM_FAST=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -u -m yam_v3_cuda.train_yam_v3_ab --mode ab --run-name ab_post_loop --arm post_loop \
  --batch-size 64 --grad-accum 1 --total-steps 1250 --muon-lr 2e-3 --adamw-lr 5e-4 \
  --muon-wd 0.05 --ffn-act-cap 30.0 --run-passkey

# 5. Native M=1 Control vs Chunked M=8 Post-Loop throughput comparison
YAM_FAST=1 python -u yam_v3_cuda/bench_native_control.py
```

---

## References

### Architecture & Implemented Components
- **LoomFormer (Dual-Stream Vector/Matrix Memory & Loom Attention):** Da Xiao, Qingye Meng, Shengping Li, Xingyuan Yuan, *"Rewirable Circuits in Transformers with Loom Attention"*, 2026 ([arXiv:2611.30634](https://arxiv.org/abs/2611.30634))
- **Mamba-3 (Exponential-Trapezoidal SSD, Complex RoPE State & MIMO):** Aakash Lahoti, Kevin Y. Li, Berlin Chen, Caitlin Wang, Aviv Bick, J. Zico Kolter, Tri Dao, Albert Gu, *"Mamba-3: Improved Sequence Modeling using State Space Principles"*, 2026 ([arXiv:2603.15569](https://arxiv.org/abs/2603.15569))
- **You Only Cache Once (YOCO Coda):** Yutao Sun, Li Dong, Yi Zhu, Shaohan Huang, Wenhui Wang, Shuming Ma, Quanlu Zhang, Jianyong Wang, Furu Wei, *"You Only Cache Once: Decoder-Decoder Architectures for Language Models"*, NeurIPS 2024 ([arXiv:2405.05254](https://arxiv.org/abs/2405.05254))
- **Cross-Layer Attention (CLA — Tied Coda KV Groups):** William Brandon et al., *"Reducing Transformer Key-Value Cache Size with Cross-Layer Attention"*, 2024 ([arXiv:2405.12981](https://arxiv.org/abs/2405.12981))
- **Exclusive Self Attention (XSA — Basis of One-Sided ReLU XSA+):** Shuangfei Zhai, *"Exclusive Self Attention"*, 2026 ([arXiv:2603.09078](https://arxiv.org/abs/2603.09078))
- **Engram (Conditional Memory via Scalable N-Gram Lookup):** Xin Cheng, Rui Tian, Wangding Zeng, Damai Dai, et al. (DeepSeek-AI & Peking University), *"Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models"*, 2026 ([arXiv:2601.07372](https://arxiv.org/abs/2601.07372))
- **Qwen4-35B-A3B (Donor Embeddings & Layer-2 PLE Engram Table):** Qwen Team, [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **Over-Tokenized Transformer (Decoupled Input/Output Vocabularies):** Hongzhi Huang, Defa Zhu, Banggu Wu, Yutao Zeng, Qiyang Min, Xun Zhou, *"Over-Tokenized Transformer: Vocabulary is Generally Worth Scaling"*, ICML 2025 ([arXiv:2501.16975](https://arxiv.org/abs/2501.16975))
- **Quark-150M (FP32 Depth-Scaled Sandwich Residual & LSE Attention Sink):** [`empero-ai/Quark-150M-128K-Base`](https://huggingface.co/empero-ai/Quark-150M-128K-Base)
- **Attention Sinks (StreamingLLM):** Guangxuan Xiao et al., *"Efficient Streaming Language Models with Attention Sinks"*, ICLR 2024 ([arXiv:2309.17453](https://arxiv.org/abs/2309.17453))
- **Causal Short KV Convolution:** Thinking Machines Lab, *"Inkling: Our Open-Weights Model"* ([blog](https://thinkingmachines.ai/news/introducing-inkling/))

### Related Work: Chunkwise-Recurrent, Deep-to-Shallow & Looped KV Architectures
- **Feedback Transformer:** Angela Fan et al., *"Addressing Some Limitations of Transformers with Feedback Memory"*, 2020 ([arXiv:2002.09402](https://arxiv.org/abs/2002.09402))
- **Block-Recurrent Transformers (§4.4 Block Feedback):** DeLesley Hutchins et al., *"Block-Recurrent Transformers"*, NeurIPS 2022 ([arXiv:2203.07852](https://arxiv.org/abs/2203.07852))
- **Layer-Condensed KV Cache (LCKV):** Haoyi Wu, Kewei Tu, *"Layer-Condensed KV Cache for Efficient Inference of Large Language Models"*, 2024 ([arXiv:2405.10637](https://arxiv.org/abs/2405.10637))
- **Universal YOCO (YOCO-U):** Yutao Sun, Li Dong, Tianzhu Ye, Shaohan Huang, Jianyong Wang, Furu Wei, *"Universal YOCO for Efficient Depth Scaling"*, 2026 ([arXiv:2604.01220](https://arxiv.org/abs/2604.01220))
- **The Recurrent Transformer:** Costin-Andrei Oncescu et al., *"The Recurrent Transformer: Greater Effective Depth and Efficient Decoding"*, 2026 ([arXiv:2604.21215](https://arxiv.org/abs/2604.21215))
- **Full-Bandwidth Transformer:** Xi Wang, Ziyang Cai, Zheng Zhan, et al., *"Full-Bandwidth Transformer"*, 2026 ([arXiv:2608.08888](https://arxiv.org/abs/2608.08888))
- **WhiteMatter (Cross-Layer KV Source Mixing):** Wenbo Zhang, Xiang Ren, *"WhiteMatter: All-to-All Cross-Layer Connections via KV Source Mixing"*, 2026 ([arXiv:2608.18486](https://arxiv.org/abs/2608.18486))
- **Recurrent Looped Transformer (RLT):** Yifan Zhang, Jichen Feng, Shihan Qin, et al., *"Recurrent Looped Transformer"*, 2026 ([arXiv:2610.07591](https://arxiv.org/abs/2610.07591))
- **LSTM-Style Looped Transformers with Shared KV Caches:** Andreas Kirsch, *"LSTM-Style Looped Transformers with Shared KV Caches"*, 2026 ([arXiv:2610.33360](https://arxiv.org/abs/2610.33360))
- **Looped Causal Encoder-Decoder (Looped CED — Joint SWA+Global Softmax & Last-Round KV Sharing):** Jiaqi Leng, Minshen Zhang, Zhaofeng Sun, Yu-Yang Qian, Peng Zhao, Hao Zhang, *"Looping Deeper Without Growing the KV Cache: Recurrent Depth for Causal Encoder-Decoders"*, 2026 ([arXiv:2611.13378](https://arxiv.org/abs/2611.13378))
- **Mixture-of-Loops Transformer (MoLT):** Lianghui Zhu, Shijie Wang, Xinggang Wang, et al., *"Mixture-of-Loops Transformer"*, 2026 ([arXiv:2611.34923](https://arxiv.org/abs/2611.34923))
- **MiMiMo (Scaling Looped Language Models):** Xiaomi MiMo Team, *"Scaling Looped Language Models: Regularization and Efficiency in Depth"*, 2026 ([arXiv:2612.13385](https://arxiv.org/abs/2612.13385))

### Optimization, Kernels, Quantization, Evaluation & Data
- **Muon Optimizer (Newton-Schulz Orthogonalization & Consistent RMS Scaling):** Keller Jordan et al., *"Muon: An optimizer for hidden layers in neural networks"*, 2024 ([blog](https://kellerjordan.github.io/posts/muon/)); Jingyuan Liu et al. (Moonshot AI), *"Muon is Scalable for LLM Training"*, 2025 ([arXiv:2502.16982](https://arxiv.org/abs/2502.16982))
- **Warmup-Stable-Decay (WSD) Schedule:** Shengding Hu et al., *"MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies"*, 2024 ([arXiv:2404.06395](https://arxiv.org/abs/2404.06395))
- **FlashAttention-2 (Tiled Online-Softmax Attention):** Tri Dao, *"FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"*, ICLR 2024 ([arXiv:2307.08691](https://arxiv.org/abs/2307.08691))
- **NF4 Quantization (QLoRA):** Tim Dettmers et al., *"QLoRA: Efficient Finetuning of Quantized LLMs"*, NeurIPS 2023 ([arXiv:2305.14314](https://arxiv.org/abs/2305.14314))
- **Passkey Retrieval Probe (Landmark Attention):** Amirkeivan Mohtashami, Martin Jaggi, *"Landmark Attention: Random-Access Infinite Context Length for Transformers"*, NeurIPS 2023 ([arXiv:2305.16300](https://arxiv.org/abs/2305.16300))
- **Section-6 Pretraining Datasets:** **FinePDFs** ([HuggingFaceFW blog](https://huggingface.co/spaces/HuggingFaceFW/FinePDFsBlog)); **ClimbMix** — Shizhe Diao et al., *"Nemotron-CLIMB: CLustering-based Iterative Data Mixture Bootstrapping for Language Model Pre-training"*, 2025 ([arXiv:2504.13161](https://arxiv.org/abs/2504.13161)); **The Common Pile v0.1** (`stackv2_edu_filtered`, `project_gutenberg_filtered`) — Nikhil Kandpal et al., 2025 ([arXiv:2506.05209](https://arxiv.org/abs/2506.05209)); **FineMath** — Loubna Ben Allal et al., *"SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model"*, 2025 ([arXiv:2502.02737](https://arxiv.org/abs/2502.02737))

## License

Apache-2.0. Built in collaboration with [Yet_Another_Model](https://github.com/xiayicheng3-code/Yet_Another_Model).
