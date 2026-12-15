# Loom-YAM v3 CUDA pilot

Run from the workspace root. The software fast path is opt-in via `YAM_FAST=1`. Installing the package or importing the main model does not start a CUDA job. Production CUDA speed, VRAM and ten-step stability are unverified until the hardware pilot succeeds. A CPU test or an offline SM120 binary is not a GPU measurement.

## Free preflight

```sh
OMP_NUM_THREADS=2 python -m yam_v3_cuda.verify_cuda_stack --device cpu
python yam_v3_cuda/test_ssd_kernels.py --device cpu
python -m yam_v3_cuda.test_attention_kernels --device cpu
python -m yam_v3_cuda.test_attention_kernels --compile-sm 120
python -m yam_v3_cuda.test_memory_compile --sm 120
```

The CPU model fixture has two 16-token chunks, width 32, all seven execution blocks and both tap schedules. It uses real Section-6 inputs and donor values with deliberate EOS positions to exercise local, global and checkpoint recomputation paths. Each arm must match its own eager loss and gradients, and both arms must have identical parameter counts and chunk-zero logits. Their later logits can legitimately differ because the tapped states differ.

## Hardware gate and time box

On an approved RTX PRO 6000 SM120, use one process at a time. Set `YAM_BENCH_TASK_ID` to the active benchmark task if its output slots should be bound. Run the following command **once per cohort**; row IDs are fixed per approach and batch size, so don't duplicate an already recorded observation. If a previous attempt wrote some observations, recover them and select only outstanding batches via `--batches` or plan a distinct run.

```sh
timeout 1150s sh yam_v3_cuda/run_cuda_pilot.sh
```

The outer timeout is a hard run deadline. The inner benchmark checks its remaining time before each subsequent update. GPU initialization, transfer and warmup are excluded from the reported throughput but count toward the time allowance. Idle charges after the run are separate; stop the node if no follow-up needs it. A shell timeout can leave partial step logs, which are not eligible for promotion.

The harness gates attention (including query/key/value/sink gradients), Mamba SSD and state derivatives, PLE lookups, normalized matrix read/write, Muon and chunked CE before training. Training uses the SVD-initialized LM head, FP32 master weights, BF16 matrix products, exact gradient accumulation weighted by valid (non-EOS-input) targets, and per-block activation checkpointing. The eager-plus-Triton path avoids compiling a giant unrolled training graph. Fullgraph compilation of the entire model and alternative checkpoint policies have not been validated for throughput.

Each candidate uses the same seed, windows, optimizer, and 131,072 **input** tokens/update (64 sequences × 2,048). B16/B32/B64 use accumulation 4/2/1. Throughput counts input tokens (including masked EOS positions) and includes the host data loader, gather, forward, backward, clipping, and optimizer; only complete synchronized intervals after the warmup are eligible. VRAM is `max_memory_allocated / 1e9`, including the resident donor tables but excluding allocator reserves and driver memory. Forward/backward device event timings are diagnostics. OOMs are saved separately. A complete ten-step run at the winning batch size must produce finite loss/gradients and a lower mean final-three loss than initial-three before promotion. Lack of a full run is not a speed of zero.

Artifacts are in `yam_v3_ab/logs/cuda-training-benchmark/`. `winning-config.json` is written only after promotion. The canonical aggregate table is `yam-v3-cuda-throughput`; step measurements go to `yam-v3-cuda-training-pilot`. To launch a separately authorized LR sweep after passing this gate, use `YAM_FAST=1 python -m yam_v3_cuda.train_yam_v3_ab --mode bench_sweep --no-compile`. Do not launch the sweep without checking measured cost against the remaining budget.
