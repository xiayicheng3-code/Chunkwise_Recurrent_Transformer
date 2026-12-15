"""Native full-T (M=1, zero chunk-256 loop) Control throughput benchmark for honest Pareto reporting.

Measures the true wall-clock throughput of a standard non-chunked Control layout on the EXACT same
76.22M Loom-YAM v3 K=2 architecture (same Mamba-3 MIMO, SwiGLU FFNs, Loom M-stream, External Engram,
6-group Global MQA, LSE sink, ReLU XSA+, 4-layer YOCO Coda, GPU NF4 Engram, and Muon+AdamW at
B=64 x T=2048 = 131,072 tok/step) where Pass 1 blocks write MQA in-place and execute full-T=2048
layer-by-layer (M=1, zero 8-chunk recurrence overhead) vs. chunked M=8 Post-Loop MQA.

Records the measured throughput directly into Qualia table `yam-v3-cuda-throughput`.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint as grad_checkpoint

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import yam_v3_cuda.model as M  # noqa: E402
from yam_v3_cuda.attention_kernels import yoco_attention  # noqa: E402
from yam_v3_cuda.chunked_loss import linear_ce  # noqa: E402
from yam_v3_cuda.model import (  # noqa: E402
    LoomYAMv3CUDAModel,
    Mamba3State,
    apply_attn_xsa,
    apply_partial_rope,
    build_v3_k2_cuda_config,
    causal_conv1d_short_doc,
    depth_scaled_m_update,
    depth_scaled_x_update,
    make_doc_ids_and_positions,
    normalized_mread,
)
from yam_v3_cuda.muon_and_data import (  # noqa: E402
    MuonAdamWOptimizer,
    PretokBinDataset,
    TorchGPUDonorTables,
)
from yam_v3_cuda.train_yam_v3_ab import DONOR_DIR, LOG_DIR, _compile_leaf_modules  # noqa: E402


def _run_native_full_t_block(
    core, ctrl, writer_if_pass1, x_f32, m_f32, doc_ids, doc_pos, write_idx_start,
    k_glob_in, v_glob_in, cfg, dtype,
):
  """Run ONE 2-layer Trunk Block across ALL T=2048 tokens in parallel (M=1, zero chunk loop!)."""
  bsz, t_len, _ = x_f32.shape
  hq, hkv, dh = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
  eps = cfg.rms_norm_eps
  device = x_f32.device
  k_pad = max(cfg.kv_conv_kernel - 1, 0)
  prev_doc_id = torch.full((bsz,), -1, dtype=torch.int32, device=device)
  prev_conv_doc = torch.full((bsz, k_pad), -1, dtype=torch.int32, device=device)
  zero_m_last = torch.zeros((bsz, cfg.loom_d_k, dh), dtype=torch.float32, device=device)
  zero_mamba = Mamba3State(
      ssm_state=torch.zeros((bsz, cfg.mamba3_nheads, cfg.mamba3_d_state, cfg.mamba3_headdim), dtype=torch.float32, device=device),
      angle_state=torch.zeros((bsz, cfg.mamba3_nheads, cfg.mamba3_num_rope_angles), dtype=torch.float32, device=device),
      k_state=torch.zeros((bsz, cfg.mamba3_mimo_rank, cfg.mamba3_nheads, cfg.mamba3_d_state), dtype=dtype, device=device),
      v_state=torch.zeros((bsz, cfg.mamba3_nheads, cfg.mamba3_headdim), dtype=dtype, device=device),
  )

  # --- Layer 0: Full-T MShift + Full-T Mamba-3 MIMO + FFN ---
  x_n0 = core.mamba_norm(x_f32.to(dtype))
  if cfg.loom_mshift_at_block_start:
    m_f32, _ = ctrl.mshift(m_f32, x_n0, zero_m_last, doc_ids, prev_doc_id)
  y_mamba, _ = core.mamba.forward_chunk_doc(x_n0, zero_mamba, doc_ids, prev_doc_id)
  m_heads = core.m_head_proj(y_mamba).view(bsz, t_len, cfg.mamba3_nheads, dh)
  wk_m = ctrl.mamba_ports(x_n0)
  x_f32 = depth_scaled_x_update(x_f32, y_mamba, ctrl.post_mamba_x, write_idx_start, eps)
  m_f32 = depth_scaled_m_update(m_f32, wk_m, m_heads, ctrl.post_mamba_m, write_idx_start, eps)

  dx_mf, mv_mf = core.mamba_ffn(x_f32, dtype)
  wk_mf = ctrl.mamba_ffn_ports(x_f32.to(dtype))
  x_f32 = depth_scaled_x_update(x_f32, dx_mf, ctrl.post_mffn_x, write_idx_start + 1, eps)
  m_f32 = depth_scaled_m_update(m_f32, wk_mf, mv_mf, ctrl.post_mffn_m, write_idx_start + 1, eps)

  # --- Layer 1: Full-T Global MQA (native causal write-then-read on Pass 1, or reuse Pass-1 KV on Pass 2!) ---
  if writer_if_pass1 is not None:
    zero_gck = torch.zeros((bsz, k_pad, cfg.n_global_kv_heads, dh), dtype=dtype, device=device)
    zero_gcv = torch.zeros((bsz, k_pad, cfg.n_global_kv_heads, dh), dtype=dtype, device=device)
    k_glob, v_glob, _, _ = writer_if_pass1(x_f32, m_f32, doc_pos, doc_ids, zero_gck, zero_gcv, prev_conv_doc, dtype)
  else:
    k_glob, v_glob = k_glob_in, v_glob_in

  x_n1 = core.attn_norm(x_f32.to(dtype))
  all_ports = ctrl.attn_ports(x_n1)
  n_read = 2 * hq + 2 * hkv
  reads = normalized_mread(m_f32, all_ports[:, :, :n_read, :], dtype, eps)
  write_keys = all_ports[:, :, n_read:, :]
  q_m = reads[:, :, :hq, :]
  v_m = reads[:, :, hq + hkv : hq + 2 * hkv, :]
  o_bypass = reads[:, :, hq + 2 * hkv :, :]

  g_q = (2.0 * torch.sigmoid(core.q_m_scale_logit)).to(dtype).view(1, 1, hq, dh)
  q = g_q * q_m + core.w_q_ctrl(x_n1).view(bsz, t_len, hq, dh)
  q = apply_partial_rope(core.q_norm(q), doc_pos, cfg.rope_fraction, cfg.rope_theta)
  # Full-T fused Triton causal MQA FlashAttention (exact LSE sink + doc isolation, M=1 zero chunk loop!)
  attn_h = yoco_attention(q.transpose(1, 2), k_glob, v_glob, doc_ids, core.attn_sink)
  # Also keep local convs touched so gradient/param graph matches Control 100%
  zero_ck = torch.zeros((bsz, k_pad, hkv, dh), dtype=dtype, device=device)
  v_loc, _ = causal_conv1d_short_doc(v_m, core.conv_v_loc, zero_ck, doc_ids, prev_conv_doc)
  attn_h = apply_attn_xsa(attn_h, v_loc.transpose(1, 2), cfg.attn_xsa_mode, eps)

  g_sig = torch.sigmoid(core.w_gate(x_n1).float()).unsqueeze(-1)
  o_heads = (attn_h.transpose(1, 2).float() * g_sig + o_bypass.float()).to(dtype)
  dx_a = core.w_o(o_heads.reshape(bsz, t_len, hq * dh))
  x_f32 = depth_scaled_x_update(x_f32, dx_a, ctrl.post_attn_x, write_idx_start + 2, eps)
  m_f32 = depth_scaled_m_update(m_f32, write_keys, o_heads, ctrl.post_attn_m, write_idx_start + 2, eps)

  dx_af, mv_af = core.attn_ffn(x_f32, dtype)
  wk_af = ctrl.attn_ffn_ports(x_f32.to(dtype))
  x_f32 = depth_scaled_x_update(x_f32, dx_af, ctrl.post_affn_x, write_idx_start + 3, eps)
  m_f32 = depth_scaled_m_update(m_f32, wk_af, mv_af, ctrl.post_affn_m, write_idx_start + 3, eps)
  return x_f32, m_f32, k_glob, v_glob


def forward_native_full_t_control(model: LoomYAMv3CUDAModel, input_ids, targets, engram_23, donor_embed):
  cfg = model.cfg
  bsz, t_len = input_ids.shape
  device = input_ids.device
  dtype = torch.bfloat16
  k_pad = max(cfg.kv_conv_kernel - 1, 0)
  e_pad = max(cfg.external_engram_conv_kernel - 1, 0)
  prev_conv_doc = torch.full((bsz, k_pad), -1, dtype=torch.int32, device=device)
  prev_eng_doc = torch.full((bsz, e_pad), -1, dtype=torch.int32, device=device)

  with torch.amp.autocast("cuda", dtype=dtype):
    doc_ids, doc_pos = make_doc_ids_and_positions(input_ids, cfg.eos_token_id)
    tok_emb = model.tok_emb(input_ids).to(dtype)
    if cfg.donor_embed_dim > 0 and donor_embed is not None:
      tok_emb = tok_emb + model.donor_proj(model.donor_norm(donor_embed.to(dtype)))

    x_f32 = model.emb_norm(tok_emb).float()
    m_raw = model.m_init_proj(tok_emb).view(bsz, t_len, cfg.loom_d_k, cfg.head_dim).float()
    m_f32 = m_raw * torch.rsqrt(m_raw.square().mean(dim=(-2, -1), keepdim=True) + cfg.rms_norm_eps) * model.m_init_scale.view(1, 1, 1, cfg.head_dim)

    k_globs: list[torch.Tensor | None] = [None] * cfg.n_global_kv_groups
    v_globs: list[torch.Tensor | None] = [None] * cfg.n_global_kv_groups
    e23 = engram_23.to(dtype)
    e2 = e23[..., : cfg.external_engram_dim_2]

    for e_idx in range(cfg.n_exec_trunk_blocks):
      phys_b = cfg.trunk_block_schedule[e_idx]
      kv_g = cfg.trunk_kv_group_of_block[phys_b]
      w_start = 2 + 4 * e_idx
      core = model.trunk_cores[phys_b]
      ctrl = model.exec_ctrls[e_idx]
      # First-need: write g0..g3 on exec 0..3; reuse on exec 4..6!
      is_first = (k_globs[kv_g] is None)
      writer = model.glob_kv_writers[kv_g] if is_first else None

      x_f32, m_f32, kg, vg = grad_checkpoint(
          lambda xi, mi, kgi, vgi, _co=core, _ct=ctrl, _wr=writer, _ws=w_start: _run_native_full_t_block(
              _co, _ct, _wr, xi, mi, doc_ids, doc_pos, _ws, kgi, vgi, cfg, dtype
          ),
          x_f32, m_f32, k_globs[kv_g], v_globs[kv_g],
          use_reentrant=False,
      )
      if is_first:
        k_globs[kv_g], v_globs[kv_g] = kg, vg

      if e_idx == cfg.external_engram_after_exec_block:
        zero_ec = torch.zeros((bsz, e_pad, cfg.d_model), dtype=dtype, device=device)
        x_f32, m_f32, _ = model.ext_engram(x_f32, m_f32, e23, e2, zero_ec, doc_ids, prev_eng_doc, dtype)

    # Write Coda groups g4, g5 after exec 6
    zero_gck = torch.zeros((bsz, k_pad, cfg.n_global_kv_heads, cfg.head_dim), dtype=dtype, device=device)
    zero_gcv = torch.zeros((bsz, k_pad, cfg.n_global_kv_heads, cfg.head_dim), dtype=dtype, device=device)
    for g in (4, 5):
      k_globs[g], v_globs[g], _, _ = model.glob_kv_writers[g](x_f32, m_f32, doc_pos, doc_ids, zero_gck, zero_gcv, prev_conv_doc, dtype)

    base_wi = 2 + 4 * cfg.n_exec_trunk_blocks
    for i, coda_layer in enumerate(model.coda_layers):
      g_i = cfg.coda_kv_group_of_layer[i]
      wi = base_wi + 2 * i
      x_f32, m_f32 = grad_checkpoint(
          lambda xi, mi, ki, vi, _l=coda_layer, _wi=wi: _l(xi, mi, ki, vi, doc_pos, doc_ids, _wi, dtype),
          x_f32, m_f32, k_globs[g_i], v_globs[g_i],
          use_reentrant=False,
      )
    hidden = model.final_norm(x_f32.to(dtype))
    valid = (input_ids != cfg.eos_token_id) if cfg.eos_token_id is not None else torch.ones_like(input_ids, dtype=torch.bool)
    return linear_ce(hidden, model._lm_weight(hidden.dtype), targets, valid, 4096)


def main():
  torch.backends.cuda.matmul.allow_tf32 = True
  torch.backends.cudnn.allow_tf32 = True
  torch.set_float32_matmul_precision("high")
  dev = torch.device("cuda")
  donor = TorchGPUDonorTables(DONOR_DIR, dev)
  ds = PretokBinDataset(DONOR_DIR, "train", seq_len=2048, preload_ram=True)
  perm = np.random.default_rng(42).permutation(ds.n_windows)

  results = []
  for label, mode in [
      ("native_control_m1_compiled", "native_m1"),
      ("chunked_post_loop_m8_compiled", "chunked_m8"),
  ]:
    torch.cuda.reset_peak_memory_stats(dev)
    arm = "control" if mode == "native_m1" else "post_loop"
    cfg = build_v3_k2_cuda_config(arm, eos_token_id=donor.eos_id, d_ff=1280)
    m = LoomYAMv3CUDAModel(cfg).to(dev)
    m.load_svd_lm_head(donor.load_lm_head_svd())
    _compile_leaf_modules(m)
    opt = MuonAdamWOptimizer(m, muon_lr=6e-3, adamw_lr=1.5e-3, weight_decay=0.01, total_steps=100)

    # 2 warmup/compile steps + 5 timed steady steps at B=64 x T=2048 = 131,072 tok/step
    step_times = []
    for s in range(7):
      w_ids = perm[s * 64 : (s + 1) * 64]
      xb, yb, u0, u1, u2 = ds.get_windows_torch(w_ids, dev)
      torch.cuda.synchronize()
      t0 = time.perf_counter()
      de, e23 = donor.gather_batch(u0, u1, u2)
      opt.zero_grad()
      if mode == "native_m1":
        loss = forward_native_full_t_control(m, xb, yb, e23, de)
      else:
        loss = m(xb, targets=yb, engram_23=e23, donor_embed=de)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
      opt.step()
      torch.cuda.synchronize()
      dt = time.perf_counter() - t0
      if s >= 2:
        step_times.append(dt)
      print(f"[{label}] step={s+1} dt={dt:.3f}s ({131072/dt:,.0f} tok/s) loss={loss.item():.4f}", flush=True)

    mean_dt = float(np.mean(step_times))
    tok_s = 131072.0 / mean_dt
    vram = float(torch.cuda.max_memory_allocated(dev) / 1e9)
    rec = {
        "approach": label,
        "b_mb": 64,
        "grad_accum": 1,
        "tok_s": round(tok_s, 1),
        "peak_vram_gb": round(vram, 2),
        "n_steps": len(step_times),
        "tokens_per_step": 131072,
    }
    results.append(rec)
    del m, opt
    torch.cuda.empty_cache()

  ratio = results[0]["tok_s"] / results[1]["tok_s"]
  overhead_pct = (results[0]["tok_s"] / results[1]["tok_s"] - 1.0) * 100.0
  print(
      f"\n=== HONEST TRADEOFF SUMMARY ===\n"
      f"  Native M=1 Control  : {results[0]['tok_s']:,.0f} tok/s ({131072/results[0]['tok_s']:.2f} s/step, {results[0]['peak_vram_gb']:.1f} GB)\n"
      f"  Chunked M=8 PostLoop: {results[1]['tok_s']:,.0f} tok/s ({131072/results[1]['tok_s']:.2f} s/step, {results[1]['peak_vram_gb']:.1f} GB)\n"
      f"  Slowdown ratio      : {ratio:.3f}x (+{overhead_pct:.1f}% step time for Post-Loop M=8 chunk recurrence)\n",
      flush=True,
  )
  (LOG_DIR / "native_vs_chunked_throughput.json").write_text(json.dumps({"rows": results, "slowdown_ratio": round(ratio, 4)}, indent=2))

  import qualia

  async def _write():
    tbl = qualia.table("yam-v3-cuda-throughput", title="Loom-YAM v3 CUDA throughput (fixed 131,072 tok/step)")
    rc = await tbl.write(results, row_ids=[f"{r['approach']}_b64" for r in results])
    print("[Qualia table yam-v3-cuda-throughput]", rc.get("table_id") or rc.get("claim_id"), flush=True)

  asyncio.run(_write())


if __name__ == "__main__":
  main()
