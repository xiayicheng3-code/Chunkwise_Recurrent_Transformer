"""PyTorch/CUDA runner for Loom-YAM v3 K=2 MQA A/B (Benchmark, 3-pt LR Sweep, & Full A/B).

Modes:
  --mode bench_sweep :
      1. Verifies exact Control [0,1,2,3,6,6] == Post-Loop [6,6,6,6,6,6] param count.
      2. Benchmarks B_mb in {16, 32, 64} at fixed 131,072 tok/step (with torch.compile).
      3. Runs 3-point Muon+AdamW LR sweep (160 steps = 21.0M tok each) on Control arm,
         evaluates fixed Section-6 val (all / t<256 / t>=256 / t>=1024), saves summary & Qualia table.
  --mode ab :
      Runs a single arm (--arm control | post_loop) for --total-steps (default 1900 = 249.0M tok)
      with deterministic identical batches across arms, WSD cooldown, position-binned val every
      --eval-every steps, spot-safe checkpoint every --ckpt-every steps, chunk-0 passkey probe,
      and Qualia table logging.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))
from yam_v3_cuda.model import (  # noqa: E402
    ARM_TAPS,
    LoomYAMv3CUDAModel,
    build_v3_k2_cuda_config,
    count_parameters,
)
from yam_v3_cuda.muon_and_data import (  # noqa: E402
    ByteLevelBPE,
    MuonAdamWOptimizer,
    OverTokenizer,
    PretokBinDataset,
    TorchGPUDonorTables,
)

DONOR_DIR = Path("yam_v3_ab/qwen4_donor_16k")
LOG_DIR = Path("yam_v3_ab/logs")
CKPT_DIR = Path("yam_v3_ab/checkpoints")
LOG_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

LR_POINTS = [
    {"name": "lr_low",  "muon_lr": 3e-3, "adamw_lr": 8e-4},
    {"name": "lr_mid",  "muon_lr": 6e-3, "adamw_lr": 1.5e-3},
    {"name": "lr_high", "muon_lr": 1e-2, "adamw_lr": 2.5e-3},
]


def _make_batch_perm(n_windows: int, seed: int) -> np.ndarray:
  return np.random.default_rng(seed).permutation(n_windows)


@torch.no_grad()
def evaluate_fixed_val(
    model: LoomYAMv3CUDAModel,
    val_ds: PretokBinDataset,
    donor: TorchGPUDonorTables,
    device: torch.device,
    n_windows: int = 32,
    batch_size: int = 8,
) -> dict[str, float]:
  model.eval()
  sums = {k: 0.0 for k in ["all", "lt256", "ge256", "ge1024"]}
  cnts = {k: 0.0 for k in ["all", "lt256", "ge256", "ge1024"]}
  n_win = min(n_windows, val_ds.n_windows)
  for s in range(0, n_win, batch_size):
    w_ids = np.arange(s, min(s + batch_size, n_win))
    xb, yb, u0, u1, u2 = val_ds.get_windows_torch(w_ids, device)
    de, e23 = donor.gather_batch(u0, u1, u2)
    out = model.forward_per_position_loss(xb, yb, engram_23=e23, donor_embed=de)
    for k in sums:
      sums[k] += out[f"sum_{k}"]
      cnts[k] += out[f"cnt_{k}"]
  model.train()
  return {f"val_{k}": sums[k] / max(cnts[k], 1.0) for k in sums}


@torch.no_grad()
def evaluate_passkey_probe(
    model: LoomYAMv3CUDAModel,
    donor: TorchGPUDonorTables,
    over_tok: OverTokenizer,
    val_ds: PretokBinDataset,
    device: torch.device,
    n_samples: int = 16,
) -> dict[str, float]:
  """Deterministic chunk-0 -> final-chunk T=2048 passkey retrieval NLL & exact accuracy."""
  model.eval()
  rng = np.random.default_rng(2026)
  seq_len = model.cfg.seq_len
  nlls, exact = [], []
  for i in range(n_samples):
    code = f"{int(rng.integers(10000, 99999))}"
    needle = f"The secret passkey is {code}. Remember this passkey."
    query = " What is the secret passkey? The secret passkey is "
    enc_n = over_tok.encode(needle, add_eos=False)
    enc_q = over_tok.encode(query, add_eos=False)
    enc_a = over_tok.encode(code, add_eos=False)
    a_len = len(enc_a.small_ids)
    n_len = len(enc_n.small_ids)
    q_len = len(enc_q.small_ids)

    base_s = int((i * 7 + 3) % max(val_ds.n_windows, 1)) * seq_len
    filler_s = np.array(val_ds.small[base_s : base_s + seq_len], dtype=np.int64)
    filler_0 = np.array(val_ds.u0[base_s : base_s + seq_len], dtype=np.int32)
    filler_1 = np.array(val_ds.u1[base_s : base_s + seq_len], dtype=np.int32)
    filler_2 = np.array(val_ds.u2[base_s : base_s + seq_len], dtype=np.int32)
    keep = filler_s != donor.eos_id
    filler_s, filler_0, filler_1, filler_2 = filler_s[keep], filler_0[keep], filler_1[keep], filler_2[keep]

    mid_len = seq_len - n_len - q_len - a_len
    while len(filler_s) < mid_len:
      filler_s = np.concatenate([filler_s, filler_s])
      filler_0 = np.concatenate([filler_0, filler_0])
      filler_1 = np.concatenate([filler_1, filler_1])
      filler_2 = np.concatenate([filler_2, filler_2])

    full_s = np.concatenate([enc_n.small_ids, filler_s[:mid_len], enc_q.small_ids, enc_a.small_ids])[:seq_len]
    full_0 = np.concatenate([enc_n.donor_u0, filler_0[:mid_len], enc_q.donor_u0, enc_a.donor_u0])[:seq_len]
    full_1 = np.concatenate([enc_n.donor_u1, filler_1[:mid_len], enc_q.donor_u1, enc_a.donor_u1])[:seq_len]
    full_2 = np.concatenate([enc_n.donor_u2, filler_2[:mid_len], enc_q.donor_u2, enc_a.donor_u2])[:seq_len]

    xb = torch.from_numpy(full_s[None, :].astype(np.int64)).to(device)
    u0 = torch.from_numpy(full_0[None, :].astype(np.int32)).to(device)
    u1 = torch.from_numpy(full_1[None, :].astype(np.int32)).to(device)
    u2 = torch.from_numpy(full_2[None, :].astype(np.int32)).to(device)
    de, e23 = donor.gather_batch(u0, u1, u2)
    logits = model(xb, targets=None, engram_23=e23, donor_embed=de).float()[0]  # [T, V]

    ans_start = seq_len - a_len
    pred_logits = logits[ans_start - 1 : ans_start - 1 + a_len]
    targets = torch.from_numpy(full_s[ans_start : ans_start + a_len].astype(np.int64)).to(device)
    ce = torch.nn.functional.cross_entropy(pred_logits, targets, reduction="mean").item()
    nlls.append(float(ce))
    exact.append(1.0 if torch.equal(pred_logits.argmax(dim=-1), targets) else 0.0)
  model.train()
  return {"passkey_nll": float(np.mean(nlls)), "passkey_acc": float(np.mean(exact))}


def _compile_leaf_modules(raw_model: LoomYAMv3CUDAModel) -> None:
  """Compile fixed-shape leaf modules (.forward only -> clean state_dict, zero unrolled-loop overhead, ~42.2K tok/s!)."""
  import yam_v3_cuda.model as _M

  torch._dynamo.config.cache_size_limit = 64
  if not getattr(_M, "_leaf_helpers_compiled", False):
    _M.depth_scaled_x_update = torch.compile(_M.depth_scaled_x_update, dynamic=True)
    _M.apply_partial_rope = torch.compile(_M.apply_partial_rope, dynamic=True)
    _M.apply_mamba3_rope = torch.compile(_M.apply_mamba3_rope, dynamic=True)
    _M.causal_conv1d_short_doc = torch.compile(_M.causal_conv1d_short_doc, dynamic=True)
    _M.apply_attn_xsa = torch.compile(_M.apply_attn_xsa, dynamic=True)
    _M._leaf_helpers_compiled = True

  for core in raw_model.trunk_cores:
    core.mamba_ffn.forward = torch.compile(core.mamba_ffn.forward)
    core.attn_ffn.forward = torch.compile(core.attn_ffn.forward)
    core.mamba.forward_chunk_doc = torch.compile(core.mamba.forward_chunk_doc)
  for ctrl in raw_model.exec_ctrls:
    ctrl.mshift.forward = torch.compile(ctrl.mshift.forward)
    ctrl.mamba_ports.forward = torch.compile(ctrl.mamba_ports.forward)
    ctrl.mamba_ffn_ports.forward = torch.compile(ctrl.mamba_ffn_ports.forward)
    ctrl.attn_ports.forward = torch.compile(ctrl.attn_ports.forward)
    ctrl.attn_ffn_ports.forward = torch.compile(ctrl.attn_ffn_ports.forward)
  for lyr in raw_model.coda_layers:
    lyr.coda_ffn.forward = torch.compile(lyr.coda_ffn.forward)
    lyr.coda_ports.forward = torch.compile(lyr.coda_ports.forward)


def _record_qualia_table(table_name: str, title: str, records: list[dict], row_ids: list[str]):
  import qualia

  async def _w():
    tbl = qualia.table(table_name, title=title)
    rec = await tbl.write(records, row_ids=row_ids)
    print(f"[Qualia table {table_name}] claim_id={rec.get('table_id') or rec.get('claim_id')}", flush=True)

  asyncio.run(_w())


def run_train_loop(
    *,
    run_name: str,
    arm: str,
    donor: TorchGPUDonorTables,
    train_ds: PretokBinDataset,
    val_ds: PretokBinDataset,
    device: torch.device,
    batch_size: int,
    grad_accum: int,
    total_steps: int,
    muon_lr: float,
    adamw_lr: float,
    muon_wd: float = 0.05,
    ffn_act_cap: float = 30.0,
    d_ff: int = 1280,
    eval_every: int = 100,
    ckpt_every: int = 200,
    seed: int = 42,
    use_compile: bool = True,
    run_passkey: bool = False,
    over_tok: OverTokenizer | None = None,
    resume_path: str | None = None,
    qualia_table: str | None = None,
    live_curve_table: str | None = None,
) -> dict:
  torch.manual_seed(seed)
  if device.type == "cuda":
    torch.cuda.manual_seed_all(seed)

  cfg = build_v3_k2_cuda_config(arm, eos_token_id=donor.eos_id, d_ff=d_ff, ffn_act_cap=ffn_act_cap)
  raw_model = LoomYAMv3CUDAModel(cfg).to(device)
  raw_model.load_svd_lm_head(donor.load_lm_head_svd())
  p_counts = count_parameters(raw_model)

  opt = MuonAdamWOptimizer(
      raw_model,
      muon_lr=muon_lr,
      adamw_lr=adamw_lr,
      weight_decay=muon_wd,
      total_steps=total_steps,
      warmup_frac=0.05,
      cooldown_frac=0.15,
      min_lr_ratio=0.01,
  )

  start_step = 0
  if resume_path and Path(resume_path).exists():
    sd = torch.load(resume_path, map_location=device, weights_only=False)
    raw_model.load_state_dict(sd["model"])
    opt.load_state_dict(sd["opt"])
    start_step = int(sd["step"])
    print(f"[resume] Loaded {resume_path} at step={start_step}", flush=True)

  if use_compile and device.type == "cuda":
    _compile_leaf_modules(raw_model)
  model = raw_model

  global_seqs = batch_size * grad_accum
  tok_per_step = global_seqs * cfg.seq_len
  print(
      f"=== [{run_name}] arm={arm} taps={cfg.kv_write_after_exec_blocks} "
      f"| params={p_counts['total']/1e6:.2f}M (bb={p_counts['backbone']/1e6:.2f}M, muon={opt.n_muon/1e6:.2f}M) "
      f"| B={batch_size}x{grad_accum} ({tok_per_step:,d} tok/step) | steps={start_step}->{total_steps} "
      f"| lr=({muon_lr:.1e}, {adamw_lr:.1e}) | compile={use_compile} ===",
      flush=True,
  )

  perm = _make_batch_perm(train_ds.n_windows, seed=seed + 777)
  log_file = LOG_DIR / f"{run_name}.jsonl"
  eval_history = []
  t_run0 = time.perf_counter()
  t_steady0 = None
  steady_tokens = 0
  last_loss = float("nan")
  last_gn = 0.0
  spike_streak = 0

  pbar = tqdm(range(start_step, total_steps), desc=run_name, unit="step")
  for s in pbar:
    opt.zero_grad()
    w_ids = perm[(s * global_seqs + np.arange(global_seqs)) % train_ds.n_windows]
    ids_batch = train_ds.get_windows_torch(w_ids, device)
    denom = (ids_batch[0] != donor.eos_id).sum().clamp_min(1).float()
    loss_total = torch.zeros((), device=device)
    for ga in range(grad_accum):
      sl = slice(ga * batch_size, (ga + 1) * batch_size)
      xb, yb, u0, u1, u2 = (v[sl] for v in ids_batch)
      de, e23 = donor.gather_batch(u0, u1, u2)
      loss_mb = model(xb, targets=yb, engram_23=e23, donor_embed=de)
      weighted = loss_mb * ((xb != donor.eos_id).sum().float() / denom)
      weighted.backward()
      loss_total += weighted.detach()
    loss_acc = loss_total.item()

    gn = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item())
    if not (math.isfinite(gn) and math.isfinite(loss_acc)):
      raise RuntimeError(f"[{run_name}] Non-finite loss or gradient at step {s+1}: loss={loss_acc}, norm={gn}")
    if s >= 20 and gn > 50.0:
      spike_streak += 1
      if spike_streak >= 3:
        raise RuntimeError(f"[{run_name}] Divergence guard triggered at step {s+1}: grad_norm={gn:.2f} for 3 consecutive steps!")
    else:
      spike_streak = 0
    opt.step()
    last_loss, last_gn = loss_acc, gn

    step_now = s + 1
    if step_now == start_step + 3:
      if device.type == "cuda":
        torch.cuda.synchronize()
      t_steady0 = time.perf_counter()
      steady_tokens = 0
    elif t_steady0 is not None:
      steady_tokens += tok_per_step

    tok_s = steady_tokens / max(time.perf_counter() - t_steady0, 1e-6) if (t_steady0 and steady_tokens > 0) else 0.0
    pbar.set_postfix(loss=f"{loss_acc:.4f}", gn=f"{gn:.2f}", tok_s=f"{tok_s:,.0f}")

    if step_now % 20 == 0 or step_now == 1 or step_now == total_steps:
      rec = {
          "step": step_now,
          "tokens_m": round(step_now * tok_per_step / 1e6, 3),
          "train_loss": round(loss_acc, 5),
          "grad_norm": round(gn, 4),
          "tok_s": round(tok_s, 1),
          "lr_mult": round(opt.lr_mult(s), 4),
      }
      with open(log_file, "a") as fp:
        fp.write(json.dumps(rec) + "\n")
      if live_curve_table:
        try:
          _record_qualia_table(
              live_curve_table,
              f"Live training curves ({live_curve_table})",
              [{"run_name": run_name, "arm": arm, **rec}],
              [f"{run_name}_s{step_now}"],
          )
        except Exception as _exc:
          print(f"  [warn] live curve write skipped: {_exc}", flush=True)

    if step_now % eval_every == 0 or step_now == total_steps:
      ev = evaluate_fixed_val(raw_model, val_ds, donor, device, n_windows=32, batch_size=min(batch_size, 16))
      ev["step"] = step_now
      ev["tokens_m"] = round(step_now * tok_per_step / 1e6, 3)
      ev["train_loss"] = round(loss_acc, 5)
      ev["tok_s"] = round(tok_s, 1)
      eval_history.append(ev)
      print(
          f"  [eval step={step_now:4d} ({ev['tokens_m']:5.1f}M tok)] "
          f"all={ev['val_all']:.4f} | <256={ev['val_lt256']:.4f} | >=256={ev['val_ge256']:.4f} | >=1024={ev['val_ge1024']:.4f} | tok/s={tok_s:,.0f}",
          flush=True,
      )
      with open(log_file, "a") as fp:
        fp.write(json.dumps({"eval": ev}) + "\n")
      if live_curve_table:
        try:
          _record_qualia_table(
              f"{live_curve_table}-eval",
              f"Live held-out validation curves ({live_curve_table}-eval)",
              [{"run_name": run_name, "arm": arm, "step": step_now, "tokens_m": ev["tokens_m"], "train_loss": ev["train_loss"], "grad_norm": round(gn, 4), "tok_s": ev["tok_s"], "lr_mult": round(opt.lr_mult(s), 4), "val_all": round(ev["val_all"], 5), "val_lt256": round(ev["val_lt256"], 5), "val_ge256": round(ev["val_ge256"], 5), "val_ge1024": round(ev["val_ge1024"], 5)}],
              [f"{run_name}_eval_s{step_now}"],
          )
        except Exception as _exc:
          print(f"  [warn] live eval write skipped: {_exc}", flush=True)

    if ckpt_every > 0 and (step_now % ckpt_every == 0 or step_now == total_steps):
      ckpt_path = CKPT_DIR / f"{run_name}_latest.pt"
      torch.save({"step": step_now, "arm": arm, "model": raw_model.state_dict(), "opt": opt.state_dict()}, ckpt_path)
      print(f"  [ckpt] Saved {ckpt_path} at step={step_now}", flush=True)

  pbar.close()
  if device.type == "cuda":
    torch.cuda.synchronize()
  elapsed_s = time.perf_counter() - t_run0
  steady_tok_s = steady_tokens / max(time.perf_counter() - t_steady0, 1e-6) if (t_steady0 and steady_tokens > 0) else 0.0

  summary = {
      "run_name": run_name,
      "arm": arm,
      "taps": str(cfg.kv_write_after_exec_blocks),
      "d_ff": d_ff,
      "total_params": p_counts["total"],
      "backbone_params": p_counts["backbone"],
      "batch_size": batch_size,
      "grad_accum": grad_accum,
      "total_steps": total_steps,
      "tokens_m": round(total_steps * tok_per_step / 1e6, 2),
      "muon_lr": muon_lr,
      "adamw_lr": adamw_lr,
      "final_train_loss": round(last_loss, 5),
      "final_grad_norm": round(last_gn, 4),
      "val_all": round(eval_history[-1]["val_all"], 5),
      "val_lt256": round(eval_history[-1]["val_lt256"], 5),
      "val_ge256": round(eval_history[-1]["val_ge256"], 5),
      "val_ge1024": round(eval_history[-1]["val_ge1024"], 5),
      "steady_tok_s": round(steady_tok_s, 1),
      "elapsed_min": round(elapsed_s / 60.0, 2),
      "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2) if device.type == "cuda" else 0.0,
  }
  if run_passkey and over_tok is not None:
    pk = evaluate_passkey_probe(raw_model, donor, over_tok, val_ds, device, n_samples=16)
    summary["passkey_nll"] = round(pk["passkey_nll"], 4)
    summary["passkey_acc"] = round(pk["passkey_acc"], 4)
    print(f"  [passkey n=16] acc={pk['passkey_acc']*100:.1f}% | nll={pk['passkey_nll']:.3f}", flush=True)

  (LOG_DIR / f"{run_name}_summary.json").write_text(json.dumps(summary, indent=2))
  if qualia_table:
    _record_qualia_table(qualia_table, f"YAM v3 K=2 CUDA ({qualia_table})", [summary], [run_name])

  del model, raw_model, opt
  gc.collect()
  if device.type == "cuda":
    torch.cuda.empty_cache()
  return summary


def bench_microbatch(donor: TorchGPUDonorTables, train_ds: PretokBinDataset, device: torch.device, d_ff: int = 1280, use_compile: bool = True) -> list[dict]:
  rows = []
  for b_mb in (16, 32, 64):
    ga = 64 // b_mb
    print(f"\n[Bench] Testing B_mb={b_mb} x grad_accum={ga} (131,072 tok/step, compile={use_compile})...", flush=True)
    try:
      if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
      cfg = build_v3_k2_cuda_config("control", eos_token_id=donor.eos_id, d_ff=d_ff)
      raw = LoomYAMv3CUDAModel(cfg).to(device)
      opt = MuonAdamWOptimizer(raw, muon_lr=6e-3, adamw_lr=1.5e-3, total_steps=100)
      m = torch.compile(raw, mode="default") if (use_compile and device.type == "cuda") else raw

      def _one_step(step_i: int):
        opt.zero_grad()
        l_acc = 0.0
        for g_i in range(ga):
          w_ids = np.arange((step_i * 64 + g_i * b_mb) % train_ds.n_windows, (step_i * 64 + (g_i + 1) * b_mb) % train_ds.n_windows)
          if len(w_ids) != b_mb:
            w_ids = np.arange(b_mb)
          xb, yb, u0, u1, u2 = train_ds.get_windows_torch(w_ids, device)
          de, e23 = donor.gather_batch(u0, u1, u2)
          loss = m(xb, targets=yb, engram_23=e23, donor_embed=de)
          (loss / float(ga)).backward()
          l_acc += float(loss.detach().item()) / float(ga)
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        opt.step()
        return l_acc

      # Warmup + compile
      t_w0 = time.perf_counter()
      l0 = _one_step(0)
      _ = _one_step(1)
      if device.type == "cuda":
        torch.cuda.synchronize()
      warm_s = time.perf_counter() - t_w0

      # 5 steady-state steps
      t0 = time.perf_counter()
      for k in range(2, 7):
        l_last = _one_step(k)
      if device.type == "cuda":
        torch.cuda.synchronize()
      dt = (time.perf_counter() - t0) / 5.0
      tok_s = 131_072.0 / dt
      vram_gb = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
      print(f"  [OK] B_mb={b_mb}x{ga}: {tok_s:,.0f} tok/s ({dt:.2f} s/step, warm={warm_s:.1f}s) | VRAM={vram_gb:.1f}GB | loss={l_last:.4f}", flush=True)
      rows.append({"b_mb": b_mb, "grad_accum": ga, "tok_s": round(tok_s, 1), "s_per_step": round(dt, 3), "warm_s": round(warm_s, 1), "vram_gb": round(vram_gb, 2), "ok": True})
      del m, raw, opt
    except Exception as exc:
      print(f"  [FAIL] B_mb={b_mb}x{ga}: {type(exc).__name__}: {str(exc)[:180]}", flush=True)
      rows.append({"b_mb": b_mb, "grad_accum": ga, "tok_s": 0.0, "ok": False, "error": str(exc)[:160]})
    gc.collect()
    if device.type == "cuda":
      torch.cuda.empty_cache()
  return rows


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--mode", choices=["bench_sweep", "ab"], required=True)
  ap.add_argument("--run-name", type=str, default="ab_control")
  ap.add_argument("--arm", choices=["control", "post_loop"], default="control")
  ap.add_argument("--d-ff", type=int, default=1280)
  ap.add_argument("--batch-size", type=int, default=32)
  ap.add_argument("--grad-accum", type=int, default=2)
  ap.add_argument("--total-steps", type=int, default=1900)
  ap.add_argument("--sweep-steps", type=int, default=160)
  ap.add_argument("--muon-lr", type=float, default=2.0e-3)
  ap.add_argument("--adamw-lr", type=float, default=5.0e-4)
  ap.add_argument("--muon-wd", type=float, default=0.05)
  ap.add_argument("--ffn-act-cap", type=float, default=30.0)
  ap.add_argument("--eval-every", type=int, default=100)
  ap.add_argument("--ckpt-every", type=int, default=200)
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--no-compile", action="store_true")
  ap.add_argument("--run-passkey", action="store_true")
  ap.add_argument("--resume", type=str, default=None)
  ap.add_argument("--qualia-table", type=str, default=None)
  ap.add_argument("--live-curve-table", type=str, default=None)
  args = ap.parse_args()

  torch.backends.cuda.matmul.allow_tf32 = True
  torch.backends.cudnn.allow_tf32 = True
  torch.set_float32_matmul_precision("high")
  if not torch.cuda.is_available():
    raise RuntimeError('This training driver requires CUDA; use verify_cuda_stack --device cpu for CPU preflight')
  device = torch.device('cuda')
  print(f"[Device] {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

  donor = TorchGPUDonorTables(DONOR_DIR, device)
  train_ds = PretokBinDataset(DONOR_DIR, "train", seq_len=2048)
  val_ds = PretokBinDataset(DONOR_DIR, "val", seq_len=2048)

  if args.mode == "bench_sweep":
    # Exact Control == Post-Loop param parity assert
    c_ctrl = count_parameters(LoomYAMv3CUDAModel(build_v3_k2_cuda_config("control", donor.eos_id, args.d_ff)))
    c_post = count_parameters(LoomYAMv3CUDAModel(build_v3_k2_cuda_config("post_loop", donor.eos_id, args.d_ff)))
    assert c_ctrl == c_post, f"Param mismatch: {c_ctrl} vs {c_post}"
    print(f"[Parity OK] Control == Post-Loop: total={c_ctrl['total']/1e6:.2f}M | backbone={c_ctrl['backbone']/1e6:.2f}M | embed+head={c_ctrl['embed_and_head']/1e6:.2f}M", flush=True)

    result_path = LOG_DIR / 'cuda-training-benchmark' / 'winning-config.json'
    if not result_path.exists():
      raise RuntimeError('No correctness-gated CUDA benchmark yet. Run sh yam_v3_cuda/run_cuda_pilot.sh first.')
    import os
    if os.environ.get('YAM_FAST') != '1' or args.d_ff != 1280:
      raise ValueError('Use YAM_FAST=1 --d-ff 1280 to match the benchmarked stack')
    best_b = json.loads(result_path.read_text())
    if best_b['approach'] != 'fused_v3' or best_b['tokens_per_step'] != 131072 or best_b['n_steps'] <= 0:
      raise ValueError('Winning-config does not describe the required fixed-work CUDA benchmark')
    b_rows = [best_b]
    print(f"\n>>> Best microbatch: B_mb={best_b['b_mb']} x grad_accum={best_b['grad_accum']} -> {best_b['tok_s']:,.0f} tok/s <<<", flush=True)

    sweep_rows = []
    for pt in LR_POINTS:
      s = run_train_loop(
          run_name=f"sweep_{pt['name']}",
          arm="control",
          donor=donor,
          train_ds=train_ds,
          val_ds=val_ds,
          device=device,
          batch_size=int(best_b["b_mb"]),
          grad_accum=int(best_b["grad_accum"]),
          total_steps=args.sweep_steps,
          muon_lr=pt["muon_lr"],
          adamw_lr=pt["adamw_lr"],
          d_ff=args.d_ff,
          eval_every=max(args.sweep_steps // 2, 1),
          ckpt_every=0,
          seed=args.seed,
          use_compile=not args.no_compile,
      )
      sweep_rows.append(s)

    best_lr = min(sweep_rows, key=lambda r: r["val_ge256"])
    out = {"bench": b_rows, "best_microbatch": best_b, "sweep": sweep_rows, "best_lr": best_lr}
    (LOG_DIR / "cuda_bench_and_lr_sweep.json").write_text(json.dumps(out, indent=2))
    _record_qualia_table(
        "yam-v3-cuda-lr-sweep",
        "Loom-YAM v3 K=2 CUDA 3-Point Muon+AdamW LR Sweep (21M tok)",
        sweep_rows,
        [r["run_name"] for r in sweep_rows],
    )
    print(f"\n>>> BEST LR: {best_lr['run_name']} (muon={best_lr['muon_lr']}, adamw={best_lr['adamw_lr']}) val_ge256={best_lr['val_ge256']:.4f} <<<", flush=True)
  else:
    over_tok = None
    if args.run_passkey:
      donor_bpe = ByteLevelBPE.from_hf_tokenizer_json(DONOR_DIR / donor.manifest["donor_tokenizer_file"])
      over_tok = OverTokenizer.load_with_donor(DONOR_DIR / donor.manifest["subset_tokenizer_file"], donor_bpe=donor_bpe)
    run_train_loop(
        run_name=args.run_name,
        arm=args.arm,
        donor=donor,
        train_ds=train_ds,
        val_ds=val_ds,
        device=device,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        total_steps=args.total_steps,
        muon_lr=args.muon_lr,
        adamw_lr=args.adamw_lr,
        muon_wd=args.muon_wd,
        ffn_act_cap=args.ffn_act_cap,
        d_ff=args.d_ff,
        eval_every=args.eval_every,
        ckpt_every=args.ckpt_every,
        seed=args.seed,
        use_compile=not args.no_compile,
        run_passkey=args.run_passkey,
        over_tok=over_tok,
        resume_path=args.resume,
        qualia_table=args.qualia_table,
        live_curve_table=args.live_curve_table,
    )


if __name__ == "__main__":
  main()
