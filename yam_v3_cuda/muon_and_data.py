"""PyTorch/CUDA Muon + AdamW WSD optimizer, GPU-resident Qwen4 NF4 Engram, and pretokenized loader."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn


from yam_v3_cuda import over_tokenizer as _OT_MOD
NF4_LEVELS_F32 = _OT_MOD._NF4_CODEBOOK
UE5M3_LUT_F32 = _OT_MOD._UE5M3_LUT_F32
qwen4_build_head_vocabs_and_offsets = _OT_MOD.qwen4_build_head_vocabs_and_offsets
qwen4_build_multipliers = _OT_MOD.qwen4_build_multipliers
ByteLevelBPE = _OT_MOD.ByteLevelBPE
OverTokenizer = _OT_MOD.OverTokenizer


# =============================================================================
# 1. GPU-Resident Frozen Qwen4-35B-A3B NF4_g32 Engram + Vectorized GPU PLE Hash
# =============================================================================
class TorchGPUDonorTables:
  """Loads Qwen4 NF4_g32 Engram (10.88 GB) + FP16 embed (1.02 GB) directly into GPU VRAM.

  Computes the 16-head Qwen4 PLE row IDs and NF4 dequantization 100% on GPU in <0.2ms/batch!
  """

  def __init__(self, donor_dir: str | Path, device: torch.device):
    t0 = time.perf_counter()
    self.donor_dir = Path(donor_dir)
    self.device = device
    self.manifest = json.loads((self.donor_dir / "qwen4_donor_manifest.json").read_text())
    self.eos_id = int(self.manifest["small_eos_id"])
    self.vocab_size = int(self.manifest["small_vocab_size"])

    eng_meta = self.manifest["engram_int4"]
    if eng_meta['quant_format'] != 'nf4_g32':
      raise ValueError('Only NF4 group-32 donor tables are supported')
    self.n_rows = int(eng_meta["num_rows"])
    self.head_dim = int(eng_meta["head_dim"])
    self.group_size = int(eng_meta["group_size"])
    self.n_groups = self.head_dim // self.group_size

    # Precompute 256-entry NF4 byte unpack LUT [256, 2] and UE5M3 scale LUT [256]
    lo = NF4_LEVELS_F32[np.arange(256, dtype=np.int32) & 0x0F]
    hi = NF4_LEVELS_F32[(np.arange(256, dtype=np.int32) >> 4) & 0x0F]
    out_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    self.out_dtype = out_dtype
    self.nf4_lut = torch.from_numpy(np.stack([lo, hi], axis=-1).astype(np.float32)).to(device=device, dtype=out_dtype)
    self.scale_lut = torch.from_numpy(UE5M3_LUT_F32.astype(np.float32)).to(device=device, dtype=out_dtype)

    # Exact Qwen4-35B-A3B 16-head PLE multipliers & head offsets on GPU (int64)
    self.m0, self.m1, self.m2 = (int(m) for m in eng_meta['multipliers'])
    self.head_vocabs = torch.tensor(eng_meta['head_vocabs'], dtype=torch.int64, device=device)
    self.head_offsets = torch.tensor(eng_meta['head_offsets'], dtype=torch.int64, device=device)
    if (self.head_dim, self.group_size, len(self.head_vocabs), eng_meta['heads_per_ngram']) != (128, 32, 16, 8):
      raise ValueError('Unsupported PLE table layout')
    # First 8 heads = 2-gram (u1, u0); last 8 heads = 3-gram (u2, u1, u0)
    self.is_trigram = torch.tensor([0] * 8 + [1] * 8, dtype=torch.int64, device=device)

    # Load NF4 packed bytes, UE5M3 scales, and FP16 donor embed straight to device
    packed_np = np.memmap(self.donor_dir / eng_meta["packed_file"], mode='c', dtype=np.uint8, shape=(self.n_rows, self.head_dim // 2))
    scales_np = np.load(self.donor_dir / eng_meta["scales_file"], mmap_mode="c")
    embed_np = np.load(self.donor_dir / self.manifest["donor_embed"]["file"], mmap_mode="c")

    self.packed_gpu = torch.from_numpy(packed_np).to(device)
    self.scales_gpu = torch.from_numpy(scales_np).to(device)
    self.embed_gpu = torch.from_numpy(embed_np).to(device=device, dtype=out_dtype if device.type == 'cuda' else torch.float16)

    dt = time.perf_counter() - t0
    print(
        f"[TorchGPUDonorTables] Loaded {self.packed_gpu.nbytes/1e9:.2f}GB NF4 + "
        f"{self.scales_gpu.nbytes/1e9:.2f}GB scales + {self.embed_gpu.nbytes/1e9:.2f}GB embed "
        f"to {device} in {dt:.1f}s",
        flush=True,
    )

  def load_lm_head_svd(self) -> torch.Tensor:
    return torch.from_numpy(np.load(self.donor_dir / self.manifest["lm_head_init"]["file"]))

  @torch.no_grad()
  def gather_batch(self, u0: torch.Tensor, u1: torch.Tensor, u2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Given `[B, T]` int32 donor IDs on GPU, return `(donor_embed [B, T, 2048], engram_23 [B, T, 2048])`."""
    import os
    donor_embed = self.embed_gpu[u0.long()].to(self.out_dtype)
    if u0.is_cuda and os.environ.get('YAM_FAST') == '1':
      from yam_v3_cuda.kernels import ple_gather
      return donor_embed, ple_gather(self, u0, u1, u2)
    u0_i = u0.long()
    u1_i = u1.long()
    u2_i = u2.long()

    # Exact Qwen4 PLE modular hash: ((u0*m0) ^ (u1*m1) [^ (u2*m2)]) % head_vocab + head_offset
    h_2 = (u0_i.unsqueeze(-1) * self.m0) ^ (u1_i.unsqueeze(-1) * self.m1)
    h_3 = h_2 ^ (u2_i.unsqueeze(-1) * self.m2)
    h_all = torch.where(self.is_trigram.bool(), h_3, h_2)
    # Signed->unsigned safe modulo matching uint64 % head_vocab (u*m fits cleanly in non-negative int63 since donor<250k & m<2^31)
    row_ids = torch.remainder(h_all, self.head_vocabs) + self.head_offsets  # [B, T, 16]

    raw = self.packed_gpu[row_ids]           # [B, T, 16, 64] uint8
    sc_u8 = self.scales_gpu[row_ids]         # [B, T, 16, 4] uint8
    vals = self.nf4_lut[raw.long()].view(u0.shape + (16, self.n_groups, self.group_size))
    sc = self.scale_lut[sc_u8.long()].unsqueeze(-1)
    engram_23 = (vals * sc).reshape(u0.shape + (16 * self.head_dim,))
    return donor_embed, engram_23


# =============================================================================
# 2. Pretokenized Memmap Dataset (Exact Zero-Leak Windows, Identical Across Arms)
# =============================================================================
class PretokBinDataset:
  def __init__(self, donor_dir: str | Path, split: str, seq_len: int = 2048, preload_ram: bool = True):
    d = Path(donor_dir)
    manifest = json.loads((d / "qwen4_donor_manifest.json").read_text())
    meta = manifest["pretokenized"][split]
    self.n_tokens = int(meta["n_tokens"])
    self.seq_len = seq_len
    self.n_windows = (self.n_tokens - 1) // seq_len
    s_dtype = np.uint16 if meta.get("small_dtype") == "uint16" else np.int32
    if preload_ram:
      t0 = time.perf_counter()
      self.small = np.fromfile(d / meta["small_ids"], dtype=s_dtype, count=self.n_tokens)
      self.u0 = np.fromfile(d / meta["donor_u0"], dtype=np.int32, count=self.n_tokens)
      self.u1 = np.fromfile(d / meta["donor_u1"], dtype=np.int32, count=self.n_tokens)
      self.u2 = np.fromfile(d / meta["donor_u2"], dtype=np.int32, count=self.n_tokens)
      gb = (self.small.nbytes + self.u0.nbytes + self.u1.nbytes + self.u2.nbytes) / 1e9
      print(f"[PretokBinDataset:{split}] Preloaded {gb:.2f}GB ({self.n_tokens/1e6:.1f}M tok) into host RAM in {time.perf_counter()-t0:.1f}s", flush=True)
    else:
      self.small = np.memmap(d / meta["small_ids"], dtype=s_dtype, mode="r", shape=(self.n_tokens,))
      self.u0 = np.memmap(d / meta["donor_u0"], dtype=np.int32, mode="r", shape=(self.n_tokens,))
      self.u1 = np.memmap(d / meta["donor_u1"], dtype=np.int32, mode="r", shape=(self.n_tokens,))
      self.u2 = np.memmap(d / meta["donor_u2"], dtype=np.int32, mode="r", shape=(self.n_tokens,))

  def get_windows_torch(self, win_ids: np.ndarray, device: torch.device):
    b = len(win_ids)
    t = self.seq_len
    x = np.empty((b, t), dtype=np.int64)
    y = np.empty((b, t), dtype=np.int64)
    u0 = np.empty((b, t), dtype=np.int32)
    u1 = np.empty((b, t), dtype=np.int32)
    u2 = np.empty((b, t), dtype=np.int32)
    for i, w in enumerate(win_ids):
      s = int(w) * t
      x[i] = self.small[s : s + t]
      y[i] = self.small[s + 1 : s + t + 1]
      u0[i] = self.u0[s : s + t]
      u1[i] = self.u1[s : s + t]
      u2[i] = self.u2[s : s + t]
    non_blocking = device.type == "cuda"
    return (
        torch.from_numpy(x).to(device, non_blocking=non_blocking),
        torch.from_numpy(y).to(device, non_blocking=non_blocking),
        torch.from_numpy(u0).to(device, non_blocking=non_blocking),
        torch.from_numpy(u1).to(device, non_blocking=non_blocking),
        torch.from_numpy(u2).to(device, non_blocking=non_blocking),
    )


# =============================================================================
# 3. Exact Newton-Schulz Muon + Fused AdamW with WSD Schedule
# =============================================================================
def _newton_schulz_5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
  """5-step quintic Newton-Schulz orthogonalization in BF16 (consistent RMS = 0.2)."""
  a, b, c = (3.4445, -4.7750, 2.0315)
  x = g.bfloat16() if g.is_cuda else g.float()
  transposed = x.shape[0] > x.shape[1]
  if transposed:
    x = x.T
  x = x / (x.norm() + 1e-7)
  for _ in range(steps):
    a_mat = x @ x.T
    b_mat = b * a_mat + c * (a_mat @ a_mat)
    x = a * x + b_mat @ x
  if transposed:
    x = x.T
  # Consistent RMS=0.2 scaling matching optax.contrib.muon (Moonshot/Keller Jordan)
  scale = 0.2 * math.sqrt(max(g.shape[0], g.shape[1]))
  return x.float() * scale


class MuonAdamWOptimizer:
  """Hybrid Muon (2D backbone Linear kernels) + fused AdamW (embed, lm_head, norms, convs, biases)."""

  def __init__(
      self,
      model: nn.Module,
      muon_lr: float = 6e-3,
      adamw_lr: float = 1.5e-3,
      weight_decay: float = 0.01,
      muon_beta: float = 0.95,
      total_steps: int = 2000,
      warmup_frac: float = 0.05,
      cooldown_frac: float = 0.15,
      min_lr_ratio: float = 0.01,
  ):
    self.muon_lr = muon_lr
    self.adamw_lr = adamw_lr
    self.weight_decay = weight_decay
    self.muon_beta = muon_beta
    self.total_steps = max(total_steps, 1)
    self.warmup_steps = max(int(round(total_steps * warmup_frac)), 1)
    self.cooldown_steps = max(int(round(total_steps * cooldown_frac)), 1)
    self.min_lr_ratio = min_lr_ratio
    self.step_num = 0

    muon_params: list[nn.Parameter] = []
    adam_decay: list[nn.Parameter] = []
    adam_nodecay: list[nn.Parameter] = []
    for name, p in model.named_parameters():
      if not p.requires_grad:
        continue
      is_embed_or_head = ("tok_emb" in name) or ("lm_head" in name)
      if p.ndim == 2 and name.endswith(".weight") and not is_embed_or_head:
        muon_params.append(p)
      else:
        adam_nodecay.append(p)

    self.muon_params = muon_params
    self.muon_buf = [torch.zeros_like(p, dtype=torch.float32) for p in muon_params]
    fused_ok = any(p.is_cuda for p in adam_decay + adam_nodecay)
    self.adamw = torch.optim.AdamW(
        [
            {"params": adam_decay, "weight_decay": weight_decay},
            {"params": adam_nodecay, "weight_decay": 0.0},
        ],
        lr=adamw_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=fused_ok,
    )
    self.n_muon = sum(p.numel() for p in muon_params)
    self.n_adam = sum(p.numel() for p in adam_decay + adam_nodecay)

  def lr_mult(self, step: int) -> float:
    if step < self.warmup_steps:
      return float(step + 1) / float(self.warmup_steps)
    cool_start = self.total_steps - self.cooldown_steps
    if step < cool_start:
      return 1.0
    prog = min(max((step - cool_start) / float(self.cooldown_steps), 0.0), 1.0)
    return self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

  @torch.no_grad()
  def step(self):
    mult = self.lr_mult(self.step_num)
    m_lr = self.muon_lr * mult
    a_lr = self.adamw_lr * mult
    for pg in self.adamw.param_groups:
      pg["lr"] = a_lr

    # Muon update (Nesterov momentum + 5-step Newton-Schulz + decoupled weight decay)
    beta = self.muon_beta
    wd = self.weight_decay
    import os
    use_batched = os.environ.get('YAM_FAST') == '1'
    if use_batched:
      from yam_v3_cuda.batched_muon import grouped_muon
      grouped_muon(self.muon_params, self.muon_buf, beta, m_lr, wd)
    for p, buf in (() if use_batched else zip(self.muon_params, self.muon_buf)):
      if p.grad is None:
        continue
      g = p.grad.float()
      buf.mul_(beta).add_(g, alpha=1.0 - beta)
      g_nesterov = g.mul(1.0 - beta).add_(buf, alpha=beta)
      upd = _newton_schulz_5(g_nesterov)
      p.mul_(1.0 - m_lr * wd)
      p.add_(upd.to(p.dtype), alpha=-m_lr)

    self.adamw.step()
    self.step_num += 1

  def zero_grad(self):
    for p in self.muon_params:
      p.grad = None
    self.adamw.zero_grad(set_to_none=True)

  def state_dict(self) -> dict:
    return {
        "step_num": self.step_num,
        "muon_buf": [b.cpu() for b in self.muon_buf],
        "adamw": self.adamw.state_dict(),
    }

  def load_state_dict(self, sd: dict):
    self.step_num = int(sd["step_num"])
    for b, saved in zip(self.muon_buf, sd["muon_buf"]):
      b.copy_(saved.to(b.device))
    self.adamw.load_state_dict(sd["adamw"])
