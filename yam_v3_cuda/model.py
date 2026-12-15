"""Loom-YAM v3 in clean, native PyTorch/CUDA (BF16 Tensor Cores + torch.compile).

100% faithful to every architectural design idea of `Yet_Another_Model/yam/loom_v3.py`:
  - Dual residual streams in FP32: vector stream `x [B, T, d_model]` + matrix memory
    `M [B, T, d_k, head_dim]`, updated via variance-preserving Depth-Scaled Sandwich Norm
    (`alpha = sqrt((n-1)/n)`, `beta = 1/sqrt(n)`).
  - Weight-tied 2-layer Trunk Block cores (`1 Mamba-3 MIMO + SwiGLU FFN` + `1 Loom-Attn + SwiGLU FFN`)
    with per-execution lightweight `LoomPortGenerator` (`ctrl_rank=128`), doc-isolated `LoomMShift`,
    and per-execution post-norm scales.
  - K-pass looped trunk schedule: e.g. K=2 -> `(0, 1, 2, 3, 1, 2, 3)` (`7` exec blocks = `14` layers)
    plus `4`-layer Pure YOCO Global Cross-Attention Coda (`18` effective / `12` physical layers).
  - Two-branch noise-aware External Engram injection (`@L02`, after Prologue `B0`) with doc-isolated
    short causal conv, zero-initialized value projections (exact step-0 identity), and `4` M-writes.
  - 6-Group Global MQA (`H_kv=1`, `3.00 KiB/tok` BF16) with arbitrary `kv_write_after_exec_blocks`
    tap schedule:
      * Control  (first-need): `(0, 1, 2, 3, 6, 6)`
      * Experiment (post-loop): `(6, 6, 6, 6, 6, 6)`
    Identical parameter count and identical FLOPs.
  - Exact 4-point packed-document isolation (`eos_token_id`): Mamba-3 SSD + RoPE, short causal convs,
    `LoomMShift`, and Local SWA-256 + Global MQA / YOCO attention masks.
  - Exact zero-value LSE attention sink + one-sided ReLU XSA+ (`y - relu(<y, v_hat>) v_hat`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Literal, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

_NEG_INF = -1e30


@dataclass(frozen=True)
class LoomYAMv3CUDAConfig:
  vocab_size: int = 16_384
  seq_len: int = 2048
  chunk_size: int = 256
  d_model: int = 512
  d_ff: int = 1280

  # Physical & execution trunk schedule (K=2 -> 7 exec blocks = 14 trunk + 4 coda = 18 eff layers)
  n_trunk_blocks: int = 4
  trunk_block_schedule: tuple[int, ...] = (0, 1, 2, 3, 1, 2, 3)
  n_coda_layers: int = 4

  # 6-Group Global MQA (4 trunk + 2 tied coda pairs = 3.00 KiB/tok BF16)
  n_global_kv_groups: int = 6
  trunk_kv_group_of_block: tuple[int, ...] = (0, 1, 2, 3)
  kv_write_after_exec_blocks: tuple[int, ...] = (6, 6, 6, 6, 6, 6)
  coda_kv_group_of_layer: tuple[int, ...] = (4, 4, 5, 5)

  # Loom Matrix Memory M
  loom_d_k: int = 16
  loom_ctrl_rank: int = 128
  loom_dyn_gate_init_bias: float = -3.0
  loom_mshift_at_block_start: bool = True

  # Mamba-3 MIMO
  mamba3_d_state: int = 64
  mamba3_expand: int = 2
  mamba3_headdim: int = 128
  mamba3_ngroups: int = 1
  mamba3_mimo_rank: int = 4
  mamba3_rope_fraction: float = 0.5
  mamba3_chunk_size: int = 32
  mamba3_outproj_norm: bool = True
  mamba3_dt_min: float = 0.001
  mamba3_dt_max: float = 0.1
  mamba3_dt_init_floor: float = 1e-4
  mamba3_a_floor: float = 1e-4

  # Attention (Local SWA-256 GQA-2 + Global MQA-1)
  n_heads: int = 8
  n_kv_heads: int = 2
  n_global_kv_heads: int = 1
  head_dim: int = 128
  rope_fraction: float = 0.25
  rope_theta: float = 10_000.0
  coda_rope: bool = True
  attn_xsa_mode: Literal["none", "xsa", "xsa_relu"] = "xsa_relu"
  kv_conv_kernel: int = 4
  kv_hop_gamma: float = 1.0

  # FFN -> M bridge
  ffn_m_writes: int = 4
  ffn_act_cap: float = 0.0

  # External Engram (@L02, right after Prologue B0)
  use_external_engram: bool = True
  external_engram_after_exec_block: int = 0
  external_engram_dim_23: int = 2048
  external_engram_dim_2: int = 1024
  external_engram_m_writes: int = 4
  external_engram_conv_kernel: int = 4
  donor_embed_dim: int = 2048

  # Document isolation & head
  eos_token_id: int | None = None
  tie_embeddings: bool = False
  rms_norm_eps: float = 1e-6
  grad_checkpoint_blocks: bool = True

  @property
  def n_chunks(self) -> int:
    return self.seq_len // self.chunk_size

  @property
  def n_exec_trunk_blocks(self) -> int:
    return len(self.trunk_block_schedule)

  @property
  def kv_groups(self) -> int:
    return self.n_heads // self.n_kv_heads

  @property
  def global_kv_groups(self) -> int:
    return self.n_heads // self.n_global_kv_heads

  @property
  def mamba3_d_inner(self) -> int:
    return self.mamba3_expand * self.d_model

  @property
  def mamba3_nheads(self) -> int:
    return self.mamba3_d_inner // self.mamba3_headdim

  @property
  def mamba3_num_rope_angles(self) -> int:
    return max(1, int(self.mamba3_d_state * self.mamba3_rope_fraction) // 2)


# =============================================================================
# Primitives: RMSNorm, Partial RoPE, Doc-IDs, Short Causal Conv, Depth-Scaled Updates
# =============================================================================
class RMSNorm(nn.Module):
  def __init__(self, dim: int, eps: float = 1e-6):
    super().__init__()
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x_f32 = x.float()
    inv = torch.rsqrt(x_f32.square().mean(dim=-1, keepdim=True) + self.eps)
    return (x_f32 * inv * self.weight).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, scale: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
  x_f32 = x.float()
  inv = torch.rsqrt(x_f32.square().mean(dim=-1, keepdim=True) + eps)
  return x_f32 * inv * scale.float()


def m_frobenius_rms_norm(m: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
  m_f32 = m.float()
  inv = torch.rsqrt(m_f32.square().mean(dim=(-2, -1), keepdim=True) + eps)
  return m_f32 * inv


def l2_normalize_last(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
  x_f32 = x.float()
  return x_f32 * torch.rsqrt(x_f32.square().sum(dim=-1, keepdim=True) + eps)


def heavy_tail_activation(x: torch.Tensor) -> torch.Tensor:
  return torch.clamp_min(x, 0.0) + torch.reciprocal(1.0 - torch.clamp_max(x, 0.0))


def make_doc_ids_and_positions(input_ids: torch.Tensor, eos_token_id: int | None) -> tuple[torch.Tensor, torch.Tensor]:
  bsz, t_len = input_ids.shape
  device = input_ids.device
  if eos_token_id is None:
    doc_ids = torch.zeros((bsz, t_len), dtype=torch.int32, device=device)
    doc_pos = torch.arange(t_len, dtype=torch.int32, device=device).unsqueeze(0).expand(bsz, t_len)
    return doc_ids, doc_pos

  is_new = torch.zeros((bsz, t_len), dtype=torch.bool, device=device)
  is_new[:, 1:] = input_ids[:, :-1] == eos_token_id
  doc_ids = is_new.to(torch.int32).cumsum(dim=1)
  # Per-document position reset: t - cummax(t where is_new else 0)
  t_idx = torch.arange(t_len, dtype=torch.int32, device=device).unsqueeze(0).expand(bsz, t_len)
  reset_idx = torch.where(is_new, t_idx, torch.zeros_like(t_idx))
  doc_start = torch.cummax(reset_idx, dim=1).values
  doc_pos = t_idx - doc_start
  return doc_ids, doc_pos


def apply_partial_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    rope_fraction: float = 0.25,
    theta: float = 10_000.0,
) -> torch.Tensor:
  """Apply partial RoPE to first `rope_fraction` of last dim. `x` has time on dim 1: `[B, T, ..., d_h]`."""
  head_dim = x.shape[-1]
  rot_dim = int(head_dim * rope_fraction)
  if rot_dim == 0:
    return x
  half = rot_dim // 2
  inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
  angles = positions.float().unsqueeze(-1) * inv_freq  # [B, T, half]
  while angles.ndim < x.ndim:
    angles = angles.unsqueeze(-2)
  cos = torch.cos(angles)
  sin = torch.sin(angles)
  x_rot = x[..., :rot_dim].float()
  x1, x2 = x_rot[..., :half], x_rot[..., half:]
  y_rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)
  if rot_dim == head_dim:
    return y_rot
  return torch.cat([y_rot, x[..., rot_dim:]], dim=-1)


def apply_mamba3_rope(u: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
  """`u: [B, T, R, H, N]`, `theta: [B, T, H, S_rot]` -> R(-theta) on first `2*S_rot`."""
  s_rot = theta.shape[-1]
  rot_dim = 2 * s_rot
  cos = torch.cos(theta).unsqueeze(-3)  # [B, T, 1, H, S_rot]
  sin = torch.sin(theta).unsqueeze(-3)
  u_rot = u[..., :rot_dim].float()
  u1, u2 = u_rot[..., :s_rot], u_rot[..., s_rot:]
  y_rot = torch.cat([u1 * cos + u2 * sin, -u1 * sin + u2 * cos], dim=-1).to(u.dtype)
  if rot_dim == u.shape[-1]:
    return y_rot
  return torch.cat([y_rot, u[..., rot_dim:]], dim=-1)


def causal_conv1d_short_doc(
    x: torch.Tensor,
    weight: torch.Tensor,
    prev_state: torch.Tensor | None,
    doc_ids: torch.Tensor,
    prev_doc_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Short K-tap depthwise causal conv (`weight[0]=1, weight[1:]=0` identity init) with doc-boundary zeroing."""
  k = weight.shape[0]
  if k == 1:
    return x * weight[0].to(x.dtype), x.new_zeros((x.shape[0], 0) + x.shape[2:])
  pad_len = k - 1
  if prev_state is None:
    prev_state = x.new_zeros((x.shape[0], pad_len) + x.shape[2:])
  buf = torch.cat([prev_state.to(x.dtype), x], dim=1)
  doc_buf = torch.cat([prev_doc_ids, doc_ids], dim=1)
  t_len = x.shape[1]
  extra_ones = (1,) * (x.ndim - 2)
  w_cast = weight.to(x.dtype)
  acc = buf[:, pad_len : pad_len + t_len] * w_cast[0].view((1, 1) + w_cast.shape[1:])
  for tap in range(1, k):
    s = pad_len - tap
    term = buf[:, s : s + t_len] * w_cast[tap].view((1, 1) + w_cast.shape[1:])
    same = (doc_buf[:, s : s + t_len] == doc_ids).view((x.shape[0], t_len) + extra_ones)
    acc = acc + torch.where(same, term, torch.zeros_like(term))
  return acc, buf[:, -pad_len:]


def apply_attn_xsa(attn_h: torch.Tensor, v_self_h: torch.Tensor, mode: str, eps: float = 1e-6) -> torch.Tensor:
  """One-sided ReLU XSA+ (`y - relu(<y, v_hat>) v_hat`) or vanilla XSA."""
  if mode == "none":
    return attn_h
  bsz, hq, w, dh = attn_h.shape
  hkv = v_self_h.shape[1]
  g = hq // hkv
  y_g = attn_h.float().view(bsz, hkv, g, w, dh)
  v_f = v_self_h.float()
  v_hat = (v_f * torch.rsqrt(v_f.square().sum(dim=-1, keepdim=True) + eps)).unsqueeze(2)
  dot = (y_g * v_hat).sum(dim=-1, keepdim=True)
  coeff = F.relu(dot) if mode == "xsa_relu" else dot
  return (y_g - coeff * v_hat).view(bsz, hq, w, dh).to(attn_h.dtype)


def depth_scaled_x_update(x_f32: torch.Tensor, dx: torch.Tensor, post_scale: torch.Tensor, write_idx: int, eps: float) -> torch.Tensor:
  n = float(write_idx)
  alpha = math.sqrt((n - 1.0) / n)
  beta = 1.0 / math.sqrt(n)
  return alpha * x_f32 + beta * rms_norm_f32(dx, post_scale, eps)


def depth_scaled_m_update(
    m_f32: torch.Tensor,
    write_keys: torch.Tensor,
    write_vals: torch.Tensor,
    post_scale: torch.Tensor,
    write_idx: int,
    eps: float,
) -> torch.Tensor:
  if use_fast_memory(m_f32, write_keys) and write_keys.shape[-2] <= 16:
    from yam_v3_cuda.kernels import memory_write
    n = float(write_idx)
    return memory_write(m_f32, write_keys, write_vals.to(write_keys.dtype), post_scale, math.sqrt((n-1)/n), 1/math.sqrt(n), eps)
  # BF16 Tensor-Core batched matmul: [B*W, d_k, H] @ [B*W, H, d_h] -> [B*W, d_k, d_h]
  bsz, w, n_h, d_k = write_keys.shape
  d_h = write_vals.shape[-1]
  wk = write_keys.reshape(bsz * w, n_h, d_k).transpose(1, 2)  # [BW, d_k, H]
  wv = write_vals.reshape(bsz * w, n_h, d_h).to(wk.dtype)     # [BW, H, d_h]
  delta_m = torch.bmm(wk, wv).float().view(bsz, w, d_k, d_h)
  inv = torch.rsqrt(delta_m.square().mean(dim=(-2, -1), keepdim=True) + eps)
  delta_norm = delta_m * inv * post_scale.float().view(1, 1, 1, d_h)
  n = float(write_idx)
  alpha = math.sqrt((n - 1.0) / n)
  beta = 1.0 / math.sqrt(n)
  return alpha * m_f32 + beta * delta_norm


def loom_mread(m_norm_bf16: torch.Tensor, read_ports: torch.Tensor) -> torch.Tensor:
  """`m_norm [B, W, d_k, d_h]`, `read_ports [B, W, P, d_k]` -> `[B, W, P, d_h]` via Tensor-Core bmm."""
  bsz, w, p, d_k = read_ports.shape
  d_h = m_norm_bf16.shape[-1]
  return torch.bmm(
      read_ports.reshape(bsz * w, p, d_k),
      m_norm_bf16.reshape(bsz * w, d_k, d_h),
  ).view(bsz, w, p, d_h)


def use_fast_memory(m, ports):
  return (m.is_cuda and tuple(m.shape[-2:]) == (16, 128) and ports.dtype == torch.bfloat16
          and os.environ.get('YAM_FAST') == '1' and os.environ.get('YAM_MEMORY', '1') == '1')


def normalized_mread(m, ports, dtype, eps):
  if use_fast_memory(m, ports):
    from yam_v3_cuda.kernels import memory_read
    return memory_read(m, ports, eps)
  return loom_mread(m_frobenius_rms_norm(m, eps).to(dtype), ports)


def _identity_conv_param(shape: tuple[int, ...]) -> nn.Parameter:
  w = torch.zeros(shape, dtype=torch.float32)
  w[0] = 1.0
  return nn.Parameter(w)


# =============================================================================
# Loom Port Generator & Doc-Isolated LoomMShift
# =============================================================================
class LoomPortGenerator(nn.Module):
  def __init__(self, d_model: int, n_ports: int, d_k: int, ctrl_rank: int, dyn_gate_init_bias: float = -3.0, eps: float = 1e-6):
    super().__init__()
    self.n_ports = n_ports
    self.d_k = d_k
    self.eps = eps
    self.w_ctrl_down = nn.Linear(d_model, ctrl_rank, bias=False)
    self.ctrl_norm = RMSNorm(ctrl_rank, eps=eps)
    self.w_ports_up = nn.Linear(ctrl_rank, n_ports * d_k, bias=False)
    self.w_dyn_gate = nn.Linear(ctrl_rank, n_ports, bias=True)
    nn.init.constant_(self.w_dyn_gate.bias, dyn_gate_init_bias)
    self.static_ports = nn.Parameter(torch.randn(n_ports, d_k, dtype=torch.float32) / math.sqrt(d_k))
    self.static_gate_logits = nn.Parameter(torch.zeros(n_ports, dtype=torch.float32))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    bsz, t_len, _ = x.shape
    z = self.ctrl_norm(self.w_ctrl_down(x))
    dyn_raw = self.w_ports_up(z).view(bsz, t_len, self.n_ports, self.d_k)
    dyn_g = torch.sigmoid(self.w_dyn_gate(z).float()).unsqueeze(-1)
    static_g = torch.sigmoid(self.static_gate_logits.float()).view(1, 1, self.n_ports, 1)
    dyn_dir = l2_normalize_last(dyn_raw, self.eps)
    static_dir = l2_normalize_last(self.static_ports, self.eps).view(1, 1, self.n_ports, self.d_k)
    return (dyn_g * dyn_dir + static_g * static_dir).to(x.dtype)


class LoomMShiftV3(nn.Module):
  def __init__(self, d_model: int, d_k: int):
    super().__init__()
    self.shift_gate = nn.Linear(d_model, d_k, bias=True)
    nn.init.constant_(self.shift_gate.bias, -3.0)

  def forward(
      self, m_f32: torch.Tensor, x_ctrl: torch.Tensor, prev_m_last: torch.Tensor, doc_ids: torch.Tensor, prev_doc_id: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    m_shifted = torch.cat([prev_m_last.unsqueeze(1), m_f32[:, :-1]], dim=1)
    doc_prev = torch.cat([prev_doc_id.unsqueeze(1), doc_ids[:, :-1]], dim=1)
    same = (doc_ids == doc_prev).unsqueeze(-1).unsqueeze(-1)
    m_shifted = torch.where(same, m_shifted, torch.zeros_like(m_shifted))
    gate = torch.sigmoid(self.shift_gate(x_ctrl).float()).unsqueeze(-1)
    return m_f32 + gate * m_shifted, m_f32[:, -1]


# =============================================================================
# Mamba-3 MIMO Sequence Mixer (BF16 Tensor-Core SSD + Exact Doc Isolation)
# =============================================================================
class Mamba3State(NamedTuple):
  ssm_state: torch.Tensor   # [B, H, N, P] fp32
  angle_state: torch.Tensor # [B, H, S_rot] fp32
  k_state: torch.Tensor     # [B, R, H, N] bf16
  v_state: torch.Tensor     # [B, H, P] bf16


def _mamba3_ssd_subchunk_doc(
    h_prev: torch.Tensor,
    k_prev: torch.Tensor,
    v_prev: torch.Tensor,
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    adt_c: torch.Tensor,
    dt_c: torch.Tensor,
    lam_c: torch.Tensor,
    d_skip: torch.Tensor,
    doc_ids_c: torch.Tensor,
    prev_doc_id: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Exact BF16 Tensor-Core Mamba-3 MIMO SSD sub-chunk with doc-boundary reset."""
  bsz, c_len, r_rank, n_heads, n_state = q_c.shape
  p_dim = v_c.shape[-1]
  cr = c_len * r_rank
  dtype = q_c.dtype

  # 1. Fold t=0 trapezoidal boundary term into H_tilde (BF16 Tensor Core bmm)
  b0_scale = (1.0 - lam_c[:, 0, :]) * dt_c[:, 0, :]  # [B, H] fp32
  kp_m = k_prev.permute(0, 2, 3, 1).reshape(bsz * n_heads, n_state, r_rank)
  vp_m = v_prev.permute(0, 2, 1, 3).reshape(bsz * n_heads, r_rank, p_dim).to(kp_m.dtype)
  u_prev = torch.bmm(kp_m, vp_m).float().view(bsz, n_heads, n_state, p_dim)
  same_prev_0 = (doc_ids_c[:, 0] == prev_doc_id).float().view(bsz, 1, 1, 1)
  h_tilde = (h_prev + b0_scale.unsqueeze(-1).unsqueeze(-1) * u_prev) * same_prev_0

  # 2. Exact FP32 exponential-trapezoidal mask L [B, H, C, C]
  cs = torch.cumsum(adt_c, dim=1).transpose(1, 2)  # [B, H, C]
  diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)       # [B, H, C, C]
  tril_strict = torch.tril(torch.ones((c_len, c_len), dtype=torch.bool, device=q_c.device), diagonal=-1)
  same_doc = (doc_ids_c.unsqueeze(-1) == doc_ids_c.unsqueeze(-2)).unsqueeze(1)  # [B, 1, C, C]
  tril_valid = tril_strict.view(1, 1, c_len, c_len) & same_doc
  exp_diff = torch.where(tril_valid, torch.exp(torch.where(tril_valid, diff, torch.zeros_like(diff))), torch.zeros_like(diff))

  gamma = (lam_c * dt_c).transpose(1, 2)  # [B, H, C]
  if c_len > 1:
    same_next = (doc_ids_c[:, 1:] == doc_ids_c[:, :-1]).float().unsqueeze(1)
    next_beta = ((1.0 - lam_c[:, 1:, :]) * dt_c[:, 1:, :]).transpose(1, 2) * same_next
    w_off = gamma + torch.cat([next_beta, torch.zeros((bsz, n_heads, 1), device=q_c.device, dtype=torch.float32)], dim=2)
  else:
    w_off = gamma
  eye_c = torch.eye(c_len, dtype=torch.bool, device=q_c.device).view(1, 1, c_len, c_len)
  mask_l = exp_diff * w_off.unsqueeze(2) + torch.where(eye_c, gamma.unsqueeze(-1), torch.zeros_like(exp_diff))

  # 3. Flatten (C, R) -> CR = 128 for peak Blackwell BF16 Tensor-Core GEMMs!
  bh = bsz * n_heads
  q_m = q_c.permute(0, 3, 1, 2, 4).reshape(bh, cr, n_state)      # [BH, CR, N]
  k_m_t = k_c.permute(0, 3, 4, 1, 2).reshape(bh, n_state, cr)    # [BH, N, CR]
  v_m = v_c.permute(0, 3, 1, 2, 4).reshape(bh, cr, p_dim).to(dtype)  # [BH, CR, P]

  g_qk = torch.bmm(q_m, k_m_t).float().view(bsz, n_heads, cr, cr)
  mask_cr = mask_l.repeat_interleave(r_rank, dim=2).repeat_interleave(r_rank, dim=3) if r_rank > 1 else mask_l
  g_masked = (g_qk * mask_cr).to(dtype).reshape(bh, cr, cr)
  y_intra = torch.bmm(g_masked, v_m).float()  # [BH, CR, P]

  # 4. Inter-chunk contribution from H_tilde
  same_prev_all = (doc_ids_c == prev_doc_id.unsqueeze(1)).float().unsqueeze(1)  # [B, 1, C]
  exp_cs = torch.exp(cs) * same_prev_all  # [B, H, C]
  exp_cs_cr = (exp_cs.repeat_interleave(r_rank, dim=2) if r_rank > 1 else exp_cs).reshape(bh, cr, 1)
  qh = torch.bmm(q_m, h_tilde.to(dtype).reshape(bh, n_state, p_dim)).float()  # [BH, CR, P]
  y_inter = exp_cs_cr * qh

  # 5. Skip connection + restore [B, C, R, H, P]
  d_bcast = d_skip.float().view(1, n_heads, 1, 1).expand(bsz, n_heads, 1, 1).reshape(bh, 1, 1)
  y_m = (y_intra + y_inter + d_bcast * v_m.float()).view(bsz, n_heads, c_len, r_rank, p_dim)
  y_c = y_m.permute(0, 2, 3, 1, 4)

  # 6. End-of-subchunk state update
  l_last = mask_l[:, :, -1, :]  # [B, H, C]
  l_last_cr = (l_last.repeat_interleave(r_rank, dim=2) if r_rank > 1 else l_last).reshape(bh, 1, cr)
  k_weighted = (k_m_t.float() * l_last_cr).to(dtype)  # [BH, N, CR]
  h_chunk = torch.bmm(k_weighted, v_m).float().view(bsz, n_heads, n_state, p_dim)
  h_new = exp_cs[:, :, -1].unsqueeze(-1).unsqueeze(-1) * h_tilde + h_chunk
  return y_c, h_new, k_c[:, -1], v_c[:, -1]


class Mamba3MixerCUDA(nn.Module):
  def __init__(self, cfg: LoomYAMv3CUDAConfig):
    super().__init__()
    self.cfg = cfg
    d_inner = cfg.mamba3_d_inner
    d_state = cfg.mamba3_d_state
    headdim = cfg.mamba3_headdim
    nheads = cfg.mamba3_nheads
    ngroups = cfg.mamba3_ngroups
    r = cfg.mamba3_mimo_rank
    s_rot = cfg.mamba3_num_rope_angles

    d_in_proj = 2 * d_inner + 2 * d_state * ngroups * r + 3 * nheads + s_rot
    self.in_proj = nn.Linear(cfg.d_model, d_in_proj, bias=False)
    self.out_proj = nn.Linear(nheads * headdim, cfg.d_model, bias=False)

    # Log-uniform dt_bias initialization matching official mamba3.py
    u = torch.rand(nheads, dtype=torch.float32)
    dt = torch.exp(u * (math.log(cfg.mamba3_dt_max) - math.log(cfg.mamba3_dt_min)) + math.log(cfg.mamba3_dt_min))
    dt = torch.clamp_min(dt, cfg.mamba3_dt_init_floor)
    inv_sp = dt + torch.log(-torch.expm1(-dt))
    self.dt_bias = nn.Parameter(inv_sp)

    self.b_bias = nn.Parameter(torch.ones(nheads, r, d_state, dtype=torch.float32))
    self.c_bias = nn.Parameter(torch.ones(nheads, r, d_state, dtype=torch.float32))
    self.b_norm_scale = nn.Parameter(torch.ones(d_state, dtype=torch.float32))
    self.c_norm_scale = nn.Parameter(torch.ones(d_state, dtype=torch.float32))
    if r > 1:
      self.mimo_x = nn.Parameter(torch.full((nheads, r, headdim), 1.0 / r, dtype=torch.float32))
      self.mimo_z = nn.Parameter(torch.ones(nheads, r, headdim, dtype=torch.float32))
      self.mimo_o = nn.Parameter(torch.full((nheads, r, headdim), 1.0 / r, dtype=torch.float32))
    self.d_skip = nn.Parameter(torch.ones(nheads, dtype=torch.float32))
    if cfg.mamba3_outproj_norm:
      self.out_norm_scale = nn.Parameter(torch.ones(nheads, headdim, dtype=torch.float32))

  def forward_chunk_doc(
      self, u: torch.Tensor, state: Mamba3State, doc_ids_c: torch.Tensor, prev_doc_id: torch.Tensor
  ) -> tuple[torch.Tensor, Mamba3State]:
    cfg = self.cfg
    bsz, w, _ = u.shape
    h = cfg.mamba3_nheads
    n = cfg.mamba3_d_state
    p = cfg.mamba3_headdim
    g = cfg.mamba3_ngroups
    r = cfg.mamba3_mimo_rank
    s_rot = cfg.mamba3_num_rope_angles
    d_inner = cfg.mamba3_d_inner
    bc_dim = n * g * r

    proj = self.in_proj(u)
    z, x, b_raw, c_raw, dd_dt, dd_a, trap_raw, angles_raw = torch.split(
        proj, [d_inner, d_inner, bc_dim, bc_dim, h, h, h, s_rot], dim=-1
    )
    z = z.view(bsz, w, h, p)
    x = x.view(bsz, w, h, p)
    b_raw = b_raw.view(bsz, w, r, g, n)
    c_raw = c_raw.view(bsz, w, r, g, n)

    a_val = -torch.clamp_min(heavy_tail_activation(dd_a.float()), cfg.mamba3_a_floor)
    dt = F.softplus(dd_dt.float() + self.dt_bias.view(1, 1, h))
    adt = a_val * dt
    lam = torch.sigmoid(trap_raw.float())

    b_norm = rms_norm_f32(b_raw, self.b_norm_scale, eps=1e-5).to(u.dtype)
    c_norm = rms_norm_f32(c_raw, self.c_norm_scale, eps=1e-5).to(u.dtype)
    if g < h:
      b_norm = b_norm.repeat_interleave(h // g, dim=3)
      c_norm = c_norm.repeat_interleave(h // g, dim=3)
    b_bar = b_norm + self.b_bias.transpose(0, 1).view(1, 1, r, h, n).to(u.dtype)
    c_bar = c_norm + self.c_bias.transpose(0, 1).view(1, 1, r, h, n).to(u.dtype)

    # Doc-isolated cumulative RoPE phase theta_t [B, W, H, S_rot]
    dtheta = dt.unsqueeze(-1) * angles_raw.float().unsqueeze(2)
    doc_prev = torch.cat([prev_doc_id.unsqueeze(1), doc_ids_c[:, :-1]], dim=1)
    is_new = doc_ids_c != doc_prev  # [B, W]
    # Exact doc-reset cumulative sum via inclusive cumsum minus last-reset cumsum!
    cs_raw = torch.cumsum(dtheta, dim=1)  # [B, W, H, S_rot]
    # Value just BEFORE each token (0 at t=0, cs_raw[:, t-1] for t>0)
    cs_prev = torch.cat([torch.zeros_like(cs_raw[:, :1]), cs_raw[:, :-1]], dim=1)
    # Track last reset offset: carry angle_state only for tokens still in prev_doc_id!
    t_idx = torch.arange(w, device=u.device, dtype=torch.int64).unsqueeze(0).expand(bsz, w)
    reset_pos = torch.where(is_new, t_idx, torch.zeros_like(t_idx))
    last_reset = torch.cummax(reset_pos, dim=1).values  # [B, W]
    # Gather cs_prev at last_reset along dim=1
    gather_idx = last_reset.view(bsz, w, 1, 1).expand(bsz, w, h, s_rot)
    offset = torch.gather(cs_prev, 1, gather_idx)
    same_as_prev = (doc_ids_c == prev_doc_id.unsqueeze(1)).float().view(bsz, w, 1, 1)
    theta = cs_raw - offset + same_as_prev * state.angle_state.unsqueeze(1)
    next_angle = theta[:, -1]

    k_all = apply_mamba3_rope(b_bar, theta)
    q_all = apply_mamba3_rope(c_bar, theta)

    if r > 1:
      v_all = (x.float().unsqueeze(2) * self.mimo_x.transpose(0, 1).view(1, 1, r, h, p)).to(u.dtype)
      v_prev = (state.v_state.float().unsqueeze(1) * self.mimo_x.transpose(0, 1).view(1, r, h, p)).to(u.dtype)
    else:
      v_all = x.unsqueeze(2)
      v_prev = state.v_state.unsqueeze(1)

    c_sub = math.gcd(w, cfg.mamba3_chunk_size)
    import os
    if os.environ.get("YAM_FAST") == "1":
      if __package__:
        from .ssd_kernels import batched_ssd_doc
      else:
        from ssd_kernels import batched_ssd_doc
      y_all, h_cur = batched_ssd_doc(state.ssm_state, state.k_state, v_prev,
          q_all, k_all, v_all, adt, dt, lam, self.d_skip, doc_ids_c, prev_doc_id, c_sub)
    else:
      n_sub = w // c_sub
      h_cur, k_cur, v_cur, d_cur = state.ssm_state, state.k_state, v_prev, prev_doc_id
      y_parts = []
      for s_i in range(n_sub):
        s0, s1 = s_i * c_sub, (s_i + 1) * c_sub
        y_c, h_cur, k_cur, v_cur = _mamba3_ssd_subchunk_doc(
            h_cur, k_cur, v_cur,
            q_all[:, s0:s1], k_all[:, s0:s1], v_all[:, s0:s1],
            adt[:, s0:s1], dt[:, s0:s1], lam[:, s0:s1],
            self.d_skip, doc_ids_c[:, s0:s1], d_cur,
        )
        d_cur = doc_ids_c[:, s1 - 1]
        y_parts.append(y_c)
      y_all = torch.cat(y_parts, dim=1)  # [B, W, R, H, P] fp32

    if r > 1:
      z_r = z.float().unsqueeze(2) * self.mimo_z.transpose(0, 1).view(1, 1, r, h, p)
    else:
      z_r = z.float().unsqueeze(2)
    if cfg.mamba3_outproj_norm:
      y_norm = rms_norm_f32(y_all, self.out_norm_scale.view(1, 1, 1, h, p), eps=1e-5)
      y_gated = y_norm * F.silu(z_r)
    else:
      y_gated = y_all * F.silu(z_r)
    if r > 1:
      y_merged = (y_gated * self.mimo_o.transpose(0, 1).view(1, 1, r, h, p)).sum(dim=2).to(u.dtype)
    else:
      y_merged = y_gated[:, :, 0].to(u.dtype)

    out = self.out_proj(y_merged.reshape(bsz, w, h * p))
    return out, Mamba3State(ssm_state=h_cur, angle_state=next_angle, k_state=k_all[:, -1], v_state=x[:, -1])


# =============================================================================
# SwiGLU FFN Core, Strictly-Causal Joint-Softmax Attention, Trunk Core & Control
# =============================================================================
class SwiGLUFFNCoreV3(nn.Module):
  def __init__(self, cfg: LoomYAMv3CUDAConfig, write_m: bool = True):
    super().__init__()
    self.cfg = cfg
    self.write_m = write_m
    self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
    self.w_gate_up = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
    out_dim = cfg.d_model + (cfg.ffn_m_writes * cfg.head_dim if write_m else 0)
    self.w_down = nn.Linear(cfg.d_ff, out_dim, bias=False)

  def forward(self, x_f32: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor | None]:
    bsz, t_len, d_model = x_f32.shape
    x_n = self.ffn_norm(x_f32.to(dtype))
    gu = self.w_gate_up(x_n)
    h_gate, h_up = gu.chunk(2, dim=-1)
    h = F.silu(h_gate) * h_up
    if self.cfg.ffn_act_cap > 0.0:
      cap = self.cfg.ffn_act_cap
      h = (cap * torch.tanh(h.float() / cap)).to(dtype)
    out = self.w_down(h)
    if self.write_m:
      dx = out[..., :d_model]
      m_vals = out[..., d_model:].view(bsz, t_len, self.cfg.ffn_m_writes, self.cfg.head_dim)
      return dx, m_vals
    return out, None


def _bf16_masked_sdpa_with_lse(
    q: torch.Tensor,  # [B, H_kv, g, Q, d_h] bf16
    k: torch.Tensor,  # [B, H_kv, K, d_h] bf16
    v: torch.Tensor,  # [B, H_kv, K, d_h] bf16
    mask: torch.Tensor,  # [B, 1, 1, Q, K] bool
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
  """BF16 Tensor-Core GQA/MQA SDPA returning FP32 `(out, lse)` with safe zero-row handling."""
  bsz, hkv, g, q_len, dh = q.shape
  k_len = k.shape[2]
  dtype = q.dtype
  # Collapse (B, H_kv) and (g, Q) -> single peak Tensor-Core bmm!
  q_2d = q.reshape(bsz * hkv, g * q_len, dh)
  k_t = k.transpose(-1, -2).reshape(bsz * hkv, dh, k_len)
  v_2d = v.reshape(bsz * hkv, k_len, dh)

  logits = (torch.bmm(q_2d, k_t).float() * scale).view(bsz, hkv, g, q_len, k_len)
  logits = logits.masked_fill(~mask, _NEG_INF)
  lse = torch.logsumexp(logits, dim=-1)  # [B, H_kv, g, Q] fp32
  probs = torch.softmax(logits, dim=-1)
  probs = probs.masked_fill(~mask, 0.0)
  out = torch.bmm(probs.to(dtype).reshape(bsz * hkv, g * q_len, k_len), v_2d).float()
  return out.view(bsz, hkv, g, q_len, dh), lse


def strictly_causal_joint_chunk_attn_v3(
    q: torch.Tensor,             # [B, H_q, W, d_h]
    k_loc_prev: torch.Tensor,    # [B, H_loc_kv, W, d_h]
    v_loc_prev: torch.Tensor,
    k_loc_curr: torch.Tensor,
    v_loc_curr: torch.Tensor,
    k_glob_active: torch.Tensor | None,  # [B, H_glob_kv, c*W, d_h] or None on chunk 0!
    v_glob_active: torch.Tensor | None,
    doc_ids_c: torch.Tensor,     # [B, W]
    prev_loc_doc: torch.Tensor,  # [B, W]
    doc_glob_active: torch.Tensor | None,  # [B, c*W] or None on chunk 0
    chunk_idx: int,
    attn_sink: torch.Tensor,     # [H_q]
    cfg: LoomYAMv3CUDAConfig,
) -> torch.Tensor:
  import os
  if q.is_cuda and os.getenv("YAM_FAST") == "1" and os.getenv("YAM_FAST_ATTN", "1") == "1":
    if __package__:
      from .attention_kernels import joint_chunk_attention
    else:
      from attention_kernels import joint_chunk_attention
    return joint_chunk_attention(q, k_loc_prev, v_loc_prev, k_loc_curr, v_loc_curr,
                                 k_glob_active, v_glob_active, doc_ids_c, prev_loc_doc,
                                 doc_glob_active, chunk_idx, attn_sink)
  bsz, n_heads, w, dh = q.shape
  scale = dh ** -0.5

  # 1. Local SWA-W (GQA-2)
  q_loc = q.view(bsz, cfg.n_kv_heads, cfg.kv_groups, w, dh)
  k_loc = torch.cat([k_loc_prev, k_loc_curr], dim=2)
  v_loc = torch.cat([v_loc_prev, v_loc_curr], dim=2)
  loc_doc = torch.cat([prev_loc_doc, doc_ids_c], dim=1)  # [B, 2W]

  q_pos = chunk_idx * w + torch.arange(w, device=q.device, dtype=torch.int32).unsqueeze(1)
  loc_pos = (chunk_idx - 1) * w + torch.arange(2 * w, device=q.device, dtype=torch.int32).unsqueeze(0)
  loc_causal = (loc_pos >= 0) & (loc_pos < q_pos) & (loc_pos >= (q_pos - w + 1))
  loc_same = doc_ids_c.unsqueeze(-1) == loc_doc.unsqueeze(1)
  loc_mask = loc_causal.unsqueeze(0) & loc_same
  has_loc = loc_mask.any(dim=-1).unsqueeze(1)  # [B, 1, W]

  out_loc_g, lse_loc_g = _bf16_masked_sdpa_with_lse(q_loc, k_loc, v_loc, loc_mask.view(bsz, 1, 1, w, 2 * w), scale)
  out_loc = out_loc_g.view(bsz, n_heads, w, dh)
  lse_loc = lse_loc_g.view(bsz, n_heads, w)

  # 2. Global MQA (ONLY over active past chunks 0..c-1 -> 2x fewer FLOPs & HBM reads!)
  if chunk_idx == 0 or k_glob_active is None:
    sink_scale = torch.sigmoid(lse_loc - attn_sink.float().view(1, n_heads, 1))
    out = torch.where(has_loc.unsqueeze(-1), out_loc * sink_scale.unsqueeze(-1), torch.zeros_like(out_loc))
    return out.to(q.dtype)

  q_glob = q.view(bsz, cfg.n_global_kv_heads, cfg.global_kv_groups, w, dh)
  t_act = k_glob_active.shape[2]
  glob_pos = torch.arange(t_act, device=q.device, dtype=torch.int32).unsqueeze(0)
  glob_causal = glob_pos <= (q_pos - w)
  glob_same = doc_ids_c.unsqueeze(-1) == doc_glob_active.unsqueeze(1)
  glob_mask = glob_causal.unsqueeze(0) & glob_same
  has_glob = glob_mask.any(dim=-1).unsqueeze(1)  # [B, 1, W]

  out_glob_g, lse_glob_g = _bf16_masked_sdpa_with_lse(
      q_glob, k_glob_active, v_glob_active, glob_mask.view(bsz, 1, 1, w, t_act), scale
  )
  out_glob = out_glob_g.view(bsz, n_heads, w, dh)
  lse_glob = lse_glob_g.view(bsz, n_heads, w)

  # 3. Exact NaN-safe Joint-Softmax merge + zero-value LSE attention sink
  lse_loc_eff = torch.where(has_loc, lse_loc, torch.full_like(lse_loc, _NEG_INF))
  lse_glob_eff = torch.where(has_glob, lse_glob, torch.full_like(lse_glob, _NEG_INF))
  m_max = torch.maximum(lse_loc_eff, lse_glob_eff)
  w_loc = torch.where(has_loc, torch.exp(lse_loc_eff - m_max), torch.zeros_like(lse_loc))
  w_glob = torch.where(has_glob, torch.exp(lse_glob_eff - m_max), torch.zeros_like(lse_glob))
  denom = torch.clamp_min(w_loc + w_glob, 1e-30)
  out = (w_loc.unsqueeze(-1) * out_loc + w_glob.unsqueeze(-1) * out_glob) / denom.unsqueeze(-1)
  lse_joint = m_max + torch.log(denom)
  sink_scale = torch.sigmoid(lse_joint - attn_sink.float().view(1, n_heads, 1))
  has_any = has_loc | has_glob
  out = torch.where(has_any.unsqueeze(-1), out * sink_scale.unsqueeze(-1), torch.zeros_like(out))
  return out.to(q.dtype)


class TrunkBlockCoreV3(nn.Module):
  """Weight-tied 2-layer Trunk Block core (`1 Mamba-3 MIMO + FFN` + `1 Loom-Attn + FFN`)."""

  def __init__(self, cfg: LoomYAMv3CUDAConfig):
    super().__init__()
    self.cfg = cfg
    eps = cfg.rms_norm_eps
    hq, hkv, dh = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim

    self.mamba_norm = RMSNorm(cfg.d_model, eps=eps)
    self.mamba = Mamba3MixerCUDA(cfg)
    self.m_head_proj = nn.Linear(cfg.d_model, cfg.mamba3_nheads * dh, bias=False)
    self.mamba_ffn = SwiGLUFFNCoreV3(cfg, write_m=True)

    self.attn_norm = RMSNorm(cfg.d_model, eps=eps)
    self.w_q_ctrl = nn.Linear(cfg.d_model, hq * dh, bias=False)
    self.w_k_ctrl = nn.Linear(cfg.d_model, hkv * dh, bias=False)
    self.w_gate = nn.Linear(cfg.d_model, hq, bias=False)
    self.w_o = nn.Linear(hq * dh, cfg.d_model, bias=False)
    self.q_norm = RMSNorm(dh, eps=eps)
    self.k_loc_norm = RMSNorm(dh, eps=eps)
    self.q_m_scale_logit = nn.Parameter(torch.zeros(hq, dh, dtype=torch.float32))
    self.k_m_scale_logit = nn.Parameter(torch.zeros(hkv, dh, dtype=torch.float32))
    self.attn_sink = nn.Parameter(torch.zeros(hq, dtype=torch.float32))
    self.conv_k_loc = _identity_conv_param((cfg.kv_conv_kernel, hkv, dh))
    self.conv_v_loc = _identity_conv_param((cfg.kv_conv_kernel, hkv, dh))
    self.attn_ffn = SwiGLUFFNCoreV3(cfg, write_m=True)


class ExecBlockControlV3(nn.Module):
  """Per-execution lightweight routing (`ctrl_rank=128`) + Depth-Scaled Sandwich post-norms."""

  def __init__(self, cfg: LoomYAMv3CUDAConfig):
    super().__init__()
    hq, hkv, dh = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    self.mshift = LoomMShiftV3(cfg.d_model, cfg.loom_d_k)
    self.mamba_ports = LoomPortGenerator(cfg.d_model, cfg.mamba3_nheads, cfg.loom_d_k, cfg.loom_ctrl_rank, cfg.loom_dyn_gate_init_bias, cfg.rms_norm_eps)
    self.mamba_ffn_ports = LoomPortGenerator(cfg.d_model, cfg.ffn_m_writes, cfg.loom_d_k, cfg.loom_ctrl_rank, cfg.loom_dyn_gate_init_bias, cfg.rms_norm_eps)
    self.attn_ports = LoomPortGenerator(cfg.d_model, 3 * hq + 2 * hkv, cfg.loom_d_k, cfg.loom_ctrl_rank, cfg.loom_dyn_gate_init_bias, cfg.rms_norm_eps)
    self.attn_ffn_ports = LoomPortGenerator(cfg.d_model, cfg.ffn_m_writes, cfg.loom_d_k, cfg.loom_ctrl_rank, cfg.loom_dyn_gate_init_bias, cfg.rms_norm_eps)

    self.post_mamba_x = nn.Parameter(torch.ones(cfg.d_model, dtype=torch.float32))
    self.post_mamba_m = nn.Parameter(torch.ones(dh, dtype=torch.float32))
    self.post_mffn_x = nn.Parameter(torch.ones(cfg.d_model, dtype=torch.float32))
    self.post_mffn_m = nn.Parameter(torch.ones(dh, dtype=torch.float32))
    self.post_attn_x = nn.Parameter(torch.ones(cfg.d_model, dtype=torch.float32))
    self.post_attn_m = nn.Parameter(torch.ones(dh, dtype=torch.float32))
    self.post_affn_x = nn.Parameter(torch.ones(cfg.d_model, dtype=torch.float32))
    self.post_affn_m = nn.Parameter(torch.ones(dh, dtype=torch.float32))


def run_trunk_block(
    core: TrunkBlockCoreV3,
    ctrl: ExecBlockControlV3,
    x_f32: torch.Tensor,
    m_f32: torch.Tensor,
    doc_ids_c: torch.Tensor,
    doc_pos_c: torch.Tensor,
    prev_doc_id: torch.Tensor,
    prev_conv_doc_ids: torch.Tensor,
    prev_loc_doc: torch.Tensor,
    chunk_idx: int,
    write_idx_start: int,
    prev_mamba: Mamba3State,
    prev_m_last: torch.Tensor,
    k_loc_prev: torch.Tensor,
    v_loc_prev: torch.Tensor,
    conv_k_prev: torch.Tensor,
    conv_v_prev: torch.Tensor,
    k_glob_active: torch.Tensor | None,
    v_glob_active: torch.Tensor | None,
    doc_glob_active: torch.Tensor | None,
    cfg: LoomYAMv3CUDAConfig,
    dtype: torch.dtype,
):
  bsz, w, _ = x_f32.shape
  hq, hkv, dh = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
  eps = cfg.rms_norm_eps

  # --- Layer 0: MShift + Mamba-3 MIMO + FFN ---
  x_n0 = core.mamba_norm(x_f32.to(dtype))
  if cfg.loom_mshift_at_block_start:
    m_f32, next_m_last = ctrl.mshift(m_f32, x_n0, prev_m_last, doc_ids_c, prev_doc_id)
  else:
    next_m_last = m_f32[:, -1]

  y_mamba, next_mamba = core.mamba.forward_chunk_doc(x_n0, prev_mamba, doc_ids_c, prev_doc_id)
  m_heads = core.m_head_proj(y_mamba).view(bsz, w, cfg.mamba3_nheads, dh)
  wk_m = ctrl.mamba_ports(x_n0)
  x_f32 = depth_scaled_x_update(x_f32, y_mamba, ctrl.post_mamba_x, write_idx_start, eps)
  m_f32 = depth_scaled_m_update(m_f32, wk_m, m_heads, ctrl.post_mamba_m, write_idx_start, eps)

  dx_mf, mv_mf = core.mamba_ffn(x_f32, dtype)
  wk_mf = ctrl.mamba_ffn_ports(x_f32.to(dtype))
  x_f32 = depth_scaled_x_update(x_f32, dx_mf, ctrl.post_mffn_x, write_idx_start + 1, eps)
  m_f32 = depth_scaled_m_update(m_f32, wk_mf, mv_mf, ctrl.post_mffn_m, write_idx_start + 1, eps)

  # --- Layer 1: Loom-Attn (Local SWA-256 GQA-2 + Global MQA-1) + XSA+ + FFN ---
  x_n1 = core.attn_norm(x_f32.to(dtype))
  all_ports = ctrl.attn_ports(x_n1)
  n_read = 2 * hq + 2 * hkv
  reads = normalized_mread(m_f32, all_ports[:, :, :n_read, :], dtype, eps)
  write_keys = all_ports[:, :, n_read:, :]

  q_m = reads[:, :, :hq, :]
  k_m = reads[:, :, hq : hq + hkv, :]
  v_m = reads[:, :, hq + hkv : hq + 2 * hkv, :]
  o_bypass = reads[:, :, hq + 2 * hkv :, :]

  g_q = (2.0 * torch.sigmoid(core.q_m_scale_logit)).to(dtype).view(1, 1, hq, dh)
  g_k = (2.0 * torch.sigmoid(core.k_m_scale_logit)).to(dtype).view(1, 1, hkv, dh)
  q = g_q * q_m + core.w_q_ctrl(x_n1).view(bsz, w, hq, dh)
  k_loc = g_k * k_m + core.w_k_ctrl(x_n1).view(bsz, w, hkv, dh)
  v_loc = v_m
  gate_logits = core.w_gate(x_n1)

  k_loc, next_ck = causal_conv1d_short_doc(k_loc, core.conv_k_loc, conv_k_prev, doc_ids_c, prev_conv_doc_ids)
  v_loc, next_cv = causal_conv1d_short_doc(v_loc, core.conv_v_loc, conv_v_prev, doc_ids_c, prev_conv_doc_ids)

  q = apply_partial_rope(core.q_norm(q), doc_pos_c, cfg.rope_fraction, cfg.rope_theta)
  k_loc = apply_partial_rope(core.k_loc_norm(k_loc), doc_pos_c, cfg.rope_fraction, cfg.rope_theta)

  q_h = q.transpose(1, 2)
  k_loc_h = k_loc.transpose(1, 2)
  v_loc_h = v_loc.transpose(1, 2)

  attn_h = strictly_causal_joint_chunk_attn_v3(
      q_h, k_loc_prev, v_loc_prev, k_loc_h, v_loc_h,
      k_glob_active, v_glob_active, doc_ids_c, prev_loc_doc, doc_glob_active,
      chunk_idx, core.attn_sink, cfg,
  )
  attn_h = apply_attn_xsa(attn_h, v_loc_h, cfg.attn_xsa_mode, eps)
  g_sig = torch.sigmoid(gate_logits.float()).unsqueeze(-1)
  o_heads = (attn_h.transpose(1, 2).float() * g_sig + o_bypass.float()).to(dtype)

  dx_a = core.w_o(o_heads.reshape(bsz, w, hq * dh))
  x_f32 = depth_scaled_x_update(x_f32, dx_a, ctrl.post_attn_x, write_idx_start + 2, eps)
  m_f32 = depth_scaled_m_update(m_f32, write_keys, o_heads, ctrl.post_attn_m, write_idx_start + 2, eps)

  dx_af, mv_af = core.attn_ffn(x_f32, dtype)
  wk_af = ctrl.attn_ffn_ports(x_f32.to(dtype))
  x_f32 = depth_scaled_x_update(x_f32, dx_af, ctrl.post_affn_x, write_idx_start + 3, eps)
  m_f32 = depth_scaled_m_update(m_f32, wk_af, mv_af, ctrl.post_affn_m, write_idx_start + 3, eps)

  return x_f32, m_f32, next_mamba, next_m_last, k_loc_h, v_loc_h, next_ck, next_cv


# =============================================================================
# Direct Global MQA Writer & External Engram Gate (@L02)
# =============================================================================
class GlobalMQAWriterV3(nn.Module):
  def __init__(self, cfg: LoomYAMv3CUDAConfig, apply_rope: bool = True):
    super().__init__()
    self.cfg = cfg
    self.apply_rope_flag = apply_rope
    hkv, dh = cfg.n_global_kv_heads, cfg.head_dim
    eps = cfg.rms_norm_eps
    self.kv_x_norm = RMSNorm(cfg.d_model, eps=eps)
    self.kv_mread_ports = LoomPortGenerator(cfg.d_model, 2 * hkv, cfg.loom_d_k, cfg.loom_ctrl_rank, cfg.loom_dyn_gate_init_bias, eps)
    self.k_m_scale_logit = nn.Parameter(torch.zeros(hkv, dh, dtype=torch.float32))
    self.w_k_ctrl = nn.Linear(cfg.d_model, hkv * dh, bias=False)
    self.w_v_ctrl = nn.Linear(cfg.d_model, hkv * dh, bias=False)
    self.conv_k_glob = _identity_conv_param((cfg.kv_conv_kernel, hkv, dh))
    self.conv_v_glob = _identity_conv_param((cfg.kv_conv_kernel, hkv, dh))
    self.k_glob_norm = RMSNorm(dh, eps=eps)

  def forward(
      self, x_f32: torch.Tensor, m_f32: torch.Tensor, doc_pos_c: torch.Tensor, doc_ids_c: torch.Tensor,
      prev_ck: torch.Tensor, prev_cv: torch.Tensor, prev_conv_doc: torch.Tensor, dtype: torch.dtype
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cfg = self.cfg
    bsz, w, _ = x_f32.shape
    hkv, dh = cfg.n_global_kv_heads, cfg.head_dim
    x_n = self.kv_x_norm(x_f32.to(dtype))
    reads = normalized_mread(m_f32, self.kv_mread_ports(x_n), dtype, cfg.rms_norm_eps)
    k_m, v_m = reads[:, :, :hkv, :], reads[:, :, hkv:, :]

    g_k = (2.0 * torch.sigmoid(self.k_m_scale_logit)).to(dtype).view(1, 1, hkv, dh)
    k_raw = g_k * k_m + self.w_k_ctrl(x_n).view(bsz, w, hkv, dh)
    v_raw = v_m + self.w_v_ctrl(x_n).view(bsz, w, hkv, dh)

    k_raw, next_ck = causal_conv1d_short_doc(k_raw, self.conv_k_glob, prev_ck, doc_ids_c, prev_conv_doc)
    v_raw, next_cv = causal_conv1d_short_doc(v_raw, self.conv_v_glob, prev_cv, doc_ids_c, prev_conv_doc)

    k_out = self.k_glob_norm(k_raw)
    if self.apply_rope_flag:
      k_out = apply_partial_rope(k_out, doc_pos_c, cfg.rope_fraction, cfg.rope_theta)
    return k_out.transpose(1, 2), v_raw.transpose(1, 2), next_ck, next_cv


class ExternalEngramGateV3(nn.Module):
  def __init__(self, cfg: LoomYAMv3CUDAConfig):
    super().__init__()
    self.cfg = cfg
    d_model = cfg.d_model
    eps = cfg.rms_norm_eps
    self.x_norm = RMSNorm(d_model, eps=eps)
    self.e23_norm = RMSNorm(cfg.external_engram_dim_23, eps=eps)
    self.e2_norm = RMSNorm(cfg.external_engram_dim_2, eps=eps)
    self.w_k23 = nn.Linear(cfg.external_engram_dim_23, d_model, bias=False)
    self.w_v23 = nn.Linear(cfg.external_engram_dim_23, d_model, bias=False)
    self.w_k2 = nn.Linear(cfg.external_engram_dim_2, d_model, bias=False)
    self.w_v2 = nn.Linear(cfg.external_engram_dim_2, d_model, bias=False)
    # Exact step-0 identity initialization!
    nn.init.zeros_(self.w_v23.weight)
    nn.init.zeros_(self.w_v2.weight)
    self.conv_engram = _identity_conv_param((cfg.external_engram_conv_kernel, d_model))
    if cfg.external_engram_m_writes > 0:
      self.delta_to_m = nn.Linear(d_model, cfg.external_engram_m_writes * cfg.head_dim, bias=False)
      self.engram_mwrite_ports = LoomPortGenerator(
          d_model, cfg.external_engram_m_writes, cfg.loom_d_k, cfg.loom_ctrl_rank, cfg.loom_dyn_gate_init_bias, eps
      )

  def forward(
      self, x_f32: torch.Tensor, m_f32: torch.Tensor, e23: torch.Tensor, e2: torch.Tensor,
      prev_conv: torch.Tensor, doc_ids: torch.Tensor, prev_conv_doc: torch.Tensor, dtype: torch.dtype
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cfg = self.cfg
    d_model = cfg.d_model
    eps = cfg.rms_norm_eps
    x_n = self.x_norm(x_f32.to(dtype)).float()
    e23_n = self.e23_norm(e23.to(dtype))
    e2_n = self.e2_norm(e2.to(dtype))

    k23 = self.w_k23(e23_n).float()
    v23 = self.w_v23(e23_n).float()
    k23_n = k23 * torch.rsqrt(k23.square().mean(dim=-1, keepdim=True) + eps)
    g23 = torch.sigmoid((x_n * k23_n).sum(dim=-1, keepdim=True) / math.sqrt(d_model))

    k2 = self.w_k2(e2_n).float()
    v2 = self.w_v2(e2_n).float()
    k2_n = k2 * torch.rsqrt(k2.square().mean(dim=-1, keepdim=True) + eps)
    g2 = torch.sigmoid((x_n * k2_n).sum(dim=-1, keepdim=True) / math.sqrt(d_model))

    v_clean = (g23 * v23 + g2 * v2).to(dtype)
    conv_out, next_conv = causal_conv1d_short_doc(v_clean, self.conv_engram, prev_conv, doc_ids, prev_conv_doc)
    delta = F.silu(conv_out.float())
    x_out = x_f32 + delta

    if cfg.external_engram_m_writes > 0:
      bsz, w, _ = x_f32.shape
      m_vals = self.delta_to_m(delta.to(dtype)).view(bsz, w, cfg.external_engram_m_writes, cfg.head_dim)
      m_keys = self.engram_mwrite_ports(x_out.to(dtype))
      dm = torch.bmm(
          m_keys.reshape(bsz * w, cfg.external_engram_m_writes, cfg.loom_d_k).transpose(1, 2),
          m_vals.reshape(bsz * w, cfg.external_engram_m_writes, cfg.head_dim),
      ).float().view(bsz, w, cfg.loom_d_k, cfg.head_dim)
      m_out = m_f32 + dm
    else:
      m_out = m_f32
    return x_out, m_out, next_conv


# =============================================================================
# Pure YOCO Global Cross-Attention Coda (Full Parallel T-token Execution!)
# =============================================================================
class YOCOCodaAttentionLayerV3(nn.Module):
  def __init__(self, cfg: LoomYAMv3CUDAConfig, write_m: bool = True):
    super().__init__()
    self.cfg = cfg
    self.write_m = write_m
    hq, dh = cfg.n_heads, cfg.head_dim
    eps = cfg.rms_norm_eps

    self.attn_norm = RMSNorm(cfg.d_model, eps=eps)
    n_total = 2 * hq + (hq if write_m else 0)
    self.coda_ports = LoomPortGenerator(cfg.d_model, n_total, cfg.loom_d_k, cfg.loom_ctrl_rank, cfg.loom_dyn_gate_init_bias, eps)
    self.q_m_scale_logit = nn.Parameter(torch.zeros(hq, dh, dtype=torch.float32))
    self.w_q_ctrl = nn.Linear(cfg.d_model, hq * dh, bias=False)
    self.q_norm = RMSNorm(dh, eps=eps)
    self.attn_sink = nn.Parameter(torch.zeros(hq, dtype=torch.float32))
    self.w_gate = nn.Linear(cfg.d_model, hq, bias=False)
    self.w_o = nn.Linear(hq * dh, cfg.d_model, bias=False)
    self.post_attn_x = nn.Parameter(torch.ones(cfg.d_model, dtype=torch.float32))
    if write_m:
      self.post_attn_m = nn.Parameter(torch.ones(dh, dtype=torch.float32))

    self.coda_ffn = SwiGLUFFNCoreV3(cfg, write_m=write_m)
    self.post_ffn_x = nn.Parameter(torch.ones(cfg.d_model, dtype=torch.float32))
    if write_m:
      self.coda_ffn_ports = LoomPortGenerator(cfg.d_model, cfg.ffn_m_writes, cfg.loom_d_k, cfg.loom_ctrl_rank, cfg.loom_dyn_gate_init_bias, eps)
      self.post_ffn_m = nn.Parameter(torch.ones(dh, dtype=torch.float32))

  def forward(
      self,
      x_f32: torch.Tensor,   # [B, T, d_model]
      m_f32: torch.Tensor,   # [B, T, d_k, d_h]
      k_glob: torch.Tensor,  # [B, H_kv, T, d_h]
      v_glob: torch.Tensor,  # [B, H_kv, T, d_h]
      doc_pos: torch.Tensor, # [B, T]
      doc_ids: torch.Tensor, # [B, T]
      write_idx_start: int,
      dtype: torch.dtype,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    cfg = self.cfg
    bsz, t_len, _ = x_f32.shape
    hq, hkv, dh, g = cfg.n_heads, cfg.n_global_kv_heads, cfg.head_dim, cfg.global_kv_groups
    eps = cfg.rms_norm_eps

    x_n = self.attn_norm(x_f32.to(dtype))
    all_ports = self.coda_ports(x_n)
    n_read = 2 * hq
    reads = normalized_mread(m_f32, all_ports[:, :, :n_read, :], dtype, eps)
    q_m, o_bypass = reads[:, :, :hq, :], reads[:, :, hq:, :]

    g_q = (2.0 * torch.sigmoid(self.q_m_scale_logit)).to(dtype).view(1, 1, hq, dh)
    q = g_q * q_m + self.w_q_ctrl(x_n).view(bsz, t_len, hq, dh)
    q = self.q_norm(q)
    if cfg.coda_rope:
      q = apply_partial_rope(q, doc_pos, cfg.rope_fraction, cfg.rope_theta)

    import os
    if q.is_cuda and os.getenv("YAM_FAST") == "1" and os.getenv("YAM_FAST_ATTN", "1") == "1":
      if __package__:
        from .attention_kernels import yoco_attention
      else:
        from attention_kernels import yoco_attention
      out_h = yoco_attention(q.transpose(1, 2), k_glob, v_glob, doc_ids, self.attn_sink)
    else:
      # Reference attention, blocked along query time.
      q_g = q.transpose(1, 2).view(bsz, hkv, g, t_len, dh)
      k_pos = torch.arange(t_len, device=q.device, dtype=torch.int32).unsqueeze(0)
      scale = dh ** -0.5
      q_blk = min(512, t_len)
      out_parts = []
      for s0 in range(0, t_len, q_blk):
        s1 = min(s0 + q_blk, t_len)
        q_pos_b = torch.arange(s0, s1, device=q.device, dtype=torch.int32).unsqueeze(1)
        k_end = max(s1, 1)
        causal = k_pos[:, :k_end] < q_pos_b
        same = doc_ids[:, s0:s1].unsqueeze(-1) == doc_ids[:, :k_end].unsqueeze(1)
        mask_b = causal.unsqueeze(0) & same
        has_any = mask_b.any(dim=-1).view(bsz, 1, 1, s1 - s0, 1)
        o_b, lse_b = _bf16_masked_sdpa_with_lse(
            q_g[:, :, :, s0:s1, :], k_glob[:, :, :k_end, :], v_glob[:, :, :k_end, :],
            mask_b.view(bsz, 1, 1, s1 - s0, k_end), scale,
        )
        sink_s = torch.sigmoid(lse_b - self.attn_sink.float().view(1, hkv, g, 1)).unsqueeze(-1)
        o_b = torch.where(has_any, o_b * sink_s, torch.zeros_like(o_b)).view(bsz, hq, s1 - s0, dh)
        out_parts.append(o_b)
      out_h = torch.cat(out_parts, dim=2)  # [B, H_q, T, d_h] fp32
    out_h = apply_attn_xsa(out_h, v_glob, cfg.attn_xsa_mode, eps)
    g_sig = torch.sigmoid(self.w_gate(x_n).float()).unsqueeze(-1)
    o_heads = (out_h.transpose(1, 2).float() * g_sig + o_bypass.float()).to(dtype)

    dx_a = self.w_o(o_heads.reshape(bsz, t_len, hq * dh))
    x_f32 = depth_scaled_x_update(x_f32, dx_a, self.post_attn_x, write_idx_start, eps)
    if self.write_m:
      m_f32 = depth_scaled_m_update(m_f32, all_ports[:, :, n_read:, :], o_heads, self.post_attn_m, write_idx_start, eps)

    dx_f, mv_f = self.coda_ffn(x_f32, dtype)
    x_f32 = depth_scaled_x_update(x_f32, dx_f, self.post_ffn_x, write_idx_start + 1, eps)
    if self.write_m and mv_f is not None:
      wk_f = self.coda_ffn_ports(x_f32.to(dtype))
      m_f32 = depth_scaled_m_update(m_f32, wk_f, mv_f, self.post_ffn_m, write_idx_start + 1, eps)
    return x_f32, m_f32


# =============================================================================
# Top-Level Loom-YAM v3 PyTorch/CUDA Model
# =============================================================================
class LoomYAMv3CUDAModel(nn.Module):
  def __init__(self, cfg: LoomYAMv3CUDAConfig):
    super().__init__()
    self.cfg = cfg
    self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
    nn.init.normal_(self.tok_emb.weight, std=0.02)

    if cfg.donor_embed_dim > 0:
      self.donor_norm = RMSNorm(cfg.donor_embed_dim, eps=cfg.rms_norm_eps)
      self.donor_proj = nn.Linear(cfg.donor_embed_dim, cfg.d_model, bias=False)

    self.emb_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
    self.m_init_proj = nn.Linear(cfg.d_model, cfg.loom_d_k * cfg.head_dim, bias=False)
    self.m_init_scale = nn.Parameter(torch.ones(cfg.head_dim, dtype=torch.float32))

    # Weight-tied physical Trunk Block cores (4) + per-execution Controls (7 at K=2)
    self.trunk_cores = nn.ModuleList([TrunkBlockCoreV3(cfg) for _ in range(cfg.n_trunk_blocks)])
    self.exec_ctrls = nn.ModuleList([ExecBlockControlV3(cfg) for _ in range(cfg.n_exec_trunk_blocks)])

    # 6 native Global MQA writers (g0..g3 trunk RoPE-matched, g4..g5 coda toggle on coda_rope)
    coda_grps = set(cfg.coda_kv_group_of_layer)
    self.glob_kv_writers = nn.ModuleList([
        GlobalMQAWriterV3(cfg, apply_rope=(g not in coda_grps) or cfg.coda_rope)
        for g in range(cfg.n_global_kv_groups)
    ])

    if cfg.use_external_engram:
      self.ext_engram = ExternalEngramGateV3(cfg)

    self.coda_layers = nn.ModuleList([
        YOCOCodaAttentionLayerV3(cfg, write_m=(i < cfg.n_coda_layers - 1))
        for i in range(cfg.n_coda_layers)
    ])
    self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
    if not cfg.tie_embeddings:
      self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
      nn.init.normal_(self.lm_head.weight, std=0.02)

    # Standard scaled linear init (matches Flax lecun_normal / small std for clean Muon start)
    self._init_weights()
    with torch.no_grad():
      first = {}
      for e, phys in enumerate(cfg.trunk_block_schedule):
        src = first.setdefault(phys, e)
        if src != e:
          self.exec_ctrls[e].load_state_dict(self.exec_ctrls[src].state_dict())
          for name, p in self.exec_ctrls[e].named_parameters():
            if name.endswith('static_ports'):
              p.add_(torch.randn_like(p), alpha=0.02)

  def _init_weights(self):
    for name, mod in self.named_modules():
      if isinstance(mod, nn.Linear):
        if name.endswith(("w_v23", "w_v2")):
          nn.init.zeros_(mod.weight)
        elif name != "lm_head":
          nn.init.normal_(mod.weight, mean=0.0, std=1.0 / math.sqrt(mod.in_features))

  def load_svd_lm_head(self, lm_svd: torch.Tensor):
    """Load RMS=0.02 SVD-512 warm-start [V_out, d_model] into untied lm_head."""
    assert not self.cfg.tie_embeddings
    with torch.no_grad():
      self.lm_head.weight.copy_(lm_svd.to(self.lm_head.weight.dtype))

  def forward_hidden(
      self,
      input_ids: torch.Tensor,
      engram_23: torch.Tensor | None = None,
      donor_embed: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.autocast(device_type=input_ids.device.type, dtype=torch.bfloat16, enabled=input_ids.is_cuda):
      return self._forward_hidden_impl(input_ids, engram_23, donor_embed)

  def _forward_hidden_impl(self, input_ids, engram_23, donor_embed):
    cfg = self.cfg
    bsz, seq_len = input_ids.shape
    w = cfg.chunk_size
    if seq_len % w:
      raise ValueError('Input length must be a multiple of the recurrent chunk size')
    m_chunks = seq_len // w
    device = input_ids.device
    dtype = torch.bfloat16 if input_ids.is_cuda else torch.float32

    doc_ids, doc_pos = make_doc_ids_and_positions(input_ids, cfg.eos_token_id)

    tok_emb = self.tok_emb(input_ids).to(dtype)
    if cfg.donor_embed_dim > 0 and donor_embed is not None:
      tok_emb = tok_emb + self.donor_proj(self.donor_norm(donor_embed.to(dtype)))

    has_ext = cfg.use_external_engram and (engram_23 is not None)
    if has_ext:
      e23_all = engram_23.to(dtype)
      e2_all = e23_all[..., : cfg.external_engram_dim_2]
    else:
      e23_all = e2_all = None

    n_eb = cfg.n_exec_trunk_blocks
    n_g = cfg.n_global_kv_groups
    k_pad = max(cfg.kv_conv_kernel - 1, 0)
    e_pad = max(cfg.external_engram_conv_kernel - 1, 0)

    # Recurrent chunk-boundary states (lightweight!)
    prev_loc_k = [torch.zeros((bsz, cfg.n_kv_heads, w, cfg.head_dim), dtype=dtype, device=device) for _ in range(n_eb)]
    prev_loc_v = [torch.zeros((bsz, cfg.n_kv_heads, w, cfg.head_dim), dtype=dtype, device=device) for _ in range(n_eb)]
    prev_ck = [torch.zeros((bsz, k_pad, cfg.n_kv_heads, cfg.head_dim), dtype=dtype, device=device) for _ in range(n_eb)]
    prev_cv = [torch.zeros((bsz, k_pad, cfg.n_kv_heads, cfg.head_dim), dtype=dtype, device=device) for _ in range(n_eb)]
    prev_gck = [torch.zeros((bsz, k_pad, cfg.n_global_kv_heads, cfg.head_dim), dtype=dtype, device=device) for _ in range(n_g)]
    prev_gcv = [torch.zeros((bsz, k_pad, cfg.n_global_kv_heads, cfg.head_dim), dtype=dtype, device=device) for _ in range(n_g)]
    prev_mamba = [
        Mamba3State(
            ssm_state=torch.zeros((bsz, cfg.mamba3_nheads, cfg.mamba3_d_state, cfg.mamba3_headdim), dtype=torch.float32, device=device),
            angle_state=torch.zeros((bsz, cfg.mamba3_nheads, cfg.mamba3_num_rope_angles), dtype=torch.float32, device=device),
            k_state=torch.zeros((bsz, cfg.mamba3_mimo_rank, cfg.mamba3_nheads, cfg.mamba3_d_state), dtype=dtype, device=device),
            v_state=torch.zeros((bsz, cfg.mamba3_nheads, cfg.mamba3_headdim), dtype=dtype, device=device),
        )
        for _ in range(n_eb)
    ]
    prev_m_shift = [torch.zeros((bsz, cfg.loom_d_k, cfg.head_dim), dtype=torch.float32, device=device) for _ in range(n_eb)]
    prev_eng_conv = torch.zeros((bsz, e_pad, cfg.d_model), dtype=dtype, device=device)
    prev_loc_doc = torch.full((bsz, w), -1, dtype=torch.int32, device=device)

    # Global MQA chunk history lists (zero in-place mutation -> 100% autograd + torch.compile clean!)
    k_glob_chunks: list[list[torch.Tensor]] = [[] for _ in range(n_g)]
    v_glob_chunks: list[list[torch.Tensor]] = [[] for _ in range(n_g)]
    x_chunks_out: list[torch.Tensor] = []
    m_chunks_out: list[torch.Tensor] = []

    use_ckpt = self.training and cfg.grad_checkpoint_blocks

    for c in range(m_chunks):
      s0, s1 = c * w, (c + 1) * w
      tok_c = tok_emb[:, s0:s1]
      doc_c = doc_ids[:, s0:s1]
      pos_c = doc_pos[:, s0:s1]

      prev_doc_id = prev_loc_doc[:, -1]
      prev_conv_doc = prev_loc_doc[:, -k_pad:] if k_pad > 0 else prev_loc_doc[:, :0]
      prev_eng_doc = prev_loc_doc[:, -e_pad:] if e_pad > 0 else prev_loc_doc[:, :0]

      # Write n = 1: exact unit-RMS FP32 initial streams x and M
      x_c = self.emb_norm(tok_c).float()
      m_raw = self.m_init_proj(tok_c).view(bsz, w, cfg.loom_d_k, cfg.head_dim).float()
      m_c = m_raw * torch.rsqrt(m_raw.square().mean(dim=(-2, -1), keepdim=True) + cfg.rms_norm_eps) * self.m_init_scale.view(1, 1, 1, cfg.head_dim)

      # Concatenate active past global KV once per group for this chunk (None on chunk 0!)
      if c > 0:
        k_act = [torch.cat(k_glob_chunks[g], dim=2) for g in range(n_g)]
        v_act = [torch.cat(v_glob_chunks[g], dim=2) for g in range(n_g)]
        doc_act = doc_ids[:, :s0]
      else:
        k_act = [None] * n_g
        v_act = [None] * n_g
        doc_act = None

      x_taps: list[torch.Tensor | None] = [None] * n_g
      m_taps: list[torch.Tensor | None] = [None] * n_g

      for e_idx in range(n_eb):
        phys_b = cfg.trunk_block_schedule[e_idx]
        kv_g = cfg.trunk_kv_group_of_block[phys_b]
        w_start = 2 + 4 * e_idx
        core = self.trunk_cores[phys_b]
        ctrl = self.exec_ctrls[e_idx]

        def _blk_fn(
            x_in, m_in, sm_in, ang_in, ks_in, vs_in, ms_in, kl_in, vl_in, ck_in, cv_in, kg_in, vg_in,
            _core=core, _ctrl=ctrl, _c=c, _ws=w_start, _dc=doc_c, _pc=pos_c,
            _pd=prev_doc_id, _cd=prev_conv_doc, _ld=prev_loc_doc, _gd=doc_act,
        ):
          return run_trunk_block(
              _core, _ctrl, x_in, m_in, _dc, _pc, _pd, _cd, _ld,
              _c, _ws, Mamba3State(sm_in, ang_in, ks_in, vs_in), ms_in, kl_in, vl_in, ck_in, cv_in,
              kg_in, vg_in, _gd, cfg, dtype,
          )

        mp = prev_mamba[e_idx]
        if use_ckpt:
          x_c, m_c, nm, nms, nkl, nvl, nck, ncv = grad_checkpoint(
              _blk_fn,
              x_c, m_c, mp.ssm_state, mp.angle_state, mp.k_state, mp.v_state,
              prev_m_shift[e_idx], prev_loc_k[e_idx], prev_loc_v[e_idx], prev_ck[e_idx], prev_cv[e_idx],
              k_act[kv_g], v_act[kv_g],
              use_reentrant=False,
          )
        else:
          x_c, m_c, nm, nms, nkl, nvl, nck, ncv = _blk_fn(
              x_c, m_c, mp.ssm_state, mp.angle_state, mp.k_state, mp.v_state,
              prev_m_shift[e_idx], prev_loc_k[e_idx], prev_loc_v[e_idx], prev_ck[e_idx], prev_cv[e_idx],
              k_act[kv_g], v_act[kv_g],
          )

        prev_mamba[e_idx] = nm
        prev_m_shift[e_idx] = nms
        prev_loc_k[e_idx] = nkl
        prev_loc_v[e_idx] = nvl
        prev_ck[e_idx] = nck
        prev_cv[e_idx] = ncv

        # Fire External Engram Gate ONCE right after Prologue B0!
        if has_ext and e_idx == cfg.external_engram_after_exec_block:
          x_c, m_c, prev_eng_conv = self.ext_engram(
              x_c, m_c, e23_all[:, s0:s1], e2_all[:, s0:s1], prev_eng_conv, doc_c, prev_eng_doc, dtype
          )

        # Record any Global MQA write taps triggered after this execution block!
        for g in range(n_g):
          if cfg.kv_write_after_exec_blocks[g] == e_idx:
            x_taps[g] = x_c
            m_taps[g] = m_c

      # Direct 6-Group Global MQA write for chunk c
      for g in range(n_g):
        nk_g, nv_g, ngck, ngcv = self.glob_kv_writers[g](
            x_taps[g], m_taps[g], pos_c, doc_c, prev_gck[g], prev_gcv[g], prev_conv_doc, dtype
        )
        if cfg.kv_hop_gamma < 1.0:
          gh = cfg.kv_hop_gamma
          nk_g = gh * nk_g + (1.0 - gh) * nk_g.detach()
          nv_g = gh * nv_g + (1.0 - gh) * nv_g.detach()
        k_glob_chunks[g].append(nk_g)
        v_glob_chunks[g].append(nv_g)
        prev_gck[g] = ngck
        prev_gcv[g] = ngcv

      x_chunks_out.append(x_c)
      m_chunks_out.append(m_c)
      prev_loc_doc = doc_c

    # --- 4-Layer Pure YOCO Global Cross-Attention Coda (100% parallel across T!) ---
    x_full = torch.cat(x_chunks_out, dim=1)  # [B, T, d_model] fp32
    m_full = torch.cat(m_chunks_out, dim=1)  # [B, T, d_k, d_h] fp32
    k_glob_full = [torch.cat(k_glob_chunks[g], dim=2) for g in range(n_g)]
    v_glob_full = [torch.cat(v_glob_chunks[g], dim=2) for g in range(n_g)]

    base_write_idx = 2 + 4 * n_eb
    for i, coda_layer in enumerate(self.coda_layers):
      g_i = cfg.coda_kv_group_of_layer[i]
      wi = base_write_idx + 2 * i
      if use_ckpt:
        x_full, m_full = grad_checkpoint(
            lambda xi, mi, ki, vi, _l=coda_layer, _wi=wi: _l(xi, mi, ki, vi, doc_pos, doc_ids, _wi, dtype),
            x_full, m_full, k_glob_full[g_i], v_glob_full[g_i],
            use_reentrant=False,
        )
      else:
        x_full, m_full = coda_layer(x_full, m_full, k_glob_full[g_i], v_glob_full[g_i], doc_pos, doc_ids, wi, dtype)

    hidden = self.final_norm(x_full.to(dtype))  # [B, T, d_model]
    return hidden, doc_ids, doc_pos

  def _lm_weight(self, dtype: torch.dtype) -> torch.Tensor:
    return (self.tok_emb.weight if self.cfg.tie_embeddings else self.lm_head.weight).to(dtype)

  def forward(
      self,
      input_ids: torch.Tensor,
      targets: torch.Tensor | None = None,
      engram_23: torch.Tensor | None = None,
      donor_embed: torch.Tensor | None = None,
      ce_chunk_tokens: int = 512,
  ) -> torch.Tensor:
    hidden, _, _ = self.forward_hidden(input_ids, engram_23=engram_23, donor_embed=donor_embed)
    w_lm = self._lm_weight(hidden.dtype)
    if targets is None:
      return F.linear(hidden, w_lm)

    # Memory-efficient chunked FP32 cross-entropy (ignores EOS->BOS transitions!)
    bsz, t_len, _ = hidden.shape
    valid = (input_ids != self.cfg.eos_token_id) if self.cfg.eos_token_id is not None else torch.ones_like(input_ids, dtype=torch.bool)
    if os.environ.get('YAM_FAST') == '1' and torch.is_grad_enabled():
      from yam_v3_cuda.chunked_loss import linear_ce
      return linear_ce(hidden, w_lm, targets, valid, 2048)
    total_loss = hidden.new_zeros((), dtype=torch.float32)
    total_cnt = hidden.new_zeros((), dtype=torch.float32)
    for s0 in range(0, t_len, ce_chunk_tokens):
      s1 = min(s0 + ce_chunk_tokens, t_len)
      logits_c = F.linear(hidden[:, s0:s1], w_lm).float()
      ce_c = F.cross_entropy(logits_c.reshape(-1, logits_c.shape[-1]), targets[:, s0:s1].reshape(-1).long(), reduction="none").view(bsz, s1 - s0)
      m_c = valid[:, s0:s1].float()
      total_loss = total_loss + (ce_c * m_c).sum()
      total_cnt = total_cnt + m_c.sum()
    return total_loss / torch.clamp_min(total_cnt, 1.0)

  @torch.no_grad()
  def forward_per_position_loss(
      self,
      input_ids: torch.Tensor,
      targets: torch.Tensor,
      engram_23: torch.Tensor | None = None,
      donor_embed: torch.Tensor | None = None,
      ce_chunk_tokens: int = 512,
  ) -> dict[str, float]:
    hidden, _, _ = self.forward_hidden(input_ids, engram_23=engram_23, donor_embed=donor_embed)
    w_lm = self._lm_weight(hidden.dtype)
    bsz, t_len, _ = hidden.shape
    valid = (input_ids != self.cfg.eos_token_id) if self.cfg.eos_token_id is not None else torch.ones_like(input_ids, dtype=torch.bool)
    ce_parts = []
    for s0 in range(0, t_len, ce_chunk_tokens):
      s1 = min(s0 + ce_chunk_tokens, t_len)
      logits_c = F.linear(hidden[:, s0:s1], w_lm).float()
      ce_parts.append(F.cross_entropy(logits_c.reshape(-1, logits_c.shape[-1]), targets[:, s0:s1].reshape(-1).long(), reduction="none").view(bsz, s1 - s0))
    ce = torch.cat(ce_parts, dim=1)  # [B, T]
    t_idx = torch.arange(t_len, device=input_ids.device).unsqueeze(0)
    out = {}
    for name, mask in [
        ("all", valid),
        ("lt256", valid & (t_idx < 256)),
        ("ge256", valid & (t_idx >= 256)),
        ("ge1024", valid & (t_idx >= 1024)),
    ]:
      mf = mask.float()
      out[f"sum_{name}"] = float((ce * mf).sum().item())
      out[f"cnt_{name}"] = float(mf.sum().item())
    return out


ARM_TAPS = {
    "control": (0, 1, 2, 3, 6, 6),    # First-need MQA write at original layer
    "post_loop": (6, 6, 6, 6, 6, 6),  # All 6 MQA groups written after K=2 loop ends
}


def build_v3_k2_cuda_config(arm: str, eos_token_id: int, d_ff: int = 1280, ffn_act_cap: float = 0.0) -> LoomYAMv3CUDAConfig:
  if arm not in ARM_TAPS:
    raise ValueError(f"Unknown arm {arm!r}; expected {list(ARM_TAPS)}")
  return LoomYAMv3CUDAConfig(
      vocab_size=16_384,
      seq_len=2048,
      chunk_size=256,
      d_model=512,
      d_ff=d_ff,
      n_trunk_blocks=4,
      trunk_block_schedule=(0, 1, 2, 3, 1, 2, 3),
      n_coda_layers=4,
      n_global_kv_groups=6,
      trunk_kv_group_of_block=(0, 1, 2, 3),
      kv_write_after_exec_blocks=ARM_TAPS[arm],
      coda_kv_group_of_layer=(4, 4, 5, 5),
      ffn_act_cap=ffn_act_cap,
      eos_token_id=eos_token_id,
      tie_embeddings=False,
      donor_embed_dim=2048,
      use_external_engram=True,
      external_engram_after_exec_block=0,
      external_engram_dim_23=2048,
      external_engram_dim_2=1024,
      external_engram_m_writes=4,
  )


def count_parameters(model: LoomYAMv3CUDAModel) -> dict[str, int]:
  total = sum(p.numel() for p in model.parameters())
  emb = model.tok_emb.weight.numel() + (0 if model.cfg.tie_embeddings else model.lm_head.weight.numel())
  return {"total": total, "backbone": total - emb, "embed_and_head": emb}
