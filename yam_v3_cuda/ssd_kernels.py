"""Chunk-parallel form of YAM's document-isolated exponential-trapezoidal SSD.

The five GEMMs are batched over (batch, subchunk, head). Only the FP32
state carry depends on the preceding subchunk. Do not convert the recurrence
to a log-space prefix sum: exact zero reset factors must erase prior state,
and the reference rounds H_tilde to the activation dtype only for readout.
"""
from __future__ import annotations

import torch


def batched_ssd_doc(h_prev, k_prev, v_prev, q, k, v, adt, dt, lam, d_skip,
                    doc_ids, prev_doc, c):
  """Return token outputs [B,W,R,H,P] and final state [B,H,N,P], both FP32.

  Inputs have the same layout as _mamba3_ssd_subchunk_doc, but span all W
  tokens of the outer chunk. W must be divisible by the inner chunk size c.
  Doc IDs are contiguous runs with no ID reuse, as in make_doc_ids_and_positions.
  """
  b, w, r, h, n = q.shape
  s, p = w // c, v.size(-1)
  cr, bsh = c * r, b * s * h
  dtype = q.dtype

  # Local decay masks. Mask positive (acausal) differences *before* exp;
  # masking afterward allows exp(large)*0 to yield NaNs in backward.
  ds = doc_ids.reshape(b, s, c)
  prev = torch.cat((prev_doc[:, None], ds[:, :-1, -1]), dim=1)
  cs = adt.reshape(b, s, c, h).cumsum(2).transpose(2, 3)
  pos = torch.arange(c, device=q.device)
  same = ds[:, :, :, None] == ds[:, :, None, :]
  valid = (same & (pos[:, None] > pos[None, :]))[:, :, None]
  diff = cs[..., :, None] - cs[..., None, :]
  ex = torch.where(valid, diff, 0.).exp() * valid
  gamma = (lam * dt).reshape(b, s, c, h).transpose(2, 3)
  beta = ((1. - lam) * dt).reshape(b, s, c, h).transpose(2, 3)
  adjacent = (ds[:, :, 1:] == ds[:, :, :-1])[:, :, None]
  next_beta = torch.nn.functional.pad(beta[..., 1:] * adjacent, (0, 1))
  L = ex * (gamma + next_beta)[..., None, :] + torch.diag_embed(gamma)

  # Co-locate all subchunks' large GEMMs. Rank dimensions are broadcast
  # in the pointwise masks, rather than materializing a repeated FP32 mask.
  def pack(x):
    return x.reshape(b, s, c, r, h, -1).permute(0, 1, 4, 2, 3, 5).reshape(bsh, cr, -1)

  qm, km, vm = pack(q), pack(k), pack(v).to(dtype)
  gram = torch.bmm(qm, km.transpose(1, 2)).reshape(bsh, c, r, c, r)
  masked = (gram.float() * L.reshape(bsh, c, 1, c, 1)).to(dtype)
  y_intra = torch.bmm(masked.reshape(bsh, cr, cr), vm).float()
  k_last = (km.reshape(bsh, c, r, n).float() * L[..., -1, :].reshape(bsh, c, 1, 1)).to(dtype)
  h_chunk = torch.bmm(k_last.reshape(bsh, cr, n).transpose(1, 2), vm).float().reshape(b, s, h, n, p)

  # The lag-1 trapezoidal input for each chunk's first token comes from
  # the preceding chunk's last (k,v), or from the caller's initial state.
  kp = torch.cat((k_prev[:, None], k[:, c-1:-1:c]), dim=1)
  vp = torch.cat((v_prev[:, None], v[:, c-1:-1:c]), dim=1)
  kp = kp.permute(0, 1, 3, 4, 2).reshape(bsh, n, r)
  vp = vp.permute(0, 1, 3, 2, 4).reshape(bsh, r, p).to(kp.dtype)
  outer = torch.bmm(kp, vp).float().reshape(b, s, h, n, p)
  lag = beta[..., 0, None, None] * outer
  keep = (ds[..., 0] == prev)[:, :, None, None, None]
  decay = cs.exp() * (ds == prev[:, :, None])[:, :, None, :]
  last_decay = decay[..., -1, None, None]

  # A short recurrence over FP32 end states, no per-subchunk GEMMs. Keep
  # eager's multiply/add order and BF16 readout rounding at every boundary.
  starts = []
  state = h_prev
  # unbind once: its backward stacks gradients; independent slices would
  # each zero-fill a full [B,S,H,N,P] adjoint at every iteration.
  for lag_i, keep_i, a_i, chunk_i in zip(lag.unbind(1), keep.unbind(1), last_decay.unbind(1), h_chunk.unbind(1)):
    start = (state + lag_i) * keep_i
    starts.append(start)
    state = a_i * start + chunk_i
  starts_m = torch.stack(starts, dim=1).to(dtype).reshape(bsh, n, p)
  qh = torch.bmm(qm, starts_m).float().reshape(b, s, h, c, r, p)
  y = y_intra.reshape_as(qh) + decay[..., None, None] * qh
  y = y + d_skip.float().reshape(1, 1, h, 1, 1, 1) * vm.reshape_as(qh).float()
  return y.permute(0, 1, 3, 4, 2, 5).reshape(b, w, r, h, p), state
