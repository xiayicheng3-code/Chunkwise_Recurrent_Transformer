"""YAM SSD parity suite: python yam_v3_cuda/test_ssd_kernels.py --device cuda

Tests the reference subchunk implementation, an independent FP32 single-step
recurrence, and full mixer integration including data-dependent RoPE and its
carried phase. --device cuda runs BF16 using CUDA autocast in the mixer.
"""
import argparse
import asyncio
import os
from unittest.mock import patch

import torch
from model import LoomYAMv3CUDAConfig, Mamba3MixerCUDA, Mamba3State, _mamba3_ssd_subchunk_doc
from ssd_kernels import batched_ssd_doc


def reference(h0, k0, v0, q, k, v, adt, dt, lam, d, docs, prev, c):
  ys = []
  for t in range(0, q.size(1), c):
    sl = slice(t, t+c)
    y, h0, k0, v0 = _mamba3_ssd_subchunk_doc(h0, k0, v0, q[:, sl], k[:, sl], v[:, sl],
                                               adt[:, sl], dt[:, sl], lam[:, sl], d, docs[:, sl], prev)
    prev = docs[:, t+c-1]
    ys.append(y)
  return torch.cat(ys, 1), h0


def serial_oracle(h, kp, vp, q, k, v, adt, dt, lam, d, docs, prev, _c):
  ys = []
  for t in range(q.size(1)):
    same = (docs[:, t] == prev)[:, None, None, None]
    u0 = torch.einsum('brhn,brhp->bhnp', kp, vp)
    u1 = torch.einsum('brhn,brhp->bhnp', k[:, t], v[:, t])
    beta = ((1-lam[:, t]) * dt[:, t])[..., None, None]
    gamma = (lam[:, t] * dt[:, t])[..., None, None]
    h = (h + beta * u0) * same * adt[:, t].exp()[..., None, None] + gamma * u1
    ys.append(torch.einsum('brhn,bhnp->brhp', q[:, t], h) + d[None,None,:,None] * v[:, t])
    kp, vp, prev = k[:, t], v[:, t], docs[:, t]
  return torch.stack(ys, dim=1), h


def check(label, actual, expected, dtype):
  x, y = actual.detach().float(), expected.detach().float()
  assert x.shape == y.shape and x.isfinite().all() and y.isfinite().all(), label
  if torch.equal(x, y):
    return 0., 1.
  nx, ny = x.norm(), y.norm()
  err = ((x-y).norm() / ny.clamp_min(1e-8)).item()
  cos = (torch.dot(x.flatten(), y.flatten()) / (nx*ny).clamp_min(1e-25)).item()
  cap = 0.02 if dtype == torch.bfloat16 else 1.e-4
  assert err < cap and cos > .999, (label, err, cos, (x-y).abs().max().item())
  return err, min(cos, 1.)


def docs_at(b, w, c, device):
  # Row 0 carries its external state, then resets on adjacent tokens inside
  # a subchunk. Row 1 resets at entry and again at an exact subchunk boundary.
  starts = torch.zeros((b, w), dtype=torch.long, device=device)
  starts[0, min(c+1, w-1):min(c+3, w)] = 1
  starts[1, 0] = 1
  starts[1, min(2*c,w-1)] = 1
  return starts.cumsum(1), starts.new_zeros(b)


def compare_graphs(case, outs1, outs2, targets, dtype):
  fs = [check(f'{case}/out{i}', x, y, dtype) for i,(x,y) in enumerate(zip(outs1, outs2))]
  probes = tuple(torch.randn_like(x) for x in outs1)
  gs = [torch.autograd.grad(ys, list(targets.values()), probes) for ys in [outs1, outs2]]
  bs = [check(f'{case}/{name}', x, y, dtype) for name,x,y in zip(targets, *gs)]
  mincos = min(z[1] for z in bs)
  print(f'{case} outputs_max_rel_l2={max(z[0] for z in fs):.3g} grads_max_rel_l2={max(z[0] for z in bs):.3g} min_grad_cos={mincos:.8f}', flush=True)
  return mincos


def primitive_case(device, dtype, w, c, r, big=False):
  b,h,n,p = (2,8,64,128) if big else (2,2,16,16)
  rnd = lambda *sh: torch.randn(*sh, device=device).to(dtype)
  data = dict(h0=rnd(b,h,n,p).float(), k0=rnd(b,r,h,n), v0=rnd(b,r,h,p),
              q=rnd(b,w,r,h,n), k=rnd(b,w,r,h,n), v=rnd(b,w,r,h,p),
              adt=-torch.rand(b,w,h,device=device), dt=torch.rand(b,w,h,device=device),
              lam=torch.rand(b,w,h,device=device), d=rnd(h).float())
  data['adt'][1, :min(c, w)] = -120.  # positive acausal exp differences would overflow.
  data = {name:x.requires_grad_() for name,x in data.items()}
  docs, prev = docs_at(b,w,c,device)
  args = (*data.values(), docs, prev, c)
  act = batched_ssd_doc(*args)
  y_ref = reference(*args)
  if dtype == torch.float32:
    with torch.no_grad():
      for i,(a,o) in enumerate(zip(act, serial_oracle(*args))):
        check(f'fp32 direct recurrence #{i}', a, o, dtype)
  # Causality/isolation gate: the final document's output and end state may
  # not depend on values (or k,v initial state) from any preceding document.
  last_doc = docs == docs[:, -1:]
  g, *ginit = torch.autograd.grad(act[0][last_doc].sum() + act[1].sum(),
                                  [data['v'], data['h0'], data['k0'], data['v0']], retain_graph=True)
  assert torch.count_nonzero(g[~last_doc]) == 0
  for gg in ginit:
    assert torch.count_nonzero(gg[docs[:, -1] != prev]) == 0
  return compare_graphs(f'ssd {dtype} w={w} c={c} r={r}', act, y_ref, data, dtype)


def mixer_case(device, dtype):
  cfg = LoomYAMv3CUDAConfig(d_model=32, mamba3_expand=1, mamba3_headdim=16,
                            mamba3_d_state=16, mamba3_mimo_rank=4, mamba3_chunk_size=4)
  mixer = Mamba3MixerCUDA(cfg).to(device)
  b,w,h,r,n,p = 2,32,cfg.mamba3_nheads,4,16,16
  def leaf(*shape, cast=dtype):
    return torch.randn(*shape, device=device).to(cast).requires_grad_()
  u = leaf(b,w,32)
  st = Mamba3State(leaf(b,h,n,p,cast=torch.float32), leaf(b,h,cfg.mamba3_num_rope_angles,cast=torch.float32),
                   leaf(b,r,h,n), leaf(b,h,p))
  doc, prev = docs_at(b,w,4,device)
  doc[1, 16:] += 1  # Mixed carry/reset across the OUTER window boundary.
  outputs = []
  for mode in ['1','0']:
    with patch.dict(os.environ, {'YAM_FAST':mode}), torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(dtype == torch.bfloat16)):
      # Chain TWO outer chunks, so backward must propagate through the
      # output phase, state matrix, final key and unexpanded final value.
      a, mid = mixer.forward_chunk_doc(u[:, :16], st, doc[:, :16], prev)
      y, nxt = mixer.forward_chunk_doc(u[:, 16:], mid, doc[:, 16:], doc[:,15])
      outputs.append((a,y,*nxt))
  targets = {'input':u, **st._asdict(), **dict(mixer.named_parameters())}
  return compare_graphs(f'mixer {dtype} two windows', *outputs, targets, dtype)


def run(device):
  torch.manual_seed(1801)
  torch.set_float32_matmul_precision('highest')
  if device == 'cpu':
    torch.set_num_threads(2)
  cosines = []
  for dtype in [torch.float32, torch.bfloat16]:
    for w,c,r in [(8,1,1), (8,8,4), (32,4,4)]:
      cosines.append(primitive_case(device,dtype,w,c,r))
    cosines.append(mixer_case(device,dtype))
  cosines.append(primitive_case(device,torch.bfloat16,256,32,4,big=True))
  return min(cosines)


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
  parser.add_argument('--record', action='store_true', help='save minimum gradient cosine for this parity run')
  args = parser.parse_args()
  min_ssd_grad_cosine = run(args.device)
  print('SSD parity passed', flush=True)
  if args.record:
    import qualia
    print(asyncio.run(qualia.add_evidence('min_ssd_grad_cosine', description=f'Minimum individual gradient cosine across YAM SSD and two-window mixer parity gates on {args.device} (FP32 and BF16)')))
