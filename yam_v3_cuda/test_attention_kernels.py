"""Run from workspace root:
  python -m yam_v3_cuda.test_attention_kernels --device cpu   # real Triton interpreted on CPU (fp32)
  python -m yam_v3_cuda.test_attention_kernels --device cuda  # BF16; real CUDA kernels
  python -m yam_v3_cuda.test_attention_kernels --device cuda --full  # W=256, deepest chunk, T=2048
No donor, model training, GPU timing, or external inputs required.
"""
import argparse
import os

import torch
import torch.nn.functional as F

from . import model


def check_geometry(bounds_fn):
    for w in (1, 3, 32, 35, 256):
        for c in (0, 1, 3, 7):
            n = c * w
            local_bounds, gb = bounds_fn(w, c, n)
            for i in range(w):
                t = n + i
                local_start = n - w if c else 0
                a, b = local_bounds
                local = {j + local_start for j in range(max(0, i + a), min((2 if c else 1) * w - 1, i + b) + 1)}
                glob = set(range(max(0, i + gb[0]), min(n - 1, i + gb[1]) + 1)) if gb else set()
                assert local == set(range(max(0, t - w + 1), t))
                assert glob == set(range(max(0, t - w + 1)))
                assert not glob.intersection(local)
    print('PASS: local/global intervals cover the strict past once', flush=True)


def _project(y, self_v):
    # Independent dense XSA+ uses the *current* self value, with the KV -> Q head mapping.
    vs = self_v.repeat_interleave(y.shape[1] // self_v.shape[1], 1).float()
    vhat = vs * torch.rsqrt(vs.square().sum(-1, keepdim=True) + 1e-6)
    return (y.float() - (y.float() * vhat).sum(-1, keepdim=True).relu() * vhat).to(y.dtype)


def dense_attn(q, banks, sink, query_abs, doc_q):
    # This test-only oracle uses one materialized softmax over concatenated banks + zero-valued sink.
    b, h, m, d = q.shape
    scores = [sink.float()[None, :, None, None].expand(b, h, m, 1)]
    vals = [q.new_zeros(b, h, 1, d).float()]
    for k, v, doc_k, key_abs, lo, hi in banks:
        delta = key_abs[None, :] - query_abs[:, None]
        allowed = ((delta >= lo) & (delta <= hi))[None] & (doc_q[:, :, None] == doc_k[:, None, :])
        ks = k.repeat_interleave(h // k.shape[1], 1).float()
        vals.append(v.repeat_interleave(h // v.shape[1], 1).float())
        s = q.float() @ ks.transpose(-1, -2) * (d ** -0.5)
        scores.append(s.masked_fill(~allowed[:, None], -float('inf')))
    return torch.cat(scores, -1).softmax(-1) @ torch.cat(vals, 2)


def _check(label, actual, expected, dtype):
    aa, ee = actual.float().reshape(-1), expected.float().reshape(-1)
    norm = ee.norm().item()
    diff = (aa - ee).norm().item()
    rel_l2 = diff / max(norm, 1e-8)
    max_abs = (aa - ee).abs().max().item()
    cosine = F.cosine_similarity(aa, ee, dim=0).item() if norm else 1.
    tol = 0.035 if dtype == torch.bfloat16 else 2e-5
    assert torch.isfinite(aa).all() and (max_abs < (3e-5 if dtype == torch.float32 else 1e-5) or (rel_l2 < tol and cosine > 0.999)), (label, max_abs, rel_l2, cosine)
    return rel_l2


def _check_case(kind, chunk, w, d, heads, device, dtype, kernels):
    b, h, hk, hg = 2, heads, 2, 1
    m = (chunk + 1) * w if kind == 'yoco' else w
    n = (chunk + 1) * w
    ix = torch.arange(n, device=device)
    # Row 0 stays in one document across several chunks; row 1 resets at irregular positions,
    # including interior, chunk boundary and single-token docs. Slice as in the model.
    cuts = [1, 2, w-1, w, w+1, n-3]
    docs = torch.stack((torch.zeros_like(ix), sum((ix >= c).long() for c in cuts)))
    offset = 0 if kind == 'yoco' else chunk * w
    doc = docs[:, offset:offset + m]
    def rhs(hk, length):
        return torch.randn(b, length, hk, d, device=device, dtype=dtype).transpose(1, 2).requires_grad_()
    q = rhs(h, m)
    sink = torch.linspace(-2., 2., h, device=device).requires_grad_()
    if kind == 'yoco':
        k, v = rhs(hg, m), rhs(hg, m)
        leaves = (q, k, v, sink)
        names = ('q', 'k', 'v', 'sink')
        y = kernels.yoco_attention(q, k, v, doc, sink)
        yg = dense_attn(q, [(k, v, doc, ix, -n, -1)], sink, ix, doc)
        # The production dense expression, independent of the FP32 oracle above.
        mask = ((ix[None, :] < ix[:, None])[None] & (doc[:, :, None] == doc[:, None, :]))[:, None, None]
        yr, lse = model._bf16_masked_sdpa_with_lse(q.reshape(b,hg,h//hg,m,d), k, v, mask, d**-0.5)
        yr = yr.reshape(b,h,m,d) * torch.sigmoid(lse.reshape(b,h,m) - sink[None,:,None])[:,:,:,None]
        self_v = v
    else:
        kp, vp, kc, vc = (rhs(hk, w) for _ in range(4))
        kg = rhs(hg, chunk*w) if chunk else None
        vg = rhs(hg, chunk*w) if chunk else None
        prev = docs[:, (chunk-1)*w:chunk*w] if chunk else doc.new_full((b, w), -1)
        gd = docs[:, :chunk*w] if chunk else None
        kcat, vcat, pd = torch.cat([kp, kc], 2), torch.cat([vp, vc], 2), torch.cat([prev, doc], 1)
        lp = torch.arange(offset-w, offset+w, device=device)
        banks = [(kcat, vcat, pd, lp, 1-w, -1)]
        leaves = (q,kp,vp,kc,vc,sink)
        names = ('q','kprev','vprev','kcurr','vcurr','sink')
        if chunk:
            banks.append((kg, vg, gd, ix[:chunk*w], -n, -w))
            leaves += (kg,vg)
            names += ('kglobal','vglobal')
        args = (q,kp,vp,kc,vc,kg,vg,doc,prev,gd,chunk,sink)
        cfg = model.LoomYAMv3CUDAConfig(n_heads=h, n_kv_heads=hk, n_global_kv_heads=hg)
        y = kernels.joint_chunk_attention(*args)
        yg = dense_attn(q, banks, sink, ix[offset:], doc).to(dtype)
        os.environ['YAM_FAST_ATTN'] = '0'
        yr = model.strictly_causal_joint_chunk_attn_v3(*args, cfg)
        self_v = vc
    # Strict past AND same document means all rows at document starts have exactly zero output.
    starts = ix[offset:][None, :] == 0
    starts = starts.expand(b, -1) | (doc != torch.cat((docs[:, max(0,offset-1):offset] if offset else doc.new_full((b,1), -1), doc[:,:-1]),1))
    assert torch.count_nonzero(y.masked_select(starts[:, None, :, None])) == 0
    out = model.apply_attn_xsa(y, self_v, 'xsa_relu')
    refs = (_project(yg, self_v), model.apply_attn_xsa(yr, self_v, 'xsa_relu'))
    probe = torch.randn_like(out)
    def values(val):
        g = torch.autograd.grad(val, leaves, probe, allow_unused=True)
        return (val,) + tuple(torch.zeros_like(x) if z is None else z for x, z in zip(leaves, g))
    actual = values(out)
    for which, ref in zip(('single-softmax', 'production'), refs):
        checks = [_check(name, a, e, dtype) for name,a,e in zip(('out',)+names, actual, values(ref))]
        print(f'PASS {kind} c={chunk} W={w} D={d} vs {which}: worst rel L2={max(checks):.6g} ({(("out",)+names)[checks.index(max(checks))]})', flush=True)


def offline_compile(sm):
    """Compile production BF16 shapes to executable machine code, without acquiring a GPU."""
    import triton
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    from .attention_kernels import _rows_kernel, _delta_kernel, _kv_kernel

    def check(fn, ptr_types, params):
        sig = dict(zip(fn.arg_names, ptr_types + ['constexpr'] * len(params), strict=True))
        const = dict(zip(fn.arg_names[len(ptr_types):], params, strict=True))
        obj = triton.compile(ASTSource(fn, sig, const), target=GPUTarget('cuda', sm, 32),
                             options={'num_warps': 4, 'num_stages': 3})
        assert obj.asm['cubin']
        print(f'PASS sm{sm} {fn.__name__}: {len(obj.asm["cubin"])} cubin bytes, {obj.metadata.shared} shared bytes', flush=True)

    qs = (8*256*128, 128, 8*128, 1)
    ls = (2*512*128, 512*128, 128, 1)
    gs = (1792*128, 1792*128, 128, 1)
    ds = (2048, 1)
    for grad in (False, True):
        check(_rows_kernel, ['*bf16']*5 + ['*i64']*3 + ['*fp32']*5 + ['*bf16'],
              [qs,ls,ls,gs,gs,ds,ds,ds,8,256,128,4,512,1,255,8,1792,-256,1536,32,32,128,grad])
    check(_kv_kernel, ['*bf16']*3 + ['*i64']*2 + ['*fp32']*3 + ['*bf16']*2,
          [qs,gs,gs,ds,ds,8,1,256,1792,128,-256,1536,32,32,128])
    check(_delta_kernel, ['*fp32']*6, [256,8,128,128,32])


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument('--compile-sm', type=int, help='Only compile BF16 production kernels offline, e.g. 90 or 120.')
    ap.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    ap.add_argument('--full', action='store_true', help='Use production heads, dimensions, W and T (CUDA only).')
    args = ap.parse_args()
    if args.compile_sm:
        offline_compile(args.compile_sm)
        return
    if args.device == 'cpu':
        assert not args.full, 'Use CUDA for the production-size parity test'
        os.environ['TRITON_INTERPRET'] = '1'
        torch.set_num_threads(1)
    torch.manual_seed(71241)
    from . import attention_kernels as kernels
    check_geometry(kernels.trunk_intervals)
    dtype = torch.bfloat16 if args.device == 'cuda' else torch.float32
    w, d, h, deep = (256, 128, 8, 7) if args.full else (35, 32, 4, 2)
    for chunk in (0, 1, deep):
        _check_case('trunk',chunk,w,d,h,args.device,dtype,kernels)
    _check_case('yoco',deep,w,d,h,args.device,dtype,kernels)


if __name__ == '__main__':
    main()
