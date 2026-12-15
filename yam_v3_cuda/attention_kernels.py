"""Tiled YAM attention for CUDA. No attention score/probability or document mask in HBM.

A bank admits key j iff i + lo <= j <= i + hi and its document matches query i.
The trainable zero-valued sink is included in the online softmax from the start.
Q-head -> KV-head mapping is independent for each bank; no expanded KV tensors.
The reference implementation remains in model.py and is the default.
"""
import torch
import triton
import triton.language as tl


def trunk_intervals(w, chunk, n_global):
    """Inclusive key-index bounds relative to the *within-chunk* query index."""
    local = (1, w - 1) if chunk else (1 - w, -1)
    # A previous-chunk global prefix, if present, starts at absolute position 0.
    distant = (-w, (chunk - 1) * w) if chunk and n_global else None
    return local, distant


@triton.jit
def _rows_bank(K, V, KD, q, qdoc, go, delta, acc, mx, z, qp, d, b, kh, q0,
               KS: tl.constexpr, VS: tl.constexpr, DS: tl.constexpr,
               N: tl.constexpr, D: tl.constexpr, LO: tl.constexpr, HI: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, GRAD: tl.constexpr):
    # Skip tiles outside the intersection of this bank and the query tile's range.
    start = tl.maximum(0, ((q0 + LO) // BN) * BN)
    end = tl.minimum(N, q0 + BM + HI)
    for tile in range(start, end, BN):
        j = tile + tl.arange(0, BN)
        vmask = (j[:, None] < N) & (d[None, :] < D)
        k = tl.load(K + b * KS[0] + kh * KS[1] + j[:, None] * KS[2] + d[None, :] * KS[3], vmask, 0.)
        v = tl.load(V + b * VS[0] + kh * VS[1] + j[:, None] * VS[2] + d[None, :] * VS[3], vmask, 0.)
        kdoc = tl.load(KD + b * DS[0] + j * DS[1], j < N, -1)
        allowed = (qdoc[:, None] == kdoc[None, :]) & (j[None, :] < N)
        allowed &= (j[None, :] >= qp[:, None] + LO) & (j[None, :] <= qp[:, None] + HI)
        s = tl.dot(q, tl.trans(k), input_precision='ieee') * (D ** -0.5)
        s = tl.where(allowed, s, -float('inf'))
        if GRAD:
            # mx is the saved full LSE here. Sink is included in that normalizer.
            p = tl.exp(s - mx[:, None])
            dp = tl.dot(go, tl.trans(v), input_precision='ieee')
            ds = p * (dp - delta[:, None])
            acc += tl.dot(ds.to(q.dtype), k, input_precision='ieee')
        else:
            m = tl.maximum(mx, tl.max(s, axis=1))
            a = tl.exp(mx - m)
            p = tl.exp(s - m[:, None])
            z = z * a + tl.sum(p, axis=1)
            acc = acc * a[:, None] + tl.dot(p.to(q.dtype), v, input_precision='ieee')
            mx = m
    return acc, mx, z


@triton.jit
def _rows_kernel(Q, K0, V0, K1, V1, QD, KD0, KD1, SINK, OUT, LSE, GO, DELTA, DQ,
                 QS: tl.constexpr, KS0: tl.constexpr, VS0: tl.constexpr,
                 KS1: tl.constexpr, VS1: tl.constexpr, QDS: tl.constexpr,
                 DS0: tl.constexpr, DS1: tl.constexpr, H: tl.constexpr,
                 M: tl.constexpr, D: tl.constexpr, G0: tl.constexpr, N0: tl.constexpr,
                 L0: tl.constexpr, R0: tl.constexpr, G1: tl.constexpr, N1: tl.constexpr,
                 L1: tl.constexpr, R1: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                 BD: tl.constexpr, GRAD: tl.constexpr):
    block, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    q0 = block * BM
    i, d = q0 + tl.arange(0, BM), tl.arange(0, BD)
    valid = (i[:, None] < M) & (d[None, :] < D)
    q = tl.load(Q + b * QS[0] + h * QS[1] + i[:, None] * QS[2] + d[None, :] * QS[3], valid, 0.)
    qdoc = tl.load(QD + b * QDS[0] + i * QDS[1], i < M, -1)
    row = bh * M + i
    dst = row[:, None] * D + d[None, :]
    if GRAD:
        go = tl.load(GO + dst, valid, 0.).to(q.dtype)
        delta = tl.load(DELTA + row, i < M, 0.)
        mx = tl.load(LSE + row, i < M, 0.)
    else:
        go = q  # unused arguments in forward are compiled out
        delta = tl.full((BM,), 0., tl.float32)
        mx = tl.full((BM,), 0., tl.float32) + tl.load(SINK + h).to(tl.float32)
    z = tl.full((BM,), 1., tl.float32)
    acc = tl.full((BM, BD), 0., tl.float32)
    acc, mx, z = _rows_bank(K0, V0, KD0, q, qdoc, go, delta, acc, mx, z, i, d, b, h // G0, q0,
                            KS0, VS0, DS0, N0, D, L0, R0, BM, BN, GRAD)
    if N1:
        acc, mx, z = _rows_bank(K1, V1, KD1, q, qdoc, go, delta, acc, mx, z, i, d, b, h // G1, q0,
                                KS1, VS1, DS1, N1, D, L1, R1, BM, BN, GRAD)
    if GRAD:
        tl.store(DQ + dst, acc * (D ** -0.5), valid)
    else:
        tl.store(OUT + dst, acc / z[:, None], valid)
        tl.store(LSE + row, mx + tl.log(z), i < M)


@triton.jit
def _delta_kernel(OUT, GO, LSE, SINK, DELTA, DS, M: tl.constexpr, H: tl.constexpr,
                  D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr):
    block, bh = tl.program_id(0), tl.program_id(1)
    i, d = block * BM + tl.arange(0, BM), tl.arange(0, BD)
    pos = (bh * M + i[:, None]) * D + d[None, :]
    valid = (i[:, None] < M) & (d[None, :] < D)
    delta = tl.sum(tl.load(GO + pos, valid, 0.).to(tl.float32) * tl.load(OUT + pos, valid, 0.), axis=1)
    tl.store(DELTA + bh * M + i, delta, i < M)
    lse = tl.load(LSE + bh * M + i, i < M, float('inf'))
    sink = tl.load(SINK + bh % H).to(tl.float32)
    tl.store(DS + bh * tl.cdiv(M, BM) + block, -tl.sum(delta * tl.exp(sink - lse), axis=0))


@triton.jit
def _kv_kernel(Q, K, V, QD, KD, LSE, GO, DELTA, DK, DV, QS: tl.constexpr,
               KS: tl.constexpr, VS: tl.constexpr, QDS: tl.constexpr, KDS: tl.constexpr,
               H: tl.constexpr, HK: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
               D: tl.constexpr, LO: tl.constexpr, HI: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    # One program owns each bank's (b, kvhead, key tile). No atomic adds or KV-head expansion.
    block, bhk = tl.program_id(0), tl.program_id(1)
    b, hk = bhk // HK, bhk % HK
    k0 = block * BN
    j, d = k0 + tl.arange(0, BN), tl.arange(0, BD)
    valid = (j[:, None] < N) & (d[None, :] < D)
    k = tl.load(K + b * KS[0] + hk * KS[1] + j[:, None] * KS[2] + d[None, :] * KS[3], valid, 0.)
    v = tl.load(V + b * VS[0] + hk * VS[1] + j[:, None] * VS[2] + d[None, :] * VS[3], valid, 0.)
    kd = tl.load(KD + b * KDS[0] + j * KDS[1], j < N, -1)
    dk = tl.full((BN, BD), 0., tl.float32)
    dv = tl.full((BN, BD), 0., tl.float32)
    start = tl.maximum(0, ((k0 - HI) // BM) * BM)
    end = tl.minimum(M, k0 + BN - LO)
    groups: tl.constexpr = H // HK
    for gh in range(groups):
        h = hk * groups + gh
        for tile in range(start, end, BM):
            i = tile + tl.arange(0, BM)
            m = (i[:, None] < M) & (d[None, :] < D)
            row = (b * H + h) * M + i
            q = tl.load(Q + b * QS[0] + h * QS[1] + i[:, None] * QS[2] + d[None, :] * QS[3], m, 0.)
            go = tl.load(GO + row[:, None] * D + d[None, :], m, 0.).to(q.dtype)
            qd = tl.load(QD + b * QDS[0] + i * QDS[1], i < M, -1)
            allowed = (i[:, None] < M) & (qd[:, None] == kd[None, :]) & (j[None, :] < N)
            allowed &= (j[None, :] >= i[:, None] + LO) & (j[None, :] <= i[:, None] + HI)
            s = tl.dot(q, tl.trans(k), input_precision='ieee') * (D ** -0.5)
            lse = tl.load(LSE + row, i < M, 0.)
            p = tl.exp(tl.where(allowed, s - lse[:, None], -float('inf')))
            dp = tl.dot(go, tl.trans(v), input_precision='ieee')
            delta = tl.load(DELTA + row, i < M, 0.)
            ds = p * (dp - delta[:, None])
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q, input_precision='ieee')
            dv += tl.dot(tl.trans(p.to(q.dtype)), go, input_precision='ieee')
    dst = (bhk * N + j[:, None]) * D + d[None, :]
    tl.store(DK + dst, dk * (D ** -0.5), valid)
    tl.store(DV + dst, dv, valid)


class _BankAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k0, v0, k1, v1, qd, kd0, kd1, sink, lo0, hi0, lo1, hi1, has1):
        b, h, m, d = q.shape
        n1 = k1.shape[2] if has1 else 0
        bm, bn, bd = 32, 32, max(16, triton.next_power_of_2(d))
        dims = (q.stride(), k0.stride(), v0.stride(), k1.stride(), v1.stride(),
                qd.stride(), kd0.stride(), kd1.stride(), h, m, d,
                h // k0.shape[1], k0.shape[2], lo0, hi0,
                h // k1.shape[1], n1, lo1, hi1, bm, bn, bd)
        out = q.new_empty((b, h, m, d), dtype=torch.float32)
        lse = out.new_empty((b, h, m))
        grid = (triton.cdiv(m, bm), b * h)
        _rows_kernel[grid](q, k0, v0, k1, v1, qd, kd0, kd1, sink, out, lse, out, lse, out, *dims, False)
        ctx.save_for_backward(q, k0, v0, k1, v1, qd, kd0, kd1, sink, out, lse)
        ctx.geometry = dims, grid, lo0, hi0, lo1, hi1, has1
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k0, v0, k1, v1, qd, kd0, kd1, sink, out, lse = ctx.saved_tensors
        dims, grid, lo0, hi0, lo1, hi1, has1 = ctx.geometry
        bm, bn, bd = dims[-3:]
        b, h, m, d = q.shape
        go = grad_out.contiguous()
        dq = q.new_empty(q.shape)
        delta = torch.empty_like(lse)
        ds = out.new_empty((b, h, grid[0]))
        _delta_kernel[grid](out, go, lse, sink, delta, ds, m, h, d, bd, bm)
        _rows_kernel[grid](q, k0, v0, k1, v1, qd, kd0, kd1, sink, out, lse, go, delta, dq, *dims, True)

        def bank_grad(k, v, kd, lo, hi):
            _, hk, n, _ = k.shape
            dk, dv = k.new_empty(k.shape), v.new_empty(v.shape)
            _kv_kernel[(triton.cdiv(n, bn), b * hk)](
                q, k, v, qd, kd, lse, go, delta, dk, dv, q.stride(), k.stride(), v.stride(),
                qd.stride(), kd.stride(), h, hk, m, n, d, lo, hi, bm, bn, bd)
            return dk, dv

        dk0, dv0 = bank_grad(k0, v0, kd0, lo0, hi0)
        dk1, dv1 = bank_grad(k1, v1, kd1, lo1, hi1) if has1 else (None, None)
        return dq, dk0, dv0, dk1, dv1, None, None, None, ds.sum((0, 2)).to(sink.dtype), None, None, None, None, None


def _apply(q, k, v, qd, kd, sink, bounds, other=None):
    if q.shape[1] % k.shape[1] or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError('Each KV bank must divide the query-head count and share its dtype')
    if other is None:
        # Dead pointers when N1=0. Never access this bank or accrue gradients through it.
        k1, v1, kd1, lo1, hi1 = k, v, kd, 0, -1
    else:
        k1, v1, kd1, lo1, hi1 = other
        if q.shape[1] % k1.shape[1] or k1.dtype != q.dtype or v1.dtype != q.dtype:
            raise ValueError('Invalid second KV bank')
    return _BankAttention.apply(q, k, v, k1, v1, qd, kd, kd1, sink.contiguous(), *bounds, lo1, hi1, other is not None)


def joint_chunk_attention(q, kprev, vprev, kcur, vcur, kglob, vglob, doc, prevdoc, globdoc, chunk, sink):
    w = q.shape[2]
    bounds, gb = trunk_intervals(w, chunk, 0 if kglob is None else kglob.shape[2])
    if chunk:
        k, v = torch.cat((kprev, kcur), 2), torch.cat((vprev, vcur), 2)
        kd = torch.cat((prevdoc, doc), 1)
    else:
        k, v, kd = kcur, vcur, doc
    other = None if gb is None else (kglob, vglob, globdoc, *gb)
    return _apply(q, k, v, doc, kd, sink, bounds, other).to(q.dtype)


def yoco_attention(q, k, v, doc, sink):
    # Reference coda keeps FP32 output for the following XSA projection.
    return _apply(q, k, v, doc, doc, sink, (-q.shape[2], -1))
