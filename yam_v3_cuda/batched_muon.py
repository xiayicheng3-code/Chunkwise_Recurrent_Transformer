"""Independent Newton–Schulz updates batched across identically shaped matrices."""
import math
import torch


def grouped_muon(params, bufs, beta, lr, decay):
    groups={}
    for p,buf in zip(params,bufs):
        if p.grad is not None:
            groups.setdefault(tuple(p.shape),[]).append((p,buf))
    for (rows,cols),pairs in groups.items():
        # Keep weight-shaped intermediates bounded even for many large FFN weights.
        step=max(1,8_000_000//(rows*cols))
        for start in range(0,len(pairs),step):
            weights,mom=zip(*pairs[start:start+step]); gs=[p.grad for p in weights]
            torch._foreach_mul_(mom,beta); torch._foreach_add_(mom,gs,alpha=1-beta)
            g=torch.stack(gs).mul_(1-beta).add_(torch.stack(mom),alpha=beta)
            x=g.bfloat16() if g.is_cuda else g.float()
            if rows>cols: x=x.mT
            x=x/(torch.linalg.vector_norm(x,dim=(-2,-1),keepdim=True)+1e-7)
            for _ in range(5):
                a=x@x.mT
                b=-4.7750*a+2.0315*(a@a)
                x=3.4445*x+b@x
            if rows>cols: x=x.mT
            updates=(x.float()*(0.2*math.sqrt(max(rows,cols)))).unbind(0)
            torch._foreach_mul_(weights,1-lr*decay); torch._foreach_add_(weights,updates,alpha=-lr)
