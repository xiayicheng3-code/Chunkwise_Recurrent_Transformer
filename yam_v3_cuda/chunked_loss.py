"""Exact first-order, valid-token mean linear CE with flat-token tiles."""
import torch
import torch.nn.functional as F


class _LinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, labels, valid, tile):
        flat=x.reshape(-1,x.shape[-1]); y=labels.reshape(-1); keep=valid.reshape(-1)
        denom=keep.sum().float().clamp_min(1); total=flat.new_zeros((),dtype=torch.float32)
        # Compute first-order gradients early. Activations/log-probs from previous tiles are released.
        dx=torch.empty_like(flat); dw=torch.zeros_like(weight,dtype=torch.float32)
        for i in range(0,len(flat),tile):
            a=flat[i:i+tile]; t=y[i:i+tile]; m=keep[i:i+tile]
            z=F.linear(a,weight).float(); lse=torch.logsumexp(z,-1)
            total=total+((lse-z.gather(1,t[:,None]).squeeze(1))*m).sum()
            dz=z.sub_(lse[:,None]).exp_(); dz.scatter_add_(1,t[:,None],-torch.ones_like(t[:,None],dtype=dz.dtype))
            dz=dz.mul_((m.float()/denom)[:,None]).to(a.dtype)
            dx[i:i+tile]=dz@weight; dw.add_(dz.T@a)
        ctx.save_for_backward(dx.reshape_as(x),dw.to(weight.dtype))
        return total/denom

    @staticmethod
    def backward(ctx,g):
        dx,dw=ctx.saved_tensors
        return dx*g,dw*g,None,None,None


linear_ce=_LinearCE.apply
