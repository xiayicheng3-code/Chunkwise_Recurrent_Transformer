"""GPU-only YAM PLE and matrix memory kernels. All pointer offsets count elements."""
import torch
import triton
import triton.language as tl


@triton.jit
def _ple(U0,U1,U2,P,S,LV,LS,HV,HO,O,M0:tl.constexpr,M1:tl.constexpr,M2:tl.constexpr,N:tl.constexpr):
    # Four tokens, one head per CTA. Multipliers and row offsets require int64.
    t=tl.program_id(0)*4+tl.arange(0,4); h=tl.program_id(1); d=tl.arange(0,128)
    a=tl.load(U0+t,t<N,0).to(tl.int64); b=tl.load(U1+t,t<N,0).to(tl.int64)
    c=tl.load(U2+t,t<N,0).to(tl.int64); mixed=(a*M0)^(b*M1)^tl.where(h>=8,c*M2,0)
    row=mixed%tl.load(HV+h)+tl.load(HO+h)
    byte=tl.load(P+row[:,None]*64+d[None,:]//2); sc=tl.load(S+row[:,None]*4+d[None,:]//32)
    # LV is LUT[packed_byte, nibble]; values intentionally rounded to BF16 before multiply.
    v=tl.load(LV+byte.to(tl.int32)*2+d[None,:]%2).to(tl.float32)
    z=tl.load(LS+sc.to(tl.int32)).to(tl.float32)
    tl.store(O+t[:,None].to(tl.int64)*2048+h*128+d[None,:], v*z,t[:,None]<N)


def ple_gather(donor,u0,u1,u2):
    n=u0.numel(); out=torch.empty((*u0.shape,2048),device=u0.device,dtype=donor.out_dtype)
    _ple[(triton.cdiv(n,4),16)](u0.contiguous(),u1.contiguous(),u2.contiguous(),donor.packed_gpu,
        donor.scales_gpu,donor.nf4_lut,donor.scale_lut,donor.head_vocabs,donor.head_offsets,out,
        donor.m0,donor.m1,donor.m2,n,num_warps=4)
    return out


@triton.jit
def _mw(M,K,V,S,OUT,G,GK,GV,GS,GM,H:tl.constexpr,A:tl.constexpr,B:tl.constexpr,E:tl.constexpr,BWD:tl.constexpr):
    t=tl.program_id(0).to(tl.int64); i=tl.arange(0,16); j=tl.arange(0,128); h=tl.arange(0,16)
    k=tl.load(K+(t*H+h[:,None])*16+i[None,:],h[:,None]<H,0.)
    v=tl.load(V+(t*H+h[:,None])*128+j[None,:],h[:,None]<H,0.)
    delta=tl.dot(tl.trans(k),v).to(tl.bfloat16).to(tl.float32)
    inv=tl.rsqrt(tl.sum(tl.sum(delta*delta,1),0)*(1./2048)+E); hat=delta*inv
    s=tl.load(S+j); idx=t*2048+i[:,None]*128+j[None,:]
    if BWD:
        grad=tl.load(G+idx); q=grad*s[None,:]*B
        dd=((q-hat*(tl.sum(tl.sum(q*hat,1),0)*(1./2048)))*inv).to(tl.bfloat16)
        dk=tl.dot(v,tl.trans(dd)); dv=tl.dot(k,dd)
        tl.store(GK+(t*H+h[:,None])*16+i[None,:],dk,h[:,None]<H)
        tl.store(GV+(t*H+h[:,None])*128+j[None,:],dv,h[:,None]<H)
        tl.store(GM+idx,grad*A); tl.store(GS+t*128+j,tl.sum(grad*hat,0)*B)
    else:
        tl.store(OUT+idx,tl.load(M+idx)*A+B*(hat*s[None,:]))


class _MemoryWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx,m,k,v,s,a,b,eps):
        k=k.contiguous(); v=v.contiguous(); m=m.contiguous(); y=torch.empty_like(m)
        n=m.numel()//2048; h=k.shape[-2]
        _mw[(n,)](m,k,v,s,y,y,y,y,y,y,h,a,b,eps,False,num_warps=4)
        ctx.save_for_backward(k,v,s); ctx.coeffs=(a,b,eps)
        return y

    @staticmethod
    def backward(ctx,g):
        k,v,s=ctx.saved_tensors; a,b,eps=ctx.coeffs; g=g.contiguous(); n=g.numel()//2048
        dk=torch.empty_like(k); dv=torch.empty_like(v); dm=torch.empty_like(g); ds=g.new_empty((n,128))
        _mw[(n,)](g,k,v,s,g,g,dk,dv,ds,dm,k.shape[-2],a,b,eps,True,num_warps=4)
        return dm,dk,dv,ds.sum(0),None,None,None


memory_write=_MemoryWrite.apply


@triton.jit
def _mr(M,P,Y,G,GM,GP,H:tl.constexpr,BH:tl.constexpr,E:tl.constexpr,BWD:tl.constexpr):
    t=tl.program_id(0).to(tl.int64); i=tl.arange(0,16); j=tl.arange(0,128); h=tl.arange(0,BH)
    idx=t*2048+i[:,None]*128+j[None,:]; m=tl.load(M+idx).to(tl.float32)
    inv=tl.rsqrt(tl.sum(tl.sum(m*m,1),0)*(1./2048)+E); hat=m*inv; mn=hat.to(tl.bfloat16)
    ip=(t*H+h[:,None])*16+i[None,:]; iy=(t*H+h[:,None])*128+j[None,:]
    ports=tl.load(P+ip,h[:,None]<H,0.)
    if BWD:
        g=tl.load(G+iy,h[:,None]<H,0.)
        gp=tl.dot(g,tl.trans(mn)); dnorm=tl.dot(tl.trans(ports),g).to(tl.bfloat16).to(tl.float32)
        dm=inv*(dnorm-hat*(tl.sum(tl.sum(hat*dnorm,1),0)*(1./2048)))
        tl.store(GM+idx,dm); tl.store(GP+ip,gp,h[:,None]<H)
    else:
        tl.store(Y+iy,tl.dot(ports,mn),h[:,None]<H)


class _MemoryRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx,m,p,eps):
        m=m.contiguous(); p=p.contiguous(); h=p.shape[-2]; n=m.numel()//2048
        y=p.new_empty((*p.shape[:-1],128)); ctx.save_for_backward(m,p); ctx.eps=eps
        _mr[(n,)](m,p,y,y,m,p,h,max(16,triton.next_power_of_2(h)),eps,False,num_warps=4)
        return y

    @staticmethod
    def backward(ctx,g):
        m,p=ctx.saved_tensors; h=p.shape[-2]; dm=torch.empty_like(m); dp=torch.empty_like(p)
        _mr[(m.numel()//2048,)](m,p,g,g.contiguous(),dm,dp,h,max(16,triton.next_power_of_2(h)),ctx.eps,True,num_warps=4)
        return dm,dp,None


memory_read=_MemoryRead.apply
