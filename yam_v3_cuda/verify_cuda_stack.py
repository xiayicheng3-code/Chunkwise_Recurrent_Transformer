"""Run CPU before allocation; on CUDA check the real PLE table and BF16 kernels."""
import argparse, os, copy
from dataclasses import replace
import numpy as np
import torch
import torch.nn.functional as F
from yam_v3_cuda.model import (build_v3_k2_cuda_config,LoomYAMv3CUDAModel,count_parameters,depth_scaled_m_update,normalized_mread)
from yam_v3_cuda.muon_and_data import TorchGPUDonorTables,PretokBinDataset
from yam_v3_cuda.chunked_loss import linear_ce
from yam_v3_cuda.batched_muon import grouped_muon
from yam_v3_cuda.muon_and_data import _newton_schulz_5


def compare(name,a,b,tol=.02):
    a=a.float().flatten(); b=b.float().flatten(); rel=(a-b).norm()/a.norm().clamp_min(1e-9)
    cos=F.cosine_similarity(a,b,dim=0) if a.norm()>0 else (a==b).all().float()
    print(f'{name}: rel={rel.item():.3g} cos={cos.item():.7f}',flush=True)
    assert torch.isfinite(b).all() and rel<tol and cos>.999, name


def test_primitives(device):
    cuda=device.type=='cuda'; dtype=torch.bfloat16 if cuda else torch.float32
    def rand(shape,dt=dtype): return torch.randn(shape,device=device,dtype=dt,requires_grad=True)
    x=rand((21,32)); weight=rand((61,32)); targets=torch.arange(21,device=device)%61; valid=targets%3!=0
    exact=F.cross_entropy(F.linear(x,weight).float(),targets,reduction='none')[valid].mean(); got=linear_ce(x,weight,targets,valid,8)
    compare('ce',exact,got); 
    for i,(a,b) in enumerate(zip(torch.autograd.grad(exact,(x,weight)),torch.autograd.grad(got,(x,weight)))): compare(f'ce.grad_{i}',a,b)
    with torch.no_grad():
        ps=[torch.randn((24,16),device=device) for _ in range(3)]; bufs=[torch.zeros_like(p) for p in ps]; orig=[p.clone() for p in ps]
        for p in ps: p.grad=torch.randn_like(p)
        expect=[-.003*_newton_schulz_5(p.grad*.05+p.grad*.05*.95) for p in ps]; grouped_muon(ps,bufs,.95,.003,0.)
        for p,o,e in zip(ps,orig,expect): compare('muon.update',e,p-o)
    if not cuda:return
    for h in (2,4,8,20):
        m=rand((2,17,16,128),torch.float32); ports=rand((2,17,h,16)); v=rand((2,17,h,128)); s=rand((128,),torch.float32)
        for name,fn,inputs in [('read',lambda:normalized_mread(m,ports,dtype,1e-6),(m,ports))]+([('write',lambda:depth_scaled_m_update(m,ports,v,s,5,1e-6),(m,ports,v,s))] if h<=16 else []):
            os.environ['YAM_FAST']='0'; a=fn(); probe=torch.randn_like(a); ga=torch.autograd.grad(a,inputs,probe)
            os.environ['YAM_FAST']='1'; b=fn(); gb=torch.autograd.grad(b,inputs,probe); compare(name,a,b)
            for i,(aa,bb) in enumerate(zip(ga,gb)):compare(f'{name}.grad_{i}',aa,bb)


def test_model(device, tables, full=False):
    cuda=device.type=='cuda'; t=512 if cuda else 32; w=t//2
    ds=PretokBinDataset(tables.donor_dir,'train',seq_len=t); x,y,*u=ds.get_windows_torch(np.array([0]),device)
    os.environ['YAM_FAST']='0'; emb,ref=tables.gather_batch(*u); os.environ['YAM_FAST']='1'; _,fast=tables.gather_batch(*u)
    assert torch.equal(ref,fast),'donor mismatch'; print('Real PLE gather exact',flush=True)
    # Enforce resets on either side of a chunk edge in a correctness fixture, not training data.
    x=x.clone(); x.masked_fill_(x == tables.eos_id, 0); x[0,1]=tables.eos_id; x[0,w+w//2]=tables.eos_id
    losses=[]; chunk0=[]; counts=[]; evidence_rows=[]
    for arm in ('control','post_loop'):
        cfg=build_v3_k2_cuda_config(arm,tables.eos_id)
        cfg=replace(cfg, seq_len=t,chunk_size=w,grad_checkpoint_blocks=False)
        if not cuda:
            cfg=replace(cfg,d_model=32,d_ff=64,n_heads=4,n_kv_heads=2,head_dim=16,loom_d_k=4,loom_ctrl_rank=8,mamba3_d_state=8,mamba3_headdim=16,mamba3_chunk_size=4)
        torch.manual_seed(42); model=LoomYAMv3CUDAModel(cfg).to(device); counts.append(count_parameters(model))
        if cuda: model.load_svd_lm_head(tables.load_lm_head_svd())
        os.environ['YAM_FAST']='0'
        with torch.no_grad():start=model(x[:,:w],None,ref[:,:w],emb[:,:w]).float(); chunk0.append(start.cpu())
        a=model(x,y,ref,emb); a.backward(); selected={n:p.grad.detach().clone() for n,p in model.named_parameters() if p.grad is not None}; model.zero_grad(set_to_none=True)
        model.cfg=replace(cfg,grad_checkpoint_blocks=True); os.environ['YAM_FAST']='1'; b=model(x,y,fast,emb); b.backward(); losses.append(float(b.detach()))
        torch.testing.assert_close(a,b,rtol=.002,atol=.002); min_cos=1.; worst=''; delta_sq=0.; norm_sq=0.
        for n,p in model.named_parameters():
            if n not in selected: continue
            aa=selected[n].flatten().float(); bb=p.grad.flatten().float(); assert torch.isfinite(bb).all(),n
            delta_sq+=(aa-bb).square().sum(); norm_sq+=aa.square().sum()
            if aa.norm()>1e-7:
                cos=F.cosine_similarity(aa,bb,dim=0).item()
                if cos<min_cos: min_cos,worst=cos,n
        rel=float(torch.sqrt(delta_sq/norm_sq)); print(f'{arm}: eager={a.item():.7f} fast={b.item():.7f} full-grad rel={rel:.4g} worst nonzero parameter cosine={min_cos:.6f} ({worst})',flush=True)
        assert rel < (.05 if cuda else 3e-4), 'end-to-end gradient disagreement'
        evidence_rows.append(dict(arm=arm,device=device.type,t=t,w=w,d_model=cfg.d_model,params=counts[-1]['total'],loss_eager=a.item(),loss_fast=b.item(),gradient_rel_l2=rel,min_cos=min_cos))
        del model,selected,a,b
    assert counts[0]==counts[1]; torch.testing.assert_close(chunk0[0],chunk0[1],atol=0,rtol=0); print(f'Equal counts and exact chunk-0 logits. Two-chunk losses {losses}',flush=True)
    for row in evidence_rows: row['chunk0_max_diff']=(chunk0[0]-chunk0[1]).abs().max().item()
    return evidence_rows


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--device',choices=['cpu','cuda'],default='cpu'); ap.add_argument('--primitives-only',action='store_true'); args=ap.parse_args(); d=torch.device(args.device)
    torch.manual_seed(1); test_primitives(d)
    if not args.primitives_only:
        rows=test_model(d,TorchGPUDonorTables('yam_v3_ab/qwen4_donor_16k',d))
        if os.environ.get('YAM_RECORD_PREFLIGHT')=='1':
            import qualia,asyncio
            async def record():
                print(await qualia.table('yam-v3-cuda-stack-parity').write(rows,row_ids=[f'{args.device}_{r["arm"]}' for r in rows]))
            asyncio.run(record())
