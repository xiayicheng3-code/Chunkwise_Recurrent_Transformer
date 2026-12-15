"""RTX PRO 6000 benchmark only, without automatically starting the LR sweep.

python -m yam_v3_cuda.benchmark_training --verify --seconds 1050
CUDA parity scripts for attention and SSD must pass before launching this program.
"""
import argparse, asyncio, gc, json, math, os, time
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
from tqdm import tqdm
import qualia
from yam_v3_cuda.model import LoomYAMv3CUDAModel, build_v3_k2_cuda_config
from yam_v3_cuda.muon_and_data import MuonAdamWOptimizer, TorchGPUDonorTables, PretokBinDataset
from yam_v3_cuda.verify_cuda_stack import test_model, test_primitives

TASK=os.environ.get('YAM_BENCH_TASK_ID'); OUT=Path('yam_v3_ab/logs/cuda-training-benchmark'); OUT.mkdir(parents=True,exist_ok=True)


def run_config(donor, ds, b, n_steps, approach, deadline, seed=42, warmup=1):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); device=donor.device
    torch.cuda.reset_peak_memory_stats(); cfg=build_v3_k2_cuda_config('control',donor.eos_id)
    raw=LoomYAMv3CUDAModel(cfg).to(device); raw.load_svd_lm_head(donor.load_lm_head_svd())
    opt=MuonAdamWOptimizer(raw,total_steps=100); ga=64//b; per=cfg.seq_len*64
    perm=np.random.default_rng(seed+777).permutation(ds.n_windows); steps=[]
    for s in tqdm(range(n_steps),desc=f'{approach} B{b}',unit='update'):
        if time.monotonic() >= deadline or (steps and time.monotonic()+steps[-1]['seconds']+2>deadline): break
        torch.cuda.synchronize(); t0=time.perf_counter(); opt.zero_grad()
        ids=ds.get_windows_torch(perm[s*64:(s+1)*64],device); valid=(ids[0]!=donor.eos_id); denom=valid.sum().float().clamp_min(1); loss_sum=torch.zeros((),device=device)
        event_start=torch.cuda.Event(enable_timing=True); after_fw=torch.cuda.Event(enable_timing=True); after_bw=torch.cuda.Event(enable_timing=True)
        forward_ms=backward_ms=0.
        for g in range(ga):
            sl=slice(g*b,(g+1)*b); x,y,*u=(z[sl] for z in ids); event_start.record()
            de,e=donor.gather_batch(*u); loss=raw(x,y,e,de); weighted=loss*(valid[sl].sum().float()/denom); after_fw.record()
            weighted.backward(); after_bw.record(); loss_sum+=weighted.detach()
            after_bw.synchronize(); forward_ms+=event_start.elapsed_time(after_fw); backward_ms+=after_fw.elapsed_time(after_bw)
            del de,e,weighted,loss
        norm=torch.nn.utils.clip_grad_norm_(raw.parameters(),1.).item(); loss_value=loss_sum.item()
        if not (math.isfinite(norm) and math.isfinite(loss_value)): raise ValueError(f'Nonfinite at update {s+1}: loss={loss_value}, norm={norm}')
        opt.step(); torch.cuda.synchronize(); dt=time.perf_counter()-t0
        row=dict(approach=approach,b_mb=b,step=s+1,loss=loss_value,grad_norm=norm,seconds=dt,fw_s=forward_ms/1000,bw_s=backward_ms/1000,tok_s=per/dt,peak_vram_gb=torch.cuda.max_memory_allocated()/1.e9)
        steps.append(row); print(json.dumps(row),flush=True)
        with (OUT/f'{approach}-b{b}.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
    if len(steps)!=n_steps or len(steps)<=warmup: return None,steps
    dt=sum(z['seconds'] for z in steps[warmup:]); n=len(steps)-warmup
    return dict(approach=approach,b_mb=b,grad_accum=ga,tok_s=n*per/dt,peak_vram_gb=max(z['peak_vram_gb'] for z in steps),n_steps=n,tokens_per_step=per),steps


async def main(args):
    # Deadline includes donor IO and this program's parity checks; outer shell has its own firm bound.
    deadline=time.monotonic()+args.seconds; dev=torch.device('cuda')
    print(torch.__version__,torch.cuda.get_device_name(),torch.cuda.get_device_capability(),flush=True)
    torch.set_float32_matmul_precision('high'); donor=TorchGPUDonorTables('yam_v3_ab/qwen4_donor_16k',dev)
    ds=PretokBinDataset(donor.donor_dir,'train'); os.environ['YAM_FAST']='1'
    if args.verify: test_primitives(dev); test_model(dev,donor)
    gc.collect(); torch.cuda.empty_cache(); os.environ['YAM_FAST']='1'
    results=qualia.table('yam-v3-cuda-throughput'); hist=qualia.table('yam-v3-cuda-training-pilot'); rows=[]
    async def record(b,n,approach):
        try: row,steps=run_config(donor,ds,b,n,approach,deadline)
        except torch.OutOfMemoryError as e:
            msg=str(e); print(f'OOM: B{b}: {msg}',flush=True); (OUT/f'{approach}-b{b}-oom.txt').write_text(msg); row,steps=None,[]
        gc.collect(); torch.cuda.empty_cache()
        if steps:
            await hist.write(steps,row_ids=[f'{approach}_b{b}_s{x["step"]}' for x in steps]); await hist.flush()
        if row:
            rid=f'{approach}_b{b}'; receipt=await results.write([row],row_ids=[rid]); print('Benchmark receipt',receipt,flush=True)
        if row and approach=='ten_step_smoke':
            first=float(np.mean([s['loss'] for s in steps[:3]])); last=float(np.mean([s['loss'] for s in steps[-3:]]))
            print(f'Smoke loss, mean of first/last three: {first:.6f} -> {last:.6f}',flush=True)
            if last>=first:
                print('Smoke did not show initial learning; withholding promotion.',flush=True); return None
        return row
    for b in args.batches:
        if time.monotonic()>=deadline: break
        row=await record(b,args.trial_steps,'fused_v3');
        if row: rows.append(row)
    if rows:
        best=max(rows,key=lambda r:r['tok_s']); rid=f'fused_v3_b{best["b_mb"]}'
        print('Fastest complete benchmark',best,flush=True)
        smoke=await record(best['b_mb'],10,'ten_step_smoke') if time.monotonic()<deadline else None
        if smoke is None:
            print('Ten-step stability smoke did not complete; no configuration promoted.',flush=True); return
        if TASK:
            for var,col in [('best_tok_s','tok_s'),('peak_vram_gb','peak_vram_gb'),('best_b_mb','b_mb')]: await results.bind_output(TASK,var,row_ids=[rid],columns=[col])
        (OUT/'winning-config.json').write_text(json.dumps(best,indent=2)); print('BEST',best,flush=True)
    else: print('No timed configurations passed.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--seconds',type=int,default=1050); p.add_argument('--verify',action='store_true'); p.add_argument('--batches',nargs='+',type=int,default=[16,32,64]); p.add_argument('--trial-steps',type=int,default=3); asyncio.run(main(p.parse_args()))
