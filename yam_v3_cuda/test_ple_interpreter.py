"""CPU Triton interpreter check of real token IDs, production multipliers, both ngram orders.
Use compact deterministic byte/scale tables so the interpreter needn't mirror an 11 GB tensor.
The production eager tables are separately tested by verify_cuda_stack.
"""
import os
os.environ['TRITON_INTERPRET']='1'
from types import SimpleNamespace
import json
from pathlib import Path
import numpy as np
import torch
from yam_v3_cuda.muon_and_data import _OT_MOD,NF4_LEVELS_F32,UE5M3_LUT_F32,PretokBinDataset
from yam_v3_cuda.kernels import ple_gather


def main():
    path=Path('yam_v3_ab/qwen4_donor_16k'); manifest=json.loads((path/'qwen4_donor_manifest.json').read_text()); mul=manifest['engram_int4']['multipliers']; hv,ho,n=_OT_MOD.qwen4_build_head_vocabs_and_offsets(base=257)
    ds=PretokBinDataset(path,'train',seq_len=17); _,_,*ids=ds.get_windows_torch(np.array([0,23,37]),torch.device('cpu'))
    rng=np.random.default_rng(121); pk=rng.integers(256,size=(n,64),dtype='uint8'); sc=rng.integers(256,size=(n,4),dtype='uint8'); raw=np.arange(256)
    lut=np.stack([NF4_LEVELS_F32[raw%16],NF4_LEVELS_F32[raw//16]],-1); rows=_OT_MOD.compute_qwen4_ple_rows(ids[2].numpy(),ids[1].numpy(),ids[0].numpy(),mul,hv,ho)
    m=SimpleNamespace(m0=mul[0],m1=mul[1],m2=mul[2],out_dtype=torch.float32,head_vocabs=torch.from_numpy(hv),head_offsets=torch.from_numpy(ho),packed_gpu=torch.from_numpy(pk),scales_gpu=torch.from_numpy(sc),nf4_lut=torch.from_numpy(lut),scale_lut=torch.from_numpy(UE5M3_LUT_F32))
    actual=ple_gather(m,*ids).numpy(); expected=(lut[pk[rows]].reshape(*rows.shape,4,32)*UE5M3_LUT_F32[sc[rows]][...,None]).reshape(actual.shape)
    np.testing.assert_array_equal(actual,expected); print(f'Bitwise agreement on {actual.size} values, {rows.size} head lookups; real donor IDs through {max(int(i.max()) for i in ids)}.',flush=True)


if __name__=='__main__':main()
