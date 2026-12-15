"""Compile production BF16 memory kernels to real SM120 device images without a GPU."""
import argparse
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from yam_v3_cuda.kernels import _mw,_mr,_ple


def compile_kernel(fn,ptr_types,values,sm):
    sig=dict(zip(fn.arg_names[:len(ptr_types)],ptr_types,strict=True)); const=dict(zip(fn.arg_names[len(ptr_types):],values,strict=True)); sig.update(dict.fromkeys(const,'constexpr'))
    obj=triton.compile(ASTSource(fn,sig,const),target=GPUTarget('cuda',sm,32),options={'num_warps':4,'num_stages':3}); assert obj.asm['cubin']
    print(f'{fn.__name__} {values}: cubin={len(obj.asm["cubin"])} bytes, smem={obj.metadata.shared}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sm',type=int,default=120);sm=p.parse_args().sm
    compile_kernel(_ple,['*i32']*3+['*u8']*2+['*bf16']*2+['*i64']*2+['*bf16'],[23703573157769,20109073645365,8052911324071,2**17],sm)
    for bwd in [False,True]:
        for h in (4,8):compile_kernel(_mw,['*fp32','*bf16','*bf16','*fp32','*fp32','*fp32','*bf16','*bf16','*fp32','*fp32'],[h,.8,.3,1e-6,bwd],sm)
        for h in (2,16,20):compile_kernel(_mr,['*fp32','*bf16','*bf16','*bf16','*fp32','*bf16'],[h,max(16,triton.next_power_of_2(h)),1e-6,bwd],sm)
