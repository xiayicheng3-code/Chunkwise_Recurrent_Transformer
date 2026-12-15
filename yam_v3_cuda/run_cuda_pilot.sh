#!/bin/sh
# Run from workspace root, only on the approved RTX PRO 6000. Timeout includes all checks.
set -eu
export YAM_FAST=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -c 'import torch,triton; assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (12,0) and "PRO 6000" in torch.cuda.get_device_name(), "Expected approved RTX PRO 6000 SM120"; print(torch.__version__,triton.__version__,torch.cuda.get_device_name())'
START=$(date +%s)
python -m yam_v3_cuda.test_attention_kernels --device cuda
python -m yam_v3_cuda.test_attention_kernels --device cuda --full
python yam_v3_cuda/test_ssd_kernels.py --device cuda
LEFT=$((1050 - $(date +%s) + START))
test "$LEFT" -gt 20
python -m yam_v3_cuda.benchmark_training --verify --seconds "$LEFT" "$@"
