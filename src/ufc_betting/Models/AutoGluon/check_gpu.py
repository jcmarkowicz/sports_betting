"""Check CUDA without starting training: python -m ufc_betting.Models.AutoGluon.check_gpu."""

import json
import sys
from importlib.metadata import version


def check_gpu(expected_gpu='4090', num_gpus=1):
    import torch
    from autogluon.common.utils.resource_utils import ResourceManager

    if not torch.cuda.is_available():
        raise RuntimeError(f'CUDA is unavailable in {sys.executable}; install CUDA-enabled PyTorch.')
    count = torch.cuda.device_count()
    ag_count = ResourceManager.get_gpu_count_torch()
    if num_gpus < 1 or min(count, ag_count) < num_gpus:
        raise RuntimeError(f'Requested {num_gpus} GPUs; PyTorch sees {count}, AutoGluon sees {ag_count}')
    devices = [dict(index=i, name=torch.cuda.get_device_name(i),
                    memory_gib=round(torch.cuda.get_device_properties(i).total_memory / 2**30, 2))
               for i in range(count)]
    if expected_gpu and expected_gpu.lower() not in devices[0]['name'].lower():
        raise RuntimeError(f'Expected {expected_gpu} on cuda:0, found {devices[0]["name"]}')
    # Detection alone is insufficient: actually launch and synchronize a CUDA kernel.
    x = torch.ones((32, 32), device='cuda:0')
    result = (x @ x).sum().item()
    torch.cuda.synchronize()
    if result != 32768:
        raise RuntimeError('CUDA calculation returned an unexpected result')
    report = dict(python=sys.executable, torch=torch.__version__, cuda=torch.version.cuda,
                  autogluon=version('autogluon.tabular'), autogluon_gpu_count=ag_count,
                  devices=devices, cuda_computation='passed')
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    check_gpu()
