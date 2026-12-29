"""Check visible CUDA devices, optionally launching the installed InstantGS kernels."""
import argparse
import math
import re
import sys


def check_gpu(torch):
    if not torch.version.cuda:
        raise RuntimeError('Install CUDA-enabled PyTorch, not a CPU-only or ROCm build.')
    count = torch.cuda.device_count()
    if not count or not torch.cuda.is_available():
        raise RuntimeError('No visible CUDA GPU. Check the NVIDIA driver, CUDA_VISIBLE_DEVICES '
                           'or the Colab GPU runtime.')
    # The training process uses ordinal 0 and PyTorch builds for all visible GPUs.
    for index in range(count):
        name = torch.cuda.get_device_name(index)
        major, minor = torch.cuda.get_device_capability(index)
        device = f'cuda:{index} {name} (compute capability {major}.{minor})'
        if (major, minor) < (8, 0):
            raise RuntimeError(f'{device} is unsupported: InstantGS requires 8.0+ (Ampere or newer). '
                               'Select a compatible GPU with CUDA_VISIBLE_DEVICES. '
                               'TORCH_CUDA_ARCH_LIST cannot upgrade hardware.')
        print(device, flush=True)


def check_toolkit(nvcc_output, torch_cuda):
    match = re.search(r'release (\d+)\.(\d+)', nvcc_output)
    if not match:
        raise RuntimeError('Cannot determine CUDA Toolkit version from nvcc --version.')
    version = tuple(map(int, match.groups()))
    if version < (12, 3):
        raise RuntimeError(f'{match[0]} lacks the required CUB radix-sort APIs. '
                           'Use CUDA Toolkit 12.3+ (prefer 12.8 or 12.9).')
    if match[1] != torch_cuda.split('.')[0]:
        raise RuntimeError(f'nvcc {match[0]} and PyTorch CUDA {torch_cuda} differ in major version. '
                           'Set CUDA_HOME to a matching toolkit or install matching PyTorch.')


def check_built(torch):
    import _instantgs
    import instantgs
    from instantgs_cuda_context import retain_cuda_context
    from instantgs_image_loader import decode_image
    import numpy
    from PIL import Image

    # Import alone cannot detect a binary built for the wrong GPU architecture.
    points = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=torch.float32)
    model = _instantgs.gaussian_model.point_cloud_parameters(
        points, torch.full_like(points, 0.5), opacity=0.1, sh_c0=0.5 / math.sqrt(math.pi))
    torch.cuda.synchronize()
    if not model.scaling.is_cuda or not torch.isfinite(model.scaling).all().item():
        raise RuntimeError('CUDA point-cloud initialization returned invalid scales.')
    print(f'InstantGS CUDA kernel OK: {_instantgs.__file__}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--built', action='store_true', help='also import training dependencies and run a CUDA kernel')
    args = parser.parse_args()
    try:
        import torch
        check_gpu(torch)
    except Exception as error:
        sys.exit(f'CUDA preflight failed: {error}. Requires CUDA-enabled PyTorch and an NVIDIA GPU.')
    if args.built:
        try:
            check_built(torch)
        except Exception as error:
            sys.exit(f'InstantGS CUDA check failed: {error}. See cuda/README.md and rebuild with '
                     '"cd cuda && python setup.py build_ext --inplace --force".')


if __name__ == '__main__':
    main()
