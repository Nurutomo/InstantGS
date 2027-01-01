# InstantGS CUDA training

This directory contains the upstream CUDA trainer from upstream [jonggul2/InstantGS](https://github.com/jonggul2/InstantGS) `ecabd19`, with local headless-build changes. Its Python environment and native extensions are independent of the repository's CPU/Vulkan build. Training is **headless by default**: no GLFW, Vulkan SDK, shader compiler or display is required. See [UPSTREAM.md](UPSTREAM.md) for the original usage and attribution; use the installation steps below instead of its viewer setup.

## Before building

- Use Linux x86-64 with an NVIDIA GPU of **compute capability 8.0 or higher**, such as an A100 or L4. A T4 (7.5) or V100 (7.0) cannot execute the warp reductions in `instantgs/cuda/common/cuda.cuh` or the `mma.sync.m16n8k16` instruction in `instantgs/cuda/rasterizer/backward.cu`. Setting `TORCH_CUDA_ARCH_LIST` cannot fix this. On mixed systems, set `CUDA_VISIBLE_DEVICES` to the compatible GPU before both building and running. The trainer uses visible ordinal 0.
- Use CUDA-enabled PyTorch and a matching **full toolkit** (nvcc, runtime headers and CCCL/CUB), not just a driver or PyTorch wheel. Upstream targets Python 3.11, PyTorch 2.8, CUDA 12.9, GCC 11 and NVIDIA driver 575+. CUDA 12.8 with matching PyTorch is another candidate for Colab. Use a toolkit and PyTorch version that support your specific GPU; for example, native Blackwell targets need CUDA 12.8 or newer.
- **CUDA 12.3 is a lower bound, not a guarantee.** `instantgs/cuda/common/launch_graph.h` requires CUDA 12, but `instantgs/cuda/training/radix_sort.cu` also uses CUB agent `bit_ordered_type`, missing from the standard CUDA 12.0–12.2 headers and present in CUDA 12.3 (CUB 2.2). These are internal CUB APIs. Prefer upstream versions if compilation fails. Do not mix toolkit and PyTorch CUDA major versions.

## Colab or pip

Start in the repository root. On Colab select a compatible GPU runtime and keep its CUDA-enabled PyTorch. For a local pip build use a separate virtual environment with matching PyTorch already installed. The apt commands require root; use `sudo` locally as needed.

```sh
python cuda/check_device.py
nvcc --version
python -c 'import torch; print(torch.__version__, torch.version.cuda)'
apt-get update
apt-get install -y build-essential libjpeg-dev libdeflate-dev
python -m pip install ninja setuptools wheel numpy Pillow
(cd cuda && MAX_JOBS=2 python setup.py build_ext --inplace)
python cuda/check_device.py --built
```

For a wheel installation instead of an in-place build, run `MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps ./cuda` in the prepared environment. The build needs the active PyTorch installation. Keep the source checkout for `train.py` and `render.py`. The [Bicycle notebook](colab_bicycle.ipynb) also installs `remotezip` for dataset download; it is not a trainer dependency.

## Conda alternative

```sh
conda env create -f cuda/environment.yml
conda activate instantgs
python cuda/check_device.py
(cd cuda && MAX_JOBS=2 python setup.py build_ext --inplace)
python cuda/check_device.py --built
```

Environment creation installs dependencies only. The optional upstream desktop viewer requires GLFW, glslang, Vulkan headers and loader. In the conda environment install `glfw glslang vulkan-headers libvulkan-loader` from conda-forge and set `INSTANTGS_BUILD_VIEWER=1` for the pip wheel installation above. Skip this on Colab.

## Verification and blockers

The first check reports the visible GPU names and compute capabilities without needing nvcc or the extensions. `setup.py` checks the same hardware even with an architecture override and verifies nvcc. `--built` imports the training package, image loader and CUDA context helper, initializes four synthetic points through `_instantgs`, synchronizes CUDA and checks for finite GPU scales. It does not run a training benchmark. The repository launcher runs this check before CUDA training.

- No visible GPU or CPU-only PyTorch: check runtime selection, driver and `CUDA_VISIBLE_DEVICES`. A T4 requires a different runtime, not a different compiler flag.
- Missing nvcc or mismatched versions: set `CUDA_HOME` to the matching toolkit root. The CUDA version printed by `nvidia-smi` is not the installed compiler version.
- Missing `jpeglib.h` or `libdeflate.h`: install the development packages above. If compilation is killed for memory, reduce `MAX_JOBS` to `1`.
- After changing GPU or PyTorch, rebuild with `--force` appended to `build_ext --inplace` and rerun `--built` to catch stale binaries or missing kernel images.

CPU-only regression checks: `python3 cuda/test_device.py`. These simulate the hardware and build configuration; they do not verify compilation or GPU execution.
