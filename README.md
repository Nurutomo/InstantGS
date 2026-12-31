<h1 align="center">InstantGS</h1>

<p align="center"><strong>Redesigning 3D Gaussian Splatting for Subsecond Training</strong></p>

<p align="center">
  <a href="https://jonggul2.github.io/">Jongyoon Kim</a> · <a href="https://sites.google.com/view/jungdam">Jungdam Won</a><br>
  Seoul National University
</p>

<p align="center">
  <a href="https://jonggul2.github.io/instantgs/"><img src="https://img.shields.io/badge/Project-Page-blue" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2612.29510"><img src="https://img.shields.io/badge/arXiv-2612.29510-b31b1b" alt="arXiv: 2612.29510"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green" alt="License: Apache 2.0"></a>
</p>

<p align="center"><strong>InstantGS trains a scene in under 1 second.</strong></p>

<p align="center">
  <img src="assets/teaser.avif" width="100%" alt="Twelve scenes training in real time on one RTX 5090, with the training-time bar">
</p>

<p align="center"><sub>12 scenes from Mip-NeRF360, Tanks&amp;Temples, and Deep Blending, trained on one RTX 5090.</sub></p>

This repository contains the official implementation of InstantGS, which redesigns both the 3DGS training
algorithm and its GPU execution.

## News

- **[Dec 2026]** InstantGS now supports Windows and training with Vulkan on NVIDIA, AMD and Intel GPUs.

## Installation

InstantGS runs on Linux and Windows with either backend, selected automatically during installation:

- **CUDA:** NVIDIA GPU, Ampere (RTX 30 series) or newer, driver 575 or newer
- **Vulkan:** any other GPU with a Vulkan 1.3 driver

On Windows, first install the [Build Tools for Visual Studio 2022](https://aka.ms/vs/17/release/vs_BuildTools.exe) with
"Desktop development with C++".

The conda environment includes all other dependencies, so no system CUDA toolkit or Vulkan SDK is needed.

```bash
git clone https://github.com/jonggul2/InstantGS.git
cd InstantGS
conda env create --file environment.yml
conda activate instantgs
```

To use Vulkan instead of CUDA on an NVIDIA GPU (18% slower training), replace the `conda env create` line with:

Linux:

```bash
CONDA_OVERRIDE_CUDA=" " conda env create --file environment.yml
```

Windows:

```bat
cmd /c "set CONDA_OVERRIDE_CUDA= && conda env create --file environment.yml"
```

## Datasets

Download the three benchmark archives and unzip them into `data/`:

```bash
mkdir -p data/mipnerf360
wget https://storage.googleapis.com/gresearch/refraw360/360_v2.zip
wget https://storage.googleapis.com/gresearch/refraw360/360_extra_scenes.zip
wget https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip
unzip 360_v2.zip -d data/mipnerf360
unzip 360_extra_scenes.zip -d data/mipnerf360
unzip tandt_db.zip -d data
```

This gives the 13 scenes of the paper:

```
data/
├── mipnerf360/   bicycle bonsai counter flowers garden kitchen room stump treehill
├── tandt/        train truck
└── db/           drjohnson playroom
```

## Training and Evaluation

### All scenes

```bash
python full_eval.py                    # InstantGS
python full_eval.py --preset quality   # InstantGS (Quality)
python full_eval.py --metrics_only --output_path output/metrics  # scores only, no models or renders
```

Per-scene results are saved to `eval/<scene>/results.json` (`eval_quality/<scene>/results.json` for Quality).

### Single scene

```bash
python train.py -s data/mipnerf360/bicycle -m output/bicycle --eval -i images_4 --compact_box_mult 0.25 --lambda_dssim 0.65
python render.py -m output/bicycle
```

The benchmark settings per dataset:

| Scenes | Flags |
|---|---|
| Mip-NeRF360 outdoor: bicycle, flowers, garden, stump, treehill | `-i images_4 --compact_box_mult 0.25 --lambda_dssim 0.65` |
| Mip-NeRF360 indoor: room, counter, kitchen, bonsai | `-i images_2 --compact_box_mult 0.25 --lambda_dssim 0.65` |
| Tanks&Temples: truck, train | `--compact_box_mult 0.7 --lambda_dssim 1` |
| Deep Blending: drjohnson, playroom | `--compact_box_mult 0.25 --lambda_dssim 0.65` |

To train several scenes in one run, put `--scene` before the arguments of each:

```bash
python train.py --scene -s data/tandt/truck -m output/truck --scene -s data/db/playroom -m output/playroom
```

## Viewer

An interactive Vulkan viewer for exploring trained scenes in real time.

```bash
instantgs-viewer -m output/bicycle
```

Move with `W` `A` `S` `D` `Q` `E` and look around with the right mouse button. See `Controls` in the viewer for the rest.

<p align="center">
  <img src="assets/viewer.webp" width="100%" alt="The viewer showing the bicycle scene">
</p>

## Results

Averages per benchmark on one RTX 5090. Time is the training time and N is the number of Gaussians.

| Method | Dataset | Time (s) | PSNR | SSIM | LPIPS | FPS | N |
|---|---|---|---|---|---|---|---|
| InstantGS | Mip-NeRF360 | 0.46 | 27.32 | 0.822 | 0.217 | 10070 | 1.5M |
| | Tanks&Temples | 0.39 | 23.58 | 0.857 | 0.172 | 9764 | 0.8M |
| | Deep Blending | 0.23 | 30.21 | 0.910 | 0.252 | 15581 | 0.8M |
| InstantGS (Quality) | Mip-NeRF360 | 1.87 | 28.16 | 0.834 | 0.195 | 5239 | 3.3M |
| | Tanks&Temples | 1.42 | 24.66 | 0.874 | 0.146 | 4834 | 1.8M |
| | Deep Blending | 0.80 | 30.44 | 0.914 | 0.233 | 10710 | 1.6M |

## Citation

```bibtex
@misc{kim2026instantgs,
  title  = {{InstantGS}: Redesigning {3D} Gaussian Splatting for Subsecond Training},
  author = {Kim, Jongyoon and Won, Jungdam},
  year   = {2026},
  eprint = {2612.29510},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.29510}
}
```

## Acknowledgements

We thank the authors of [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and [SAD-GS](https://github.com/LinjieLyu/SADGS) for their great work.

## License

Code is licensed under [Apache-2.0](LICENSE).
