# InstantGS

InstantGS is an experimental C++17/Vulkan compute implementation of a Gaussian-splat trainer with a native CLI, a CPU PLY reference renderer, and a local browser WebGL2 viewer. Its PLY and COLMAP support is useful now, but the trainer is **not a validated faithful port** of the original training pipeline. Kernel arithmetic, random streams, camera batches, training metrics, structure decisions, checkpoint continuation, and GPU performance still need independent reference comparisons.

## Training backends

Choose one backend explicitly with `python3 backend.py train DATASET --backend MODE --model-path OUT`. This standard-library launcher does not try a different backend after a failure. The selected device is printed at startup. The CUDA implementation was restored from `e2a14b9` under [`cuda/`](cuda/README.md); CMake and native CI do not import Python or build CUDA.

| Mode | Required hardware/runtime | Build | Speed and limitations |
|---|---|---|---|
| `cpu` | CPU and a software Vulkan ICD such as Mesa Lavapipe (`mesa-vulkan-drivers` on Ubuntu) | CMake with `-DINSTANTGS_REQUIRE_VULKAN=ON` | Slow reference training via software Vulkan, **not** a native CPU trainer. |
| `vulkan` | Integrated or discrete GPU with a hardware Vulkan compute driver | Same CMake build | Prefers a compatible discrete GPU, then an integrated GPU. Rejects software devices. Physical GPU speed unmeasured here. |
| `cuda` | Linux, NVIDIA compute capability **8.0+**, CUDA PyTorch and matching NVCC (toolkit 12.3+) | [Headless setup](cuda/README.md): `cd cuda && python setup.py build_ext --inplace` | Upstream GPU kernels; no graphics ICD or `/dev/dri` needed. Tesla T4 (`sm_75`) is unsupported. CUDA throughput not measured here. |

### Bicycle: same split and output layout

Run from the repository root. Use a new or empty output directory for each run. Change `MODE` to compare devices, keeping the same dataset, image level and iteration count. For Colab, open [`cuda/colab_bicycle.ipynb`](cuda/colab_bicycle.ipynb) on a compatible GPU. It fetches just the selected Bicycle images and sparse model from the Mip-NeRF 360 archive.

```sh
MODE=cpu  # or vulkan, cuda
OUT=output/bicycle-$MODE
python3 backend.py train data/mipnerf360/bicycle --backend "$MODE" \
  --images images_8 --iterations 1000 --model-path "$OUT" --eval --export-images
python3 cuda/validate_outputs.py "$OUT" --iterations 1000
```

The launcher looks for `build/instantgs` (`.exe` on Windows); pass `--binary PATH` for another native build. The native `train` and `full-eval` commands accept `--backend cpu|vulkan` directly without Python. Omitting it from those native commands preserves the existing first-compatible-device selection, which may use software Vulkan. The shared launcher requires a mode; there is no implicit `auto`.

For Windows profiling, set `$env:INSTANTGS_PROFILE = "1"` in PowerShell before launching native training. Check the startup device name. Each `[TRAIN_PROFILE]` line reports one update in milliseconds, excluding checkpoint writes. `submitWaitMs` measures host time submitting and waiting for Vulkan work **within** the stage times; it is not GPU utilization. `asyncViews` counts views handed to a CPU worker, not a measure of simultaneous execution. `backwardMs` covers the projected gradients; `otherMs` includes exposed CPU gradient processing, statistics and densification. `bufferMiB` is the total live Vulkan buffer allocation, and `deviceLocalMiB` is the subset using device-local memory. On integrated GPUs this can be shared RAM, not dedicated VRAM. Neither reports physical residency. Compare several updates away from checkpoints at similar Gaussian counts and resolutions. Keep `--iterations` fixed: the 1,000-iteration default starts at one quarter of the input width and height, whereas a 100-iteration run skips progressive downscaling. Remove the setting with `Remove-Item Env:INSTANTGS_PROFILE`.

Both trainers use `N−1` updates for a fresh `--iterations N` run. `--eval` holds out every eighth view starting with the first sorted camera stem. `--export-images` implies `--eval`. At 1,000 iterations compare:

- `point_cloud/iteration_1000/point_cloud.ply`: binary little-endian Gaussian PLY. Both support packed SH-rest codes with per-32-vertex exponent blocks. Native optimizer sidecars are not portable to CUDA.
- `results.json` → `ours_1000` → `PSNR` and `SSIM`. CUDA evaluates the saved PLY without LPIPS downloads. Native training evaluates its final model. These are comparable outputs, not a guarantee of numerical parity.
- `test/ours_1000/{gt,renders}/00000.png` and subsequent pairs in held-out order. Compare the same index and check the ground truth. CUDA's root `cameras.json` and per-view keys differ from the native viewer manifest and keys. The validator checks file structure, reported scores and paired frame dimensions, not image quality.

## Native requirements

- CMake 3.16+
- GCC, Clang, or MSVC with C++17 support
- PNG and JPEG development libraries
- Node.js 18+ for the web viewer's local server/parser tests
- Eigen 3.3+ headers for the Vulkan build (`libeigen3-dev` on Ubuntu, `eigen3` in vcpkg, `eigen` in Homebrew)
- Vulkan headers/loader, a working Vulkan compute device, and `glslangValidator` (or `glslang`) for native training
- A WebGL2-capable browser for the viewer

Configure Vulkan explicitly for trainer/release builds:

```sh
cmake -S . -B build -DINSTANTGS_REQUIRE_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
(cd build && ctest --output-on-failure)
node web/test_parser.mjs
```

For the standalone **native CPU reference renderer** and core tests only, configure a separate build with `cmake -S . -B build/cpu -DINSTANTGS_BUILD_VULKAN=OFF`. This build cannot train. The Vulkan build embeds compiled SPIR-V in the executable. Local tests here used Mesa lavapipe, which does not establish physical-GPU correctness or performance.

## CI build artifacts

`.github/workflows/build-artifacts.yml` builds for Linux and Windows on x86-64 and ARM64, and for macOS on Apple Silicon (ARM64) only. Unix outputs use a tar archive to retain executable permissions; Windows packages include the Vulkan loader DLL. The workflow requires Vulkan support. Hosted platform jobs and their artifacts have **not** been verified in this environment; they are not installers.

### Ubuntu x86-64 microbenchmark

The Ubuntu 24.04 x86-64 job packages the committed Bicycle PLY, preview and measured metadata from `benchmarks/assets/` into the Pages report. The report embeds the project’s existing WebGL2 viewer, which fetches the same-origin PLY and opens it locally in the browser. It also shows one held-out original beside the render exported from the exact same camera and resolution. Main-branch builds publish these alongside raw JSON to [GitHub Pages](https://nurutomo.github.io/InstantGS/); pull requests do not deploy. The Pages viewer uses a small WebAssembly PLY decoder and WebGL2 for drawing; the JavaScript parser remains as compatibility fallback. Downloading the PLY is optional. To repeat training on an extracted Mip-NeRF 360 Bicycle scene, use `bash benchmarks/run-bicycle.sh build/instantgs DATASET_ROOT OUTPUT_DIR ITERATIONS` (requires the scene's `images_8/` and `sparse/0/` files).

Current measured example result, from `benchmarks/assets/bicycle.json`, measured locally on Ubuntu 20.04 with Mesa lavapipe 21.2.6 and two worker threads. This result file records trainer source commit `0e2065355e69c47a93475ed0d4bfe40f645c39d0`; it was measured locally and is not attributed to a GitHub Actions benchmark run:

| Scene | Iteration setting (updates) | Wall time | Gaussians | Held-out PSNR | Held-out SSIM |
|---|---:|---:|---:|---:|---:|
| Mip-NeRF 360 Bicycle, `images_8` | 4 (3 updates) | 473.7 s | 54,275 | 16.238 dB | 0.2916 |

The checkpoint and 640×426 CPU-reference preview are in `benchmarks/assets/`; this remains a very short, visibly undertrained demo, not a convergence or quality claim. Runtime uses software Vulkan on the available Xeon E5-2697 v3 runner and is not representative of a physical GPU. Source images are not redistributed; the small derived PLY is checked in for direct viewing.

The earlier synthetic smoke from [build 52126554159](https://github.com/Nurutomo/InstantGS/actions/runs/52126554159) remains a separate microbenchmark; it measures a tiny test fixture only, not Bicycle or real-scene quality:

| Iteration setting | Median wall time | PSNR (dB) | SSIM |
|---:|---:|---:|---:|
| 10 | 243 ms | 4.953 | 0.1461 |
| 50 | 418 ms | 12.026 | 0.7367 |
| 100 | 597 ms | 13.918 | 0.8318 |

Each row uses three fresh processes after one warm-up. Time includes startup, training, checkpoint writes and evaluation. The synthetic fixture has four initial Gaussians and three solid-color 32×32 views (two training, one held out). These results do not measure physical GPU throughput or real-scene quality.

## Create a sparse model from photos (experimental)

Put overlapping JPEG or PNG photos in `scene/images/`. Use a single fixed lens, the same image dimensions throughout, little lens distortion and a static subject. Move the camera between shots: rotating in place does not provide depth. No external COLMAP, Python, or CUDA installation is needed.

```powershell
# Generate only, then inspect the registration and reprojection report.
.\build\instantgs.exe sparse .\scene --backend vulkan
# Or generate if missing and train in one command.
.\build\instantgs.exe train .\scene --auto-sparse --backend vulkan --model-path .\output --iterations 1000
```

Both commands accept `--images DIR` and `--focal-px N`. Use the focal length in **pixels at the supplied image resolution**, not millimeters. Providing it fixes the calibration. Otherwise the solver starts at 1.2 times the longer image dimension and refines a shared focal length. The principal point is centered; undistort wide-angle photos first. Guessed calibration can be unreliable, especially for straight-line motion.

Vulkan computes multiscale keypoints, oriented gradient descriptors and mutual ratio-tested matches. CPU code verifies pairs, estimates poses, triangulates tracks and performs bundle adjustment. `--backend vulkan` requires a hardware GPU; `--backend cpu` explicitly requests software Vulkan. Up to 30 images are matched exhaustively; for longer sequences use zero-padded filenames in capture order (eight neighboring images ahead). Unregistered photos are excluded. Check registration coverage as well as reprojection error: low error on a small subset does not imply a complete reconstruction.

The result is a COLMAP `SIMPLE_PINHOLE` model in `sparse/0/` with `cameras.bin`, `images.bin` and `points3D.bin`, not a COLMAP database. Existing readable models in `sparse/0/` or `sparse/` are reused, not recalibrated. Use a fresh dataset folder to regenerate. An incomplete model stops generation. `--auto-sparse` is opt-in for fresh training, not resume or metrics-only runs.

## Training

```sh
./build/instantgs train DATASET_ROOT --backend vulkan --images images --iterations 1000 \
  --model-path output/scene --eval
```

The dataset root contains `sparse/0/{cameras.bin,images.bin,points3D.bin}` plus the chosen image directory. Images may match the COLMAP dimensions or be a compatible 2×/4×/8× pyramid level; images wider than 1600 pixels are capped, without resizing COLMAP camera metadata. `--init-ply FILE` starts from trainable PLY weights. `--resume ITERATION` requires both `point_cloud.ply` and `optimizer_state.bin` from the named checkpoint. Resuming requires the same dataset/schedule/seed for reproducible draws. `--metrics-only` runs evaluation without writing a checkpoint. `--white-background` changes the training/evaluation background.

Optimizer sidecar v6 stores Adam moments, global and per-Gaussian ages, visibility, density/structure state, and segmented EMA residuals. Readers accept sidecars v3–v6. A PLY without its sidecar is weights-only and cannot resume optimizer state.

`--eval` reports PSNR/SSIM. Optional LPIPS uses a local native `IGLPIPS1` file: 58,864,648 bytes containing little-endian float32 VGG16 feature convolution weights/biases (OIHW, 13 layers) followed by LPIPS-v0.1 linear channel vectors (64, 128, 256, 512, 512). There are no bundled/downloaded pretrained weights and no real-weight LPIPS parity result.

### Native benchmark driver

```sh
./build/instantgs full-eval --scene truck --output-path eval
./build/instantgs full-eval --preset quality --scene bicycle --metrics-only
./build/instantgs full-eval --scene truck --output-path eval --skip-training
```

The default preset uses 1000 iterations; `quality` uses 1600. The 13 scene names are divided among `--mipnerf360`, `--tanksandtemples`, and `--deepblending` roots, defaulting to `data/mipnerf360`, `data/tandt`, and `data/db`. Each model is stored under the output root, defaulting to `eval` or `eval_quality`. The driver supports scene/root selection, presets, output, iteration override, skip-training/evaluation/metrics, metrics-only, and LPIPS weights. It does **not** implement the remaining upstream training-option surface or aggregate multiple prior runs into a combined report. `--skip-training` loads the selected preset/iteration PLY only. Test image exports use `test/ours_N/{renders,gt}/NNNNN.png`.

Scheduled structure statistics require at least 8×8 pixels and each sampled resolution must produce supported 9- or 11-tap response filters. A dataset may be valid for a short run yet fail when a schedule requests unsupported structure statistics.

### Local real-scene smoke

A two-iteration run of the local Mip-NeRF 360 Stump scene (`images_8`, 125 cameras, 32,049 initial Gaussians) completed on lavapipe and wrote an iteration-2 checkpoint. A separate 100-iteration attempt was stopped after remaining CPU-bound for minutes without output. This is a basic real-scene smoke, not a benchmark result. The original 1000/1600-step preset completion above was verified only on a tiny synthetic scene.

No independent CUDA-golden comparison has verified projection/compositing, the full 11-component backward gradient, Adam moments/rounding, losses, structure/probe decisions, or training quality. The retained bucket queue and optimizer-prune scorer are Vulkan implementations with passing local tests, not proof of parity. On hardware Vulkan devices the trainer computes L1, L2 and DSSIM loss gradients for all RGB channels in parallel. Software Vulkan uses the CPU loss reference. Both paths compute retained backward gradients with one lane per tile pixel and reuse command pools and scratch buffers. While a view runs, CPU workers can prepare the next camera and finish the previous view’s parameter gradients and statistics in camera order. Projection readback overlaps tile sorting and compositing. The trainer waits on submission fences before using GPU outputs and finishes CPU accumulation before Adam.

Hardware GPUs dispatch Adam across Gaussian blocks and parameter components in two dimensions, with batches sized to fit a 128 MiB state buffer. Software Vulkan retains smaller 32,768-splat batches and runs gradient accumulation inline. Adam keeps active Gaussian parameters and moments in double-buffered device-local storage when available. During ordinary CLI updates (`adamDeferred=1`), only one 32-bit word per active component returns to the CPU for rendering and statistics. Adam moments stay on the device. Full state is synchronized at checkpoints, density events, SH layout changes, EMA commit and the last update. The single-step API and ordinary callbacks still receive complete state. Host edits and resized batches can require a fresh upload. If device-local allocation fails, Adam uses host-visible storage with Vulkan compute. No physical Vulkan GPU or Khronos validation layers were available.

## Rendering

```sh
./build/instantgs render model.ply render.png --backend cpu --width 1600 --height 900 --fov 55
```

This is a fitted-camera CPU reference renderer, not the training renderer. Native binary little-endian Gaussian PLY read/write preserves raw DC, opacity, log-scale, quaternion, packed SH-rest and exponent data. ASCII PLY is unsupported.

## Browser viewer

```sh
node web/serve.mjs
```

Open `http://127.0.0.1:8137/` and select a PLY. Loading stays in the browser; it does not upload the file. Click the scene to fly with WASD and drag to look, or switch to Orbit. Try Bicycle to select a camera and compare the original with the matching native render. WebGL2 does not display higher-order SH. See [local training](web/README.md#local-training) to enable the Start training button, logs and ETA.

## Source layout

- `cuda/`: isolated Python/CUDA training, evaluation, setup, and Colab example.
- `src/setup/`: binary COLMAP loading, camera metadata, point cloud, split and image loading.
- `src/train/`: schedules, losses, Vulkan rendering/backward, Adam, EMA, densification, checkpointing and evaluation.
- `src/render/`: PLY/image I/O, CPU reference rendering and CLI.
- `tests/`: core, schedule, loss, optimizer, densification, Vulkan and trainer tests.
- `web/`: local WebGL2 viewer/server/parser tests.
- `assets/`: project assets.

## Citation and license

See [CITATION.cff](CITATION.cff). Code is licensed under [Apache-2.0](LICENSE).
