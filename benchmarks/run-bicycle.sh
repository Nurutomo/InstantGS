#!/usr/bin/env bash
set -euo pipefail
binary=$(realpath "$1")
scene=$(realpath "$2")
output=$(realpath -m "$3")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
iterations=${4:-10}
[[ "$iterations" =~ ^[0-9]+$ && "$iterations" -ge 2 ]] || { echo 'iterations must be at least 2' >&2; exit 2; }
[[ -x "$binary" && -d "$scene/images_8" && -f "$scene/sparse/0/points3D.bin" ]] || { echo 'binary or extracted Bicycle scene is incomplete' >&2; exit 2; }
mkdir -p "$output"
threads=$(getconf _NPROCESSORS_ONLN)
export LP_NUM_THREADS=$(( (threads + 1) / 2 ))
export VK_DRIVER_FILES=$(find /usr/share/vulkan/icd.d -name 'lvp*.json' -print -quit)
[[ -n "$VK_DRIVER_FILES" ]] || { echo 'Mesa lavapipe not installed' >&2; exit 1; }
model="$work/model"
start=$(date +%s%N)
"$binary" train "$scene" --images images_8 --iterations "$iterations" --eval --model-path "$model" | tee "$output/train.log"
end=$(date +%s%N)
wall_ms=$(((end-start)/1000000))
ply="$model/point_cloud/iteration_${iterations}/point_cloud.ply"
results="$model/results.json"
[[ -s "$ply" && -s "$results" ]] || { echo 'trainer did not produce both PLY and metrics' >&2; exit 1; }
"$binary" render "$ply" "$work/preview.png" --width 640 --height 426 --fov 55
cp "$ply" "$work/model.ply"
# Re-evaluate this exact checkpoint to export matched held-out camera/image pairs.
mkdir -p "$work/dataset/bicycle"
ln -s "$scene/sparse" "$work/dataset/bicycle/sparse"
ln -s "$scene/images_8" "$work/dataset/bicycle/images_4"
mkdir -p "$work/comparison/bicycle/point_cloud/iteration_${iterations}"
cp "$ply" "$work/comparison/bicycle/point_cloud/iteration_${iterations}/point_cloud.ply"
export VK_DRIVER_FILES
"$binary" full-eval --scene bicycle --iterations "$iterations" --skip-training --mipnerf360 "$work/dataset" --output-path "$work/comparison" --skip-metrics
frames="$work/comparison/bicycle/test/ours_${iterations}"
mv "$frames"/{gt,renders,cameras.json} "$work/"
commit=${GITHUB_SHA:-$(git -C "$(dirname "$0")/.." rev-parse HEAD)}
node --input-type=module - "$work/bicycle.json" "$iterations" "$wall_ms" "$results" "$work/model.ply" "$work/cameras.json" "$commit" <<'NODE'
import {readFileSync, writeFileSync} from 'node:fs';
const [path, iterations, wallMs, metricsPath, plyPath, manifest, commit] = process.argv.slice(2);
const view = JSON.parse(readFileSync(manifest, 'utf8')).cameras.find(c => c.split === 'eval');
const result = JSON.parse(readFileSync(metricsPath, 'utf8'))[`ours_${iterations}`];
const count = Number(readFileSync(plyPath, 'utf8').match(/^element vertex (\d+)$/m)?.[1]);
if (!Number.isSafeInteger(count) || count < 1 || !Number.isFinite(result.PSNR) || !Number.isFinite(result.SSIM))
  throw new Error('invalid checkpoint count or held-out metrics');
writeFileSync(path, JSON.stringify({scene: 'Mip-NeRF 360 Bicycle', iteration_setting: Number(iterations),
  updates_completed: Number(iterations) - 1, wall_ms: Number(wallMs), PSNR: result.PSNR, SSIM: result.SSIM,
  gaussian_count: count, model: 'model.ply', preview: 'preview.png',
  comparison_view: view.name, comparison_width: view.width, comparison_height: view.height,
  source_commit: process.env.BENCHMARK_SOURCE_COMMIT ?? commit,
  hardware: process.env.BENCHMARK_HARDWARE ?? `${process.platform} ${process.arch}`,
  backend: `Mesa lavapipe ${process.env.MESA_VERSION ?? 'version not recorded'}`}, null, 2) + '\n');
NODE
# This output includes every held-out source image. Keep it local, separate from Pages.
node "$(dirname "$0")/report.mjs" "$work" "$output" "${GITHUB_REPOSITORY:-local/InstantGS}" "$commit" "${GITHUB_RUN_ID:-0}" --local
