#!/usr/bin/env bash
set -euo pipefail
binary=$(realpath "$1")
work=$(mktemp -d)
scene=$(dirname "$0")/scene
export LP_NUM_THREADS=2
export VK_DRIVER_FILES=$(find /usr/share/vulkan/icd.d -name 'lvp*.json' -print -quit)
[[ -n "$VK_DRIVER_FILES" ]] || { echo 'Mesa lavapipe not installed' >&2; exit 1; }
for n in 10 50 100; do
  for i in 0 1 2 3; do
    start=$(date +%s%N)
    "$binary" train "$scene" --iterations "$n" --eval --model-path "$work/$n-$i" > "$work/$n-$i.log" || { cat "$work/$n-$i.log"; exit 1; }
    end=$(date +%s%N)
    echo "$n $i $(((end-start)/1000000))" >> "$work/times"
  done
done
node "$(dirname "$0")/report.mjs" "$work" "$binary" "$2" "$(dpkg-query -W -f='${Version}' mesa-vulkan-drivers)"
