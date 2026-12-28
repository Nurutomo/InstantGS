#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
build=${1:-"$root/build/wasm"}
emcmake cmake -S "$root" -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --target instantgs_ply_wasm --parallel 2
mkdir -p "$root/web/wasm"
cp "$build/wasm/instantgs.mjs" "$root/web/wasm/instantgs.mjs"
cp "$build/wasm/instantgs.wasm" "$root/web/wasm/instantgs.wasm"
