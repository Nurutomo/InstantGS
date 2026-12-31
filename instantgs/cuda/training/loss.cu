#include "training/loss.h"
#include "common/launch_graph.h"
#include "common/cuda.cuh"
#include "common/math.cuh"
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>

namespace {

constexpr int kWarpSize = 32;

__device__ __forceinline__ float shiftDown(float value, int delta) { return __shfl_down_sync(kFullMask, value, delta); }
// An fma takes the sign in; a product negated afterwards costs an instruction.
__device__ __forceinline__ float negatedProduct(float a, float b) { return fmaf(-a, b, 0.0f); }
#include "training/loss_math.h"

struct Targets {
  const uint8_t* per_view[kMaxBatchViews];
};

constexpr int kStripColumns = kWarpSize - 2 * kStripHalo;
constexpr int kStripWarps = 2;
constexpr int kLossThreads = kStripWarps * kWarpSize;

struct RowPair {
  __half2 image;
  unsigned target[2];
};

__device__ __forceinline__ RowPair loadRows(
    const __half2* image, const uint8_t* target, unsigned read_rows, int y, unsigned px2, unsigned pixel, int W) {
  RowPair rows = {};
  if (unsigned(y) < read_rows) {
    rows.image = image[px2];
    rows.target[0] = target[pixel];
    if (unsigned(y + 1) < read_rows)
      rows.target[1] = target[pixel + W];
  }
  return rows;
}

__global__ void __launch_bounds__(kLossThreads) fusedssimCUDA(int H, int W, int strip_rows,
    const __half2* __restrict__ img1, const __grid_constant__ Targets img2, __half2* __restrict__ dL_dpx2,
    const LossWeights weights, const Divisor strips_x) {
  const int lane = threadIdx.x % kWarpSize;
  // The reduction shows the compiler that the lanes share their rows: the loop synchronizes no warp.
  const unsigned strip = __reduce_max_sync(kFullMask, blockIdx.x * kStripWarps + threadIdx.x / kWarpSize);
  unsigned strip_x;
  const int y0 = divide(strip, strips_x, strip_x) * strip_rows;
  if (y0 >= H) return;
  const int x = strip_x * kStripColumns + lane - kStripHalo;
  const bool writes = lane < kStripColumns && x + kStripHalo < W;
  const int y_end = min(y0 + strip_rows, (H + 1) & ~1) + kStripHalo, rows_end = min(y_end, H);
  const unsigned read_rows = unsigned(x) < unsigned(W) ? rows_end : 0;
  const unsigned inside_rows = unsigned(x + 1) < unsigned(W) ? H : 0;

  // The planes run backwards: the backward starts with the first view and finds it in the cache.
  const unsigned plane = gridDim.z - 1 - blockIdx.z, view = plane / NUM_CHANNELS, channel = plane - view * NUM_CHANNELS;
  const uint8_t* target = evictFirst(img2.per_view[view]);

  LossRows rows = {};
  unsigned px2 = (plane * pixel2Rows(H) + (y0 >> 1)) * W + x, pixel = (channel * H + y0) * W + x;
  const RowPair halo = loadRows(img1, target, read_rows, y0 - kStripHalo, px2 - W, pixel - 2 * W, W);
  RowPair ahead = loadRows(img1, target, read_rows, y0, px2, pixel, W);
  sumRow(rows.sums, rowTaps(__low2float(halo.image), halo.target[0]));
  sumRow(rows.sums, rowTaps(__high2float(halo.image), halo.target[1]));
  for (int y = y0; y < y_end; y += 2, px2 += W, pixel += 2 * W) {
    // The next rows are on their way while these are filtered.
    const RowPair pair = ahead;
    ahead = loadRows(img1, target, read_rows, y + 2, px2 + W, pixel + 2 * W, W);
    const float image_rows[2] = {__low2float(pair.image),
                                 unsigned(y + 1) < read_rows ? __high2float(pair.image) : 0.0f};
    float grad[2];
#pragma unroll
    for (int o = 0; o < 2; ++o) {
      const bool inside = unsigned(y + o - 1) < inside_rows;
      const RowSums sums = sumRow(rows.sums, rowTaps(image_rows[o], pair.target[o]));
      grad[o] = filteredGradient(rows, weights, sums, o, inside);
    }
    if (writes && y > y0)
      dL_dpx2[px2 - W + kStripHalo] = __floats2half2_rn(grad[0], grad[1]);
  }
}

}

void recordLoss(launch_graph::List& list, const LossInputs& loss, const void* pixels, void* gradient) {
  const auto& [targets, views, height, width, weights] = loss;
  const int strips_x = blocksFor(width, kStripColumns), planes = views * NUM_CHANNELS;
  const LossStrips strips = lossStrips(strips_x, planes, height, multiprocessorCount());
  const dim3 grid(blocksFor(strips.count, kStripWarps), 1, planes);
  Targets img2{};
  std::copy_n(targets, views, img2.per_view);
  list.add(&fusedssimCUDA, grid, dim3(kLossThreads, 1, 1), 0u, height, width, int(strips.rows),
           static_cast<const __half2*>(pixels), img2, static_cast<__half2*>(gradient), weights, divisor(strips_x));
}

void loadLossKernel() { loadKernels("loss kernel load", fusedssimCUDA); }
