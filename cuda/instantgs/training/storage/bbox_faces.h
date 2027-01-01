#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <vector>
#include "training/storage/storage.h"

namespace instantgs {

inline float logit(float p) { return std::log(p / (1.0f - p)); }

using GaussianRows = std::map<STORAGE::StorageTensor, std::vector<float>>;

void writeRows(TrainingStorage& storage, const GaussianRows& rows);

// Without SH rest: behind the Gaussians of a new storage it is 0.
inline GaussianRows bboxFaces(const float* pos_opacity, size_t n)
{
  constexpr int kBoxGrid = 16, kBoxCells = kBoxGrid * kBoxGrid, kBoxGaussians = 6 * kBoxCells;
  float lo[3], hi[3];
  for (int c = 0; c < 3; ++c) {
    lo[c] = hi[c] = pos_opacity[c];
    for (size_t i = 1; i < n; ++i) {
      lo[c] = std::min(lo[c], pos_opacity[4 * i + c]);
      hi[c] = std::max(hi[c], pos_opacity[4 * i + c]);
    }
  }
  const float mean = ((hi[0] - lo[0]) + (hi[2] - lo[2]) + (hi[1] - lo[1])) * (1.0f / 3.0f);
  const float step = mean * (1.0f / static_cast<float>(kBoxGrid));
  const auto linspace = [&](int axis, int i) {
    const float pitch = (hi[axis] - lo[axis]) / static_cast<float>(kBoxGrid - 1);
    return i < kBoxGrid / 2 ? std::fma(pitch, static_cast<float>(i), lo[axis])
        : std::fma(-pitch, static_cast<float>(kBoxGrid - 1 - i), hi[axis]);
  };
  GaussianRows rows = {{STORAGE::kDc, std::vector<float>(3 * kBoxGaussians)},
      {STORAGE::kScale, std::vector<float>(3 * kBoxGaussians, std::log(step))}};
  auto& positions = rows[STORAGE::kPosOpacity], &rotations = rows[STORAGE::kRotation];
  for (int t = 0; t < kBoxGaussians; ++t) {
    const int face = t / kBoxCells, cell = t % kBoxCells, axis = face >> 1;
    const int a = axis == 0 ? 1 : 0, b = axis == 2 ? 1 : 2;
    float p[3];
    p[axis] = (face & 1) ? hi[axis] : lo[axis];
    p[a] = linspace(a, cell / kBoxGrid);
    p[b] = linspace(b, cell % kBoxGrid);
    positions.insert(positions.end(), {p[0], p[1], p[2], logit(0.05f)});
    rotations.insert(rotations.end(), {1.0f, 0.0f, 0.0f, 0.0f});
  }
  return rows;
}

inline void appendBoxGaussians(TrainingStorage& storage, const float* pos_opacity)
{
  const auto rows = bboxFaces(pos_opacity, storage.gaussian_count);
  const auto grown_count = storage.gaussian_count + static_cast<int64_t>(rows.at(STORAGE::kRotation).size() / 4);
  if (grown_count > storage.capacity)
    growStorage(storage, grown_count);
  writeRows(storage, rows);
  storage.gaussian_count = storage.probe_slots_used = grown_count;
}

}
