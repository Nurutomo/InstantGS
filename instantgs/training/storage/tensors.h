#pragma once
#include <cstdint>
#include <initializer_list>
#include "common/formats.h"

namespace STORAGE
{
enum StorageTensor {
  kPosOpacity, kDc, kRest, kScale, kRotation,
  kDensityStats, kFreqStats, kProbeCount, kProbeLossgrad, kProbeSlot,
  kMoments, kMomentExponents, kShMoments, kShMomentExponents, kStorageTensorCount
};
constexpr int kParameterCount = kRotation + 1;
inline constexpr std::initializer_list<StorageTensor> kMomentTensors =
    {kMoments, kMomentExponents, kShMoments, kShMomentExponents};

struct TensorRow {
  const char* name;
  int bytes;
  StorageTensor spare;  // A gather can put this tensor where that one lay. Itself: it takes no other's place.
};
inline constexpr TensorRow kStorageTensors[kStorageTensorCount] = {
    {"pos_opacity", 16, kRotation}, {"dc", 12, kMoments}, {"sh_rest", kShRestRows, kShMoments},
    {"scaling", 12, kDensityStats}, {"rotation", 16, kRotation},
    {"densification_stats", 4 * kDensificationStatsWords, kDensityStats},
    {"freq_stats", 4 * kFreqStatsWords, kFreqStats}, {"probe_count", 4 * kProbeCells, kProbeCount},
    {"probe_lossgrad", 4 * kProbeCells, kProbeLossgrad}, {"probe_slot", 4, kProbeSlot},
    {"moments", 4 * kMomentWords, kMoments},
    {"moment_exponents", 4 * kMomentExponentWords / kExponentBlockGaussians, kMomentExponents},
    {"sh_moments", 4 * (kShRestCoefficients + 1), kShMoments},
    {"sh_exponents", 4 * (kShRestCoefficients + 1) / kExponentBlockGaussians, kShMomentExponents}};

constexpr bool sparesHoldTheirTensors()
{
  for (const TensorRow& row : kStorageTensors)
    if (row.bytes > kStorageTensors[row.spare].bytes)
      return false;
  return true;
}
static_assert(sparesHoldTheirTensors());

constexpr int64_t tensorBytes(StorageTensor slot, int64_t gaussian_count)
{
  return kStorageTensors[slot].bytes * wholeExponentBlocks(gaussian_count);
}

template <class TrainingStorage>
int64_t tensorRows(const TrainingStorage& storage, StorageTensor slot)
{
  return slot == kProbeCount || slot == kProbeLossgrad ? storage.probe_slots_used : storage.gaussian_count;
}
}
