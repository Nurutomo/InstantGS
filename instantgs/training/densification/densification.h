#pragma once
#include <algorithm>
#include <cmath>
#include <ATen/core/Tensor.h>
#include "training/storage/storage.h"

namespace instantgs {

inline int mostOptimizerPruned(int gaussian_count, double prune_fraction)
{
  return std::max(std::min(static_cast<int>(gaussian_count * prune_fraction), gaussian_count - 1), 0);
}

// A step has structure_densify or long_axis_split, never both. structure_densify goes by eta: the projected length of a
// Gaussian axis times the dominant image frequency there.
struct DensityStep {
  bool structure_densify, long_axis_split, opacity_decay, opacity_prune;
};

struct DensitySettings {
  StructureSelection selection;
  double optimizer_prune_fraction;
  LongAxisSplit long_axis;
  float densify_prune_min_opacity;
  float opacity_reset_decay;
  float prune_min_opacity;
  float prune_max_scale;
};

struct CompiledDensityEvent {
  int64_t iteration;
  DensityStep plan;
  RetainedStatistics retained_statistics;
  int64_t sh_rest_coefficients;
};

template <class EventBlock>
void setEventValues(EventBlock& block, const TrainingStorage& storage, const CompiledDensityEvent& event,
    bool structure, bool long_axis, const DensitySettings& settings)
{
  const auto& retain = event.retained_statistics;
  block.structure = structure;
  block.long_axis = long_axis;
  block.probes = storage.probes && (retain.structure || structure);
  block.opacity_gate = event.plan.opacity_prune;
  block.structure_stats = retain.structure;
  block.density_stats = retain.densification;
  block.P = storage.gaussian_count;
  block.capacity = storage.capacity;
  block.probe_used = storage.probe_slots_used;
  block.iteration = event.iteration;
  block.moments_zeroed_step = storage.moments_zeroed_step;
  block.sh_coefficients = event.sh_rest_coefficients;
  block.max_remove = mostOptimizerPruned(block.P, settings.optimizer_prune_fraction);
  block.selection = settings.selection;
  block.split = settings.long_axis;
  block.prune_min_opacity = settings.prune_min_opacity;
  block.log2_beta2 = std::log2(storage.adam.back().beta2);
  block.survivor_min_opacity = long_axis ? settings.densify_prune_min_opacity : settings.prune_min_opacity;
  block.max_scale = settings.prune_max_scale;
}

void GatherInitialGaussiansCUDA(TrainingStorage& storage, int64_t sh_rest_coefficients);
// While the event does not fit nothing has moved: it runs again with more room.
void selectAndGather(TrainingStorage& storage, const CompiledDensityEvent& event, bool structure, bool long_axis,
    const DensitySettings& settings);
void releaseStructureStatistics(TrainingStorage& storage);
void decayOpacity(TrainingStorage& storage, const CompiledDensityEvent& event, const DensitySettings& settings);

inline void structureDensify(TrainingStorage& storage, const CompiledDensityEvent& event,
    const DensitySettings& settings)
{
  using namespace STORAGE;
  selectAndGather(storage, event, true, false, settings);
  std::vector<StorageTensor> cleared = kMomentTensors;
  cleared.push_back(kDensityStats);
  if (event.retained_statistics.structure)
    cleared.insert(cleared.end(), {kFreqStats, kProbeCount});
  ZeroTensorsCUDA(storage, cleared);
  storage.probe_slots_used = storage.gaussian_count;
  storage.moments_zeroed_step = event.iteration;
  if (!event.retained_statistics.structure)
    releaseStructureStatistics(storage);
}

inline void densifyAndPruneGaussians(TrainingStorage& storage, const DensitySettings& settings,
    const CompiledDensityEvent& event)
{
  const auto& plan = event.plan;
  if (plan.structure_densify)
    structureDensify(storage, event, settings);
  else if (plan.long_axis_split)
    selectAndGather(storage, event, false, true, settings);
  if (plan.opacity_decay)
    decayOpacity(storage, event, settings);
  if (plan.opacity_prune)
    selectAndGather(storage, event, false, false, settings);
}

}
