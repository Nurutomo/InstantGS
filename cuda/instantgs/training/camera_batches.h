#pragma once
#include <array>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <tuple>
#include <utility>
#include <vector>
#include "training/densification/densification.h"
#include "training/densification/structure_tensor.h"

namespace instantgs {

struct CompiledSchedule {
  std::map<int64_t, DensityStep> density_iterations;
  int64_t downscaled_release_iteration, ema_start_iteration, window_steps;
  int64_t structure_stats_until_iter, densification_stats_until_iter;
  std::vector<IterationSettings> settings;
  DensitySettings density;
  LossWeights loss;
  FreqSettings freq;
  uint32_t freq_transmittance_gate;
  double ema_decay;
};

struct TrainingInputs {
  std::shared_ptr<TrainingStorage> storage;
  std::shared_ptr<ActiveShDegree> sh_degree;
  ForwardSettings forward_settings;
  CompiledSchedule schedule;
  uint64_t seed;
  std::vector<std::pair<int64_t, std::vector<size_t>>> batches;
  std::vector<Camera> cameras;
  StackedCameraTransforms stacked;
};

using FreqSeedHash = std::array<unsigned int, 2>;

struct FreqCameras {
  std::vector<DeviceImage> maps;
  std::vector<FreqSeedHash> seed_hashes;
};

struct TrainingCameraBatch {
  TrainingDrawArgs draw;
  std::vector<DeviceImage> targets;
  IterationSettings settings;
  AdamValues adam;
  std::unique_ptr<const FreqCameras> freq_cameras;
  std::optional<CompiledDensityEvent> density_event;
};

// Nothing wrote the bounds of these Gaussians: the first step, or one after an event or a step of more views.
inline bool clearsBlockBounds(const std::optional<TrainingCameraBatch>& previous, const TrainingCameraBatch& batch)
{
  return batch.draw.shape.views <= kBlockBoundsViews
      && (!previous || previous->density_event || previous->draw.shape.views > kBlockBoundsViews);
}

std::vector<CameraDraw> trainingDraws(const TrainingInputs& inputs);
// Views, densification statistics, frequency statistics.
std::set<std::tuple<int, bool, bool>> drawKinds(const std::vector<CameraDraw>& draws,
    const std::vector<IterationSettings>& settings);
StructureCameraGroups groupStructureCameras(const std::vector<CameraDraw>& draws, const TrainingInputs& inputs);

}
