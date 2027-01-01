#include "training/training.h"
#include <algorithm>
#include <limits>
#include <utility>
#include <c10/util/Exception.h>

namespace instantgs {

static void checkStatisticsWindows(const std::vector<CameraDraw>& draws, const CompiledSchedule& schedule)
{
  constexpr auto kFreqViewLimit = std::numeric_limits<decltype(FreqStats::accum_view_count)>::max();
  static_assert(kFreqViewLimit == std::numeric_limits<decltype(ProbeCount::seen)>::max());
  size_t gradient_views = 0, freq_views = 0;
  for (const auto& draw : draws) {
    const auto& settings = schedule.settings[draw.iteration];
    if (settings.collect_densification_stats)
      gradient_views += draw.cameras.size();
    if (settings.collect_frequency_stats)
      freq_views += draw.cameras.size();
    TORCH_CHECK_VALUE(gradient_views <= kDensificationViewLimit && freq_views <= kFreqViewLimit,
                      "views between densifications must be at most ", kFreqViewLimit, ", got ",
                      std::max(gradient_views, freq_views));

    const auto found = schedule.density_iterations.find(draw.iteration);
    if (found == schedule.density_iterations.end())
      continue;
    const auto& step = found->second;
    if (step.structure_densify || step.long_axis_split)
      gradient_views = 0;
    if (step.structure_densify)
      freq_views = 0;
  }
}

std::vector<CameraDraw> trainingDraws(const TrainingInputs& inputs)
{
  std::vector<CameraDraw> draws;
  draws.reserve(inputs.batches.size());
  for (const auto& [iteration, cameras] : inputs.batches) {
    const auto views = static_cast<int>(cameras.size());
    const auto& camera = inputs.cameras.at(cameras.at(0));
    const DrawShape shape{views, camera.image_height, camera.image_width};
    TORCH_CHECK_VALUE(drawPixels(views, camera.image_width, camera.image_height) <= INT32_MAX / NUM_CHANNELS * 2,
                      "pixels of a camera batch must be at most ", INT32_MAX / NUM_CHANNELS * 2, ", got ", views,
                      "x", camera.image_width, "x", camera.image_height);
    draws.push_back({iteration, shape, cameras});
  }
  checkStatisticsWindows(draws, inputs.schedule);
  return draws;
}

std::set<std::tuple<int, bool, bool>> drawKinds(const std::vector<CameraDraw>& draws,
    const std::vector<IterationSettings>& settings)
{
  std::set<std::tuple<int, bool, bool>> kinds;
  for (const auto& draw : draws) {
    const auto& step = settings[draw.iteration];
    kinds.insert({draw.shape.views, step.collect_densification_stats, step.collect_frequency_stats});
  }
  return kinds;
}

StructureCameraGroups groupStructureCameras(const std::vector<CameraDraw>& draws, const TrainingInputs& inputs)
{
  std::set<size_t> selected;
  for (const auto& draw : draws)
    if (inputs.schedule.settings[draw.iteration].collect_frequency_stats)
      selected.insert(draw.cameras.begin(), draw.cameras.end());
  StructureCameraGroups groups;
  for (const size_t camera : selected)
    groups[{inputs.cameras[camera].image_height, inputs.cameras[camera].image_width}].push_back(camera);
  return groups;
}

TrainingState::TrainingState(const TrainingInputs& inputs)
    : buffers(*inputs.storage), storage_owner(inputs.storage), storage(*storage_owner),
      schedule(inputs.schedule), tail(schedule.ema_decay, schedule.window_steps), sh_degree(inputs.sh_degree),
      forward_settings(inputs.forward_settings) {}

static FreqSeedHash freqSeedHash(uint64_t seed)
{
  const auto low = static_cast<unsigned int>(seed);
  const auto high = static_cast<unsigned int>(seed >> 32);
  return {pcgHash(low), pcgHash(low ^ 0x9e3779b9u ^ pcgHash(high))};
}

static std::optional<CompiledDensityEvent> densityEvent(const CompiledSchedule& schedule, int64_t iteration,
    int sh_degree)
{
  const auto step = schedule.density_iterations.find(iteration);
  if (step == schedule.density_iterations.end())
    return {};
  return CompiledDensityEvent{
      .iteration = iteration, .plan = step->second, .retained_statistics = {
          .structure = iteration < schedule.structure_stats_until_iter,
          .densification = iteration < schedule.densification_stats_until_iter},
      .sh_rest_coefficients = shRestCoefficients(sh_degree)};
}

void TrainingState::prepareCameraBatches(const TrainingInputs& inputs, const std::vector<CameraDraw>& draws,
    const std::vector<DeviceImage>& targets, const StructureTensorCache& cache)
{
  camera_batches.resize(schedule.settings.size());
  for (const auto& draw : draws) {
    const int views = draw.shape.views;
    const auto iteration = draw.iteration;
    const auto& settings = schedule.settings.at(iteration);
    TrainingDrawArgs arguments{.shape = draw.shape};
    if (views > 1)
      std::tie(arguments.viewmatrix, arguments.campos) = inputs.stacked;
    std::vector<DeviceImage> batch_targets;
    auto freq_cameras = settings.collect_frequency_stats ? std::make_unique<FreqCameras>() : nullptr;
    for (int view = 0; view < views; ++view) {
      const auto& viewpoint_cam = inputs.cameras.at(draw.cameras[view]);
      if (views == 1) {
        arguments.viewmatrix = viewpoint_cam.world_view_transform;
        arguments.campos = viewpoint_cam.camera_center;
      } else {
        arguments.image_indices.index[view] = static_cast<int>(viewpoint_cam.uid);
      }
      arguments.tan_fovx.push_back(viewpoint_cam.tanfovx);
      arguments.tan_fovy.push_back(viewpoint_cam.tanfovy);
      batch_targets.push_back(targets[draw.cameras[view]]);
      if (freq_cameras) {
        const uint64_t draw_index = static_cast<uint64_t>(iteration) * kMaxBatchViews + view;
        freq_cameras->seed_hashes.push_back(freqSeedHash(inputs.seed ^ draw_index));
        freq_cameras->maps.push_back(cache.at(draw.cameras[view]));
      }
    }
    auto& batch = camera_batches[iteration] = TrainingCameraBatch{
        .draw = std::move(arguments), .targets = std::move(batch_targets), .settings = settings,
        .adam = storage.adam[iteration], .freq_cameras = std::move(freq_cameras),
        .density_event = densityEvent(schedule, iteration, std::max(settings.sh_degree, sh_degree->value))};
    batch->adam.entropy_weight = settings.entropy_weight;
    batch->adam.scale_reg_coefficient = settings.scale_reg;
    if (const int64_t ema_step = iteration - schedule.ema_start_iteration; tail.segment_steps && ema_step >= 0)
      batch->adam.ema_weight = tail.update_weights[ema_step % tail.segment_steps];
  }
}

void TrainingState::releaseCameraBatches(int64_t iteration)
{
  if (iteration == schedule.downscaled_release_iteration)
    for (int64_t step = 0; step < iteration; ++step)
      if (auto& batch = camera_batches[step])
        batch->targets.clear();
  if (iteration == schedule.structure_stats_until_iter)
    for (int64_t step = 0; step <= iteration; ++step)
      if (auto& batch = camera_batches[step])
        batch->freq_cameras.reset();
}

}
