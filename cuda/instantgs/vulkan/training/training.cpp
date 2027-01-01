#include "training/training.h"
#include <chrono>
#include "training/prewarm.h"

namespace instantgs {

RasterBuffers::RasterBuffers(const TrainingStorage& storage) : ForwardScratch(storage.tensors) {}

void RasterBuffers::reserve(const std::vector<CameraDraw>& draws, const TrainingStorage& storage)
{
  const int64_t first_gaussians = firstGaussians(storage.gaussian_count, storage.capacity);
  Extent needed;
  for (const auto& draw : draws) {
    const auto& [views, height, width] = draw.shape;
    const Frame frame = frameOf(width, height, static_cast<uint32_t>(views));
    needed.cover(frame);
    rooms = leastRooms(views * static_cast<double>(storage.gaussian_count), frame.tiles,
        views * static_cast<double>(first_gaussians));
  }
  reserveFrames(needed);
  reserveGaussians(storage.capacity);
  reserveRooms();
}

std::shared_ptr<TrainingState> prepareTrainingState(TrainingInputs inputs)
{
  auto& storage = *inputs.storage;
  const auto draws = trainingDraws(inputs);
  auto training_state = std::make_shared<TrainingState>(inputs);
  auto& buffers = training_state->buffers;
  const auto structure_camera_groups = groupStructureCameras(draws, inputs);
  buffers.stream.synchronize();
  storage.event_memory = {&buffers.buffers["pairs"], [](Buffer*) {}};
  releaseParameterScratch(storage);
  // Before the buffers of the training, which take over the memory of the scratch.
  const auto targets = uploadTargets(inputs.cameras);
  Programs programs(currentGpu(), sizeof(igs::StructureArgs), igs::kStructureSteps);
  loadStructureKernels(programs);
  programs.create();
  const auto start = std::chrono::steady_clock::now();
  const auto cache = computeStructureTensors(structure_camera_groups, targets, programs);
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  training_state->structure_tensor_time_sec = elapsed.count();
  reserveParameterScratch(storage);
  buffers.reserve(draws, storage);
  prewarmTrainingKernels(buffers.programs, drawKinds(draws, inputs.schedule.settings), storage.probes,
      inputs.schedule.ema_start_iteration >= 0);
  bindDensityEvents(storage);
  buffers.bindBuffers();
  buffers.clearPairOverflow();
  training_state->prepareCameraBatches(inputs, draws, targets, cache);
  buffers.stream.finish_recorded = [training = std::weak_ptr(training_state)] {
    if (const auto state = training.lock(); state && !state->execution.flying.empty())
      CheckPairOverflowCUDA(*state);
  };
  return training_state;
}

void TrainingState::densify_and_prune(size_t iteration)
{
  const auto& event = camera_batches.at(iteration).value().density_event.value();
  CheckPairOverflowCUDA(*this);
  releaseCameraBatches(event.iteration);
  densifyAndPruneGaussians(storage, schedule.density, event);
  buffers.reserveGaussians(storage.capacity);
  if (buffers.bound_version != storage.tensors->version)
    buffers.bindBuffers();
}

void TrainingState::finalize_training()
{
  CheckPairOverflowCUDA(*this);
  if (tail.segment_steps)
    finishEma(*this);
  buffers.stream.synchronize();
}

}
