#pragma once
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>
#include "training/camera_batches.h"
#include "training/execution.h"

namespace instantgs {

struct TrainingState {
  explicit TrainingState(const TrainingInputs& inputs);
  TrainingState(const TrainingState&) = delete;
  TrainingState& operator=(const TrainingState&) = delete;

  void train_step(size_t iteration);
  void densify_and_prune(size_t iteration);
  void finalize_training();

  RasterBuffers buffers;
  std::shared_ptr<TrainingStorage> storage_owner;
  TrainingStorage& storage;
  const CompiledSchedule schedule;
  const EmaSchedule tail;
  std::shared_ptr<ActiveShDegree> sh_degree;
  double structure_tensor_time_sec;
  std::vector<std::optional<TrainingCameraBatch>> camera_batches;
  const ForwardSettings forward_settings;
  Execution execution;

  void prepareCameraBatches(const TrainingInputs& inputs, const std::vector<CameraDraw>& draws,
      const std::vector<DeviceImage>& targets, const StructureTensorCache& cache);
  void releaseCameraBatches(int64_t iteration);
  void startEmaSegment(int64_t iteration);
};

std::shared_ptr<TrainingState> prepareTrainingState(TrainingInputs inputs);

}

void trainingForward(instantgs::TrainingState& state, TrainingCall& call);
void recordLoss(instantgs::TrainingState& state, TrainingCall& call);
void backwardAndApplyAdam(instantgs::TrainingState& state, TrainingCall& call);
void startEma(instantgs::TrainingState& state);
void rebaseEma(instantgs::TrainingState& state);
void finishEma(instantgs::TrainingState& state);
void launchStatistics(instantgs::TrainingState& state, TrainingCall& call);
void completeTrainingStep(instantgs::TrainingState& state, const TrainingCall& call);
void runTrainingCalls(instantgs::TrainingState& state, int64_t first, int64_t last);
// Of the calls until now, the first that did not fit, or -1. The overflow is cleared.
int64_t detectTrainingOverflow(instantgs::TrainingState& state);
void CheckPairOverflowCUDA(instantgs::TrainingState& state);
