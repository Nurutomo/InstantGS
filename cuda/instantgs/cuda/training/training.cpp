#include "training/training.h"
#include <ATen/ops/empty.h>
#include <algorithm>
#include <chrono>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include "common/capacity.h"
#include "common/cuda.h"
#include "tensors.h"
#include "rasterizer/rasterizer.h"
#include "training/loss.h"
#include "training/densification/densification_kernels.h"
#include "training/densification/statistics_kernels.h"

namespace instantgs {

RasterBuffers::RasterBuffers(const TrainingStorage& storage) : ForwardScratch(storage.parameters)
{
  const auto options = storage.parameters.pos_opacity.options();
  projected_grads = at::empty({0}, options.dtype(at::kFloat));
  color = at::empty({0}, options.dtype(at::kHalf));
  gradient = at::empty({0}, options.dtype(at::kHalf));
  entropy_reciprocals = at::empty({kMaxBatchViews}, options.dtype(at::kFloat));
  overflow_flag = at::empty({1}, options.dtype(at::kInt));
  pair_replay.overflow_flag = reinterpret_cast<unsigned int*>(overflow_flag.data_ptr<int>());
  pair_replay.clearPairOverflow(c10::cuda::getCurrentCUDAStream());
}

void RasterBuffers::reserve(const std::vector<CameraDraw>& draws, const TrainingStorage& storage)
{
  const int64_t first_gaussians = firstGaussians(storage.gaussian_count, storage.capacity);
  auto& pairs = pair_replay.pairs;
  for (const auto& draw : draws) {
    const auto& [views, height, width] = draw.shape;
    pairs.planCapacity(static_cast<int>(views * first_gaussians), frameOf(width, height, views).tiles);
    pairs.planSplats(static_cast<int>(views * storage.gaussian_count));
  }
  using namespace CudaRasterizer;
  int64_t pixels = 0;
  size_t image_bytes = 0, binning_bytes = 0, sample_bytes = 0;
  for (const auto& draw : draws) {
    const auto& [views, height, width] = draw.shape;
    const int num_tiles = frameOf(width, height, views).tiles;
    pixels = std::max(pixels, drawPixels(views, width, height));
    image_bytes = std::max(image_bytes, required<ImageState>(drawPixels(views, width, height), num_tiles));
    binning_bytes = std::max(binning_bytes, required<BinningState>(pairs.cap_run, num_tiles));
    sample_bytes = std::max(sample_bytes, requiredSampleStateBytes(true, pairs.cap_run, num_tiles));
  }
  const uint32_t splats = pairs.splat_cap_run;
  const auto geometry_bytes = required<GeometryState>(splats, splats);
  const auto projected_grads_size =
      gradWords(splats, opacityStride(true, storage.tensors[STORAGE::kFreqStats].defined()));
  ReserveStateBufferCUDA(geom, static_cast<int64_t>(geometry_bytes));
  ReserveStateBufferCUDA(projected_grads, static_cast<int64_t>(projected_grads_size), true);
  ReserveStateBufferCUDA(img, static_cast<int64_t>(image_bytes));
  ReserveStateBufferCUDA(binning, static_cast<int64_t>(binning_bytes));
  ReserveStateBufferCUDA(sample, static_cast<int64_t>(sample_bytes));
  for (auto* image : {&color, &gradient})
    ReserveStateBufferCUDA(*image, NUM_CHANNELS * pixels);
  ReserveStateBufferCUDA(block_bounds, exponentBlocks(storage.capacity) * sizeof(CudaRasterizer::BlockBounds));
}

void RasterBuffers::release()
{
  for (auto* buffer : {&geom, &binning, &img, &sample, &color, &gradient})
    buffer->set_(buffer->new_empty({0}));
}

void prewarmTrainingKernels(const std::set<std::tuple<int, bool, bool>>& draws, bool probes, bool ema)
{
  constexpr int64_t kLoadScratchBytes = 1 << 16;
  const auto scratch_bytes = at::empty({kLoadScratchBytes}, at::TensorOptions().dtype(at::kByte).device(kTensorDevice));
  const LoadScratch scratch{static_cast<char*>(scratch_bytes.data_ptr()), static_cast<size_t>(kLoadScratchBytes),
                            c10::cuda::getCurrentCUDAStream()};
  loadLossKernel();
  for (const auto& [views, densification_stats, frequency_stats] : draws) {
    CudaRasterizer::prewarmForward(views);
    CudaRasterizer::prewarmBackward(views, densification_stats, frequency_stats);
    if (frequency_stats)
      STATISTICS::loadFreqStatsKernels(probes);
  }
  if (ema)
    ADAM::loadEmaKernels();
  loadDensityEventKernels(scratch);
}

static std::weak_ptr<TrainingState> current_training;

void finishSteps()
{
  if (const auto state = current_training.lock())
    CheckPairOverflowCUDA(*state);
}

std::shared_ptr<TrainingState> prepareTrainingState(TrainingInputs inputs)
{
  auto& storage = *inputs.storage;
  const auto draws = trainingDraws(inputs);
  auto training_state = std::make_shared<TrainingState>(inputs);
  auto& buffers = training_state->buffers;
  storage.event_memory = buffers.projected_grads;
  const auto structure_camera_groups = groupStructureCameras(draws, inputs);
  const auto targets = uploadTargets(inputs.cameras);
  const auto start = std::chrono::steady_clock::now();
  const auto cache = computeStructureTensors(structure_camera_groups, targets);
  C10_CUDA_CHECK(cudaDeviceSynchronize());
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  training_state->structure_tensor_time_sec = elapsed.count();
  buffers.reserve(draws, storage);
  prewarmTrainingKernels(drawKinds(draws, inputs.schedule.settings), storage.probes,
      inputs.schedule.ema_start_iteration >= 0);
  training_state->prepareCameraBatches(inputs, draws, targets, cache);
  current_training = training_state;
  return training_state;
}

void TrainingState::densify_and_prune(size_t iteration)
{
  const auto& event = camera_batches.at(iteration).value().density_event.value();
  CheckPairOverflowCUDA(*this);
  releaseCameraBatches(event.iteration);
  buffers.release();
  densifyAndPruneGaussians(storage, schedule.density, event);
}

void TrainingState::finalize_training()
{
  CheckPairOverflowCUDA(*this);
  if (tail.segment_steps)
    finishEma(*this);
  C10_CUDA_CHECK(cudaDeviceSynchronize());
  execution.graph.clear();
}

}
