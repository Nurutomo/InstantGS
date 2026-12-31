#include "training/storage/storage.h"
#include "common/formats.h"
#include "training/densification/densification.h"
#include "training/storage/bbox_faces.h"
#include "training/storage/growth.h"
#include <ATen/ops/arange.h>
#include <ATen/ops/empty.h>
#include <ATen/core/grad_mode.h>
#include <algorithm>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

namespace instantgs {

using namespace STORAGE;

constexpr at::Tensor GaussianParameters::*kParameterFields[kParameterCount] = {
    &GaussianParameters::pos_opacity, &GaussianParameters::dc, &GaussianParameters::sh_rest,
    &GaussianParameters::scaling, &GaussianParameters::rotation};

void rebindGaussians(TrainingStorage& storage)
{
  for (int slot = 0; slot < kParameterCount; ++slot) {
    const auto& tensor = storage.tensors[slot];
    auto size = tensor.sizes().vec();
    size[0] = storage.gaussian_count;
    auto& parameter = storage.parameters.*kParameterFields[slot];
    parameter.set_(tensor.storage(), tensor.storage_offset(), size, tensor.strides());
  }
}

void growStorage(TrainingStorage& storage, int64_t need)
{
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const auto capacity = storageCapacity(storage.capacity, need);
  const auto order = growthOrder([&](StorageTensor slot) {
    const auto& tensor = storage.tensors[slot];
    return tensor.defined() ? static_cast<int64_t>(tensor.nbytes()) : -1;
  });
  for (const auto slot : order) {
    const auto source = storage.tensors[slot];
    auto shape = source.sizes().vec();
    shape[0] = capacity;
    const auto destination = at::empty(shape, source.options());
    const auto kept = std::min<size_t>(tensorBytes(slot, tensorRows(storage, slot)), source.nbytes());
    auto* const words = static_cast<char*>(destination.data_ptr());
    C10_CUDA_CHECK(cudaMemcpyAsync(words, source.data_ptr(), kept, cudaMemcpyDeviceToDevice, stream));
    C10_CUDA_CHECK(cudaMemsetAsync(words + kept, 0, destination.nbytes() - kept, stream));
    storage.tensors[slot] = destination;
    // At once, as the model would keep the old one alive; the model stays whole if a later copy fails.
    if (slot < kParameterCount)
      rebindGaussians(storage);
  }
  storage.capacity = capacity;
}

void writeRows(TrainingStorage& storage, const GaussianRows& rows)
{
  for (const auto& [slot, values] : rows)
    c10::cuda::memcpy_and_sync(static_cast<char*>(storage.tensors[slot].data_ptr())
        + kStorageTensors[slot].bytes * storage.gaussian_count, values.data(), 4 * values.size(),
        cudaMemcpyHostToDevice, c10::cuda::getCurrentCUDAStream());
}

void addInitialGaussians(TrainingStorage& storage, int degree, bool sample_bbox_faces)
{
  const auto positions = storage.tensors[kPosOpacity].slice(0, 0, storage.gaussian_count).cpu();
  storage.scene = sceneSphere(positions.data_ptr<float>(), storage.gaussian_count);
  if (sample_bbox_faces)
    appendBoxGaussians(storage, positions.data_ptr<float>());
  if (storage.probes)
    storage.tensors[kProbeSlot].slice(0, 0, storage.gaussian_count).copy_(at::arange(storage.gaussian_count, at::kInt));
  GatherInitialGaussiansCUDA(storage, shRestCoefficients(degree));
}

std::shared_ptr<TrainingStorage> createTrainingStorage(const GaussianParameters& model, std::vector<AdamValues> adam,
    RetainedStatistics statistics, bool probes, int64_t initial_capacity)
{
  at::NoGradGuard no_grad;
  auto owner = std::make_shared<TrainingStorage>();
  auto& storage = *owner;
  storage.gaussian_count = storage.capacity = storage.probe_slots_used = model.size();
  storage.probes = probes;
  storage.adam = std::move(adam);
  auto& tensors = storage.tensors;
  storage.parameters = model;
  for (int slot = 0; slot < kParameterCount; ++slot) {
    const auto& parameter = model.*kParameterFields[slot];
    tensors[slot] = slot != kRest ? parameter.detach()
        : parameter.as_strided({wholeExponentBlocks(storage.gaussian_count), kShRestRows}, parameter.strides(),
            parameter.storage_offset());  // Its last block reaches past the live Gaussians.
  }
  const auto add = [&](StorageTensor slot, at::ScalarType dtype) {
    tensors[slot] = at::empty({0, kStorageTensors[slot].bytes / static_cast<int64_t>(c10::elementSize(dtype))},
        model.pos_opacity.options().dtype(dtype));
  };
  if (statistics.densification)
    add(kDensityStats, at::kInt);
  if (statistics.structure)
    add(kFreqStats, at::kInt);
  if (storage.probes) {
    add(kProbeCount, at::kInt);
    add(kProbeLossgrad, at::kFloat);
    add(kProbeSlot, at::kInt);
    tensors[kProbeSlot].squeeze_(1);
  }
  add(kMoments, kAdamMomentDtype);
  add(kMomentExponents, kAdamExponentDtype);
  add(kShMoments, kAdamMomentDtype);
  add(kShMomentExponents, kAdamExponentDtype);
  growStorage(storage, initial_capacity);
  return owner;
}

}
