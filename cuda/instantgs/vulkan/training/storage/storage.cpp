#include "training/storage/storage.h"
#include <algorithm>
#include <numeric>
#include <utility>
#include "common/transfers.h"
#include "training/densification/densification.h"
#include "training/storage/bbox_faces.h"
#include "training/storage/growth.h"

namespace instantgs {

void rebindGaussians(TrainingStorage& storage)
{
  auto& tensors = *storage.tensors;
  auto& model = *storage.parameters.tensors;
  std::copy_n(tensors.copies[tensors.live].begin(), kParameterCount, model.copies[0].begin());
  tensors.P = model.P = static_cast<uint32_t>(storage.gaussian_count);
  ++model.version;
}

void growStorage(TrainingStorage& storage, int64_t need)
{
  const auto capacity = storageCapacity(storage.capacity, need,
      currentGpu().max_storage_range / kStorageTensors[kProbeCount].bytes & ~127ull);
  releaseParameterScratch(storage);
  auto& tensors = storage.tensors->copies[0];
  const auto order = growthOrder([&](StorageTensor slot) {
    return tensors[slot] ? static_cast<int64_t>(tensors[slot]->size) : -1;
  });
  for (const auto slot : order) {
    auto& tensor = tensors[slot];
    const auto fresh = sharedBuffer(currentGpu(), tensorBytes(slot, capacity));
    const VkBufferCopy kept =
        {0, 0, std::min<VkDeviceSize>(tensorBytes(slot, tensorRows(storage, slot)), tensor->size)};
    currentStream().once([&](VkCommandBuffer cmd) {
      if (kept.size)
        vkCmdCopyBuffer(cmd, tensor->buffer, fresh->buffer, 1, &kept);
      if (kept.size < fresh->size)
        vkCmdFillBuffer(cmd, fresh->buffer, kept.size, VK_WHOLE_SIZE, 0);
    });
    tensor = fresh;
    if (slot < kParameterCount)
      rebindGaussians(storage);
  }
  storage.capacity = capacity;
  if (storage.event_memory)
    reserveParameterScratch(storage);
}

void releaseParameterScratch(TrainingStorage& storage)
{
  auto& tensors = *storage.tensors;
  tensors.copies[0] = std::exchange(tensors.copies[tensors.live], {});
  tensors.copies[1] = {};
  tensors.live = 0;
  ++tensors.version;
}

// Held between the events too: a copy made at each would have to be bound there, while the GPU rests.
void reserveParameterScratch(TrainingStorage& storage)
{
  auto& [kept, scratch] = storage.tensors->copies;
  for (int i = 0; i < kStorageTensorCount; ++i) {
    const auto slot = static_cast<StorageTensor>(i), spare = kStorageTensors[slot].spare;
    if (slot == kProbeCount || slot == kProbeLossgrad)
      scratch[slot] = kept[slot];
    // The first event takes no spares: the training would keep the wider ones.
    else if (storage.event_memory && spare != slot && kept[spare])
      scratch[slot] = kept[spare];
    else if (kept[slot])
      scratch[slot] = sharedBuffer(currentGpu(), tensorBytes(slot, storage.capacity));
  }
  // The first event reads no probes: beside its scratch they would raise the peak of the memory.
  if (storage.event_memory && kept[kProbeSlot] && !kept[kProbeCount])
    for (const auto slot : {kProbeCount, kProbeLossgrad}) {
      kept[slot] = scratch[slot] = sharedBuffer(currentGpu(), tensorBytes(slot, storage.capacity));
      currentStream().once([&](VkCommandBuffer cmd) { vkCmdFillBuffer(cmd, kept[slot]->buffer, 0, VK_WHOLE_SIZE, 0); });
    }
}

void writeRows(TrainingStorage& storage, const GaussianRows& rows)
{
  currentStream().once([&](VkCommandBuffer cmd) {
    for (const auto& [slot, values] : rows)
      vkCmdUpdateBuffer(cmd, storage.tensors->copies[0][slot]->buffer,
          kStorageTensors[slot].bytes * storage.gaussian_count, 4 * values.size(), values.data());
  });
}

void addInitialGaussians(TrainingStorage& storage, int degree, bool sample_bbox_faces)
{
  const auto& tensors = storage.tensors->copies[0];
  const auto positions = download<float>(*tensors[kPosOpacity], 4 * storage.gaussian_count);
  storage.scene = sceneSphere(positions.data(), storage.gaussian_count);
  if (sample_bbox_faces)
    appendBoxGaussians(storage, positions.data());
  if (storage.probes) {
    std::vector<uint32_t> slots(storage.gaussian_count);
    std::iota(slots.begin(), slots.end(), 0u);
    upload(*tensors[kProbeSlot], slots.data(), 4 * slots.size());
  }
  GatherInitialGaussiansCUDA(storage, shRestCoefficients(degree));
}

std::shared_ptr<TrainingStorage> createTrainingStorage(const GaussianParameters& model, std::vector<AdamValues> adam,
    RetainedStatistics statistics, bool probes, int64_t initial_capacity)
{
  auto owner = std::make_shared<TrainingStorage>();
  auto& storage = *owner;
  storage.gaussian_count = storage.capacity = storage.probe_slots_used = model.size();
  storage.probes = probes;
  storage.adam = std::move(adam);
  storage.parameters = model;
  auto& tensors = storage.tensors->copies[0];
  std::copy_n(model.tensors->copies[0].begin(), kParameterCount, tensors.begin());
  const auto add = [&](std::initializer_list<StorageTensor> slots) {
    for (const auto slot : slots)
      tensors[slot] = std::make_shared<const Buffer>();
  };
  if (statistics.densification)
    add({kDensityStats});
  if (statistics.structure)
    add({kFreqStats});
  if (storage.probes)
    add({kProbeSlot});
  add(kMomentTensors);
  growStorage(storage, initial_capacity);
  return owner;
}

}
