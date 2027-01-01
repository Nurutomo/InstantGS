#include "training/storage/storage.h"

namespace instantgs {

void ZeroTensorsCUDA(VkCommandBuffer cmd, const TrainingStorage& storage, const std::vector<StorageTensor>& slots)
{
	const auto& tensors = storage.tensors->copies[storage.tensors->live];
	for (const auto slot : slots)
		if (tensors[slot])
			vkCmdFillBuffer(cmd, tensors[slot]->buffer, 0, tensorBytes(slot, tensorRows(storage, slot)), 0);
}

// Without a wait: on the device this follows the gather.
void ZeroTensorsCUDA(const TrainingStorage& storage, const std::vector<StorageTensor>& slots)
{
	auto& stream = currentStream();
	stream.submit(stream.commands, [&](VkCommandBuffer cmd) { ZeroTensorsCUDA(cmd, storage, slots); });
}

void compactProbeTensors(TrainingStorage& storage)
{
	auto& tensors = *storage.tensors;
	auto& probes = tensors.copies[tensors.live], &probes_out = tensors.copies[1 - tensors.live];
	for (const auto slot : {kProbeCount, kProbeLossgrad})
		probes_out[slot] = sharedBuffer(currentGpu(), tensorBytes(slot, storage.capacity));
	++tensors.version;
	bindDensityEvents(storage);
	currentStream().once([&](VkCommandBuffer cmd) {
		vkCmdFillBuffer(cmd, probes_out[kProbeCount]->buffer, 0, VK_WHOLE_SIZE, 0);
		Stream::barrier(cmd);
		storage.event_programs.run(cmd, "compact_probe_tensors",
			igs::blocksFor((uint32_t)storage.gaussian_count, kDensityThreads));
	});
	for (const auto slot : {kProbeCount, kProbeLossgrad})
		probes[slot] = probes_out[slot];
	++tensors.version;
	storage.probe_slots_used = storage.gaussian_count;
}

}
