#include "training/storage/storage.h"
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <vector>

namespace STORAGE
{
void ZeroTensorsCUDA(const std::vector<at::Tensor>& tensors)
{
	for (const auto& tensor : tensors)
		C10_CUDA_CHECK(cudaMemsetAsync(tensor.data_ptr(), 0, tensor.nbytes(), c10::cuda::getCurrentCUDAStream()));
}

void ZeroTensorsCUDA(const instantgs::TrainingStorage& storage, const std::vector<StorageTensor>& slots)
{
	const auto stream = c10::cuda::getCurrentCUDAStream();
	for (const auto slot : slots)
		if (const auto& tensor = storage.tensors[slot]; tensor.defined())
			C10_CUDA_CHECK(cudaMemsetAsync(tensor.data_ptr(), 0, tensorBytes(slot, tensorRows(storage, slot)), stream));
}

namespace
{
// The wider spares of the table would keep the wider memory.
StorageTensor scratchOf(StorageTensor slot)
{
	static_assert(kStorageTensors[kPosOpacity].spare == kRotation && kStorageTensors[kScale].spare == kDensityStats);
	return slot == kRotation ? kPosOpacity : slot == kDensityStats ? kScale : slot;
}

bool gathered(const EventBlock& event, const StorageTensor slot)
{
	if (slot < kDensityStats)
		return true;
	if (slot == kProbeSlot)
		return event.structure_stats;
	// A structure event clears the rest.
	return !event.structure && (slot >= kMoments || (slot == kDensityStats && event.density_stats)
		|| (slot == kFreqStats && event.structure_stats));
}
}

GaussianTensors gaussianTensors(const StorageTensors& tensors)
{
	return {
		.pos_opacity = dataOrNull<float4>(tensors[kPosOpacity]), .rotation = dataOrNull<float4>(tensors[kRotation]),
		.dc = dataOrNull<vec3>(tensors[kDc]), .scaling = dataOrNull<vec3>(tensors[kScale]),
		.sh_rest = dataOrNull<ShRestValue>(tensors[kRest]),
		.densification_stats = dataOrNull<unsigned int>(tensors[kDensityStats]),
		.freq_stats = dataOrNull<uint3>(tensors[kFreqStats]), .probe_slot = dataOrNull<int>(tensors[kProbeSlot]),
		.moments = dataOrNull<AdamMomentBits>(tensors[kMoments]),
		.moment_exponents = dataOrNull<AdamExponent>(tensors[kMomentExponents]),
		.sh_moments = dataOrNull<AdamMomentBits>(tensors[kShMoments]),
		.sh_exponents = dataOrNull<AdamExponent>(tensors[kShMomentExponents]),
		.probe_count = dataOrNull<ProbeCount>(tensors[kProbeCount]),
		.probe_lossgrad = dataOrNull<float>(tensors[kProbeLossgrad])};
}

StorageTensors prepareGather(const instantgs::TrainingStorage& storage, const EventBlock& event)
{
	StorageTensors gather, scratch;
	for (int i = 0; i < kStorageTensorCount; ++i)
	{
		const auto slot = static_cast<StorageTensor>(i);
		const auto& source = storage.tensors[slot];
		if (!source.defined() || !gathered(event, slot))
			continue;
		auto& taken = scratch[scratchOf(slot)];
		gather[slot] = taken.defined() ? taken.view(source.scalar_type()).view(source.sizes())
			: at::empty(source.sizes(), source.options());
		taken = source;
	}
	return gather;
}

void gatherGaussians(const EventBlock& event, const StorageTensors& gather, const uint64_t* indices)
{
	const auto destination = gaussianTensors(gather);
	const GatherIndices order{indices, event.counts + kEvSurvivors, event.append_source, event.P, event.probe_used,
		(unsigned int)event.most_gaussians, (unsigned int)event.iteration, event.sh_coefficients};
	const auto stream = c10::cuda::getCurrentCUDAStream();
	gatherGaussians(event, destination, order, event.structure, stream);
	gatherGaussianAdamStates(event, destination, order, event.structure, event.long_axis, stream);
}

void bindGathered(instantgs::TrainingStorage& storage, StorageTensors gather)
{
	for (int slot = 0; slot < kStorageTensorCount; ++slot)
		if (gather[slot].defined())
			storage.tensors[slot] = std::move(gather[slot]);
}

void compactProbeTensors(instantgs::TrainingStorage& storage)
{
	StorageTensors packed;
	for (const auto slot : {kProbeCount, kProbeLossgrad})
		packed[slot] = at::empty_like(storage.tensors[slot]);
	ZeroTensorsCUDA({packed[kProbeCount]});
	compactProbeTensors(gaussianTensors(storage.tensors), gaussianTensors(packed),
		static_cast<unsigned int>(storage.gaussian_count), c10::cuda::getCurrentCUDAStream());
	bindGathered(storage, std::move(packed));
	storage.probe_slots_used = storage.gaussian_count;
}

}
