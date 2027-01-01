#include "training/densification/densification.h"
#include "common/cuda.h"
#include "training/radix_sort.h"
#include "tensors.h"
#include <algorithm>
#include <utility>
#include <cuda_runtime_api.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

struct EventScratch
{
	char* memory;
	size_t bytes, used = 0, kept = 0;

	template <typename T>
	T* take(const int64_t count)
	{
		char* const first = memory + used;
		reserve(used, count * sizeof(T));
		return reinterpret_cast<T*>(first);
	}

	template <typename T>
	T* keep(const int64_t count)
	{
		reserve(kept, count * sizeof(T));
		return reinterpret_cast<T*>(memory + bytes - bytes % radix_sort::kScratchAlignment - kept);
	}

private:
	void reserve(size_t& end, const size_t size)
	{
		end += radix_sort::alignUp(size, radix_sort::kScratchAlignment);
		TORCH_CHECK(used + kept <= bytes, "density event memory: ", used + kept, " of ", bytes, " bytes");
	}
};

namespace
{
int* flaggedGaussianList(bool* mask, const int n, int* gaussians, int64_t* count, EventScratch& scratch,
	const cudaStream_t stream)
{
	size_t bytes = 0;
	C10_CUDA_CHECK(flaggedGaussians(nullptr, bytes, mask, gaussians, count, n, stream));
	void* const select_temp = scratch.take<char>((int64_t)bytes);
	C10_CUDA_CHECK(flaggedGaussians(select_temp, bytes, mask, gaussians, count, n, stream));
	return gaussians;
}

int64_t eventBytes(const int64_t capacity, const cudaStream_t stream)
{
	constexpr int64_t kSelectBytes = 2 * sizeof(bool) + 3 * sizeof(int) + sizeof(int64_t);
	constexpr int64_t kSortBytes = 3 * sizeof(int64_t);
	constexpr int64_t kKeptBytes = 2 * sizeof(int) + sizeof(bool);
	constexpr int64_t kFixedBytes = 1 << 14;  // The counts and the ends of the arrays.
	size_t list = 0, child_sum = 0;
	C10_CUDA_CHECK(flaggedGaussians(nullptr, list, nullptr, nullptr, nullptr, (int)capacity, stream));
	C10_CUDA_CHECK(exclusiveChildSum(nullptr, child_sum, nullptr, (int)capacity + 1, stream));
	const int64_t select = kSelectBytes * capacity + (int64_t)(2 * list + child_sum)
		+ (int64_t)sizeof(int) * DENSIFICATION::pruneSelectWords((int)capacity);
	const int64_t sort = kSortBytes * capacity
		+ (int64_t)radix_sort::tempBytes((unsigned int)capacity, radix_sort::passes(32, 64));
	return kFixedBytes + kKeptBytes * capacity + std::max(select, sort);
}

int64_t* eventReadbackWords()
{
	static int64_t* const words = [] {
		loadEventReadbackKernel();
		void* host;
		C10_CUDA_CHECK(cudaHostAlloc(&host, (kEvCount + 1) * sizeof(int64_t), cudaHostAllocMapped));
		return static_cast<int64_t*>(host);
	}();
	return words;
}
}

void loadDensityEventKernels(const LoadScratch& scratch)
{
	DENSIFICATION::loadEventKernels();
	STORAGE::loadEventKernels();
	loadEventSelectionKernels(scratch);
	eventReadbackWords();
}

namespace
{
EventBlock eventBlock(const instantgs::TrainingStorage& storage, const instantgs::CompiledDensityEvent& event,
	const bool structure, const bool long_axis, const instantgs::DensitySettings& settings)
{
	EventBlock block = {STORAGE::gaussianTensors(storage.tensors)};
	instantgs::setEventValues(block, storage, event, structure, long_axis, settings);
	block.most_gaussians = (int)(structure ? block.capacity
		: std::min((long_axis ? 2 : 1) * storage.gaussian_count, block.capacity));
	block.scene = storage.scene;
	return block;
}

void selectStructure(EventBlock& block, EventScratch& scratch, const cudaStream_t stream)
{
	const int P = block.P;
	block.clone_mask = scratch.take<bool>(P);
	block.split_mask = scratch.take<bool>(P);
	block.prune_mask = scratch.keep<bool>(P);
	const size_t used = scratch.used;
	if (block.max_remove > 0)
	{
		block.prune_keys = scratch.take<unsigned int>(P);
		block.select_work = scratch.take<unsigned int>(DENSIFICATION::pruneSelectWords(P));
	}
	DENSIFICATION::structureDensifySelect(block, stream);
	scratch.used = used;

	block.clone_gaussians = flaggedGaussianList(block.clone_mask, P, scratch.take<int>(P), block.counts + kEvClone,
		scratch, stream);
	block.split_gaussians = flaggedGaussianList(block.split_mask, P, scratch.take<int>(P), block.counts + kEvSplit,
		scratch, stream);
	block.starts = scratch.take<int64_t>(P + 1);
	if (block.probes)
		block.keep_bits = scratch.take<unsigned int>(P);
	DENSIFICATION::splitParentKeepCount(block, stream);
	size_t scan_bytes = 0;
	C10_CUDA_CHECK(exclusiveChildSum(nullptr, scan_bytes, block.starts, P + 1, stream));
	void* const scan_temp = scratch.take<char>((int64_t)scan_bytes);
	C10_CUDA_CHECK(exclusiveChildSum(scan_temp, scan_bytes, block.starts, P + 1, stream));
}

}

namespace instantgs {

void selectAndGather(TrainingStorage& storage, const CompiledDensityEvent& event, const bool structure,
	const bool long_axis, const DensitySettings& settings)
{
	const auto stream = c10::cuda::getCurrentCUDAStream();
	for (;;)
	{
		ReserveStateBufferCUDA(
			storage.event_memory, eventBytes(storage.capacity, stream) / (int64_t)sizeof(float), true);
		EventScratch scratch{static_cast<char*>(storage.event_memory.data_ptr()), storage.event_memory.nbytes()};
		EventBlock block = eventBlock(storage, event, structure, long_axis, settings);
		block.counts = scratch.keep<int64_t>(kEvCount);
		C10_CUDA_CHECK(cudaMemsetAsync(block.counts, 0, kEvCount * sizeof(int64_t), stream));
		if (structure)
			selectStructure(block, scratch, stream);
		else if (long_axis)
		{
			block.reset_mask = scratch.keep<bool>(block.P);
			DENSIFICATION::selectLongAxisParents(block, stream);
			block.append_source = block.split_gaussians = flaggedGaussianList(block.reset_mask, block.P,
				scratch.keep<int>(block.P), block.counts + kEvSplit, scratch, stream);
		}
		DENSIFICATION::splitPlanTotals(block, stream);
		if (structure)
		{
			block.append_source = scratch.keep<int>(std::max<int64_t>(block.capacity - block.P, 1));
			DENSIFICATION::densifyAndClone(block, stream);
			if (block.capacity > block.P)
				DENSIFICATION::densifyAndSplit(block, stream);
		}
		else if (long_axis)
			DENSIFICATION::longAxisSplit(block, stream);
		scratch.used = 0;
		block.survivor_mask = scratch.take<bool>(block.most_gaussians);
		DENSIFICATION::markSurvivors(block, stream);
		const int* const survivors = flaggedGaussianList(block.survivor_mask, block.most_gaussians,
			scratch.keep<int>(block.most_gaussians), block.counts + kEvSurvivors, scratch, stream);
		int64_t* const host = eventReadbackWords();
		host[kEvCount] = 0;
		launchEventReadback(block.counts, host, stream);
		scratch.used = 0;
		uint64_t* const keys = scratch.take<uint64_t>(2 * (int64_t)block.most_gaussians);
		uint64_t* const order = scratch.take<uint64_t>(block.most_gaussians);
		DENSIFICATION::hilbertOrder(block, survivors, keys, order, scratch.take<char>(
			(int64_t)radix_sort::tempBytes(block.most_gaussians, radix_sort::passes(32, 64))), stream);
		auto gather = STORAGE::prepareGather(storage, block);
		STORAGE::gatherGaussians(block, gather, order);
		waitForMappedWord(stream, reinterpret_cast<const unsigned int*>(host + kEvCount), kEventPublished,
			"event count readback");
		TORCH_CHECK(host[kEvGridOverflow] == 0,
			"split grid cell: value cannot be converted to type int without overflow");
		const int64_t added = host[kEvClone] + host[kEvTotal], gaussian_count = host[kEvSurvivors];
		if (host[kEvFits])
		{
			TORCH_CHECK(gaussian_count > 0, "kept Gaussians must be at least 1, got ", gaussian_count);
			STORAGE::bindGathered(storage, std::move(gather));
			storage.gaussian_count = gaussian_count;
			rebindGaussians(storage);
			if (block.probes)
				storage.probe_slots_used += added;
			return;
		}
		gather = {};
		if (block.P + added > storage.capacity)
			growStorage(storage, block.P + added);
		else
			STORAGE::compactProbeTensors(storage);
	}
}

using namespace STORAGE;

void GatherInitialGaussiansCUDA(TrainingStorage& storage, int64_t sh_rest_coefficients)
{
	const auto& tensors = storage.tensors;
	storage.event_memory = tensors[kPosOpacity].new_empty({0});
	selectAndGather(storage, {.iteration = 0, .plan = {},
		.retained_statistics = {.structure = tensors[kFreqStats].defined(),
			.densification = tensors[kDensityStats].defined()},
		.sh_rest_coefficients = sh_rest_coefficients}, false, false, {});
}

void releaseStructureStatistics(TrainingStorage& storage)
{
	for (int slot = kFreqStats; slot <= kProbeSlot; ++slot)
		storage.tensors[slot].reset();
	storage.probe_slots_used = 0;
}

void decayOpacity(TrainingStorage& storage, const CompiledDensityEvent& event, const DensitySettings& settings)
{
	if (settings.opacity_reset_decay != 1.0f)
		STORAGE::decayOpacity(static_cast<float4*>(storage.tensors[kPosOpacity].data_ptr()),
			settings.opacity_reset_decay, (unsigned int)storage.gaussian_count, c10::cuda::getCurrentCUDAStream());
	ZeroTensorsCUDA(storage, kMomentTensors);
	storage.moments_zeroed_step = event.iteration;
}
}
