#include "training/densification/densification_kernels.h"
#include "common/cuda.cuh"
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>

__global__ void __launch_bounds__(1) eventReadbackCUDA(const int64_t* __restrict__ dev, int64_t* mapped)
{
	for (int w = 0; w < kEvCount; ++w)
		reinterpret_cast<volatile int64_t*>(mapped)[w] = dev[w];
	__threadfence_system();
	reinterpret_cast<volatile unsigned int*>(mapped + kEvCount)[0] = kEventPublished;
}

void loadEventReadbackKernel()
{
	loadKernels("event readback kernel load", eventReadbackCUDA);
}

void launchEventReadback(const int64_t* dev, int64_t* mapped, cudaStream_t stream)
{
	launch_graph::launchKernel(stream, eventReadbackCUDA, 1, 1, 0, dev, mapped);
}

cudaError_t flaggedGaussians(void* scratch, size_t& bytes, bool* flags, int* gaussians, int64_t* count,
	int n, cudaStream_t stream)
{
	return cub::DeviceSelect::Flagged(scratch, bytes, thrust::counting_iterator<int>(0), flags, gaussians, count,
		n, stream);
}

cudaError_t exclusiveChildSum(void* scratch, size_t& bytes, int64_t* children, int n, cudaStream_t stream)
{
	return cub::DeviceScan::ExclusiveSum(scratch, bytes, children, n, stream);
}

void loadEventSelectionKernels(const LoadScratch& scratch)
{
	struct Item
	{
		int64_t count, children;
		int gaussian;
		bool flag;
	};
	Item* const item = reinterpret_cast<Item*>(scratch.bytes);
	loadByLaunch("flagged Gaussian selection load", scratch, sizeof(Item), [&](void* temp, size_t& bytes) {
		return flaggedGaussians(temp, bytes, &item->flag, &item->gaussian, &item->count, 1, scratch.stream);
	});
	loadByLaunch("split child sum load", scratch, sizeof(Item), [&](void* temp, size_t& bytes) {
		return exclusiveChildSum(temp, bytes, &item->children, 1, scratch.stream);
	});
}
