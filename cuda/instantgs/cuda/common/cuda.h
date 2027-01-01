#pragma once
#include "common/layout.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <string>
#include <thread>

inline void requireCuda(cudaError_t status, const char* operation)
{
	if (status == cudaSuccess)
		return;
	cudaGetLastError();  // Else the next launch would report this error as its own.
	throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

// It takes no lambda: nvcc and the host compiler order captures differently.
inline void waitForMappedWord(cudaStream_t stream, const volatile unsigned int* word, const unsigned int published,
	const char* what)
{
	const auto start = std::chrono::steady_clock::now();
	while (*word != published)
	{
		const auto waited = std::chrono::steady_clock::now() - start;
		if (waited < std::chrono::milliseconds(5))
			continue;
		const cudaError_t status = cudaStreamQuery(stream);
		if (status != cudaErrorNotReady)
		{
			requireCuda(status, what);
			break;
		}
		if (waited > std::chrono::minutes(1))
			requireCuda(cudaErrorTimeout, what);
		std::this_thread::yield();
	}
	std::atomic_thread_fence(std::memory_order_acquire);
}

template <typename... Kernels>
void loadKernels(const char* load, Kernels... kernels)
{
	cudaFuncAttributes attributes;
	(requireCuda(cudaFuncGetAttributes(&attributes, kernels), load), ...);
}

struct LoadScratch
{
	char* bytes;
	size_t size;
	cudaStream_t stream;
};

template <typename SizedLaunch>
void loadByLaunch(const char* load, const LoadScratch& scratch, size_t item_bytes, const SizedLaunch& launch)
{
	size_t temp_bytes = 0;
	requireCuda(launch(nullptr, temp_bytes), load);
	requireCuda(item_bytes + temp_bytes <= scratch.size ? cudaSuccess : cudaErrorMemoryAllocation, load);
	requireCuda(launch(scratch.bytes + item_bytes, temp_bytes), load);
}

inline int multiprocessorCount()
{
	static const int sms = [] {
		int device = 0, count = 0;
		requireCuda(cudaGetDevice(&device), "current device query");
		requireCuda(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device), "SM count query");
		return count;
	}();
	return sms;
}

template <typename Kernel>
int residentGrid(Kernel kernel, int block_threads, const char* operation)
{
	int per_sm = 0;
	requireCuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, block_threads, 0), operation);
	return multiprocessorCount() * per_sm;
}

struct vec3;
struct vec4;

template <typename T>
__host__ __device__ __forceinline__ T blocksFor(const T n, const int threads)
{
	return (n + threads - 1) / threads;
}
