#pragma once

#include "common/cuda.h"
#include "common/launch_graph.h"

__device__ __forceinline__ int64_t linearThreadIndex64()
{
	return int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
}

constexpr unsigned int kFullMask = 0xffffffffu;

template <unsigned int ARG_BYTES>
__device__ __forceinline__ void startSized(const launch_graph::SizedLaunch<ARG_BYTES>& launch, const uint32_t blocks)
{
	cudaGraphKernelNodeSetParam(launch.node, 0, launch.args, launch.arg_bytes);
	cudaGraphKernelNodeSetGridDim(launch.node, dim3(max(blocks, 1u)));
}

__device__ __forceinline__ void prefetchL2(const void* line)
{
	asm volatile("prefetch.global.L2 [%0];" :: "l"(line));
}

// A discard counts as a write, so no pointer to the array may be `const __restrict__`, which rules writes out.
template <typename T>
__device__ __forceinline__ void discardLine(T* begin, T* end, T* limit, const uint32_t k)
{
	const uintptr_t line = ((reinterpret_cast<uintptr_t>(begin) + 127u) & ~uintptr_t(127)) + 128u * k;
	if (line < reinterpret_cast<uintptr_t>(end) && line + 128u <= reinterpret_cast<uintptr_t>(limit))
		asm volatile("discard.global.L2 [%0], 128;" :: "l"(line) : "memory");
}

// Waits for the other warps of the block, but not for those that have returned.
__device__ __forceinline__ void syncLiveWarps()
{
	asm volatile("barrier.sync 0;" ::: "memory");
}

template <typename T>
__device__ __forceinline__ T warpInclusiveSum(const T value, const int lane)
{
	T inclusive = value;
	#pragma unroll
	for (int d = 1; d < 32; d <<= 1)
	{
		const T up = __shfl_up_sync(kFullMask, inclusive, d);
		if (lane >= d)
			inclusive += up;
	}
	return inclusive;
}

__device__ __forceinline__ uint32_t warpMaxNonNegative(const float value)
{
	return __reduce_max_sync(kFullMask, __float_as_uint(value));
}

__device__ __forceinline__ uint32_t warpMaxAbs(const float value)
{
	return __reduce_max_sync(kFullMask, __float_as_uint(fabsf(value)));
}

namespace launch_graph {

template <typename... P, typename... A>
void launchKernel(cudaStream_t stream, void (*kernel)(P...), const dim3 grid, const dim3 block, const unsigned int smem,
	A&&... a)
{
	kernel<<<grid, block, smem, stream>>>(std::forward<A>(a)...);
	requireCuda(cudaGetLastError(), "kernel launch");
}

}
