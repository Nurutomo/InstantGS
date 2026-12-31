#pragma once
#include <cub/block/block_scan.cuh>

namespace prune_select
{
__device__ __forceinline__ uint32_t groupPrefix(const uint32_t, const uint32_t value)
{
	using Scan = cub::BlockScan<uint32_t, kDensityThreads>;
	__shared__ typename Scan::TempStorage scan;
	uint32_t before;
	Scan(scan).ExclusiveSum(value, before);
	return before;
}

__shared__ uint32_t s_found[3];
#include "training/densification/prune_cut.h"

template <int BINS>
__device__ __forceinline__ void flushBins(const unsigned int* hist, unsigned int* __restrict__ out)
{
	__syncthreads();
	for (int b = threadIdx.x; b < BINS; b += kDensityThreads)
		if (hist[b] != 0u)
			atomicAdd(&out[b], hist[b]);
}

template <int DIGIT>
__global__ void __launch_bounds__(kDensityThreads) digitCUDA(const int P, const int max_remove,
	const unsigned int* __restrict__ prune_keys, unsigned int* __restrict__ select_work)
{
	constexpr int kBins = 1 << (DIGIT == 1 ? kPruneBits : kPruneLastBits);
	constexpr unsigned int kShift = DIGIT == 1 ? kPruneLastBits : 0u;
	constexpr unsigned int kPrefixShift = DIGIT == 1 ? 32u - kPruneBits : kPruneLastBits;
	__shared__ unsigned int s_hist[kBins];
	const int k = threadIdx.x, base = blockIdx.x * kPruneGroup, end = min(base + (int)kPruneGroup, P);
	uint32_t prefix, rank, count;
	if (!cutPrefix(select_work, k, DIGIT, P, max_remove, prefix, rank, count))
		return;
	for (int b = k; b < kBins; b += kDensityThreads)
		s_hist[b] = 0u;
	__syncthreads();
	for (int i = base + k; i < end; i += kDensityThreads)
	{
		const unsigned int key = prune_keys[i];
		if ((key >> kPrefixShift) == prefix)
			atomicAdd(&s_hist[(key >> kShift) & (kBins - 1)], 1u);
	}
	flushBins<kBins>(s_hist, select_work + (DIGIT << kPruneBits));
}

__global__ void __launch_bounds__(kDensityThreads) markCUDA(const int P, const int max_remove,
	const unsigned int* __restrict__ prune_keys, unsigned int* __restrict__ select_work, bool* __restrict__ prune_mask)
{
	__shared__ unsigned int s_ties;
	const int k = threadIdx.x, base = blockIdx.x * kPruneGroup, end = min(base + (int)kPruneGroup, P);
	uint32_t cut, rank, count;
	const bool any = cutPrefix(select_work, k, 3u, P, max_remove, cut, rank, count);
	if (blockIdx.x == 0u && k == 0)
	{
		select_work[kPruneCut] = cut;
		select_work[kPruneCut + 1] = rank;
		select_work[kPruneCut + 2] = count;
	}
	if (!any)
		return;
	if (k == 0)
		s_ties = 0u;
	__syncthreads();
	const bool all_equal = rank == count;
	unsigned int equal = 0u;
	for (int i = base + k; i < end; i += kDensityThreads)
	{
		const unsigned int key = prune_keys[i];
		if (key < cut || (all_equal && key == cut))
			prune_mask[i] = true;
		equal += key == cut;
	}
	if (equal != 0u)
		atomicAdd(&s_ties, equal);
	__syncthreads();
	if (k == 0)
		select_work[kPruneTies + blockIdx.x] = s_ties;
}

__global__ void __launch_bounds__(kDensityThreads) tiesCUDA(const uint32_t P,
	const unsigned int* __restrict__ prune_keys,
	const unsigned int* __restrict__ select_work, bool* __restrict__ prune_mask)
{
	const uint32_t k = threadIdx.x, base = blockIdx.x * kPruneGroup;
	const uint32_t take = select_work[kPruneCut + 1];
	if (take == 0u || take == select_work[kPruneCut + 2] || select_work[kPruneTies + blockIdx.x] == 0u)
		return;
	const unsigned int cut = select_work[kPruneCut];
	using Scan = cub::BlockScan<uint32_t, kDensityThreads>;
	__shared__ typename Scan::TempStorage scan;
	uint32_t earlier = 0u, offset, rank;
	for (uint32_t b = k; b < blockIdx.x; b += kDensityThreads)
		earlier += select_work[kPruneTies + b];
	Scan(scan).ExclusiveSum(earlier, offset, rank);
	if (rank >= take)
		return;
	for (uint32_t row = 0u; row < kPruneGroup / kDensityThreads && rank < take; ++row)
	{
		const uint32_t i = base + row * kDensityThreads + k;
		const uint32_t equal = i < P && prune_keys[i] == cut ? 1u : 0u;
		uint32_t total;
		__syncthreads();
		Scan(scan).ExclusiveSum(equal, offset, total);
		if (equal != 0u && rank + offset < take)
			prune_mask[i] = true;
		rank += total;
	}
}

void select(const int P, const int max_remove, const unsigned int* keys, unsigned int* ws, bool* prune_mask,
	const cudaStream_t stream)
{
	const unsigned int blocks = (unsigned int)blocksFor(P, kPruneGroup);
	launch_graph::launchKernel(stream, digitCUDA<1>, blocks, kDensityThreads, 0, P, max_remove, keys, ws);
	launch_graph::launchKernel(stream, digitCUDA<2>, blocks, kDensityThreads, 0, P, max_remove, keys, ws);
	launch_graph::launchKernel(stream, markCUDA, blocks, kDensityThreads, 0, P, max_remove, keys, ws, prune_mask);
	launch_graph::launchKernel(stream, tiesCUDA, blocks, kDensityThreads, 0, P, keys, ws, prune_mask);
}

void loadKernels()
{
	::loadKernels("prune selection kernel load", digitCUDA<1>, digitCUDA<2>, markCUDA, tiesCUDA);
}
}
