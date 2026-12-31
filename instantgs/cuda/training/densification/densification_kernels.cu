#include "training/densification/densification_kernels.h"
#include "training/adam.cuh"
#include "common/cuda.cuh"
#include "training/densification/opacity.h"
#include "training/densification/selection.h"
#include "training/densification/split.h"
#include "training/densification/prune_select.cuh"
#include "training/radix_sort.h"
#include <algorithm>

constexpr int kSplitPlanTotalsThreads = 1;

__device__ __forceinline__ MeanGradients meanGradients(const DensificationStats& stats)
{
	return meanGradients(stats.xyz_gradient_accum, stats.xyz_gradient_accum_abs, stats.denom);
}

__global__ void __launch_bounds__(kDensityThreads) selectLongAxisParentsCUDA(const __grid_constant__ EventBlock a)
{
	const int idx = (int)linearThreadIndex64();
	if (idx >= a.P)
		return;
	const DensificationStats stats = reinterpret_cast<const DensificationStats*>(a.densification_stats)[idx];
	bool parent = longAxisScore(meanGradients(stats)) >= a.split.threshold;
	if (a.opacity_gate)
		parent = parent && sigmoidApprox(childOpacityLogit(a.pos_opacity[idx].w, a.split.child_opacity_scale))
			>= a.prune_min_opacity;
	a.reset_mask[idx] = parent;
}

__device__ __forceinline__ unsigned int optimizerPruneKey(const EventBlock& a, const int idx,
	const int moment_start_step, const bool pruned_or_protected)
{
	float moment1, root;
	const unsigned int moment_word = recordRow<kMomentWords>(a.moments, 1, idx)[idx & (kExponentBlockGaussians - 1)];
	dequantize(moment_word >> 16, *ADAM::groupExponents(a.moment_exponents, kOpacityExponents, idx), 0, moment1, root);
	const int start_step = max(moment_start_step, a.moments_zeroed_step);
	return opacityPruneKey(root, a.iteration - start_step, a.log2_beta2, a.pos_opacity[idx].w, a.prune_min_opacity,
		pruned_or_protected);
}

template <bool OPTIMIZER_PRUNE>
__global__ void __launch_bounds__(kDensityThreads) structureDensifySelectCUDA(const __grid_constant__ EventBlock a)
{
	using namespace prune_select;
	constexpr int kBins = 1 << kPruneBits;
	__shared__ unsigned int s_hist[OPTIMIZER_PRUNE ? kBins : 1];
	if constexpr (OPTIMIZER_PRUNE)
	{
		for (int b = threadIdx.x; b < kBins; b += kDensityThreads)
			s_hist[b] = 0u;
		__syncthreads();
	}
	const int base = blockIdx.x * kPruneGroup;
	for (int at = threadIdx.x; at < kPruneGroup && base + at < a.P; at += kDensityThreads)
	{
		const int idx = base + at;
		const DensificationStats stats = reinterpret_cast<const DensificationStats*>(a.densification_stats)[idx];
		const FreqStats freq = reinterpret_cast<const FreqStats*>(a.freq_stats)[idx];
		const StructureChoice choice = structureChoice(meanGradients(stats), freq.accum_view_count,
			freq.eta_high_count, freq.eta_low_count, stats.ever_visible, a.scaling[idx], a.selection);
		a.clone_mask[idx] = choice.clone;
		a.split_mask[idx] = choice.split;
		a.prune_mask[idx] = choice.prune;
		if constexpr (OPTIMIZER_PRUNE)
		{
			const unsigned int key = optimizerPruneKey(a, idx, stats.moment_start_step,
				choice.prune || choice.high_ratio_and_grad || choice.clone || choice.split);
			a.prune_keys[idx] = key;
			atomicAdd(&s_hist[key >> (32u - kPruneBits)], 1u);
		}
	}
	if constexpr (OPTIMIZER_PRUNE)
		flushBins<kBins>(s_hist, a.select_work);
}

__device__ __forceinline__ uint3 splitGrid(const FreqStats& stats)
{
	return {max((uint32_t)stats.split_k[0], 1u), max((uint32_t)stats.split_k[1], 1u),
		max((uint32_t)stats.split_k[2], 1u)};
}

template <int LANES>
__device__ __forceinline__ unsigned int probeKeepBits(const ProbeCount* __restrict__ cells,
	const float* __restrict__ lossgrad, const int lane, const unsigned int gmask,
	const float probe_split_ratio_threshold, const float probe_loss_ratio_threshold)
{
	constexpr int kCells = (kProbeCells + LANES - 1) / LANES;
	float cell_seen[kCells], cell_high[kCells], cell_lossgrad[kCells];
	#pragma unroll
	for (int c = 0; c < kCells; ++c)
	{
		const int j = lane + c * LANES;
		const ProbeCount cell = (j < kProbeCells) ? cells[j] : ProbeCount{0, 0};
		cell_seen[c] = (float)cell.seen;
		cell_high[c] = (float)cell.high;
		cell_lossgrad[c] = (j < kProbeCells) ? lossgrad[j] : 0.0f;
	}
	float inv_seen[kCells], grad_sum = 0.0f, seen_cells = 0.0f;
	#pragma unroll
	for (int c = 0; c < kCells; ++c)
	{
		inv_seen[c] = rcpApprox(fmaxf(cell_seen[c], 1.0f));
		if (cell_seen[c] > 0.0f)
		{
			grad_sum += cell_lossgrad[c] * inv_seen[c];
			seen_cells += 1.0f;
		}
	}
	#pragma unroll
	for (int offset = LANES / 2; offset > 0; offset >>= 1)
	{
		grad_sum += __shfl_xor_sync(gmask, grad_sum, offset, LANES);
		seen_cells += __shfl_xor_sync(gmask, seen_cells, offset, LANES);
	}
	const float mean_lossgrad = grad_sum * rcpApprox(fmaxf(seen_cells, 1.0f));
	const float inv_mean_lossgrad = rcpApprox(fmaxf(mean_lossgrad, kProbeLossEpsilon));
	unsigned int bits = 0u;
	#pragma unroll
	for (int c = 0; c < kCells; ++c)
	{
		const int id = lane + c * LANES;
		if (id < kProbeCells)
		{
			const float raw_score = cell_high[c] * inv_seen[c];
			const bool base_keep = (cell_seen[c] > 0.0f) && (raw_score > probe_split_ratio_threshold);
			const float loss_rel = (mean_lossgrad > kProbeLossEpsilon)
				? cell_lossgrad[c] * inv_seen[c] * inv_mean_lossgrad : 1.0f;
			if (base_keep && (loss_rel >= probe_loss_ratio_threshold)) bits |= 1u << id;
		}
	}
	#pragma unroll
	for (int offset = LANES / 2; offset > 0; offset >>= 1)
		bits |= __shfl_xor_sync(gmask, bits, offset, LANES);
	return bits;
}

template <bool FULL_GRID>
__global__ void __launch_bounds__(kSplitParentThreads) splitParentKeepCountCUDA(const __grid_constant__ EventBlock a)
{
	constexpr int kLanes = FULL_GRID ? 1 : kSplitParentLanes;
	constexpr int kParents = kSplitParentThreads / kLanes;
	const int64_t parents = min(a.counts[kEvSplit], (int64_t)a.P);
	const int t = (int)blockIdx.x * kSplitParentThreads + (int)threadIdx.x;
	if (t <= a.P && (int64_t)t >= parents) a.starts[t] = 0;
	const int g = (int)threadIdx.x / kLanes;
	const int lane = (int)threadIdx.x % kLanes;
	const int groups = (int)gridDim.x * kParents;
	#pragma unroll 1
	for (int p = (int)blockIdx.x * kParents + g; (int64_t)p < parents; p += groups)
	{
		const int gaussian = a.split_gaussians[p];
		unsigned int bits = 0u;
		if constexpr (!FULL_GRID)
		{
			const unsigned int gmask = ((1u << kLanes) - 1u) << (((int)threadIdx.x & 31) & ~(kLanes - 1));
			const int probe_slot = a.probe_slot[gaussian];
			bits = probeKeepBits<kLanes>(a.probe_count + (size_t)probe_slot * kProbeCells,
				a.probe_lossgrad + (size_t)probe_slot * kProbeCells, lane, gmask,
				a.selection.probe_split_ratio_threshold, a.selection.probe_loss_ratio_threshold);
			if (lane != 0) continue;
			a.keep_bits[p] = bits;
		}
		const uint3 grid = splitGrid(reinterpret_cast<const FreqStats*>(a.freq_stats)[gaussian]);
		if (!gridFits(grid)) atomicOr(reinterpret_cast<unsigned long long*>(a.counts + kEvGridOverflow), 1ull);
		a.starts[p] = childCount(bits, grid, !FULL_GRID);
	}
}

__global__ void __launch_bounds__(kSplitPlanTotalsThreads) splitPlanTotalsCUDA(const __grid_constant__ EventBlock a)
{
	const int64_t count = a.counts[kEvSplit];
	const int64_t total = a.structure ? a.starts[count] : count;
	a.counts[kEvTotal] = total;
	const int64_t added = a.counts[kEvClone] + total;
	const bool fits = a.P + added <= a.capacity && (!a.probes || a.probe_used + added <= a.capacity);
	a.counts[kEvFits] = a.counts[kEvGridOverflow] == 0 && fits ? 1 : 0;
}

__global__ void __launch_bounds__(kDensityThreads) densifyAndCloneCUDA(const __grid_constant__ EventBlock a)
{
	if (a.counts[kEvFits] == 0) return;
	const int64_t k = a.counts[kEvClone];
	for (int64_t j = linearThreadIndex64(); j < k; j += (int64_t)gridDim.x * blockDim.x)
	{
		const int src = a.clone_gaussians[j];
		const int64_t dst = a.P + j;
		a.pos_opacity[dst] = a.pos_opacity[src];
		a.scaling[dst] = a.scaling[src];
		a.append_source[j] = src;
	}
}

__device__ __forceinline__ int lastStartLE(const int64_t* __restrict__ starts, const int K, const int64_t j)
{
	int lo = 0, hi = K - 1;
	do
	{
		const int mid = (lo + hi + 1) >> 1;
		if (starts[mid] <= j) lo = mid; else hi = mid - 1;
	} while (lo < hi);
	return lo;
}

__device__ __forceinline__ void writeAnalyticSplitChild(const int j, const int K, const int clones, const EventBlock& a)
{
	const int p = lastStartLE(a.starts, K, j);
	const int parent = a.split_gaussians[p];
	const uint32_t r = (uint32_t)(j - a.starts[p]);
	const uint3 k = splitGrid(reinterpret_cast<const FreqStats*>(a.freq_stats)[parent]);
	const uint3 cell = a.probes ? keptCell(a.keep_bits[p], k, r) : gridCell(k, r);
	if (r == 0u)
		a.prune_mask[parent] = true;
	const vec3 raw = a.scaling[parent];
	const float4 old = a.pos_opacity[parent];
	const float3 new_xyz = offsetSplitCentre({old.x, old.y, old.z},
		quatToRotation(activateRotation(loadRotation(a.rotation, parent))), splitOffset(cell.x, k.x, raw.x),
		splitOffset(cell.y, k.y, raw.y), splitOffset(cell.z, k.z, raw.z));
	const int added = clones + j, dst = a.P + added;
	a.pos_opacity[dst] = {new_xyz.x, new_xyz.y, new_xyz.z,
		childOpacityLogit(old.w, a.selection.structure_child_opacity_scale)};
	a.scaling[dst] = splitChildScale(raw, k, a.selection.structure_child_scale_power);
	a.append_source[added] = parent;
}

__global__ void __launch_bounds__(kDensityThreads) densifyAndSplitCUDA(const __grid_constant__ EventBlock a)
{
	if (a.counts[kEvFits] == 0) return;
	const int64_t total = a.counts[kEvTotal];
	const int K = (int)a.counts[kEvSplit];
	const int clones = (int)a.counts[kEvClone];
	for (int64_t j = linearThreadIndex64(); j < total; j += (int64_t)gridDim.x * blockDim.x)
		writeAnalyticSplitChild((int)j, K, clones, a);
}

__global__ void __launch_bounds__(kDensityThreads) longAxisSplitCUDA(const __grid_constant__ EventBlock a)
{
	if (a.counts[kEvFits] == 0) return;
	const int p = (int)linearThreadIndex64();
	if (p >= a.counts[kEvSplit]) return;
	const int pidx = a.split_gaussians[p];
	const int child_gaussian = a.P + p;

	const float4 old = a.pos_opacity[pidx];
	const vec3 raw = a.scaling[pidx];

	const int axis = longAxis(raw);
	const float max_s = expApprox(raw[axis]);
	const vec3 new_scaling = longAxisChildScale(raw, axis, a.split.log_long_axis_scale, a.split.log_other_axis_scale);
	const float new_opacity = childOpacityLogit(old.w, a.split.child_opacity_scale);

	const mat3 R = quatToRotation(activateRotation(loadRotation(a.rotation, pidx)));
	const vec3 direction(R[0][axis], R[1][axis], R[2][axis]);
	const float local_offset = max_s * a.split.child_offset;
	const vec3 displacement(__fmul_rn(direction.x, local_offset), __fmul_rn(direction.y, local_offset),
		__fmul_rn(direction.z, local_offset));

	const vec3 front = vec3(old) + displacement, back = vec3(old) - displacement;
	a.pos_opacity[pidx] = {front.x, front.y, front.z, new_opacity};
	a.pos_opacity[child_gaussian] = {back.x, back.y, back.z, new_opacity};
	a.scaling[pidx] = a.scaling[child_gaussian] = new_scaling;
	if (a.probes)
	{
		ProbeCount* const cells = a.probe_count + (size_t)a.probe_slot[pidx] * kProbeCells;
		for (int c = 0; c < kProbeCells; ++c)
			cells[c] = {};
	}
}

__global__ void __launch_bounds__(kDensityThreads) pruneMaskCUDA(const __grid_constant__ EventBlock a)
{
	const int64_t* const counts = a.counts;
	const int64_t gaussians = counts[kEvFits] == 0 ? 0 : a.P + counts[kEvClone] + counts[kEvTotal];
	for (int64_t i = linearThreadIndex64(); i < a.most_gaussians; i += (int64_t)gridDim.x * blockDim.x)
	{
		const bool pruned = i >= gaussians || (a.structure && i < a.P && a.prune_mask[i])
			|| shouldPruneByOpacity(a.pos_opacity[i].w, a.survivor_min_opacity)
			|| (a.max_scale > 0.0f && shouldPruneByScale(a.scaling[i], a.max_scale));
		a.survivor_mask[i] = !pruned;
	}
}

__global__ void __launch_bounds__(kDensityThreads) encodeHilbertKeysCUDA(const __grid_constant__ EventBlock a,
	const int* __restrict__ kept, uint64_t* __restrict__ keys)
{
	const int64_t i = linearThreadIndex64();
	if (i >= a.counts[kEvSurvivors]) return;
	const int gaussian = kept[i];
	const bool reset = a.long_axis && (gaussian >= a.P || a.reset_mask[gaussian]);
	vec3 coord(a.pos_opacity[gaussian]);
	#pragma unroll
	for (int c = 0; c < 3; ++c)
		coord[c] = contracted(coord[c], a.scene.centre[c], a.scene.inv_extent);
	keys[i] = ((uint64_t)coord2Hilbert(coord) << 32) | (uint32_t)gaussian | (reset ? kMomentReset : 0u);
}

namespace DENSIFICATION
{
namespace
{
unsigned int gridStrideBlocks(const int64_t upper)
{
	return (unsigned int)std::min<int64_t>(blocksFor(upper, kDensityThreads), 1024);
}
}

void selectLongAxisParents(const EventBlock& a, const cudaStream_t stream)
{
	launch_graph::launchKernel(stream, selectLongAxisParentsCUDA, blocksFor(a.P, kDensityThreads), kDensityThreads, 0,
		a);
}

int64_t pruneSelectWords(const int P)
{
	return kPruneTies + blocksFor(P, kPruneGroup);
}

void structureDensifySelect(const EventBlock& a, const cudaStream_t stream)
{
	const bool prune = a.max_remove > 0;
	const auto kernel = prune ? structureDensifySelectCUDA<true> : structureDensifySelectCUDA<false>;
	if (prune)
		requireCuda(cudaMemsetAsync(a.select_work, 0, kPruneCut * sizeof(unsigned int), stream),
			"optimizer prune workspace clear");
	launch_graph::launchKernel(stream, kernel, blocksFor(a.P, kPruneGroup), kDensityThreads, 0, a);
	if (prune)
		prune_select::select(a.P, a.max_remove, a.prune_keys, a.select_work, a.prune_mask, stream);
}

void splitParentKeepCount(const EventBlock& a, const cudaStream_t stream)
{
	const auto kernel = a.probes ? splitParentKeepCountCUDA<false> : splitParentKeepCountCUDA<true>;
	launch_graph::launchKernel(stream, kernel, blocksFor(a.P + 1, kSplitParentThreads), kSplitParentThreads, 0, a);
}

void splitPlanTotals(const EventBlock& a, const cudaStream_t stream)
{
	launch_graph::launchKernel(stream, splitPlanTotalsCUDA, 1, kSplitPlanTotalsThreads, 0, a);
}

void densifyAndClone(const EventBlock& a, const cudaStream_t stream)
{
	launch_graph::launchKernel(stream, densifyAndCloneCUDA, gridStrideBlocks(a.P), kDensityThreads, 0, a);
}

void densifyAndSplit(const EventBlock& a, const cudaStream_t stream)
{
	launch_graph::launchKernel(stream, densifyAndSplitCUDA, gridStrideBlocks(a.capacity - a.P), kDensityThreads, 0, a);
}

void longAxisSplit(const EventBlock& a, const cudaStream_t stream)
{
	launch_graph::launchKernel(stream, longAxisSplitCUDA, blocksFor(a.P, kDensityThreads), kDensityThreads, 0, a);
}

void markSurvivors(const EventBlock& a, cudaStream_t stream)
{
	launch_graph::launchKernel(stream, pruneMaskCUDA, gridStrideBlocks(a.most_gaussians), kDensityThreads, 0, a);
}

void hilbertOrder(const EventBlock& a, const int* kept, uint64_t* keys, uint64_t* sorted, void* sort_temp,
	const cudaStream_t stream)
{
	launch_graph::launchKernel(stream, encodeHilbertKeysCUDA, blocksFor(a.most_gaussians, kDensityThreads),
		kDensityThreads, 0, a, kept, keys);
	// The low word holds the whole count.
	radix_sort::sortKeys(sort_temp, keys, sorted, keys + a.most_gaussians, a.most_gaussians,
		reinterpret_cast<const unsigned int*>(a.counts + kEvSurvivors), 32, 64, stream);
}

void loadEventKernels()
{
	constexpr const char* kLoad = "densification kernel load";
	loadKernels(kLoad, selectLongAxisParentsCUDA,
		structureDensifySelectCUDA<false>, structureDensifySelectCUDA<true>, splitParentKeepCountCUDA<false>,
		splitParentKeepCountCUDA<true>, splitPlanTotalsCUDA, densifyAndCloneCUDA, densifyAndSplitCUDA,
		longAxisSplitCUDA, pruneMaskCUDA, encodeHilbertKeysCUDA);
	prune_select::loadKernels();
	radix_sort::loadSortKeysKernels();
}
}
