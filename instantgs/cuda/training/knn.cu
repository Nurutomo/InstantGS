#include "training/knn.h"
#include "common/cuda.cuh"
#include "common/math.cuh"
#include "training/radix_sort.h"
#include <algorithm>

__global__ void __launch_bounds__(kHilbertThreads) pointBoundsCUDA(int P, const float4* pos_opacity, Bounds* bounds)
{
	Bounds b;
	for (int i = blockIdx.x * kHilbertThreads + threadIdx.x; i < P; i += gridDim.x * kHilbertThreads)
		b.add(vec3(pos_opacity[i]));
	b.reduceWarp();
	if (threadIdx.x % 32 == 0)
		b.flush(*bounds);
}

__global__ void __launch_bounds__(kHilbertThreads)
coord2HilbertCUDA(int P, const float4* pos_opacity, const Bounds* bounds, uint64_t* keys, unsigned int* count,
	Bounds* boxes, uint32_t num_boxes)
{
	const int64_t idx = linearThreadIndex64();
	if (idx < num_boxes)
		boxes[idx] = Bounds();
	if (idx == 0)
		*count = P;
	if (idx >= P)
		return;

	vec3 coord(pos_opacity[idx]);
	#pragma unroll
	for (int c = 0; c < 3; ++c)
	{
		const float lo = orderedFloat(bounds->lo[c]);
		coord[c] = (coord[c] - lo) / (orderedFloat(bounds->hi[c]) - lo);
	}
	keys[idx] = (uint64_t)coord2Hilbert(coord) << 32 | (uint64_t)idx;
}

__global__ void __launch_bounds__(kTreeBoxSize)
boxMinMaxCUDA(uint32_t P, const float4* pos_opacity, const uint64_t* keys, float4* sorted, Bounds* boxes)
{
	const uint32_t leaf = blockIdx.x, idx = leaf * kTreeBoxSize + threadIdx.x;
	Bounds b;
	if (idx < P)
	{
		const float4 p = pos_opacity[(uint32_t)keys[idx]];
		sorted[idx] = p;
		b.add(vec3(p));
	}
	else
		// A NaN distance is never nearer: the search needs no test for the lanes past the last point.
		sorted[idx] = { NAN, NAN, NAN, NAN };
	b.reduceWarp();
	if (threadIdx.x == 0)
		for (int level = 0; level <= topLevel(P); ++level)
			b.flush(boxes[levelOffset(P, level) + ancestorIndex(leaf, level)]);
}

struct LeafSearch
{
	uint32_t P, leaf, lane;
	const float4* sorted;
	const Bounds* boxes;
	Bounds bounds;
	vec3 p, best;
};
__device__ __forceinline__ vec3 leafPoint(const LeafSearch& s, const uint32_t i) { return vec3(s.sorted[i]); }
__device__ __forceinline__ const Bounds& treeBox(const LeafSearch& s, const uint32_t i) { return s.boxes[i]; }
__device__ __forceinline__ void reduceLeaf(Bounds& bounds) { bounds.reduceWarp(); }
__device__ __forceinline__ uint32_t blockBits(uint32_t, const bool value) { return __ballot_sync(kFullMask, value); }

__shared__ vec3 s_query[kTreeBoxSize];
__shared__ float s_third[kTreeBoxSize], s_distance[kTreeBoxSize];
#include "training/leaf_search.h"

__global__ void __launch_bounds__(kTreeBoxSize)
initialScalesCUDA(uint32_t P, const uint64_t* keys, const float4* sorted, const Bounds* boxes, float3* scales)
{
	const uint32_t idx = blockIdx.x * kTreeBoxSize + threadIdx.x;
	const float scale = initialScale({P, blockIdx.x, threadIdx.x, sorted, boxes});
	if (idx < P)
		scales[(uint32_t)keys[idx]] = { scale, scale, scale };
}

constexpr int kSortBegin = 32, kSortEnd = kSortBegin + 3 * kHilbertBits;

struct Scratch
{
	Bounds* bounds;
	uint64_t *keys, *keys_sorted, *keys_spare;
	unsigned int* count;
	float4* sorted;
	Bounds* boxes;
	uint32_t num_boxes;
	char* sort_temp;

	size_t bytes = 0;

	Scratch(const int P, char* const base)
	{
		num_boxes = levelOffset(P, topLevel(P) + 1);
		const auto take = [&](auto*& part, const size_t count) {
			part = base ? reinterpret_cast<std::remove_reference_t<decltype(part)>>(base + bytes) : nullptr;
			bytes += radix_sort::alignUp(count * sizeof(*part), radix_sort::kScratchAlignment);
		};
		take(bounds, 1);
		take(keys, P);
		take(keys_sorted, P);
		take(keys_spare, P);
		take(count, 1);
		take(sorted, size_t(levelCount(P, 0)) * kTreeBoxSize);
		take(boxes, num_boxes);
		take(sort_temp, radix_sort::tempBytes(P, radix_sort::passes(kSortBegin, kSortEnd)));
	}
};

size_t knnScratchBytes(const int P) { return Scratch(P, nullptr).bytes; }

void knn(int P, const float4* pos_opacity, float3* scales, char* const scratch, cudaStream_t stream)
{
	const Scratch s(P, scratch);

	requireCuda(cudaMemsetAsync(s.bounds->lo, 0xff, sizeof(Bounds::lo), stream), "simple knn bounds reset");
	requireCuda(cudaMemsetAsync(s.bounds->hi, 0, sizeof(Bounds::hi), stream), "simple knn bounds reset");
	launch_graph::launchKernel(stream, pointBoundsCUDA, std::min(blocksFor(P, kHilbertThreads), kBoundsBlocks),
		kHilbertThreads, 0, P, pos_opacity, s.bounds);
	launch_graph::launchKernel(stream, coord2HilbertCUDA, blocksFor(P, kHilbertThreads), kHilbertThreads, 0,
		P, pos_opacity, s.bounds, s.keys, s.count, s.boxes, s.num_boxes);
	radix_sort::sortKeys(s.sort_temp, s.keys, s.keys_sorted, s.keys_spare, P, s.count, kSortBegin, kSortEnd, stream);
	const auto blocks = blocksFor(P, kTreeBoxSize);
	launch_graph::launchKernel(stream, boxMinMaxCUDA, blocks, kTreeBoxSize, 0, P, pos_opacity, s.keys_sorted, s.sorted,
		s.boxes);
	launch_graph::launchKernel(stream, initialScalesCUDA, blocks, kTreeBoxSize, 0, P, s.keys_sorted, s.sorted, s.boxes,
		scales);
}
