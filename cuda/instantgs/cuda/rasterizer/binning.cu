#include "rasterizer/buffers.h"
#include "rasterizer/kernels.h"
#include "rasterizer/projection.cuh"
#include <cub/block/block_scan.cuh>
#include <device_launch_parameters.h>

constexpr int kSpillThreads = 128;

__device__ __forceinline__ void listLongTile(uint32_t* counts, uint32_t* __restrict__ long_tiles, const uint32_t tile,
	const uint32_t count)
{
	const uint32_t parts = longTileParts(count);
	const uint32_t at = atomicAdd(counts + kLongTiles, parts);
	for (uint32_t part = 0u; part < parts; ++part)
		long_tiles[at + part] = tile;
}

__global__ void __launch_bounds__(kPlanChunk) placeTilesCUDA(const TileRooms rooms, const uint32_t num_tiles,
	uint32_t* __restrict__ deep_first, uint32_t* __restrict__ long_tiles, uint2* __restrict__ ranges,
	uint32_t* __restrict__ plan_sums, BucketStatus* __restrict__ bucket_status)
{
	__shared__ unsigned int s_hist[kLengthBins], s_sums[kPlanChunkWords];
	const uint32_t k = threadIdx.x, chunk = blockIdx.x, tile = chunk * kPlanChunk + k;
	s_hist[k] = 0u;
	if (k < kPlanChunkWords)
		s_sums[k] = 0u;
	if (tile == 0u)
		*bucket_status = {};
	const uint32_t count = tile < num_tiles ? rooms.tile_count[tile] : 0u;
	const uint32_t first = atomicAdd(rooms.counts + kPairs, count);
	__syncthreads();
	if (tile < num_tiles)
	{
		ranges[tile] = {first, first + count};
		atomicAdd(&s_hist[binOf(count)], 1u);
	}
	#pragma unroll
	for (uint32_t w = 0u; w < kPlanChunkWords; ++w)
		if (const uint32_t buckets = bucketsOf(count, kMinBucketShift + w); buckets != 0u)
			atomicAdd(&s_sums[w], buckets);
	if (count > rooms.tile_cap)
		deep_first[tile] = num_tiles * rooms.tile_cap + atomicAdd(rooms.counts + kDeepPairs, count - rooms.tile_cap)
			- rooms.tile_cap;
	// The list has room for the long tiles of pair_cap pairs, no more.
	if (count > kSortCap && first + count <= rooms.pair_cap)
		listLongTile(rooms.counts, long_tiles, tile, count);
	__syncthreads();
	if (const unsigned int in_bin = s_hist[k]; in_bin != 0u)
		atomicAdd(plan_sums + k, in_bin);
	if (k < kPlanChunkWords)
		plan_sums[chunkAt(chunk) + k] = s_sums[k];
}

__device__ __forceinline__ uint32_t neededPairs(const uint32_t* counts)
{
	return neededPairs(counts[kPairs], counts[kSpilledPairs], counts[kLargeParts]);
}

__global__ void __launch_bounds__(kSpillThreads) placeSpilledPairsCUDA(const TileRooms rooms,
	const uint32_t* __restrict__ deep_first)
{
	if (neededPairs(rooms.counts) > rooms.pair_cap)
		return;
	const uint32_t count = rooms.counts[kSpilledPairs];
	for (uint32_t i = blockIdx.x * kSpillThreads + threadIdx.x; i < count; i += gridDim.x * kSpillThreads)
	{
		const uint4 e = rooms.spill[i];
		rooms.pairs[deep_first[e.x] + e.y] = uint64_t(e.w) << 32 | e.z;
	}
}

template <uint32_t E>
__device__ __forceinline__ void compareExchange(uint32_t (&r)[E], const uint32_t flip, const uint32_t top)
{
	if (flip < E)
	{
		#pragma unroll
		for (uint32_t e = 0u; e < E; ++e)
			if ((e & top) == 0u)
				order2(r[e], r[e ^ flip]);
		return;
	}
	uint32_t other[E];
	#pragma unroll
	for (uint32_t e = 0u; e < E; ++e)
		other[e] = __shfl_xor_sync(kFullMask, r[e ^ (flip % E)], flip / E);
	#pragma unroll
	for (uint32_t e = 0u; e < E; ++e)
		r[e] = minOrMax(r[e], other[e], (threadIdx.x & (top / E)) != 0u);
}

template <uint32_t E>
__device__ __forceinline__ void bitonicSortWarp(uint32_t (&r)[E])
{
	#pragma unroll
	for (uint32_t size = 2u; size <= 32u * E; size *= 2u)
	{
		compareExchange(r, size - 1u, size / 2u);
		#pragma unroll
		for (uint32_t step = size / 4u; step >= 1u; step /= 2u)
			compareExchange(r, step, step);
	}
}

template <uint32_t E>
__device__ __forceinline__ void storeEntries(const uint32_t (&r)[E], uint32_t* a)
{
	#pragma unroll
	for (uint32_t e = 0u; e < E; ++e)
		a[E * threadIdx.x + e] = r[e];
	__syncthreads();
}

template <uint32_t E>
__device__ __forceinline__ void compareExchangeWarps(uint32_t (&r)[E], uint32_t* a, const uint32_t flip)
{
	storeEntries(r, a);
	const uint32_t first = E * threadIdx.x, partner = first ^ (flip & ~(E - 1u));
	const bool mirrored = (flip & 1u) != 0u;
	#pragma unroll
	for (uint32_t e = 0u; e < E; ++e)
		r[e] = minOrMax(r[e], mirrored ? a[partner + E - 1u - e] : a[partner + e], (first ^ flip) < first);
	__syncthreads();
}

// Entries past n hold the largest value: a warp that starts beyond n has nothing to sort.
template <uint32_t THREADS, uint32_t E>
__device__ __forceinline__ void sortEntries(uint32_t (&r)[E], uint32_t* a, const uint32_t n)
{
	const bool idle = THREADS > 32u && __all_sync(kFullMask, E * threadIdx.x >= n);
	if (!idle)
		bitonicSortWarp(r);
	for (uint32_t size = 64u * E; size <= THREADS * E && size / 2u < n; size *= 2u)
	{
		compareExchangeWarps(r, a, size - 1u);
		for (uint32_t step = size / 4u; step >= 32u * E; step /= 2u)
			compareExchangeWarps(r, a, step);
		if (!idle)
		{
			#pragma unroll
			for (uint32_t step = 16u * E; step >= 1u; step /= 2u)
				compareExchange(r, step, step);
		}
	}
	storeEntries(r, a);
}

struct TilePairs
{
	const uint64_t* pairs;
	uint32_t tile_cap, room, deep;
	__device__ __forceinline__ uint64_t operator[](const uint32_t i) const
	{
		return pairs[(i < tile_cap ? room : deep) + i];
	}
};
__device__ __forceinline__ TilePairs tilePairs(const TileRooms& rooms, const uint32_t* deep_first, const uint32_t tile,
	const uint32_t n)
{
	return {evictFirst(rooms.pairs), rooms.tile_cap, tile * rooms.tile_cap, n > rooms.tile_cap ? deep_first[tile] : 0u};
}

__device__ __forceinline__ void writeOrder(const uint32_t* a, const uint32_t n, const uint32_t slot_bits,
	const TilePairs pairs, const TileRooms& rooms, uint32_t* __restrict__ point_list)
{
	const uint32_t slot_mask = (1u << slot_bits) - 1u;
	for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
	{
		const uint32_t e = a[i], key = e >> slot_bits;
		const uint64_t pair = pairs[e & slot_mask];
		uint32_t at = i;
		const bool tied_before = i > 0u && a[i - 1u] >> slot_bits == key;
		const bool tied_after = i + 1u < n && a[i + 1u] >> slot_bits == key;
		if (tied_before || tied_after)
		{
			uint32_t j = i;
			while (j > 0u && a[j - 1u] >> slot_bits == key) --j;
			at = j;
			for (; j < n && a[j] >> slot_bits == key; ++j)
				at += pairs[a[j] & slot_mask] < pair;
		}
		point_list[at] = rooms.splatOf((uint32_t)pair);
	}
}

template <uint32_t E = 1u>
__device__ __forceinline__ void sortTile(const TilePairs& pairs, const uint32_t n, uint32_t* a)
{
	if constexpr (E * kSortThreads < kSortCap)
		if (n > E * kSortThreads)
			return sortTile<2u * E>(pairs, n, a);
	uint32_t r[E];
	// The threads of a warp read adjacent pairs together.
	#pragma unroll
	for (uint32_t e = 0u; e < E; ++e)
	{
		const uint32_t i = kSortThreads * e + threadIdx.x;
		r[e] = i < n ? (uint32_t)(pairs[i] >> 32) >> kSortSlotBits << kSortSlotBits | i : 0xffffffffu;
	}
	sortEntries<kSortThreads>(r, a, n);
}

__global__ void __launch_bounds__(kSortThreads) sortTilesCUDA(const TileRooms rooms,
	const uint32_t* __restrict__ deep_first, const uint2* __restrict__ ranges, uint32_t* __restrict__ point_list)
{
	__shared__ uint32_t s_entries[kSortCap];
	const uint32_t tile = blockIdx.x;
	const uint2 range = ranges[tile];
	const uint32_t n = range.y - range.x;
	if (n == 0u || n > kSortCap || neededPairs(rooms.counts) > rooms.pair_cap)
		return;
	const TilePairs pairs = tilePairs(rooms, deep_first, tile, n);
	sortTile(pairs, n, s_entries);
	writeOrder(s_entries, n, kSortSlotBits, pairs, rooms, point_list + range.x);
}

constexpr uint32_t kLongEntries = kLongSortCap / kLongSortThreads;
constexpr uint32_t kCutBits = 10u, kCutBins = 1u << kCutBits, kCutBinsPerThread = kCutBins / kLongSortThreads;
__shared__ uint32_t s_bin, s_before, s_count;

struct Cut { uint64_t pair; uint32_t rank; };

__device__ Cut cutBefore(const uint32_t target, const TilePairs pairs, const uint32_t n, const uint32_t near_key,
	uint32_t bits, uint32_t* bins)
{
	using BlockScan = cub::BlockScan<uint32_t, kLongSortThreads>;
	__shared__ typename BlockScan::TempStorage s_scan;
	const uint32_t k = threadIdx.x;
	Cut cut = {uint64_t(near_key) << 32, 0u};
	do
	{
		bits = max(bits, kCutBits) - kCutBits;
		for (uint32_t b = k; b < kCutBins; b += kLongSortThreads)
			bins[b] = 0u;
		__syncthreads();
		for (uint32_t i = k; i < n; i += kLongSortThreads)
		{
			const uint64_t bin = (pairs[i] - cut.pair) >> bits;  // A pair before the cut wraps round to a large number.
			if (bin < kCutBins)
				atomicAdd(bins + (uint32_t)bin, 1u);
		}
		__syncthreads();
		uint32_t sum = 0u, before, all;
		#pragma unroll
		for (uint32_t b = 0u; b < kCutBinsPerThread; ++b)
			sum += bins[k * kCutBinsPerThread + b];
		BlockScan(s_scan).ExclusiveSum(sum, before, all);
		before += cut.rank;
		#pragma unroll
		for (uint32_t b = 0u; b < kCutBinsPerThread; ++b)
		{
			const uint32_t bin = k * kCutBinsPerThread + b, count = bins[bin];
			if (target - before < count)
			{
				s_bin = bin;
				s_before = before;
				s_count = count;
			}
			before += count;
		}
		__syncthreads();
		cut.pair += uint64_t(s_bin) << bits;
		cut.rank = s_before;
	} while (s_count > kLongSortCap - kLongSortPart);
	return cut;
}

template <uint32_t E>
__device__ __forceinline__ void sortLongEntries(uint32_t* a, const uint32_t n, const bool whole,
	const uint32_t near_key, const uint32_t drop, const uint32_t slot_bits)
{
	uint32_t r[E];
	#pragma unroll
	for (uint32_t e = 0u; e < E; ++e)
	{
		const uint32_t j = E * threadIdx.x + e;
		r[e] = j >= n ? 0xffffffffu : whole ? (a[j] - near_key) >> drop << slot_bits | j : a[j];
	}
	sortEntries<kLongSortThreads>(r, a, n);
}

// Keys are relative to the nearest one of the tile or part and may lose low bits: writeOrder ranks by the pair.
__global__ void __launch_bounds__(kLongSortThreads) sortLongTilesCUDA(const TileRooms rooms,
	const uint32_t* __restrict__ deep_first, const uint32_t* __restrict__ long_tiles, const uint2* __restrict__ ranges,
	uint32_t* __restrict__ point_list)
{
	__shared__ uint32_t s_entries[kLongSortCap];
	__shared__ uint32_t s_near, s_far, s_taken;
	const uint32_t k = threadIdx.x;
	if (neededPairs(rooms.counts) > rooms.pair_cap)
		return;
	for (uint32_t i = blockIdx.x; i < rooms.counts[kLongTiles]; i += gridDim.x)
	{
		const uint32_t tile = long_tiles[i];
		const uint2 range = ranges[tile];
		uint32_t n = range.y - range.x, first_out = range.x;
		const TilePairs pairs = tilePairs(rooms, deep_first, tile, n);
		const bool whole = n <= kLongSortCap;
		if (k == 0u)
		{
			s_near = 0xffffffffu;
			s_far = 0u;
			s_taken = 0u;
		}
		__syncthreads();
		uint32_t near_key = 0xffffffffu, far_key = 0u;
		for (uint32_t e = k; e < n; e += kLongSortThreads)
		{
			const uint32_t key = (uint32_t)(pairs[e] >> 32);
			if (whole)
				s_entries[e] = key;
			near_key = min(near_key, key);
			far_key = max(far_key, key);
		}
		atomicMin(&s_near, near_key);
		atomicMax(&s_far, far_key);
		__syncthreads();
		near_key = s_near;
		far_key = s_far;
		const uint32_t slot_bits = bitWidth(n);
		uint32_t drop = droppedBits(near_key, far_key, slot_bits);
		if (!whole)
		{
			uint32_t part = 0u;
			while (part < i && long_tiles[i - part - 1u] == tile) ++part;
			const uint32_t first = part * kLongSortPart;
			const uint32_t bits = 32u + bitWidth(far_key - near_key);
			Cut begin = {uint64_t(near_key) << 32, 0u}, end = {~uint64_t(0), n};
			if (first != 0u)
				begin = cutBefore(first, pairs, n, near_key, bits, s_entries);
			if (first + kLongSortPart < n)
				end = cutBefore(first + kLongSortPart, pairs, n, near_key, bits, s_entries);
			near_key = (uint32_t)(begin.pair >> 32);
			far_key = min(far_key, (uint32_t)(end.pair >> 32));
			drop = droppedBits(near_key, far_key, slot_bits);
			for (uint32_t e = k; e < n; e += kLongSortThreads)
			{
				const uint64_t pair = pairs[e];
				if (pair >= begin.pair && pair < end.pair)
					s_entries[atomicAdd(&s_taken, 1u)] = ((uint32_t)(pair >> 32) - near_key) >> drop << slot_bits | e;
			}
			__syncthreads();
			first_out += begin.rank;
			n = end.rank - begin.rank;
		}
		if (n <= kLongSortCap / 2u)
			sortLongEntries<kLongEntries / 2u>(s_entries, n, whole, near_key, drop, slot_bits);
		else
			sortLongEntries<kLongEntries>(s_entries, n, whole, near_key, drop, slot_bits);
		writeOrder(s_entries, n, slot_bits, pairs, rooms, point_list + first_out);
		__syncthreads();
	}
}

__global__ void __launch_bounds__(kLengthBins) tileScheduleScatterCUDA(const uint32_t num_tiles,
	const uint2* __restrict__ ranges, uint32_t* __restrict__ plan_sums, uint32_t* __restrict__ tile_order)
{
	using BlockScan = cub::BlockScan<unsigned int, kLengthBins>;
	__shared__ typename BlockScan::TempStorage s_scan;
	__shared__ unsigned int s_bins[kLengthBins], s_first[kLengthBins];
	const uint32_t k = threadIdx.x, from_deepest = kLengthBins - 1u - k;
	s_bins[k] = 0u;
	unsigned int before_bin;
	BlockScan(s_scan).ExclusiveSum(plan_sums[from_deepest], before_bin);
	const uint32_t tile = blockIdx.x * kLengthBins + k;
	const bool valid = tile < num_tiles;
	const unsigned int bin = valid ? binOf(ranges[tile].y - ranges[tile].x) : 0u;
	__syncthreads();
	const unsigned int rank = valid ? atomicAdd(&s_bins[bin], 1u) : 0u;
	__syncthreads();
	const unsigned int in_bin = s_bins[from_deepest];
	s_first[from_deepest] = before_bin + (in_bin > 0u ? atomicAdd(plan_sums + kLengthBins + from_deepest, in_bin) : 0u);
	__syncthreads();
	if (valid)
		tile_order[s_first[bin] + rank] = tile;
}

__device__ __forceinline__ void publishPairCount(const ReadbackSlot& rb, const uint32_t* counts, const bool overflow)
{
	*rb.mapped_count = make_uint2(neededPairs(counts), counts[kVisible]);
	if (rb.overflow_flag != nullptr && overflow)
		*rb.overflow_flag = 1u;
	__threadfence_system();
	*reinterpret_cast<volatile unsigned int*>(rb.mapped_ready) = rb.ready_seq;
}

__device__ __forceinline__ void claimTileSplits(BucketStatus* status, uint2* tile_split_list, const uint32_t tile,
	const uint32_t n)
{
	const uint32_t first_split = atomicAdd(&status->tile_split_count, n);
	for (uint32_t p = 0u; p < n; ++p)
		tile_split_list[first_split + p] = {tile, p};
}

__global__ void __launch_bounds__(kPlanChunk) countTileBucketsCUDA(const TileRooms rooms, const uint32_t num_tiles,
	const uint32_t splat_cap, const uint2* __restrict__ ranges, const uint32_t* __restrict__ plan_sums,
	uint32_t* __restrict__ bucket_offsets, BucketStatus* __restrict__ bucket_status, const ImageTileSplitRule rule,
	uint2* __restrict__ tile_split_list, const ReadbackSlot readback, const __grid_constant__ ClearLaunch clear)
{
	using BlockScan = cub::BlockScan<uint32_t, kPlanChunk>;
	__shared__ typename BlockScan::TempStorage scan_storage;
	__shared__ uint32_t s_before;
	const uint32_t k = threadIdx.x, chunk = blockIdx.x, tile = chunk * kPlanChunk + k;
	const uint32_t tile_split_len = tileSplitLength(rooms.counts[kPairs], rule.pairs_per_tile_split);
	const int bucket_shift = tileBucketShift(rooms.counts[kPairs], rule.light_pairs, rule.heavy_pairs);
	const bool overflow = neededPairs(rooms.counts) > rooms.pair_cap || rooms.counts[kVisible] > splat_cap;
	if (tile == 0u)
	{
		bucket_status->tile_split_len = tile_split_len;
		bucket_status->bucket_shift = bucket_shift;
		bucket_status->overflow = overflow;
		publishPairCount(readback, rooms.counts, overflow);
		if (clear.node != nullptr)
			startSized(clear, overflow ? 0u : blocksFor(rooms.counts[kVisible], kZeroBlockSplats));
	}
	if (k == 0u)
		s_before = 0u;
	const uint32_t count = tile < num_tiles ? ranges[tile].y - ranges[tile].x : 0u;
	__syncthreads();
	uint32_t before = 0u;
	for (uint32_t c = k; c < chunk; c += kPlanChunk)
		before += plan_sums[chunkAt(c) + bucket_shift - kMinBucketShift];
	if (before != 0u)
		atomicAdd(&s_before, before);
	const uint32_t mine = bucketsOf(count, bucket_shift);
	uint32_t bucket_run;
	BlockScan(scan_storage).ExclusiveSum(mine, bucket_run);
	__syncthreads();
	if (tile < num_tiles)
		bucket_offsets[tile] = s_before + bucket_run;
	if (const uint32_t n = tileSplitCount(count, tile_split_len); n != 0u && !overflow)
		claimTileSplits(bucket_status, tile_split_list, tile, n);
}

__global__ void __launch_bounds__(kClearThreads) clearCountsCUDA(uint32_t* __restrict__ counts, const uint32_t words)
{
	if (const uint32_t w = blockIdx.x * kClearThreads + threadIdx.x; w < words)
		counts[w] = 0u;
}

void CudaRasterizer::recordTilePlaces(launch_graph::List& list, const BinningState& binning,
	const ImageState& image, int num_tiles)
{
	list.add(placeTilesCUDA, dim3(blocksFor(num_tiles, kPlanChunk)), dim3(kPlanChunk), 0u, binning,
		(uint32_t)num_tiles, binning.deep_first, binning.long_tiles, image.ranges, binning.plan_sums,
		image.bucket_status);
	list.add(placeSpilledPairsCUDA, dim3(multiprocessorCount()), dim3(kSpillThreads), 0u, binning, binning.deep_first);
}

void CudaRasterizer::recordLongTileSorts(launch_graph::List& list, const BinningState& binning, const ImageState& image)
{
	static const int long_blocks = [] {
		// With less shared memory than the short sort takes, it would hold that one back until its SMs are empty.
		requireCuda(cudaFuncSetAttribute(sortLongTilesCUDA, cudaFuncAttributePreferredSharedMemoryCarveout,
			cudaSharedmemCarveoutMaxShared), "long tile sort shared memory");
		return residentGrid(sortLongTilesCUDA, kLongSortThreads, "long tile sort occupancy");
	}();
	list.add(sortLongTilesCUDA, dim3(long_blocks), dim3(kLongSortThreads), 0u, binning, binning.deep_first,
		binning.long_tiles, image.ranges, binning.point_list);
}

void CudaRasterizer::recordTileSorts(launch_graph::List& list, const BinningState& binning,
	const ImageState& image, int num_tiles)
{
	list.add(sortTilesCUDA, dim3(num_tiles), dim3(kSortThreads), 0u, binning, binning.deep_first, image.ranges,
		binning.point_list);
}

void CudaRasterizer::recordBucketOffsets(launch_graph::List& list, const BinningState& binning,
	const ImageState& image, unsigned int splat_cap, int num_tiles, const ImageTileSplitRule& rule,
	uint2* tile_split_list, const ReadbackSlot& readback)
{
	list.add(countTileBucketsCUDA, dim3(blocksFor(num_tiles, kPlanChunk)), dim3(kPlanChunk), 0u, binning,
		(uint32_t)num_tiles, splat_cap, image.ranges, binning.plan_sums, image.bucket_offsets, image.bucket_status,
		rule, tile_split_list, readback, ClearLaunch{});
}

void CudaRasterizer::recordClearCounts(launch_graph::List& list, const BinningState& binning, int num_tiles)
{
	const auto words = (uint32_t)(binning.tile_count + num_tiles - binning.counts);
	list.add(clearCountsCUDA, dim3(blocksFor(words, kClearThreads)), dim3(kClearThreads), 0u, binning.counts, words);
}

void CudaRasterizer::recordTileSchedule(launch_graph::List& list, const BinningState& binning,
	const ImageState& image, int num_tiles)
{
	list.add(tileScheduleScatterCUDA, dim3(blocksFor(num_tiles, kLengthBins)), dim3(kLengthBins), 0u,
		(uint32_t)num_tiles, image.ranges, binning.plan_sums, image.tile_order);
}

void CudaRasterizer::loadTrainingKernels()
{
	loadKernels("rasterizer kernel load", placeTilesCUDA, placeSpilledPairsCUDA, sortLongTilesCUDA, sortTilesCUDA,
		tileScheduleScatterCUDA, countTileBucketsCUDA, clearCountsCUDA);
}
