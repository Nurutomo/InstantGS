#include "training/radix_sort.h"
#include <algorithm>
#include <cuda_runtime.h>
#include <cub/agent/agent_radix_sort_histogram.cuh>
#include <cub/agent/agent_radix_sort_onesweep.cuh>
#include "common/cuda.cuh"

namespace radix_sort {

using KeyT = uint64_t;
using OffsetT = int;
using AtomicOffsetT = int;
using PortionOffsetT = int;

constexpr int kRadixDigits = 1 << kRadixBits;
constexpr int kMaxPasses = (64 + kRadixBits - 1) / kRadixBits;
constexpr int kTileItems = 4096;

using HistogramPolicy = cub::AgentRadixSortHistogramPolicy<256, 16, 1, KeyT, kRadixBits>;
using HistogramAgent = cub::detail::radix_sort::AgentRadixSortHistogram<HistogramPolicy, false, KeyT, OffsetT>;

constexpr int kOnesweepBlockThreads = kRadixDigits;
struct FixedTileScaling
{
	enum { BLOCK_THREADS = kOnesweepBlockThreads, ITEMS_PER_THREAD = kTileItems / kOnesweepBlockThreads };
};
using OnesweepAgent = cub::detail::radix_sort::AgentRadixSortOnesweep<
	cub::AgentRadixSortOnesweepPolicy<kOnesweepBlockThreads, FixedTileScaling::ITEMS_PER_THREAD, KeyT, 1,
		cub::RADIX_RANK_MATCH_EARLY_COUNTS_ANY, cub::BLOCK_SCAN_RAKING_MEMOIZE, cub::RADIX_SORT_STORE_DIRECT,
		kRadixBits, FixedTileScaling>,
	false, KeyT, cub::NullType, OffsetT, PortionOffsetT>;
static_assert(kTileItems == OnesweepAgent::TILE_ITEMS && kTileItems == HistogramAgent::TILE_ITEMS, "one tile size");
constexpr int kHistogramBlockThreads = HistogramPolicy::BLOCK_THREADS;

constexpr int kHistogramWarps = kHistogramBlockThreads / 32;
constexpr int kHistogramDigitsPerLane = kRadixDigits / 32;
static_assert(kHistogramBlockThreads % 32 == 0 && kHistogramDigitsPerLane == 8,
	"the last-block prefix scan assumes 8-bit digits (8 digits per lane)");

__device__ __forceinline__ void histogramTwoTiles(HistogramAgent& agent, const OffsetT n,
	HistogramAgent::bit_ordered_type (&keys)[2][HistogramAgent::ITEMS_PER_THREAD])
{
	agent.Init();
	__syncthreads();
	const OffsetT stride = (OffsetT)HistogramAgent::TILE_ITEMS * (OffsetT)gridDim.x;
	for (OffsetT offset = (OffsetT)blockIdx.x * HistogramAgent::TILE_ITEMS; offset < n; offset += stride)
	{
		const bool next = offset + stride < n;
		if (next)
			agent.LoadTileKeys(offset + stride, keys[1]);
		agent.AccumulateSharedHistograms(offset, keys[0]);
		if (next)
		{
			#pragma unroll
			for (int u = 0; u < HistogramAgent::ITEMS_PER_THREAD; ++u)
				keys[0][u] = keys[1][u];
		}
	}
	__syncthreads();
	agent.AccumulateGlobalHistograms();
	__syncthreads();
}

__device__ __forceinline__ void prefixSumBins(OffsetT* d_bins, const int num_passes)
{
	const int lane = threadIdx.x & 31;
	for (int pass = threadIdx.x >> 5; pass < num_passes; pass += kHistogramWarps)
	{
		OffsetT* const bins = d_bins + pass * kRadixDigits + kHistogramDigitsPerLane * lane;
		OffsetT counts[kHistogramDigitsPerLane], total = 0;
		#pragma unroll
		for (int d = 0; d < kHistogramDigitsPerLane; ++d)
			total += counts[d] = __ldcg(bins + d);
		OffsetT run = warpInclusiveSum(total, lane) - total;
		#pragma unroll
		for (int d = 0; d < kHistogramDigitsPerLane; ++d)
		{
			bins[d] = run;
			run += counts[d];
		}
	}
}

__global__ void __launch_bounds__(kHistogramBlockThreads)
histogramKernel(OffsetT* d_bins, const KeyT* d_keys, const unsigned int* d_count, unsigned int cap,
	int begin_bit, int end_bit, unsigned int* d_done, int num_passes, AtomicOffsetT* d_lookback,
	unsigned int lookback_stride)
{
	__shared__ HistogramAgent::TempStorage temp;
	__shared__ bool last_block;
	const OffsetT n = (OffsetT)min(*d_count, cap);
	HistogramAgent agent(temp, d_bins, d_keys, n, begin_bit, end_bit);
	HistogramAgent::bit_ordered_type keys[2][HistogramAgent::ITEMS_PER_THREAD];
	if ((OffsetT)blockIdx.x * HistogramAgent::TILE_ITEMS < n)
		agent.LoadTileKeys((OffsetT)blockIdx.x * HistogramAgent::TILE_ITEMS, keys[0]);
	const unsigned int rows = ((unsigned int)n + kTileItems - 1u) / kTileItems;
	for (int pass = 0; pass < num_passes; ++pass)
	{
		AtomicOffsetT* const row = d_lookback + (size_t)pass * lookback_stride;
		for (unsigned int i = blockIdx.x * kHistogramBlockThreads + threadIdx.x; i < rows * kRadixDigits;
				i += gridDim.x * kHistogramBlockThreads)
			row[i] = 0;
	}
	histogramTwoTiles(agent, n, keys);
	__threadfence();
	__syncthreads();
	if (threadIdx.x == 0)
		last_block = atomicAdd(d_done, 1u) == gridDim.x - 1u;
	__syncthreads();
	if (!last_block)
		return;
	__threadfence();
	prefixSumBins(d_bins, num_passes);
}

struct PartialCounts
{
	OnesweepAgent& agent;
	int (&bins)[OnesweepAgent::BINS_PER_THREAD];
	__device__ __forceinline__ void operator()(int (&other_bins)[OnesweepAgent::BINS_PER_THREAD])
	{
		#pragma unroll
		for (int u = 0; u < OnesweepAgent::BINS_PER_THREAD; ++u)
			bins[u] = other_bins[u];
		agent.LookbackPartial(bins);
	}
};

constexpr int kLookbackWindow = 4;
__device__ __forceinline__ void lookbackGlobal(OnesweepAgent& agent, int (&bins)[OnesweepAgent::BINS_PER_THREAD])
{
	#pragma unroll
	for (int u = 0; u < OnesweepAgent::BINS_PER_THREAD; ++u)
	{
		const int bin = agent.ThreadBin(u);
		int inc_sum = bins[u];
		bool done = agent.block_idx == 0;
		for (int j = agent.block_idx - 1; !done; j -= kLookbackWindow)
		{
			int value[kLookbackWindow];
			#pragma unroll
			for (int w = 0; w < kLookbackWindow; ++w)
				value[w] = j - w >= 0
					? cub::ThreadLoad<cub::LOAD_VOLATILE>(agent.d_lookback + (j - w) * kRadixDigits + bin) : 0;
			#pragma unroll
			for (int w = 0; w < kLookbackWindow; ++w)
			{
				if (done)
					continue;
				int v = value[w];
				while ((v & OnesweepAgent::LOOKBACK_KIND_MASK) == 0)
				{
					__threadfence_block();
					v = cub::ThreadLoad<cub::LOAD_VOLATILE>(agent.d_lookback + (j - w) * kRadixDigits + bin);
				}
				inc_sum += v & OnesweepAgent::LOOKBACK_VALUE_MASK;
				done = (v & OnesweepAgent::LOOKBACK_GLOBAL_MASK) != 0 || j - w == 0;
			}
		}
		cub::ThreadStore<cub::STORE_VOLATILE>(agent.d_lookback + agent.block_idx * kRadixDigits + bin,
			inc_sum | (int)OnesweepAgent::LOOKBACK_GLOBAL_MASK);
		agent.s.global_offsets[bin] += inc_sum - bins[u];
	}
}

__device__ __forceinline__ void processTile(OnesweepAgent& agent)
{
	constexpr int ITEMS = OnesweepAgent::ITEMS_PER_THREAD;
	constexpr int BINS = OnesweepAgent::BINS_PER_THREAD;

	OnesweepAgent::bit_ordered_type keys[ITEMS];
	agent.LoadKeys(agent.block_idx * OnesweepAgent::TILE_ITEMS, keys);

	int bins[BINS];
	int ranks[ITEMS];
	int exclusive_digit_prefix[BINS];
	OnesweepAgent::BlockRadixRankT(agent.s.rank_temp_storage).RankKeys(
		keys, ranks, agent.digit_extractor(), exclusive_digit_prefix, PartialCounts{agent, bins});
	__syncthreads();
	agent.ScatterKeysShared(keys, ranks);
	agent.LoadBinsToOffsetsGlobal(exclusive_digit_prefix);
	lookbackGlobal(agent, bins);
	__syncthreads();
	agent.ScatterKeysGlobal();
}

__global__ void __launch_bounds__(kOnesweepBlockThreads)
onesweepKernel(AtomicOffsetT* d_lookback, const OffsetT* d_bins_in, KeyT* d_keys_out, const KeyT* d_keys_in,
	const unsigned int* d_count, unsigned int cap, int current_bit, int num_bits)
{
	__shared__ OnesweepAgent::TempStorage temp;
	__shared__ AtomicOffsetT tile_slot;
	if (threadIdx.x == 0)
		tile_slot = (AtomicOffsetT)blockIdx.x;
	const PortionOffsetT n = (PortionOffsetT)min(*d_count, cap);
	for (;;)
	{
		OnesweepAgent agent(temp, d_lookback, &tile_slot, nullptr, d_bins_in, d_keys_out, d_keys_in,
			nullptr, nullptr, n, current_bit, num_bits);
		if ((int64_t)agent.block_idx * OnesweepAgent::TILE_ITEMS >= n)
			break;
		processTile(agent);
		__syncthreads();
		if (threadIdx.x == 0)
			tile_slot = agent.block_idx + (AtomicOffsetT)gridDim.x;
	}
}

// All blocks must run at once: a tile waits for the ones before it, which a block not yet started may hold.
static int onesweepGrid()
{
	static const int grid = residentGrid(onesweepKernel, kOnesweepBlockThreads, "radix sort occupancy");
	return grid;
}

static size_t onesweepBlocks(unsigned int cap) { return ((size_t)cap + kTileItems - 1) / kTileItems; }

constexpr size_t kDone = kMaxPasses * kRadixDigits, kLookback = kDone + kScratchAlignment / sizeof(int);
static size_t lookbackWords(unsigned int cap) { return onesweepBlocks(cap) * kRadixDigits; }

size_t tempBytes(unsigned int cap, int num_passes)
{
	return sizeof(int) * (kLookback + num_passes * lookbackWords(cap));
}

void sortKeys(void* d_temp, const KeyT* d_keys_in, KeyT* d_keys_out, KeyT* d_keys_spare,
	unsigned int cap, const unsigned int* d_count, int begin_bit, int end_bit, cudaStream_t stream)
{
	const int num_passes = passes(begin_bit, end_bit);
	int* const d_bins = static_cast<int*>(d_temp);
	int* const d_lookback = d_bins + kLookback;
	requireCuda(cudaMemsetAsync(d_bins, 0, sizeof(int) * kLookback, stream), "device-count sort clear");
	const size_t blocks = onesweepBlocks(cap);
	const auto grid = [&](int most) { return dim3(std::min<size_t>(blocks, most)); };

	launch_graph::launchKernel(stream, histogramKernel, grid(multiprocessorCount()), dim3(kHistogramBlockThreads), 0u,
		d_bins, d_keys_in, d_count, cap, begin_bit, end_bit, reinterpret_cast<unsigned int*>(d_bins + kDone),
		num_passes, d_lookback, (unsigned int)lookbackWords(cap));

	const KeyT* kin = d_keys_in;
	for (int pass = 0, bit = begin_bit; bit < end_bit; bit += kRadixBits, ++pass)
	{
		const int num_bits = std::min(end_bit - bit, kRadixBits);
		const bool to_out = (((num_passes - 1 - pass) % 2) == 0);
		KeyT* kout = to_out ? d_keys_out : d_keys_spare;
		launch_graph::launchKernel(stream, onesweepKernel, grid(onesweepGrid()), dim3(kOnesweepBlockThreads), 0u,
			d_lookback + pass * lookbackWords(cap), d_bins + pass * kRadixDigits, kout, kin, d_count, cap, bit,
			num_bits);
		kin = kout;
	}
}

void loadSortKeysKernels()
{
	loadKernels("radix sort kernel load", histogramKernel, onesweepKernel);
}
}
