#include "rasterizer/buffers.h"
#include <algorithm>

namespace CudaRasterizer
{
GeometryState GeometryState::fromChunk(std::uintptr_t& cursor, size_t P, size_t splats)
{
	GeometryState geom;
	obtain(cursor, geom.clamped_bits, visibilityWords(P) + kMaxBatchViews);
	obtain(cursor, geom.visibility_slots, visibilityWords(P) + kMaxBatchViews);
	obtain(cursor, geom.means2D_conic_opacity, splats);
	obtain(cursor, geom.rgb_opacity, splats);
	return geom;
}

ImageState ImageState::fromChunk(std::uintptr_t& cursor, size_t N, size_t num_tiles)
{
	ImageState img{};
	obtain(cursor, img.n_contrib, N);
	obtain(cursor, img.ranges, num_tiles);
	obtain(cursor, img.bucket_offsets, num_tiles);
	obtain(cursor, img.bucket_status, 1);
	obtain(cursor, img.tile_order, num_tiles);
	return img;
}

size_t requiredSampleStateBytes(bool training, unsigned int cap, int num_tiles)
{
	return required<SampleState>(training, cap, num_tiles) + required<FORWARD::TileSplit>();
}

SampleState SampleState::fromChunk(std::uintptr_t& cursor, bool training, unsigned int cap, int num_tiles)
{
	SampleState sample;
	sample.bucket_cap = bucketCapacity(cap, imageTileSplitRule(multiprocessorCount(), num_tiles), num_tiles);
	sample.tile_cap = tileCapacity(kRoomsPerPlannedPair * cap, num_tiles);
	const size_t buckets = training ? sample.bucket_cap : 0;
	const size_t pairs = (size_t)sample.tile_cap * num_tiles + cap / kPairsPerSpilled;
	obtain(cursor, sample.live_buckets, training ? buckets + kPartialBins * num_tiles : 0);
	static_assert(sizeof(uint2) == sizeof(uint64_t), "the pairs share this memory");
	obtain(cursor, sample.sampled_T_ar, std::max(buckets * BLOCK_SIZE, pairs));
	return sample;
}

BinningState BinningState::fromChunk(std::uintptr_t& cursor, size_t cap, size_t num_tiles)
{
	BinningState binning;
	obtain(cursor, binning.counts, kPairCounts);
	obtain(cursor, binning.plan_sums, chunkAt(blocksFor(num_tiles, kPlanChunk)));
	obtain(cursor, binning.tile_count, num_tiles);
	obtain(cursor, binning.point_list, cap);
	static_assert(sizeof(uint4) <= kPairsPerSpilled * sizeof(uint32_t), "the spilled pairs share this memory");
	binning.spill = reinterpret_cast<uint4*>(binning.point_list);
	obtain(cursor, binning.deep_first, num_tiles);
	obtain(cursor, binning.long_tiles, longTileCapacity(cap, num_tiles));
	obtain(cursor, binning.large_splat_list, largeSplatCapacity(cap));
	binning.pair_cap = (uint32_t)cap;
	binning.large_cap = (uint32_t)largeSplatCapacity(cap);
	return binning;
}
}

FORWARD::TileSplit FORWARD::TileSplit::fromChunk(std::uintptr_t& cursor)
{
	using CudaRasterizer::obtain;
	TileSplit tile_split;
	tile_split.cap = (uint32_t)tileSplitPartCapacity(kTileSplitPairsCoefficient * multiprocessorCount());
	const size_t pixels = (size_t)tile_split.cap * BLOCK_SIZE;
	obtain(cursor, tile_split.tile_split_list, tile_split.cap);
	obtain(cursor, tile_split.pixels.tile_split_local_T, pixels);
	obtain(cursor, tile_split.pixels.tile_split_exit, pixels);
	obtain(cursor, tile_split.pixels.tile_split_last, pixels);
	return tile_split;
}
