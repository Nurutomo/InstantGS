#pragma once

#include <cuda_runtime.h>
#include "common/capacity.h"
#include "common/constants.h"
#include "common/launch_graph.h"
#include "rasterizer/rasterizer.h"
#include "training/adam.h"

namespace CudaRasterizer
{
	struct BinningState;
	struct ImageState;
}

constexpr int kZeroBlockSplats = 128;

enum PairCount : unsigned int { kPairs, kDeepPairs, kSpilledPairs, kLargeParts, kLongTiles, kVisible, kViewVisible,
	kPairCounts = kViewVisible + kMaxBatchViews };

struct TileRooms
{
	uint32_t* counts;
	uint32_t* tile_count;
	uint64_t* pairs;
	uint4* spill;
	uint4* large_splat_list;
	uint32_t pair_cap, tile_cap, large_cap, splat_bits;
	__device__ __forceinline__ uint32_t splatOf(const uint32_t pair_low) const
	{
		return pair_low & ((1u << splat_bits) - 1u);
	}
};

using BackwardLaunch = launch_graph::SizedLaunch<192>;
using ClearLaunch = launch_graph::SizedLaunch<288>;

struct alignas(uint2) BucketStatus  // Read two words a load.
{
	uint32_t tile_split_count, render_work_counter, tile_split_len, bucket_shift;
	uint32_t overflow;
	uint32_t live_buckets;
	uint32_t bucket_lists[kBucketLists];  // Counts, then the first place of each in the work of backward.
};

struct LiveBuckets
{
	uint2* buckets;
	BucketStatus* status;
	uint32_t cap, tiles;
};

namespace FORWARD
{
	struct PreprocessOutput
	{
		Mean2DConicOpacity* means2D_conic_opacity;
		dim3 grid;
		RGBOpacity* rgb_opacity;
		uint2* visibility_slots;
		uint32_t splat_cap;
		bool entropy;
		TileRooms rooms;
		int depth_bits;
		uint4* clamped_bits;
	};

	void preprocess(
		const CudaRasterizer::Rasterizer::GaussianInputs& scene, const CudaRasterizer::ImageSettings& image,
		const CudaRasterizer::Cameras& cams, const PreprocessOutput& out, launch_graph::List& list);

	struct TileSplitPixels
	{
		__half* tile_split_local_T;
		uint2* tile_split_exit;
		uint32_t* tile_split_last;
	};

	struct TileSplit
	{
		uint2* tile_split_list;
		TileSplitPixels pixels;
		uint32_t cap;

		static TileSplit fromChunk(std::uintptr_t& cursor);
	};

	struct RenderInput
	{
		TileSplit tile_split;
		const uint2* ranges;
		const uint32_t* point_list;
		const uint32_t* bucket_offsets;
		LiveBuckets live_buckets;
		uint2* sampled_T_ar;
		int W, H;
		const Mean2DConicOpacity* means2D_conic_opacity;
		const RGBOpacity* rgb_opacity;
		uint32_t* n_contrib;
		float bg_color[3];
		void* out_color;
		const uint32_t* tile_order;
	};

	// Training stores FP16 pixel pairs; render stores CHW RGB8 or CHW FP16.
	void render(const Variant variant, const RenderInput& input, launch_graph::List& list);

	void loadTrainingKernels(int B);
	void loadRenderKernels();
}

struct ReadbackSlot
{
	uint2* mapped_count;
	unsigned int* mapped_ready;
	unsigned int ready_seq;
	unsigned int* overflow_flag;
};

namespace BACKWARD
{
	using CudaRasterizer::Rasterizer;

	void render(const Rasterizer::ForwardResult& drawn, const uint32_t* dL_dpixels_px2, const ProjectedGrads& grads,
		RenderVariant variant, uint32_t freq_transmittance_gate, int clear_record, launch_graph::List& list);

	void preprocessAndStep(const Rasterizer::ForwardResult& drawn, const ProjectedGrads& grads, const AdamStep& step,
		const unsigned int* overflow_flag, launch_graph::List& list);

	void loadTrainingKernels(int B, RenderVariant launched_variant);
	void loadStepKernels(int B);
}

namespace CudaRasterizer
{
	void recordTilePlaces(launch_graph::List& list, const BinningState& binning,
		const ImageState& image, int num_tiles);
	void recordLongTileSorts(launch_graph::List& list, const BinningState& binning, const ImageState& image);
	void recordTileSorts(launch_graph::List& list, const BinningState& binning, const ImageState& image, int num_tiles);
	void recordBucketOffsets(launch_graph::List& list, const BinningState& binning,
		const ImageState& image, unsigned int splat_cap, int num_tiles, const ImageTileSplitRule& rule,
		uint2* tile_split_list, const ReadbackSlot& readback);
	void recordClearCounts(launch_graph::List& list, const BinningState& binning, int num_tiles);
	void recordTileSchedule(launch_graph::List& list, const BinningState& binning, const ImageState& image,
		int num_tiles);
	void loadTrainingKernels();
}
