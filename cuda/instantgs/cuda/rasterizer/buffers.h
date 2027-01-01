#pragma once

#include "rasterizer/kernels.h"

namespace CudaRasterizer
{
	constexpr std::size_t kChunkAlign = 128;
	static_assert(kChunkAlign % alignof(uint4) == 0, "chunk regions support vector fills");

	template <typename T>
	static void obtain(std::uintptr_t& cursor, T*& array, std::size_t count)
	{
		cursor = (cursor + kChunkAlign - 1) & ~(kChunkAlign - 1);
		array = reinterpret_cast<T*>(cursor);
		cursor += count * sizeof(T);
	}

	struct GeometryState
	{
		uint4* clamped_bits;
		Mean2DConicOpacity* means2D_conic_opacity;
		RGBOpacity* rgb_opacity;
		uint2* visibility_slots;

		static GeometryState fromChunk(std::uintptr_t& cursor, size_t P, size_t splats);
	};

	struct ImageState
	{
		uint32_t *bucket_offsets;
		BucketStatus* bucket_status;

		uint2* ranges;
		uint32_t* n_contrib;

		uint32_t* tile_order;

		static ImageState fromChunk(std::uintptr_t& cursor, size_t N, size_t num_tiles);
	};

	struct BinningState : TileRooms
	{
		uint32_t* plan_sums;
		uint32_t* point_list;
		uint32_t* deep_first;
		uint32_t* long_tiles;

		static BinningState fromChunk(std::uintptr_t& cursor, size_t cap, size_t num_tiles);
	};

	struct SampleState
	{
		uint2 *live_buckets;
		// The pairs lie here until the tiles are sorted.
		uint2 *sampled_T_ar;
		uint32_t bucket_cap, tile_cap;

		static SampleState fromChunk(std::uintptr_t& cursor, bool training, unsigned int cap, int num_tiles);
	};

	struct Rasterizer::ForwardResult
	{
		Cameras cams;
		GaussianInputs scene;
		GeometryState geometry;
		BinningState binning;
		FORWARD::RenderInput input;
		int max_bucket_shift;
		int pair_slot;
		int buckets_record;
		int render_record;
	};

	template <typename T, typename... Sizes>
	size_t required(Sizes... sizes)
	{
		std::uintptr_t end = 0;
		T::fromChunk(end, sizes...);
		return end + kChunkAlign;
	}
}
