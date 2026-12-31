#include "rasterizer/kernels.h"
#include "common/cuda.cuh"
#include "common/quantization.cuh"
#include "rasterizer/projection.cuh"
#include "rasterizer/tile_walk.cuh"
#include <algorithm>
#include <cuda/atomic>
#include <type_traits>

using CudaRasterizer::BlockBounds;
using ForwardVariant = FORWARD::Variant;
using ShRestSource = const signed char*;
#include "rasterizer/sh_color.h"

__global__ void __launch_bounds__(kPreprocessThreads) blockBoundsCUDA(const int P,
	const float4* __restrict__ pos_opacity, const vec3* __restrict__ scales, BlockBounds* __restrict__ block_bounds)
{
	storeBlockBounds(block_bounds, (int)linearThreadIndex64(), P, pos_opacity, scales);
}

struct BlockLimits
{
	AxisLimits x, y;
};

struct PreprocessArgs : FORWARD::PreprocessOutput, CudaRasterizer::Rasterizer::GaussianInputs
{
	float depth_scale;
	float2 last_pixel;
	OffGridBounds off_grid;
	View cams[kMaxBatchViews];
	Divisor views;
	BlockLimits block_limits[kBlockBoundsViews];
};

// A warp's pairs are dealt anew, one a lane and round; a lane's splat is the last that starts at or before its pair.
__device__ __forceinline__ void emitPackedPairsWarp(const TileRooms& rooms, const TileWalk& w, const uint2 own,
	const dim3 grid)
{
	constexpr int kRounds = 2;
	constexpr uint32_t kNoTile = 0xffffffffu;
	__shared__ uint4 s_walk[kPreprocessThreads], s_pair[kPreprocessThreads];
	const uint32_t lane = threadIdx.x & 31u, warp_first = threadIdx.x & ~31u;
	const uint32_t count = __popcll(w.mask);
	const uint32_t busy = __ballot_sync(kFullMask, count != 0u);
	if (busy == 0u)
		return;
	const uint32_t through = warpInclusiveSum(count, (int)lane), before = through - count;
	const uint32_t total = __shfl_sync(kFullMask, through, 31);
	if (count != 0u)
	{
		const uint32_t at = warp_first + __popc(busy & ((1u << lane) - 1u));
		s_walk[at] = make_uint4(w.first, (uint32_t)w.mask, (uint32_t)(w.mask >> 32), w.extent);
		s_pair[at] = make_uint4(own.x, own.y, before, 0u);
	}
	__syncwarp();
	for (uint32_t begin = 0u; begin < total; begin += 32u * kRounds)
	{
		uint32_t tiles[kRounds], sames[kRounds], slots[kRounds];
		uint2 values[kRounds];
		#pragma unroll
		for (int r = 0; r < kRounds; ++r)
		{
			const uint32_t round = begin + 32u * r, pair = round + lane;
			const uint32_t starts = __reduce_or_sync(kFullMask,
				count != 0u && before - round < 32u ? 1u << (before - round) : 0u);
			const uint32_t started = __popc(__ballot_sync(kFullMask, count != 0u && before < round));
			tiles[r] = kNoTile;
			if (pair < total)
			{
				const uint32_t at = warp_first + started + __popc(starts & ((2u << lane) - 1u)) - 1u;
				const uint4 walk = s_walk[at], from = s_pair[at];
				tiles[r] = walk.x + tileOfBit(nthBit({walk.y, walk.z}, pair - from.z), walk.w, grid.x);
				values[r] = {from.x, from.y};
			}
			sames[r] = __match_any_sync(kFullMask, tiles[r]);
			slots[r] = 0u;
			if (pair < total && lane == firstbitlow(sames[r]))
				slots[r] = atomicAdd(rooms.tile_count + tiles[r], (uint32_t)__popc(sames[r]));
		}
		#pragma unroll
		for (int r = 0; r < kRounds; ++r)
		{
			const uint32_t first = __shfl_sync(kFullMask, slots[r], firstbitlow(sames[r]));
			if (tiles[r] != kNoTile)
				storePair(rooms, tiles[r], first + __popc(sames[r] & ((1u << lane) - 1u)), values[r]);
		}
	}
}

__device__ __forceinline__ void queueLargeSplat(const TileRooms& rooms, const TileWalk& w, const uint2 pair,
	const uint32_t first_tile)
{
	const uint32_t first = atomicAdd(rooms.counts + kLargeParts, w.large_parts);
	for (uint32_t part = 0u; part < w.large_parts && first + part < rooms.large_cap; ++part)
		rooms.large_splat_list[first + part] = make_uint4(pair.x, pair.y, part << 16 | w.large_parts, first_tile);
}

struct ProjectedSplat
{
	Mean2DConicOpacity mean2D_conic_opacity;
	vec3 position;
};

// The step reads the parameters again. Behind a single view it still finds them in the cache, behind a batch not.
template <bool CAMERA_BATCH, typename T>
__device__ __forceinline__ T* evictFirstInBatch(T* p)
{
	return CAMERA_BATCH ? evictFirst(p) : p;
}

template <bool CAMERA_BATCH, bool SKIP_BLOCKS>
__device__ __forceinline__ bool preprocessGaussian(const PreprocessArgs& a, const int cam, const int idx,
	ProjectedSplat& o, TileWalk& walk)
{
	if (idx >= a.P)
		return false;
	const float* const view = a.cams[cam].matrix;
	const ViewIntrinsics& intrinsics = a.cams[cam].intrinsics;

	if constexpr (SKIP_BLOCKS)
	{
		const auto [centre, radius_scale] = a.block_bounds[idx / kExponentBlockGaussians];
		const auto& [x, y] = a.block_limits[cam];
		if (blockOffTileGrid(centre, __low2float(radius_scale), __high2float(radius_scale), view, x, y,
				a.off_grid.tmax_rotation))
			return false;
	}

	const float4 p0 = evictFirstInBatch<CAMERA_BATCH>(a.pos_opacity)[idx];
	const float3 p_orig = {p0.x, p0.y, p0.z};
	float3 p_view;
	if (!inFrontOfNearPlane(p_orig, view, p_view))
		return false;

	const float inv_z = rcpApprox(p_view.z);
	const float2 point_image = projectToPixel(p_view, inv_z, intrinsics,
		{0.5f * a.last_pixel.x, 0.5f * a.last_pixel.y});

	const vec3 scale = activateScale(evictFirstInBatch<CAMERA_BATCH>(a.scales)[idx]);
	bool centre_off = false;
	if (offTileGridForAnyRotation(p_view, inv_z, point_image, scale, view, intrinsics, a.off_grid, centre_off))
		return false;

	const vec4 rotation = activateRotation(loadRotation(evictFirstInBatch<CAMERA_BATCH>(a.rotations), idx));
	const float4 cov = computeCov2D(p_view, inv_z, intrinsics, scale, rotation, view);
	const float det = determinant(cov);
	if (!(det > kMinSplatVariance * fmaxf(cov.x, cov.z) && det < kMaxSplatVariance * fminf(cov.x, cov.z)))
		return false;
	if (centre_off && offTileGridForCovariance(point_image, cov, det, a.off_grid))
		return false;
	const float det_inv = rcpApprox(det);

	const float opacity_raw = p0.w, unfiltered_determinant = cov.w;
	const float opacity = sigmoidApprox(opacity_raw) * sqrtApprox(unfiltered_determinant * det_inv);
	o.position = vec3(p0);
	o.mean2D_conic_opacity = packConicOpacity(point_image, conicCholesky(cov, det_inv), opacity);
	const TileWalkGeometry g = prepareTileWalk(o.mean2D_conic_opacity,
		{a.off_grid.grid_max_x, a.off_grid.grid_max_y}, a.compact_box_mult, a.last_pixel);
	if (!g.valid)
		return false;
	return walkTiles(g, point_image, p_view.z, a.depth_bits, a.depth_scale, (uint32_t)cam * (a.grid.x * a.grid.y),
		a.grid.x, a.visibility_slots != nullptr, walk);
}

template <bool CAMERA_BATCH, bool SKIP_BLOCKS = true>
__global__ void __launch_bounds__(kPreprocessThreads) preprocessCUDA(const __grid_constant__ PreprocessArgs a)
{
	uint32_t cam = 0u;
	const int idx = (int)((CAMERA_BATCH ? divide(blockIdx.x, a.views, cam) : blockIdx.x) * kPreprocessThreads
		+ threadIdx.x);
	ProjectedSplat o;
	TileWalk walk;
	const bool visible = preprocessGaussian<CAMERA_BATCH, SKIP_BLOCKS>(a, (int)cam, idx, o, walk);
	const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, visible_word = __ballot_sync(kFullMask, visible);
	// The slots of a block follow each other, so that neighbors in space share cache lines in the backward.
	__shared__ uint32_t s_visible[kPreprocessThreads / 32], s_first;
	if (lane == 0u)
		s_visible[warp] = (uint32_t)__popc(visible_word);
	__syncthreads();
	uint32_t before = 0u, in_block = 0u;
	#pragma unroll
	for (uint32_t w = 0u; w < kPreprocessThreads / 32; ++w)
	{
		before += w < warp ? s_visible[w] : 0u;
		in_block += s_visible[w];
	}
	if (threadIdx.x == 0u)
	{
		s_first = in_block != 0u ? atomicAdd(a.rooms.counts + kVisible, in_block) : 0u;
		if (a.entropy && in_block != 0u)
			atomicAdd(a.rooms.counts + kViewVisible + cam, in_block);
	}
	// The color is computed while the atomic is on its way.
	uint32_t clamp_bits = 0u;
	RGBOpacity color = {};
	if (!isEmpty(walk.mask) || walk.large_parts != 0u)
	{
		const vec3 result = computeColorFromSH(evictFirstInBatch<CAMERA_BATCH>(a.dc)[idx],
			evictFirstInBatch<CAMERA_BATCH>(a.sh_rest), idx, a.D, o.position, a.cams[cam].campos, clamp_bits);
		color = { __floats2half2_rn(result.x, result.y),
			__floats2half2_rn(result.z, opacityExponent(splatOpacity(o.mean2D_conic_opacity))) };
	}
	__syncthreads();
	const uint32_t first = s_first + before, splat = first + __popc(visible_word & ((1u << lane) - 1u));
	const uint32_t block = cam * (uint32_t)visibilityWords(a.P) + (uint32_t)(idx >> 5);
	if (a.visibility_slots != nullptr)
	{
		if (lane == 0u && idx < a.P)
			a.visibility_slots[block] = {visible_word, first};
		if (visible_word == 0u)
			return;
		const uint4 clamped = {__ballot_sync(kFullMask, clamp_bits & 1u), __ballot_sync(kFullMask, clamp_bits & 2u),
			__ballot_sync(kFullMask, clamp_bits & 4u), 0u};
		if (lane == 0u)
			a.clamped_bits[block] = clamped;
	}
	if (visible && splat < a.splat_cap)
	{
		a.means2D_conic_opacity[splat] = o.mean2D_conic_opacity;
		a.rgb_opacity[splat] = color;
	}
	else
		walk = {};  // A splat without a slot has no pairs: the draw is repeated.
	const uint2 pair = {block << a.rooms.splat_bits | splat,
		walk.depth_key << (32 - a.depth_bits) | block >> (32 - a.rooms.splat_bits)};
	if (walk.large_parts != 0u)
		queueLargeSplat(a.rooms, walk, pair, cam * (a.grid.x * a.grid.y));
	emitPackedPairsWarp(a.rooms, walk, pair, a.grid);
}

static auto preprocessKernel(const int B)
{
	return B > kBlockBoundsViews ? preprocessCUDA<true, false> : B > 1 ? preprocessCUDA<true> : preprocessCUDA<false>;
}

__global__ void __launch_bounds__(kLargeSplatThreads) walkLargeSplatsCUDA(const TileRooms rooms,
	const Mean2DConicOpacity* __restrict__ means2D_conic_opacity, const float compact_box_mult, const dim3 grid,
	const float2 grid_max, const float2 last_pixel)
{
	const uint32_t count = min(rooms.counts[kLargeParts], rooms.large_cap);
	for (uint32_t i = blockIdx.x; i < count; i += gridDim.x)
	{
		const uint4 item = rooms.large_splat_list[i];
		const Mean2DConicOpacity mean2D_conic_opacity = means2D_conic_opacity[rooms.splatOf(item.x)];
		const TileWalkGeometry g = prepareTileWalk(mean2D_conic_opacity, grid_max, compact_box_mult, last_pixel);
		// Only splats of more than kLargeSplatTiles tiles are listed, so the range is never empty.
		const uint32_t slices = (uint32_t)(g.cut_hi.x - g.cut_lo.x);
		const uint32_t threads = (item.z & 0xffffu) * kLargeSplatThreads,
			k = (item.z >> 16) * kLargeSplatThreads + threadIdx.x;
		const uint32_t parts = max(1u, threads / slices), part = k / slices;
		if (part >= parts)
			continue;
		for (uint32_t s = k % slices; s < slices; s += threads)
		{
			const int u = g.cut_lo.x + (int)s;
			const int2 span = sliceSpan(g, mean2D_conic_opacity.xy, g.cut_lo, g.cut_hi, u);
			for (int v = span.x + (int)part; v < span.y; v += (int)parts)
			{
				const uint32_t tile = item.w + walkTileId(g.along_y, u, v, grid.x);
				storePair(rooms, tile, atomicAdd(rooms.tile_count + tile, 1u), {item.x, item.y});
			}
		}
	}
}

static unsigned int largeSplatBlocks(const unsigned int items)
{
	static const int blocks = residentGrid(walkLargeSplatsCUDA, kLargeSplatThreads, "large splat walk occupancy");
	return std::min((unsigned int)blocks, items);
}

void CudaRasterizer::computeBlockBounds(const int P, const float4* pos_opacity, const float* scales,
	BlockBounds* block_bounds, cudaStream_t stream)
{
	launch_graph::launchKernel(stream, blockBoundsCUDA, std::max(1, blocksFor(P, kPreprocessThreads)),
		kPreprocessThreads, 0, P, pos_opacity, reinterpret_cast<const vec3*>(scales), block_bounds);
}

void FORWARD::preprocess(
	const CudaRasterizer::Rasterizer::GaussianInputs& scene, const CudaRasterizer::ImageSettings& image,
	const CudaRasterizer::Cameras& cams, const PreprocessOutput& out, launch_graph::List& list)
{
	const int B = cams.B;
	const int W = image.width, H = image.height;
	PreprocessArgs args = {out, scene, cams.depth_scale};
	args.last_pixel = lastPixelCentre(W, H);
	args.off_grid = offGridBounds(out.grid.x, out.grid.y, scene.compact_box_mult);
	args.views = divisor(B);
	for (int v = 0; v < B; ++v)
	{
		args.cams[v] = cameraView(cams, v, W, H);
		const ViewIntrinsics& view = args.cams[v].intrinsics;
		const OffGridBounds& edge = args.off_grid;
		if (v < kBlockBoundsViews)
			args.block_limits[v] = {
				axisLimits(edge.grid_max_x, imageCentre(W), view.focal_x, view.limx, edge.tmax_rotation),
				axisLimits(edge.grid_max_y, imageCentre(H), view.focal_y, view.limy, edge.tmax_rotation)};
	}
	const unsigned int blocks = (unsigned int)B * blocksFor(scene.P, kPreprocessThreads);
	list.add(preprocessKernel(B), dim3(blocks), dim3(kPreprocessThreads), 0u, args);
	list.add(walkLargeSplatsCUDA, dim3(largeSplatBlocks(out.rooms.large_cap)), dim3(kLargeSplatThreads), 0u, out.rooms,
		out.means2D_conic_opacity, scene.compact_box_mult, out.grid,
		make_float2(args.off_grid.grid_max_x, args.off_grid.grid_max_y), args.last_pixel);
}

struct RenderArgs : FORWARD::RenderInput
{
	TileGrid tiles;
};

template <ForwardVariant VARIANT>
__device__ __forceinline__ uint32_t colorPlanePixels(const RenderArgs& a)
{
	return (uint32_t)a.W * (uint32_t)(FORWARD::storesTraining(VARIANT) ? 2 * pixel2Rows(a.H) : a.H);
}

constexpr int kEntries = BLOCK_SIZE / 2;
template <ForwardVariant VARIANT>
__device__ __forceinline__ TilePixel tilePixel(const RenderArgs& a, const uint32_t tile_id,
	const uint32_t local_pixel_id)
{
	return tilePixel(tileCamera(tile_id, a.tiles, VARIANT == ForwardVariant::kTrainingBatch),
		{local_pixel_id % BLOCK_X, local_pixel_id / BLOCK_X}, a.W, a.H, colorPlanePixels<VARIANT>(a),
		FORWARD::storesTraining(VARIANT));
}

__device__ __forceinline__ __half stepTransmittance(const __half T, const __half alpha)
{
	return __hsub(T, __hmul_rn(T, alpha));
}

__device__ __forceinline__ bool belowMinAlpha(const __half power)
{
	return __hlt(power, __float2half_rn(kMinAlphaLog2));
}

__device__ __forceinline__ void blendAlpha(PixelBlend& px, const bool skip, const __half alpha, const __half2 rg,
	const __half2 blue_and_neg_one, const uint32_t contributor)
{
	if (skip)
		return;
	const __half weight = __hmul(px.T(), alpha);
	const __half2 weight_halves = __halves2half2(weight, weight);
	px.C_rg = half2Bits(__hfma2(rg, weight_halves, bitsHalf2(px.C_rg)));
	px.C_bT = half2Bits(__hfma2(blue_and_neg_one, weight_halves, bitsHalf2(px.C_bT)));
	px.last_contributor = contributor;
}

__device__ __forceinline__ void storeBucketState(const RenderArgs& a, const uint32_t slot,
	const uint32_t local_pixel_id, const __half T, const vec3 color)
{
	evictFirst(a.sampled_T_ar)[slot * BLOCK_SIZE + bucketStateIndex(local_pixel_id)] =
		packBucketState(halfBits(T), color);
}

struct __align__(16) Splat2RGB
{
	__half2 rg[2];
	__half2 blue_and_neg_one[2];
};

struct __align__(16) Splat4RowCoefficients { uint2 pairs[2]; };
struct __align__(8) Splat4Slopes { uint32_t pairs[2]; };

__shared__ __align__(16) uint2 s_rows[BLOCK_Y * kEntries];
__shared__ __align__(8) uint32_t s_slope[kEntries];
__shared__ Splat2RGB s_rgb[kEntries];

__device__ __forceinline__ void storeRows(const int j, const TileCholeskyTerms (&q)[2])
{
#pragma unroll
	for (int r = 0; r < BLOCK_Y; ++r)
		s_rows[r * kEntries + j] = rowCoefficients(q[0], q[1], (float)(r - BLOCK_Y / 2));
	s_slope[j] = packHalf2(q[0].factor.s, q[1].factor.s);
}

template <bool COLOR>
__device__ __forceinline__ void fetchRound(const RenderArgs& a, const uint32_t begin, const int chunk,
	const float2 tile_centre)
{
	const int j = (int)threadIdx.x;
	if (2 * j < chunk)
	{
		const bool pad = 2 * j + 1 >= chunk;
		TileCholeskyTerms q[2];
		RGBOpacity appearance[2];
#pragma unroll
		for (int i = 0; i < 2; ++i)
		{
			const uint32_t id = a.point_list[begin + 2 * j + (pad ? 0 : i)];
			const Mean2DConicOpacity splat = a.means2D_conic_opacity[id];
			// The compiler would load the struct in two halves.
			const uint2 color = reinterpret_cast<const uint2*>(a.rgb_opacity)[id];
			appearance[i] = {bitsHalf2(color.x), bitsHalf2(color.y)};
			q[i] = tileCholeskyTerms(splat.xy, unpackCholesky(splat), tile_centre, __high2float(appearance[i].bo));
		}
		if (pad)
		{
			q[1] = { { 0.0f, 0.0f, 0.0f }, 0.0f, 0.0f, -INFINITY };
			appearance[1] = { __float2half2_rn(0.0f), __float2half2_rn(0.0f) };
		}
		storeRows(j, q);
		if constexpr (COLOR)
			s_rgb[j] = {{appearance[0].rg, appearance[1].rg},
				{__halves2half2(__low2half(appearance[0].bo), __float2half_rn(-1.0f)),
					__halves2half2(__low2half(appearance[1].bo), __float2half_rn(-1.0f))}};
	}
	__syncthreads();
}

__device__ __forceinline__ bool stopped(const __half T, const __half stop_T) { return !__hgt(T, stop_T); }

__device__ __forceinline__ void blendSplat2(PixelBlend& px, const Splat2Alpha a, const Splat2RGB rgb,
	const uint32_t member)
{
	blendAlpha(px, belowMinAlpha(__low2half(a.power)), __low2half(a.alpha), rgb.rg[0], rgb.blue_and_neg_one[0],
		member + 1u);
	blendAlpha(px, belowMinAlpha(__high2half(a.power)), __high2half(a.alpha), rgb.rg[1], rgb.blue_and_neg_one[1],
		member + 2u);
}

struct Splat4Alpha { Splat2Alpha alpha[2]; };
__device__ __forceinline__ Splat4Alpha splat4Alpha(const int j, const uint32_t row, const __half lx)
{
	const auto rows = reinterpret_cast<const Splat4RowCoefficients&>(s_rows[row + j]);
	const auto slopes = reinterpret_cast<const Splat4Slopes&>(s_slope[j]);
	return {{splat2Alpha(rows.pairs[0], slopes.pairs[0], lx), splat2Alpha(rows.pairs[1], slopes.pairs[1], lx)}};
}

template <bool NO_TILE_SPLIT>
__device__ __forceinline__ bool blendChunk(PixelBlend& px, const int j_begin, const int j_end, const uint32_t row,
	const __half lx, const uint32_t member, const __half stop_T)
{
	if (j_begin + kBlendChunkSize / 2 <= j_end)
	{
#pragma unroll
		for (int i = 0; i < 4; ++i)
		{
			if ((!NO_TILE_SPLIT || i != 0) && stopped(px.T(), stop_T))
				break;
			const Splat4Alpha s = splat4Alpha(j_begin + 2 * i, row, lx);
			blendSplat2(px, s.alpha[0], s_rgb[j_begin + 2 * i], member + 4u * i);
			if (!NO_TILE_SPLIT && stopped(px.T(), stop_T))
				break;
			blendSplat2(px, s.alpha[1], s_rgb[j_begin + 2 * i + 1], member + 4u * i + 2u);
			if (NO_TILE_SPLIT)
				px.last_contributor = member + 4u * i + 4u;
		}
	}
	else
		for (int j = j_begin; j < j_end; j += 2)
		{
			if (stopped(px.T(), stop_T))
				break;
			const Splat4Alpha s = splat4Alpha(j, row, lx);
			const uint32_t at = member + 2u * (j - j_begin);
			blendSplat2(px, s.alpha[0], s_rgb[j], at);
			if (j + 1 >= j_end || stopped(px.T(), stop_T))
				break;
			blendSplat2(px, s.alpha[1], s_rgb[j + 1], at + 2u);
		}
	// A stop on the last pair is left to the next part, whose threshold is rounded anew and may let one more pair in.
	return stopped(px.T(), stop_T)
		&& (NO_TILE_SPLIT || px.last_contributor != member + (uint32_t)min(2 * (j_end - j_begin), kBlendChunkSize));
}

template <bool SCALED, bool TRAINING>
__device__ __forceinline__ void renderWalk(const RenderArgs& a, const uint32_t begin, const int count,
	const uint32_t contributor, const TilePixel& pixel, const int bucket_shift, bool& done, PixelBlend& px,
	uint32_t& bucket_slot, const float T_start)
{
	const __half stop_T = stopThreshold(T_start);
	const uint32_t exit_mask = TRAINING ? (1u << bucket_shift) - 1u : kColorFlushMask;
	for (int first = 0; first < count; first += BLOCK_SIZE)
	{
		if (first != 0 && __syncthreads_and(done))
			break;
		const int chunk = min(BLOCK_SIZE, count - first);
		fetchRound<true>(a, begin + first, chunk, pixel.tile_centre);
		const int limit = (chunk + 1) >> 1;
		for (int j_begin = 0; !done && j_begin < limit; j_begin += kBlendChunkSize / 2)
		{
			const uint32_t depth = (uint32_t)(first + 2 * j_begin);
			if (depth != 0u && (depth & exit_mask) == 0u)
			{
				const vec3 exit = blendedColor(px, T_start);
				if ((depth & kColorFlushMask) == 0u)
					flushColor(px, exit);
				if constexpr (TRAINING)
					storeBucketState(a, bucket_slot++, threadIdx.x,
						SCALED ? __float2half_rn(T_start * __half2float(px.T())) : px.T(), exit);
			}
			done = blendChunk<!SCALED>(px, j_begin, limit, pixel.row, pixel.lx, contributor + depth, stop_T);
		}
	}
}

__device__ __forceinline__ void passSplat2(__half& T, const Splat2Alpha splats)
{
	if (!belowMinAlpha(__low2half(splats.power)))
		T = stepTransmittance(T, __low2half(splats.alpha));
	if (!belowMinAlpha(__high2half(splats.power)))
		T = stepTransmittance(T, __high2half(splats.alpha));
}

__device__ __forceinline__ __half localExitTransmittance(const RenderArgs& a, const uint32_t begin, const int count,
	const TilePixel& pixel, bool done)
{
	__half T = __float2half_rn(kHalfColorScale);
	const __half stop_T = stopThreshold(1.0f);
	for (int first = 0; first < count; first += BLOCK_SIZE)
	{
		if (first != 0 && __syncthreads_and(done))
			break;
		const int chunk = min(BLOCK_SIZE, count - first);
		fetchRound<false>(a, begin + first, chunk, pixel.tile_centre);
		const int limit = (chunk + 1) >> 1;
		for (int j = 0; !done && j < limit; j += 2)
		{
			const Splat4Alpha splats = splat4Alpha(j, pixel.row, pixel.lx);
			passSplat2(T, splats.alpha[0]);
			if (j + 1 < limit && !stopped(T, stop_T))
				passSplat2(T, splats.alpha[1]);
			done = stopped(T, stop_T);
		}
	}
	return T;
}

__device__ __forceinline__ cuda::atomic_ref<uint32_t, cuda::thread_scope_device> tileSplitFlags(uint2& part)
{
	return cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(part.x);
}

__device__ __forceinline__ void publishTileSplit(uint2& part, const uint32_t ready)
{
	__threadfence();
	__syncthreads();
	if (threadIdx.x == 0)
		tileSplitFlags(part).fetch_or(ready, cuda::memory_order_release);
}

__device__ __forceinline__ void waitTileSplits(uint2* parts, const int n, const uint32_t ready)
{
	if (threadIdx.x == 0)
	{
		for (int q = 0; q < n; ++q)
			while ((tileSplitFlags(parts[q]).load(cuda::memory_order_acquire) & ready) == 0u)
				__nanosleep(64);
	}
	__syncthreads();
}

__shared__ uint32_t s_last;

template <ForwardVariant VARIANT>
__device__ __forceinline__ void writeBucketTiles(const RenderArgs& a, const uint32_t tile_id, const int bucket_shift)
{
	if (threadIdx.x >= 32u)
		return;
	const LiveBuckets& live_buckets = a.live_buckets;
	const uint32_t length = 1u << bucket_shift, full = s_last >> bucket_shift, rest = s_last & (length - 1u);
	const uint32_t view = tileCamera(tile_id, a.tiles, VARIANT == ForwardVariant::kTrainingBatch).cam;
	uint32_t* const bucket_lists = live_buckets.status->bucket_lists;
	uint32_t base = 0u;
	if (threadIdx.x == 0)
	{
		if (full != 0u)
			base = atomicAdd(bucket_lists + view, full);
		if (rest != 0u)
		{
			const uint32_t bin = (rest * kPartialBins) >> bucket_shift;
			const uint32_t at = atomicAdd(bucket_lists + kBucketLists - 1u - bin, 1u);
			live_buckets.buckets[live_buckets.cap + bin * live_buckets.tiles + at] = {tile_id, full | (rest << 16)};
		}
	}
	base = __shfl_sync(kFullMask, base, 0) + a.bucket_offsets[view * a.tiles.tiles_per_image.d];
	for (uint32_t b = threadIdx.x; b < full; b += 32u)
		live_buckets.buckets[base + b] = {tile_id, b | (length << 16)};
}

template <ForwardVariant VARIANT>
using ForwardPixel = std::conditional_t<FORWARD::storesTraining(VARIANT) || VARIANT == ForwardVariant::kRenderFP16,
	__half, unsigned char>;

template <ForwardVariant VARIANT>
__device__ __forceinline__ void storePixel(const RenderArgs& a, const uint32_t color_pix_id, const vec3 total,
	const float T)
{
	const auto out_color = static_cast<ForwardPixel<VARIANT>*>(a.out_color);
	#pragma unroll
	for (int ch = 0; ch < NUM_CHANNELS; ++ch)
	{
		const __half color = __float2half_rn(total[ch] * kHalfColorInvScale + T * a.bg_color[ch]);
		const uint32_t at = ch * colorPlanePixels<VARIANT>(a) + color_pix_id;
		if constexpr (std::is_same_v<ForwardPixel<VARIANT>, __half>)
			out_color[at] = color;
		else
			out_color[at] = (unsigned char)__float2uint_rz(
				__fmaf_rn(__saturatef(__half2float(color)), (float)kImageByteMax, kImageRoundingOffset));
	}
}

__device__ __forceinline__ void beginTile()
{
	if (threadIdx.x == 0)
		s_last = 0u;
}

template <ForwardVariant VARIANT>
__device__ __forceinline__ void storeTile(const RenderArgs& a, const uint32_t tile_id, const TilePixel& pixel,
	const uint32_t last, const vec3 color, const __half T, const int bucket_shift)
{
	if (pixel.inside)
	{
		if constexpr (FORWARD::storesTraining(VARIANT))
		{
			const uint32_t contributor = packContributor(last, T);
			a.n_contrib[pixel.state] = contributor;
			atomicMax(&s_last, contributor & kContributorMask);
		}
		storePixel<VARIANT>(a, pixel.color, color, __half2float(T) * kHalfColorInvScale);
	}
	if constexpr (FORWARD::storesTraining(VARIANT))
	{
		__syncthreads();
		writeBucketTiles<VARIANT>(a, tile_id, bucket_shift);
	}
}

__device__ __forceinline__ void addEarlierTileSplit(TileSplitSums& sums, const FORWARD::TileSplitPixels& pixels,
	const uint32_t part_pixel)
{
	const BucketState exit = unpackBucketState(__ldcg(pixels.tile_split_exit + part_pixel));
	addTileSplit(sums, __ldcg(pixels.tile_split_last + part_pixel), exit.T,
		{__half2float(exit.color[0]), __half2float(exit.color[1]), __half2float(exit.color[2])});
}

__device__ __forceinline__ float tileSplitStartTransmittance(const FORWARD::TileSplitPixels& pixels,
	const uint32_t first_tile_split, const int p, const uint32_t local_pixel_id)
{
	float T_start = 1.0f;
	for (int q = 0; q < p; ++q)
		T_start *= __half2float(__ldcg(pixels.tile_split_local_T + (first_tile_split + q) * BLOCK_SIZE
			+ local_pixel_id)) * kHalfColorInvScale;
	return T_start;
}

__device__ __noinline__ void addEarlierColor(uint2* __restrict__ sampled_T_ar, const uint32_t slot_begin,
	const uint32_t slot_end, const uint32_t local_pixel_id, const vec3 before)
{
	addEarlierColorToBucketStates(sampled_T_ar, slot_begin, slot_end, local_pixel_id, before);
}

template <ForwardVariant VARIANT>
__device__ __forceinline__ void renderTileSplit(const RenderArgs& a)
{
	constexpr bool TRAINING = FORWARD::storesTraining(VARIANT);
	const FORWARD::TileSplit& tile_split = a.tile_split;
	BucketStatus* const status = a.live_buckets.status;
	const int tile_split_len = (int)__ldg(&status->tile_split_len), bucket_shift = (int)__ldg(&status->bucket_shift);
	const uint32_t local_pixel_id = threadIdx.x;
	__shared__ uint32_t s_work;
	// In the order in which the blocks start, so that a block only waits for blocks that run already.
	if (threadIdx.x == 0)
		s_work = atomicAdd(&status->render_work_counter, 1u);
	__syncthreads();
	const uint32_t part = s_work;
	const int p = (int)tile_split.tile_split_list[part].y;
	const uint32_t first_tile_split = part - p, tile_id = kPartTile &
		tileSplitFlags(tile_split.tile_split_list[first_tile_split]).load(cuda::memory_order_relaxed);

	const uint2 range = a.ranges[tile_id];
	const int depth = (int)(range.y - range.x);
	const int num_tile_splits = (int)tileSplitCount(depth, tile_split_len);
	const bool last_tile_split = p + 1 == num_tile_splits;
	const int tile_split_begin = tileSplitBegin(depth, tile_split_len, num_tile_splits, p);
	const uint32_t begin = range.x + (uint32_t)tile_split_begin;
	const int count = tileSplitBegin(depth, tile_split_len, num_tile_splits, p + 1) - tile_split_begin;
	const TilePixel pixel = tilePixel<VARIANT>(a, tile_id, local_pixel_id);
	const uint32_t part_pixel = part * BLOCK_SIZE + local_pixel_id;

	float T_start = 1.0f;
	bool done = !pixel.inside;
	if (p != 0)
	{
		if (!last_tile_split)
		{
			tile_split.pixels.tile_split_local_T[part_pixel] = localExitTransmittance(a, begin, count, pixel, done);
			publishTileSplit(tile_split.tile_split_list[part], kLocalReady);
		}
		waitTileSplits(tile_split.tile_split_list + first_tile_split, p, kLocalReady);
		T_start = tileSplitStartTransmittance(tile_split.pixels, first_tile_split, p, local_pixel_id);
	}

	PixelBlend px = startBlend();
	const uint32_t slot_begin = TRAINING
		? a.bucket_offsets[tile_id] + ((uint32_t)tile_split_begin >> bucket_shift) : 0u;
	uint32_t bucket_slot = slot_begin;
	renderWalk<true, TRAINING>(a, begin, count, (uint32_t)tile_split_begin, pixel, bucket_shift, done, px,
		bucket_slot, T_start);
	const __half T_true = __float2half_rn(T_start * __half2float(px.T()));
	const vec3 own = blendedColor(px, T_start);

	if constexpr (TRAINING)
		if (!last_tile_split && !done)
			storeBucketState(a, bucket_slot++, local_pixel_id, T_true, own);
	if (p == 0)
		tile_split.pixels.tile_split_local_T[part_pixel] = px.T();
	if (!last_tile_split)
	{
		tile_split.pixels.tile_split_exit[part_pixel] = packBucketState(halfBits(T_true), own);
		tile_split.pixels.tile_split_last[part_pixel] = px.last_contributor | (done ? kTileSplitStopped : 0u);
		publishTileSplit(tile_split.tile_split_list[part], p == 0 ? kLocalReady | kColorReady : kColorReady);
	}

	if (TRAINING ? p == 0 : !last_tile_split)
		return;
	waitTileSplits(tile_split.tile_split_list + first_tile_split, p, kColorReady);
	TileSplitSums sums = {};
	sums.stopped = !pixel.inside;
	for (int q = 0; !sums.stopped && q < p; ++q)
		addEarlierTileSplit(sums, tile_split.pixels, (first_tile_split + q) * BLOCK_SIZE + local_pixel_id);
	if constexpr (TRAINING)
		if (!sums.stopped)
			addEarlierColor(evictFirst(a.sampled_T_ar), slot_begin, bucket_slot, local_pixel_id, sums.color);
	if (!last_tile_split)
		return;
	if (!sums.stopped)
		addTileSplit(sums, px.last_contributor, T_true, own);
	if constexpr (TRAINING)
	{
		beginTile();
		__syncthreads();
	}
	storeTile<VARIANT>(a, tile_id, pixel, sums.last, sums.color, sums.T, bucket_shift);
}

template <ForwardVariant VARIANT>
__device__ __forceinline__ void renderTile(const RenderArgs& a, const uint32_t tile_id)
{
	constexpr bool TRAINING = FORWARD::storesTraining(VARIANT);
	const BucketStatus* const status = a.live_buckets.status;
	const uint2 range = a.ranges[tile_id];
	// The words of the status are read together, ahead of the test: they share one wait.
	const uint32_t count = range.y - range.x, tile_split_len = __ldg(&status->tile_split_len);
	const int bucket_shift = (int)__ldg(&status->bucket_shift);
	if (__ldg(&status->overflow) != 0u || tileIsSplit(count, tile_split_len))
		return;
	const TilePixel pixel = tilePixel<VARIANT>(a, tile_id, threadIdx.x);
	bool done = !pixel.inside;
	uint32_t bucket_slot = TRAINING ? a.bucket_offsets[tile_id] : 0u;
	if constexpr (TRAINING)
	{
		beginTile();
		// A walk of a tile with pairs passes a barrier of its own before storeTile adds to s_last.
		if (count == 0u)
			__syncthreads();
	}
	PixelBlend px = startBlend();
	renderWalk<false, TRAINING>(a, range.x, (int)count, 0u, pixel, bucket_shift, done, px, bucket_slot, 1.0f);
	storeTile<VARIANT>(a, tile_id, pixel, min(px.last_contributor, count), blendedColor(px, 1.0f), px.T(),
		bucket_shift);
}

template <ForwardVariant VARIANT>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y) renderCUDA(const __grid_constant__ RenderArgs a)
{
	if (const uint32_t cap = a.tile_split.cap; blockIdx.x >= cap)
		renderTile<VARIANT>(a, a.tile_order[blockIdx.x - cap]);
	else if (blockIdx.x < a.live_buckets.status->tile_split_count)
		renderTileSplit<VARIANT>(a);
}

static decltype(&renderCUDA<ForwardVariant::kTraining>) renderKernel(const ForwardVariant variant)
{
	switch (variant)
	{
	case ForwardVariant::kTraining: return renderCUDA<ForwardVariant::kTraining>;
	case ForwardVariant::kTrainingBatch: return renderCUDA<ForwardVariant::kTrainingBatch>;
	case ForwardVariant::kRender: return renderCUDA<ForwardVariant::kRender>;
	case ForwardVariant::kRenderFP16: break;
	}
	return renderCUDA<ForwardVariant::kRenderFP16>;
}

void FORWARD::render(const Variant variant, const RenderInput& input, launch_graph::List& list)
{
	list.add(renderKernel(variant), dim3(input.tile_split.cap + input.live_buckets.tiles),
		dim3(BLOCK_X * BLOCK_Y), 0u, RenderArgs{input, tileGrid(input.W, input.H)});
}

void FORWARD::loadTrainingKernels(int B)
{
	loadKernels("forward kernel load", walkLargeSplatsCUDA, preprocessKernel(B),
		renderKernel(B == 1 ? Variant::kTraining : Variant::kTrainingBatch));
}

void FORWARD::loadRenderKernels()
{
	loadKernels("render kernel load", preprocessCUDA<false>, walkLargeSplatsCUDA, renderCUDA<Variant::kRender>);
}
