#include "rasterizer/buffers.h"
#include "common/cuda.cuh"
#include "rasterizer/projection.cuh"
#include "rasterizer/conic_powers.h"
#include "training/loss_plan.h"

struct __align__(16) PreparedSlot
{
	float2 offset;
	ConicSquares conic;
	int gid;
	RGBOpacity appearance;
};
static_assert(sizeof(PreparedSlot) == 32, "PreparedSlot must stay a 32B record");

constexpr int kBucketThreads = 32;
constexpr uint32_t kBucketLanePixel2 = BLOCK_Y / 2;
constexpr uint32_t kHalfWarp = 16u, kLaneSlots = (2u << kMaxBucketShift) / kBucketThreads;
static_assert(BLOCK_X == (int)kHalfWarp && BLOCK_Y == 8, "a half-warp holds the columns of one tile");

struct BucketReduction
{
	uint32_t on;
	char* base;
	uint32_t stride_bytes;
	float scale;
	MatrixWeights weights;
};

struct BucketSums
{
	__half2 grad_color[NUM_CHANNELS] = {toHalf2(-0.0f), toHalf2(-0.0f), toHalf2(-0.0f)};
	__half2 s_ax = toHalf2(-0.0f), s_ay = toHalf2(-0.0f);
	__half2 d_power[kBucketLanePixel2];
	uint32_t maxT_hit = 0u;
};

// The gradient of a row's power is, but for its factor -2, (v_x v + u_x u, u_y u).
struct AbsRowTerms
{
	__half2 vv, u_x;
};

struct BucketPixel2Gate
{
	uint32_t valid;
	__half2 alpha, u, T;
};
struct Splat2Gates { BucketPixel2Gate splats[2]; };

__device__ __forceinline__ unsigned long long mulWide(const uint32_t a, const uint32_t b)
{
	unsigned long long r;
	asm("mul.wide.u32 %0, %1, %2;" : "=l"(r) : "r"(a), "r"(b));
	return r;
}

template <bool ABS_GRAD>
__device__ __forceinline__ BucketReduction bucketReductionLane(const uint32_t lane, const int W, const int H,
	const float pair_inv_scale, Mean2DConicColorGrad* dL_dmean2D_conic_color, float* dL_dopacity,
	const uint32_t opacity_stride)
{
	const uint32_t number = reductionOutput(lane % kHalfWarp);
	const bool in_record = number < (uint32_t)kRecordFloats;
	BucketReduction reduction;
	reduction.on = number < uint32_t(kRecordFloats + opacityStride(ABS_GRAD, false));
	reduction.base = reinterpret_cast<char*>(
		(in_record ? &dL_dmean2D_conic_color->dL_dmean2D.x : dL_dopacity - kRecordFloats) + number);
	reduction.stride_bytes = in_record ? (uint32_t)sizeof(Mean2DConicColorGrad) : opacity_stride * 4u;
	reduction.scale = reductionScale(number, pair_inv_scale, (float)W, (float)H);
	reduction.weights = matrixWeights(lane);
	return reduction;
}

__device__ __forceinline__ float4 product16(const __half2 a0, const __half2 a1, const __half2 a2, const __half2 a3,
	const uint32_t (&b)[2])
{
	float4 d;
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9},"
		" {%10, %10, %10, %10};"
		: "=f"(d.x), "=f"(d.y), "=f"(d.z), "=f"(d.w)
		: "r"(half2Bits(a0)), "r"(half2Bits(a1)), "r"(half2Bits(a2)), "r"(half2Bits(a3)),
		"r"(b[0]), "r"(b[1]), "f"(0.0f));
	return d;
}
__device__ __forceinline__ float4 product8(const __half2 a0, const uint32_t b)
{
	float4 d;
	asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};"
		: "=f"(d.x), "=f"(d.y), "=f"(d.z), "=f"(d.w)
		: "r"(half2Bits(a0)), "r"(0u), "r"(b), "f"(0.0f));
	return d;
}

struct SlotSplat
{
	float2 d;
	ConicSquares conic;
	int gid;
	ColumnPowers powers;
	AbsRowTerms abs_terms;
	RGBOpacity color;
};

template <bool ABS_GRAD>
__device__ __forceinline__ SlotSplat slotSplat(const PreparedSlot& slot, const float x_pix)
{
	SlotSplat s;
	s.d = {slot.offset.x - x_pix, slot.offset.y};
	s.conic = slot.conic;
	s.gid = slot.gid;
	s.powers = columnPowers(slot.conic, s.d, __high2float(slot.appearance.bo));
	if constexpr (ABS_GRAD)
	{
		const __half2 terms = __floats2half2_rn(slot.conic.v_x * s.powers.v, slot.conic.u_x);
		s.abs_terms = {__halves2half2(__low2half(terms), __low2half(terms)),
			__halves2half2(__high2half(terms), __high2half(terms))};
	}
	s.color = slot.appearance;
	return s;
}

template <bool ABS_GRAD, bool HAS_MAXT_HIT>
__device__ __forceinline__ void bucketReduceGaussian(const BucketReduction& reduction, const uint32_t lane,
	const SlotSplat& s, const BucketSums& sums, float* __restrict__ dL_dopacity)
{
	const float4 mean = product16(sums.d_power[0], sums.d_power[2], sums.d_power[1], sums.d_power[3],
		reduction.weights.mean);
	const float4 conic = product16(sums.d_power[0], sums.d_power[2], sums.d_power[1], sums.d_power[3],
		reduction.weights.conic);
	const float4 color = product16(sums.grad_color[0], sums.grad_color[1], sums.grad_color[2], sums.s_ax,
		reduction.weights.color);
	// From the first of the lane's four columns and from between the two middle rows.
	const uint32_t j = lane % 4u;
	const float dx = s.d.x + (float)j, dy = s.d.y + 0.5f;
	const float2 moments = columnMoments(mean, conic, reduction.weights.mirror, j != 0u ? dy : dx, j == 1u ? dy : dx);
	const float s0 = moments.x, s1 = moments.y;
	float s2 = color.x;
	const float s3 = color.z;
	if constexpr (ABS_GRAD)
		s2 = fmaf(s.conic.u_y, product8(sums.s_ay, reduction.weights.abs_mean).x, s2);
	// Two exchanges, 4 and 8 lanes apart, leave each lane the sum that its bucketReductionLane adds to memory.
	const bool b2 = (lane & 4u) != 0u, b3 = (lane & 8u) != 0u;
	const float k0 = (b2 ? s2 : s0) + __shfl_xor_sync(kFullMask, b2 ? s0 : s2, 4);
	const float k1 = (b2 ? s3 : s1) + __shfl_xor_sync(kFullMask, b2 ? s1 : s3, 4);
	const float lane_sum = (b3 ? k1 : k0) + __shfl_xor_sync(kFullMask, b3 ? k0 : k1, 8);
	const auto lane_addr = reinterpret_cast<uintptr_t>(reduction.base)
		+ mulWide((uint32_t)s.gid, reduction.stride_bytes);
	asm volatile("{ .reg .pred p; setp.ne.b32 p, %0, 0; setp.neu.and.f32 p, %2, 0f00000000, p;"
		" @p red.relaxed.gpu.global.add.f32 [%1], %2; }"
		:: "r"(reduction.on), "l"(lane_addr), "f"(lane_sum * reduction.scale));
	if constexpr (HAS_MAXT_HIT)
	{
		const uint32_t hit = __ballot_sync(kFullMask, sums.maxT_hit != 0u) >> (lane & kHalfWarp);
		float* const maxT_hit = dL_dopacity + s.gid * opacityStride(true, true) + kMaxTHit;
		if ((hit & 0xffffu) != 0u && lane % kHalfWarp == 0u)
			atomicAdd(maxT_hit, 1.0f);
	}
}

__device__ __forceinline__ uint2 liveBucket(const LiveBuckets& live_buckets,
	const uint32_t* __restrict__ bucket_offsets, const TileGrid& tiles, const uint32_t nth, const uint32_t live)
{
	const uint32_t* const bucket_lists = live_buckets.status->bucket_lists;
	static_assert(kBucketLists == kHalfWarp, "a lane asks for one list");
	const uint32_t begun = __ballot_sync(kFullMask, nth >= bucket_lists[threadIdx.x % kHalfWarp]);
	const uint32_t list = __popc((begun >> (threadIdx.x & kHalfWarp)) & 0xffffu) - 1u;
	const uint32_t begin = list < kMaxBatchViews ? bucket_offsets[list * tiles.tiles_per_image.d]
		: live_buckets.cap + (kBucketLists - 1u - list) * live_buckets.tiles;
	return nth < live ? live_buckets.buckets[begin + nth - bucket_lists[list]] : uint2{};
}

// ahead: a signed half word a pixel, negative before its last contributor; odd, so that a borrow turns no sign.
struct Pixel2State
{
	__half2 T, rec;
	uint32_t ahead;
	__half2 dlp[NUM_CHANNELS];
};

__device__ __forceinline__ Pixel2State loadLanePixelStates(const uint2 origin, const uint32_t view,
	const uint32_t column, const uint32_t p, const uint32_t bucket, const uint32_t begin, const uint32_t length,
	const uint32_t W, const uint32_t H, const uint2* sampled_T_ar, const uint32_t* __restrict__ n_contrib,
	const float3 background, const __half2* __restrict__ out_color, const uint32_t* __restrict__ dL_dpixels_px2)
{
	const uint32_t x = origin.x + column, y = origin.y + 2u * p;
	Pixel2State r = {};
	if (x >= W || y >= H)
		return r;
	const uint32_t plane = W * pixel2Rows(H), at = view * plane + (y >> 1) * W + x;
	const uint2 words = reinterpret_cast<const uint2*>(n_contrib)[at];
	const uint32_t last0 = words.x & kContributorMask, last1 = y + 1u < H ? words.y & kContributorMask : 0u;
	if (max(last0, last1) <= begin)
		return r;
	const uint32_t inside = (last0 > begin ? 0xffffu : 0u) | (last1 > begin ? 0xffff0000u : 0u);
	const uint32_t behind = (last0 > begin + length ? 0xffffu : 0u) | (last1 > begin + length ? 0xffff0000u : 0u);
	const uint32_t px = at + (NUM_CHANNELS - 1u) * view * plane;
	uint32_t T = __byte_perm(words.x >> kContributorBits, words.y >> kContributorBits, 0x5410);
	__half2 below[NUM_CHANNELS] = {
		__float2half2_rn(background.x), __float2half2_rn(background.y), __float2half2_rn(background.z)};
	#pragma unroll
	for (int ch = 0; ch < NUM_CHANNELS; ++ch)
		r.dlp[ch] = bitsHalf2(dL_dpixels_px2[px + ch * plane] & inside);
	if (behind != 0u)
	{
		const uint4 states = *reinterpret_cast<const uint4*>(
			sampled_T_ar + bucket * BLOCK_SIZE + 2u * p * BLOCK_X + bucketStateIndex(column));
		const BucketState upper = unpackBucketState({states.x, states.y});
		const BucketState lower = unpackBucketState({states.z, states.w});
		T = (half2Bits(__halves2half2(upper.T, lower.T)) & behind) | (T & ~behind);
		const __half2 inverse = h2rcp(bitsHalf2(T));
		#pragma unroll
		for (int ch = 0; ch < NUM_CHANNELS; ++ch)
		{
			const __half2 rest = __hfma2(out_color[px + ch * plane], __float2half2_rn(kHalfColorScale),
				__hneg2(__halves2half2(upper.color[ch], lower.color[ch])));
			below[ch] = bitsHalf2((half2Bits(__hmul2(rest, inverse)) & behind) | (half2Bits(below[ch]) & ~behind));
		}
	}
	r.T = bitsHalf2(T & inside);
	r.rec = pixelGradientDot(below, r.dlp, __float2half2_rn(-0.0f));
	r.ahead = (last0 > begin ? min(last0 - begin, length) : 0u)
		| (last1 > begin ? min(last1 - begin, length) : 0u) << 16;
	return r;
}

__device__ __forceinline__ uint32_t swapped(uint32_t pair)
{
	pair = (pair >> 16) | (pair << 16);
	asm volatile("" : "+r"(pair));  // The compiler would swap in the loop.
	return pair;
}
__device__ __forceinline__ __half2 swapped(const __half2 pair) { return bitsHalf2(swapped(half2Bits(pair))); }

__device__ __forceinline__ Pixel2State swapped(const Pixel2State& r)
{
	return {swapped(r.T), swapped(r.rec), swapped(r.ahead), {swapped(r.dlp[0]), swapped(r.dlp[1]), swapped(r.dlp[2])}};
}

template <int P>
__device__ __forceinline__ BucketPixel2Gate gatePixel2(const SlotSplat& s, const uint32_t ahead)
{
	BucketPixel2Gate gate;
	constexpr int kFirst = rowOfPair(P, 0), kSecond = rowOfPair(P, 1);
	const float u0 = kFirst == 0 ? s.powers.u : fmaf(s.conic.u_y, -(float)kFirst, s.powers.u);
	const float u1 = fmaf(s.conic.u_y, -(float)kSecond, s.powers.u);
	gate.u = __floats2half2_rn(u0, u1);
	// Before the last contributor the top bits push the power below the gate: one compare for both.
	const uint32_t power2 = packHalf2(s.powers.peak - u0 * u0, s.powers.peak - u1 * u1);
	const __half2 power = bitsHalf2(power2 | (ahead & 0xe000e000u));
	gate.valid = __hge2_mask(power, __float2half2_rn(kMinAlphaLog2));
	gate.alpha = bitsHalf2(half2Bits(h2exp2Approx(power)) & gate.valid);
	return gate;
}

template <bool ABS_GRAD, bool HAS_MAXT_HIT, int P>
__device__ __forceinline__ void bucketBlendPixel2(const BucketPixel2Gate& gate, const SlotSplat& s, Pixel2State& r,
	BucketSums& sums, const uint32_t maxT_gate)
{
	const __half2 alpha = gate.alpha, T = gate.T;
	const __half2 dchannel_dcolor = __hmul2(alpha, T);
	#pragma unroll
	for (int ch = 0; ch < NUM_CHANNELS; ++ch)
		sums.grad_color[ch] = __hfma2(dchannel_dcolor, r.dlp[ch], sums.grad_color[ch]);
	const __half2 colors[3] = {__halves2half2(__low2half(s.color.rg), __low2half(s.color.rg)),
		__halves2half2(__high2half(s.color.rg), __high2half(s.color.rg)),
		__halves2half2(__low2half(s.color.bo), __low2half(s.color.bo))};
	const __half2 delta = pixelGradientDot(colors, r.dlp, __hneg2(r.rec));
	r.rec = __hfma2(alpha, delta, r.rec);
	const __half2 d_power = __hmul2(dchannel_dcolor, delta);

	sums.d_power[P] = d_power;
	if constexpr (ABS_GRAD)
	{
		const __half2 gradient_x = __hfma2(s.abs_terms.u_x, gate.u, s.abs_terms.vv);
		sums.s_ax = __hfma2(__habs2(d_power), __habs2(gradient_x), sums.s_ax);
		sums.s_ay = __hfma2(__habs2(d_power), __habs2(gate.u), sums.s_ay);
	}
	if constexpr (HAS_MAXT_HIT)
		sums.maxT_hit |= __hgt2_mask(T, bitsHalf2(maxT_gate)) & gate.valid;
}

template <int P>
__device__ __forceinline__ Splat2Gates gateSplat2Pixel2(const SlotSplat (&splats)[2], Pixel2State& r)
{
	Splat2Gates g;
	g.splats[0] = gatePixel2<P>(splats[0], r.ahead);
	g.splats[1] = gatePixel2<P>(splats[1], r.ahead + 0x20002u);
	r.ahead += 0x40004u;
	const __half2 through = __hsub2(toHalf2(1.0f), g.splats[1].alpha);
	// Vulkan lets exp2 return a step more than 255/256: with 2^-18 on top the reciprocal still is a half.
	const __half2 product = __hfma2(__hsub2(toHalf2(1.0f), g.splats[0].alpha), through, toHalf2(0x1p-18f));
	r.T = g.splats[1].T = __hmul2(r.T, h2rcp(product));
	g.splats[0].T = __hmul2(r.T, through);
	return g;
}

template <bool ABS_GRAD, bool HAS_MAXT_HIT, int P>
__device__ __forceinline__ void blendSplat2Pixel2(const SlotSplat (&splats)[2], Pixel2State& r,
	BucketSums (&sums)[2], const uint32_t maxT_gate)
{
	const Splat2Gates gates = gateSplat2Pixel2<P>(splats, r);
	bucketBlendPixel2<ABS_GRAD, HAS_MAXT_HIT, P>(gates.splats[0], splats[0], r, sums[0], maxT_gate);
	bucketBlendPixel2<ABS_GRAD, HAS_MAXT_HIT, P>(gates.splats[1], splats[1], r, sums[1], maxT_gate);
}

// All loads of a kind go out before the first is waited for.
__device__ __forceinline__ void prepareSlots(const uint32_t side, const uint32_t column, const int (&gids)[kLaneSlots],
	const uint32_t filled, const uint32_t steps, const int bucket_shift, const float y_pix_base,
	const Mean2DConicOpacity* __restrict__ means2D_conic_opacity, const RGBOpacity* __restrict__ rgb_opacity)
{
	extern __shared__ PreparedSlot slots[];
	Mean2DConicOpacity geometry[kLaneSlots];
	RGBOpacity appearance[kLaneSlots];
	#pragma unroll
	for (uint32_t k = 0u; k < kLaneSlots; ++k)
		if (column + k * kHalfWarp < filled)
		{
			geometry[k] = means2D_conic_opacity[gids[k]];
			appearance[k] = rgb_opacity[gids[k]];
		}
	#pragma unroll
	for (uint32_t k = 0u; k < kLaneSlots; ++k)
	{
		const uint32_t s = column + k * kHalfWarp;
		if (s >= steps)
			continue;
		PreparedSlot& slot = slots[(side << bucket_shift) + s];
		if (s >= filled)
		{
			slot = {{0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, 0, {bitsHalf2(0u), bitsHalf2(kUnseen)}};
			continue;
		}
		slot = {{geometry[k].xy.x, geometry[k].xy.y - y_pix_base}, conicSquares(unpackCholesky(geometry[k])), gids[k],
			appearance[k]};
	}
	__syncwarp();
}

template <RenderVariant VARIANT, bool CAMERA_BATCH>
__global__ void __launch_bounds__(kBucketThreads)
renderCUDA(const __grid_constant__ LiveBuckets live_buckets, const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H, const TileGrid tiles, const uint32_t* __restrict__ bucket_offsets,
	const uint2* sampled_T_ar,
	const Mean2DConicOpacity* __restrict__ means2D_conic_opacity, const RGBOpacity* __restrict__ rgb_opacity,
	const uint32_t* __restrict__ n_contrib, const float3 background,
	const __half2* __restrict__ out_color, const uint32_t* __restrict__ dL_dpixels_px2,
	Mean2DConicColorGrad* __restrict__ dL_dmean2D_conic_color, float* __restrict__ dL_dopacity,
	const uint32_t maxT_gate, const float pair_inv_scale)
{
	constexpr bool ABS_GRAD = VARIANT != RenderVariant::kPlain, HAS_MAXT_HIT = VARIANT == RenderVariant::kStatistics;
	constexpr int kOpacityStride = opacityStride(ABS_GRAD, HAS_MAXT_HIT);
	const uint32_t lane = threadIdx.x;
	const uint32_t side = lane / kHalfWarp, column = lane % kHalfWarp;
	extern __shared__ PreparedSlot slots[];
	point_list = evictFirst(point_list);
	n_contrib = evictFirst(n_contrib);
	out_color = evictFirst(out_color);
	dL_dpixels_px2 = evictFirst(dL_dpixels_px2);
	const uint32_t live = live_buckets.status->live_buckets;
	const int bucket_shift = (int)live_buckets.status->bucket_shift;

	const uint32_t nth = kBucketsPerGroup * blockIdx.x;
	const uint2 entry = liveBucket(live_buckets, bucket_offsets, tiles, nth + side, live);
	const uint32_t count = entry.y >> 16, number = entry.y & 0xffffu;
	const TileCamera tile = tileCamera(entry.x, tiles, CAMERA_BATCH);
	const uint2 origin = {tile.tile_x * BLOCK_X, tile.tile_y * BLOCK_Y};
	const float x_pix = (float)(origin.x + (int)column), y_pix_base = (float)(origin.y + BLOCK_Y / 2);
	const uint32_t bucket = bucket_offsets[entry.x] + number;
	const uint32_t begin = number << bucket_shift, length = 1u << bucket_shift;
	const uint32_t end = ranges[entry.x].x + begin + count;
	int gids[kLaneSlots]; // Ahead of the pixel states, whose loads hide the wait for these.
	#pragma unroll
	for (uint32_t k = 0u; k < kLaneSlots; ++k)
		if (const uint32_t s = column + k * kHalfWarp; s < count)
			gids[k] = (int)point_list[end - 1u - s];
	Pixel2State states[kBucketLanePixel2];
	#pragma unroll
	for (uint32_t p = 0u; p < kBucketLanePixel2; ++p)
		states[p] = count == 0u ? Pixel2State{} : loadLanePixelStates(origin, tile.cam, column, placeOfPair(p),
			bucket, begin, length, W, H, sampled_T_ar, n_contrib, background, out_color, dL_dpixels_px2);
	const BucketReduction reduction = bucketReductionLane<ABS_GRAD>(lane, W, H, pair_inv_scale, dL_dmean2D_conic_color,
		dL_dopacity, kOpacityStride);
	// The shuffles in the loop need one length for all lanes; the maximum shows the compiler that it is one.
	const uint32_t steps = ((__reduce_max_sync(kFullMask, entry.y) >> 16) + 1u) & ~1u;
	prepareSlots(side, column, gids, count, steps, bucket_shift, y_pix_base, means2D_conic_opacity, rgb_opacity);
	states[2] = swapped(states[2]);
	states[3] = swapped(states[3]);
	// The half-warp has read these states, by the barrier in prepareSlots, and nothing else reads them.
	if (count != 0u)
	{
		const uint2* const states_end = sampled_T_ar + (bucket + 1u) * BLOCK_SIZE;
		discardLine(states_end - BLOCK_SIZE, states_end, states_end, column);
	}
	#pragma unroll
	for (Pixel2State& state : states)
		state.ahead = state.ahead * 2u - (2u * count - 1u) * 0x10001u;
	uint32_t slot_index = side << bucket_shift;
	for (uint32_t step = 0u; step < steps; step += 2u, slot_index += 2u)
	{
		const SlotSplat splats[2] = {slotSplat<ABS_GRAD>(slots[slot_index], x_pix),
			slotSplat<ABS_GRAD>(slots[slot_index + 1u], x_pix)};
		BucketSums sums[2];
		blendSplat2Pixel2<ABS_GRAD, HAS_MAXT_HIT, 0>(splats, states[0], sums, maxT_gate);
		blendSplat2Pixel2<ABS_GRAD, HAS_MAXT_HIT, 1>(splats, states[1], sums, maxT_gate);
		blendSplat2Pixel2<ABS_GRAD, HAS_MAXT_HIT, 2>(splats, states[2], sums, maxT_gate);
		blendSplat2Pixel2<ABS_GRAD, HAS_MAXT_HIT, 3>(splats, states[3], sums, maxT_gate);
		#pragma unroll
		for (int k = 0; k < 2; ++k)
			bucketReduceGaussian<ABS_GRAD, HAS_MAXT_HIT>(reduction, lane, splats[k], sums[k], dL_dopacity);
	}
}

constexpr int kProjectedGradZeroThreads = kZeroBlockSplats * kRecordFloats / 4;
__device__ __forceinline__ void startBackward(BucketStatus* __restrict__ status, const BackwardLaunch& backward)
{
	uint32_t live = 0u;
	for (uint32_t list = 0u; list < kBucketLists; ++list)
	{
		const uint32_t count = status->bucket_lists[list];
		status->bucket_lists[list] = live;
		live += count;
	}
	status->live_buckets = live;
	startSized(backward, blocksFor(live, kBucketsPerGroup));
}

__global__ void __launch_bounds__(kProjectedGradZeroThreads) zeroVisibleProjectedGradsCUDA(
	const int B, const unsigned int* __restrict__ visible_splats, BucketStatus* __restrict__ status,
	float* __restrict__ dL_dmean2D_conic_color, float* __restrict__ dL_dopacity, const int opacity_stride,
	float* __restrict__ entropy_reciprocals, const __grid_constant__ BackwardLaunch backward)
{
	const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < B)
		entropy_reciprocals[i] = rcpApprox(float(max(visible_splats[1 + i], 1u)));
	if (i == 0u)
		startBackward(status, backward);
	if (status->overflow != 0u)
		return;
	const unsigned int splats = *visible_splats;
	if (i < 2u * splats)
		reinterpret_cast<float4*>(dL_dmean2D_conic_color)[i] = {};
	if (4u * i < opacity_stride * splats)
		reinterpret_cast<float4*>(dL_dopacity)[i] = {};
}

void CudaRasterizer::clearProjectedGrads(const Rasterizer::ForwardResult& drawn, const ProjectedGrads& grads,
	float* entropy_reciprocals, launch_graph::List& list)
{
	list.addSized<ClearLaunch>(drawn.buckets_record, zeroVisibleProjectedGradsCUDA, dim3(kProjectedGradZeroThreads), 0u,
		drawn.cams.B, drawn.binning.counts + kVisible, drawn.input.live_buckets.status,
		reinterpret_cast<float*>(grads.mean2D_conic_color), grads.opacity, grads.opacity_stride, entropy_reciprocals,
		BackwardLaunch{});
}

template <bool CAMERA_BATCH>
static decltype(&renderCUDA<RenderVariant::kPlain, CAMERA_BATCH>) backwardKernel(const RenderVariant variant)
{
	switch (variant)
	{
	case RenderVariant::kStatistics: return renderCUDA<RenderVariant::kStatistics, CAMERA_BATCH>;
	case RenderVariant::kAbsMean: return renderCUDA<RenderVariant::kAbsMean, CAMERA_BATCH>;
	case RenderVariant::kPlain: break;
	}
	return renderCUDA<RenderVariant::kPlain, CAMERA_BATCH>;
}
static auto backwardKernel(const int B, const RenderVariant variant)
{
	return B > 1 ? backwardKernel<true>(variant) : backwardKernel<false>(variant);
}

void BACKWARD::render(const Rasterizer::ForwardResult& drawn, const uint32_t* dL_dpixels_px2,
	const ProjectedGrads& grads, const RenderVariant variant, uint32_t freq_transmittance_gate, const int clear_record,
	launch_graph::List& list)
{
	const FORWARD::RenderInput& in = drawn.input;
	const float3 background = {in.bg_color[0], in.bg_color[1], in.bg_color[2]};
	list.addSized<BackwardLaunch>(clear_record, backwardKernel(drawn.cams.B, variant), dim3(kBucketThreads),
		(unsigned int)(kBucketsPerGroup * (sizeof(PreparedSlot) << drawn.max_bucket_shift)),
		in.live_buckets, in.ranges, in.point_list, in.W, in.H, tileGrid(in.W, in.H), in.bucket_offsets, in.sampled_T_ar,
		in.means2D_conic_opacity, in.rgb_opacity, in.n_contrib, background, static_cast<const __half2*>(in.out_color),
		dL_dpixels_px2, grads.mean2D_conic_color, grads.opacity, freq_transmittance_gate,
		1.0f / pixelGradientScale(in.H * in.W));
}

void BACKWARD::loadTrainingKernels(int B, RenderVariant launched_variant)
{
	loadKernels("backward kernel load", backwardKernel(B, launched_variant), zeroVisibleProjectedGradsCUDA);
	loadStepKernels(B);
}
