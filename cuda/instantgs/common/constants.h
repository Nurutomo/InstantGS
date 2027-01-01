// Numbers and small functions on which the CUDA and the Slang kernels must agree: all three compilers read this file.
#pragma once

#ifdef __cplusplus
#include <cstdint>
#define IGS_CONST static constexpr
#else
#define IGS_CONST static const
#endif

IGS_CONST float kLog2e = 1.4426950408889634f;
IGS_CONST float SH_C0 = 0.28209479177387814f, kSsimC1 = 1e-4f, kSsimC2 = 9e-4f;
IGS_CONST float kNearPlane = 0.2f, kFilterVariance = 0.1f;
// A Gaussian passed at the near plane gets a splat this wide (4,919 px) and veils the whole view: it is not drawn.
IGS_CONST float kMaxSplatVariance = 2.42e7f;
// The filter keeps a true determinant at twice this times the larger variance or more: one below is rounding.
IGS_CONST float kMinSplatVariance = 0.5f * kFilterVariance;
IGS_CONST int kMinAlphaExponent = 8, kInverseMinAlpha = 1 << kMinAlphaExponent;
IGS_CONST float kMinAlphaLog2 = -kMinAlphaExponent;
IGS_CONST float kOffGridExtent = 11.1f, kOffGridVarianceMargin = 1.001f, kOffGridSlack = 16.0f;
IGS_CONST float kOffGridMaxVariance = 1.0e4f;
IGS_CONST float kOffGridCovarianceExtent = kOffGridExtent * kOffGridVarianceMargin * (1.0f + 1.0f / 2048.0f);
IGS_CONST float kBoundsMargin = 1.001f;
IGS_CONST float kProbeLossEpsilon = 1.0e-12f;
IGS_CONST float kRotationNormSquaredFloor = 1e-24f;
struct LossWeights { float ssim, l1, l2; };
struct AdamValues
{
	float xyz_step, dc_step, sh_step, opacity_step, scale_step, rotation_step, opacity_raw_lr, entropy_weight;
	float beta1, beta2, eps, inv_bias_correction2_sqrt, scale_reg_raw_lr, scale_reg_coefficient, ema_weight;
	uint32_t adam_step;
};
struct StructureSelection
{
	float probe_split_ratio_threshold, probe_loss_ratio_threshold, structure_child_opacity_scale,
		structure_child_scale_power, split_ratio_grad_threshold, split_ratio_threshold, prune_ratio_threshold,
		structure_grad_threshold, structure_grad_abs_threshold, dense_extent_threshold, importance_score_threshold;
};
struct LongAxisSplit
{
	float threshold, child_opacity_scale, child_offset, log_long_axis_scale, log_other_axis_scale;
};
struct FreqSettings
{
	float opacity_threshold, grad_threshold2, eta_high_threshold, eta_low_threshold, probe_radius;
};
IGS_CONST int kStripHalo = 2;  // Two windows of 3 pixels in a row: the statistics, then their derivatives.
IGS_CONST int kTreeFanOutBits = 5, kTreeFanOut = 1 << kTreeFanOutBits, kTreeBoxSize = kTreeFanOut;
IGS_CONST uint32_t ancestorIndex(const uint32_t leaf, const int levels) { return leaf >> (kTreeFanOutBits * levels); }
IGS_CONST uint32_t levelCount(const uint32_t P, const int level)
{
	return ((P - 1u) >> (kTreeFanOutBits * (level + 1))) + 1u;
}
IGS_CONST uint32_t levelOffset(const uint32_t P, const int level)
{
	uint32_t offset = 0u;
	for (int below = 0; below < level; ++below)
		offset += levelCount(P, below);
	return offset;
}
IGS_CONST int topLevel(const uint32_t P)
{
	int top = 0;
	while (levelCount(P, top) > uint32_t(kTreeFanOut)) ++top;
	return top;
}
IGS_CONST int kHilbertBits = 10;

#define BLOCK_X 16
#define BLOCK_Y 8
#define BLOCK_SIZE (BLOCK_X * BLOCK_Y)
IGS_CONST int kMaxBatchViews = 8;
IGS_CONST int kBlockBoundsViews = 2;
struct ViewIntrinsics { float limx, limy, focal_x, focal_y; };
struct OffGridBounds { float grid_max_x, grid_max_y, slack_max_x, slack_max_y, tmax_rotation, tmax_covariance; };
struct AxisLimits { float edge_slope, max_slope, deviation_scale; };
// Threads of a block or group.
IGS_CONST int kPreprocessThreads = 128, kLargeSplatThreads = 128, kSortThreads = 64, kLongSortThreads = 256;
IGS_CONST int kClearThreads = 256, kStatisticsThreads = 128, kDensityThreads = 256, kHilbertThreads = 256;
IGS_CONST int kBoundsBlocks = 64;
IGS_CONST int kLargeSplatTiles = 64, kMantissaBits = 3;
IGS_CONST int kMinBucketShift = 4, kMidBucketShift = 5, kMaxBucketShift = 6;
IGS_CONST uint32_t kLengthBins = 32u << kMantissaBits, kPlanBinWords = 2u * kLengthBins;
IGS_CONST uint32_t kPlanChunk = kLengthBins, kPlanChunkWords = kMaxBucketShift - kMinBucketShift + 1;
// plan_sums: tiles per length bin, tiles of each bin already placed, then the sums of each chunk.
IGS_CONST uint32_t chunkAt(const uint32_t chunk) { return kPlanBinWords + kPlanChunkWords * chunk; }
IGS_CONST int kSortSlotBits = 9;
IGS_CONST uint32_t kSortCap = 1u << kSortSlotBits, kLongSortCap = 2048u, kLongSortPart = 1536u;
IGS_CONST int kPairsPerSpilled = 4;
IGS_CONST int kFloatMantissaMask = 0x7fffff, kFloatExponentShift = 23, kFloatExponentBias = 127;
IGS_CONST int kExponentBlockGaussians = 32, kMinBlockExponent = -126;
// A gradient record: mean x y, conic a b c, r g b. Behind the records of all splats, for each: opacity, abs mean x y,
// max-T hit, as far as the draw needs them.
IGS_CONST int kRecordFloats = 8, kAbsMean = 1, kMaxTHit = 3;
// The step of a statistics draw leaves covariance xx, xy, yy and view depth last in each nonzero gradient record.
IGS_CONST int kCov2DDepth = kRecordFloats - 4;
IGS_CONST int opacityStride(const bool abs_grad, const bool statistics) { return statistics ? 4 : abs_grad ? 3 : 1; }
// Words of a Gaussian's moments and of the exponents of a block of 32. A moment word holds two of the components of
// xyz, opacity, scale and rotation. Exponents: a word of first moments, a word of roots.
IGS_CONST int kMomentComponents = 11, kMomentWords = (kMomentComponents + 1) / 2, kMomentExponentWords = 8;
IGS_CONST int kXyzExponents = 0, kOpacityExponents = 2, kScaleExponents = 4, kRotationExponents = 6;
IGS_CONST int momentField(const int n) { return n < 3 ? 0 : n < 4 ? 1 : n < 7 ? 2 : 3; }
IGS_CONST int momentComponent(const int n) { return n < 3 ? n : n < 4 ? 0 : n < 7 ? n - 4 : n - 7; }
IGS_CONST int kExponentMantissaCutoff = 0x600000, kShRestExponentMantissaCutoff = 0x7e0000;
IGS_CONST int kShRestSmallMantissaShift = 6;
IGS_CONST float kHalfMaxFinite = 65504.0f, kHalfColorScale = 128.0f, kHalfColorInvScale = 1.0f / kHalfColorScale;
IGS_CONST int kImageByteMax = 255;
IGS_CONST float kImageRoundingOffset = 0.5f;
// n_contrib: the rank of the pixel's last contributor from 1 on, or the end of the last four that it blended, at most
// the mask, 0 for none; above it the transmittance behind that contributor, FP16 without sign.
IGS_CONST int kContributorBits = 17, kContributorMask = (1 << kContributorBits) - 1;
IGS_CONST int kColorFlush = 64, kColorFlushMask = kColorFlush - 1, kTileSplitMin = 128, kBlendChunkSize = 16;
// live_buckets: the full ones of a view from its first bucket on, then from bucket_cap on kPartialBins lists of the
// tiles' last buckets by length. backward goes view by view, then from the longest of the last buckets on.
IGS_CONST uint32_t kPartialBins = 8u, kBucketLists = kMaxBatchViews + kPartialBins, kBucketsPerGroup = 2u;
// The opacity exponent -100 as a half: pads the shorter bucket of a pair, too faint for any pixel.
IGS_CONST uint32_t kUnseen = 0xd640u << 16;
IGS_CONST int kStructureLevels = 4, kStructureBands = kStructureLevels - 1;
IGS_CONST int kBlurTileW = 32, kStructureMapGroupW = 32, kStructureMapGroupH = 8;
// Rows of a block of the structure blurs: a macro, as Slang takes no function for the size of an array.
#define BLUR_TILE_H(products, down, radius) ((products) ? 16 : (down) ? 32 : (radius) == 7 ? 64 : 48)
IGS_CONST float kOpacityCeiling = 0.8f;
IGS_CONST int kSplitKMax = 0xffff;
IGS_CONST int kDensificationStatsWords = 3, kFreqStatsWords = 3;
// The last densification statistic, from the low bits: views, whether one saw the Gaussian, first step of its moments.
IGS_CONST int kDensificationCountBits = 16, kDensificationViewLimit = (1 << kDensificationCountBits) - 1;
IGS_CONST int kMomentStartStepShift = kDensificationCountBits + 1;
// A split restarts the moments of its parents and children: their entries in the ordered list have this bit.
IGS_CONST uint32_t kMomentReset = 0x80000000u;
IGS_CONST int kEvClone = 0, kEvSplit = 1, kEvTotal = 2, kEvGridOverflow = 3, kEvFits = 4, kEvSurvivors = 5;
IGS_CONST int kEvCount = 6;
IGS_CONST int kProbeAxisCells = 3, kProbePlaneCells = kProbeAxisCells * kProbeAxisCells;
IGS_CONST int kProbeCells = kProbePlaneCells * kProbeAxisCells;
IGS_CONST uint32_t kPruneGroup = 4096u;
IGS_CONST uint32_t kPruneBits = 11u, kPruneLastBits = 10u;
// select_work: a histogram for each digit, the cut (key, rank, count), the ties of each group.
IGS_CONST uint32_t kPruneCut = (2u << kPruneBits) + (1u << kPruneLastBits), kPruneTies = kPruneCut + 3u;

IGS_CONST int kAdamRgbStreamStride = 3, kAdamStreamShRoot = 0, kAdamStreamShRest = 128;
IGS_CONST int kAdamStreamXyz = 64, kAdamStreamDc = 72, kAdamStreamOpacity = 80;
IGS_CONST int kAdamStreamScale = 88, kAdamStreamRotation = 96;
IGS_CONST int kGatherStreamShRoot = 256, kGatherStreamShRest = 288, kGatherStreamMainRoot = 336;

IGS_CONST uint32_t neededPairs(const uint32_t pairs, const uint32_t spilled, const uint32_t large_parts)
{
	const uint32_t by_spill = uint32_t(kPairsPerSpilled) * spilled;
	const uint32_t by_large = uint32_t(kLargeSplatTiles + 1) * large_parts;
	const uint32_t least = pairs > by_spill ? pairs : by_spill;
	return least > by_large ? least : by_large;
}

IGS_CONST uint32_t tileSplitLength(const uint32_t pairs, const uint32_t pairs_per_tile_split)
{
	const uint32_t m = BLOCK_SIZE * pairs_per_tile_split;
	const uint32_t length = (pairs / m + (pairs % m + (BLOCK_SIZE - 1u) * pairs_per_tile_split) / m) * BLOCK_SIZE;
	return length > kTileSplitMin ? length : kTileSplitMin;
}
IGS_CONST bool tileIsSplit(const uint32_t pairs, const uint32_t tile_split_len) { return pairs > 2u * tile_split_len; }
IGS_CONST uint32_t tileSplitCount(const uint32_t pairs, const uint32_t tile_split_len)
{
	return tileIsSplit(pairs, tile_split_len) ? (pairs + tile_split_len - 1u) / tile_split_len : 0u;
}
// The last part begins earlier by the whole buckets of the largest size that it is short of.
IGS_CONST int tileSplitBegin(const int depth, const int tile_split_len, const int n, const int p)
{
	static_assert(kTileSplitMin % BLOCK_SIZE == 0, "a split part is whole blocks");
	static_assert(kColorFlush == 1 << kMaxBucketShift && BLOCK_SIZE % kColorFlush == 0,
		"color flushes and part starts are bucket starts");
	static_assert((1 << kMinBucketShift) % kBlendChunkSize == 0, "buckets start at blend chunks");
	const int begin = p * tile_split_len, missing = n * tile_split_len - depth;
	return p == n ? depth : p == n - 1 ? begin - (missing & -(1 << kMaxBucketShift)) : begin;
}
IGS_CONST int tileBucketShift(const uint32_t pairs, const uint32_t light_pairs, const uint32_t heavy_pairs)
{
	return pairs < light_pairs ? kMinBucketShift : pairs >= heavy_pairs ? kMaxBucketShift : kMidBucketShift;
}
IGS_CONST uint32_t longTileParts(const uint32_t pairs)
{
	return pairs <= kLongSortCap ? 1u : (pairs + kLongSortPart - 1u) / kLongSortPart;
}
IGS_CONST uint32_t bucketsOf(const uint32_t count, const int shift) { return (count + (1u << shift) - 1u) >> shift; }

IGS_CONST int visibilityWords(const int gaussian_count) { return (gaussian_count + 31) >> 5; }
IGS_CONST bool viewVisible(const uint32_t views, const uint32_t view) { return ((views >> view) & 1u) != 0u; }
IGS_CONST int shRestCoefficients(const int degree) { return (degree + 1) * (degree + 1) - 1; }
IGS_CONST int kShMaxDegree = 3, kShRestCoefficients = (kShMaxDegree + 1) * (kShMaxDegree + 1) - 1;
IGS_CONST int kShRestWords = 3 * kShRestCoefficients / 4, kShRestRows = 3 * kShRestCoefficients + 2;  // 2: exponents.

IGS_CONST int probeCellX(const int index) { return index / kProbePlaneCells; }
IGS_CONST int probeCellY(const int index) { return (index / kProbeAxisCells) % kProbeAxisCells; }
IGS_CONST int probeCellZ(const int index) { return index % kProbeAxisCells; }

IGS_CONST uint32_t pcgHash(const uint32_t input)
{
	const uint32_t state = input * 747796405u + 2891336453u;
	const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
	return (word >> 22u) ^ word;
}
IGS_CONST float hashUniform(const uint32_t hash) { return float(hash >> 8u) * 5.9604644775390625e-8f; }
IGS_CONST uint32_t roundingBits(const uint32_t step, const uint32_t stream, const uint32_t gaussian)
{
	return (pcgHash(step) + gaussian * 2882110345u + stream * 2360945575u) >> 8;
}

IGS_CONST int blockExponent(const uint32_t bits, const int mantissa_cutoff, const int shift)
{
	const int biased = int((bits + (kFloatMantissaMask - mantissa_cutoff)) >> kFloatExponentShift);
	const int exponent = biased - kFloatExponentBias - shift;
	return exponent > kMinBlockExponent ? exponent : kMinBlockExponent;
}
IGS_CONST int blockExponent(const uint32_t bits) { return blockExponent(bits, kExponentMantissaCutoff, 8); }
IGS_CONST int shRestExponent(const uint32_t bits)
{
	return blockExponent(bits, kShRestExponentMantissaCutoff, kShRestSmallMantissaShift);
}
IGS_CONST uint32_t packExponents(const int e0, const int e1, const int e2, const int e3)
{
	return (uint32_t(e0) & 0xffu) | ((uint32_t(e1) & 0xffu) << 8)
		| ((uint32_t(e2) & 0xffu) << 16) | (uint32_t(e3) << 24);
}

struct Divisor { uint32_t d, reciprocal; };
IGS_CONST Divisor divisor(const uint32_t d) { return {d, d != 0u ? 0xffffffffu / d : 0u}; }

// Bucket states lie in pairs of a pixel and the one below it.
IGS_CONST uint32_t bucketStateIndex(const uint32_t i)
{
	return (i & ~(2u * BLOCK_X - 1u)) | ((i << 1) & (2u * BLOCK_X - 2u)) | ((i / BLOCK_X) & 1u);
}
