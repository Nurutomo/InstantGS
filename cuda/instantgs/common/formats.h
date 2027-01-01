#pragma once

#include "common/constants.h"

constexpr int kShChannels = 3;
constexpr int kShRestValues = kShRestCoefficients * kShChannels;

namespace FORWARD
{
	enum class Variant { kTraining, kTrainingBatch, kRender, kRenderFP16 };
	constexpr bool storesTraining(Variant v) { return v == Variant::kTraining || v == Variant::kTrainingBatch; }
}

constexpr int NUM_CHANNELS = kShChannels;
static_assert(NUM_CHANNELS == 3);
struct CameraImageIndices { int index[kMaxBatchViews]; };

template <typename Integer>
constexpr Integer horizontalTiles(Integer width) { return (width + BLOCK_X - 1) / BLOCK_X; }

template <typename Integer>
constexpr Integer verticalTiles(Integer height) { return (height + BLOCK_Y - 1) / BLOCK_Y; }

template <typename Integer>
constexpr Integer exponentBlocks(Integer gaussian_count)
{
	return (gaussian_count + kExponentBlockGaussians - 1) / kExponentBlockGaussians;
}

template <typename Integer>
constexpr Integer wholeExponentBlocks(Integer gaussian_count)
{
	return exponentBlocks(gaussian_count) * kExponentBlockGaussians;
}

using DensificationViewCount = unsigned short;
static_assert(sizeof(DensificationViewCount) * 8 == kDensificationCountBits);

struct alignas(4) FreqStats { unsigned short accum_view_count, eta_high_count, eta_low_count, split_k[3]; };
struct alignas(4) ProbeCount { unsigned short seen, high; };

// Rows of vertical pixel pairs in an H-row pixel-pair image: two pixel rows per half2 word.
template <typename Integer>
constexpr Integer pixel2Rows(const Integer H) { return (H + 1) >> 1; }

constexpr int64_t drawPixels(const int views, const int width, const int height)
{
	return int64_t{views} * width * 2 * pixel2Rows(height);
}
