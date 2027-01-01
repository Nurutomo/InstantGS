#pragma once
#include <algorithm>
#include <cstdint>
#include "common/formats.h"

constexpr float pixelGradientScale(const int pixels)
{
	int shift = -8;
	for (int p = pixels; p > 1; p >>= 1)
		++shift;
	return (float)(1 << (shift > 0 ? shift : 0));
}

constexpr float probeGradientScale(const int pixels) { return (float)pixels / 3.0f / pixelGradientScale(pixels); }

constexpr LossWeights lossWeights(const int views, const int pixels, const LossWeights& lambda)
{
	const float gradient_scale = (float)views * pixelGradientScale(pixels);
	const float inv_count = 1.0f / (float)((int64_t)views * NUM_CHANNELS * pixels);
	return {-2.0f * lambda.ssim * inv_count * gradient_scale, lambda.l1 * inv_count * gradient_scale,
		2.0f * lambda.l2 * inv_count * gradient_scale};
}

constexpr uint32_t kLossStripsPerProcessor = 32;

struct LossStrips
{
	uint32_t rows, count;
};

// `rows` is even, as a word holds two rows of pixels.
inline LossStrips lossStrips(uint32_t strips_x, uint32_t planes, uint32_t height, uint32_t processors)
{
	const uint32_t card_rows = 2 * kLossStripsPerProcessor * processors;
	const uint32_t rows = std::clamp(2 * ((strips_x * planes * height + card_rows - 1) / card_rows), 8u, 48u);
	return {rows, strips_x * ((height + rows - 1) / rows)};
}
