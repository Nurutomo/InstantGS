#include "training/downscale.h"
#include <algorithm>
#include <cmath>
#include <c10/util/Exception.h>

// Adds one axis of PyTorch's _upsample_bilinear2d_aa (aten/src/ATen/native/cuda/UpSample.cuh) and returns its taps.
static int resizeAxis(DownscalePlan& plan, int in, int out)
{
	const float scale = (float)in / (float)out;
	const float support = std::max(scale, 1.0f);
	const int taps = (int)std::ceil(support) * 2 + 1;
	const float inv_scale = (float)(1.0 / support);
	for (int i = 0; i < out; ++i)
	{
		const float centre = (float)i + 0.5f;
		const int first = std::max((int)(std::fma(centre, scale, -support) + 0.5f), 0);
		const int count = std::min((int)(std::fma(centre, scale, support) + 0.5f), in) - first;
		plan.windows.push_back(first | count << 16);
		plan.weights.resize(plan.weights.size() + taps);
		float* const w = plan.weights.data() + plan.weights.size() - taps;
		const float offset = std::fma(-centre, scale, (float)first);
		float total = 0.0f;
		for (int j = 0; j < count; ++j)
		{
			const float x = std::fabs(((float)j + offset + 0.5f) * inv_scale);
			w[j] = x < 1.0f ? 1.0f - x : 0.0f;
			total += w[j];
		}
		for (int j = 0; j < count; ++j)
			w[j] /= total;
	}
	return taps;
}

DownscalePlan downscalePlan(int in_h, int in_w, int out_h, int out_w)
{
	DownscalePlan plan;
	const int taps_x = resizeAxis(plan, in_w, out_w), taps_y = resizeAxis(plan, in_h, out_h);
	TORCH_CHECK_VALUE(std::max(in_w, in_h) <= 1 << 16, "image sides must be at most ", 1 << 16,
		", got ", in_w, "x", in_h);
	const float scale = (float)in_h / (float)out_h;
	TORCH_CHECK_VALUE(taps_y <= kDownscaleTileRows, "downscale factor must be at most ", kDownscaleTileRows / 2 - 1,
		", got ", scale);
	// The windows of n rows cover at most (n - 1) * scale + taps rows of the larger image.
	const int tile_h = std::min(kDownscaleTileW, 1 + (int)((float)(kDownscaleTileRows - taps_y) / scale));
	plan.sizes = {in_w, in_h, out_w, out_h, tile_h, taps_x, taps_y};
	return plan;
}
