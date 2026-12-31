#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include "common/formats.h"

enum class RenderVariant { kPlain, kAbsMean, kStatistics };
inline RenderVariant renderVariant(const bool abs_grad, const bool statistics)
{
	return statistics ? RenderVariant::kStatistics : abs_grad ? RenderVariant::kAbsMean : RenderVariant::kPlain;
}

inline size_t gradWords(const size_t cap, const int opacity_stride) { return (kRecordFloats + opacity_stride) * cap; }

constexpr float kFrustumGuard = 1.3f;

inline ViewIntrinsics viewIntrinsics(const int W, const int H, const float tan_fovx, const float tan_fovy)
{
	return {kFrustumGuard * tan_fovx, kFrustumGuard * tan_fovy, W / (2.0f * tan_fovx), H / (2.0f * tan_fovy)};
}

constexpr float imageCentre(const int pixels) { return 0.5f * (float)(pixels - 1); }

inline OffGridBounds offGridBounds(const uint32_t grid_x, const uint32_t grid_y, const float compact_box_mult)
{
	const float gx = (float)(BLOCK_X * grid_x);
	const float gy = (float)(BLOCK_Y * grid_y);
	return {gx, gy, gx + kOffGridSlack, gy + kOffGridSlack, compact_box_mult * kOffGridExtent,
		compact_box_mult * kOffGridCovarianceExtent};
}

inline AxisLimits axisLimits(const float grid_max, const float centre, const float focal, const float slope_limit,
	const float tmax_rotation)
{
	const float margin = kOffGridSlack + 2.0f * std::sqrt(tmax_rotation);
	const float edge_slope = (grid_max - centre + margin) / focal;
	return {edge_slope, std::max(edge_slope, slope_limit), focal / std::sqrt(kOffGridMaxVariance)};
}

namespace instantgs {

struct Frame
{
	int W, H;
	uint32_t views, grid_x, grid_y, tiles;
};

inline Frame frameOf(const int W, const int H, const uint32_t views)
{
	const uint32_t grid_x = (uint32_t)horizontalTiles(W), grid_y = (uint32_t)verticalTiles(H);
	return {W, H, views, grid_x, grid_y, views * grid_x * grid_y};
}

}

namespace CudaRasterizer
{
	struct PairOverflow { int64_t call; };

	struct Cameras
	{
		int B;
		const float* viewmatrix;  // Both on the host: the kernels take them as arguments.
		const float* campos;
		const float* tan_fovx;
		const float* tan_fovy;
		CameraImageIndices image_indices;
		float depth_scale = 0.0f;
	};

	struct ImageSettings
	{
		int width, height;
		const float* background;
	};
}
