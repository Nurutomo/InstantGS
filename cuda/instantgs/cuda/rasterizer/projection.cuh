#pragma once

#include "common/cuda.cuh"
#include "common/gaussian.cuh"
#include "rasterizer/rasterizer.h"
#include "rasterizer/projection.h"

__device__ __forceinline__ void storeBlockBounds(CudaRasterizer::BlockBounds* block_bounds, const int idx, const int P,
	const float4* pos_opacity, const vec3* scales)
{
	const bool live = idx < P;
	const auto largest = [live](const float value) {
		return orderedFloat(__reduce_max_sync(kFullMask, live ? orderedBits(value) : 0u));
	};
	const vec3 p = live ? vec3(pos_opacity[idx]) : vec3(0.0f), s = live ? scales[idx] : vec3(0.0f);
	const vec3 hi(largest(p.x), largest(p.y), largest(p.z)), lo(-largest(-p.x), -largest(-p.y), -largest(-p.z));
	const auto [centre, radius] = boundingSphere(lo, hi);
	const float scale = kBoundsMargin * expApprox(largest(fmaxf(s.x, fmaxf(s.y, s.z))));
	if ((threadIdx.x & 31) == 0 && live)
		block_bounds[idx / kExponentBlockGaussians] = {{centre.x, centre.y, centre.z},
			__halves2half2(__float2half_ru(radius), __float2half_ru(scale))};
}

inline TileGrid tileGrid(const int W, const int H)
{
	const uint32_t horizontal_blocks = horizontalTiles(W);
	return {divisor(horizontal_blocks), divisor(horizontal_blocks * verticalTiles(H))};
}

inline float2 lastPixelCentre(const int W, const int H)
{
	return make_float2((float)(W - 1), (float)(H - 1));
}

struct View
{
	float matrix[16];
	vec3 campos;
	ViewIntrinsics intrinsics;
};

inline View cameraView(const CudaRasterizer::Cameras& cams, const int v, const int W, const int H)
{
	const int row = cams.image_indices.index[v];
	View view = {{}, reinterpret_cast<const vec3*>(cams.campos)[row],
		viewIntrinsics(W, H, cams.tan_fovx[v], cams.tan_fovy[v])};
	std::copy_n(cams.viewmatrix + 16 * row, 16, view.matrix);
	return view;
}
