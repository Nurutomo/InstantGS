#pragma once
#include "rasterizer/rasterizer.h"
#include "training/storage/storage_kernels.h"

struct FreqCamera : ViewIntrinsics
{
	const __half* map;   // dominant frequency sqrt(lambda_max) of the structure tensor
	float viewmatrix[16];
	unsigned int seed_hash[2];
	float inv_focal_x, inv_focal_y;
};

struct FreqStatsArgs : STORAGE::GaussianTensors
{
	int views, n_points, H, W;
	const uint2* visibility_slots;
	const Mean2DConicOpacity* means2D_conic_opacity;
	const float *dL_dmean2D_conic_color, *dL_dopacity;
	const uint32_t* dL_dpixels_px2;
	FreqSettings freq;
	float grad_scale;
	const unsigned int* overflow_flag;
	FreqCamera cams[kMaxBatchViews];
};

namespace STATISTICS
{
void updateFreqStats(const FreqStatsArgs& args, bool probes, launch_graph::List& list);
void loadFreqStatsKernels(bool probes);

}
