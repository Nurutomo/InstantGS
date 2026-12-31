#pragma once
#include "common/constants.h"

IGS_CONST int kDownscaleTileW = 32, kDownscaleTileRows = 80;  // Columns of the smaller image, rows of the larger one.

struct DownscaleSizes
{
	int in_w, in_h, out_w, out_h;
	int tile_h, taps_x, taps_y;
};

#ifdef __cplusplus
#include <vector>

// The tables of x, then those of y. A window holds its first pixel in the low half and its count above.
struct DownscalePlan
{
	DownscaleSizes sizes;
	std::vector<int> windows;
	std::vector<float> weights;
};

DownscalePlan downscalePlan(int in_h, int in_w, int out_h, int out_w);
#endif
