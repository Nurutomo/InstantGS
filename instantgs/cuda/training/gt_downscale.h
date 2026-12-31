#pragma once
#include <cuda_runtime_api.h>
#include "training/downscale.h"

struct DownscaleArgs
{
	const uint8_t* source;
	uint8_t* target;
	const int* windows;
	const float* weights;
	DownscaleSizes sizes;
};

void gtDownscale(const DownscaleArgs& args, cudaStream_t stream);
