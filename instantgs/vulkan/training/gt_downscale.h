#pragma once
#include "common/contract.h"
#include "training/downscale.h"

#ifdef __cplusplus
namespace igs {
#endif

struct DownscaleArgs
{
	Ptr<uint8_t> source, target;
	Ptr<int> windows;
	Ptr<float> weights;
	DownscaleSizes sizes;
};

#ifdef __cplusplus
}
#endif
