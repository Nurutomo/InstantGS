#pragma once

#include "common/math.cuh"
#include "common/gaussian.h"

__forceinline__ __device__ vec4 loadRotation(const float4* rotations, const int idx)
{
	const float4 q = rotations[idx];
	return vec4(q.x, q.y, q.z, q.w);
}
