#pragma once

#include "common/cuda.h"
#include <cstddef>

size_t knnScratchBytes(int P);
void knn(int P, const float4* pos_opacity, float3* scales, char* scratch, cudaStream_t stream);
