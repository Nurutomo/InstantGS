#pragma once
#include <array>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include "training/densification/structure_blur.h"

namespace STRUCTURE_TENSOR
{

struct StructureLevel {
	const float* values;
	int height, width;
};

void launchStructureBlur(Stage stage, const uint8_t* const* images,
	const StructureLevel& src, const StructureLevel& next, const Blur& blur, float* out, float* max_trace, int planes,
	cudaStream_t stream);
void launchMultiscaleAccumulate(const uint8_t* const* images, const float* smooth, __half* out,
	int B, int oh, int ow, const std::array<StructureLevel, kStructureLevels>& tensor,
	const std::array<StructureLevel, kStructureBands>& band,
	const std::array<float, kStructureLevels>& wavelength_sq_inv, cudaStream_t stream);

}
