#pragma once
#include "training/storage/storage_kernels.h"

struct alignas(8) EmaResidual { __half opacity, scaling[3]; };

namespace CudaRasterizer { struct BlockBounds; }

struct AdamStep : AdamValues, STORAGE::GaussianTensors
{
	float* entropy_reciprocals;
	EmaResidual* ema_residual;
	CudaRasterizer::BlockBounds* block_bounds;
	int sparse;
};

namespace ADAM
{
void commitEma(float4* pos_opacity, float* scaling, const EmaResidual* ema_residual, int64_t gaussian_count,
	float weight, cudaStream_t stream);
void rescaleEma(EmaResidual* ema_residual, int64_t gaussian_count, float weight, cudaStream_t stream);
void loadEmaKernels();
}
