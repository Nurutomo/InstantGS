#include "training/adam.cuh"

namespace
{
constexpr int kEmaThreads = 128;
__global__ void __launch_bounds__(kEmaThreads) commitEmaCUDA(float4* __restrict__ pos_opacity,
	float* __restrict__ scaling, const EmaResidual* __restrict__ ema_residual, const int64_t gaussian_count,
	const float weight)
{
	const int64_t gaussian = linearThreadIndex64();
	if (gaussian >= gaussian_count)
		return;
	const EmaResidual delta = ema_residual[gaussian];
	pos_opacity[gaussian].w = fmaf(weight, __half2float(delta.opacity), pos_opacity[gaussian].w);
	#pragma unroll
	for (int k = 0; k < 3; ++k)
		scaling[3 * gaussian + k] = fmaf(weight, __half2float(delta.scaling[k]), scaling[3 * gaussian + k]);
}

__global__ void __launch_bounds__(kEmaThreads) rescaleEmaCUDA(EmaResidual* __restrict__ ema_residual,
	const int64_t gaussian_count, const float weight)
{
	const int64_t gaussian = linearThreadIndex64();
	if (gaussian >= gaussian_count)
		return;
	EmaResidual value = ema_residual[gaussian];
	value.opacity = __float2half_rn(__half2float(value.opacity) * weight);
	#pragma unroll
	for (int k = 0; k < 3; ++k)
		value.scaling[k] = __float2half_rn(__half2float(value.scaling[k]) * weight);
	ema_residual[gaussian] = value;
}
}

void ADAM::commitEma(float4* pos_opacity, float* scaling, const EmaResidual* ema_residual, int64_t gaussian_count,
	float weight, cudaStream_t stream)
{
	launch_graph::launchKernel(stream, commitEmaCUDA, blocksFor(gaussian_count, kEmaThreads), kEmaThreads, 0,
		pos_opacity, scaling, ema_residual, gaussian_count, weight);
}

void ADAM::rescaleEma(EmaResidual* ema_residual, int64_t gaussian_count, float weight, cudaStream_t stream)
{
	launch_graph::launchKernel(stream, rescaleEmaCUDA, blocksFor(gaussian_count, kEmaThreads), kEmaThreads, 0,
		ema_residual, gaussian_count, weight);
}

void ADAM::loadEmaKernels()
{
	loadKernels("EMA kernel load", commitEmaCUDA, rescaleEmaCUDA);
}
