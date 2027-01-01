#pragma once
#include "common/cuda.h"

namespace STORAGE
{
struct GaussianTensors
{
	float4 *pos_opacity, *rotation;
	vec3 *dc, *scaling;
	ShRestValue* sh_rest;
	unsigned int* densification_stats;
	uint3* freq_stats;
	int* probe_slot;
	AdamMomentBits* moments;
	AdamExponent* moment_exponents;
	AdamMomentBits* sh_moments;
	AdamExponent* sh_exponents;
	ProbeCount* probe_count;
	float* probe_lossgrad;
};
struct GatherIndices
{
	const uint64_t* indices;
	const int64_t* count;
	const int* append_source;
	int64_t append_start, probe_used;
	unsigned int room, rounding_step;
	int sh_rest_coefficients;
};

void gatherGaussians(const GaussianTensors& source, const GaussianTensors& destination, const GatherIndices& gather,
	bool structure, cudaStream_t stream);
void gatherGaussianAdamStates(const GaussianTensors& source, const GaussianTensors& destination,
	const GatherIndices& gather, bool structure, bool long_axis, cudaStream_t stream);
void compactProbeTensors(const GaussianTensors& source, const GaussianTensors& destination, unsigned int n,
	cudaStream_t stream);
void decayOpacity(float4* pos_opacity, float decay, unsigned int n, cudaStream_t stream);
void loadEventKernels();

void readFeatures(const int8_t* sh_rest, const float* dc, int64_t gaussian_count, float* out, cudaStream_t stream);
void readCovariance(const float* scales, const float* rotation, float modifier, int64_t gaussian_count,
					float* out, cudaStream_t stream);
}
