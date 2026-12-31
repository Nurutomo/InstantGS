#include "training/storage/storage_kernels.h"
#include "training/adam.cuh"
#include "common/cuda.cuh"
#include "interface/covariance.h"
namespace STORAGE
{
namespace
{
constexpr int kStorageThreads = 256;

struct GatherRow
{
	unsigned int gaussian, block_first_gaussian;
	int lane;
	bool live, block_used, reset;
	int64_t source, appearance_source;
};

__device__ __forceinline__ GatherRow gatherRow(const GatherIndices& gather)
{
	GatherRow row;
	row.gaussian = blockIdx.x * blockDim.x + threadIdx.x;
	row.lane = (int)(threadIdx.x & (kExponentBlockGaussians - 1));
	row.block_first_gaussian = row.gaussian - row.lane;
	row.live = row.gaussian < *gather.count;
	row.block_used = row.block_first_gaussian < *gather.count;
	const uint32_t entry = row.live ? static_cast<uint32_t>(gather.indices[row.gaussian]) : 0u;
	row.source = entry & ~kMomentReset;
	row.reset = (entry & kMomentReset) != 0u;
	row.appearance_source =
		row.source >= gather.append_start ? gather.append_source[row.source - gather.append_start] : row.source;
	return row;
}

__device__ __forceinline__ void shRestGatherWarp(const signed char* src, signed char* dst, const GatherRow& row,
	const int coefficients, const unsigned int step)
{
	unsigned int word = 0u;
	#pragma unroll 1
	for (int first = 0; first < kShRestCoefficients; first += 4)
	{
		vec3 values[4];
		#pragma unroll
		for (int i = 0; i < 4; ++i)
			values[i] = row.live && first + i < coefficients ? loadShRest(src, (int)row.appearance_source, first + i)
				: vec3(0.0f);
		uint3 codes = {};
		#pragma unroll
		for (int i = 0; i < 4; ++i)
		{
			const int c = first + i;
			const uint32_t largest[3] = {warpMaxAbs(values[i].x), warpMaxAbs(values[i].y), warpMaxAbs(values[i].z)};
			unsigned int sh_rest;
			const unsigned int exponents = quantizeShCoefficient(values[i], largest, step,
				kGatherStreamShRest + c * kAdamRgbStreamStride, row.gaussian, sh_rest);
			if (row.lane == c)
				word = exponents;
			codes = pushCoefficient(codes, sh_rest);
		}
		const int first_word = 3 * (first >> 2);
		storeShRestWord(dst, first_word, row.gaussian, codes.x);
		storeShRestWord(dst, first_word + 1, row.gaussian, codes.y);
		storeShRestWord(dst, first_word + 2, row.gaussian, codes.z);
	}
	if (row.lane < kShRestCoefficients)
		shRestExponentWords(dst, row.gaussian)[row.lane] = word;
}

__global__ void __launch_bounds__(kStorageThreads) gatherGaussiansCUDA(const GaussianTensors src,
	const GaussianTensors dst, const GatherIndices gather, const bool structure)
{
	const GatherRow row = gatherRow(gather);
	if (!row.block_used) return;
	const unsigned int gaussian = row.gaussian;
	const int64_t source = row.source;
	shRestGatherWarp(src.sh_rest, dst.sh_rest, row, gather.sh_rest_coefficients, gather.rounding_step);
	if (!row.live) return;
	float4 p = src.pos_opacity[source];
	if (structure)
		p.w = logitApprox(minPropagateNaN(sigmoidApprox(p.w), kOpacityCeiling));
	dst.pos_opacity[gaussian] = p;
	dst.dc[gaussian] = src.dc[row.appearance_source];
	dst.scaling[gaussian] = src.scaling[source];
	if (dst.freq_stats != nullptr)
		dst.freq_stats[gaussian] = row.reset ? make_uint3(0u, 0u, 0u) : src.freq_stats[source];
	if (dst.probe_slot != nullptr)
		dst.probe_slot[gaussian] = structure ? (int)gaussian : source >= gather.append_start
			? (int)(gather.probe_used + source - gather.append_start) : src.probe_slot[source];
}

__device__ __forceinline__ void shAdamGatherWarp(const GaussianTensors& src, const GaussianTensors& dst,
	const GatherRow& row, const int rows, const unsigned int step)
{
	const int source = (int)row.source, source_lane = source & (kExponentBlockGaussians - 1);
	#pragma unroll 1
	for (int first = 0; first < ADAM::sh_rest::kStateRows; first += 4)
	{
		RgbMoments s[4];
		#pragma unroll
		for (int i = 0; i < 4; ++i)
		{
			const bool load = row.live && !row.reset && first + i < rows;
			s[i] = decodeRgb(load ? shStateRow(src.sh_moments, first + i, source)[source_lane] : 0u,
				load ? shStateExponentWords(src.sh_exponents, source)[first + i] : 0u);
		}
		#pragma unroll
		for (int i = 0; i < 4; ++i)
		{
			const int j = first + i;
			unsigned int next_exponents;
			const uint32_t largest[4] = {warpMaxAbs(s[i].m1.x), warpMaxAbs(s[i].m1.y), warpMaxAbs(s[i].m1.z),
				warpMaxNonNegative(s[i].root)};
			const unsigned int next_word = encodeRgb(s[i], largest,
				roundingBits(step, kGatherStreamShRoot + j, row.gaussian), next_exponents);
			if (row.live)
				shStateRow(dst.sh_moments, j, row.gaussian)[row.lane] = next_word;
			if (row.lane == j)
				shStateExponentWords(dst.sh_exponents, row.block_first_gaussian)[j] = next_exponents;
		}
	}
}

__device__ __forceinline__ void adamGatherWarp(const GaussianTensors& src, const GaussianTensors& dst,
	const GatherRow& row, const unsigned int step)
{
	const bool live = row.live;
	const int64_t source = row.source;
	unsigned int old_word[kMomentWords] = {}, word[kMomentWords] = {};
	uint2 old_record[kMomentExponentWords / 2] = {}, record[kMomentExponentWords / 2] = {};
	if (live && !row.reset)
	{
		#pragma unroll
		for (int w = 0; w < kMomentWords; ++w)
			old_word[w] = recordRow<kMomentWords>(src.moments, w, source)[source & (kExponentBlockGaussians - 1)];
		#pragma unroll
		for (int field = 0; field < kMomentExponentWords / 2; ++field)
			old_record[field] = *ADAM::groupExponents(src.moment_exponents, 2 * field, source);
	}
	#pragma unroll
	for (int n = 0; n < kMomentComponents; ++n)
	{
		const int field = momentField(n), c = momentComponent(n);
		float moment1, root;
		dequantize(old_word[n / 2] >> (16 * (n & 1)), old_record[field], c, moment1, root);
		const int m1_exponent = blockExponent(warpMaxAbs(moment1));
		const int root_exponent = blockExponent(warpMaxNonNegative(root));
		record[field].x |= (unsigned int)(m1_exponent & 0xff) << (8 * c);
		record[field].y |= (unsigned int)(root_exponent & 0xff) << (8 * c);
		const unsigned int root_code = roundStochasticNonNegative(__fmul_rn(root, pow2(-root_exponent)),
			roundingBits(step, kGatherStreamMainRoot + 4 * field + c, row.gaussian));
		word[n / 2] |= quantize(moment1, m1_exponent, root_code) << (16 * (n & 1));
	}
	#pragma unroll
	for (int w = 0; w < kMomentWords; ++w)
		if (live)
			recordRow<kMomentWords>(dst.moments, w, row.gaussian)[row.lane] = word[w];
	#pragma unroll
	for (int field = 0; field < kMomentExponentWords / 2; ++field)
		if (row.lane == field)
			*ADAM::groupExponents(dst.moment_exponents, 2 * field, row.block_first_gaussian) = record[field];
}

// The rotations and the densification statistics take old places of gatherGaussiansCUDA, so this kernel follows it.
__global__ void __launch_bounds__(kStorageThreads) gatherGaussianAdamStatesCUDA(const GaussianTensors src,
	const GaussianTensors dst, const GatherIndices gather, const bool structure, const bool long_axis)
{
	const GatherRow row = gatherRow(gather);
	if (!row.block_used) return;
	const unsigned int step = gather.rounding_step;
	if (row.live)
		dst.rotation[row.gaussian] = src.rotation[row.appearance_source];
	if (row.live && dst.densification_stats != nullptr)
	{
		const unsigned int* const stats = src.densification_stats + kDensificationStatsWords * row.source;
		#pragma unroll
		for (int k = 0; k < kDensificationStatsWords; ++k)
			dst.densification_stats[kDensificationStatsWords * (size_t)row.gaussian + k] = long_axis
				? resetDensificationStatsWord(stats[k], k, row.reset, step) : stats[k];
	}
	if (structure) return;
	adamGatherWarp(src, dst, row, step);
	shAdamGatherWarp(src, dst, row, gather.sh_rest_coefficients + 1, step);
}

__global__ void __launch_bounds__(kStorageThreads) compactProbeTensorsCUDA(const GaussianTensors src,
	const GaussianTensors dst, const unsigned int n)
{
	const unsigned int i = (unsigned int)linearThreadIndex64();
	if (i >= n) return;
	const size_t row = (size_t)kProbeCells * i, source = (size_t)kProbeCells * src.probe_slot[i];
	for (int c = 0; c < kProbeCells; ++c)
	{
		dst.probe_count[row + c] = src.probe_count[source + c];
		dst.probe_lossgrad[row + c] = src.probe_lossgrad[source + c];
	}
	src.probe_slot[i] = (int)i;
}

__global__ void __launch_bounds__(kStorageThreads) decayOpacityCUDA(float4* __restrict__ pos_opacity,
	const float decay, const unsigned int n)
{
	const unsigned int i = (unsigned int)linearThreadIndex64();
	if (i < n) pos_opacity[i].w = logitApprox(sigmoidApprox(pos_opacity[i].w) * decay);
}

}

void gatherGaussians(const GaussianTensors& source, const GaussianTensors& destination, const GatherIndices& gather,
	const bool structure, const cudaStream_t stream)
{
	launch_graph::launchKernel(stream, gatherGaussiansCUDA, blocksFor(gather.room, kStorageThreads),
		kStorageThreads, 0, source, destination, gather, structure);
}

void gatherGaussianAdamStates(const GaussianTensors& source, const GaussianTensors& destination,
	const GatherIndices& gather, const bool structure, const bool long_axis, const cudaStream_t stream)
{
	launch_graph::launchKernel(stream, gatherGaussianAdamStatesCUDA, blocksFor(gather.room, kStorageThreads),
		kStorageThreads, 0, source, destination, gather, structure, long_axis);
}

void compactProbeTensors(const GaussianTensors& source, const GaussianTensors& destination, const unsigned int n,
	const cudaStream_t stream)
{
	launch_graph::launchKernel(stream, compactProbeTensorsCUDA, blocksFor(n, kStorageThreads),
		kStorageThreads, 0, source, destination, n);
}

void decayOpacity(float4* pos_opacity, const float decay, const unsigned int n, const cudaStream_t stream)
{
	launch_graph::launchKernel(stream, decayOpacityCUDA, blocksFor(n, kStorageThreads), kStorageThreads, 0,
		pos_opacity, decay, n);
}

constexpr int featureWidth(const void* dc)
{
	return kShRestCoefficients + int(dc != nullptr);
}

__global__ void __launch_bounds__(kStorageThreads) readFeaturesCUDA(
	const int8_t* sh_rest, const vec3* dc, int64_t gaussian_count, float* out)
{
	const int64_t i = linearThreadIndex64();
	const int width = featureWidth(dc);
	if (i >= gaussian_count * width) return;
	const auto gaussian = i / width;
	const int c = i % width - int(dc != nullptr);
	const vec3 rgb = c < 0 ? dc[gaussian] : loadShRest(sh_rest, int(gaussian), c);
	out[3 * i] = rgb.x;
	out[3 * i + 1] = rgb.y;
	out[3 * i + 2] = rgb.z;
}

void readFeatures(const int8_t* sh_rest, const float* dc, int64_t gaussian_count, float* out, cudaStream_t stream)
{
	const auto count = gaussian_count * featureWidth(dc);
	launch_graph::launchKernel(stream, readFeaturesCUDA, blocksFor(count, kStorageThreads), kStorageThreads, 0,
		sh_rest, reinterpret_cast<const vec3*>(dc), gaussian_count, out);
}

// The get_covariance accessor: exact normalization and exp, not the raster path's approximations.
__global__ void __launch_bounds__(kStorageThreads) readCovarianceCUDA(
	const float* scales, const float* rotation, float modifier, int64_t gaussian_count, float* out)
{
	const int64_t i = linearThreadIndex64();
	if (i >= gaussian_count) return;
	const float* q = rotation + 4 * i;
	const float norm = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
	const float* raw = scales + 3 * i;
	gaussianCovariance(q, norm, {modifier * expf(raw[0]), modifier * expf(raw[1]), modifier * expf(raw[2])},
		out + 6 * i);
}

void readCovariance(const float* scales, const float* rotation, float modifier, int64_t gaussian_count,
	float* out, cudaStream_t stream)
{
	launch_graph::launchKernel(stream, readCovarianceCUDA, blocksFor(gaussian_count, kStorageThreads),
		kStorageThreads, 0, scales, rotation, modifier, gaussian_count, out);
}

void loadEventKernels()
{
	loadKernels("storage kernel load", gatherGaussiansCUDA, gatherGaussianAdamStatesCUDA, decayOpacityCUDA,
		compactProbeTensorsCUDA);
}
}
