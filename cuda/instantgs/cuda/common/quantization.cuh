#pragma once

#include "common/gaussian.cuh"
#include <cuda_fp8.h>

template <int ROWS, typename T>
__host__ __device__ __forceinline__ T* recordRow(T* records, const int row, const int64_t gaussian)
{
	const int64_t block_first_gaussian = gaussian & ~int64_t(kExponentBlockGaussians - 1);
	return records + block_first_gaussian * ROWS + row * kExponentBlockGaussians;
}

__device__ __forceinline__ unsigned int* shRestWord(signed char* sh_rest, const int word, const int gaussian)
{
	return reinterpret_cast<unsigned int*>(recordRow<kShRestRows>(sh_rest, 4 * word, gaussian))
		+ (gaussian & (kExponentBlockGaussians - 1));
}

__device__ __forceinline__ unsigned int loadShRestWord(const signed char* sh_rest, const int word, const int gaussian)
{
	const signed char* const row = recordRow<kShRestRows>(sh_rest, 4 * word, gaussian);
	const int lane = gaussian & (kExponentBlockGaussians - 1);
	return word < kShRestWords ? reinterpret_cast<const unsigned int*>(row)[lane] : (unsigned char)row[lane];
}

__device__ __forceinline__ void storeShRestWord(signed char* sh_rest, const int word, const int gaussian,
	const unsigned int codes)
{
	const int lane = gaussian & (kExponentBlockGaussians - 1);
	if (word < kShRestWords)
		*shRestWord(sh_rest, word, gaussian) = codes;
	else
		recordRow<kShRestRows>(sh_rest, 4 * word, gaussian)[lane] = (signed char)codes;
}

__device__ __forceinline__ unsigned int* shRestExponentWords(signed char* sh_rest, const int gaussian)
{
	return reinterpret_cast<unsigned int*>(recordRow<kShRestRows>(sh_rest, kShRestValues, gaussian));
}

__device__ __forceinline__ int signedByte(const unsigned int word, const int byte)
{
	return (signed char)(unsigned char)(word >> (8 * byte));
}

__device__ __forceinline__ float4 dequantizeWord(const unsigned int word)
{
	const float2 lo = __half22float2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(word & 0xffffu), __NV_E4M3));
	const float2 hi = __half22float2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(word >> 16), __NV_E4M3));
	return {lo.x, lo.y, hi.x, hi.y};
}

__device__ __forceinline__ unsigned int quantizePairRne(const float x, const float y)
{
	return (unsigned int)__nv_cvt_float2_to_fp8x2(make_float2(x, y), __NV_SATFINITE, __NV_E4M3);
}

constexpr int kCodeShift = 0;
__device__ __forceinline__ unsigned int quantizeRgbRne(const vec3 v)
{
	return quantizePairRne(v.x, v.y) | (quantizePairRne(v.z, 0.0f) << 16);
}

#include "common/quantization.h"

__device__ __forceinline__ vec3 loadShRest(const signed char* sh_rest, const int gaussian, const int c)
{
	const unsigned int exponents = *reinterpret_cast<const unsigned int*>(
		recordRow<kShRestRows>(sh_rest, kShRestValues, gaussian) + c * kShExponentWordBytes);
	vec3 value;
	#pragma unroll
	for (int k = 0; k < kShChannels; ++k)
	{
		const int byte = c * kShChannels + k;
		const int code = signedByte(loadShRestWord(sh_rest, byte / 4, gaussian), byte % 4);
		value[k] = __fmul_rn((float)code, exponentScale(exponents, k, 0));
	}
	return value;
}

namespace ADAM
{
__device__ __forceinline__ uint2* groupExponents(STORAGE::AdamExponent* const exponents, const int first_word,
	const int64_t gaussian)
{
	return reinterpret_cast<uint2*>(reinterpret_cast<unsigned int*>(exponents)
		+ gaussian / kExponentBlockGaussians * kMomentExponentWords + first_word);
}
}
