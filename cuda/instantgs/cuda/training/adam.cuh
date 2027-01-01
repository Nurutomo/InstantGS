#pragma once

#include "training/adam.h"
#include "common/cuda.cuh"
#include "common/quantization.cuh"
#include "training/adam_step.h"

__device__ __forceinline__ unsigned int* shStateRow(unsigned int* state, const int row, const int64_t gaussian)
{
	return evictFirst(recordRow<ADAM::sh_rest::kStateRows>(state, row, gaussian));
}

__device__ __forceinline__ unsigned int* shStateExponentWords(signed char* exponents, const int64_t gaussian)
{
	return reinterpret_cast<unsigned int*>(recordRow<ADAM::sh_rest::kExponentRows>(exponents, 0, gaussian));
}

__device__ __forceinline__ void shAdamPrefetchWarpGaussians(const AdamStep& step, const int warp_first_gaussian,
	const int degree)
{
	constexpr int kLineRows = 128 / kExponentBlockGaussians;
	const int coefficients = shRestCoefficients(degree);
	const int t = (int)(threadIdx.x & 31);
	if (t < coefficients)
		prefetchL2(shStateRow(step.sh_moments, t + 1, warp_first_gaussian));
	else if (t == coefficients)
		prefetchL2(shStateExponentWords(step.sh_exponents, warp_first_gaussian));
	const int row = t * kLineRows, rows = coefficients * kShChannels;
	if (row < rows + kLineRows)
		prefetchL2(recordRow<kShRestRows>(step.sh_rest, row < rows ? row : kShRestValues, warp_first_gaussian));
}

__device__ __forceinline__ void mainAdamPrefetchWarpGaussians(const AdamStep& step, const int64_t warp_first_gaussian)
{
	const int l = (int)(threadIdx.x & 31);
	const void* line = nullptr;
	if (l < 3) line = reinterpret_cast<const char*>(step.dc + warp_first_gaussian) + l * 128;
	else if (l == 3) line = shStateRow(step.sh_moments, 0, warp_first_gaussian);
	else if (l < 8) line = reinterpret_cast<const char*>(step.pos_opacity + warp_first_gaussian) + (l - 4) * 128;
	else if (l < 10) line = reinterpret_cast<const char*>(recordRow<kMomentWords>(step.moments, 0, warp_first_gaussian))
		+ (l - 8) * 128;
	else if (l == 10) line = shStateExponentWords(step.sh_exponents, warp_first_gaussian);
	if (line != nullptr)
		prefetchL2(line);
}

__device__ __forceinline__ void covAdamPrefetchWarpGaussians(const AdamStep& step, const int64_t warp_first_gaussian)
{
	const int l = (int)(threadIdx.x & 31);
	const void* line = nullptr;
	if (l < 4) line = recordRow<kMomentWords>(step.moments, 2 + l, warp_first_gaussian);
	else if (l == 4) line = ADAM::groupExponents(step.moment_exponents, 0, warp_first_gaussian);
	else if (step.ema_weight != 0.0f && l < 7)
		line = reinterpret_cast<const char*>(step.ema_residual + warp_first_gaussian) + (l - 5) * 128;
	if (line != nullptr)
		prefetchL2(line);
}

constexpr int kBlockThreads = 128;
constexpr int kRegisterViews = 2;

constexpr unsigned int shBatchStageBytes(int views)
{
	return views > kRegisterViews ? (unsigned int)((views - kRegisterViews) * 6 * kBlockThreads * sizeof(float)) : 0u;
}

extern __shared__ float sh_batch_view_stage[];
#include "training/sh_stage.h"

template <int B>
__device__ __forceinline__ void shRestGradient4(const int j, const vec3 (&direction)[kRegisterViews],
	const vec3 (&color_gradient)[kRegisterViews], const unsigned int views, vec3 (&gradient)[4])
{
	#pragma unroll
	for (int k = 0; k < 4; ++k)
		gradient[k] = vec3(0.0f);
	#pragma unroll
	for (int v = 0; v < B; ++v)
	{
		// The stage holds nothing for a view without a gradient.
		if (v >= kRegisterViews && !viewVisible(views, v))
			continue;
		const vec3 direction_v = v < kRegisterViews ? direction[v] : loadStaged(stagedDirection(v, threadIdx.x));
		const vec3 gradient_v = v < kRegisterViews ? color_gradient[v] : loadStaged(stagedGradient(v, threadIdx.x));
		const vec4 basis = shRestBasis4(j, shDirection(direction_v));
		gradient[0] += basis.x * gradient_v;
		gradient[1] += basis.y * gradient_v;
		gradient[2] += basis.z * gradient_v;
		gradient[3] += basis.w * gradient_v;
	}
}

template <int B>
__device__ __forceinline__ void shAdamStepGaussian(const AdamStep& step, const int idx, const int degree,
	const vec3 (&direction)[kRegisterViews], const vec3 (&color_gradient)[kRegisterViews], const unsigned int views,
	const bool live, const bool update)
{
	const int coefficients = shRestCoefficients(degree);
	const int lane = (int)(threadIdx.x & 31);
	unsigned int* const moment_exponents = shStateExponentWords(step.sh_exponents, idx) + 1;
	unsigned int* const param_exponents = shRestExponentWords(step.sh_rest, idx);
	const LaneRates rates = laneRates(step, update, step.sh_step);
	#pragma unroll 1
	for (int first = 0; first < coefficients; first += 4)
	{
		unsigned int* const state = shStateRow(step.sh_moments, first + 1, idx) + lane;
		const int code = 3 * (first >> 2);
		unsigned int words[4], state_exponents[4], code_exponents[4], codes[3], next_codes[4];
		#pragma unroll
		for (int k = 0; k < 4; ++k)
		{
			const bool stored = first + k < coefficients;
			words[k] = live && stored ? state[kExponentBlockGaussians * k] : 0u;
			state_exponents[k] = stored ? moment_exponents[first + k] : 0u;
			code_exponents[k] = param_exponents[first + k];
		}
		unsigned int* const code_words = shRestWord(step.sh_rest, code, idx);  // Only the third can be the last word.
		codes[0] = live ? code_words[0] : 0u;
		codes[1] = live ? code_words[kExponentBlockGaussians] : 0u;
		codes[2] = live ? loadShRestWord(step.sh_rest, code + 2, idx) : 0u;
		vec3 gradient[4];
		shRestGradient4<B>(first >> 2, direction, color_gradient, views, gradient);

		#pragma unroll
		for (int i = 0; i < 4; ++i)
		{
			const int c = first + i;
			if (c >= coefficients)
				break;
			RgbMoments s = decodeRgb(words[i], state_exponents[i]);
			vec3 x;
			#pragma unroll
			for (int k = 0; k < 3; ++k)
				x[k] = (float)signedByte(codes[(3 * i + k) / 4], (3 * i + k) % 4)
					* exponentScale(code_exponents[i], k, 0);
			x = sharedSecondMomentStep(step, rates, s, x, gradient[i]);
			unsigned int next_exponents;
			const uint32_t largest[4] = {warpMaxAbs(s.m1.x), warpMaxAbs(s.m1.y), warpMaxAbs(s.m1.z),
				warpMaxNonNegative(s.root)};
			const unsigned int next_word = encodeRgb(s, largest,
				roundingBits(step.adam_step, kAdamStreamShRoot + c * kAdamRgbStreamStride, idx), next_exponents);
			if (next_word != words[i])
				state[kExponentBlockGaussians * i] = next_word;
			if (lane == c && next_exponents != state_exponents[i])
				moment_exponents[c] = next_exponents;
			const uint32_t largest_value[3] = {warpMaxAbs(x.x), warpMaxAbs(x.y), warpMaxAbs(x.z)};
			const unsigned int next_code_exponents = quantizeShCoefficient(x, largest_value, step.adam_step,
				kAdamStreamShRest + c * kAdamRgbStreamStride, idx, next_codes[i]);
			if (lane == c && next_code_exponents != code_exponents[i])
				param_exponents[c] = next_code_exponents;
		}
		// Three coefficients leave the codes behind them as they are.
		if (first + 3 == coefficients)
			next_codes[3] = codes[2] >> 8;
		code_words[0] = next_codes[0] | (next_codes[1] << 24);
		code_words[kExponentBlockGaussians] = (next_codes[1] >> 8) | (next_codes[2] << 16);
		storeShRestWord(step.sh_rest, code + 2, idx, (next_codes[2] >> 16) | (next_codes[3] << 8));
	}
}

__device__ __forceinline__ void updateEma(__half& residual, const float delta, const float weight)
{
	residual = __float2half_rn(fmaf(-delta, weight, __half2float(residual)));
}

template <int B>
__device__ __forceinline__ float opacityEntropy(const AdamStep& step, const float p, const float raw,
	const unsigned int views, bool& applies)
{
	float inverse_counts = 0.0f;
	#pragma unroll
	for (int v = 0; v < B; ++v)
		if (viewVisible(views, v))
			inverse_counts += step.entropy_reciprocals[v];
	return opacityEntropy(step, p, raw, inverse_counts, applies);
}

template <int COMPONENTS, bool SCALE_DAR>
__device__ __forceinline__ void mainAdamStepWarpGaussians(const AdamStep& step, float (&param)[COMPONENTS],
	unsigned int (&code)[COMPONENTS], uint2* const exponents, const float step_size, const int gaussian,
	const float (&gradient)[COMPONENTS], const bool update, const bool stores, const int stream,
	const float opacity_entropy)
{
	const uint2 record = *exponents;
	const LaneRates rates = laneRates(step, update, step_size);
	float moment1[COMPONENTS], root[COMPONENTS];
	int m1_exponents[4] = {0, 0, 0, 0}, root_exponents[4] = {0, 0, 0, 0};
	#pragma unroll
	for (int k = 0; k < COMPONENTS; ++k)
	{
		dequantize(code[k], record, k, moment1[k], root[k]);
		const float g = gradient[k];
		moment1[k] = fma(1.0f - step.beta1, g, moment1[k] * rates.beta1);
		root[k] = sqrtApprox(fma(1.0f - step.beta2, g * g, root[k] * root[k] * rates.beta2));
		param[k] = adamStepParam(step, param[k], rates.step_size, moment1[k], root[k], SCALE_DAR, opacity_entropy);
		m1_exponents[k] = blockExponent(warpMaxAbs(moment1[k]));
		root_exponents[k] = blockExponent(warpMaxNonNegative(root[k]));
	}
	#pragma unroll
	for (int k = 0; k < COMPONENTS; ++k)
	{
		const unsigned int root_code = roundStochasticNonNegative(root[k] * pow2(-root_exponents[k]),
			roundingBits(step.adam_step, stream + k, gaussian));
		code[k] = quantize(moment1[k], m1_exponents[k], root_code);
	}
	const uint2 next = make_uint2(
		packExponents(m1_exponents[0], m1_exponents[1], m1_exponents[2], m1_exponents[3]),
		packExponents(root_exponents[0], root_exponents[1], root_exponents[2], root_exponents[3]));
	if (stores && (threadIdx.x & 31) == 0 && (next.x != record.x || next.y != record.y))
		*exponents = next;
}

template <int WORDS>
__device__ __forceinline__ void loadMomentWords(const unsigned int* const moments, const bool live,
	unsigned int (&word)[WORDS])
{
	#pragma unroll
	for (int i = 0; i < WORDS; ++i)
		word[i] = live ? moments[kExponentBlockGaussians * i] : 0u;
}

template <int WORDS>
__device__ __forceinline__ void storeMomentWords(unsigned int* const moments, const unsigned int (&word)[WORDS],
	const unsigned int (&next)[WORDS], const bool stores)
{
	#pragma unroll
	for (int i = 0; i < WORDS; ++i)
		if (stores && next[i] != word[i])
			moments[kExponentBlockGaussians * i] = next[i];
}

// `stores` is a condition on the stores, not a branch: the reductions behind one make the default step slower.
__device__ __forceinline__ void scaleRotationAdamStepGaussian(const AdamStep& step, const int idx,
	const vec3 scale_gradient, const vec4 rotation_gradient, const bool stores, const bool live, const bool update)
{
	vec3& scale = step.scaling[idx];
	float4& rotation = step.rotation[idx];
	// All read before the first store: between stores each load would be waited for.
	const vec3 scale_raw = update ? scale : vec3(0.0f);
	const float4 rotation_raw = update ? rotation : float4{};
	const bool ema = update && step.ema_weight != 0.0f;
	EmaResidual residual = ema ? step.ema_residual[idx] : EmaResidual{};
	unsigned int* const moments = evictFirst(recordRow<kMomentWords>(step.moments, 2, idx)) + (threadIdx.x & 31);
	unsigned int word[4];
	loadMomentWords(moments, live, word);
	unsigned int scale_code[3] = {word[0] & 0xffffu, word[0] >> 16, word[1] & 0xffffu};
	unsigned int rotation_code[4] = {word[1] >> 16, word[2] & 0xffffu, word[2] >> 16, word[3] & 0xffffu};
	float next_scale[3] = {scale_raw.x, scale_raw.y, scale_raw.z};
	mainAdamStepWarpGaussians<3, true>(step, next_scale, scale_code,
		ADAM::groupExponents(step.moment_exponents, kScaleExponents, idx), step.scale_step, idx,
		{scale_gradient.x, scale_gradient.y, scale_gradient.z}, update, stores, kAdamStreamScale, 0.0f);
	if (update)
	{
		scale = vec3(next_scale[0], next_scale[1], next_scale[2]);
		#pragma unroll
		for (int k = 0; k < 3; ++k)
			updateEma(residual.scaling[k], next_scale[k] - scale_raw[k], step.ema_weight);
	}
	if (ema)
		step.ema_residual[idx] = residual;

	float next_rotation[4] = {rotation_raw.x, rotation_raw.y, rotation_raw.z, rotation_raw.w};
	mainAdamStepWarpGaussians<4, false>(step, next_rotation, rotation_code,
		ADAM::groupExponents(step.moment_exponents, kRotationExponents, idx), step.rotation_step, idx,
		{rotation_gradient.x, rotation_gradient.y, rotation_gradient.z, rotation_gradient.w}, update, stores,
		kAdamStreamRotation, 0.0f);
	if (update)
		rotation = {next_rotation[0], next_rotation[1], next_rotation[2], next_rotation[3]};

	const unsigned int next[4] = {scale_code[0] | (scale_code[1] << 16), scale_code[2] | (rotation_code[0] << 16),
		rotation_code[1] | (rotation_code[2] << 16), rotation_code[3] | (word[3] & 0xffff0000u)};
	storeMomentWords(moments, word, next, stores);
}

__device__ __forceinline__ void xyzOpacityAdamStepGaussian(const AdamStep& step, const int idx,
	const vec3 mean_gradient, const bool stores, const bool live, const bool update, const bool update_opacity,
	const bool stores_opacity, const float opacity_gradient, const float opacity_entropy)
{
	float4& pos_opacity = step.pos_opacity[idx];
	const float4 position = update_opacity ? pos_opacity : float4{};
	const bool ema = update_opacity && step.ema_weight != 0.0f;
	__half residual = ema ? step.ema_residual[idx].opacity : __half{};
	unsigned int* const moments = evictFirst(recordRow<kMomentWords>(step.moments, 0, idx)) + (threadIdx.x & 31);
	unsigned int word[2];
	loadMomentWords(moments, live, word);
	unsigned int xyz_code[3] = {word[0] & 0xffffu, word[0] >> 16, word[1] & 0xffffu}, opacity_code[1] = {word[1] >> 16};
	float next_xyz[3] = {position.x, position.y, position.z}, next_opacity[1] = {position.w};
	mainAdamStepWarpGaussians<3, false>(step, next_xyz, xyz_code,
		ADAM::groupExponents(step.moment_exponents, kXyzExponents, idx), step.xyz_step, idx,
		{mean_gradient.x, mean_gradient.y, mean_gradient.z}, update, stores, kAdamStreamXyz, 0.0f);
	mainAdamStepWarpGaussians<1, false>(step, next_opacity, opacity_code,
		ADAM::groupExponents(step.moment_exponents, kOpacityExponents, idx), step.opacity_step, idx,
		{opacity_gradient}, update_opacity, stores_opacity, kAdamStreamOpacity, opacity_entropy);
	if (update_opacity)
	{
		updateEma(residual, next_opacity[0] - position.w, step.ema_weight);
		pos_opacity = {next_xyz[0], next_xyz[1], next_xyz[2], next_opacity[0]};
	}
	if (ema)
		step.ema_residual[idx].opacity = residual;

	const unsigned int z_code = stores ? xyz_code[2] : word[1] & 0xffffu;
	const unsigned int o_code = stores_opacity ? opacity_code[0] : word[1] >> 16;
	const unsigned int next[2] = {xyz_code[0] | (xyz_code[1] << 16), z_code | (o_code << 16)};
	if (stores && next[0] != word[0])
		moments[0] = next[0];
	if (next[1] != word[1])
		moments[kExponentBlockGaussians] = next[1];
}

__device__ __forceinline__ void dcAdamStepGaussian(const AdamStep& step, const int idx, const vec3& gradient,
	const bool stores, const bool live, const bool update)
{
	unsigned int* const state = shStateRow(step.sh_moments, 0, idx) + (threadIdx.x & 31);
	unsigned int* const exponent_address = shStateExponentWords(step.sh_exponents, idx);
	const unsigned int word = live ? *state : 0u, exponents = *exponent_address;
	RgbMoments s = decodeRgb(word, exponents);
	vec3& dc = step.dc[idx];
	const vec3 next_dc = sharedSecondMomentStep(step, laneRates(step, update, step.dc_step), s,
		update ? dc : vec3(0.0f), gradient);
	if (update)
		dc = next_dc;
	unsigned int next_exponents;
	const uint32_t largest[4] = {warpMaxAbs(s.m1.x), warpMaxAbs(s.m1.y), warpMaxAbs(s.m1.z),
		warpMaxNonNegative(s.root)};
	const unsigned int next_word = encodeRgb(s, largest, roundingBits(step.adam_step, kAdamStreamDc, idx),
		next_exponents);
	if (stores && next_word != word)
		*state = next_word;
	if (stores && (threadIdx.x & 31) == 0 && next_exponents != exponents)
		*exponent_address = next_exponents;
}
