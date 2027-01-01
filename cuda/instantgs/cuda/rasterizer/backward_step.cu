#include "rasterizer/buffers.h"
#include <type_traits>
#include <utility>
#include "common/cuda.cuh"
#include "rasterizer/projection.cuh"
#include "rasterizer/gaussian_backward.h"
#include "training/adam.cuh"

namespace
{

// When it is 0, so is the gradient of the opacity, outside the record: it comes from the same pixels.
__device__ __forceinline__ uint32_t unsignedBits(const Mean2DConicColorGrad& record)
{
	const float4* const words = reinterpret_cast<const float4*>(&record);
	const float4 a = words[0], b = words[1];
	const uint32_t bits = __float_as_uint(a.x) | __float_as_uint(a.y) | __float_as_uint(a.z) | __float_as_uint(a.w)
		| __float_as_uint(b.x) | __float_as_uint(b.y) | __float_as_uint(b.z) | __float_as_uint(b.w);
	return bits & 0x7fffffffu;
}

__device__ __forceinline__ void addDensificationStats(DensificationStats& stats, const float* abs_grad)
{
	stats.xyz_gradient_accum_abs += length2D({abs_grad[0], abs_grad[1]});
	++stats.denom;
	stats.ever_visible = 1;
}

struct RenderGradient
{
	vec3 mean{0.0f}, scale{0.0f};
	vec4 rotation{0.0f};
	float opacity = 0.0f;
	vec3 color[kRegisterViews] = {vec3(0.0f), vec3(0.0f)}, dc{0.0f};
	unsigned int color_views = 0u;
	bool nonzero = false;
};

template <int B>
struct BatchCameras
{
	float width, height;
	View view[B];
};
}

template <int B>
__device__ __forceinline__ RenderGradient sumViewGradients(const int idx, const int P,
	const uint2* __restrict__ visibility_slots, const unsigned int visible_views, const float3 mean,
	const vec3 scale_raw, const vec4 rotation_raw, const BatchCameras<B>& cams,
	const uint4* __restrict__ clamped_bits, Mean2DConicColorGrad* dL_dmean2D_conic_color, const float* dL_dopacity,
	const int opacity_stride, const bool with_statistics, DensificationStats* __restrict__ densification_stats)
{
	RenderGradient sum;
	const GaussianActivations act = activateGaussian(scale_raw, rotation_raw);
	const mat3 R = quatToRotation(act.rotation);
	mat3 grad_scaled_rotation(0.0f);
	const bool gather = densification_stats != nullptr;
	DensificationStats stats{};
	if (gather)
		stats = densification_stats[idx];
	uint32_t record_bits = 0u;
	#pragma unroll
	for (int v = 0; v < B; ++v)
	{
		if (!viewVisible(visible_views, v))
			continue;
		const uint32_t splat = splatSlot(visibility_slots[v * visibilityWords(P) + (idx >> 5)], idx);
		Mean2DConicColorGrad& record = dL_dmean2D_conic_color[splat];
		const float* const opacity_record = dL_dopacity + splat * opacity_stride;
		if (gather)
			addDensificationStats(stats, opacity_record + kAbsMean);
		const uint32_t bits = unsignedBits(record);
		record_bits |= bits;
		if (bits == 0u)
			continue;
		const float3 color_gradient = record.dL_dcolors;
		const vec3 color = colorGradient({color_gradient.x, color_gradient.y, color_gradient.z},
			clamped_bits[v * visibilityWords(P) + (idx >> 5)], idx);
		sum.color_views |= (color.x != 0.0f || color.y != 0.0f || color.z != 0.0f ? 1u : 0u) << v;
		sum.dc += SH_C0 * color;
		if (v < kRegisterViews)
			sum.color[v] = color;
		else
			storeStaged(stagedGradient(v, threadIdx.x), color);
		float2 grad2d;
		float4 cov2D_depth;
		float inv_filter_opacity;
		sum.mean += computeCov2DBackward(mean, act.scale, R, cams.view[v].intrinsics, cams.view[v].matrix, record,
			grad_scaled_rotation, grad2d, cov2D_depth, inv_filter_opacity);
		const float2 dL_dmean2D = {cams.width * grad2d.x, cams.height * grad2d.y};
		if (gather)
			stats.xyz_gradient_accum += length2D(dL_dmean2D);
		sum.opacity += inv_filter_opacity * opacity_record[0];
		if (with_statistics)
		{
			record.dL_dmean2D = dL_dmean2D;
			reinterpret_cast<float4*>(&record)[kCov2DDepth / 4] = cov2D_depth;
		}
	}
	if (gather)
		densification_stats[idx] = stats;
	sum.nonzero = record_bits != 0u;
	if (sum.nonzero)
		scaleRotationGrad(act, R, grad_scaled_rotation, sum.scale, sum.rotation);
	return sum;
}

__device__ __forceinline__ void loadRestCoefficients(const signed char* sh_rest, const int idx, const int degree,
	vec3 (&sh)[kShRestCoefficients])
{
	#pragma unroll
	for (int band = 1; band <= kShMaxDegree; ++band)
		if (band <= degree)
			#pragma unroll
			for (int k = band * band - 1; k < band * (band + 2); ++k)
				sh[k] = loadShRest(sh_rest, idx, k);
}

// Safe once the whole block has read them: its slots follow each other in every view.
template <int B>
__device__ __forceinline__ void discardGradients(const int idx, const int P,
	const uint2* __restrict__ visibility_slots, const Mean2DConicColorGrad* dL_dmean2D_conic_color,
	const float* dL_dopacity, const int opacity_stride)
{
	static_assert(kPreprocessThreads % kBlockThreads == 0, "the projection numbers whole blocks of the step");
	syncLiveWarps();
	const int word = idx >> 5, last_word = min(word | (kBlockThreads / 32 - 1), visibilityWords(P) - 1);
	// At most 8 lines begin in the records of 32 splats, so a lane takes one line in every fourth view.
	constexpr int kLines = 32 * sizeof(Mean2DConicColorGrad) / 128;
	const uint32_t lane = threadIdx.x & 31;
	#pragma unroll
	for (int first = 0; first < B; first += 32 / kLines)
	{
		const int v = first + lane / kLines;
		if (v >= B)
			break;
		const uint2 own = visibility_slots[v * visibilityWords(P) + word];
		const uint2 last = visibility_slots[v * visibilityWords(P) + last_word];
		const uint32_t end = own.y + __popc(own.x), block_end = last.y + __popc(last.x), line = lane % kLines;
		discardLine(dL_dmean2D_conic_color + own.y, dL_dmean2D_conic_color + end,
			dL_dmean2D_conic_color + block_end, line);
		discardLine(dL_dopacity + own.y * opacity_stride, dL_dopacity + end * opacity_stride,
			dL_dopacity + block_end * opacity_stride, line);
	}
}

template <int B>
__device__ __forceinline__ unsigned int visibleViews(const uint2* __restrict__ visibility_slots, const int idx,
	const int P, unsigned int& block_visible)
{
	unsigned int views = 0u;
	#pragma unroll
	for (int v = 0; v < B; ++v)
	{
		const uint2 seen = visibility_slots[v * visibilityWords(P) + (idx >> 5)];
		block_visible |= seen.x;
		views |= (unsigned int)gaussianVisible(seen, idx) << v;
	}
	return views;
}

template <int B>
__global__ void __launch_bounds__(kBlockThreads) preprocessAndStepCUDA(const int P, const int degree,
	const uint2* __restrict__ visibility_slots, const BatchCameras<B> cams,
	const uint4* __restrict__ clamped_bits, Mean2DConicColorGrad* dL_dmean2D_conic_color, const float* dL_dopacity,
	const int opacity_stride, const __grid_constant__ AdamStep step, const unsigned int* __restrict__ overflow_flag)
{
	const bool overflow = *overflow_flag != 0u, with_statistics = opacity_stride == opacityStride(true, true);
	// The blocks run backwards: the next projection finds the first Gaussians in the cache.
	const int idx = (int)((gridDim.x - 1u - blockIdx.x) * blockDim.x + threadIdx.x);
	const int warp_first_gaussian = idx - (int)(threadIdx.x & 31);
	if (warp_first_gaussian >= P)
		return;
	unsigned int block_visible = 0u;
	const unsigned int visible_views = visibleViews<B>(visibility_slots, idx, P, block_visible);
	if (overflow || (step.sparse != 0 && block_visible == 0u))
		return;
	const bool visible = visible_views != 0u;
	covAdamPrefetchWarpGaussians(step, warp_first_gaussian);
	float4 position = {0.0f, 0.0f, 0.0f, 0.0f};
	RenderGradient gradient;
	if (visible)
	{
		const vec3 scale_raw = step.scaling[idx];
		const vec4 rotation_raw = loadRotation(step.rotation, idx);
		position = step.pos_opacity[idx];
		gradient = sumViewGradients<B>(idx, P, visibility_slots, visible_views, {position.x, position.y, position.z},
			scale_raw, rotation_raw, cams, clamped_bits, dL_dmean2D_conic_color, dL_dopacity, opacity_stride,
			with_statistics, reinterpret_cast<DensificationStats*>(step.densification_stats));
	}
	if (!with_statistics)
		discardGradients<B>(idx, P, visibility_slots, dL_dmean2D_conic_color, dL_dopacity, opacity_stride);
	// A lane past the last Gaussian reads zeros and is never updated: the step leaves it zero.
	const bool live = idx < P;
	const bool update = live && (step.sparse == 0 || gradient.nonzero);

	float opacity_gradient = 0.0f, opacity_entropy = 0.0f;
	bool entropy_applies = false;
	if (visible)
	{
		const float p = sigmoidApprox(position.w);
		if (step.entropy_weight != 0.0f)
			opacity_entropy = opacityEntropy<B>(step, p, position.w, visible_views, entropy_applies);
		opacity_gradient = gradient.opacity * (1.0f - p);
	}
	const bool update_opacity = update || entropy_applies;
	const bool block_updates = __any_sync(kFullMask, update);
	scaleRotationAdamStepGaussian(step, idx, gradient.scale, gradient.rotation, block_updates, live, update);

	const bool sh_updates = degree > 0 && block_updates && block_visible != 0u;
	if (sh_updates)
		shAdamPrefetchWarpGaussians(step, warp_first_gaussian, degree);
	if (block_updates)
		mainAdamPrefetchWarpGaussians(step, warp_first_gaussian);

	vec3 direction[kRegisterViews] = {vec3(0.0f), vec3(0.0f)};
	if (degree > 0 && gradient.color_views != 0u)
	{
		vec3 sh[kShRestCoefficients];
		loadRestCoefficients(step.sh_rest, idx, degree, sh);
		#pragma unroll
		for (int v = 0; v < B; ++v)
		{
			if (!viewVisible(gradient.color_views, v))
				continue;
			const vec3 gradient_v = v < kRegisterViews ? gradient.color[v] : loadStaged(stagedGradient(v, threadIdx.x));
			vec3 direction_v;
			gradient.mean += computeColorFromSHPositionGradient(degree, vec3(position), cams.view[v].campos,
				sh, gradient_v, direction_v);
			if (v < kRegisterViews)
				direction[v] = direction_v;
			else
				storeStaged(stagedDirection(v, threadIdx.x), direction_v);
		}
	}
	dcAdamStepGaussian(step, idx, gradient.dc, block_updates, live, update);
	const bool block_updates_opacity = __any_sync(kFullMask, update_opacity);
	xyzOpacityAdamStepGaussian(step, idx, gradient.mean, block_updates, live, update, update_opacity,
		block_updates_opacity, opacity_gradient, opacity_entropy);
	if constexpr (B <= kBlockBoundsViews)
		storeBlockBounds(step.block_bounds, idx, P, step.pos_opacity, step.scaling);

	// The SH rest of a Gaussian that no view sees stays as it is, in a dense step too.
	if (sh_updates)
		shAdamStepGaussian<B>(step, idx, degree, direction, gradient.color, gradient.color_views, live,
			update && visible);
}

template <int B = 1, typename F>
static void dispatchBatch(const int views, F&& f)
{
	if constexpr (B <= kMaxBatchViews)
	{
		if (views == B)
			f(std::integral_constant<int, B>{});
		else
			dispatchBatch<B + 1>(views, std::forward<F>(f));
	}
}

void BACKWARD::preprocessAndStep(const Rasterizer::ForwardResult& drawn, const ProjectedGrads& grads,
	const AdamStep& step, const unsigned int* overflow_flag, launch_graph::List& list)
{
	const CudaRasterizer::Cameras& cams = drawn.cams;
	dispatchBatch(cams.B, [&](auto b) {
		constexpr int batch = decltype(b)::value;
		const int W = drawn.input.W, H = drawn.input.H, P = drawn.scene.P;
		BatchCameras<batch> views = {(float)W, (float)H};
		for (int v = 0; v < batch; ++v)
			views.view[v] = cameraView(cams, v, W, H);
		list.add(preprocessAndStepCUDA<batch>, dim3(blocksFor(P, kBlockThreads)), dim3(kBlockThreads),
			shBatchStageBytes(batch),
			P, drawn.scene.D, drawn.geometry.visibility_slots, views, drawn.geometry.clamped_bits,
			grads.mean2D_conic_color, grads.opacity, grads.opacity_stride, step, overflow_flag);
	});
}

void BACKWARD::loadStepKernels(int B)
{
	dispatchBatch(B, [](auto b) { loadKernels("backward kernel load", preprocessAndStepCUDA<decltype(b)::value>); });
}
