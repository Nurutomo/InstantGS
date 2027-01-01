#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include "common/cuda.h"
#include "rasterizer/draw.h"

namespace launch_graph { class List; }
struct AdamStep;

struct __align__(8) RGBOpacity
{
	__half2 rg;
	__half2 bo;
};
static_assert(sizeof(RGBOpacity) == 8, "RGBOpacity must stay an 8B record");

struct __align__(16) Mean2DConicOpacity
{
	float2 xy;
	uint32_t cholesky_sw, cholesky_t_opacity;
};
static_assert(sizeof(Mean2DConicOpacity) == 16, "Mean2DConicOpacity must stay a 16B record");

struct __align__(16) Mean2DConicColorGrad
{
	float2 dL_dmean2D; // Before the step without the factor of the conic.
	float3 dL_dconic2D;
	float3 dL_dcolors;
};
static_assert(sizeof(Mean2DConicColorGrad) == kRecordFloats * sizeof(float));

struct ProjectedGrads
{
	Mean2DConicColorGrad* mean2D_conic_color;
	float* opacity;
	int opacity_stride;
};
inline ProjectedGrads projectedGrads(float* words, const unsigned int splat_cap, const int opacity_stride)
{
	auto* const mean2D_conic_color = reinterpret_cast<Mean2DConicColorGrad*>(words);
	return {mean2D_conic_color, reinterpret_cast<float*>(mean2D_conic_color + splat_cap), opacity_stride};
}

namespace pair_capacity { struct PairReplayState; }

namespace CudaRasterizer
{
	struct __align__(16) BlockBounds
	{
		float3 centre;
		__half2 radius_scale;
	};
	static_assert(sizeof(BlockBounds) == 16, "BlockBounds must stay a 16B record");

	size_t requiredSampleStateBytes(bool training, unsigned int cap, int num_tiles);
	void resetRasterizerState();

	void prewarmForward(int views);
	void prewarmBackward(int views, bool abs_grad, bool statistics);

	void computeBlockBounds(int P, const float4* pos_opacity, const float* scales, BlockBounds* block_bounds,
		cudaStream_t stream);

	class Rasterizer
	{
	public:
		struct GaussianInputs
		{
			int P, D;
			const float4* pos_opacity;
			const vec3* dc;
			const signed char* sh_rest;
			const vec3* scales;
			const float4* rotations;
			float compact_box_mult;
			const BlockBounds* block_bounds;
		};

		struct ResizeBuffers
		{
			std::function<char*(size_t)> geometry, binning, image, sample;
			pair_capacity::PairReplayState& pair_replay;
		};

		struct ForwardResult;

		static ForwardResult forward(FORWARD::Variant variant, const ResizeBuffers& buffers, const Cameras& cams,
			const GaussianInputs& scene, const ImageSettings& image, void* out_color,
			unsigned int splat_cap, bool entropy, int64_t training_sequence, cudaStream_t stream,
			launch_graph::List& list);

		static void backward(const ForwardResult& drawn, const uint32_t* dL_dpixels_px2, const ProjectedGrads& grads,
			RenderVariant variant, const AdamStep& step, uint32_t freq_transmittance_gate,
			const unsigned int* overflow_flag, int clear_record, launch_graph::List& list);

		static void forwardRender(FORWARD::Variant variant, const ResizeBuffers& buffers, const Cameras& cams,
			const GaussianInputs& scene, const ImageSettings& image, void* out_color, cudaStream_t stream);
	};

	void clearProjectedGrads(const Rasterizer::ForwardResult& drawn, const ProjectedGrads& grads,
		float* entropy_reciprocals, launch_graph::List& list);

	// A slot that consumeDraw reports needs forwardRender.
	int renderDraw(FORWARD::Variant variant, const Rasterizer::ResizeBuffers& buffers, const Cameras& cams,
		const Rasterizer::GaussianInputs& scene, const ImageSettings& image, void* out_color, cudaStream_t stream);
}
