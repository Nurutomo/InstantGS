#pragma once

#include "common/contract.h"

#ifdef __cplusplus
namespace igs {
using ::opacityStride;
#else
struct RGBOpacity { uint rg, bo; };
struct Mean2DConicOpacity { float2 xy; uint cholesky_sw, cholesky_t_opacity; };
#endif

inline uint opacityStride(uint flags)
{
	return opacityStride((flags & FLAG_ABS_GRAD) != 0u, (flags & FLAG_FREQ_STATS) != 0u);
}
inline uint gradWord(uint v, uint k, uint cap, uint flags)
{
	return k < kRecordFloats ? kRecordFloats * v + k
		: kRecordFloats * cap + opacityStride(flags) * v + k - kRecordFloats;
}

#ifdef __cplusplus
}
#else
// A sphere around the centres of a block of 32 Gaussians, and their largest scale; radius and scale are rounded up.
struct BlockBounds { float3 centre; uint radius_scale; };
#endif

#ifdef __cplusplus
#include <cstdint>
#include <string>
#include "common/formats.h"
#include "rasterizer/draw.h"
#include "rasterizer/buffers.h"

// Names follow instantgs/cuda, CUDA in them included: both backends give a thing the same name.
namespace CudaRasterizer
{
	using instantgs::ForwardScratch;
	using instantgs::Gpu;
	using instantgs::Programs;

	constexpr uint32_t kRenderSlot = 0;

	inline std::string preprocessKernel(const Gpu& g, bool training)
	{
		return (training ? "train_preprocess_w" : "preprocess_w") + std::to_string(g.subgroup);
	}

	struct RenderNames
	{
		std::string tiles, split;
	};

	inline RenderNames renderKernel(FORWARD::Variant variant)
	{
		const std::string render = FORWARD::storesTraining(variant) ? "train_render" : "render";
		const std::string output = variant == FORWARD::Variant::kRenderFP16 ? "_fp16" : "";
		return {render + output, render + "_split" + output};
	}

	inline std::string sortKernel(const Gpu& g, const std::string& name)
	{
		return name + (g.subgroup == 32 ? "_w32" : "");
	}

	inline std::string backwardKernel(const Gpu& g, RenderVariant variant)
	{
		static constexpr const char* kVariants[] = {"", "_abs", "_freq"};
		return std::string("backward_render") + kVariants[(int)variant]
			+ (!g.float_atomics ? "_cas" : g.subgroup == 32 ? g.matrix ? "_cm" : "_w32" : "");
	}

	inline std::string stepKernel(const Gpu& g, uint32_t views)
	{
		return "preprocess_and_step_v" + std::to_string(views) + (g.subgroup == 32 ? "" : "_wg");
	}

	class Rasterizer
	{
	public:
		struct GaussianInputs
		{
			int P, D;
			float compact_box_mult;
		};

		static void describe(const ForwardScratch& scratch, const Cameras& cams, const GaussianInputs& scene,
			const ImageSettings& image, igs::Iteration& block);
		static void forward(const ForwardScratch& scratch, const igs::Iteration& block, uint32_t k,
			VkCommandBuffer cmd, VkCommandBuffer tiles_cmd, FORWARD::Variant variant);
		static void backward(const ForwardScratch& scratch, uint32_t freq_transmittance_gate,
			igs::Iteration& block, uint32_t k, VkCommandBuffer cmd);
		static void forwardRender(ForwardScratch& scratch, const Cameras& cams, const GaussianInputs& scene,
			const ImageSettings& image, const instantgs::Buffer& out_color, FORWARD::Variant variant);
	};

	inline void prewarmForward(Programs& programs, FORWARD::Variant variant)
	{
		const Gpu& g = programs.g;
		for (const char* name : {"walk_large_splats", "place_tiles", "place_spilled_pairs", "count_tile_buckets",
			"tile_schedule_scatter", "clear_counts"})
			programs.add(name);
		for (const char* name : {"sort_long_tiles", "sort_tiles"})
			programs.add(sortKernel(g, name), g.subgroup == 32 ? 32 : 0);
		const RenderNames render = renderKernel(variant);
		programs.add(render.tiles);
		programs.add(render.split);
		programs.add(preprocessKernel(g, FORWARD::storesTraining(variant)), g.subgroup);
	}

	inline void prewarmBackward(Programs& programs, int views, bool abs_grad, bool statistics)
	{
		const Gpu& g = programs.g;
		programs.add("zero_visible_projected_grads");
		programs.add(backwardKernel(g, renderVariant(abs_grad, statistics)),
			g.subgroup == 32 && g.float_atomics ? 32 : 0);
		programs.add(stepKernel(g, (uint32_t)views), g.subgroup == 32 ? 32 : 0);
	}

	void computeBlockBounds(const ForwardScratch& scratch, uint32_t P, uint32_t k, VkCommandBuffer cmd);
	void computeBlockBounds(ForwardScratch& scratch, const std::shared_ptr<instantgs::StorageTensors>& tensors);
	void prepareRender(ForwardScratch& scratch, const instantgs::Frame& frame, FORWARD::Variant variant);
	VkCommandBuffer recordFrame(ForwardScratch& scratch, instantgs::RecordedFrame& frame, uint32_t k,
		const igs::Iteration& block, FORWARD::Variant variant);
}
#endif
