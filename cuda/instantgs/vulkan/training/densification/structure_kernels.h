#pragma once
#include "common/contract.h"

#ifdef __cplusplus
#include <array>
#include <cstring>
#include <string>
#include <vector>
#include "common/programs.h"
#include "training/densification/structure_blur.h"

namespace igs {
#endif

struct StructureLevelArgs
{
	uint offset, width, height;
	float scale_x, scale_y, wavelength_sq_inv, pad0, pad1;
};

struct StructureArgs
{
	uint out_w, out_h, dst;
	IGS_ROW float4 weights[4];
	StructureLevelArgs src, next, tensor[kStructureLevels], band[kStructureBands];
};

struct StructureImage { Ptr<uint8_t> image; Ptr<uint16_t> map; };

#ifdef __cplusplus
using namespace STRUCTURE_TENSOR;

static_assert(sizeof(StructureArgs) == 80 + 32 * (2 + kStructureLevels + kStructureBands));

struct StructureStep
{
	std::string kernel;
	StructureArgs args;
	instantgs::Groups groups;
};
// Bytes, Products and multiscale_accumulate, then the steps of each level and band.
constexpr uint32_t kStructureSteps = 3 + kStructureLevels + 2 * kStructureBands;
struct StructurePlan
{
	uint64_t scratch_words = 0;
	std::vector<StructureStep> steps;

	uint32_t take(uint64_t images, uint32_t height, uint32_t width)
	{
		const uint64_t at = scratch_words;
		scratch_words += images * height * width;
		return (uint32_t)at;
	}

	StructureArgs& add(const std::string& kernel, const StructureArgs& args, instantgs::Groups groups)
	{
		steps.push_back({kernel, args, groups});
		return steps.back().args;
	}
};

inline std::string blurKernel(Stage stage, int radius)
{
	constexpr const char* kNames[] = {"bytes", "plane", "products", "down", "down_normalized", "band",
		"band_upsampled"};
	return std::string("structure_blur_") + kNames[(int)stage] + "_" + std::to_string(radius);
}

inline StructureLevelArgs resampledLevel(uint32_t offset, const Blur& level, const Blur& out)
{
	return {offset, (uint32_t)level.width, (uint32_t)level.height, (float)level.width / (float)out.width,
		(float)level.height / (float)out.height};
}

inline StructurePlan structurePlan(const StructureBlurPlan& blurs, uint32_t views)
{
	const auto& [base, integration, smooth, response, wavelength_sq_inv] = blurs;
	const uint32_t height = (uint32_t)base.height, width = (uint32_t)base.width;
	StructurePlan plan;
	const uint32_t base_smooth = plan.take(3 * views, height, width);
	const uint32_t products = plan.take(3 * views, height, width);
	std::array<uint32_t, kStructureBands> next;
	for (int i = 0; i < kStructureBands; ++i)
		next[i] = plan.take(3 * views, smooth[i].height, smooth[i].width);
	std::array<uint32_t, kStructureLevels> tensor;
	for (int i = 0; i < kStructureLevels; ++i)
		tensor[i] = plan.take(3 * views, integration[i].height, integration[i].width);
	std::array<uint32_t, kStructureBands> band;
	for (int i = 0; i < kStructureBands; ++i)
		band[i] = plan.take(views, response[i].height, response[i].width);

	const auto step = [&](Stage stage, uint32_t src, uint32_t dst, const Blur& out) -> StructureArgs& {
		const int radius = (int)out.kernel_size / 2;
		const bool one_plane = stage == Stage::Products || stage == Stage::Band || stage == Stage::BandUpsampled;
		StructureArgs a = {.out_w = (uint32_t)out.width, .out_h = (uint32_t)out.height, .dst = dst,
			.src = resampledLevel(src, base, out)};
		const auto weights = gaussianWeights(out.kernel_size, out.sigma);
		std::memcpy(a.weights, weights.data(), sizeof(float) * weights.size());
		return plan.add(blurKernel(stage, radius), a, {blocksFor(a.out_w, kBlurTileW),
			blocksFor(a.out_h, blurTileHeight(stage, radius)), (one_plane ? 1 : 3) * views});
	};
	step(Stage::Bytes, 0, base_smooth, base);
	step(Stage::Products, base_smooth, products, base);
	for (int i = 0; i < kStructureLevels; ++i)
		step(Stage::DownNormalized, products, tensor[i], integration[i]);
	for (int i = 0; i < kStructureBands; ++i)
	{
		const bool upsampled = i + 1 == kStructureBands;
		const uint32_t current = i ? next[i - 1] : base_smooth;
		step(upsampled ? Stage::Down : Stage::Plane, current, next[i], smooth[i]);
		step(upsampled ? Stage::BandUpsampled : Stage::Band, current, band[i], response[i]).next =
			resampledLevel(next[i], smooth[i], base);
	}

	StructureArgs last = {.out_w = width, .out_h = height, .src = resampledLevel(base_smooth, base, base)};
	for (int i = 0; i < kStructureLevels; ++i)
	{
		last.tensor[i] = resampledLevel(tensor[i], integration[i], base);
		last.tensor[i].wavelength_sq_inv = wavelength_sq_inv[i];
	}
	for (int i = 0; i < kStructureBands; ++i)
		last.band[i] = resampledLevel(band[i], response[i], base);
	plan.add("multiscale_accumulate", last,
		{blocksFor(width, kStructureMapGroupW), blocksFor(height, kStructureMapGroupH), views});
	return plan;
}

}
#endif
