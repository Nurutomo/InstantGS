#pragma once
#include <array>
#include <cstdint>
#include <vector>
#include "common/constants.h"

namespace STRUCTURE_TENSOR
{

constexpr int kBaseRadius = 4;
constexpr int kStructureChunkPixels = 5000000;

enum class Stage { Bytes, Plane, Products, Down, DownNormalized, Band, BandUpsampled };

constexpr int blurTileHeight(const Stage stage, const int radius)
{
	return BLUR_TILE_H(stage == Stage::Products, stage == Stage::Down || stage == Stage::DownNormalized, radius);
}

std::vector<float> gaussianWeights(int64_t kernel_size, double sigma);

struct Blur { int64_t height, width, kernel_size; double sigma; };

struct StructureBlurPlan {
	Blur base;
	std::array<Blur, kStructureLevels> integration;
	std::array<Blur, kStructureBands> smooth, response;  // The last band's smooth image is smaller than the base.
	std::array<float, kStructureLevels> wavelength_sq_inv;
};

StructureBlurPlan structureBlurPlan(int64_t height, int64_t width);

}
