#include "training/densification/structure_blur.h"
#include <algorithm>
#include <cmath>
#include <c10/util/Exception.h>

namespace STRUCTURE_TENSOR
{

constexpr std::array kScales{1.0, 1.5, 2.25, 3.375};
static_assert(kScales.size() == kStructureLevels);
constexpr double kSupportSigma = 4.0;

std::vector<float> gaussianWeights(int64_t kernel_size, double sigma)
{
	const int radius = kernel_size / 2;
	std::vector<float> weights(kernel_size);
	double sum = 0.0;
	for (int k = -radius; k <= radius; ++k)
	{
		const double v = std::exp(-k * k / (2.0 * sigma * sigma));
		weights[k + radius] = v;
		sum += v;
	}
	for (float& weight : weights)
		weight /= sum;
	return weights;
}

int64_t blurKernelSize(int64_t height, int64_t width, double sigma)
{
	return std::min({static_cast<int64_t>(2 * kSupportSigma * sigma + 1) | 1, (height - 1) * 2 - 1,
		(width - 1) * 2 - 1});
}

StructureBlurPlan structureBlurPlan(int64_t height, int64_t width)
{
	// Below this size a blur has fewer weights than its kernel.
	constexpr int64_t kSmallestSide = 36;
	TORCH_CHECK_VALUE(std::min(height, width) >= kSmallestSide, "training image sides must be at least ", kSmallestSide,
		", got ", width, "x", height);
	const auto blur = [](int64_t h, int64_t w, double sigma) -> Blur {
		return {h, w, blurKernelSize(h, w, sigma), sigma};
	};
	const auto downsampled = [&](double sigma) {
		const auto scale = std::min({static_cast<int64_t>(sigma), height / 4, width / 4});
		const auto h = height / scale, w = width / scale;
		return blur(h, w, sigma / (static_cast<double>(height) / h));
	};
	StructureBlurPlan plan;
	plan.base = {height, width, 2 * kBaseRadius + 1, 1.0};
	for (size_t i = 0; i < kScales.size(); ++i)
		plan.integration[i] = downsampled(kScales[i] * 3.0);
	for (size_t i = 1; i < kScales.size(); ++i)
	{
		const auto scale = kScales[i], prev = kScales[i - 1];
		const auto sigma = std::sqrt(scale * scale - prev * prev);
		plan.smooth[i - 1] = i + 1 == kScales.size() ? downsampled(sigma) : blur(height, width, sigma);
		plan.response[i - 1] = downsampled(scale * 2.0);
	}
	for (size_t i = 0; i < kScales.size(); ++i)
		plan.wavelength_sq_inv[i] = std::pow(1.0 / kScales[i], 2);
	return plan;
}

}
