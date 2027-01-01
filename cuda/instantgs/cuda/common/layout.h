#pragma once

#include "common/formats.h"

namespace STORAGE
{
using Parameter = float;
using ShRestValue = std::int8_t;

using AdamMomentWord = std::int32_t;
using AdamExponent = std::int8_t;
using AdamMomentBits = unsigned int;
}

// SH values, all moments and their exponents are tensors of [Gaussians, rows] stored in records: the rows of one
// 32-Gaussian block follow each other, 32 elements per row (recordRow in quantization.cuh).
// Exponent rows pack one word per coefficient. Parameter words use three exponent bytes. Moment words use all four.
constexpr int kShExponentWordBytes = sizeof(std::uint32_t);

namespace ADAM
{
namespace sh_rest
{
constexpr int kStateRows = kShRestCoefficients + 1;
constexpr int kExponentRows = kShExponentWordBytes * kStateRows / kExponentBlockGaussians;
}
}

struct DensificationStats
{
	float xyz_gradient_accum, xyz_gradient_accum_abs;
	DensificationViewCount denom;
	DensificationViewCount ever_visible : 1, moment_start_step : 32 - kMomentStartStepShift;
};
static_assert(sizeof(DensificationStats) == kDensificationStatsWords * sizeof(int), "DensificationStats row width");
static_assert(sizeof(FreqStats) == kFreqStatsWords * sizeof(int), "FreqStats row width");
