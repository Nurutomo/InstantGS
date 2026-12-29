#include "loss.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <cstdint>
#include <cstring>
#include <vector>
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#include <immintrin.h>
#define INSTANTGS_HAS_RUNTIME_AVX2 1
#endif

namespace instantgs {
namespace {

constexpr int kChannels = 3;
constexpr int kWindowRadius = 1;

bool fail(std::string &error, const char *message) {
    error = message;
    return false;
}

inline std::size_t index(int c, int y, int x, int width, int height) {
    return (static_cast<std::size_t>(c) * height + y) * width + x;
}

float channel_value(const std::vector<float> &image, int c, int y, int x,
                    int width, int height) {
    if (x < 0 || y < 0 || x >= width || y >= height) return 0.0f;
    return image[index(c, y, x, width, height)];
}

float target_value(const std::vector<float> &image, int c, int y, int x,
                   int width, int height) {
    if (x < 0 || y < 0 || x >= width || y >= height) return 0.0f;
    return image[index(c, y, x, width, height)];
}

inline float window_weight(int y_offset, int x_offset) {
    // Training taps from instantgs/training/loss.cu, not the 11x11 evaluation filter.
    constexpr float taps[] = {0.384397341753f, 0.307801329123f};
    return taps[std::abs(y_offset)] * taps[std::abs(x_offset)];
}

float half_bits_to_float(std::uint32_t half) {
    const bool negative = (half & 0x8000u) != 0;
    const std::uint32_t exponent = (half >> 10) & 0x1fu;
    const std::uint32_t mantissa = half & 0x3ffu;
    float value = 0.0f;
    if (exponent == 0x1fu) {
        value = mantissa == 0 ? std::numeric_limits<float>::infinity()
                              : std::numeric_limits<float>::quiet_NaN();
    } else if (exponent == 0) {
        value = static_cast<float>(mantissa) * 0x1p-24f;
    } else {
        value = std::ldexp(static_cast<float>(1024u + mantissa),
                           static_cast<int>(exponent) - 25);
    }
    return negative ? -value : value;
}

} // namespace

float pixel_gradient_scale(int pixels) {
    int shift = -8;
    for (int p = pixels; p > 1; p >>= 1) ++shift;
    return static_cast<float>(1 << (shift > 0 ? shift : 0));
}

float quantize_normalized_byte(std::uint8_t value) {
    return static_cast<float>(value) / 255.0f;
}

#if defined(INSTANTGS_HAS_RUNTIME_AVX2)
__attribute__((target("avx2,f16c")))
static void round_half_avx2(const float *input, float *output, std::size_t count) {
    std::size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256 values = _mm256_loadu_ps(input + i);
        // AVX2 conversion uses MXCSR round-to-nearest-even for binary16.
        const __m128i packed = _mm256_cvtps_ph(values, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_storeu_ps(output + i, _mm256_cvtph_ps(packed));
    }
    for (; i < count; ++i) {
        const __m128 scalar = _mm_set_ss(input[i]);
        const std::uint16_t bits = static_cast<std::uint16_t>(_mm_cvtsi128_si32(
            _mm_cvtps_ph(scalar, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
        const __m128 expanded = _mm_cvtph_ps(_mm_cvtsi32_si128(bits));
        _mm_store_ss(output + i, expanded);
    }
}
#endif

#if defined(INSTANTGS_HAS_RUNTIME_AVX2)
__attribute__((target("xsave")))
static bool cpu_has_avx2_f16c() {
    unsigned eax, ebx, ecx, edx;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx) || !(ecx & bit_F16C) || !(ecx & bit_AVX) || !(ecx & bit_OSXSAVE)) return false;
    if ((static_cast<unsigned long long>(_xgetbv(0)) & 0x6u) != 0x6u) return false;
    return __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) && (ebx & bit_AVX2);
}
#endif

void round_to_half_inplace(std::vector<float> &values) {
#if defined(INSTANTGS_HAS_RUNTIME_AVX2)
    if (cpu_has_avx2_f16c()) {
        round_half_avx2(values.data(), values.data(), values.size());
        return;
    }
#endif
    for (float &value : values) value = round_to_half(value);
}

float round_to_half(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::uint32_t exponent = (bits >> 23) & 0xffu;
    const std::uint32_t mantissa = bits & 0x7fffffu;
    if (exponent == 0xffu) {
        return half_bits_to_float(sign | 0x7c00u | (mantissa ? 0x200u : 0u));
    }
    const int half_exponent = static_cast<int>(exponent) - 127 + 15;
    if (half_exponent >= 31) return half_bits_to_float(sign | 0x7c00u);
    if (half_exponent > 0) {
        // Normal binary16: round off 13 low bits in place, including carry
        // into the exponent. The lowest retained bit breaks ties to even.
        bits = (bits + 0xfffu + ((bits >> 13) & 1u)) & ~0x1fffu;
        if ((bits & 0x7fffffffu) >= 0x47800000u) return half_bits_to_float(sign | 0x7c00u);
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    if (half_exponent < -10) return std::copysign(0.0f, value);
    const std::uint32_t full = mantissa | 0x800000u;
    const int shift = 14 - half_exponent;
    const std::uint32_t halfway = 1u << (shift - 1);
    const auto quantized = (full + halfway - 1u + ((full >> shift) & 1u)) >> shift;
    const auto half = sign | quantized;
    return half_bits_to_float(half);
}

bool loss_gradient_l1_dssim_l2(const std::vector<float> &rendered,
                               const std::vector<std::uint8_t> &target_rgb8,
                               int width, int height, const LossWeights &weights,
                               std::vector<float> &gradient, std::string &error, float *value) {
    if (value) *value = 0.0f;
    gradient.clear();
    if (width <= 0 || height <= 0) return fail(error, "loss image dimensions must be positive");
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    if (pixels > std::numeric_limits<std::size_t>::max() / kChannels)
        return fail(error, "loss image is too large");
    const std::size_t values = pixels * kChannels;
    if (rendered.size() != values || target_rgb8.size() != values)
        return fail(error, "rendered and target RGB buffers have the wrong size");
    if (!std::isfinite(weights.lambda_l1) || !std::isfinite(weights.lambda_dssim) ||
        !std::isfinite(weights.lambda_l2) || !std::isfinite(weights.c1) ||
        !std::isfinite(weights.c2) || !std::isfinite(weights.gradient_scale) ||
        weights.gradient_scale < 0.0f || weights.lambda_dssim < 0.0f ||
        weights.lambda_l1 < 0.0f || weights.lambda_l2 < 0.0f ||
        !(weights.c1 > 0.0f) || !(weights.c2 > 0.0f))
        return fail(error, "loss weights and SSIM constants must be finite and non-negative");
    for (float value : rendered)
        if (!std::isfinite(value)) return fail(error, "rendered image contains a non-finite value");

    std::vector<float> target(values);
    std::transform(target_rgb8.begin(), target_rgb8.end(), target.begin(),
                   [](std::uint8_t value) { return quantize_normalized_byte(value); });
    gradient.assign(values, 0.0f);
    double total = 0.0;
    const float inv_count = 1.0f / static_cast<float>(values);
    const float d_ssim_scale = -weights.lambda_dssim * inv_count * weights.gradient_scale;
    const float l1_scale = weights.lambda_l1 * inv_count * weights.gradient_scale;
    const float l2_scale = 2.0f * weights.lambda_l2 * inv_count * weights.gradient_scale;

    for (int c = 0; c < kChannels; ++c) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                float mean_x = 0.0f, mean_y = 0.0f;
                float second_x = 0.0f, second_y = 0.0f, cross = 0.0f;
                for (int ky = -kWindowRadius; ky <= kWindowRadius; ++ky) {
                    for (int kx = -kWindowRadius; kx <= kWindowRadius; ++kx) {
                        const float w = window_weight(ky, kx);
                        const float a = channel_value(rendered, c, y + ky, x + kx, width, height);
                        const float b = target_value(target, c, y + ky, x + kx, width, height);
                        mean_x += w * a;
                        mean_y += w * b;
                        second_x += w * a * a;
                        second_y += w * b * b;
                        cross += w * a * b;
                    }
                }
                const float var_x = second_x - mean_x * mean_x;
                const float var_y = second_y - mean_y * mean_y;
                const float cov_xy = cross - mean_x * mean_y;
                const float A = mean_x * mean_x + mean_y * mean_y + weights.c1;
                const float B = var_x + var_y + weights.c2;
                const float C = 2.0f * mean_x * mean_y + weights.c1;
                const float D = 2.0f * cov_xy + weights.c2;
                if (value) {
                    const float ssim = (C * D) / (A * B);
                    const std::size_t pixel_index = index(c, y, x, width, height);
                    const float diff = rendered[pixel_index] - target[pixel_index];
                    total += weights.lambda_l1 * std::fabs(diff) +
                             weights.lambda_l2 * diff * diff +
                             weights.lambda_dssim * (1.0f - ssim);
                }
                const float dmean_u = 2.0f * mean_y * D / (A * B) -
                                      2.0f * mean_x * C * D / (A * A * B);
                const float dvar_x = -C * D / (A * B * B);
                const float dcov_xy = 2.0f * C / (A * B);

                for (int ky = -kWindowRadius; ky <= kWindowRadius; ++ky) {
                    const int py = y + ky;
                    if (py < 0 || py >= height) continue;
                    for (int kx = -kWindowRadius; kx <= kWindowRadius; ++kx) {
                        const int px = x + kx;
                        if (px < 0 || px >= width) continue;
                        const float w = window_weight(ky, kx);
                        const std::size_t pixel_index = index(c, py, px, width, height);
                        const float a = rendered[pixel_index];
                        const float b = target[pixel_index];
                        const float local = dmean_u + 2.0f * (a - mean_x) * dvar_x +
                                            (b - mean_y) * dcov_xy;
                        gradient[pixel_index] += d_ssim_scale * w * local;
                    }
                }
            }
        }
    }
    for (std::size_t pixel_index = 0; pixel_index < values; ++pixel_index) {
        const float diff = rendered[pixel_index] - target[pixel_index];
        const float d_l1 = l1_scale * (diff > 0.0f ? 1.0f : diff < 0.0f ? -1.0f : 0.0f);
        const float d_l2 = l2_scale * diff;
        gradient[pixel_index] += d_l1 + d_l2;
    }
    if (value) *value = static_cast<float>(total / static_cast<double>(values));
    return true;
}

bool loss_value_l1_dssim_l2(const std::vector<float> &rendered,
                            const std::vector<std::uint8_t> &target_rgb8,
                            int width, int height, const LossWeights &weights,
                            float &value, std::string &error) {
    value = 0.0f;
    if (width <= 0 || height <= 0) return fail(error, "loss image dimensions must be positive");
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    if (pixels > std::numeric_limits<std::size_t>::max() / kChannels)
        return fail(error, "loss image is too large");
    const std::size_t values = pixels * kChannels;
    if (rendered.size() != values || target_rgb8.size() != values)
        return fail(error, "rendered and target RGB buffers have the wrong size");
    if (!std::isfinite(weights.lambda_l1) || !std::isfinite(weights.lambda_dssim) ||
        !std::isfinite(weights.lambda_l2) || !std::isfinite(weights.c1) ||
        !std::isfinite(weights.c2) || weights.lambda_dssim < 0.0f ||
        weights.lambda_l1 < 0.0f || weights.lambda_l2 < 0.0f ||
        !(weights.c1 > 0.0f) || !(weights.c2 > 0.0f))
        return fail(error, "loss weights and SSIM constants must be finite and non-negative");
    for (float channel : rendered)
        if (!std::isfinite(channel)) return fail(error, "rendered image contains a non-finite value");

    std::vector<float> target(values);
    std::transform(target_rgb8.begin(), target_rgb8.end(), target.begin(),
                   [](std::uint8_t channel) { return quantize_normalized_byte(channel); });
    double total = 0.0;
    for (int c = 0; c < kChannels; ++c) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                float mean_x = 0.0f, mean_y = 0.0f;
                float second_x = 0.0f, second_y = 0.0f, cross = 0.0f;
                for (int ky = -kWindowRadius; ky <= kWindowRadius; ++ky) {
                    for (int kx = -kWindowRadius; kx <= kWindowRadius; ++kx) {
                        const float w = window_weight(ky, kx);
                        const float a = channel_value(rendered, c, y + ky, x + kx, width, height);
                        const float b = target_value(target, c, y + ky, x + kx, width, height);
                        mean_x += w * a;
                        mean_y += w * b;
                        second_x += w * a * a;
                        second_y += w * b * b;
                        cross += w * a * b;
                    }
                }
                const float var_x = second_x - mean_x * mean_x;
                const float var_y = second_y - mean_y * mean_y;
                const float cov_xy = cross - mean_x * mean_y;
                const float A = mean_x * mean_x + mean_y * mean_y + weights.c1;
                const float B = var_x + var_y + weights.c2;
                const float C = 2.0f * mean_x * mean_y + weights.c1;
                const float D = 2.0f * cov_xy + weights.c2;
                const float ssim = (C * D) / (A * B);
                const std::size_t pixel_index = index(c, y, x, width, height);
                const float diff = rendered[pixel_index] - target[pixel_index];
                total += weights.lambda_l1 * std::fabs(diff) +
                         weights.lambda_l2 * diff * diff +
                         weights.lambda_dssim * (1.0f - ssim);
            }
        }
    }
    value = static_cast<float>(total / static_cast<double>(values));
    return true;
}

} // namespace instantgs
