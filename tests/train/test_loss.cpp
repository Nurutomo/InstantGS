#include "../../src/train/loss.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

// Independently generate the normalized three taps from loss.cu's sigma.
constexpr int kWindowRadius = 1;
constexpr double kWindowSigma = 1.5;

double gaussian_weight(int offset) {
    const double x = static_cast<double>(offset);
    return std::exp(-(x * x) / (2.0 * kWindowSigma * kWindowSigma));
}

double window_weight(int y_offset, int x_offset) {
    double normalization = 0.0;
    for (int offset = -kWindowRadius; offset <= kWindowRadius; ++offset)
        normalization += gaussian_weight(offset);
    return gaussian_weight(y_offset) * gaussian_weight(x_offset) /
           (normalization * normalization);
}

float sample(const std::vector<float> &image, int c, int y, int x, int width, int height) {
    if (x < 0 || y < 0 || x >= width || y >= height) return 0.0f;
    return image[(static_cast<std::size_t>(c) * height + y) * width + x];
}

double scalar_loss(const std::vector<float> &rendered, const std::vector<float> &target,
                   int width, int height, const instantgs::LossWeights &weights) {
    const std::size_t values = rendered.size();
    double l1 = 0.0, l2 = 0.0, ssim_sum = 0.0;
    for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                double mean_x = 0.0, mean_y = 0.0, xx = 0.0, yy = 0.0, xy = 0.0;
                for (int ky = -kWindowRadius; ky <= kWindowRadius; ++ky) {
                    for (int kx = -kWindowRadius; kx <= kWindowRadius; ++kx) {
                        const double w = window_weight(ky, kx);
                        const double a = sample(rendered, c, y + ky, x + kx, width, height);
                        const double b = sample(target, c, y + ky, x + kx, width, height);
                        mean_x += w * a;
                        mean_y += w * b;
                        xx += w * a * a;
                        yy += w * b * b;
                        xy += w * a * b;
                    }
                }
                const double var_x = xx - mean_x * mean_x;
                const double var_y = yy - mean_y * mean_y;
                const double cov = xy - mean_x * mean_y;
                const double C = 2.0 * mean_x * mean_y + weights.c1;
                const double D = 2.0 * cov + weights.c2;
                const double A = mean_x * mean_x + mean_y * mean_y + weights.c1;
                const double B = var_x + var_y + weights.c2;
                ssim_sum += (C * D) / (A * B);
            }
        }
    }
    for (std::size_t i = 0; i < values; ++i) {
        const float diff = rendered[i] - target[i];
        l1 += std::fabs(diff);
        l2 += diff * diff;
    }
    return weights.lambda_l1 * l1 / static_cast<float>(values) +
           weights.lambda_dssim * (1.0f - ssim_sum / static_cast<float>(values)) +
           weights.lambda_l2 * l2 / static_cast<float>(values);
}

void check_combined_gradient() {
    const int width = 3, height = 3;
    std::vector<float> rendered = {0.1f, 0.7f, 0.3f, 0.9f, 0.4f, 0.2f,
                                   0.6f, 0.2f, 0.8f, 0.1f, 0.5f, 0.95f,
                                   0.25f, 0.75f, 0.35f, 0.55f, 0.05f, 0.65f,
                                   0.1f, 0.4f, 0.9f, 0.3f, 0.5f, 0.6f, 0.25f, 0.75f, 0.35f};
    std::vector<std::uint8_t> target_rgb8 = {64, 150, 100, 200, 90, 40,
                                             140, 30, 180, 60, 120, 220,
                                             80, 170, 90, 130, 20, 160,
                                             0, 80, 255, 60, 100, 120, 80, 170, 90};
    std::vector<float> target(target_rgb8.size());
    std::transform(target_rgb8.begin(), target_rgb8.end(), target.begin(),
                   [](std::uint8_t value) { return static_cast<float>(value) / 255.0f; });
    instantgs::LossWeights weights;
    weights.lambda_l1 = 0.35f;
    weights.lambda_dssim = 0.2f;
    weights.lambda_l2 = 1.25f;
    weights.gradient_scale = 2.5f;
    std::vector<float> gradient;
    std::string error;
    assert(instantgs::loss_gradient_l1_dssim_l2(
        rendered, target_rgb8, width, height, weights, gradient, error));
    assert(gradient.size() == rendered.size());
    float fused_loss = 0.0f;
    std::vector<float> fused_gradient;
    assert(instantgs::loss_gradient_l1_dssim_l2(
        rendered, target_rgb8, width, height, weights, fused_gradient, error, &fused_loss));
    assert(fused_gradient == gradient);
    float implementation_loss = 0.0f;
    std::string value_error;
    assert(instantgs::loss_value_l1_dssim_l2(
        rendered, target_rgb8, width, height, weights, implementation_loss, value_error));
    assert(fused_loss == implementation_loss);
    assert(std::fabs(implementation_loss - scalar_loss(rendered, target, width, height, weights)) < 2e-6);
    // Use a central difference with double-precision scalar-loss accumulation.
    const float epsilon = 1e-4f;
    for (std::size_t i = 0; i < rendered.size(); ++i) {
        const float near_plus = rendered[i] + epsilon, near_minus = rendered[i] - epsilon;
        std::vector<float> stepped = rendered;
        stepped[i] = near_plus;
        const double f_plus = scalar_loss(stepped, target, width, height, weights);
        stepped[i] = near_minus;
        const double f_minus = scalar_loss(stepped, target, width, height, weights);
        const double finite_difference = (f_plus - f_minus) / (near_plus - near_minus);
        assert(std::fabs(gradient[i] - weights.gradient_scale * finite_difference) < 2e-5);
    }
}

} // namespace

void check_pixel_gradient_scale() {
    assert(instantgs::pixel_gradient_scale(1) == 1.0f);
    assert(instantgs::pixel_gradient_scale(64) == 1.0f);
    assert(instantgs::pixel_gradient_scale(256) == 1.0f);
    assert(instantgs::pixel_gradient_scale(512) == 2.0f);
    assert(instantgs::pixel_gradient_scale(1024) == 4.0f);
    assert(instantgs::pixel_gradient_scale(640000) == 2048.0f);
}

void check_half_buffer_avx2_parity() {
    std::vector<float> values(8193);
    for (std::size_t i = 0; i < values.size(); ++i) {
        const std::uint32_t bits = static_cast<std::uint32_t>(i * 2654435761u);
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        values[i] = std::isfinite(value) ? value : static_cast<float>(static_cast<int>(i % 101) - 50) / 37.0f;
    }
    for (float value : {0.0f, -0.0f, 0x1p-24f, -0x1p-25f, 65504.0f, 65520.0f,
                        std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}) values.push_back(value);
    auto expected = values;
    for (float &value : expected) value = instantgs::round_to_half(value);
    instantgs::round_to_half_inplace(values);
    assert(std::memcmp(values.data(), expected.data(), values.size() * sizeof(float)) == 0);
}

void check_half_rounding() {
    assert(instantgs::round_to_half(0.0f) == 0.0f);
    assert(instantgs::round_to_half(1.0f) == 1.0f);
    assert(instantgs::round_to_half(0.5f) == 0.5f);
    assert(instantgs::round_to_half(-0.25f) == -0.25f);
    // Half has a 10-bit mantissa: 0.1 rounds to 0.0999755859375.
    assert(instantgs::round_to_half(0.1f) == 0.0999755859375f);
    // Values just above the midpoint round to even; 1.0009765625 is representable.
    assert(instantgs::round_to_half(1.0009765625f) == 1.0009765625f);
    assert(instantgs::round_to_half(1.00048828125f) == 1.0f);
    assert(std::isinf(instantgs::round_to_half(1.0e30f)));
    assert(instantgs::round_to_half(65504.0f) == 65504.0f);
    assert(std::isinf(instantgs::round_to_half(65520.0f)));
    assert(instantgs::round_to_half(0x1p-25f) == 0.0f);
    assert(std::signbit(instantgs::round_to_half(-0x1p-26f)));
    assert(instantgs::round_to_half(3 * 0x1p-25f) == 0x1p-23f);
    assert(instantgs::round_to_half(0x1p-14f - 0x1p-25f) == 0x1p-14f);
    assert(instantgs::round_to_half(2.0f - 0x1p-11f) == 2.0f);
}

int main() {
    using instantgs::LossWeights;
    using instantgs::loss_gradient_l1_dssim_l2;
    check_pixel_gradient_scale();
    check_half_rounding();
    check_half_buffer_avx2_parity();
    std::string error;
    std::vector<float> rendered(2 * 2 * 3, 0.6f);
    std::vector<std::uint8_t> target(2 * 2 * 3, 128);
    std::vector<float> gradient;

    LossWeights weights;
    weights.lambda_l1 = 0.5f;
    weights.lambda_dssim = 0.0f;
    weights.lambda_l2 = 2.0f;
    weights.gradient_scale = 1.0f;
    assert(loss_gradient_l1_dssim_l2(rendered, target, 2, 2, weights, gradient, error));
    assert(gradient.size() == rendered.size());
    const float diff = 0.6f - 128.0f / 255.0f;
    const float expected = (0.5f + 4.0f * diff) / static_cast<float>(rendered.size());
    for (float value : gradient) assert(std::fabs(value - expected) < 1e-6f);
    weights.gradient_scale = 2.5f;
    assert(loss_gradient_l1_dssim_l2(rendered, target, 2, 2, weights, gradient, error));
    for (float value : gradient) assert(std::fabs(value - expected * 2.5f) < 1e-6f);

    weights.gradient_scale = 1.0f;
    weights.lambda_l1 = 0.0f;
    weights.lambda_l2 = 0.0f;
    weights.lambda_dssim = 0.2f;
    assert(loss_gradient_l1_dssim_l2(rendered, target, 2, 2, weights, gradient, error));
    for (float value : gradient) assert(std::isfinite(value));

    check_combined_gradient();
    const LossWeights defaults;
    assert(defaults.lambda_dssim == 0.2f && defaults.lambda_l2 == 6.0f);
    assert(defaults.lambda_l1 == 1.0f - defaults.lambda_dssim);
    for (int i = 0; i <= 255; ++i)
        assert(instantgs::quantize_normalized_byte(i) == i / 255.0f);

    rendered[0] = std::numeric_limits<float>::quiet_NaN();
    assert(!loss_gradient_l1_dssim_l2(rendered, target, 2, 2, weights, gradient, error));
    assert(!error.empty());
    return 0;
}
