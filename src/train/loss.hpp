#ifndef INSTANTGS_TRAIN_LOSS_HPP
#define INSTANTGS_TRAIN_LOSS_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace instantgs {

// Matches the reference per-view loss gradient scale for an H x W image.
float pixel_gradient_scale(int pixels);
float quantize_normalized_byte(std::uint8_t value);

// Round-trips a value through IEEE binary16 (round-to-nearest-even), matching the
// reference rasterizer's FP16 pixel and gradient storage.
float round_to_half(float value);
void round_to_half_inplace(std::vector<float> &values);

struct LossWeights {
    float lambda_l1 = 0.8f; // 1 - default lambda_dssim in instantgs/interface/training.cpp
    float lambda_dssim = 0.2f;
    float lambda_l2 = 6.0f;
    float c1 = 0.01f * 0.01f;
    float c2 = 0.03f * 0.03f;
    float gradient_scale = 1.0f;
};

// Produces d(loss)/d(rendered pixel) for normalized planar RGB and RGB8 targets.
// Both vectors have C*H*W elements. Gradients are normalized by C*H*W and multiplied
// by gradient_scale, matching the original per-view fused loss convention.
bool loss_gradient_l1_dssim_l2(const std::vector<float> &rendered,
                               const std::vector<std::uint8_t> &target_rgb8,
                               int width, int height, const LossWeights &weights,
                               std::vector<float> &gradient, std::string &error,
                               float *value = nullptr);

// Same L1 + L2 + DSSIM objective the gradient is the derivative of.
bool loss_value_l1_dssim_l2(const std::vector<float> &rendered,
                            const std::vector<std::uint8_t> &target_rgb8,
                            int width, int height, const LossWeights &weights,
                            float &value, std::string &error);

} // namespace instantgs

#endif
