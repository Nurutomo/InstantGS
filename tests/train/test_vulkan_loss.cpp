#include "vulkan_loss.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>

using namespace instantgs;

namespace {
void compare(VulkanLoss &gpu, int width, int height, TrainingLossConfig config, bool matching = false) {
    TrainingCamera camera;
    camera.width = width;
    camera.height = height;
    const int n = width * height;
    camera.target_rgb8.resize(3 * n);
    std::vector<float> rendered(3 * n), expected, actual;
    for (int i = 0; i < 3 * n; ++i) {
        auto &byte = camera.target_rgb8[3 * (i % n) + i / n];
        byte = (71 * i + 13) % 256;
        rendered[i] = matching ? quantize_normalized_byte(byte) : (i * 43 % 293 - 17) / 255.f;
    }
    std::string error;
    float cpu_value, gpu_value;
    assert(compute_training_pixel_gradient(rendered, camera, config, expected, error, &cpu_value));
    assert(gpu.compute(rendered, camera, config, actual, error, &gpu_value));
    assert(std::abs(cpu_value - gpu_value) < 2e-6f);
    assert(actual.size() == expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i)
        assert(std::abs(actual[i] - expected[i]) <= 2e-5f * config.pixel_gradient_scale / (3 * n));
    std::vector<float> gradient_only;
    assert(gpu.compute(rendered, camera, config, gradient_only, error));
    assert(gradient_only == actual);
}
} // namespace

int main() {
    VulkanContext context;
    std::string error;
    if (!context.initialize(error)) {
        std::cerr << error << '\n';
        return 77;
    }
    VulkanLoss loss;
    assert(loss.initialize(context, error));
    compare(loss, 9, 8, {});
    // Exercise SPIR-V even on software Vulkan CI.
    assert(loss.initialize_compute(context, error));
    compare(loss, 1, 1, {});
    compare(loss, 17, 19, {});
    compare(loss, 32, 16, {}, true);
    TrainingLossConfig config;
    config.weights = {0.f, 1.f, 0.f, .002f, .004f, 9.f};
    config.pixel_gradient_scale = 4.f;
    compare(loss, 35, 17, config);
    config.weights.lambda_dssim = 0.f;
    config.weights.lambda_l1 = 1.f;
    compare(loss, 1, 11, config);
    config.pixel_gradient_scale = 0.f;
    compare(loss, 21, 1, config);

    TrainingCamera camera;
    camera.width = camera.height = 1;
    std::vector<float> gradient, rgb(3);
    assert(!loss.compute(rgb, camera, {}, gradient, error));
    camera.target_rgb8.resize(3);
    config.weights.c1 = 0.f;
    assert(!loss.compute(rgb, camera, config, gradient, error));
    rgb[0] = std::numeric_limits<float>::quiet_NaN();
    assert(!loss.compute(rgb, camera, {}, gradient, error));
}
