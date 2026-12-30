#include "vulkan_loss.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace instantgs {
namespace {
struct Push {
    int width, height, first_row, rows, input_row, plane_size;
    float l1, dssim, l2, c1, c2, l1_scale, ssim_scale, l2_scale;
    std::uint32_t report; // bit 0: write per-group loss, bit 1: round output gradient to FP16
};
static_assert(sizeof(Push) == 60);

const float *byte_to_float_lut() {
    static const auto lut = []() {
        std::array<float, 256> table{};
        for (int i = 0; i < 256; ++i)
            table[static_cast<std::size_t>(i)] = quantize_normalized_byte(static_cast<std::uint8_t>(i));
        return table;
    }();
    return lut.data();
}
} // namespace

bool VulkanLoss::initialize(VulkanContext &context, std::string &error) {
    if (context.ready()) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(context.physical_device(), &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            pipeline_.reset();
            cpu_ = true;
            error.clear();
            return true;
        }
    }
    return initialize_compute(context, error);
}

bool VulkanLoss::initialize_compute(VulkanContext &context, std::string &error) {
    cpu_ = false;
    return pipeline_.initialize(context, "loss.comp.spv", sizeof(Push), error);
}

bool VulkanLoss::compute(const std::vector<float> &rendered, const TrainingCamera &camera,
                         const TrainingLossConfig &loss, std::vector<float> &gradient,
                         std::string &error, float *value, bool round_output_half) {
    if (cpu_) {
        if (!compute_training_pixel_gradient(rendered, camera, loss, gradient, error, value))
            return false;
        if (round_output_half) round_to_half_inplace(gradient);
        return true;
    }
    gradient.clear();
    const int width = camera.width, height = camera.height;
    const auto &w = loss.weights;
    const auto pixels = std::uint64_t(width) * height;
    if (width <= 0 || height <= 0 || width > 16 * 65535 ||
        pixels > rendered.max_size() / 3 || rendered.size() != 3 * pixels ||
        camera.target_rgb8.size() != rendered.size()) {
        error = "invalid Vulkan loss dimensions or RGB buffer size";
        return false;
    }
    const auto valid = [](float x) { return std::isfinite(x) && x >= 0.f; };
    if (!valid(w.lambda_l1) || !valid(w.lambda_dssim) || !valid(w.lambda_l2) ||
        !valid(loss.pixel_gradient_scale) || !valid(w.c1) || !valid(w.c2) || w.c1 == 0.f || w.c2 == 0.f) {
        error = "invalid loss weights, SSIM constants or pixel gradient scale";
        return false;
    }
    const float inv = 1.f / float(rendered.size()), scale = loss.pixel_gradient_scale;
    Push pc{width, height, 0, 0, 0, 0, w.lambda_l1, w.lambda_dssim, w.lambda_l2, w.c1, w.c2,
            w.lambda_l1 * inv * scale, -w.lambda_dssim * inv * scale,
            2.f * w.lambda_l2 * inv * scale,
            static_cast<std::uint32_t>(value != nullptr) | (round_output_half ? 2u : 0u)};
    // Split at tile rows to fit Vulkan's minimum dispatch and storage limits.
    const int cols = (width + 15) / 16;
    // Dispatch all RGB planes together when even the halo fits a 128 MiB SSBO.
    constexpr int max_pixels = (128 * 1024 * 1024) / (2 * sizeof(float));
    const int channels = max_pixels / width >= 3 * (8 + 4) ? 3 : 1;
    const int batch_rows = 8 * std::min(65535 / cols, (max_pixels / channels / width - 4) / 8);
    gradient.resize(rendered.size());
    double total = 0;
    for (int first = 0; first < 3; first += channels) {
        for (int row = 0; row < height; row += pc.rows) {
            pc.first_row = row;
            pc.rows = std::min(batch_rows, height - row);
            // One row of neighboring centers, plus one row for their taps.
            pc.input_row = std::max(0, row - 2);
            const int end = row + pc.rows + std::min(2, height - row - pc.rows);
            pc.plane_size = (end - pc.input_row) * width;
            const auto start = std::size_t(pc.input_row) * width;
            input_.resize(2 * channels * pc.plane_size);
            const float *lut = byte_to_float_lut();
            for (int c = 0; c < channels; ++c) {
                auto *plane = input_.data() + 2 * c * pc.plane_size;
                const float *src_plane = rendered.data() + (first + c) * pixels + start;
                // Validate finiteness in the same pass as packing to avoid double-scanning rendered.
                for (int i = 0; i < pc.plane_size; ++i) {
                    if (!std::isfinite(src_plane[i])) {
                        gradient.clear();
                        error = "rendered image contains a non-finite value";
                        return false;
                    }
                    std::memcpy(plane + i, &src_plane[i], sizeof(float));
                    const float target = lut[camera.target_rgb8[3 * (start + i) + first + c]];
                    std::memcpy(plane + pc.plane_size + i, &target, sizeof(float));
                }
            }
            const int count = pc.rows * width, groups = cols * ((pc.rows + 7) / 8);
            output_.resize(channels * (count + (value ? groups : 0)));
            if (!dispatch_words(pipeline_, input_, output_, &pc, groups, error, channels)) {
                gradient.clear();
                return false;
            }
            for (int c = 0; c < channels; ++c)
                std::memcpy(gradient.data() + (first + c) * pixels + std::size_t(row) * width,
                            output_.data() + c * count, count * sizeof(float));
            if (value) for (int i = 0; i < channels * groups; ++i) {
                float sum;
                std::memcpy(&sum, output_.data() + channels * count + i, sizeof(float));
                total += sum;
            }
        }
    }
    if (value) *value = float(total / rendered.size());
    error.clear();
    return true;
}
} // namespace instantgs
