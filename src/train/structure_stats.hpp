#pragma once

#include "vulkan_forward.hpp"
#include "schedule.hpp"

namespace instantgs {

bool validate_structure_shape(int w, int h, std::string &error);

// One frequency draw. RGB8 is interleaved, gradients are scaled CHW planes.
// Probe index = 9*x + 3*y + z; probe_count counts all in-frame samples.
void collect_structure_stats(TrainingModelState &state, const VulkanForwardRetainedState &view,
                             const camera &cam, const std::vector<std::uint8_t> &target_rgb8,
                             const std::vector<float> &pixel_gradient, const DensitySettings &settings,
                             const std::vector<GaussianParameterGradient> *view_gradient = nullptr,
                             std::uint64_t draw_seed = 0);

} // namespace instantgs
