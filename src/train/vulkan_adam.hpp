#pragma once

#include "vulkan_forward.hpp"

namespace instantgs {

class VulkanAdam {
public:
    bool initialize(VulkanContext &context, std::string &error);
    bool update(TrainingModelState &state, const std::vector<GaussianParameterGradient> &gradient,
                std::uint64_t iteration, std::uint64_t total_iterations, int sh_degree,
                const AdamConfig &config, std::string &error);
    void set_ema_weight(float weight) { ema_weight_ = weight; }
private:
    VulkanComputePipeline pipeline_;
    float ema_weight_ = 0.0f;
};

} // namespace instantgs
