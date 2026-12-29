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
    // Number of batches updated without uploading parameters or moments in the last call.
    std::size_t reused_batches() const { return reused_batches_; }
private:
    struct Batch {
        std::vector<std::uint32_t> mirror;
        bool second = false;
        bool resident = false;
    };
    VulkanComputePipeline pipeline_;
    std::vector<Batch> batches_;
    std::size_t reused_batches_ = 0;
    float ema_weight_ = 0.0f;
};

} // namespace instantgs
