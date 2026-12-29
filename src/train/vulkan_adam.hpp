#pragma once

#include "vulkan_forward.hpp"

namespace instantgs {

class VulkanAdam {
public:
    // Two 20-byte states per component, aligned to complete 32-splat exponent blocks.
    static constexpr std::uint32_t batch_size(std::uint32_t components) {
        return (128u * 1024 * 1024 / (40u * components * 32u)) * 32u;
    }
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
    bool software_ = false;
    float ema_weight_ = 0.0f;
};

} // namespace instantgs
