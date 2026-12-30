#pragma once

#include "trainer.hpp"
#include "vulkan_forward.hpp"

namespace instantgs {

class VulkanLoss {
public:
    bool initialize(VulkanContext &context, std::string &error);
    // Bypass software-device fallback for shader parity tests.
    bool initialize_compute(VulkanContext &context, std::string &error);
    bool compute(const std::vector<float> &rendered, const TrainingCamera &camera,
                 const TrainingLossConfig &loss, std::vector<float> &gradient,
                 std::string &error, float *value = nullptr,
                 bool round_output_half = false);
private:
    VulkanComputePipeline pipeline_;
    bool cpu_ = false;
    std::vector<std::uint32_t> input_, output_;
};

} // namespace instantgs
