#pragma once

#include "densification.hpp"
#include "vulkan_forward.hpp"

namespace instantgs {

class VulkanPruneScorer final : public PruneScorer {
public:
    bool initialize(VulkanContext &context, std::string &error);
    bool score(const std::vector<PruneInput> &inputs, float beta2, float minimum,
               std::vector<float> &scores, std::string &error) override;
private:
    VulkanComputePipeline pipeline_;
};

} // namespace instantgs
