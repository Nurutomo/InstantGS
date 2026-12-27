#include "vulkan_prune.hpp"

#include <algorithm>
#include <cstring>

namespace instantgs {
namespace {
struct Push {
    std::uint32_t count;
    float beta2, minimum;
};
static_assert(sizeof(Push) == 12 && sizeof(PruneInput) == 16);
} // namespace

bool VulkanPruneScorer::initialize(VulkanContext &context, std::string &error) {
    return pipeline_.initialize(context, "optimizer_prune.comp.spv", sizeof(Push), error);
}

bool VulkanPruneScorer::score(const std::vector<PruneInput> &inputs, float beta2, float minimum,
                              std::vector<float> &scores, std::string &error) {
    // 65535 groups of 128 records also fit the minimum 128 MiB storage buffer range.
    constexpr std::size_t chunk = 65535 * 128;
    std::vector<std::uint32_t> src, dst;
    scores.resize(inputs.size());
    for (std::size_t offset = 0; offset < inputs.size(); offset += chunk) {
        const auto count = std::min(chunk, inputs.size() - offset);
        const Push push{static_cast<std::uint32_t>(count), beta2, minimum};
        src.resize(count * 4);
        dst.resize(count);
        std::memcpy(src.data(), inputs.data() + offset, count * sizeof(PruneInput));
        if (!dispatch_words(pipeline_, src, dst, &push, (push.count + 127) / 128, error)) return false;
        std::memcpy(scores.data() + offset, dst.data(), count * sizeof(float));
    }
    return true;
}

} // namespace instantgs
