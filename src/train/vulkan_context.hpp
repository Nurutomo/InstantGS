#ifndef INSTANTGS_TRAIN_VULKAN_CONTEXT_HPP
#define INSTANTGS_TRAIN_VULKAN_CONTEXT_HPP

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>
#include <vector>

namespace instantgs {

class VulkanContext {
public:
    VulkanContext() = default;
    ~VulkanContext();
    VulkanContext(const VulkanContext &) = delete;
    VulkanContext &operator=(const VulkanContext &) = delete;
    VulkanContext(VulkanContext &&other) noexcept;
    VulkanContext &operator=(VulkanContext &&other) noexcept;

    // Create the first physical device with a compute-capable queue.
    bool initialize(std::string &error);
    void reset() noexcept;

    VkInstance instance() const noexcept { return instance_; }
    VkPhysicalDevice physical_device() const noexcept { return physical_device_; }
    VkDevice device() const noexcept { return device_; }
    VkQueue compute_queue() const noexcept { return compute_queue_; }
    std::uint32_t compute_queue_family() const noexcept { return compute_queue_family_; }
    bool ready() const noexcept { return device_ != VK_NULL_HANDLE; }

private:
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue compute_queue_ = VK_NULL_HANDLE;
    std::uint32_t compute_queue_family_ = 0;
    std::vector<std::string> validation_layers_;
};

} // namespace instantgs

#endif
