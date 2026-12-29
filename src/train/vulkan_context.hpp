#ifndef INSTANTGS_TRAIN_VULKAN_CONTEXT_HPP
#define INSTANTGS_TRAIN_VULKAN_CONTEXT_HPP

#include "backend.hpp"
#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>
#include <vector>

namespace instantgs {

inline int device_priority(Backend backend, VkPhysicalDeviceType type) {
    return backend == Backend::Vulkan && type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 1 : 0;
}

bool matches_backend(Backend backend, VkPhysicalDeviceType type, std::string name);

class VulkanContext {
public:
    VulkanContext() = default;
    ~VulkanContext();
    VulkanContext(const VulkanContext &) = delete;
    VulkanContext &operator=(const VulkanContext &) = delete;
    VulkanContext(VulkanContext &&other) noexcept;
    VulkanContext &operator=(VulkanContext &&other) noexcept;

    bool initialize(std::string &error, Backend backend = Backend::Default);
    void reset() noexcept;

    // Synchronous queue submission and completion time, not GPU timestamps.
    double submit_ms = 0;
    VkDeviceSize allocated_bytes = 0, local_bytes = 0;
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
