#pragma once
#include <vulkan/vulkan.h>
#include <cstdint>
#include <functional>
#include <vector>

namespace igs {

// Presenter::begin starts a new timer before acquire_record retires the previous use of its slot.
constexpr int kFrames = 6, kTimers = 2 * kFrames;

void vk_check(VkResult r, const char* what);

struct VkCore {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    uint32_t writer = VK_QUEUE_FAMILY_IGNORED, reader = VK_QUEUE_FAMILY_IGNORED;

    void create_instance(const std::vector<const char*>& instance_extensions);
    void create_device(int index, VkSurfaceKHR surface);
    uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags flags) const;
    [[noreturn]] void fail_missing(const char* name) const;
    void run_once(const std::function<void(VkCommandBuffer)>& record) const;
    void destroy();

private:
    void open_device(int index, VkSurfaceKHR surface);
    void close_device();
};

struct Shader {
    VkDevice device;
    VkShaderModule module = VK_NULL_HANDLE;

    Shader(VkDevice d, const char* name);
    ~Shader() { vkDestroyShaderModule(device, module, nullptr); }
};

struct LinearImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize offset = 0, pitch = 0;

    VkMemoryRequirements create_image(const VkCore& vk, int w, int h, const void* next,
                                      const std::vector<uint32_t>& families = {});
    void bind_memory(const VkCore& vk, VkDeviceSize size, uint32_t type_bits, const void* next);
    void destroy_image(const VkCore& vk);
};

VkSemaphore create_timeline(const VkCore& vk, const void* next = nullptr);

void shared_image_barrier(VkCommandBuffer cb, const VkCore& vk, VkImage image, bool acquire);

}  // namespace igs
