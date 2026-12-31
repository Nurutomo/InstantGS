#pragma once
#include "vulkan.h"

namespace igs {

// Before the first use of the package's device: what the window needs of it, and where the kernels are.
void request_device(int index);

struct SharedImage : LinearImage {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;

    void create(VkCore& vk, int w, int h);
    void destroy(VkCore& vk);
};

struct RenderQueue {
    VkSemaphore rendered = VK_NULL_HANDLE, copied = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> commands;

    void create(VkCore& vk);
    void destroy(VkCore& vk);
    void begin(uint64_t frame, uint64_t copy);
    void end(uint64_t frame);
    double elapsed_ms(uint64_t frame) const;
    uint64_t signal();
    void synchronize() const;

private:
    uint64_t copy_ = 0;
    VkQueryPool times_ = VK_NULL_HANDLE;
    VkCommandBuffer start_[kTimers] = {}, end_[kTimers] = {};
};

}  // namespace igs
