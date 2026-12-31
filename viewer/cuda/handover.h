#pragma once
// CUDA writes exportable linear RGBA8 images. Two timeline semaphores order renders and Vulkan blits.
#include <cuda_runtime_api.h>
#include "common/cuda.h"
#include "vulkan.h"

namespace igs {

struct SharedImage : LinearImage {
    cudaExternalMemory_t ext = nullptr;
    void* cuda_base = nullptr;
    void* cuda_ptr = nullptr;   // the first pixel

    void create(VkCore& vk, int w, int h);
    void destroy(VkCore& vk);
};

struct RenderQueue {
    cudaStream_t stream = nullptr;
    VkSemaphore rendered = VK_NULL_HANDLE, copied = VK_NULL_HANDLE;

    void create(VkCore& vk);
    void destroy(VkCore& vk);
    void begin(uint64_t frame, uint64_t copy);
    void end(uint64_t frame);
    double elapsed_ms(uint64_t frame) const;
    uint64_t signal();
    void synchronize() const;

private:
    cudaExternalSemaphore_t rendered_ext_ = nullptr, copied_ext_ = nullptr;
    cudaEvent_t start_[kTimers] = {}, end_[kTimers] = {};
    uint64_t count_ = 0;
};

}  // namespace igs
