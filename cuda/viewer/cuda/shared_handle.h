#pragma once
#include <cuda_runtime_api.h>
#include "common/platform.h"
#include "vulkan.h"
#ifdef _WIN32
#include <vulkan/vulkan_win32.h>
#else
#include <unistd.h>
#endif

namespace igs {

#ifdef _WIN32
constexpr const char* kExportExtensions[] = {VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME,
                                             VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME};
constexpr auto kMemoryHandle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
constexpr auto kSemaphoreHandle = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;

inline cudaExternalSemaphoreHandleDesc export_semaphore(const VkCore& vk, VkSemaphore semaphore) {
    VkSemaphoreGetWin32HandleInfoKHR info{VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR};
    info.semaphore = semaphore;
    info.handleType = kSemaphoreHandle;
    cudaExternalSemaphoreHandleDesc d{};
    d.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32;
    const auto get_handle =
        (PFN_vkGetSemaphoreWin32HandleKHR)vkGetDeviceProcAddr(vk.device, "vkGetSemaphoreWin32HandleKHR");
    vk_check(get_handle(vk.device, &info, &d.handle.win32.handle), "vkGetSemaphoreWin32HandleKHR");
    return d;
}

inline cudaExternalMemoryHandleDesc export_memory(const VkCore& vk, VkDeviceMemory memory) {
    VkMemoryGetWin32HandleInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR};
    info.memory = memory;
    info.handleType = kMemoryHandle;
    cudaExternalMemoryHandleDesc d{};
    d.type = cudaExternalMemoryHandleTypeOpaqueWin32;
    const auto get_handle = (PFN_vkGetMemoryWin32HandleKHR)vkGetDeviceProcAddr(vk.device, "vkGetMemoryWin32HandleKHR");
    vk_check(get_handle(vk.device, &info, &d.handle.win32.handle), "vkGetMemoryWin32HandleKHR");
    return d;
}

template <class Desc>
void close_handle(const Desc& d, cudaError_t) { CloseHandle(d.handle.win32.handle); }
#else
constexpr const char* kExportExtensions[] = {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
                                             VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME};
constexpr auto kMemoryHandle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
constexpr auto kSemaphoreHandle = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;

inline cudaExternalSemaphoreHandleDesc export_semaphore(const VkCore& vk, VkSemaphore semaphore) {
    VkSemaphoreGetFdInfoKHR info{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
    info.semaphore = semaphore;
    info.handleType = kSemaphoreHandle;
    cudaExternalSemaphoreHandleDesc d{};
    d.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd;
    const auto get_fd = (PFN_vkGetSemaphoreFdKHR)vkGetDeviceProcAddr(vk.device, "vkGetSemaphoreFdKHR");
    vk_check(get_fd(vk.device, &info, &d.handle.fd), "vkGetSemaphoreFdKHR");
    return d;
}

inline cudaExternalMemoryHandleDesc export_memory(const VkCore& vk, VkDeviceMemory memory) {
    VkMemoryGetFdInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    info.memory = memory;
    info.handleType = kMemoryHandle;
    cudaExternalMemoryHandleDesc d{};
    d.type = cudaExternalMemoryHandleTypeOpaqueFd;
    const auto get_fd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(vk.device, "vkGetMemoryFdKHR");
    vk_check(get_fd(vk.device, &info, &d.handle.fd), "vkGetMemoryFdKHR");
    return d;
}

// CUDA owns the fd only on success.
template <class Desc>
void close_handle(const Desc& d, cudaError_t imported) {
    if (imported != cudaSuccess) close(d.handle.fd);
}
#endif

}  // namespace igs
