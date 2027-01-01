#include "vulkan.h"
#include <vulkan/vulkan.hpp>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include "common/platform.h"

namespace igs {

void vk_check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string(what) + ": " + vk::to_string(static_cast<vk::Result>(r)));
}

void VkCore::create_device(int index, VkSurfaceKHR surface) {
    open_device(index, surface);
    vkGetDeviceQueue(device, queue_family, 0, &queue);
    VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pc.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pc.queueFamilyIndex = queue_family;
    vk_check(vkCreateCommandPool(device, &pc, nullptr, &pool), "vkCreateCommandPool");
}

uint32_t VkCore::memory_type(uint32_t bits, VkMemoryPropertyFlags flags) const {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & flags) == flags) return i;
    fail_missing(("memory type " + vk::to_string(vk::MemoryPropertyFlags(flags))).c_str());
}

void VkCore::fail_missing(const char* name) const {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(phys, &p);
    throw std::runtime_error(std::string(p.deviceName) + ": missing " + name);
}

void VkCore::run_once(const std::function<void(VkCommandBuffer)>& record) const {
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.commandBufferCount = 1;
    VkCommandBuffer cb;
    vk_check(vkAllocateCommandBuffers(device, &cai, &cb), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer");
    record(cb);
    vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    vk_check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
    vk_check(vkQueueWaitIdle(queue), "vkQueueWaitIdle");
    vkFreeCommandBuffers(device, pool, 1, &cb);
}

void VkCore::destroy() {
    if (pool) vkDestroyCommandPool(device, pool, nullptr);
    close_device();
}

Shader::Shader(VkDevice d, const char* name) : device(d) {
    const auto path = executablePath().parent_path() / "shaders" / name;
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error(std::string(std::strerror(errno)) + ": '" + path.string() + "'");
    std::vector<uint32_t> code(size_t(file.tellg()) / 4);
    file.seekg(0).read(reinterpret_cast<char*>(code.data()), code.size() * 4);
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = code.size() * 4;
    ci.pCode = code.data();
    vk_check(vkCreateShaderModule(device, &ci, nullptr, &module), "vkCreateShaderModule");
}

VkMemoryRequirements LinearImage::create_image(const VkCore& vk, int w, int h, const void* next,
                                               const std::vector<uint32_t>& families) {
    const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(vk.phys, format, &fp);
    if (!(fp.linearTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT)) vk.fail_missing("VK_FORMAT_FEATURE_BLIT_SRC_BIT");
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.pNext = next;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = format;
    ci.extent = {(uint32_t)w, (uint32_t)h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_LINEAR;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ci.sharingMode = families.empty() ? VK_SHARING_MODE_EXCLUSIVE : VK_SHARING_MODE_CONCURRENT;
    ci.queueFamilyIndexCount = (uint32_t)families.size();
    ci.pQueueFamilyIndices = families.data();
    vk_check(vkCreateImage(vk.device, &ci, nullptr, &image), "vkCreateImage");
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(vk.device, image, &req);
    VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
    VkSubresourceLayout layout;
    vkGetImageSubresourceLayout(vk.device, image, &sub, &layout);
    offset = layout.offset;
    pitch = layout.rowPitch;
    return req;
}

void LinearImage::bind_memory(const VkCore& vk, VkDeviceSize size, uint32_t type_bits, const void* next) {
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = next;
    ai.allocationSize = size;
    ai.memoryTypeIndex = vk.memory_type(type_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    vk_check(vkAllocateMemory(vk.device, &ai, nullptr, &memory), "vkAllocateMemory");
    vk_check(vkBindImageMemory(vk.device, image, memory, 0), "vkBindImageMemory");

    // UNDEFINED -> GENERAL once; afterwards the layout stays GENERAL.
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = vk.reader;
    b.dstQueueFamilyIndex = vk.writer;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vk.run_once([&](VkCommandBuffer cb) {
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &b);
    });
}

void LinearImage::destroy_image(const VkCore& vk) {
    if (image) vkDestroyImage(vk.device, image, nullptr);
    if (memory) vkFreeMemory(vk.device, memory, nullptr);
}

VkSemaphore create_timeline(const VkCore& vk, const void* next) {
    VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    type.pNext = next;
    VkSemaphoreCreateInfo ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    ci.pNext = &type;
    VkSemaphore semaphore;
    vk_check(vkCreateSemaphore(vk.device, &ci, nullptr, &semaphore), "vkCreateSemaphore");
    return semaphore;
}

void shared_image_barrier(VkCommandBuffer cb, const VkCore& vk, VkImage image, bool acquire) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = acquire ? vk.writer : vk.reader;
    b.dstQueueFamilyIndex = acquire ? vk.reader : vk.writer;
    b.srcAccessMask = acquire ? 0 : VK_ACCESS_TRANSFER_READ_BIT;
    b.dstAccessMask = acquire ? VK_ACCESS_TRANSFER_READ_BIT : 0;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         acquire ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &b);
}

}  // namespace igs
