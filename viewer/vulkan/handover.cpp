#include "handover.h"
#include <GLFW/glfw3.h>
#include "common/platform.h"
#include "common/programs.h"

namespace igs {

using instantgs::currentGpu;
using instantgs::currentStream;

void request_device(int index) {
    instantgs::kernel_directory = executablePath().parent_path().parent_path() / "spv";
    auto& request = instantgs::device_request;
    request.device = index;
    request.graphics = true;
    uint32_t count = 0;
    const char** const names = glfwInit() ? glfwGetRequiredInstanceExtensions(&count) : nullptr;
    if (!names) return;   // no display: run_window reports it
    request.instance_extensions.assign(names, names + count);
    request.extensions = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
}

void VkCore::create_instance(const std::vector<const char*>&) {
    instance = currentGpu().instance;
}

void VkCore::open_device(int, VkSurfaceKHR surface) {
    phys = currentGpu().physical;
    device = currentGpu().device;
    queue_family = currentGpu().graphics_family;
    VkBool32 ok = VK_TRUE;
    if (surface != VK_NULL_HANDLE)
        vk_check(vkGetPhysicalDeviceSurfaceSupportKHR(phys, queue_family, surface, &ok),
                 "vkGetPhysicalDeviceSurfaceSupportKHR");
    if (!ok) throw std::runtime_error(currentGpu().name + ": cannot present to this window");
}

void VkCore::close_device() {}   // it lives until the process ends

void SharedImage::create(VkCore& vk, int w, int h) {
    const uint32_t kernels = currentGpu().queue_family;
    std::vector<uint32_t> families;
    if (kernels != vk.queue_family) families = {kernels, vk.queue_family};
    const VkMemoryRequirements req = create_image(vk, w, h, nullptr, families);
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = req.size;
    ci.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
        | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    vk_check(vkCreateBuffer(vk.device, &ci, nullptr, &buffer), "vkCreateBuffer");
    VkMemoryRequirements buffer_req;
    vkGetBufferMemoryRequirements(vk.device, buffer, &buffer_req);
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    bind_memory(vk, std::max(req.size, buffer_req.size), req.memoryTypeBits & buffer_req.memoryTypeBits, &flags);
    vk_check(vkBindBufferMemory(vk.device, buffer, memory, 0), "vkBindBufferMemory");
    VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    info.buffer = buffer;
    address = vkGetBufferDeviceAddress(vk.device, &info) + offset;
}

void SharedImage::destroy(VkCore& vk) {
    if (buffer) vkDestroyBuffer(vk.device, buffer, nullptr);
    destroy_image(vk);
    *this = SharedImage{};
}

void RenderQueue::create(VkCore& vk) {
    rendered = currentStream().timeline;
    copied = create_timeline(vk);
    VkQueryPoolCreateInfo ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    ci.queryCount = 2 * kTimers;
    vk_check(vkCreateQueryPool(vk.device, &ci, nullptr, &times_), "vkCreateQueryPool");
    for (uint32_t i = 0; i < 2 * kTimers; ++i) {
        VkCommandBuffer& cb = i % 2 ? end_[i / 2] : start_[i / 2];
        cb = instantgs::makeCommands(currentGpu(), currentGpu().pool);
        instantgs::beginCommands(cb);
        vkCmdResetQueryPool(cb, times_, i, 1);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, times_, i);
        vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
    }
}

void RenderQueue::destroy(VkCore& vk) {
    if (start_[0]) vkFreeCommandBuffers(vk.device, currentGpu().pool, kTimers, start_);
    if (end_[0]) vkFreeCommandBuffers(vk.device, currentGpu().pool, kTimers, end_);
    if (times_) vkDestroyQueryPool(vk.device, times_, nullptr);
    if (copied) vkDestroySemaphore(vk.device, copied, nullptr);
}

void RenderQueue::synchronize() const { currentStream().waitIdle(); }

void RenderQueue::begin(uint64_t frame, uint64_t copy) {
    copy_ = copy;
    commands.push_back(start_[frame % kTimers]);
}

void RenderQueue::end(uint64_t frame) { commands.push_back(end_[frame % kTimers]); }

uint64_t RenderQueue::signal() {
    auto& stream = currentStream();
    if (commands.empty()) return stream.submitted;
    const uint64_t value = stream.submitted + 1;
    VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    ti.waitSemaphoreValueCount = 1;
    ti.pWaitSemaphoreValues = &copy_;
    ti.signalSemaphoreValueCount = 1;
    ti.pSignalSemaphoreValues = &value;
    const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.pNext = &ti;
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &copied;
    si.pWaitDstStageMask = &stage;
    si.commandBufferCount = (uint32_t)commands.size();
    si.pCommandBuffers = commands.data();
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &rendered;
    vk_check(vkQueueSubmit(stream.queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
    commands.clear();
    return stream.submitted = value;
}

double RenderQueue::elapsed_ms(uint64_t frame) const {
    uint64_t times[2];
    vk_check(vkGetQueryPoolResults(currentGpu().device, times_, 2 * (frame % kTimers), 2, sizeof(times), times,
                                   sizeof(times[0]), VK_QUERY_RESULT_64_BIT), "vkGetQueryPoolResults");
    return 1e-6 * currentGpu().timestamp_period * (times[1] - times[0]);
}

}  // namespace igs
