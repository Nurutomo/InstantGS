#include "handover.h"
#include <cstring>
#include "shared_handle.h"

namespace igs {
namespace {

VkSemaphore shared_timeline(const VkCore& vk, cudaExternalSemaphore_t& ext) {
    VkExportSemaphoreCreateInfo export_info{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
    export_info.handleTypes = kSemaphoreHandle;
    const VkSemaphore semaphore = create_timeline(vk, &export_info);
    const cudaExternalSemaphoreHandleDesc d = export_semaphore(vk, semaphore);
    const cudaError_t e = cudaImportExternalSemaphore(&ext, &d);
    close_handle(d, e);
    requireCuda(e, "cudaImportExternalSemaphore");
    return semaphore;
}

VkPhysicalDevice gpu_of(VkInstance instance, const cudaDeviceProp& prop) {
    uint32_t n = 0;
    vk_check(vkEnumeratePhysicalDevices(instance, &n, nullptr), "vkEnumeratePhysicalDevices");
    std::vector<VkPhysicalDevice> devs(n);
    vk_check(vkEnumeratePhysicalDevices(instance, &n, devs.data()), "vkEnumeratePhysicalDevices");
    for (VkPhysicalDevice d : devs) {
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &id;
        vkGetPhysicalDeviceProperties2(d, &p2);
        if (std::memcmp(id.deviceUUID, prop.uuid.bytes, VK_UUID_SIZE) == 0) return d;
    }
    throw std::runtime_error(std::string(prop.name) + ": Vulkan does not find this GPU");
}

uint32_t graphics_family(VkPhysicalDevice phys, VkSurfaceKHR surface, const char* gpu_name) {
    uint32_t n = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, nullptr);
    std::vector<VkQueueFamilyProperties> families(n);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, families.data());
    for (uint32_t i = 0; i < n; ++i) {
        if (!(families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) continue;
        if (surface == VK_NULL_HANDLE) return i;
        VkBool32 ok = VK_FALSE;
        vk_check(vkGetPhysicalDeviceSurfaceSupportKHR(phys, i, surface, &ok), "vkGetPhysicalDeviceSurfaceSupportKHR");
        if (ok) return i;
    }
    throw std::runtime_error(std::string(gpu_name) + ": cannot present to this window");
}

}  // namespace

void VkCore::create_instance(const std::vector<const char*>& instance_extensions) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "instantgs-viewer";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
    ci.enabledExtensionCount = (uint32_t)instance_extensions.size();
    ci.ppEnabledExtensionNames = instance_extensions.data();
    vk_check(vkCreateInstance(&ci, nullptr, &instance), "vkCreateInstance");
}

void VkCore::open_device(int index, VkSurfaceKHR surface) {
    cudaDeviceProp prop{};
    requireCuda(cudaGetDeviceProperties(&prop, index), "cudaGetDeviceProperties");
    phys = gpu_of(instance, prop);
    queue_family = graphics_family(phys, surface, prop.name);

    std::vector<const char*> ext(std::begin(kExportExtensions), std::end(kExportExtensions));
    if (surface != VK_NULL_HANDLE) ext.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    VkPhysicalDeviceVulkan12Features want12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    want12.timelineSemaphore = VK_TRUE;
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q.queueFamilyIndex = queue_family;
    q.queueCount = 1;
    q.pQueuePriorities = &prio;
    VkDeviceCreateInfo ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    ci.pNext = &want12;
    ci.queueCreateInfoCount = 1;
    ci.pQueueCreateInfos = &q;
    ci.enabledExtensionCount = (uint32_t)ext.size();
    ci.ppEnabledExtensionNames = ext.data();
    vk_check(vkCreateDevice(phys, &ci, nullptr, &device), "vkCreateDevice");
    writer = VK_QUEUE_FAMILY_EXTERNAL;
    reader = queue_family;
}

void VkCore::close_device() {
    if (device) vkDestroyDevice(device, nullptr);
    if (instance) vkDestroyInstance(instance, nullptr);
}

void SharedImage::create(VkCore& vk, int w, int h) {
    VkExternalMemoryImageCreateInfo ext_info{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
    ext_info.handleTypes = kMemoryHandle;
    const VkMemoryRequirements req = create_image(vk, w, h, &ext_info);
    VkExportMemoryAllocateInfo export_info{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    export_info.handleTypes = kMemoryHandle;
    VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    dedicated.image = image;
    export_info.pNext = &dedicated;
    bind_memory(vk, req.size, req.memoryTypeBits, &export_info);

    cudaExternalMemoryHandleDesc md = export_memory(vk, memory);
    md.size = req.size;
    md.flags = cudaExternalMemoryDedicated;
    const cudaError_t e = cudaImportExternalMemory(&ext, &md);
    close_handle(md, e);
    requireCuda(e, "cudaImportExternalMemory");
    cudaExternalMemoryBufferDesc bd{};
    bd.size = req.size;
    requireCuda(cudaExternalMemoryGetMappedBuffer(&cuda_base, ext, &bd), "cudaExternalMemoryGetMappedBuffer");
    cuda_ptr = static_cast<char*>(cuda_base) + offset;
}

void SharedImage::destroy(VkCore& vk) {
    if (cuda_base) cudaFree(cuda_base);
    if (ext) cudaDestroyExternalMemory(ext);
    destroy_image(vk);
    *this = SharedImage{};
}

void RenderQueue::create(VkCore& vk) {
    requireCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    rendered = shared_timeline(vk, rendered_ext_);
    copied = shared_timeline(vk, copied_ext_);
    for (int i = 0; i < kTimers; ++i) {
        requireCuda(cudaEventCreate(&start_[i]), "cudaEventCreate");
        requireCuda(cudaEventCreate(&end_[i]), "cudaEventCreate");
    }
}

void RenderQueue::destroy(VkCore& vk) {
    if (stream) cudaStreamSynchronize(stream);
    for (int i = 0; i < kTimers; ++i) {
        if (start_[i]) cudaEventDestroy(start_[i]);
        if (end_[i]) cudaEventDestroy(end_[i]);
    }
    for (cudaExternalSemaphore_t ext : {rendered_ext_, copied_ext_})
        if (ext) cudaDestroyExternalSemaphore(ext);
    for (VkSemaphore semaphore : {rendered, copied})
        if (semaphore) vkDestroySemaphore(vk.device, semaphore, nullptr);
    if (stream) cudaStreamDestroy(stream);
}

void RenderQueue::synchronize() const {
    if (stream) requireCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
}

void RenderQueue::begin(uint64_t frame, uint64_t copy) {
    if (copy) {
        cudaExternalSemaphoreWaitParams p{};
        p.params.fence.value = copy;
        requireCuda(cudaWaitExternalSemaphoresAsync(&copied_ext_, &p, 1, stream), "cudaWaitExternalSemaphoresAsync");
    }
    requireCuda(cudaEventRecord(start_[frame % kTimers], stream), "cudaEventRecord");
}

void RenderQueue::end(uint64_t frame) {
    requireCuda(cudaEventRecord(end_[frame % kTimers], stream), "cudaEventRecord");
}

uint64_t RenderQueue::signal() {
    cudaExternalSemaphoreSignalParams p{};
    p.params.fence.value = ++count_;
    requireCuda(cudaSignalExternalSemaphoresAsync(&rendered_ext_, &p, 1, stream), "cudaSignalExternalSemaphoresAsync");
    return count_;
}

double RenderQueue::elapsed_ms(uint64_t frame) const {
    float ms = 0;
    requireCuda(cudaEventElapsedTime(&ms, start_[frame % kTimers], end_[frame % kTimers]), "cudaEventElapsedTime");
    return ms;
}

}  // namespace igs
