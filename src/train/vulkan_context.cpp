#include "vulkan_context.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <utility>
#include <vector>

namespace instantgs {

VulkanContext::~VulkanContext() { reset(); }

VulkanContext::VulkanContext(VulkanContext &&other) noexcept
    : instance_(other.instance_),
      physical_device_(other.physical_device_),
      device_(other.device_),
      compute_queue_(other.compute_queue_),
      compute_queue_family_(other.compute_queue_family_),
      validation_layers_(std::move(other.validation_layers_)) {
    other.instance_ = VK_NULL_HANDLE;
    other.physical_device_ = VK_NULL_HANDLE;
    other.device_ = VK_NULL_HANDLE;
    other.compute_queue_ = VK_NULL_HANDLE;
    other.compute_queue_family_ = 0;
    other.validation_layers_.clear();
}

VulkanContext &VulkanContext::operator=(VulkanContext &&other) noexcept {
    if (this != &other) {
        reset();
        instance_ = other.instance_;
        physical_device_ = other.physical_device_;
        device_ = other.device_;
        compute_queue_ = other.compute_queue_;
        compute_queue_family_ = other.compute_queue_family_;
        validation_layers_ = std::move(other.validation_layers_);
        other.instance_ = VK_NULL_HANDLE;
        other.physical_device_ = VK_NULL_HANDLE;
        other.device_ = VK_NULL_HANDLE;
        other.compute_queue_ = VK_NULL_HANDLE;
        other.compute_queue_family_ = 0;
        other.validation_layers_.clear();
    }
    return *this;
}

void VulkanContext::reset() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        vkDestroyDevice(device_, nullptr);
    }
    if (instance_ != VK_NULL_HANDLE) vkDestroyInstance(instance_, nullptr);
    instance_ = VK_NULL_HANDLE;
    physical_device_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
    compute_queue_ = VK_NULL_HANDLE;
    compute_queue_family_ = 0;
    validation_layers_.clear();
    allocated_bytes = local_bytes = 0;
    submit_ms = 0;
}

bool matches_backend(Backend backend, VkPhysicalDeviceType type, std::string name) {
    if (backend == Backend::Default) return true;
    if (backend == Backend::Cpu) return type == VK_PHYSICAL_DEVICE_TYPE_CPU;
    if (type != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU && type != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
        return false;
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::tolower(c); });
    return name.find("llvmpipe") == std::string::npos && name.find("lavapipe") == std::string::npos &&
           name.find("swiftshader") == std::string::npos;
}

bool VulkanContext::initialize(std::string &error, Backend backend) {
    reset();
    error.clear();

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "InstantGS";
    app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app.pEngineName = "InstantGS";
    app.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app.apiVersion = VK_API_VERSION_1_1;

    std::vector<const char *> instance_extensions;
    uint32_t extension_count = 0;
    if (vkEnumerateInstanceExtensionProperties(nullptr, &extension_count, nullptr) == VK_SUCCESS) {
        std::vector<VkExtensionProperties> extensions(extension_count);
        if (vkEnumerateInstanceExtensionProperties(nullptr, &extension_count, extensions.data()) == VK_SUCCESS) {
            for (const auto &extension : extensions) {
                if (std::strcmp(extension.extensionName, "VK_KHR_portability_enumeration") == 0) {
                    instance_extensions.push_back("VK_KHR_portability_enumeration");
                    break;
                }
            }
        }
    }

    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app;
    instance_info.enabledExtensionCount = static_cast<uint32_t>(instance_extensions.size());
    instance_info.ppEnabledExtensionNames = instance_extensions.data();
    if (!instance_extensions.empty()) instance_info.flags |= 0x00000001u;

    const VkResult instance_result =
        vkCreateInstance(&instance_info, nullptr, &instance_);
    if (instance_result != VK_SUCCESS) {
        error = "vkCreateInstance failed with code " + std::to_string(instance_result);
        return false;
    }

    uint32_t device_count = 0;
    VkResult result = vkEnumeratePhysicalDevices(instance_, &device_count, nullptr);
    if (result != VK_SUCCESS || device_count == 0) {
        error = "no Vulkan physical device is available";
        reset();
        return false;
    }
    std::vector<VkPhysicalDevice> devices(device_count);
    result = vkEnumeratePhysicalDevices(instance_, &device_count, devices.data());
    if (result != VK_SUCCESS || device_count == 0) {
        error = "failed to enumerate Vulkan physical devices";
        reset();
        return false;
    }

    if (backend == Backend::Vulkan) {
        std::stable_partition(devices.begin(), devices.end(), [backend](VkPhysicalDevice candidate) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(candidate, &props);
            return device_priority(backend, props.deviceType) > 0;
        });
    }
    for (VkPhysicalDevice candidate : devices) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(candidate, &properties);
        if (!matches_backend(backend, properties.deviceType, properties.deviceName)) continue;
        std::vector<const char *> device_extensions;
        uint32_t extension_count = 0;
        if (vkEnumerateDeviceExtensionProperties(candidate, nullptr, &extension_count, nullptr) == VK_SUCCESS) {
            std::vector<VkExtensionProperties> extensions(extension_count);
            if (vkEnumerateDeviceExtensionProperties(candidate, nullptr, &extension_count, extensions.data()) == VK_SUCCESS) {
                for (const auto &extension : extensions) {
                    if (std::strcmp(extension.extensionName, "VK_KHR_portability_subset") == 0) {
                        device_extensions.push_back("VK_KHR_portability_subset");
                        break;
                    }
                }
            }
        }

        uint32_t family_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &family_count, nullptr);
        std::vector<VkQueueFamilyProperties> families(family_count);
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &family_count, families.data());
        for (uint32_t family = 0; family < family_count; ++family) {
            const VkQueueFlags required = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
            if ((families[family].queueFlags & required) != required) continue;

            const float priority = 1.0f;
            VkDeviceQueueCreateInfo queue_info{};
            queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            queue_info.queueFamilyIndex = family;
            queue_info.queueCount = 1;
            queue_info.pQueuePriorities = &priority;

            VkDeviceCreateInfo device_info{};
            device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            device_info.queueCreateInfoCount = 1;
            device_info.pQueueCreateInfos = &queue_info;
            device_info.enabledExtensionCount = static_cast<uint32_t>(device_extensions.size());
            device_info.ppEnabledExtensionNames = device_extensions.data();

            result = vkCreateDevice(candidate, &device_info, nullptr, &device_);
            if (result != VK_SUCCESS) continue;
            physical_device_ = candidate;
            compute_queue_family_ = family;
            vkGetDeviceQueue(device_, family, 0, &compute_queue_);
            if (compute_queue_ != VK_NULL_HANDLE) return true;
            vkDestroyDevice(device_, nullptr);
            device_ = VK_NULL_HANDLE;
        }
    }

    if (backend == Backend::Cpu)
        error = "--backend cpu requires a software Vulkan CPU device (e.g. Lavapipe)";
    else if (backend == Backend::Vulkan)
        error = "--backend vulkan requires a hardware Vulkan GPU; llvmpipe/Lavapipe is not supported";
    else error = "no Vulkan device with a compute and transfer queue was found";
    reset();
    return false;
}

} // namespace instantgs
