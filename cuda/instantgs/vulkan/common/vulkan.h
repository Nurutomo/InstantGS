#pragma once
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef VK_KHR_cooperative_matrix // Vulkan headers before 1.3.255
#define VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME "VK_KHR_cooperative_matrix"
struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR
{
	VkStructureType sType;
	void* pNext;
	VkBool32 cooperativeMatrix, cooperativeMatrixRobustBufferAccess;
};
struct VkCooperativeMatrixPropertiesKHR
{
	VkStructureType sType;
	void* pNext;
	uint32_t MSize, NSize, KSize;
	uint32_t AType, BType, CType, ResultType;
	VkBool32 saturatingAccumulation;
	uint32_t scope;
};
typedef VkResult (VKAPI_PTR* PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)(
	VkPhysicalDevice, uint32_t*, VkCooperativeMatrixPropertiesKHR*);
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR ((VkStructureType)1000506000)
#define VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR ((VkStructureType)1000506001)
#define VK_COMPONENT_TYPE_FLOAT16_KHR 0u
#define VK_COMPONENT_TYPE_FLOAT32_KHR 1u
#define VK_SCOPE_SUBGROUP_KHR 3u
#endif

#define VK_CHECK(call) instantgs::checkResult(call, #call)

namespace instantgs {

#ifdef _WIN32
constexpr const char* kMemoryExport = "VK_KHR_external_memory_win32";
constexpr auto kMemoryHandle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
#else
constexpr const char* kMemoryExport = "VK_KHR_external_memory_fd";
constexpr auto kMemoryHandle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
#endif

[[noreturn]] inline void fail(const std::string& message) { throw std::runtime_error(message); }

void checkResult(VkResult result, const char* call);

struct DeviceRequest
{
	int device = 0;
	bool graphics = false;
	std::vector<const char*> instance_extensions, extensions;
};
inline DeviceRequest device_request;

struct Gpu
{
	VkInstance instance;
	VkPhysicalDevice physical;
	VkDevice device;
	uint32_t queue_family;
	VkQueue queue;
	VkCommandPool pool;
	VkPipelineCache pipeline_cache;
	uint32_t copy_family;
	VkQueue copy_queue;
	uint32_t graphics_family;
	VkPhysicalDeviceMemoryProperties memory;
	uint32_t subgroup;
	bool many_subgroups;
	uint32_t multiprocessor_count;
	bool float_atomics;
	bool matrix;
	VkDeviceSize max_storage_range;
	float timestamp_period;
	bool compressible;
	bool robustness;
	std::string name;
};

inline VkInstance createInstance()
{
	VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
	app.apiVersion = VK_API_VERSION_1_3;
	VkInstanceCreateInfo info = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
	info.pApplicationInfo = &app;
	info.enabledExtensionCount = (uint32_t)device_request.instance_extensions.size();
	info.ppEnabledExtensionNames = device_request.instance_extensions.data();
	VkInstance instance;
	VK_CHECK(vkCreateInstance(&info, nullptr, &instance));
	return instance;
}

inline VkPhysicalDeviceProperties deviceProperties(VkPhysicalDevice device)
{
	VkPhysicalDeviceProperties p;
	vkGetPhysicalDeviceProperties(device, &p);
	return p;
}

inline bool isCpu(VkPhysicalDevice device)
{
	return deviceProperties(device).deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
}

inline int deviceRank(VkPhysicalDevice device)
{
	const VkPhysicalDeviceProperties p = deviceProperties(device);
	if (p.apiVersion < VK_API_VERSION_1_3)
		return 3;
	return p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 0
		: p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 1 : 2;
}

inline VkPhysicalDevice chooseDevice(VkInstance instance, int want_device)
{
	uint32_t count = 0;
	VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
	std::vector<VkPhysicalDevice> devices(count);
	VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, devices.data()));
	devices.erase(std::remove_if(devices.begin(), devices.end(), isCpu), devices.end());
	std::stable_sort(devices.begin(), devices.end(),
		[](VkPhysicalDevice a, VkPhysicalDevice b) { return deviceRank(a) < deviceRank(b); });
	if (devices.empty())
		fail("No Vulkan GPUs are available");
	if ((size_t)want_device >= devices.size())
		fail("device " + std::to_string(want_device) + ": invalid device ordinal");
	return devices[want_device];
}

inline std::set<std::string> deviceExtensions(const Gpu& g)
{
	uint32_t count = 0;
	VK_CHECK(vkEnumerateDeviceExtensionProperties(g.physical, nullptr, &count, nullptr));
	std::vector<VkExtensionProperties> properties(count);
	VK_CHECK(vkEnumerateDeviceExtensionProperties(g.physical, nullptr, &count, properties.data()));
	std::set<std::string> names;
	for (const VkExtensionProperties& p : properties)
		names.insert(p.extensionName);
	return names;
}

inline void require(bool has, const char* name, std::string& missing)
{
	if (!has)
		missing += (missing.empty() ? "" : ", ") + std::string(name);
}

inline void readProperties(Gpu& g, const std::set<std::string>& extensions, std::string& missing)
{
	VkPhysicalDeviceVulkan13Properties p13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
	VkPhysicalDeviceVulkan12Properties p12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
	p12.pNext = &p13;
	VkPhysicalDeviceVulkan11Properties p11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
	p11.pNext = &p12;
	// A driver leaves the counts of a structure that it does not know at 0.
	VkPhysicalDeviceShaderSMBuiltinsPropertiesNV sm =
		{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV};
	sm.pNext = &p11;
	VkPhysicalDeviceShaderCorePropertiesAMD core = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD};
	core.pNext = &sm;
	VkPhysicalDeviceProperties2 props = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
	props.pNext = &core;
	vkGetPhysicalDeviceProperties2(g.physical, &props);
	vkGetPhysicalDeviceMemoryProperties(g.physical, &g.memory);
	const VkPhysicalDeviceLimits& limits = props.properties.limits;
	g.name = props.properties.deviceName;
	if (props.properties.apiVersion < VK_API_VERSION_1_3)
		fail(g.name + ": missing Vulkan 1.3");
	const auto has_subgroup = [&](uint32_t size) { return p13.minSubgroupSize <= size && size <= p13.maxSubgroupSize; };
	g.subgroup = has_subgroup(32) ? 32 : 64;
	g.many_subgroups = p13.minSubgroupSize != p13.maxSubgroupSize;
	const uint32_t compute_units =
		core.shaderEngineCount * core.shaderArraysPerEngineCount * core.computeUnitsPerShaderArray;
	g.multiprocessor_count = sm.shaderSMCount ? sm.shaderSMCount : compute_units ? compute_units : 32u;
	g.max_storage_range = std::min<VkDeviceSize>(limits.maxStorageBufferRange, p11.maxMemoryAllocationSize);
	g.timestamp_period = limits.timestampPeriod;
	g.compressible = extensions.count(kMemoryExport);
	require(has_subgroup(g.subgroup), "subgroups of 32 or 64", missing);
	const VkSubgroupFeatureFlags operations = p11.subgroupSupportedOperations;
	require(operations & VK_SUBGROUP_FEATURE_VOTE_BIT, "VK_SUBGROUP_FEATURE_VOTE_BIT", missing);
	require(operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT, "VK_SUBGROUP_FEATURE_ARITHMETIC_BIT", missing);
	require(operations & VK_SUBGROUP_FEATURE_BALLOT_BIT, "VK_SUBGROUP_FEATURE_BALLOT_BIT", missing);
	require(operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT, "VK_SUBGROUP_FEATURE_SHUFFLE_BIT", missing);
	require(operations & VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT, "VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT", missing);
	require(p12.shaderRoundingModeRTEFloat16, "shaderRoundingModeRTEFloat16", missing);
	require(p12.shaderDenormPreserveFloat16, "shaderDenormPreserveFloat16", missing);
	require(p12.shaderSignedZeroInfNanPreserveFloat16, "shaderSignedZeroInfNanPreserveFloat16", missing);
	require(p12.shaderSignedZeroInfNanPreserveFloat32, "shaderSignedZeroInfNanPreserveFloat32", missing);
}

struct DeviceFeatures
{
	VkPhysicalDeviceFeatures2 core = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
	VkPhysicalDeviceVulkan11Features v11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
	VkPhysicalDeviceVulkan12Features v12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
	VkPhysicalDeviceVulkan13Features v13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
	VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomics =
		{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
	VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix =
		{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
	VkPhysicalDevicePipelineRobustnessFeaturesEXT robustness =
		{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT};

	DeviceFeatures(bool has_atomics, bool has_matrix, bool has_robustness)
	{
		void** end = &core.pNext;
		const auto append = [&](auto& block) {
			*end = &block;
			end = &block.pNext;
		};
		append(v11);
		append(v12);
		append(v13);
		if (has_atomics)
			append(atomics);
		if (has_matrix)
			append(matrix);
		if (has_robustness)
			append(robustness);
	}
	DeviceFeatures(const DeviceFeatures&) = delete;
};

inline bool hasHalfProducts(const Gpu& g)
{
	const auto query = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
		vkGetInstanceProcAddr(g.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
	uint32_t count = 0;
	if (!query || query(g.physical, &count, nullptr) != VK_SUCCESS)
		return false;
	VkCooperativeMatrixPropertiesKHR empty = {};
	empty.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
	std::vector<VkCooperativeMatrixPropertiesKHR> products(count, empty);
	if (query(g.physical, &count, products.data()) != VK_SUCCESS)
		return false;
	const auto has = [&](uint32_t k) {
		return std::any_of(products.begin(), products.end(), [&](const VkCooperativeMatrixPropertiesKHR& p) {
			return p.MSize == 16 && p.NSize == 8 && p.KSize == k && p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR
				&& p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR && p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR
				&& p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR && p.scope == VK_SCOPE_SUBGROUP_KHR;
		});
	};
	return has(16) && has(8);
}

inline void readFeatures(Gpu& g, const DeviceFeatures& has, std::string& missing)
{
	require(has.v12.shaderFloat16, "shaderFloat16", missing);
	require(has.v12.shaderInt8, "shaderInt8", missing);
	require(has.core.features.shaderInt16, "shaderInt16", missing);
	require(has.v12.storageBuffer8BitAccess, "storageBuffer8BitAccess", missing);
	require(has.v11.storageBuffer16BitAccess, "storageBuffer16BitAccess", missing);
	require(has.v11.uniformAndStorageBuffer16BitAccess, "uniformAndStorageBuffer16BitAccess", missing);
	g.float_atomics = has.atomics.shaderBufferFloat32AtomicAdd;
	g.matrix = g.subgroup == 32 && has.matrix.cooperativeMatrix && has.v12.vulkanMemoryModel && hasHalfProducts(g);
	g.robustness = has.robustness.pipelineRobustness;
}

inline void chooseQueues(Gpu& g, std::string& missing)
{
	uint32_t count = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(g.physical, &count, nullptr);
	std::vector<VkQueueFamilyProperties> families(count);
	vkGetPhysicalDeviceQueueFamilyProperties(g.physical, &count, families.data());
	const auto find = [&](VkQueueFlags with, VkQueueFlags without, uint32_t otherwise) {
		for (uint32_t i = 0; i < count; ++i)
		{
			const VkQueueFlags flags = families[i].queueFlags;
			if ((flags & with) && !(flags & without) && (families[i].timestampValidBits || !device_request.graphics))
				return i;
		}
		return otherwise;
	};
	// Without graphics one submission follows another faster.
	g.queue_family = find(VK_QUEUE_COMPUTE_BIT, VK_QUEUE_GRAPHICS_BIT, find(VK_QUEUE_COMPUTE_BIT, 0, UINT32_MAX));
	require(g.queue_family != UINT32_MAX, "compute queue", missing);
	g.copy_family = find(VK_QUEUE_TRANSFER_BIT, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, g.queue_family);
	g.graphics_family = device_request.graphics ? find(VK_QUEUE_GRAPHICS_BIT, 0, g.queue_family) : g.queue_family;
}

inline void createDevice(Gpu& g, const DeviceFeatures& has)
{
	DeviceFeatures use(g.float_atomics, g.matrix, g.robustness);
	use.core.features.shaderInt16 = VK_TRUE;
	use.v11.storageBuffer16BitAccess = VK_TRUE;
	use.v11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
	use.v12.shaderFloat16 = VK_TRUE;
	use.v12.shaderInt8 = VK_TRUE;
	use.v12.storageBuffer8BitAccess = VK_TRUE;
	use.v12.bufferDeviceAddress = VK_TRUE;
	use.v12.timelineSemaphore = VK_TRUE;
	use.v12.shaderSubgroupExtendedTypes = has.v12.shaderSubgroupExtendedTypes;
	use.v12.vulkanMemoryModel = g.matrix;
	use.v12.vulkanMemoryModelDeviceScope = g.matrix && has.v12.vulkanMemoryModelDeviceScope;
	use.v13.subgroupSizeControl = VK_TRUE;
	use.v13.computeFullSubgroups = VK_TRUE;
	use.atomics.shaderBufferFloat32AtomicAdd = VK_TRUE;
	use.matrix.cooperativeMatrix = VK_TRUE;
	use.robustness.pipelineRobustness = VK_TRUE;

	std::vector<const char*> extensions = device_request.extensions;
	if (g.float_atomics)
		extensions.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
	if (g.matrix)
		extensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
	if (g.compressible)
		extensions.push_back(kMemoryExport);
	if (g.robustness)
		extensions.push_back(VK_EXT_PIPELINE_ROBUSTNESS_EXTENSION_NAME);

	const float priority = 1.0f;
	std::vector<VkDeviceQueueCreateInfo> queues;
	for (const uint32_t family : std::set<uint32_t>{g.queue_family, g.copy_family, g.graphics_family})
	{
		VkDeviceQueueCreateInfo queue = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
		queue.queueFamilyIndex = family;
		queue.queueCount = 1;
		queue.pQueuePriorities = &priority;
		queues.push_back(queue);
	}
	VkDeviceCreateInfo info = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
	info.pNext = &use.core;
	info.queueCreateInfoCount = (uint32_t)queues.size();
	info.pQueueCreateInfos = queues.data();
	info.enabledExtensionCount = (uint32_t)extensions.size();
	info.ppEnabledExtensionNames = extensions.data();
	VK_CHECK(vkCreateDevice(g.physical, &info, nullptr, &g.device));
	vkGetDeviceQueue(g.device, g.queue_family, 0, &g.queue);
	vkGetDeviceQueue(g.device, g.copy_family, 0, &g.copy_queue);
}

inline VkCommandPool makePool(const Gpu& g, uint32_t family)
{
	VkCommandPoolCreateInfo info = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
	info.queueFamilyIndex = family;
	info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	VkCommandPool pool;
	VK_CHECK(vkCreateCommandPool(g.device, &info, nullptr, &pool));
	return pool;
}

inline Gpu createGpu(int want_device)
{
	Gpu g = {};
	g.instance = createInstance();
	g.physical = chooseDevice(g.instance, want_device);
	const auto extensions = deviceExtensions(g);
	std::string missing;
	readProperties(g, extensions, missing);
	DeviceFeatures has(extensions.count(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME),
		extensions.count(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME),
		extensions.count(VK_EXT_PIPELINE_ROBUSTNESS_EXTENSION_NAME));
	vkGetPhysicalDeviceFeatures2(g.physical, &has.core);
	readFeatures(g, has, missing);
	chooseQueues(g, missing);
	if (!missing.empty())
		fail(g.name + ": missing " + missing);
	createDevice(g, has);
	g.pool = makePool(g, g.queue_family);
	const VkPipelineCacheCreateInfo cache = {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
	VK_CHECK(vkCreatePipelineCache(g.device, &cache, nullptr, &g.pipeline_cache));
	return g;
}

}
