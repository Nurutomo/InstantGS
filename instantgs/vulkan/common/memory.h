#pragma once
#include <map>
#include <memory>
#include "common/vulkan.h"

namespace instantgs {

struct Buffer
{
	VkBuffer buffer = VK_NULL_HANDLE;
	VkDeviceMemory memory = VK_NULL_HANDLE;
	VkDeviceSize size = 0;
	void* mapped = nullptr;
	VkDeviceAddress address = 0;
	VkDeviceSize allocated = 0;
	VkDeviceSize offset = 0;
	bool compressible = false;
};

struct MemoryUse
{
	VkDeviceSize now = 0, peak = 0;
	void add(VkDeviceSize bytes) { peak = std::max(peak, now += bytes); }
};
inline MemoryUse device_memory;

inline uint32_t memoryType(const Gpu& g, uint32_t bits, VkMemoryPropertyFlags want)
{
	// A device need not have coherent memory that is also cached or its own.
	const VkMemoryPropertyFlags least = want == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT ? want
		: want & ~(VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	for (const VkMemoryPropertyFlags flags : {want, least})
		for (uint32_t i = 0; i < g.memory.memoryTypeCount; ++i)
			if ((bits >> i & 1u) && (g.memory.memoryTypes[i].propertyFlags & flags) == flags)
				return i;
	fail(g.name + ": missing VkMemoryPropertyFlags " + std::to_string(least));
}

// A driver without VK_EXT_memory_budget leaves the budget at 0.
inline VkDeviceSize freeMemory(const Gpu& g)
{
	VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
	VkPhysicalDeviceMemoryProperties2 memory = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
	memory.pNext = &budget;
	vkGetPhysicalDeviceMemoryProperties2(g.physical, &memory);
	const uint32_t heap = g.memory.memoryTypes[memoryType(g, ~0u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)].heapIndex;
	const VkDeviceSize room = budget.heapBudget[heap] ? budget.heapBudget[heap] : g.memory.memoryHeaps[heap].size;
	return std::max(room, device_memory.now) - device_memory.now;
}

inline Buffer createBuffer(const Gpu& g, VkDeviceSize bytes, VkMemoryRequirements& req, bool compressible)
{
	if (bytes > g.max_storage_range)
		fail("buffer bytes must be at most " + std::to_string(g.max_storage_range) + ", got " + std::to_string(bytes));
	VkBufferCreateInfo info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
	info.size = bytes;
	info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
		| VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
		| VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
	const uint32_t families[] = {g.queue_family, g.copy_family};
	if (families[0] != families[1])
	{
		info.sharingMode = VK_SHARING_MODE_CONCURRENT;
		info.queueFamilyIndexCount = 2;
		info.pQueueFamilyIndices = families;
	}
	VkExternalMemoryBufferCreateInfo external = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
	external.handleTypes = kMemoryHandle;
	if (compressible)
		info.pNext = &external;
	Buffer b;
	b.size = bytes;
	b.compressible = compressible;
	VK_CHECK(vkCreateBuffer(g.device, &info, nullptr, &b.buffer));
	vkGetBufferMemoryRequirements(g.device, b.buffer, &req);
	return b;
}

// A driver may compress exportable memory in hardware.
inline VkResult tryAllocate(const Gpu& g, const VkMemoryRequirements& req, VkMemoryPropertyFlags properties,
	bool compressible, VkDeviceMemory& memory)
{
	VkMemoryAllocateFlagsInfo flags = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
	flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
	VkExportMemoryAllocateInfo exported = {VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
	exported.handleTypes = kMemoryHandle;
	if (compressible)
		flags.pNext = &exported;
	VkMemoryAllocateInfo info = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
	info.pNext = &flags;
	info.allocationSize = req.size;
	info.memoryTypeIndex = memoryType(g, req.memoryTypeBits, properties);
	return vkAllocateMemory(g.device, &info, nullptr, &memory);
}

// Destroys `buffer` when it fails.
inline VkDeviceMemory allocateMemory(const Gpu& g, VkBuffer buffer, const VkMemoryRequirements& req,
	VkMemoryPropertyFlags properties, bool compressible)
{
	VkDeviceMemory memory;
	VkResult result = tryAllocate(g, req, properties, compressible, memory);
	// The CPU may reach only a small part of the card's memory, which other programs fill too.
	if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY && (properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
		result = tryAllocate(g, req, properties & ~VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, compressible, memory);
	if (result != VK_SUCCESS)
		vkDestroyBuffer(g.device, buffer, nullptr);
	if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY || result == VK_ERROR_OUT_OF_HOST_MEMORY)
		fail("Vulkan out of memory. Tried to allocate " + std::to_string(req.size >> 20) + " MiB");
	checkResult(result, "vkAllocateMemory");
	return memory;
}

inline void bindMemory(const Gpu& g, Buffer& b, VkDeviceMemory memory, VkDeviceSize offset)
{
	b.memory = memory;
	b.offset = offset;
	VK_CHECK(vkBindBufferMemory(g.device, b.buffer, memory, offset));
	VkBufferDeviceAddressInfo address = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
	address.buffer = b.buffer;
	b.address = vkGetBufferDeviceAddress(g.device, &address);
}

inline Buffer makeBuffer(const Gpu& g, VkDeviceSize bytes, VkMemoryPropertyFlags properties = 0)
{
	properties |= VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	VkMemoryRequirements req;
	Buffer b = createBuffer(g, std::max<VkDeviceSize>(bytes, 16), req, false);
	bindMemory(g, b, allocateMemory(g, b.buffer, req, properties, false), 0);
	VK_CHECK(vkMapMemory(g.device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped));
	return b;
}

// A second buffer in the memory of `host`, from byte `at` on. It ends with vkDestroyBuffer.
inline Buffer bufferIn(const Gpu& g, const Buffer& host, VkDeviceSize at, VkDeviceSize bytes)
{
	VkMemoryRequirements req;
	Buffer b = createBuffer(g, bytes, req, host.compressible);
	bindMemory(g, b, host.memory, host.offset + at);
	return b;
}

inline void freeBuffer(const Gpu& g, Buffer& b)
{
	vkDestroyBuffer(g.device, b.buffer, nullptr);
	vkFreeMemory(g.device, b.memory, nullptr);
	b = {};
}

class MemoryHeap
{
public:
	VkDeviceSize rounded(VkDeviceSize bytes) const { return (bytes + alignment - 1) / alignment * alignment; }
	Buffer make(const Gpu& g, VkDeviceSize bytes, bool compressible = false)
	{
		VkMemoryRequirements req;
		Buffer b = createBuffer(g, std::max<VkDeviceSize>(bytes, 16), req, compressible && g.compressible);
		alignment = std::max(alignment, req.alignment);
		b.allocated = rounded(req.size);
		auto [block, range] = findRange(b.allocated, b.compressible);
		if (!block)
		{
			req.size = std::max<VkDeviceSize>(b.allocated, 256ull << 20);
			// Else the empty blocks of buffers that grew would pile up.
			trim(g, req.size);
			VkDeviceMemory memory;
			if (tryAllocate(g, req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b.compressible, memory) != VK_SUCCESS)
			{
				trim(g);
				req.size = b.allocated;
				memory = allocateMemory(g, b.buffer, req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b.compressible);
			}
			blocks.push_back({memory, b.compressible, {{0, req.size}}, req.size});
			block = &blocks.back();
			range = block->free.begin();
		}
		const auto [begin, room] = *range;
		const VkDeviceSize offset = rounded(begin), end = offset + b.allocated;
		block->free.erase(range);
		if (offset > begin)
			block->free[begin] = offset - begin;
		if (begin + room > end)
			block->free[end] = begin + room - end;
		bindMemory(g, b, block->memory, offset);
		device_memory.add(b.allocated);
		return b;
	}

	void give(const Gpu& g, Buffer& b)
	{
		if (!b.buffer)
			return;
		vkDestroyBuffer(g.device, b.buffer, nullptr);
		device_memory.now -= b.allocated;
		const auto block = std::find_if(blocks.begin(), blocks.end(),
			[&](const Block& x) { return x.memory == b.memory; });
		const auto range = block->free.emplace(b.offset, b.allocated).first;
		joinNext(block->free, range);
		if (range != block->free.begin())
			joinNext(block->free, std::prev(range));
		b = {};
	}

	void trim(const Gpu& g, VkDeviceSize bytes = VK_WHOLE_SIZE)
	{
		VkDeviceSize freed = 0;
		for (size_t i = blocks.size(); i-- > 0 && freed < bytes;)
		{
			const Block& b = blocks[i];
			if (b.free.size() != 1 || b.free.begin()->second != b.bytes)
				continue;
			freed += b.bytes;
			vkFreeMemory(g.device, b.memory, nullptr);
			blocks.erase(blocks.begin() + (std::ptrdiff_t)i);
		}
	}

private:
	using Ranges = std::map<VkDeviceSize, VkDeviceSize>;
	struct Block
	{
		VkDeviceMemory memory;
		bool compressible;
		Ranges free;
		VkDeviceSize bytes;
	};
	VkDeviceSize alignment = 256;
	std::vector<Block> blocks;

	std::pair<Block*, Ranges::iterator> findRange(VkDeviceSize bytes, bool compressible)
	{
		std::pair<Block*, Ranges::iterator> best = {};
		for (Block& block : blocks)
			if (block.compressible == compressible)
				for (auto range = block.free.begin(); range != block.free.end(); ++range)
					if (rounded(range->first) + bytes <= range->first + range->second
						&& (!best.first || range->second < best.second->second))
						best = {&block, range};
		return best;
	}

	static void joinNext(Ranges& free, Ranges::iterator range)
	{
		const auto next = std::next(range);
		if (next == free.end() || range->first + range->second != next->first)
			return;
		range->second += next->second;
		free.erase(next);
	}
};

inline MemoryHeap& deviceHeap()
{
	static MemoryHeap* const heap = new MemoryHeap;
	return *heap;
}

// Its last owner gives it back to the heap: no work of the GPU may use it any more.
using SharedBuffer = std::shared_ptr<const Buffer>;
inline std::shared_ptr<Buffer> sharedBuffer(const Gpu& g, VkDeviceSize bytes)
{
	const auto give = [&g](Buffer* buffer) {
		deviceHeap().give(g, *buffer);
		delete buffer;
	};
	return {new Buffer(deviceHeap().make(g, bytes)), give};
}

}
