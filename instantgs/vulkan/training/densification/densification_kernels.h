#pragma once
#include "common/contract.h"
#include "training/radix_sort.h"

#ifdef __cplusplus
#include <utility>
#include "common/constants.h"
#include "rasterizer/buffers.h"
#include "training/prewarm.h"

namespace igs {
#endif

struct EventBlock
{
	uint P, capacity, probe_used;
	uint structure, long_axis, probes, opacity_gate, structure_stats, density_stats;
	uint iteration, moments_zeroed_step, sh_coefficients, max_remove;
	IGS_ROW StructureSelection selection;
	IGS_ROW LongAxisSplit split;
	IGS_ROW float prune_min_opacity; float log2_beta2, survivor_min_opacity, max_scale, opacity_decay;
	float scene_x, scene_y, scene_z, scene_inv_extent;
};

// Indirect dispatches of the second half of an event, all 0 when it does not fit.
IGS_CONST uint EA_APPEND = 0u, EA_CHILDREN = 4u, EA_GAUSSIANS = 8u, EA_SURVIVORS = 12u, EA_SORT = 16u, EA_SCAN = 20u;
IGS_CONST uint EA_GATHER = 24u, EA_GATHER_BLOCKS = 28u, EA_WORDS = 32u;

IGS_CONST uint kDensityGroup = 1024u;
IGS_CONST uint GC_CLONES = 0u, GC_PARENTS = 1u, GC_CHILDREN = 2u, GC_KEEP = 3u, GC_COLUMNS = 4u;

// Kinds of `masks`: word (gaussian / 32) * MK_KINDS + kind.
IGS_CONST uint MK_CLONE = 0u, MK_PARENT = 1u, MK_PRUNE = 2u, MK_KEEP = 3u, MK_KINDS = 4u;

#ifdef __cplusplus
}

namespace instantgs {

class EventPrograms
{
public:
	const VkCommandBuffer gather_commands;
	uint32_t bound_version = 0;

	explicit EventPrograms(const Gpu& gpu)
		: gather_commands(makeCommands(gpu, gpu.pool)), g(gpu), programs(g, sizeof(igs::EventBlock), kRadixPasses + 1)
	{
		host = makeBuffer(g, kEvCount * 4);
		loadEventKernels(programs);
	}
	EventPrograms(const EventPrograms&) = delete;
	~EventPrograms()
	{
		for (auto& [name, b] : arena)
			vkDestroyBuffer(g.device, b.buffer, nullptr);
		freeBuffer(g, host);
		vkFreeCommandBuffers(g.device, g.pool, 1, &gather_commands);
	}

	static VkDeviceSize bytes(int64_t capacity)
	{
		VkDeviceSize sum = 0;
		for (const auto& [name, words] : arrays(capacity))
			sum += deviceHeap().rounded(4 * words);
		return sum;
	}

	// The arrays of an event lie one behind the other in `memory`, which rests during it.
	void bind(int64_t capacity, const Buffer& memory, const StorageTensors& tensors)
	{
		VkDeviceSize at = 0;
		for (const auto& [name, words] : arrays(capacity))
		{
			vkDestroyBuffer(g.device, std::exchange(arena[name], bufferIn(g, memory, at, 4 * words)).buffer, nullptr);
			at += deviceHeap().rounded(4 * words);
		}
		for (int copy = 0; copy < 2; ++copy)
			programs.bind(copy, [&](const std::string& name) -> const Buffer& {
				const auto own = arena.find(name == "prune_keys" || name == "child_counts"
					? "sort_key" : sortBuffer(name, copy));
				return own == arena.end() ? tensors.find(name, copy) : own->second;
			});
		bound_version = tensors.version;
	}

	// The work of the event before must be done. The kernels read copy `live` of the tensors.
	void begin(const igs::EventBlock& block, int live)
	{
		programs.slot<igs::EventBlock>(kRadixPasses) = block;
		copy = live;
	}
	const Buffer& array(const std::string& name) const { return arena.at(name); }
	const uint32_t* counts() const { return (const uint32_t*)host.mapped; }

	void run(VkCommandBuffer cmd, const std::string& name, uint32_t groups) const
	{
		programs.run(cmd, name, copy, kRadixPasses, groups);
		Stream::barrier(cmd);
	}
	void runIndirect(VkCommandBuffer cmd, const std::string& name, uint32_t word) const
	{
		programs.runIndirect(cmd, name, copy, kRadixPasses, arena.at("event_args"), word);
		Stream::barrier(cmd);
	}
	void recordSort(VkCommandBuffer cmd) const
	{
		sortKeys(cmd, g, [&](const std::string& kernel, uint32_t p) {
			programs.runIndirect(cmd, kernel, p & 1u, p, arena.at("event_args"),
				kernel == "radix_scan" ? igs::EA_SCAN : igs::EA_SORT);
		});
	}
	void recordReadback(VkCommandBuffer cmd) const
	{
		const VkBufferCopy region = {0, 0, kEvCount * 4};
		vkCmdCopyBuffer(cmd, arena.at("event").buffer, host.buffer, 1, &region);
	}

private:
	const Gpu& g;
	Programs programs;
	std::map<std::string, Buffer> arena;
	Buffer host;
	int copy = 0;

	static BufferWords arrays(int64_t capacity)
	{
		const uint32_t c = (uint32_t)capacity;
		const auto groups = [&](uint32_t per) { return (uint64_t)igs::blocksFor(c, per); };
		BufferWords buffers = sortBuffers(c);
		buffers.insert(buffers.end(), {{"masks", igs::MK_KINDS * groups(32)}, {"keep_bits", c},
			{"group_counts", igs::GC_COLUMNS * groups(igs::kDensityGroup)},
			{"group_starts", igs::GC_COLUMNS * groups(igs::kDensityGroup)}, {"append_source", c},
			{"parent_list", 2 * (uint64_t)c}, {"select_work", kPruneTies + groups(kPruneGroup)},
			{"event_args", igs::EA_WORDS}});
		return buffers;
	}
};

struct TrainingStorage;
void bindDensityEvents(TrainingStorage& storage);

}

#else
[[vk::binding(0, 0)]] ConstantBuffer<EventBlock> ev;
#endif
