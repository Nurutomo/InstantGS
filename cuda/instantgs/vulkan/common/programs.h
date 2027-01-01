#pragma once
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include "common/contract.h"
#include "common/memory.h"
#include "common/parallel.h"
#include "common/stream.h"

namespace instantgs {

struct Groups
{
	uint32_t x, y, z = 1;
};

inline std::filesystem::path kernel_directory;

template <class T>
inline std::vector<T> readFile(const std::filesystem::path& path)
{
	std::ifstream f(path, std::ios::binary | std::ios::ate);
	if (!f)
		fail(std::string(std::strerror(errno)) + ": '" + path.string() + "'");
	const size_t bytes = (size_t)f.tellg();
	std::vector<T> data(bytes / sizeof(T));
	f.seekg(0);
	f.read((char*)data.data(), (std::streamsize)(data.size() * sizeof(T)));
	return data;
}

inline std::vector<std::string> kernelBindings(const std::vector<uint32_t>& code)
{
	const uint32_t kOpName = 5u, kOpDecorate = 71u, kDecorationBinding = 33u;
	std::map<uint32_t, std::string> names;
	std::vector<std::pair<uint32_t, uint32_t>> bindings;
	for (size_t at = 5; at < code.size();)
	{
		const uint32_t op = code[at] & 0xffffu, words = code[at] >> 16;
		if (op == kOpName && words > 2)
		{
			const char* const name = (const char*)&code[at + 2];
			names[code[at + 1]] = std::string(name, strnlen(name, 4 * (words - 2)));
		}
		if (op == kOpDecorate && words == 4 && code[at + 2] == kDecorationBinding)
			bindings.push_back({code[at + 1], code[at + 3]});
		at += words;
	}
	std::vector<std::string> buffers;
	for (const auto& [id, binding] : bindings)
	{
		if (buffers.size() <= binding)
			buffers.resize(binding + 1);
		buffers[binding] = names.count(id) ? names[id] : "?";
	}
	return buffers;
}

struct Kernel
{
	VkPipeline pipeline;
	VkPipelineLayout layout;
	VkDescriptorSetLayout set_layout;
	std::vector<std::string> buffers;
};

inline void destroyKernel(const Gpu& g, Kernel& k)
{
	vkDestroyPipeline(g.device, k.pipeline, nullptr);
	vkDestroyPipelineLayout(g.device, k.layout, nullptr);
	vkDestroyDescriptorSetLayout(g.device, k.set_layout, nullptr);
	k = {};
}

inline void makeLayouts(const Gpu& g, Kernel& k)
{
	std::vector<VkDescriptorSetLayoutBinding> bindings(k.buffers.size());
	for (uint32_t i = 0; i < bindings.size(); ++i)
		bindings[i] = {i, i == 0 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
			VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
	VkDescriptorSetLayoutCreateInfo set = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
	set.bindingCount = (uint32_t)bindings.size();
	set.pBindings = bindings.data();
	VK_CHECK(vkCreateDescriptorSetLayout(g.device, &set, nullptr, &k.set_layout));
	VkPipelineLayoutCreateInfo pipeline = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
	pipeline.setLayoutCount = 1;
	pipeline.pSetLayouts = &k.set_layout;
	VK_CHECK(vkCreatePipelineLayout(g.device, &pipeline, nullptr, &k.layout));
}

inline Kernel makeKernel(const Gpu& g, const std::string& name, uint32_t subgroup = 0)
{
	const std::vector<uint32_t> code = readFile<uint32_t>(kernel_directory / (name + ".spv"));
	Kernel k = {};
	k.buffers = kernelBindings(code);
	makeLayouts(g, k);
	VkShaderModuleCreateInfo source = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
	source.codeSize = code.size() * 4;
	source.pCode = code.data();
	VkShaderModule module;
	VK_CHECK(vkCreateShaderModule(g.device, &source, nullptr, &module));
	VkComputePipelineCreateInfo info = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
	info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
	info.stage.module = module;
	info.stage.pName = "main";
	info.layout = k.layout;
	VkPipelineShaderStageRequiredSubgroupSizeCreateInfo size =
		{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
	size.requiredSubgroupSize = subgroup;
	if (subgroup)
	{
		if (g.many_subgroups)
			info.stage.pNext = &size;
		info.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
	}
	// Without the driver's bounds checks: no kernel may index past a buffer.
	VkPipelineRobustnessCreateInfoEXT robustness = {VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO_EXT};
	robustness.storageBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
	robustness.uniformBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
	robustness.vertexInputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
	robustness.images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT;
	if (g.robustness)
		info.pNext = &robustness;
	VK_CHECK(vkCreateComputePipelines(g.device, g.pipeline_cache, 1, &info, nullptr, &k.pipeline));
	vkDestroyShaderModule(g.device, module, nullptr);
	return k;
}

inline void writeBinding(const Gpu& g, VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
	const VkDescriptorBufferInfo& info)
{
	VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
	w.dstSet = set;
	w.dstBinding = binding;
	w.descriptorCount = 1;
	w.descriptorType = type;
	w.pBufferInfo = &info;
	vkUpdateDescriptorSets(g.device, 1, &w, 0, nullptr);
}

class Programs
{
public:
	const Gpu& g;

	Programs(const Gpu& g, VkDeviceSize block_bytes, size_t slots)
		: g(g), stride((block_bytes + 255) & ~(VkDeviceSize)255),
		uniforms(makeBuffer(g, stride * std::max<size_t>(slots, 1), VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
	{
		const VkDescriptorPoolSize sizes[] =
			{{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 512}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8192}};
		VkDescriptorPoolCreateInfo info = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
		info.maxSets = 512;
		info.poolSizeCount = 2;
		info.pPoolSizes = sizes;
		VK_CHECK(vkCreateDescriptorPool(g.device, &info, nullptr, &pool));
	}
	Programs(const Programs&) = delete;
	~Programs()
	{
		for (auto& [name, p] : programs)
			destroyKernel(g, p.kernel);
		vkDestroyDescriptorPool(g.device, pool, nullptr);
		freeBuffer(g, uniforms);
	}

	template <class Block>
	Block& slot(size_t k) const { return *(Block*)((char*)uniforms.mapped + stride * k); }
	void add(const std::string& name, uint32_t subgroup = 0) { programs.try_emplace(name, Program{subgroup}); }

	void create()
	{
		std::vector<std::pair<const std::string, Program>*> fresh;
		for (auto& program : programs)
			if (!program.second.kernel.pipeline)
				fresh.push_back(&program);
		parallelFor(fresh.size(), 1, [&](size_t k, size_t) {
			auto& [name, p] = *fresh[k];
			p.kernel = makeKernel(g, name, p.subgroup);
		});
		for (auto& [name, p] : programs)
		{
			if (p.sets[0])
				continue;
			const VkDescriptorSetLayout layouts[2] = {p.kernel.set_layout, p.kernel.set_layout};
			VkDescriptorSetAllocateInfo info = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
			info.descriptorPool = pool;
			info.descriptorSetCount = 2;
			info.pSetLayouts = layouts;
			VK_CHECK(vkAllocateDescriptorSets(g.device, &info, p.sets));
		}
	}

	template <class Find>
	void bind(int copy, Find&& find)
	{
		create();
		for (const auto& [name, p] : programs)
		{
			writeBinding(g, p.sets[copy], 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, {uniforms.buffer, 0, stride});
			for (uint32_t k = 1; k < p.kernel.buffers.size(); ++k)
				if (const std::string& buffer = p.kernel.buffers[k]; !buffer.empty())
					writeBinding(g, p.sets[copy], k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
						{find(buffer).buffer, 0, VK_WHOLE_SIZE});
		}
	}

	void run(VkCommandBuffer cmd, const std::string& name, int copy, size_t k, Groups groups) const
	{
		use(cmd, name, copy, k);
		vkCmdDispatch(cmd, groups.x, groups.y, groups.z);
	}
	void run(VkCommandBuffer cmd, const std::string& name, int copy, size_t k, uint32_t groups) const
	{
		const uint32_t rows = groups / igs::kDispatchRow + 1;
		run(cmd, name, copy, k, Groups{igs::blocksFor(groups, rows), rows});
	}
	void runIndirect(VkCommandBuffer cmd, const std::string& name, int copy, size_t k, const Buffer& arguments,
		uint32_t word) const
	{
		use(cmd, name, copy, k);
		vkCmdDispatchIndirect(cmd, arguments.buffer, 4 * (VkDeviceSize)word);
	}

private:
	struct Program
	{
		uint32_t subgroup;
		Kernel kernel = {};
		VkDescriptorSet sets[2] = {};
	};
	const VkDeviceSize stride;
	Buffer uniforms;
	VkDescriptorPool pool;
	std::map<std::string, Program> programs;

	void use(VkCommandBuffer cmd, const std::string& name, int copy, size_t k) const
	{
		const Program& p = programs.at(name);
		const uint32_t offset = (uint32_t)(stride * k);
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.kernel.pipeline);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.kernel.layout, 0, 1, &p.sets[copy], 1, &offset);
	}
};

inline const Gpu* openGpu(int device) { return new Gpu(createGpu(device)); }

inline const Gpu* context_gpu = nullptr;

inline const Gpu& currentGpu()
{
	static const Gpu* const g = context_gpu ? context_gpu : openGpu(device_request.device);
	return *g;
}

inline Stream& currentStream()
{
	static Stream* const stream = new Stream(currentGpu());
	return *stream;
}

}
