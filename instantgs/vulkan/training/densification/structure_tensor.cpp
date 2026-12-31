#include "training/densification/structure_tensor.h"
#include <algorithm>

namespace instantgs
{

StructureTensorCache computeStructureTensors(const StructureCameraGroups& groups,
	const std::vector<DeviceImage>& targets, Programs& programs)
{
	const Gpu& g = currentGpu();
	StructureTensorCache cache;
	for (const auto& [shape, cameras] : groups)
		for (const size_t camera : cameras)
			cache.emplace(camera, sharedBuffer(g, 2ull * shape.first * shape.second));

	for (const auto& [shape, cameras] : groups)
	{
		const auto [height, width] = shape;
		const auto blurs = STRUCTURE_TENSOR::structureBlurPlan(height, width);
		const size_t chunk = std::max<int64_t>(1, STRUCTURE_TENSOR::kStructureChunkPixels / (height * width));
		for (size_t start = 0; start < cameras.size(); start += chunk)
		{
			const uint32_t views = (uint32_t)std::min(chunk, cameras.size() - start);
			const igs::StructurePlan plan = igs::structurePlan(blurs, views);
			std::vector<igs::StructureImage> images;
			for (uint32_t v = 0; v < views; ++v)
				images.push_back({targets.at(cameras[start + v])->address, cache.at(cameras[start + v])->address});
			const std::map<std::string, SharedBuffer> buffers = {
				{"images", sharedBuffer(g, sizeof(igs::StructureImage) * views)},
				{"max_trace", sharedBuffer(g, 4 * views)}, {"scratch", sharedBuffer(g, 4 * plan.scratch_words)}};
			upload(*buffers.at("images"), images.data(), buffers.at("images")->size);
			programs.bind(0, [&](const std::string& name) -> const Buffer& { return *buffers.at(name); });
			currentStream().once([&](VkCommandBuffer cmd) {
				vkCmdFillBuffer(cmd, buffers.at("max_trace")->buffer, 0, VK_WHOLE_SIZE, 0);
				for (size_t k = 0; k < plan.steps.size(); ++k)
				{
					const auto& [kernel, args, groups] = plan.steps[k];
					programs.slot<igs::StructureArgs>(k) = args;
					Stream::barrier(cmd);
					programs.run(cmd, kernel, 0, k, groups);
				}
			});
		}
	}
	return cache;
}

}
