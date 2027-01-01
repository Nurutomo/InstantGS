#include "training/knn.h"
#include "training/prewarm.h"

namespace instantgs {

void knn(const StorageTensors& gaussians)
{
	const Gpu& g = currentGpu();
	const uint32_t P = gaussians.P, blocks = igs::blocksFor(P, igs::kRadixBlock);
	BufferWords words = sortBuffers(P);
	words.insert(words.end(), {{"bounds", 6}, {"sorted", 4ull * kTreeBoxSize * levelCount(P, 0)},
		{"boxes", 6ull * levelOffset(P, topLevel(P) + 1)}});
	std::map<std::string, SharedBuffer> arena;
	for (const auto& [name, n] : words)
		arena[name] = sharedBuffer(g, 4 * n);
	Programs programs(g, sizeof(igs::RadixPass), kRadixPasses);
	loadKnnKernels(programs);
	for (int copy = 0; copy < 2; ++copy)
		programs.bind(copy, [&](const std::string& name) -> const Buffer& {
			const auto own = arena.find(sortBuffer(name, copy));
			return own == arena.end() ? gaussians.find(name, 0) : *own->second;
		});
	currentStream().once([&](VkCommandBuffer cmd) {
		const auto run = [&](const char* name, uint32_t groups) {
			programs.run(cmd, name, 0, 0, groups);
			Stream::barrier(cmd);
		};
		vkCmdFillBuffer(cmd, arena["event"]->buffer, 4 * kEvSurvivors, 4, P);
		vkCmdFillBuffer(cmd, arena["bounds"]->buffer, 0, 12, 0xffffffffu);
		vkCmdFillBuffer(cmd, arena["bounds"]->buffer, 12, 12, 0);
		Stream::barrier(cmd);
		run("point_bounds", std::min(igs::blocksFor(P, kHilbertThreads), (uint32_t)kBoundsBlocks));
		run("coord2_hilbert", igs::blocksFor(P, kHilbertThreads));
		sortKeys(cmd, g, [&](const std::string& kernel, uint32_t p) {
			programs.run(cmd, kernel, p & 1u, p, kernel == "radix_scan" ? igs::kRadixDigits : blocks);
		});
		run("box_min_max", igs::blocksFor(P, kTreeBoxSize));
		run("initial_scales", igs::blocksFor(P, kTreeBoxSize));
	});
}

}
