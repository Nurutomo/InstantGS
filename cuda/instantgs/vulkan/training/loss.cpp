#include "training/loss.h"
#include "rasterizer/buffers.h"

using instantgs::ForwardScratch;

void recordLoss(const VkCommandBuffer cmd, const ForwardScratch& buffers, igs::Iteration& block, const uint32_t k)
{
	const uint32_t strips_x = igs::blocksFor(block.W, buffers.g.subgroup - 2 * kStripHalo);
	const uint32_t planes = block.views * NUM_CHANNELS;
	const LossStrips strips = lossStrips(strips_x, planes, block.H, buffers.g.multiprocessor_count);
	block.strip_rows = strips.rows;
	block.strips_x_reciprocal = divisor(strips_x).reciprocal;
	buffers.programs.run(cmd, lossKernel(buffers.g), buffers.tensors->live, k,
		instantgs::Groups{igs::blocksFor(strips.count, 2), planes});
}
