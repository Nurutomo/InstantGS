#include "training/training.h"

void startEma(instantgs::TrainingState& state)
{
	auto& buffers = state.buffers;
	if (buffers.ReserveStateBufferCUDA("ema_residual", 8 * state.storage.gaussian_count))
		buffers.bindBuffers();
	buffers.stream.once([&](VkCommandBuffer cmd) {
		vkCmdFillBuffer(cmd, buffers.buffers.at("ema_residual").buffer, 0, VK_WHOLE_SIZE, 0);
	});
}

static void runEma(instantgs::TrainingState& state, const char* kernel, float weight)
{
	auto& buffers = state.buffers;
	igs::Iteration& block = buffers.slot(instantgs::kEmaSlot);
	block = {};
	block.P = (uint32_t)state.storage.gaussian_count;
	block.adam.ema_weight = weight;
	buffers.stream.once([&](VkCommandBuffer cmd) {
		buffers.run(cmd, kernel, instantgs::kEmaSlot, igs::blocksFor(block.P, igs::kRecordThreads));
	});
}

void rebaseEma(instantgs::TrainingState& state) { runEma(state, "rescale_ema", state.tail.rebase_weight); }

void finishEma(instantgs::TrainingState& state) { runEma(state, "commit_ema", state.tail.commit_weight); }
