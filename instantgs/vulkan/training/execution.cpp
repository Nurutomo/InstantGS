#include "training/training.h"
#include <algorithm>
#include <cstdint>
#include "rasterizer/rasterizer.h"

using instantgs::Stream;

Execution::Execution()
{
	for (size_t k = 0; k < kInFlight; ++k)
		idle.push_back(instantgs::makeCommands(instantgs::currentGpu(), instantgs::currentGpu().pool));
}

static void launchIteration(instantgs::TrainingState& state)
{
	Submission& pending = state.execution.pending;
	if (pending.calls.empty())
		return;
	Stream& stream = state.buffers.stream;
	Stream::hostBarrier(pending.list);
	VK_CHECK(vkEndCommandBuffer(pending.list));
	pending.sent = stream.send({pending.list});
	state.execution.flying.push_back(pending);
	pending = Submission{};
}

// The calls after one that did not fit did not change the model but count their needs.
static int64_t detectTrainingOverflow(instantgs::TrainingState& state, const size_t keep)
{
	ForwardScratch& buffers = state.buffers;
	int64_t failed = -1;
	while (state.execution.flying.size() > (failed < 0 ? keep : 0))
	{
		Submission done = state.execution.flying.front();
		state.execution.flying.pop_front();
		buffers.stream.waitFor(done.sent);
		for (const int64_t c : done.calls)
		{
			const auto& [views, height, width] = state.camera_batches[c]->draw.shape;
			const auto frame = instantgs::frameOf(width, height, (uint32_t)views);
			if (buffers.consumeDraw(buffers.pairCount(c % igs::kRing), frame, buffers.tensors->P) && failed < 0)
				failed = c;
		}
		state.execution.idle.push_back(done.list);
	}
	if (failed >= 0)
		buffers.clearPairOverflow();
	return failed;
}

int64_t detectTrainingOverflow(instantgs::TrainingState& state)
{
	launchIteration(state);
	return detectTrainingOverflow(state, 0);
}

static void throwIfOverflowed(instantgs::TrainingState& state, const size_t keep)
{
	if (const int64_t call = detectTrainingOverflow(state, keep); call >= 0)
		throw CudaRasterizer::PairOverflow{call};
}

// Calls recorded together share the rooms. A draw that needs larger ones is recorded after the others have ended, as
// their counts, read by throwIfOverflowed, can raise what it needs.
void openForDraw(instantgs::TrainingState& state, const TrainingCall& call, const instantgs::Frame& frame)
{
	ForwardScratch& buffers = state.buffers;
	const double splats = (double)frame.views * buffers.tensors->P;
	const auto fits = [&] { return buffers.rooms == buffers.leastRooms(splats, frame.tiles); };
	if (!fits())
		launchIteration(state);
	Execution& execution = state.execution;
	Submission& pending = execution.pending;
	if (pending.list)
		return;
	throwIfOverflowed(state, kInFlight - 1);
	if (!fits())
	{
		throwIfOverflowed(state, 0);
		buffers.growRooms(buffers.leastRooms(splats, frame.tiles));
	}
	pending.list = execution.idle.back();
	execution.idle.pop_back();
	pending.max_calls = execution.flying.empty() ? 1 : std::min(2 * execution.flying.back().calls.size(), kSubmit);
	instantgs::beginCommands(pending.list, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
}

void completeTrainingStep(instantgs::TrainingState& state, const TrainingCall& call)
{
	state.buffers.slot(ringSlot(call)) = call.block;
	Submission& pending = state.execution.pending;
	pending.calls.push_back(call.iteration);
	if (pending.calls.size() == pending.max_calls)
		launchIteration(state);
}

Execution::~Execution()
{
	const auto& g = instantgs::currentGpu();
	instantgs::currentStream().waitIdle();
	if (pending.list)
		idle.push_back(pending.list);
	for (Submission& p : flying)
		idle.push_back(p.list);
	for (VkCommandBuffer list : idle)
		vkFreeCommandBuffers(g.device, g.pool, 1, &list);
}
