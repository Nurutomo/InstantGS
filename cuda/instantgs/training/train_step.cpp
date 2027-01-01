#include "training/training.h"
#include "rasterizer/draw.h"

void instantgs::TrainingState::startEmaSegment(int64_t iteration)
{
	const int64_t ema_step = iteration - schedule.ema_start_iteration;
	if (tail.segment_steps == 0 || ema_step < 0 || ema_step % tail.segment_steps != 0)
		return;
	CheckPairOverflowCUDA(*this);
	if (ema_step == 0)
		startEma(*this);
	else
		rebaseEma(*this);
}

static void runTrainingCall(instantgs::TrainingState& state, TrainingCall& call)
{
	trainingForward(state, call);  // Throws PairOverflow before it records anything.
	recordLoss(state, call);
	backwardAndApplyAdam(state, call);
	if (call.batch->freq_cameras)
		launchStatistics(state, call);
	completeTrainingStep(state, call);
}

// A draw may need more room than its buffers have. A flag on the GPU then stops the kernels that change the model or
// its statistics, for this call and all later ones. The host learns of it some calls later, clears the flag and runs
// the calls again, with more room, from the one that failed.
void runTrainingCalls(instantgs::TrainingState& state, const int64_t first, const int64_t last)
{
	for (int64_t iteration = first; iteration <= last;)
	{
		try
		{
			const auto& batch = state.camera_batches[iteration].value();
			TrainingCall call{.iteration = iteration, .batch = &batch,
				.clears_block_bounds = clearsBlockBounds(state.camera_batches[iteration - 1], batch)};
			runTrainingCall(state, call);
			++iteration;
		}
		catch (const CudaRasterizer::PairOverflow& overflow)
		{
			iteration = overflow.call;
		}
	}
}

void CheckPairOverflowCUDA(instantgs::TrainingState& state)
{
	for (int64_t call; (call = detectTrainingOverflow(state)) >= 0;)
		runTrainingCalls(state, call, state.execution.completed);
}

void instantgs::TrainingState::train_step(size_t iteration)
{
	sh_degree->value = camera_batches.at(iteration).value().settings.sh_degree;
	startEmaSegment(iteration);
	runTrainingCalls(*this, iteration, iteration);
	execution.completed = iteration;
}
