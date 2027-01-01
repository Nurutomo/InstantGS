#include "training/training.h"
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <limits>

unsigned int leavesBefore(const launch_graph::List& list, int first)
{
	unsigned int predecessor_mask = 0u;
	for (int j = 0; j < first; ++j)
	{
		const unsigned int d = list.recs[j].deps;
		predecessor_mask |= d == launch_graph::kAfterPrevious ? (j > 0 ? launch_graph::recordBit(j - 1) : 0u) : d;
	}
	return (launch_graph::recordBit(first) - 1u) & ~predecessor_mask;
}

int64_t detectTrainingOverflow(instantgs::TrainingState& state)
{
	return state.buffers.pair_replay.detectTrainingOverflow(std::numeric_limits<int64_t>::max(),
		c10::cuda::getCurrentCUDAStream());
}

void completeTrainingStep(instantgs::TrainingState& state, const TrainingCall&)
{
	state.execution.graph.launch(state.execution.list, c10::cuda::getCurrentCUDAStream());
}

Execution::~Execution()
{
	cudaDeviceSynchronize();
}
