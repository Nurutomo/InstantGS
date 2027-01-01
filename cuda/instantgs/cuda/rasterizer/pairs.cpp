#include "rasterizer/pairs.h"
#include "rasterizer/kernels.h"

namespace pair_capacity
{
int64_t PairReplayState::detectTrainingOverflow(int64_t upto, cudaStream_t stream)
{
	while (pairs.tail < pairs.head)
	{
		const int64_t call = pairs.slots[pairs.tail % pairs.kSlots].call;
		if (call > upto)
			break;
		if (!pairs.consumeDraw(pairs.tail))
			continue;
		pairs.consumeDraw(pairs.head - 1);
		clearPairOverflow(stream);
		return call;
	}
	return -1;
}

void PairReplayState::throwIfOverflowed(int64_t upto, cudaStream_t stream)
{
	if (const int64_t call = detectTrainingOverflow(upto, stream); call >= 0)
		throw CudaRasterizer::PairOverflow{call};
}

void PairReplayState::clearPairOverflow(cudaStream_t stream)
{
	requireCuda(cudaMemsetAsync(overflow_flag, 0, sizeof(unsigned int), stream), "pair overflow flag clear");
}
}
