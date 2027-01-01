#include "training/densification/statistics.h"
#include "training/loss_plan.h"
#include "training/training.h"

void launchStatistics(instantgs::TrainingState& state, TrainingCall& call)
{
	const auto& [maps, seed_hashes] = *call.batch->freq_cameras;
	igs::Iteration& block = call.block;
	for (size_t v = 0; v < maps.size(); ++v)
	{
		igs::View& view = block.cams[v];
		igs::setAddress(view.map_lo, view.map_hi, maps[v]->address);
		view.freq_seed0 = seed_hashes[v][0];
		view.freq_seed1 = seed_hashes[v][1];
		view.inv_focal_x = 1.0f / view.intrinsics.focal_x;
		view.inv_focal_y = 1.0f / view.intrinsics.focal_y;
	}
	block.freq = state.schedule.freq;
	block.probe_grad_scale = probeGradientScale((int)(block.W * block.H));
	const VkCommandBuffer list = state.execution.pending.list;
	state.buffers.run(list, statisticsKernel(state.storage.probes), ringSlot(call),
		igs::blocksFor(block.P, kStatisticsThreads));
	instantgs::Stream::barrier(list);
}
