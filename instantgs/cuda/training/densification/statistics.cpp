#include "training/densification/statistics_kernels.h"
#include "training/loss_plan.h"
#include "training/training.h"
#include "rasterizer/rasterizer.h"

void launchStatistics(instantgs::TrainingState& state, TrainingCall& call)
{
	const auto& d = call.batch->draw;
	const auto& scratch = state.buffers;
	const auto& [maps, seed_hashes] = *call.batch->freq_cameras;
	FreqStatsArgs args = {STORAGE::gaussianTensors(state.storage.tensors)};
	args.views = d.shape.views;
	args.n_points = (int)state.storage.gaussian_count;
	args.H = d.shape.height;
	args.W = d.shape.width;
	args.visibility_slots = call.drawn.geometry.visibility_slots;
	args.means2D_conic_opacity = call.drawn.geometry.means2D_conic_opacity;
	args.dL_dmean2D_conic_color = reinterpret_cast<const float*>(call.grads.mean2D_conic_color);
	args.dL_dopacity = call.grads.opacity;
	args.dL_dpixels_px2 = reinterpret_cast<const uint32_t*>(scratch.gradient.data_ptr<at::Half>());
	args.freq = state.schedule.freq;
	args.overflow_flag = scratch.pair_replay.overflow_flag;
	args.grad_scale = probeGradientScale(args.H * args.W);
	for (int v = 0; v < args.views; ++v)
	{
		FreqCamera& cam = args.cams[v];
		static_cast<ViewIntrinsics&>(cam) = viewIntrinsics(args.W, args.H, d.tan_fovx[v], d.tan_fovy[v]);
		cam.map = reinterpret_cast<const __half*>(maps[v].data_ptr<at::Half>());
		std::copy_n(d.viewmatrix.data_ptr<float>() + 16 * d.image_indices.index[v], 16, cam.viewmatrix);
		cam.seed_hash[0] = seed_hashes[v][0];
		cam.seed_hash[1] = seed_hashes[v][1];
		cam.inv_focal_x = 1.0f / cam.focal_x;
		cam.inv_focal_y = 1.0f / cam.focal_y;
	}
	STATISTICS::updateFreqStats(args, state.storage.probes, state.execution.list);
	launch_graph::List& list = state.execution.list;
	list.setDependencies(list.count - 1, leavesBefore(list, list.count - 1));
}
