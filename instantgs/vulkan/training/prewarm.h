#pragma once
#include <set>
#include <string>
#include <tuple>
#include "rasterizer/rasterizer.h"
#include "training/densification/statistics.h"
#include "training/loss.h"
#include "training/radix_sort.h"

namespace instantgs {

inline std::string gatherKernel(const Gpu& g, const std::string& name)
{
	return g.subgroup == 32 ? name : name + "_wg";
}

inline void loadEventKernels(Programs& programs)
{
	loadSortKeysKernels(programs);
	for (const char* name : {"select_long_axis_parents", "structure_densify_select", "structure_densify_select_prune",
			"prune_select_digit1", "prune_select_digit2", "prune_select_mark", "prune_select_ties",
			"split_parent_keep_count", "split_plan_totals", "survivor_totals", "densify_and_clone",
			"densify_and_split", "long_axis_split", "prune_mask", "survivors_list", "encode_hilbert_keys",
			"compact_probe_tensors", "decay_opacity"})
		programs.add(name);
	for (const char* name : {"gather_gaussians", "gather_gaussian_adam_states"})
		programs.add(gatherKernel(programs.g, name), programs.g.subgroup == 32 ? 32 : 0);
}

inline void loadKnnKernels(Programs& programs)
{
	loadSortKeysKernels(programs);
	for (const char* name : {"point_bounds", "coord2_hilbert", "box_min_max", "initial_scales"})
		programs.add(name);
}

inline void loadStructureKernels(Programs& programs)
{
	for (const char* name : {"bytes_4", "products_4", "down_5", "plane_4", "plane_7", "band_4", "band_5",
			"band_upsampled_4", "band_upsampled_5", "down_normalized_2", "down_normalized_3", "down_normalized_4",
			"down_normalized_5"})
		programs.add(std::string("structure_blur_") + name);
	programs.add("multiscale_accumulate");
}

inline void loadEmaKernels(Programs& programs)
{
	for (const char* kernel : {"commit_ema", "rescale_ema"})
		programs.add(kernel);
}

// A draw: its views, and whether it collects the statistics of the densification and of the frequencies.
inline void prewarmTrainingKernels(Programs& programs, const std::set<std::tuple<int, bool, bool>>& draws, bool probes,
	bool ema)
{
	loadLossKernel(programs);
	CudaRasterizer::prewarmForward(programs, FORWARD::Variant::kTraining);
	for (const auto& [views, densification_stats, frequency_stats] : draws)
	{
		CudaRasterizer::prewarmBackward(programs, views, densification_stats, frequency_stats);
		if (frequency_stats)
			loadFreqStatsKernels(programs, probes);
	}
	if (ema)
		loadEmaKernels(programs);
}

}
