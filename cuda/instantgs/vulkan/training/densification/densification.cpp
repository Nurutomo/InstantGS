#include "training/densification/densification.h"

namespace instantgs {

void bindDensityEvents(TrainingStorage& storage)
{
	if (ReserveStateBufferCUDA(*storage.event_memory, EventPrograms::bytes(storage.capacity)))
		++storage.tensors->version;
	storage.event_programs.bind(storage.capacity, *storage.event_memory, *storage.tensors);
}

namespace {

igs::EventBlock eventBlock(const TrainingStorage& storage, const CompiledDensityEvent& event, bool structure,
	bool long_axis, const DensitySettings& settings)
{
	igs::EventBlock block = {};
	setEventValues(block, storage, event, structure, long_axis, settings);
	block.opacity_decay = settings.opacity_reset_decay;
	const auto& [centre, inv_extent] = storage.scene;
	block.scene_x = centre[0];
	block.scene_y = centre[1];
	block.scene_z = centre[2];
	block.scene_inv_extent = inv_extent;
	return block;
}

void selectStructure(VkCommandBuffer cmd, const EventPrograms& programs, const igs::EventBlock& block)
{
	const bool prune = block.max_remove > 0;
	const uint32_t groups = igs::blocksFor(block.P, kPruneGroup);
	if (prune)
		vkCmdFillBuffer(cmd, programs.array("select_work").buffer, 0, 4 * kPruneTies, 0);
	Stream::barrier(cmd);
	programs.run(cmd, prune ? "structure_densify_select_prune" : "structure_densify_select", groups);
	if (prune)
		for (const char* step : {"prune_select_digit1", "prune_select_digit2", "prune_select_mark",
				"prune_select_ties"})
			programs.run(cmd, step, groups);
	programs.run(cmd, "split_parent_keep_count", igs::blocksFor(block.P, igs::kDensityGroup));
}

}

void selectAndGather(TrainingStorage& storage, const CompiledDensityEvent& event, bool structure, bool long_axis,
	const DensitySettings& settings)
{
	auto& stream = currentStream();
	auto& tensors = *storage.tensors;
	auto& programs = storage.event_programs;
	const uint32_t* const counts = programs.counts();
	for (;;)
	{
		stream.synchronize();
		if (programs.bound_version != tensors.version)
			bindDensityEvents(storage);
		const igs::EventBlock block = eventBlock(storage, event, structure, long_axis, settings);
		programs.begin(block, tensors.live);
		const uint64_t counted = stream.submit(stream.commands, [&](VkCommandBuffer cmd) {
			for (const char* name : {"event", "group_counts"})
				vkCmdFillBuffer(cmd, programs.array(name).buffer, 0, VK_WHOLE_SIZE, 0);
			Stream::barrier(cmd);
			if (structure)
				selectStructure(cmd, programs, block);
			else if (long_axis)
				programs.run(cmd, "select_long_axis_parents", igs::blocksFor(block.P, igs::kDensityGroup));
			programs.run(cmd, "split_plan_totals", 1);
			Stream::argumentBarrier(cmd);
			if (structure)
			{
				programs.runIndirect(cmd, "densify_and_clone", igs::EA_APPEND);
				programs.runIndirect(cmd, "densify_and_split", igs::EA_CHILDREN);
			}
			else if (long_axis)
				programs.runIndirect(cmd, "long_axis_split", igs::EA_APPEND);
			programs.runIndirect(cmd, "prune_mask", igs::EA_GAUSSIANS);
			programs.run(cmd, "survivor_totals", 1);
			programs.recordReadback(cmd);
		});
		stream.submit(programs.gather_commands, [&](VkCommandBuffer cmd) {
			programs.runIndirect(cmd, "survivors_list", igs::EA_GAUSSIANS);
			programs.runIndirect(cmd, "encode_hilbert_keys", igs::EA_SURVIVORS);
			programs.recordSort(cmd);
			// The second writes where the first has read (TensorRow::spare).
			const char* const passes[] = {"gather_gaussian_adam_states", "gather_gaussians"};
			const uint32_t args = stream.g.subgroup == 32 ? igs::EA_GATHER : igs::EA_GATHER_BLOCKS;
			programs.runIndirect(cmd, gatherKernel(stream.g, passes[tensors.live]), args);
			programs.runIndirect(cmd, gatherKernel(stream.g, passes[1 - tensors.live]), args);
		});
		stream.waitFor(counted);
		if (counts[kEvGridOverflow])
			fail("split grid cell: value cannot be converted to type int without overflow");
		const int64_t added = int64_t{counts[kEvClone]} + counts[kEvTotal], gaussian_count = counts[kEvSurvivors];
		if (counts[kEvFits])
		{
			if (gaussian_count == 0)
				fail("kept Gaussians must be at least 1, got 0");
			tensors.live = 1 - tensors.live;
			storage.gaussian_count = gaussian_count;
			rebindGaussians(storage);
			if (block.probes)
				storage.probe_slots_used += added;
			return;
		}
		stream.synchronize();
		if (block.P + added > storage.capacity)
			growStorage(storage, block.P + added);
		else
			compactProbeTensors(storage);
	}
}

void GatherInitialGaussiansCUDA(TrainingStorage& storage, int64_t sh_rest_coefficients)
{
	reserveParameterScratch(storage);
	storage.event_memory = sharedBuffer(currentGpu(), EventPrograms::bytes(storage.capacity));
	const auto& tensors = storage.tensors->copies[0];
	selectAndGather(storage, {.iteration = 0, .plan = {},
			.retained_statistics = {.structure = tensors[kFreqStats] != nullptr,
				.densification = tensors[kDensityStats] != nullptr},
			.sh_rest_coefficients = sh_rest_coefficients}, false, false, {});
}

void releaseStructureStatistics(TrainingStorage& storage)
{
	currentStream().synchronize();
	for (auto& copy : storage.tensors->copies)
		for (int slot = kFreqStats; slot <= kProbeSlot; ++slot)
			copy[slot].reset();
	++storage.tensors->version;
	storage.probe_slots_used = 0;
}

void decayOpacity(TrainingStorage& storage, const CompiledDensityEvent& event, const DensitySettings& settings)
{
	auto& stream = currentStream();
	auto& programs = storage.event_programs;
	stream.synchronize();
	const igs::EventBlock block = eventBlock(storage, event, false, false, settings);
	programs.begin(block, storage.tensors->live);
	stream.submit(stream.commands, [&](VkCommandBuffer cmd) {
		if (settings.opacity_reset_decay != 1.0f)
			programs.run(cmd, "decay_opacity", igs::blocksFor(block.P, kDensityThreads));
		ZeroTensorsCUDA(cmd, storage, kMomentTensors);
	});
	storage.moments_zeroed_step = event.iteration;
}

}
