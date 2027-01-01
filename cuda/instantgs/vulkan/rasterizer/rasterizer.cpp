#include "rasterizer/rasterizer.h"
#include <algorithm>
#include <cstring>
#include "common/constants.h"

using namespace instantgs;

namespace
{
void recordClearCounts(VkCommandBuffer cmd, const ForwardScratch& scratch, uint32_t k, uint32_t num_tiles)
{
	scratch.run(cmd, "clear_counts", k, igs::blocksFor(std::max(num_tiles, kPlanBinWords), kClearThreads));
}
}

namespace CudaRasterizer
{
void Rasterizer::describe(const ForwardScratch& scratch, const Cameras& cams, const GaussianInputs& scene,
	const ImageSettings& image, igs::Iteration& block)
{
	const Frame frame = frameOf(image.width, image.height, (uint32_t)cams.B);
	const auto& [W, H, views, grid_x, grid_y, num_tiles] = frame;
	block.W = (uint32_t)W;
	block.H = (uint32_t)H;
	block.grid_x = grid_x;
	block.grid_y = grid_y;
	block.tiles_per_image_reciprocal = divisor(grid_x * grid_y).reciprocal;
	block.horizontal_blocks_reciprocal = divisor(grid_x).reciprocal;
	block.P = (uint32_t)scene.P;
	block.sh_degree = (uint32_t)scene.D;
	block.views = views;
	block.views_reciprocal = divisor(views).reciprocal;
	block.tile_cap = scratch.tileCap(num_tiles);
	block.pair_cap = scratch.rooms.pair_cap;
	block.large_cap = (uint32_t)largeSplatCapacity(block.pair_cap);
	block.splat_cap = scratch.rooms.splat_cap;
	block.depth_bits = pairDepthBits(num_tiles, views * visibilityWords(scene.P), block.splat_cap);
	block.bucket_cap = scratch.rooms.bucket_cap;
	const ImageTileSplitRule rule = imageTileSplitRule(scratch.g.multiprocessor_count, num_tiles);
	block.pairs_per_tile_split = rule.pairs_per_tile_split;
	block.light_pairs = rule.light_pairs;
	block.heavy_pairs = rule.heavy_pairs;
	block.off_grid = offGridBounds(grid_x, grid_y, scene.compact_box_mult);
	block.last_x = (float)(W - 1);
	block.last_y = (float)(H - 1);
	block.depth_scale = cams.depth_scale;
	block.compact_box_mult = scene.compact_box_mult;
	block.background_x = image.background[0];
	block.background_y = image.background[1];
	block.background_z = image.background[2];
	for (int v = 0; v < cams.B; ++v)
	{
		igs::View& view = block.cams[v];
		const int row = cams.image_indices.index[v];
		const float* const campos = cams.campos + 3 * row;
		std::memcpy(view.view, cams.viewmatrix + 16 * row, sizeof(view.view));
		view.campos_x = campos[0];
		view.campos_y = campos[1];
		view.campos_z = campos[2];
		const ViewIntrinsics cam = view.intrinsics = viewIntrinsics(W, H, cams.tan_fovx[v], cams.tan_fovy[v]);
		const OffGridBounds& edge = block.off_grid;
		view.limits_x = axisLimits(edge.grid_max_x, imageCentre(W), cam.focal_x, cam.limx, edge.tmax_rotation);
		view.limits_y = axisLimits(edge.grid_max_y, imageCentre(H), cam.focal_y, cam.limy, edge.tmax_rotation);
	}
}

namespace
{
constexpr uint32_t kLargeSplatGroupsPerProcessor = 32;

void recordTilePlaces(VkCommandBuffer cmd, const ForwardScratch& scratch, uint32_t k, uint32_t num_tiles)
{
	scratch.run(cmd, "place_tiles", k, igs::blocksFor(num_tiles, kPlanChunk));
}

void recordLongTileSorts(VkCommandBuffer cmd, const ForwardScratch& scratch, uint32_t k)
{
	scratch.runIndirect(cmd, sortKernel(scratch.g, "sort_long_tiles"), k, igs::TS_IND_LONG);
}

void recordTileSorts(VkCommandBuffer cmd, const ForwardScratch& scratch, uint32_t k, uint32_t num_tiles)
{
	scratch.run(cmd, sortKernel(scratch.g, "sort_tiles"), k, num_tiles);
}

void recordBucketOffsets(VkCommandBuffer cmd, const ForwardScratch& scratch, uint32_t k, uint32_t num_tiles)
{
	scratch.run(cmd, "count_tile_buckets", k, igs::blocksFor(num_tiles, kPlanChunk));
}

void recordTileSchedule(VkCommandBuffer cmd, const ForwardScratch& scratch, uint32_t k, uint32_t num_tiles)
{
	scratch.run(cmd, "tile_schedule_scatter", k, igs::blocksFor(num_tiles, kLengthBins));
}

void renderTiles(const ForwardScratch& scratch, const RenderNames& render, uint32_t num_tiles, uint32_t k,
	VkCommandBuffer cmd)
{
	scratch.runIndirect(cmd, render.split, k, igs::TS_IND_PARTS);
	scratch.run(cmd, render.tiles, k, num_tiles);
	Stream::barrier(cmd);
}
}

void Rasterizer::forward(const ForwardScratch& scratch, const igs::Iteration& block, const uint32_t k,
	const VkCommandBuffer cmd, const VkCommandBuffer tiles_cmd, const FORWARD::Variant variant)
{
	const uint32_t num_tiles = block.views * block.grid_x * block.grid_y;
	scratch.run(cmd, preprocessKernel(scratch.g, FORWARD::storesTraining(variant)), k,
		block.views * igs::blocksFor(block.P, kPreprocessThreads));
	Stream::barrier(cmd);
	scratch.run(cmd, "walk_large_splats", k,
		std::min(kLargeSplatGroupsPerProcessor * scratch.g.multiprocessor_count, block.large_cap));
	Stream::barrier(cmd);
	recordTilePlaces(cmd, scratch, k, num_tiles);
	Stream::argumentBarrier(cmd);
	scratch.runIndirect(cmd, "place_spilled_pairs", k, igs::TS_IND_SPILL);
	Stream::barrier(cmd);
	recordLongTileSorts(cmd, scratch, k);
	recordTileSorts(cmd, scratch, k, num_tiles);
	recordTileSchedule(cmd, scratch, k, num_tiles);
	recordBucketOffsets(cmd, scratch, k, num_tiles);
	Stream::argumentBarrier(cmd);
	if (!FORWARD::storesTraining(variant))
		recordClearCounts(tiles_cmd, scratch, k, num_tiles);
	renderTiles(scratch, renderKernel(variant), num_tiles, k, tiles_cmd);
}

void Rasterizer::backward(const ForwardScratch& scratch, uint32_t freq_transmittance_gate, igs::Iteration& block,
	const uint32_t k, const VkCommandBuffer cmd)
{
	block.freq_transmittance_gate = freq_transmittance_gate;
	scratch.runIndirect(cmd, "zero_visible_projected_grads", k, igs::TS_IND_CLEAR);
	Stream::argumentBarrier(cmd);
	scratch.runIndirect(cmd, backwardKernel(scratch.g, renderVariant(block.flags & igs::FLAG_ABS_GRAD,
		block.flags & igs::FLAG_FREQ_STATS)), k, igs::TS_IND_BACKWARD);
	Stream::barrier(cmd);
	scratch.run(cmd, stepKernel(scratch.g, block.views), k,
		igs::blocksFor(block.P, scratch.g.subgroup == 32 ? igs::kRecordThreads : kExponentBlockGaussians));
	recordClearCounts(cmd, scratch, k, block.views * block.grid_x * block.grid_y);
	Stream::barrier(cmd);
}

void computeBlockBounds(const ForwardScratch& scratch, const uint32_t P, const uint32_t k, VkCommandBuffer cmd)
{
	scratch.run(cmd, "block_bounds", k, igs::blocksFor(P, kExponentBlockGaussians));
}

void computeBlockBounds(ForwardScratch& scratch, const std::shared_ptr<StorageTensors>& tensors)
{
	scratch.stream.synchronize();
	const uint32_t P = tensors->P;
	scratch.extent.training = false;
	scratch.reserveGaussians(P);
	if (scratch.tensors != tensors || scratch.bound_version != tensors->version)
	{
		scratch.render_variant.reset();
		scratch.tensors = tensors;
		scratch.programs.add("block_bounds");
		scratch.bindBuffers();
	}
	scratch.slot(kRenderSlot) = {.P = P};
	scratch.stream.once([&](VkCommandBuffer cmd) { computeBlockBounds(scratch, P, kRenderSlot, cmd); });
}

void prepareRender(ForwardScratch& scratch, const Frame& frame, const FORWARD::Variant variant)
{
	Extent extent = scratch.extent;
	extent.cover(frame);
	const bool bound = scratch.render_variant == variant && extent.tiles == scratch.extent.tiles;
	scratch.render_variant.reset();
	if (bound)
		return;
	scratch.stream.synchronize();
	scratch.reserveFrames(extent);
	prewarmForward(scratch.programs, variant);
	scratch.rooms = scratch.leastRooms(scratch.tensors->P, frame.tiles);
	scratch.reserveRooms();
	scratch.bindBuffers();
	scratch.stream.once([&](VkCommandBuffer cmd) { recordClearCounts(cmd, scratch, kRenderSlot, extent.tiles); });
}

VkCommandBuffer recordFrame(ForwardScratch& scratch, RecordedFrame& frame, const uint32_t k,
	const igs::Iteration& block, const FORWARD::Variant variant)
{
	VkCommandBuffer& list = frame.list;
	const decltype(frame.key) key = {scratch.bindings_version, (uint32_t)scratch.tensors->live, block.P, block.W,
		block.H};
	if (frame.key != key)
	{
		frame.key = {};
		if (!list)
			list = makeCommands(scratch.g, scratch.g.pool);
		beginCommands(list);
		if (frame.tiles)
			beginCommands(frame.tiles);
		Rasterizer::forward(scratch, block, k, list, frame.tiles ? frame.tiles : list, variant);
		if (frame.tiles)
		{
			Stream::hostBarrier(list);
			Stream::hostBarrier(frame.tiles);
			VK_CHECK(vkEndCommandBuffer(frame.tiles));
		}
		VK_CHECK(vkEndCommandBuffer(list));
		frame.key = key;
	}
	scratch.slot(k) = block;
	return list;
}

// Returns the counts of the draw as soon as they are known: the GPU still draws the tiles.
static const igs::ReadbackSlot& renderDraw(ForwardScratch& scratch, igs::Iteration& block,
	const FORWARD::Variant variant)
{
	const uint32_t current = scratch.next_frame;
	scratch.next_frame = 1 - current;
	RecordedFrame& frame = scratch.frames[current];
	if (!frame.tiles)
		frame.tiles = makeCommands(scratch.g, scratch.g.pool);
	const uint32_t k = kRenderSlot + 1 + current;
	block.pair_slot = k;
	const VkCommandBuffer parts[] = {recordFrame(scratch, frame, k, block, variant), frame.tiles};
	scratch.stream.waitFor(scratch.stream.send(parts) - 1);
	return scratch.pairCount(k);
}

void Rasterizer::forwardRender(ForwardScratch& scratch, const Cameras& cams, const GaussianInputs& scene,
	const ImageSettings& image, const Buffer& out_color, const FORWARD::Variant variant)
{
	const Frame frame = frameOf(image.width, image.height, (uint32_t)cams.B);
	prepareRender(scratch, frame, variant);
	igs::Iteration block;
	do
	{
		scratch.growRooms(scratch.leastRooms(scene.P, frame.tiles));
		block = {};
		describe(scratch, cams, scene, image, block);
		igs::setAddress(block.cams[0].gt_lo, block.cams[0].gt_hi, out_color.address);
	}
	while (scratch.consumeDraw(renderDraw(scratch, block, variant), frame, block.P));
	scratch.render_variant = variant;
}
}
