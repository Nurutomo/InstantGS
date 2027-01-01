#include "rasterizer/rasterizer.h"
#include <algorithm>
#include <cstring>

namespace instantgs {

void Extent::cover(const Frame& frame)
{
	tiles = std::max<uint64_t>(tiles, frame.tiles);
	pixels = std::max<uint64_t>(pixels, drawPixels(frame.views, frame.W, frame.H));
	views = std::max(views, frame.views);
}

ForwardScratch::ForwardScratch(std::shared_ptr<StorageTensors> tensors)
	: g(currentGpu()), stream(currentStream()), tensors(std::move(tensors)),
		programs(g, sizeof(igs::Iteration), igs::kRing + 1)
{
	history = makeBuffer(g, sizeof(igs::ReadbackSlot) * igs::kRing);
	std::memset(history.mapped, 0, history.size);
}

ForwardScratch::~ForwardScratch()
{
	stream.waitIdle();
	release();
	freeBuffer(g, history);
	for (const RecordedFrame& frame : frames)
		for (const VkCommandBuffer commands : {frame.list, frame.tiles})
			if (commands)
				vkFreeCommandBuffers(g.device, g.pool, 1, &commands);
}

void ForwardScratch::release()
{
	for (auto& b : buffers)
		deviceHeap().give(g, b.second);
	buffers.clear();
}

bool ReserveStateBufferCUDA(Buffer& buffer, VkDeviceSize bytes, bool compressible)
{
	if (buffer.buffer && buffer.size >= bytes)
		return false;
	deviceHeap().give(currentGpu(), buffer);
	buffer = deviceHeap().make(currentGpu(), bytes, compressible);
	return true;
}

bool ForwardScratch::ReserveStateBufferCUDA(const std::string& name, VkDeviceSize bytes)
{
	return instantgs::ReserveStateBufferCUDA(buffers[name], bytes, name == "projected_grads");
}

const Buffer& StorageTensors::find(std::string name, int copy) const
{
	if (const size_t end = name.rfind("_out"); end != std::string::npos)
	{
		name.resize(end);
		copy = 1 - copy;
	}
	for (int slot = 0; slot < STORAGE::kStorageTensorCount; ++slot)
		if (copies[copy][STORAGE::kPosOpacity] && name == STORAGE::kStorageTensors[slot].name)
			// No kernel reads or writes a tensor that is not kept, but its binding needs a buffer.
			return *(copies[copy][slot] ? copies[copy][slot] : copies[copy][STORAGE::kPosOpacity]);
	throw std::out_of_range(name);
}

const Buffer& ForwardScratch::buffer(const std::string& name, int copy) const
{
	if (name == "history")
		return history;
	if (name == "draw_fault")
		return stream.draw_fault;
	const auto found = buffers.find(name);
	return found == buffers.end() ? tensors->find(name, copy) : found->second;
}

void ForwardScratch::reserveFrames(const Extent& needed)
{
	extent = needed;
	const uint64_t tiles = extent.tiles, pixels = extent.pixels;
	ReserveStateBufferCUDA("status", 4 * igs::TS_WORDS);
	ReserveStateBufferCUDA("overflow_flag", 4);
	ReserveStateBufferCUDA("entropy_reciprocals", 4 * kMaxBatchViews);
	for (const char* name : {"tile_count", "deep_first", "bucket_offsets"})
		ReserveStateBufferCUDA(name, 4 * tiles);
	ReserveStateBufferCUDA("ranges", 8 * tiles);
	ReserveStateBufferCUDA("tile_order", 4 * tiles);
	ReserveStateBufferCUDA("plan_sums", 4 * chunkAt(igs::blocksFor((uint32_t)tiles, kPlanChunk)));
	const uint64_t split_parts = tileSplitPartCapacity(kTileSplitPairsCoefficient * g.multiprocessor_count);
	ReserveStateBufferCUDA("tile_split_list", 8 * split_parts);
	ReserveStateBufferCUDA("tile_split_local_T", 2 * BLOCK_SIZE * split_parts);
	ReserveStateBufferCUDA("tile_split_exit", 8 * BLOCK_SIZE * split_parts);
	ReserveStateBufferCUDA("tile_split_last", 4 * BLOCK_SIZE * split_parts);
	if (extent.training)
	{
		ReserveStateBufferCUDA("n_contrib", 4 * pixels);
		for (const char* name : {"image", "dL_dpixels_px2"})
			ReserveStateBufferCUDA(name, 6 * pixels);
		ReserveStateBufferCUDA("ema_residual", 16);
	}
}

void ForwardScratch::reserveGaussians(int64_t capacity)
{
	const uint64_t words = visibilityWords((int)capacity);
	if (ReserveStateBufferCUDA("block_bounds", 16 * words))
		bound_version = 0;
	if (!extent.training)
		return;
	ReserveStateBufferCUDA("visibility_slots", 8 * extent.views * words);
	ReserveStateBufferCUDA("clamped_bits", 12 * extent.views * words);
}

bool ForwardScratch::reserveRooms()
{
	const uint64_t splats = rooms.splat_cap, buckets = rooms.bucket_cap, tiles = extent.tiles, cap = rooms.pair_cap;
	std::map<std::string, VkDeviceSize> bytes = {{"means2D_conic_opacity", 16 * splats}, {"rgb_opacity", 8 * splats},
		{"large_splat_list", 16 * largeSplatCapacity(cap)}, {"point_list", 4 * cap},
		{"pairs", 8 * (std::max<uint64_t>(tileCap(1), tiles * kLeastTileCap) + cap / kPairsPerSpilled)},
		{"long_tiles", 4 * longTileCapacity(cap, tiles)}};
	if (extent.training)
	{
		bytes["pairs"] = std::max<VkDeviceSize>(bytes["pairs"], 8 * BLOCK_SIZE * buckets);
		bytes["projected_grads"] =
			4 * gradWords(splats, opacityStride(true, tensors->copies[0][STORAGE::kFreqStats] != nullptr));
		bytes["live_buckets"] = 8 * (buckets + kPartialBins * tiles);
	}
	for (auto b = bytes.begin(); b != bytes.end();)
	{
		const Buffer& room = buffers[b->first];
		b = room.buffer && room.size >= b->second ? bytes.erase(b) : std::next(b);
	}
	if (bytes.empty())
		return false;
	// A draw leaves nothing in them: those that grow give their memory back first, so that the larger ones fit into it.
	for (const auto& [name, size] : bytes)
		deviceHeap().give(g, buffers[name]);
	for (const auto& [name, size] : bytes)
		ReserveStateBufferCUDA(name, size);
	return true;
}

void ForwardScratch::bindBuffers()
{
	static_assert(sizeof(igs::float4) <= kPairsPerSpilled * sizeof(uint32_t),
		"the spilled pairs share the sorted list");
	bound_version = tensors->version;
	++bindings_version;
	for (int copy = 0; copy < 2; ++copy)
		if (tensors->copies[copy][STORAGE::kPosOpacity])
			programs.bind(copy, [&](const std::string& name) -> const Buffer& {
				// A draw sorts its pairs before it writes bucket states, and places the spilled ones before it sorts.
				return buffer(name == "sampled_T_ar" ? "pairs" : name == "spill" ? "point_list"
					: name == "grad_words" ? "projected_grads" : name, copy);
			});
}

}
