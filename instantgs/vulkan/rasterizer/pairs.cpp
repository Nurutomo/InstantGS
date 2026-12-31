#include "rasterizer/buffers.h"
#include <algorithm>

namespace instantgs {

Rooms ForwardScratch::leastRooms(double splats, uint32_t tiles, double pair_splats) const
{
	const uint32_t pair_cap = pairRoom(rooms.pair_cap, pairs, std::max(splats, pair_splats), tiles);
	const uint32_t buckets = bucketCapacity(pair_cap, imageTileSplitRule(g.multiprocessor_count, tiles), tiles);
	return {.pair_cap = pair_cap,
		.splat_cap = splatRoom(rooms.splat_cap, visible, splats),
		.bucket_cap = std::max(rooms.bucket_cap, buckets)};
}

uint32_t ForwardScratch::tileCap(uint32_t tiles) const
{
	const uint64_t largest = g.max_storage_range / 8 - rooms.pair_cap / kPairsPerSpilled;
	return tileCapacity(std::min(kRoomsPerPlannedPair * rooms.pair_cap, (double)largest), tiles);
}

bool ForwardScratch::consumeDraw(const igs::ReadbackSlot& count, const Frame& frame, uint32_t gaussian_count)
{
	checkPairs(count.pairs);
	const double splats = (double)frame.views * gaussian_count, items = pairItems(splats, frame.tiles);
	visible.note(count.splats, splats);
	pairs.note(count.pairs, items);
	return count.overflow != 0u;
}

void ForwardScratch::growRooms(const Rooms& least)
{
	if (rooms == least)
		return;
	// Of the rooms an event uses the pairs alone: those of the splats grow while its gather runs.
	const bool splats_only =
		extent.training && least.pair_cap == rooms.pair_cap && least.bucket_cap == rooms.bucket_cap;
	if (!splats_only)
		stream.synchronize();
	rooms = least;
	if (reserveRooms())
	{
		tensors->version += !splats_only;
		bindBuffers();
	}
}

void ForwardScratch::clearPairOverflow()
{
	stream.once([&](VkCommandBuffer cmd) {
		for (const char* name : {"overflow_flag", "status", "tile_count", "plan_sums"})
			vkCmdFillBuffer(cmd, buffers.at(name).buffer, 0, VK_WHOLE_SIZE, 0);
	});
}

}
