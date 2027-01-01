#pragma once

#include <algorithm>
#include <cstdint>
#include "common/capacity.h"
#include "common/cuda.h"
#include "rasterizer/kernels.h"

namespace pair_capacity
{
struct PairCountTracker : CapacityTracker
{
	static constexpr int kSlots = 64;

	struct MappedSlots
	{
		uint2 counts[kSlots];
		unsigned int ready[kSlots];
	};
	MappedSlots* mapped = nullptr;
	struct Slot
	{
		int64_t call;  // -1 outside a training.
		cudaStream_t stream;
		unsigned int cap, splat_cap;
		double items, splats;
		bool overflowed;
	};
	Slot slots[kSlots] = {};
	int64_t head = 0, tail = 0;

	CapacityTracker visible{1.0};
	unsigned int cap_run = 0, splat_cap_run = 0;

	PairCountTracker() : CapacityTracker{kFirstPairRatio}
	{
		requireCuda(cudaHostAlloc(reinterpret_cast<void**>(&mapped), sizeof(MappedSlots), cudaHostAllocMapped),
			"pair count slot allocation");
		*mapped = {};
	}
	PairCountTracker(const PairCountTracker&) = delete;
	PairCountTracker& operator=(const PairCountTracker&) = delete;
	~PairCountTracker()
	{
		cudaDeviceSynchronize();  // A readback may still write its slot.
		cudaFreeHost(mapped);
	}

	bool tailReady() const
	{
		return *reinterpret_cast<volatile unsigned int*>(mapped->ready + tail % kSlots) == (unsigned int)(tail + 1);
	}
	void consumeTail()
	{
		Slot& slot = slots[tail % kSlots];
		waitForMappedWord(slot.stream, mapped->ready + tail % kSlots, (unsigned int)(tail + 1), "pair count readback");
		const auto [count, splats] = mapped->counts[tail++ % kSlots];
		checkPairs(count);
		slot.overflowed = count > slot.cap || splats > slot.splat_cap;
		note(count, slot.items);
		visible.note(splats, slot.splats);
	}
	void poll()
	{
		while (tail < head && slots[tail % kSlots].call < 0 && tailReady())
			consumeTail();
	}
	unsigned int planCapacity(int P, int tiles)
	{
		poll();
		return cap_run = pairRoom(cap_run, *this, P, tiles);
	}
	unsigned int planSplats(int splats)
	{
		poll();
		return splat_cap_run = splatRoom(splat_cap_run, visible, splats);
	}
	int claimReadback(unsigned int cap, unsigned int splat_cap, double items, double splats, cudaStream_t stream,
		ReadbackSlot& rb, unsigned int* overflow_flag, int64_t call)
	{
		const int slot = (int)(head % kSlots);
		if (head - tail == kSlots)
			consumeTail();
		rb = {mapped->counts + slot, mapped->ready + slot, (unsigned int)(head + 1), overflow_flag};
		slots[slot] = {call, stream, cap, splat_cap, items, splats, false};
		return (int)head++;
	}
	bool consumeDraw(int64_t idx)
	{
		while (tail <= idx)
			consumeTail();
		return slots[idx % kSlots].overflowed;
	}
};

struct PairReplayState
{
	int64_t detectTrainingOverflow(int64_t upto, cudaStream_t stream);
	void clearPairOverflow(cudaStream_t stream);
	void throwIfOverflowed(int64_t upto, cudaStream_t stream);

	PairCountTracker pairs;
	unsigned int* overflow_flag = nullptr;
	int zeroed_tiles = 0;  // 0 after a growth: new memory is not clear.
};
}
