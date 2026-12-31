#pragma once
#include <ATen/core/Tensor.h>
#include <cstdint>
#include <deque>
#include <vector>
#include "rasterizer/buffers.h"
#include "scene.h"

using instantgs::ForwardScratch;

namespace instantgs {
struct TrainingCameraBatch;
struct TrainingState;
struct TrainingStorage;

struct RasterBuffers : ForwardScratch
{
	explicit RasterBuffers(const TrainingStorage& storage);
	void reserve(const std::vector<CameraDraw>& draws, const TrainingStorage& storage);
};
}

// The card idles briefly between submissions, so each holds several calls. One runs while the host records the next.
constexpr size_t kSubmit = 8, kInFlight = 2;
static_assert(igs::kRing > kSubmit * kInFlight, "slots of the calls that may run again and of the new one");

struct Submission
{
	VkCommandBuffer list = VK_NULL_HANDLE;
	std::vector<int64_t> calls;
	size_t max_calls = 0;
	uint64_t sent = 0;
};

struct TrainingCall
{
	int64_t iteration;
	const instantgs::TrainingCameraBatch* batch;
	bool clears_block_bounds;
	igs::Iteration block;
};

struct Execution
{
	Execution();
	~Execution();
	Execution(const Execution&) = delete;
	Execution& operator=(const Execution&) = delete;

	Submission pending;
	std::deque<Submission> flying;
	std::vector<VkCommandBuffer> idle;
	int64_t completed = 0;
};

inline uint32_t ringSlot(const TrainingCall& call) { return call.block.pair_slot % igs::kRing; }

void openForDraw(instantgs::TrainingState& state, const TrainingCall& call, const instantgs::Frame& frame);
