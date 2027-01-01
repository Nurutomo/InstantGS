#pragma once
#include <ATen/core/Tensor.h>
#include <cstdint>
#include <vector>
#include "common/launch_graph.h"
#include "rasterizer/buffers.h"
#include "scene.h"

namespace instantgs {
struct TrainingCameraBatch;

struct RasterBuffers : ForwardScratch
{
	explicit RasterBuffers(const TrainingStorage& storage);
	void reserve(const std::vector<CameraDraw>& draws, const TrainingStorage& storage);
	void release();

	at::Tensor projected_grads, color, gradient, entropy_reciprocals, ema_residual, overflow_flag;
};
}

// The buffers may move before a call runs again: each forward sets `drawn` and `grads`, which point into them.
struct TrainingCall
{
	int64_t iteration;
	const instantgs::TrainingCameraBatch* batch;
	bool clears_block_bounds;
	CudaRasterizer::Rasterizer::ForwardResult drawn{};
	ProjectedGrads grads{};
};

struct Execution
{
	Execution() = default;
	~Execution();
	Execution(const Execution&) = delete;
	Execution& operator=(const Execution&) = delete;

	launch_graph::List list;
	int64_t completed = 0;
	launch_graph::Graph graph;
};

unsigned int leavesBefore(const launch_graph::List& list, int first);
