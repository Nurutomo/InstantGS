#pragma once
#include <array>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include "common/capacity.h"
#include "common/contract.h"
#include "common/formats.h"
#include "common/programs.h"
#include "rasterizer/draw.h"
#include "rasterizer/kernels.h"
#include "rasterizer/pairs.h"
#include "training/storage/tensors.h"

namespace instantgs {

constexpr uint32_t kEmaSlot = igs::kRing;

struct Extent
{
	uint64_t tiles = 0, pixels = 0;
	uint32_t views = 0;
	bool training = true;
	void cover(const Frame& frame);
};

struct StorageTensors
{
	std::array<SharedBuffer, STORAGE::kStorageTensorCount> copies[2];  // One that is not kept is null.
	int live = 0;
	uint32_t P = 0;
	uint32_t version = 1;  // Raise it after replacing a buffer: what has bound an older one binds again.

	const Buffer& find(std::string name, int copy) const;  // NAME_out is of the other copy.
};

bool ReserveStateBufferCUDA(Buffer& buffer, VkDeviceSize bytes, bool compressible = false);

struct RecordedFrame
{
	std::array<uint32_t, 5> key = {};
	VkCommandBuffer list = VK_NULL_HANDLE;
	VkCommandBuffer tiles = VK_NULL_HANDLE;  // Set: the tiles are drawn in it, and `list` ends with the counts.
};

struct GaussianParameters;

struct ForwardScratch
{
	explicit ForwardScratch(std::shared_ptr<StorageTensors> tensors);
	explicit ForwardScratch(const GaussianParameters& parameters);
	~ForwardScratch();
	ForwardScratch(const ForwardScratch&) = delete;
	ForwardScratch& operator=(const ForwardScratch&) = delete;

	const Gpu& g;
	Stream& stream;
	std::shared_ptr<StorageTensors> tensors;
	std::map<std::string, Buffer> buffers;
	Programs programs;
	Buffer history;
	RecordedFrame frames[2];
	uint32_t next_frame = 0;
	std::optional<FORWARD::Variant> render_variant;
	uint32_t bound_version = 0;  // StorageTensors::version at bindBuffers; 0: a buffer was replaced since.
	uint32_t bindings_version = 0;
	Extent extent;
	Rooms rooms;
	CapacityTracker pairs{kFirstPairRatio}, visible{1.0};

	igs::Iteration& slot(uint32_t k) const { return programs.slot<igs::Iteration>(k); }
	const igs::ReadbackSlot& pairCount(uint32_t k) const { return ((const igs::ReadbackSlot*)history.mapped)[k]; }

	bool ReserveStateBufferCUDA(const std::string& name, VkDeviceSize bytes);
	const Buffer& buffer(const std::string& name, int copy) const;
	void reserveFrames(const Extent& needed);
	void reserveGaussians(int64_t capacity);
	bool reserveRooms();
	void bindBuffers();
	void release();

	void run(VkCommandBuffer cmd, const std::string& name, uint32_t k, uint32_t groups) const
	{
		programs.run(cmd, name, tensors->live, k, groups);
	}
	void runIndirect(VkCommandBuffer cmd, const std::string& name, uint32_t k, uint32_t word) const
	{
		programs.runIndirect(cmd, name, tensors->live, k, buffers.at("status"), word);
	}

	Rooms leastRooms(double splats, uint32_t tiles, double pair_splats = 0.0) const;
	uint32_t tileCap(uint32_t tiles) const;
	bool consumeDraw(const igs::ReadbackSlot& count, const Frame& frame, uint32_t gaussian_count);
	void growRooms(const Rooms& least);
	void clearPairOverflow();
};

}
