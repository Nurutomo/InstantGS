#include "training/images.h"
#include <algorithm>
#include <map>
#include <mutex>
#include "scene.h"
#include "training/gt_downscale.h"

namespace instantgs {

using ImageSize = std::pair<int, int>;

struct Downscale
{
	const Gpu& g;
	const DownscalePlan plan;
	const SharedBuffer windows, weights;

	Downscale(const Gpu& g, ImageSize in, ImageSize out)
		: g(g), plan(downscalePlan(in.first, in.second, out.first, out.second)), windows(table(plan.windows)),
		weights(table(plan.weights)) {}

	template <class T>
	SharedBuffer table(const std::vector<T>& values) const
	{
		const auto table = sharedBuffer(g, sizeof(T) * values.size());
		upload(*table, values.data(), sizeof(T) * values.size());
		return table;
	}
	void launch(VkCommandBuffer cmd, const Programs& programs, size_t k, const Buffer& from, const Buffer& to) const
	{
		programs.slot<igs::DownscaleArgs>(k) =
			{from.address, to.address, windows->address, weights->address, plan.sizes};
		programs.run(cmd, "gt_downscale", 0, k,
			Groups{igs::blocksFor(plan.sizes.out_w, kDownscaleTileW),
				igs::blocksFor(plan.sizes.out_h, plan.sizes.tile_h), 3});
	}
};

struct CameraUpload
{
	at::Tensor source;
	DeviceImage full;
	std::vector<std::pair<const Downscale*, size_t>> smaller;
};

std::vector<DeviceImage> uploadTargets(const std::vector<Camera>& cameras)
{
	const Gpu& g = currentGpu();
	std::vector<DeviceImage> targets;
	std::map<std::pair<ImageSize, ImageSize>, Downscale> downscales;
	Programs programs(g, sizeof(igs::DownscaleArgs), cameras.size());
	programs.add("gt_downscale");
	programs.bind(0, [](const std::string& name) -> const Buffer& { throw std::out_of_range(name); });
	std::map<int64_t, CameraUpload> drawn;
	for (const Camera& camera : cameras)
	{
		const at::Tensor& full = camera.full_image;
		const ImageSize in = {(int)full.size(1), (int)full.size(2)}, out = {camera.image_height, camera.image_width};
		const VkDeviceSize bytes = 3ull * out.first * out.second;
		CameraUpload& upload = drawn[camera.uid];
		upload.source = full;
		if (in == out && !upload.full)
			upload.full = sharedBuffer(g, bytes);
		else if (in != out)
			upload.smaller.push_back({&downscales.try_emplace({in, out}, g, in, out).first->second, targets.size()});
		targets.push_back(in == out ? upload.full : sharedBuffer(g, bytes));
	}

	std::vector<CameraUpload> uploads;
	VkDeviceSize largest = 0, undrawn = 0;
	for (auto& [uid, upload] : drawn)
	{
		largest = std::max(largest, upload.source.nbytes());
		undrawn = std::max(undrawn, upload.full ? 0 : upload.source.nbytes());
		uploads.push_back(std::move(upload));
	}
	struct Worker
	{
		DeviceImage full;  // For the cameras whose full image no batch draws.
		Stream stream{currentGpu()};
	} workers[4];  // More threads slow the copies: the bus is the limit.
	for (Worker& worker : workers)
		worker.full = sharedBuffer(g, undrawn);
	std::mutex recording;
	const auto copy = [&](size_t k, const Buffer& host, size_t w) {
		const auto& [source, full, smaller] = uploads[k];
		std::memcpy(host.mapped, source.data_ptr(), source.nbytes());
		workers[w].stream.sleepFor(workers[w].stream.submitted);
		return std::vector<Transfers::Copy>{
			{host.buffer, (full ? full : workers[w].full)->buffer, {0, 0, source.nbytes()}}};
	};
	const auto make_smaller = [&](size_t k, const Buffer&, size_t w) {
		const auto& [source, full, smaller] = uploads[k];
		if (smaller.empty())
			return;
		const std::lock_guard lock(recording);
		Stream& stream = workers[w].stream;
		stream.submit(stream.commands, [&, &full = full, &smaller = smaller](VkCommandBuffer cmd) {
			for (const auto& [downscale, target] : smaller)
				downscale->launch(cmd, programs, target, full ? *full : *workers[w].full, *targets[target]);
		});
	};
	Transfers(g, std::size(workers)).run(uploads.size(), largest, copy, make_smaller);
	for (Worker& worker : workers)
		worker.stream.synchronize();
	return targets;
}

}
