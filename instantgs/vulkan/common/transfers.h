#pragma once
#include <atomic>
#include "common/programs.h"

namespace instantgs {

class Transfers
{
public:
	struct Copy
	{
		VkBuffer from, to;
		VkBufferCopy region;
	};
	static constexpr VkDeviceSize kBlock = 4ull << 20;
	static constexpr size_t kWorkers = 8;

	explicit Transfers(const Gpu& g, size_t count = kWorkers) : g(g), stream(g, g.copy_queue), workers(count)
	{
		for (Worker& w : workers)
		{
			w.pool = makePool(g, g.copy_family);
			w.commands = makeCommands(g, w.pool);
		}
	}
	~Transfers()
	{
		for (Worker& w : workers)
		{
			freeBuffer(g, w.host);
			vkDestroyCommandPool(g.device, w.pool, nullptr);
		}
	}

	template <class Fill, class Done>
	void run(size_t parts, VkDeviceSize bytes, const Fill& fill, const Done& done)
	{
		currentStream().synchronize();
		stream.sleepFor(stream.submitted);  // Behind an error a copy may still use the memory of its worker.
		std::atomic<size_t> next{0};
		parallelFor(std::min(parts, workers.size()), 1, [&](size_t worker, size_t) {
			Worker& w = workers[worker];
			for (size_t k; (k = next.fetch_add(1)) < parts;)
			{
				reserveHost(w, bytes);
				stream.sleepFor(send(w.commands, fill(k, w.host, worker)));
				done(k, w.host, worker);
			}
		});
	}
	static void nothing(size_t, const Buffer&, size_t) {}

private:
	struct Worker
	{
		Buffer host;
		VkCommandPool pool;
		VkCommandBuffer commands;
	};
	const Gpu& g;
	Stream stream;
	std::vector<Worker> workers;

	void reserveHost(Worker& w, VkDeviceSize bytes)
	{
		if (w.host.size >= bytes)
			return;
		if (w.host.buffer)
			freeBuffer(g, w.host);
		w.host = makeBuffer(g, bytes, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
	}

	uint64_t send(VkCommandBuffer cmd, const std::vector<Copy>& copies)
	{
		beginCommands(cmd);
		Stream::showWrites(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
			VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
			VK_ACCESS_MEMORY_WRITE_BIT);
		for (const Copy& c : copies)
			vkCmdCopyBuffer(cmd, c.from, c.to, 1, &c.region);
		Stream::showWrites(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
			VK_ACCESS_TRANSFER_WRITE_BIT);
		VK_CHECK(vkEndCommandBuffer(cmd));
		return stream.send({cmd});
	}
};

inline Transfers& currentTransfers()
{
	static Transfers* const transfers = new Transfers(currentGpu());
	return *transfers;
}

inline size_t copyParts(size_t bytes) { return (bytes + Transfers::kBlock - 1) / Transfers::kBlock; }

inline VkBufferCopy copyPart(size_t bytes, size_t k)
{
	const VkDeviceSize first = k * Transfers::kBlock;
	return {0, first, std::min<VkDeviceSize>(Transfers::kBlock, bytes - first)};
}

inline void upload(const Buffer& dst, const void* data, size_t bytes)
{
	const auto fill = [&](size_t k, const Buffer& host, size_t) {
		const VkBufferCopy region = copyPart(bytes, k);
		std::memcpy(host.mapped, (const char*)data + region.dstOffset, region.size);
		return std::vector<Transfers::Copy>{{host.buffer, dst.buffer, region}};
	};
	currentTransfers().run(copyParts(bytes), std::min<size_t>(bytes, Transfers::kBlock), fill, Transfers::nothing);
}

template <class T>
inline std::vector<T> download(const Buffer& src, size_t count)
{
	std::vector<T> out(count);
	const size_t bytes = count * sizeof(T);
	const auto copies = [&](size_t k, const Buffer& host, size_t) {
		const VkBufferCopy region = copyPart(bytes, k);
		return std::vector<Transfers::Copy>{{src.buffer, host.buffer, {region.dstOffset, 0, region.size}}};
	};
	const auto take = [&](size_t k, const Buffer& host, size_t) {
		const VkBufferCopy region = copyPart(bytes, k);
		std::memcpy((char*)out.data() + region.dstOffset, host.mapped, region.size);
	};
	currentTransfers().run(copyParts(bytes), std::min<size_t>(bytes, Transfers::kBlock), copies, take);
	return out;
}

}
