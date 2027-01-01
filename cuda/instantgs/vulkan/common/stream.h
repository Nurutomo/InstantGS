#pragma once
#include <atomic>
#include <chrono>
#include <functional>
#include <mutex>
#include "common/memory.h"

namespace instantgs {

template <class Done>
inline void spinFor(Done&& done)
{
	const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
	while (!done() && std::chrono::steady_clock::now() < end) {}
}

inline VkCommandBuffer makeCommands(const Gpu& g, VkCommandPool pool)
{
	VkCommandBufferAllocateInfo info = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
	info.commandPool = pool;
	info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	info.commandBufferCount = 1;
	VkCommandBuffer commands;
	VK_CHECK(vkAllocateCommandBuffers(g.device, &info, &commands));
	return commands;
}

inline void beginCommands(VkCommandBuffer cmd, VkCommandBufferUsageFlags flags = 0)
{
	const VkCommandBufferBeginInfo info = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, flags};
	VK_CHECK(vkBeginCommandBuffer(cmd, &info));
}

struct Stream
{
	const Gpu& g;
	const VkQueue queue;
	VkSemaphore timeline = VK_NULL_HANDLE;
	uint64_t submitted = 0;
	inline static std::atomic<bool> stopped = false;
	inline static std::mutex mutex;  // One for all streams: two of them can have the same queue.
	VkCommandBuffer commands = VK_NULL_HANDLE;
	Buffer draw_fault;
	std::function<void()> finish_recorded;  // Training sends several steps at once and holds back the last ones.

	explicit Stream(const Gpu& gpu) : Stream(gpu, gpu.queue) { commands = makeCommands(gpu, gpu.pool); }
	Stream(const Gpu& gpu, VkQueue queue)
		: g(gpu), queue(queue), draw_fault(makeBuffer(gpu, 4, VK_MEMORY_PROPERTY_HOST_CACHED_BIT))
	{
		std::memset(draw_fault.mapped, 0, 4);
		VkSemaphoreTypeCreateInfo type = {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
		type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
		VkSemaphoreCreateInfo info = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
		info.pNext = &type;
		VK_CHECK(vkCreateSemaphore(g.device, &info, nullptr, &timeline));
	}
	~Stream()
	{
		waitIdle();
		vkFreeCommandBuffers(g.device, g.pool, 1, &commands);
		vkDestroySemaphore(g.device, timeline, nullptr);
		freeBuffer(g, draw_fault);
	}
	Stream(const Stream&) = delete;

	static void barrier(VkCommandBuffer cmd) { showWrites(cmd, kWorkStages, kWorkAccess); }
	static void argumentBarrier(VkCommandBuffer cmd)
	{
		showWrites(cmd, kWorkStages | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
			kWorkAccess | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
	}
	static void hostBarrier(VkCommandBuffer cmd)
	{
		showWrites(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	}
	static void showWrites(VkCommandBuffer cmd, VkPipelineStageFlags stages, VkAccessFlags access,
		VkPipelineStageFlags from = kWorkStages,
		VkAccessFlags writes = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT)
	{
		VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
		b.srcAccessMask = writes;
		b.dstAccessMask = access;
		vkCmdPipelineBarrier(cmd, from, stages, 0, 1, &b, 0, nullptr, 0, nullptr);
	}

	template <size_t N>
	uint64_t send(const VkCommandBuffer (&parts)[N])
	{
		const std::lock_guard lock(mutex);
		uint64_t ends[N];
		VkTimelineSemaphoreSubmitInfo values[N];
		VkSubmitInfo infos[N];
		for (size_t i = 0; i < N; ++i)
		{
			ends[i] = submitted + i + 1;
			values[i] = {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
			values[i].signalSemaphoreValueCount = 1;
			values[i].pSignalSemaphoreValues = &ends[i];
			infos[i] = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
			infos[i].pNext = &values[i];
			infos[i].commandBufferCount = 1;
			infos[i].pCommandBuffers = &parts[i];
			infos[i].signalSemaphoreCount = 1;
			infos[i].pSignalSemaphores = &timeline;
		}
		VK_CHECK(vkQueueSubmit(queue, N, infos, VK_NULL_HANDLE));
		return submitted += N;
	}

	void waitFor(uint64_t value)
	{
		spinFor([&]() {
			uint64_t now = 0;
			VK_CHECK(vkGetSemaphoreCounterValue(g.device, timeline, &now));
			return now >= value;
		});
		sleepFor(value);
		checkDraws();
	}

	// Ends after a minute: NVIDIA's driver 580 does not tell a waiting thread of a lost device.
	void sleepFor(uint64_t value)
	{
		constexpr uint64_t kSeconds = 60;
		VkSemaphoreWaitInfo wait = {VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
		wait.semaphoreCount = 1;
		wait.pSemaphores = &timeline;
		wait.pValues = &value;
		const VkResult result = vkWaitSemaphores(g.device, &wait, kSeconds * 1000 * 1000 * 1000);
		if (result != VK_SUCCESS)
			stopped = true;
		checkResult(result, "vkWaitSemaphores");
	}

	void synchronize()
	{
		if (finish_recorded)
			finish_recorded();
		waitFor(submitted);
	}

	void checkDraws() const
	{
		uint32_t& fault = *(uint32_t*)draw_fault.mapped;
		if (fault == 0)
			return;
		fault = 0;
		checkResult(VK_TIMEOUT, "render");
	}

	void waitIdle() const
	{
		const std::lock_guard lock(mutex);
		if (!stopped)
			vkDeviceWaitIdle(g.device);
	}

	template <class Record>
	uint64_t submit(VkCommandBuffer cmd, Record&& record)
	{
		beginCommands(cmd);
		argumentBarrier(cmd);
		record(cmd);
		barrier(cmd);
		hostBarrier(cmd);
		VK_CHECK(vkEndCommandBuffer(cmd));
		return send({cmd});
	}

	template <class Record>
	void once(Record&& record)
	{
		synchronize();
		waitFor(submit(commands, record));
	}

private:
	static constexpr VkPipelineStageFlags kWorkStages =
		VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
	static constexpr VkAccessFlags kWorkAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
		| VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
};

}
