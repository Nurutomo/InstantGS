#pragma once
#include <algorithm>
#include <atomic>
#include <exception>
#include <thread>
#include <vector>

namespace instantgs {

template <class Body>
inline void parallelFor(size_t count, size_t grain, const Body& body)
{
	const size_t chunks = (count + grain - 1) / grain;
	const size_t workers = std::min<size_t>(chunks, std::max(1u, std::thread::hardware_concurrency()));
	std::atomic<size_t> next{0};
	std::vector<std::exception_ptr> errors(workers);
	const auto work = [&](size_t worker) {
		try
		{
			for (size_t c; (c = next.fetch_add(1)) < chunks;)
				body(c * grain, std::min(count, (c + 1) * grain));
		}
		catch (...)
		{
			errors[worker] = std::current_exception();
		}
	};
	std::vector<std::thread> threads;
	for (size_t t = 1; t < workers; ++t)
		threads.emplace_back(work, t);
	if (workers)
		work(0);
	for (auto& t : threads)
		t.join();
	for (const auto& error : errors)
		if (error)
			std::rethrow_exception(error);
}

}
