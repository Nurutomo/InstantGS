#pragma once

#include <algorithm>
#include <cstddef>
#include <future>
#include <thread>

namespace instantgs {

// Runs independent index ranges on up to eight workers; the caller joins before returning.
template <typename Fn>
void parallel_ranges(std::size_t count, Fn &&fn, bool enabled = true) {
    const unsigned hardware = std::max(1u, std::thread::hardware_concurrency());
    const std::size_t workers = enabled && count >= 8192
        ? std::min<std::size_t>(8, hardware) : 1;
    if (workers <= 1) {
        fn(std::size_t(0), count);
        return;
    }
    std::future<void> jobs[7];
    const std::size_t chunk = (count + workers - 1) / workers;
    for (std::size_t worker = 1; worker < workers; ++worker) {
        const std::size_t begin = std::min(count, worker * chunk);
        const std::size_t end = std::min(count, begin + chunk);
        jobs[worker - 1] = std::async(std::launch::async, [&fn, begin, end] { fn(begin, end); });
    }
    fn(std::size_t(0), std::min(count, chunk));
    for (std::size_t worker = 1; worker < workers; ++worker) jobs[worker - 1].get();
}

} // namespace instantgs
