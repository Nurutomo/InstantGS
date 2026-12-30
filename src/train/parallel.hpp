#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <future>
#include <thread>
#include <vector>

namespace instantgs {

// Returns the configured CPU worker count from INSTANTGS_CPU_WORKERS if set
// to a positive integer, otherwise defaults to the system's logical core count.
inline std::size_t cpu_worker_count() {
    static const std::size_t resolved = []() -> std::size_t {
        if (const char *env = std::getenv("INSTANTGS_CPU_WORKERS")) {
            char *end = nullptr;
            const long parsed = std::strtol(env, &end, 10);
            if (end != env && *end == '\0' && parsed >= 1)
                return static_cast<std::size_t>(parsed);
        }
        return std::max<std::size_t>(1, std::thread::hardware_concurrency());
    }();
    return resolved;
}

// Runs independent index ranges across up to cpu_worker_count() workers;
// the caller joins all workers before returning.
template <typename Fn>
void parallel_ranges(std::size_t count, Fn &&fn, bool enabled = true) {
    const std::size_t configured = cpu_worker_count();
    const std::size_t workers = enabled && count >= 8192
        ? std::min(configured, count / 4096) : 1;
    if (workers <= 1) {
        fn(std::size_t(0), count);
        return;
    }
    std::vector<std::future<void>> jobs;
    jobs.reserve(workers - 1);
    const std::size_t chunk = (count + workers - 1) / workers;
    for (std::size_t worker = 1; worker < workers; ++worker) {
        const std::size_t begin = std::min(count, worker * chunk);
        const std::size_t end = std::min(count, begin + chunk);
        if (begin >= end) break;
        jobs.push_back(std::async(std::launch::async, [&fn, begin, end] { fn(begin, end); }));
    }
    fn(std::size_t(0), std::min(count, chunk));
    for (auto &job : jobs) job.get();
}

} // namespace instantgs