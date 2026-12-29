#pragma once

#include <cstdio>
#include <string_view>

namespace instantgs {

enum class Backend { Default, Cpu, Vulkan };

inline bool parse_backend(std::string_view value, Backend &backend) {
    if (value == "cpu") backend = Backend::Cpu;
    else if (value == "vulkan") backend = Backend::Vulkan;
    else {
        std::fprintf(stderr, "Invalid --backend: expected cpu or vulkan\n");
        return false;
    }
    return true;
}

} // namespace instantgs
