#pragma once

#include "vulkan_forward.hpp"

#include <cstdint>
#include <vector>

namespace instantgs {

// CPU mirror of the upstream compact-box walk, used to check GPU binning candidates.
std::vector<std::uint32_t> reference_tile_candidates(const std::vector<ForwardGaussian> &splats,
                                                     std::uint32_t width, std::uint32_t height,
                                                     float compact_box_mult);

} // namespace instantgs
