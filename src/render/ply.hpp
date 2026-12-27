#ifndef INSTANTGS_PLY_HPP
#define INSTANTGS_PLY_HPP

#include "common.hpp"

#include <array>
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

struct gaussian {
    vec3 position;
    vec3 color;
    vec3 scale;
    quat rotation;
    float opacity;
};

// SH-rest is stored raw so a checkpoint round-trips: 45 int8 codes per Gaussian plus
// one int8 power-of-two exponent per coefficient for each block of 32 Gaussians.
struct gaussian_cloud {
    std::vector<gaussian> items;
    std::vector<std::array<std::int8_t, 45>> sh_rest;
    std::vector<std::array<std::int8_t, 45>> sh_rest_exponent;
    std::vector<std::array<float, 3>> raw_dc;
    std::vector<float> raw_opacity;
    std::vector<std::array<float, 3>> raw_scale;
    std::vector<std::array<float, 4>> raw_rotation;
};

// Loads binary little-endian Gaussian PLY checkpoints. Returns true on success.
bool ply_load_gaussians(const std::string &path, gaussian_cloud &out, std::string &error);
// Writes a compatible binary little-endian PLY, preserving SH-rest int8 payloads.
bool ply_save_gaussians(const std::string &path, const gaussian_cloud &cloud,
                        std::string &error);
// View-dependent SH color using the quantized rest payload. Falls back to DC color
// when the cloud has no SH-rest data or sh_degree is 0.
vec3 gaussian_sh_color(const gaussian_cloud &cloud, std::size_t index, vec3 camera_position,
                       int sh_degree = 3);

#endif
