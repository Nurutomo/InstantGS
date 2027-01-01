#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace instantgs {
class VulkanContext;
namespace sfm {
struct Feature {
    double x = 0, y = 0; // original pixel coordinates, first pixel center at (0.5,0.5)
    std::array<uint8_t, 3> color{};
    std::array<uint8_t, 128> descriptor{};
};
struct Frame {
    std::string name;
    std::vector<Feature> features;
    bool registered = false;
    std::array<double, 4> q{1,0,0,0}; // world-to-camera wxyz
    std::array<double, 3> t{};
};
struct Pair {
    int a, b; // zero-based frame indices
    std::vector<std::array<int, 2>> matches; // zero-based feature indices
};
struct Point {
    std::array<double, 3> xyz{};
    double error = 0; // mean reprojection error in pixels
    std::vector<std::array<int, 2>> track; // registered frame index, feature index
};
struct Scene {
    int width = 0, height = 0;
    double focal = 0; // zero means estimate
    std::vector<Frame> frames;
    std::vector<Pair> pairs;
    std::vector<Point> points;
};
// Throw std::runtime_error on failure. Frame names are relative to the image directory.
void extract_and_match(VulkanContext &context, const std::filesystem::path &images, Scene &scene);
void reconstruct(Scene &scene);
void refine(Scene &scene, int anchor, int second, bool optimize_focal);
void write_model(const Scene &scene, const std::filesystem::path &directory);
void ensure_sparse(VulkanContext &context, const std::filesystem::path &root,
                   const std::string &images, double focal);
} // namespace sfm
} // namespace instantgs
