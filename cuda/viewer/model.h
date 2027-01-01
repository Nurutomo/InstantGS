#pragma once
// A trained instantgs model folder read as render.py reads it, never guessed.
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace igs {

struct CameraEntry {
    int width = 0, height = 0;          // as cameras.json stores them (before the 1600 px cap)
    std::array<double, 3> position{};   // camera centre
    std::array<double, 9> rotation{};   // camera-to-world rotation, row-major
    double fx = 0, fy = 0;
};

struct ModelFolder {
    std::string model_path;
    std::string ply_path;
    double compact_box_mult = 0;
    double cameras_extent = 0;
    std::array<float, 3> background{0.f, 0.f, 0.f};
    std::vector<CameraEntry> train_cameras;
};

struct PlyGaussians {
    int64_t count = 0;
    int sh_degree = 0;
    std::vector<float> xyz, f_dc, f_rest, opacity, scale, rotation;
    std::vector<signed char> f_rest_codes, f_rest_exponents;
};

// Throws std::runtime_error naming what is missing or malformed. iteration -1 takes the newest saved one.
ModelFolder load_model_folder(const std::string& model_dir, int iteration = -1);
PlyGaussians load_ply(const std::string& path);

struct Point {
    float xyz[3], rgb[3];
};

std::vector<Point> load_points(const std::string& path);

}  // namespace igs
