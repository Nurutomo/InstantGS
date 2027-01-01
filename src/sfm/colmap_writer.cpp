#include "sfm.hpp"
#include "colmap.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>

namespace instantgs::sfm {
namespace fs = std::filesystem;
namespace {
class Binary {
    std::ofstream out;
public:
    explicit Binary(const fs::path &path) {
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(path, std::ios::binary);
    }
    void integer(uint64_t value, int bytes = 8) {
        for (int k = 0; k < bytes; ++k) out.put(static_cast<char>(value >> (8*k)));
    }
    void real(double value) {
        if (!std::isfinite(value)) throw std::runtime_error("Non-finite reconstruction value");
        uint64_t bits;
        static_assert(sizeof(value) == sizeof(bits));
        std::memcpy(&bits, &value, sizeof(bits));
        integer(bits);
    }
    void name(const std::string &value) { out.write(value.c_str(), value.size()+1); }
    void close() { out.close(); }
};

void validate(const fs::path &root, const fs::path &images) {
    auto scene = load_colmap_scene(root.string(), images.string(), false);
    if (scene.metadata.cameras.size() < 2 || scene.points.empty() ||
        !(scene.radius > 0 && std::isfinite(scene.radius)))
        throw std::runtime_error("Sparse model needs distinct cameras and triangulated points");
    for (const auto &p : scene.points)
        for (float x : p) if (!std::isfinite(x)) throw std::runtime_error("Invalid 3D point");
    std::vector<TrainingCamera> cameras;
    std::string error;
    if (!load_training_cameras(scene, cameras, error)) throw std::runtime_error(error);
}
} // namespace

void write_model(const Scene &scene, const fs::path &directory) {
    if (!fs::create_directory(directory)) throw std::runtime_error("Model directory already exists");
    Binary cameras(directory / "cameras.bin");
    cameras.integer(1);
    cameras.integer(1, 4);
    cameras.integer(0, 4); // SIMPLE_PINHOLE
    cameras.integer(scene.width);
    cameras.integer(scene.height);
    cameras.real(scene.focal);
    cameras.real(scene.width * 0.5);
    cameras.real(scene.height * 0.5);
    cameras.close();

    // Keep every feature in original order: COLMAP tracks index the full 2D list.
    std::vector<std::vector<uint64_t>> ids;
    for (const auto &frame : scene.frames) ids.emplace_back(frame.features.size(), UINT64_MAX);
    Binary points(directory / "points3D.bin");
    points.integer(scene.points.size());
    uint64_t id = 0;
    for (const auto &p : scene.points) {
        points.integer(++id);
        for (double x : p.xyz) points.real(x);
        std::array<uint64_t, 3> rgb{};
        std::set<int> seen;
        if (p.track.size() < 2) throw std::runtime_error("Incomplete 3D track");
        for (auto [i,k] : p.track) {
            auto &slot = ids.at(i).at(k);
            if (!scene.frames[i].registered || !seen.insert(i).second || slot != UINT64_MAX)
                throw std::runtime_error("Conflicting 3D observations");
            slot = id;
            for (int c = 0; c < 3; ++c) rgb[c] += scene.frames[i].features[k].color[c];
        }
        for (auto channel : rgb) points.integer(channel / p.track.size(), 1);
        points.real(p.error);
        points.integer(p.track.size());
        for (auto [i,k] : p.track) {
            points.integer(i+1, 4);
            points.integer(k, 4);
        }
    }
    points.close();

    Binary images(directory / "images.bin");
    images.integer(std::count_if(scene.frames.begin(), scene.frames.end(),
                                 [](const Frame &f) { return f.registered; }));
    for (size_t i = 0; i < scene.frames.size(); ++i) {
        const auto &frame = scene.frames[i];
        if (!frame.registered) continue;
        images.integer(i+1, 4);
        for (double q : frame.q) images.real(q);
        for (double t : frame.t) images.real(t);
        images.integer(1, 4);
        images.name(frame.name);
        images.integer(frame.features.size());
        for (size_t k = 0; k < frame.features.size(); ++k) {
            images.real(frame.features[k].x);
            images.real(frame.features[k].y);
            images.integer(ids[i][k]);
        }
    }
    images.close();
}

void ensure_sparse(VulkanContext &context, const fs::path &root, const std::string &images, double focal) {
    const auto input = fs::canonical(root / images);
    const auto sparse = root / "sparse";
    if (fs::exists(fs::symlink_status(sparse))) {
        if (!fs::is_directory(sparse) || fs::is_symlink(sparse))
            throw std::runtime_error("Expected a regular sparse directory");
        if (!fs::is_empty(sparse)) {
            if (fs::exists(sparse / "0") && !fs::exists(sparse / "0/images.bin"))
                throw std::runtime_error("Incomplete sparse/0; refusing to overwrite");
            validate(root, input);
            std::cout << "Reusing existing sparse model\n";
            return;
        }
    }
    Scene scene;
    scene.focal = focal;
    extract_and_match(context, input, scene);
    reconstruct(scene);
    const auto registered = std::count_if(scene.frames.begin(), scene.frames.end(),
                                         [](const Frame &f) { return f.registered; });
    double error = 0;
    for (const auto &point : scene.points) error += point.error;
    const auto stage = root / (".instantgs-sfm-" + std::to_string(std::random_device{}()));
    if (!fs::create_directory(stage)) throw std::runtime_error("Cannot reserve sparse staging path");
    try {
        write_model(scene, stage / "sparse");
        validate(stage, input);
        fs::create_directory(sparse);
        if (fs::is_symlink(sparse) || !fs::is_empty(sparse))
            throw std::runtime_error("Sparse destination changed during reconstruction");
        fs::rename(stage / "sparse", sparse / "0");
    } catch (...) {
        std::cerr << "Sparse generation failed; inspect staging directory: " << stage << '\n';
        throw;
    }
    std::error_code ignored;
    fs::remove(stage, ignored); // only remove the now-empty staging directory
    std::cout << "Saved sparse/0: registered=" << registered << " skipped=" << scene.frames.size()-registered
              << " points=" << scene.points.size() << " focalPx=" << scene.focal
              << " meanPointErrorPx=" << error/scene.points.size() << '\n';
}
} // namespace instantgs::sfm
