#include "lpips.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>

namespace fs = std::filesystem;

// Pass red through each center kernel and keep channel one at a constant 1.
static void fixture(const fs::path &path) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write("IGLPIPS1", 8);
    int inputs = 3;
    for (int channels : {64,64,128,128,256,256,256,512,512,512,512,512,512}) {
        std::vector<float> layer(channels * inputs * 9 + channels);
        layer[4] = 1;
        layer[channels * inputs * 9 + 1] = 1;
        out.write(reinterpret_cast<const char *>(layer.data()), layer.size() * sizeof(float));
        inputs = channels;
    }
    for (int channels : {64,128,256,512,512}) {
        std::vector<float> linear(channels);
        linear[0] = channels / 64;
        out.write(reinterpret_cast<const char *>(linear.data()), channels * sizeof(float));
    }
}

#define CHECK(expr) do { if (!(expr)) { std::cerr << #expr << " failed: " << error << '\n'; return 1; } } while (0)

int main() {
    const auto dir = fs::temp_directory_path() / ("lpips-" + std::to_string(std::random_device{}()));
    std::string error;
    CHECK(fs::create_directory(dir));
    struct Cleanup { fs::path dir; ~Cleanup() { fs::remove_all(dir); } } cleanup{dir};
    const auto path = dir / "weights.bin";
    instantgs::Lpips model;
    double score = 0;
    std::vector<float> x(17 * 16 * 3), y = x;
    CHECK(!model.load(path.string(), error) && !error.empty());
    fixture(path);
    CHECK(model.load(path.string(), error));
    CHECK(model.distance(x, y, 17, 16, score, error) && score == 0);
    y[18] = 1;
    auto normalized = [](double red) {
        const double a = (red + .030) / .458;
        return a / std::sqrt(a*a + 1);
    };
    const double delta = normalized(1) - normalized(0);
    const double expected = delta * delta * (1./272 + 2./64 + 4./16 + 8./4 + 8);
    CHECK(model.distance(x, y, 17, 16, score, error) && std::abs(score - expected) < 1e-5);
    CHECK(!model.distance(x, y, 16, 16, score, error));
    CHECK(!model.distance(x, y, 15, 16, score, error));
    const auto size = fs::file_size(path);
    std::ofstream(path, std::ios::app | std::ios::binary).put('x');
    CHECK(!model.load(path.string(), error));
    fs::resize_file(path, size);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::fstream(path, std::ios::binary | std::ios::in | std::ios::out).seekp(8).write(reinterpret_cast<const char *>(&nan), sizeof(nan));
    CHECK(!model.load(path.string(), error));
    fs::resize_file(path, 8);
    CHECK(!model.load(path.string(), error));
}
