#include "image.hpp"
#include "vulkan_context.hpp"
#include <filesystem>
#include <iostream>
#include <random>
#include <vector>

// Frontoparallel textured patches at distinct depths. Camera translations are
// parallel to X, so a patch's disparity is inversely proportional to its depth.
int main(int argc, char **argv) {
    namespace fs = std::filesystem;
    if (argc != 2) return 1;
    instantgs::VulkanContext context;
    std::string error;
    if (!context.initialize(error)) { std::cerr << error; return 77; }
    const fs::path path = fs::path(argv[1]) / "images";
    if (!fs::create_directories(path)) return 1;
    constexpr int w = 640, h = 480;
    for (int camera = -1; camera <= 1; ++camera) {
        std::mt19937 random(215);
        std::vector<unsigned char> rgb(w*h*3, 100);
        for (int y = 40; y < h; y += 80) for (int x = 64; x < w; x += 128) {
            int shift = camera * (12 + int(random() % 22));
            for (int v = -30; v < 30; v += 5) for (int u = -30; u < 30; u += 5) {
                auto gray = random() % 256;
                for (int i = 0; i < 5; ++i) for (int j = 0; j < 5; ++j)
                    for (int k = 0; k < 3; ++k)
                        rgb[3*((y+v+i)*w+x+u+j-shift)+k] = gray;
            }
        }
        if (!write_png((path / (std::to_string(camera+1)+".png")).string(), rgb.data(), w, h, error)) {
            std::cerr << error; return 1;
        }
    }
}
