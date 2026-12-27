#include "trainer.hpp"
#include "ply.hpp"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

void usage(FILE* stream) {
    std::fprintf(stream, "Usage: instantgs train DATASET_ROOT [--images DIR] [--iterations N] [--eval]\n"
                         "       instantgs train ... --init-ply FILE\n"
                         "This command prepares C++ training inputs only; optimizer/backward are not ported.\n");
}

bool positive_int(const char* text, int& value) {
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(text, &end, 10);
    if (errno || !text[0] || !end || *end || parsed < 1 || parsed > 10000000) return false;
    value = static_cast<int>(parsed);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && (!std::strcmp(argv[1], "--help") || !std::strcmp(argv[1], "-h"))) {
        usage(stdout);
        return 0;
    }
    if (argc < 3 || std::strcmp(argv[1], "train") != 0) {
        usage(stderr);
        return 2;
    }
    std::string root = argv[2];
    std::string images = "images";
    std::string init_ply;
    bool eval = false;
    instantgs::ScheduleOptions schedule;
    for (int i = 3; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--eval") {
            eval = true;
            continue;
        }
        if (i + 1 >= argc) {
            std::fprintf(stderr, "instantgs train: missing value for %s\n", argv[i]);
            return 2;
        }
        const char* value = argv[++i];
        if (option == "--images") images = value;
        else if (option == "--init-ply") init_ply = value;
        else if (option == "--iterations") {
            if (!positive_int(value, schedule.iterations)) {
                std::fprintf(stderr, "instantgs train: invalid iteration count: %s\n", value);
                return 2;
            }
        } else {
            std::fprintf(stderr, "instantgs train: unknown option: %s\n", option.c_str());
            return 2;
        }
    }

    try {
        instantgs::SceneData scene = instantgs::load_colmap_scene(root, images, eval, init_ply.empty());
        if (!init_ply.empty()) {
            gaussian_cloud cloud;
            std::string error;
            if (!ply_load_gaussians(init_ply, cloud, error)) {
                std::fprintf(stderr, "instantgs train: %s\n", error.c_str());
                return 1;
            }
            scene.points.reserve(cloud.items.size());
            scene.colors.reserve(cloud.items.size());
            for (const gaussian& g : cloud.items) {
                scene.points.push_back({{g.position.x, g.position.y, g.position.z}});
                scene.colors.push_back({{
                    static_cast<std::uint8_t>(g.color.x * 255.0f + 0.5f),
                    static_cast<std::uint8_t>(g.color.y * 255.0f + 0.5f),
                    static_cast<std::uint8_t>(g.color.z * 255.0f + 0.5f)}});
            }
        }
        instantgs::TrainingDataset dataset;
        std::string error;
        if (!instantgs::prepare_training_dataset(scene, schedule, dataset, error)) {
            std::fprintf(stderr, "instantgs train: %s\n", error.c_str());
            return 1;
        }
        std::printf("Loaded %zu training cameras, %zu initial points; schedule has %zu iterations.\n",
                    dataset.cameras.size(), dataset.points.size(), dataset.schedule.settings.size() - 1);
        std::fprintf(stderr,
            "instantgs train: dataset preparation only; Vulkan backward, optimizer, densification, and checkpoint output are not implemented.\n");
        return 3;
    } catch (const std::exception& exception) {
        std::fprintf(stderr, "instantgs train: %s\n", exception.what());
        return 1;
    }
}
