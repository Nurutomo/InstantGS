#include "training_loop.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

namespace fs = std::filesystem;
using namespace instantgs;

static void compare_files(const fs::path &a, const fs::path &b) {
    std::ifstream left(a, std::ios::binary), right(b, std::ios::binary);
    using Bytes = std::istreambuf_iterator<char>;
    if (!left || !right || !fs::file_size(a) || fs::file_size(a) != fs::file_size(b) ||
        !std::equal(Bytes(left), Bytes(), Bytes(right), Bytes()))
        throw std::runtime_error("resume mismatch: " + a.string());
}

int main(int argc, char **argv) try {
    if (argc != 2) throw std::runtime_error("expected Stump scene directory");
    const auto scene = load_colmap_scene(argv[1], "images_8", true, true);
    ScheduleOptions options;
    options.iterations = 6;
    options.batch_sizes = {1};
    options.batch_size_until_iter.clear();
    options.res_downscales = {6};
    options.res_downscale_until_iter = {6};
    options.densify_from_iter = 1;
    options.densify_until_iter = 5;
    options.densification_interval = 2;
    options.structure_densification_interval = 4;
    options.freq_stats_interval = 1;
    options.prune_iterations = {4};
    options.sh_degree_iterations = {2, 3, 4};

    TrainingDataset dataset;
    gaussian_cloud model;
    std::string error;
    auto check = [&](bool ok) { if (!ok) throw std::runtime_error(error); };
    check(prepare_training_dataset(scene, options, dataset, error));
    check(load_initial_model("", scene, model, error));
    const fs::path root = "stump-check-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    if (!fs::create_directory(root)) throw std::runtime_error("checkpoint directory already exists");
    std::cout << root << ": " << dataset.cameras.size() << " cameras, " << model.items.size() << " points\n";
    TrainingConfig config;
    config.iterations = options.iterations;
    config.model_path = root.string();
    {
        Trainer trainer;
        check(trainer.initialize(dataset, std::move(model), config, error));
        for (int i = 1; i < config.iterations; ++i) {
            check(trainer.run_iteration(i, error));
            const auto &s = trainer.history().back();
            std::cout << i << " loss " << s.loss << " count " << s.gaussians << " split " << s.split
                      << " prune " << s.pruned << std::endl;
            if (!std::isfinite(s.loss) || !s.gaussians || (i == 2 && !s.split) || (i == 4 && !s.pruned))
                throw std::runtime_error("unexpected Stump training result");
            if (i == 4) check(trainer.save_checkpoint(config.model_path, i, error));
        }
        check(trainer.run(error)); // Commit the EMA tail.
        check(trainer.save_checkpoint(config.model_path, config.iterations, error));
    }
    config.resume_iteration = 4;
    Trainer resumed;
    check(resumed.initialize(std::move(dataset), {}, config, error));
    check(resumed.run(error));
    check(resumed.save_checkpoint((root / "resume").string(), config.iterations, error));
    const fs::path final = "point_cloud/iteration_6";
    for (const auto *file : {"point_cloud.ply", "optimizer_state.bin"})
        compare_files(root / final / file, root / "resume" / final / file);
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
