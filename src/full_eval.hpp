#pragma once
#include "train/schedule.hpp"
#include "train/backend.hpp"
#include <string>
#include <vector>
namespace instantgs {
struct BenchmarkScene { std::string group, name, images; float compact; ScheduleOptions options; };
std::vector<BenchmarkScene> benchmark_scenes(bool quality);
struct SceneRun {
    std::string root, images="images", init_ply, lpips_weights, model_path="output/run";
    ScheduleOptions options;
    Backend backend = Backend::Default;
    int resume_iteration=0;
    int override_iterations=0;
    float compact=1;
    bool eval=false, white_background=false, skip_training=false;
    bool metrics_only=false, export_images=false, skip_metrics=false;
    bool sparse_only=false, auto_sparse=false;
    double focal_px=0;
};
int run_scene(const SceneRun &run);
int full_eval(int argc, char **argv);
} // namespace instantgs
