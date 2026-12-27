#include "../full_eval.hpp"

namespace instantgs {
std::vector<BenchmarkScene> benchmark_scenes(bool quality) {
    ScheduleOptions opt;
    if (quality) {
        opt.iterations = 1600;
        opt.batch_sizes = {8, 2};
        opt.batch_size_until_iter = {900};
        opt.res_downscales = {8, 4, 2};
        opt.res_downscale_until_iter = {400, 500, 750};
        opt.sh_degree_iterations = {50, 150, 300};
        opt.structure_densification_interval = 100;
        opt.densify_until_iter = 900;
        opt.prune_iterations.clear();
        for (int i = 400; i <= 1000; i += 50) opt.prune_iterations.push_back(i);
        opt.prune_min_opacity = 0.01;
        opt.optimizer_prune_fraction = 0.1;
        opt.lambda_opacity_entropy = 0.001;
        opt.densify_grad_consistency_threshold_mult = 1.15;
        opt.structure_child_scale_power = 0.5;
        opt.densify_child_shrink = 0.2;
        opt.densify_child_opacity_scale = 0.5;
        opt.position_lr_final = 0.000001f;
        opt.scaling_lr_init = 0.02f;
        opt.scaling_lr_final = 0.005f;
    }
    std::vector<BenchmarkScene> scenes;
    auto add = [&](const std::string &group, const char *images, std::initializer_list<const char *> names) {
        const bool tanks = group == "tanksandtemples";
        opt.lambda_dssim = tanks ? 1.f : 0.65f;
        if (quality) opt.lambda_l2 = group == "mipnerf360" ? 50.f : 15.f;
        for (auto name : names) scenes.push_back({group, name, images, tanks ? 0.7f : 0.25f, opt});
    };
    add("mipnerf360", "images_4", {"bicycle", "flowers", "garden", "stump", "treehill"});
    add("mipnerf360", "images_2", {"room", "counter", "kitchen", "bonsai"});
    add("tanksandtemples", "images", {"truck", "train"});
    add("deepblending", "images", {"drjohnson", "playroom"});
    return scenes;
}
} // namespace instantgs
