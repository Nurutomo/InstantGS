#include "full_eval.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <map>

namespace instantgs {
int full_eval(int argc, char **argv) {
    namespace fs = std::filesystem;
    std::map<std::string, std::string> roots{{"mipnerf360", "data/mipnerf360"},
        {"tanksandtemples", "data/tandt"}, {"deepblending", "data/db"}};
    std::string preset = "default", output, filter;
    SceneRun run;
    bool skip_eval = false, override_dssim = false, override_l2 = false, override_compact = false;
    double dssim_value = 0, l2_value = 0, compact_value = 1;
    for (int i = 2; i < argc; ++i) {
        std::string key = argv[i];
        std::replace(key.begin(), key.end(), '_', '-');
        if (key == "--help" || key == "-h") {
            std::puts("instantgs full-eval [--backend cpu|vulkan] [--preset default|quality] [--scene NAME] [--output-path DIR]\n"
                      "  [--mipnerf360 DIR] [--tanksandtemples DIR] [--deepblending DIR]\n"
                      "  [--skip-training] [--skip-evaluation] [--skip-metrics] [--metrics-only] [--lpips-weights FILE]");
            return 0;
        }
        if (key == "--skip-training") run.skip_training = true;
        else if (key == "--skip-evaluation") skip_eval = true;
        else if (key == "--metrics-only") run.metrics_only = true;
        else if (key == "--skip-metrics") run.skip_metrics = true;
        else {
            if (++i == argc || !*argv[i]) {
                std::fprintf(stderr, "Missing value for %s\n", key.c_str());
                return 2;
            }
            if (key == "--backend") {
                if (!parse_backend(argv[i], run.backend)) return 2;
            } else if (key == "--preset") preset = argv[i];
            else if (key == "--output-path") output = argv[i];
            else if (key == "--scene") filter = argv[i];
            else if (key == "--iterations") { char *end=nullptr; long n=std::strtol(argv[i], &end, 10); if (!*argv[i] || !end || *end || n < 1 || n > 8192) return 2; run.override_iterations=static_cast<int>(n); }
            else if (key == "--lpips-weights") run.lpips_weights = argv[i];
            else if (key == "--lambda-dssim") { char *end=nullptr; dssim_value=std::strtod(argv[i], &end); if (!*argv[i] || !end || *end || !std::isfinite(dssim_value)) return 2; override_dssim=true; }
            else if (key == "--lambda-l2") { char *end=nullptr; l2_value=std::strtod(argv[i], &end); if (!*argv[i] || !end || *end || !std::isfinite(l2_value)) return 2; override_l2=true; }
            else if (key == "--compact-box-mult") { char *end=nullptr; compact_value=std::strtod(argv[i], &end); if (!*argv[i] || !end || *end || !std::isfinite(compact_value)) return 2; override_compact=true; }
            else if (key == "--mipnerf360" || key == "-m360") roots["mipnerf360"] = argv[i];
            else if (key == "--tanksandtemples" || key == "-tat") roots["tanksandtemples"] = argv[i];
            else if (key == "--deepblending" || key == "-db") roots["deepblending"] = argv[i];
            else { std::fprintf(stderr, "Unknown option: %s\n", key.c_str()); return 2; }
        }
    }
    if ((preset != "default" && preset != "quality") || (skip_eval && run.skip_training) ||
        (override_compact && !(compact_value > 0)) ||
        (override_dssim && (dssim_value < 0 || dssim_value > 1)) || (override_l2 && l2_value < 0) ||
        (run.override_iterations > 0 && run.override_iterations < 2) ||
        (run.metrics_only && (skip_eval || run.skip_metrics)) ||
        (!run.lpips_weights.empty() && (skip_eval || run.skip_metrics))) {
        std::fprintf(stderr, "Invalid preset or conflicting evaluation options; see full-eval --help\n");
        return 2;
    }
    const bool quality = preset == "quality";
    if (output.empty()) output = quality ? "eval_quality" : "eval";
    run.eval = true; // Keep the held-out split even when scoring is disabled.
    run.export_images = !skip_eval && !run.metrics_only;
    run.skip_metrics |= skip_eval;
    bool found = false;
    for (const auto &scene : benchmark_scenes(quality)) {
        if (!filter.empty() && scene.name != filter) continue;
        found = true;
        run.root = (fs::path(roots.at(scene.group)) / scene.name).string();
        run.images = scene.images;
        run.model_path = (fs::path(output) / scene.name).string();
        run.compact = override_compact ? static_cast<float>(compact_value) : scene.compact;
        run.options = scene.options;
        if (override_dssim) run.options.lambda_dssim = dssim_value;
        if (override_l2) run.options.lambda_l2 = l2_value;
        if (run.override_iterations) run.options.iterations = run.override_iterations;
        std::printf("[%s] %s, %d iterations\n", scene.name.c_str(), preset.c_str(), run.options.iterations);
        if (int status = run_scene(run)) return status;
    }
    if (!found) { std::fprintf(stderr, "Unknown benchmark scene: %s\n", filter.c_str()); return 2; }
    return 0;
}
} // namespace instantgs
