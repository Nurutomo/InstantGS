#include "image.hpp"
#include "renderer.hpp"
#include "../full_eval.hpp"
#include "ply.hpp"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

namespace {

void usage(FILE *out) {
    std::fprintf(out,
                 "Usage: instantgs render INPUT.ply OUTPUT.png [--backend cpu] [--width N] [--height N] [--fov DEGREES]\n"
                 "       instantgs sparse DATASET_ROOT [--backend cpu|vulkan] [--images DIR] [--focal-px N]\n"
                 "       instantgs train DATASET_ROOT [--auto-sparse] [--focal-px N] [--backend cpu|vulkan] [--images DIR] [--iterations N] [--eval] [--lpips-weights FILE]\n"
                 "              [--init-ply FILE] [--model-path DIR] [--resume ITERATION] [--metrics-only | --export-images] [--white-background]\n"
                 "       instantgs full-eval --help\n"
#ifdef INSTANTGS_HAVE_VULKAN
                 "Training uses Vulkan compute: cpu requires a software CPU device; vulkan requires a hardware GPU.\n"
                 "Omitting --backend selects the first compatible device. --export-images implies --eval.\n");
#else
                 "This build has no Vulkan support; train only prepares inputs and exits with status 3.\n");
#endif
}

bool positive_int(const char *text, int &value);

int train_command(int argc, char **argv) {
    if (argc == 3 && (!std::strcmp(argv[2], "--help") || !std::strcmp(argv[2], "-h"))) {
        usage(stdout);
        return 0;
    }
    if (argc < 3) { usage(stderr); return 2; }
    instantgs::SceneRun run;
    run.root = argv[2];
    run.sparse_only = !std::strcmp(argv[1], "sparse");
    for (int i = 3; i < argc; ++i) {
        const std::string option = argv[i];
        if (run.sparse_only && option != "--images" && option != "--backend" && option != "--focal-px") {
            std::fprintf(stderr, "instantgs sparse: unknown option: %s\n", option.c_str());
            return 2;
        }
        if (option == "--auto-sparse") { run.auto_sparse = true; continue; }
        if (option == "--metrics-only" || option == "--metrics_only") { run.metrics_only = run.eval = true; continue; }
        if (option == "--export-images") { run.export_images = run.eval = true; continue; }
        if (option == "--eval") { run.eval = true; continue; }
        if (option == "--white-background") { run.white_background = true; continue; }
        if (i + 1 >= argc) {
            std::fprintf(stderr, "instantgs %s: missing value for %s\n", argv[1], argv[i]);
            return 2;
        }
        const char *value = argv[++i];
        if (option == "--backend") {
            if (!instantgs::parse_backend(value, run.backend)) return 2;
        } else if (option == "--images") run.images = value;
        else if (option == "--focal-px") {
            char *end = nullptr;
            errno = 0;
            run.focal_px = std::strtod(value, &end);
            if (errno || *end || !std::isfinite(run.focal_px) || run.focal_px <= 0) {
                std::fprintf(stderr, "Expected a positive focal length in pixels\n");
                return 2;
            }
        } else if (option == "--lpips-weights") {
            std::error_code ec;
            if (!std::filesystem::is_regular_file(value, ec) || ec) {
                std::fprintf(stderr, "instantgs train: LPIPS weights must be a local regular file: %s\n", value);
                return 2;
            }
            run.lpips_weights = value;
            run.eval = true;
        }
        else if (option == "--init-ply") run.init_ply = value;
        else if (option == "--model-path") run.model_path = value;
        else if (option == "--resume") {
            if (!positive_int(value, run.resume_iteration)) {
                std::fprintf(stderr, "instantgs train: invalid resume iteration: %s\n", value);
                return 2;
            }
        } else if (option == "--iterations") {
            if (!positive_int(value, run.options.iterations)) {
                std::fprintf(stderr, "instantgs train: invalid iteration count: %s\n", value);
                return 2;
            }
        } else if (option == "--lambda-dssim" || option == "--lambda_dssim" ||
                   option == "--lambda-l2" || option == "--lambda_l2" ||
                   option == "--compact-box-mult" || option == "--compact_box_mult" ||
                   option == "--position-lr-final" || option == "--position_lr_final" ||
                   option == "--scaling-lr-init" || option == "--scaling_lr_init" ||
                   option == "--scaling-lr-final" || option == "--scaling_lr_final" ||
                   option == "--optimizer-prune-fraction" || option == "--optimizer_prune_fraction") {
            char *end = nullptr;
            errno = 0;
            const double number = std::strtod(value, &end);
            if (errno || !*value || !end || *end || !std::isfinite(number)) {
                std::fprintf(stderr, "instantgs train: invalid number for %s: %s\n", option.c_str(), value);
                return 2;
            }
            if (option == "--lambda-dssim" || option == "--lambda_dssim") run.options.lambda_dssim = number;
            else if (option == "--lambda-l2" || option == "--lambda_l2") run.options.lambda_l2 = number;
            else if (option == "--compact-box-mult" || option == "--compact_box_mult") run.compact = number;
            else if (option == "--position-lr-final" || option == "--position_lr_final") run.options.position_lr_final = number;
            else if (option == "--scaling-lr-init" || option == "--scaling_lr_init") run.options.scaling_lr_init = number;
            else if (option == "--scaling-lr-final" || option == "--scaling_lr_final") run.options.scaling_lr_final = number;
            else run.options.optimizer_prune_fraction = number;
        } else if (option == "--prune-iterations" || option == "--prune_iterations") {
            run.options.prune_iterations.clear();
            int n;
            if (!positive_int(value, n)) return 2;
            run.options.prune_iterations.push_back(n);
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                if (!positive_int(argv[++i], n)) return 2;
                run.options.prune_iterations.push_back(n);
            }
        } else if (option == "--sh-degree-iterations" || option == "--sh_degree_iterations" ||
                   option == "--batch-sizes" || option == "--batch_sizes" ||
                   option == "--batch-size-until-iter" || option == "--batch_size_until_iter") {
            std::vector<int> *target = option.find("sh-degree") != std::string::npos || option.find("sh_degree") != std::string::npos ?
                &run.options.sh_degree_iterations : option.find("until") != std::string::npos ?
                &run.options.batch_size_until_iter : &run.options.batch_sizes;
            target->clear();
            int n;
            if (!positive_int(value, n)) return 2;
            target->push_back(n);
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                if (!positive_int(argv[++i], n)) return 2;
                target->push_back(n);
            }
        } else if (option == "--res-downscales" || option == "--res_downscales" ||
                   option == "--res-downscale-until-iter" || option == "--res_downscale_until_iter") {
            if (option.find("until") != std::string::npos) {
                run.options.res_downscale_until_iter.clear();
                int n;
                if (!positive_int(value, n)) return 2;
                run.options.res_downscale_until_iter.push_back(n);
                while (i + 1 < argc && argv[i + 1][0] != '-') {
                    if (!positive_int(argv[++i], n)) return 2;
                    run.options.res_downscale_until_iter.push_back(n);
                }
            } else {
                run.options.res_downscales.clear();
                auto append = [&](const char *text) {
                    char *end = nullptr;
                    const double number = std::strtod(text, &end);
                    if (!*text || !end || *end || !std::isfinite(number)) return false;
                    run.options.res_downscales.push_back(number);
                    return true;
                };
                if (!append(value)) return 2;
                while (i + 1 < argc && argv[i + 1][0] != '-')
                    if (!append(argv[++i])) return 2;
            }
        } else {
            std::fprintf(stderr, "instantgs train: unknown option: %s\n", option.c_str());
            return 2;
        }
    }
    if (run.metrics_only && run.export_images) {
        std::fprintf(stderr, "instantgs train: --metrics-only and --export-images cannot be combined\n");
        return 2;
    }
    if (!run.init_ply.empty() && run.resume_iteration > 0) {
        std::fprintf(stderr, "instantgs train: --init-ply and --resume cannot be combined\n");
        return 2;
    }
    if (run.auto_sparse && (run.resume_iteration || run.metrics_only)) {
        std::fprintf(stderr, "--auto-sparse is for fresh training only\n");
        return 2;
    }
    if (run.focal_px && !run.sparse_only && !run.auto_sparse) {
        std::fprintf(stderr, "--focal-px requires sparse or --auto-sparse\n");
        return 2;
    }
    return instantgs::run_scene(run);
}

bool positive_int(const char *text, int &value) {
    char *end = nullptr;
    errno = 0;
    const long n = std::strtol(text, &end, 10);
    if (errno || !text[0] || !end || *end || n < 1 || n > 8192) return false;
    value = static_cast<int>(n);
    return true;
}

} // namespace

int main(int argc, char **argv) {
    if (argc == 2 && (!std::strcmp(argv[1], "--help") || !std::strcmp(argv[1], "-h"))) {
        usage(stdout);
        return 0;
    }
    if (argc >= 2 && !std::strcmp(argv[1], "full-eval")) return instantgs::full_eval(argc, argv);
    if (argc >= 2 && (!std::strcmp(argv[1], "train") || !std::strcmp(argv[1], "sparse"))) return train_command(argc, argv);
    if (argc < 4 || std::strcmp(argv[1], "render")) {
        usage(stderr);
        return 2;
    }

    int width = 1280, height = 720;
    float fov_degrees = 45.0f;
    for (int i = 4; i < argc; ++i) {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "instantgs: missing value for %s\n", argv[i]);
            return 2;
        }
        const std::string option = argv[i++];
        if (option == "--backend") {
            if (std::strcmp(argv[i], "cpu")) {
                std::fprintf(stderr, "instantgs render: only --backend cpu (native CPU reference) is supported\n");
                return 2;
            }
        } else if (option == "--width") {
            if (!positive_int(argv[i], width)) goto bad_option;
        } else if (option == "--height") {
            if (!positive_int(argv[i], height)) goto bad_option;
        } else if (option == "--fov") {
            char *end = nullptr;
            errno = 0;
            const float n = std::strtof(argv[i], &end);
            if (errno || !argv[i][0] || !end || *end || !(n > 1.0f) || !(n < 179.0f))
                goto bad_option;
            fov_degrees = n;
        } else {
            std::fprintf(stderr, "instantgs: unknown option: %s\n", option.c_str());
            return 2;
        }
        continue;
    bad_option:
        std::fprintf(stderr, "instantgs: invalid value for %s: %s\n", option.c_str(), argv[i]);
        return 2;
    }

    if (!std::strcmp(argv[2], argv[3])) {
        std::fprintf(stderr, "instantgs: output path must differ from the input PLY\n");
        return 2;
    }
    std::error_code input_error, output_error;
    const auto input_path = std::filesystem::weakly_canonical(argv[2], input_error);
    const auto output_path = std::filesystem::weakly_canonical(argv[3], output_error);
    if (!input_error && !output_error && input_path == output_path) {
        std::fprintf(stderr, "instantgs: output path refers to the input PLY\n");
        return 2;
    }

    std::puts("Backend: cpu (native CPU reference)");
    std::fflush(stdout);
    gaussian_cloud cloud;
    std::string error;
    if (!ply_load_gaussians(argv[2], cloud, error)) {
        std::fprintf(stderr, "instantgs: %s\n", error.c_str());
        return 1;
    }
    camera cam = default_camera(cloud, width, height);
    cam.fov_y = fov_degrees * 0.01745329252f;
    fit_camera(cloud, cam);
    rgb_image image;
    if (!render_cloud(cloud, cam, image, error)) {
        std::fprintf(stderr, "instantgs: %s\n", error.c_str());
        return 1;
    }
    if (!write_png(argv[3], image.rgb.data(), image.width, image.height, error)) {
        std::fprintf(stderr, "instantgs: %s\n", error.c_str());
        return 1;
    }
    std::printf("Rendered %zu Gaussians to %s (%dx%d)\n", cloud.items.size(), argv[3], width,
                height);
    return 0;
}
