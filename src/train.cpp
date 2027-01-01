#include "full_eval.hpp"
#include "train/trainer.hpp"
#ifdef INSTANTGS_HAVE_VULKAN
#include "train/evaluate.hpp"
#include "sfm/sfm.hpp"
#endif
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <algorithm>

namespace instantgs {
namespace fs = std::filesystem;
#ifdef INSTANTGS_HAVE_VULKAN
static int evaluate_scene(const SceneRun &run, const SceneData &scene, const gaussian_cloud &model,
                          VulkanContext &context) {
    std::string error;
    VulkanForwardPipeline pipeline;
    EvaluationMetrics metrics;
    const auto method = "ours_" + std::to_string(run.options.iterations);
    const fs::path output(run.model_path);
    const auto frames = run.export_images ? (output / "test" / method).string() : "";
    const auto background = run.white_background ? v3(1,1,1) : v3(0,0,0);
    if (!pipeline.initialize(context, error) || pipeline.using_cpu_fallback()) {
        std::fprintf(stderr, "Evaluation requires Vulkan compute: %s\n", error.c_str());
        return 1;
    }
    pipeline.compact_box_mult = run.compact;
    if (!evaluate_views(pipeline, model, scene, background, 3, metrics, error, run.lpips_weights, frames, !run.skip_metrics)) {
        std::fprintf(stderr, "Evaluation failed: %s\n", error.c_str());
        return 1;
    }
    if (run.skip_metrics) return 0;
    fs::create_directories(output);
    std::map<std::string, std::map<std::string, std::string>> all;
    const auto results_path = output / "results.json";
    {
        std::ifstream old(results_path);
        if (old) {
            char ch;
            while (old >> ch) {
                if (ch != '\"') continue;
                std::string name;
                while (old.get(ch) && ch != '\"') { if (ch == '\\' && old.get(ch)) name.push_back(ch); else if (ch != '\\') name.push_back(ch); }
                if (name.empty()) continue;
                while (old.get(ch) && ch != '{') {}
                std::map<std::string, std::string> values;
                while (old >> ch && ch != '}') {
                    if (ch != '\"') continue;
                    std::string key; while (old.get(ch) && ch != '\"') key.push_back(ch);
                    while (old.get(ch) && ch != ':' ) {}
                    old >> std::ws;
                    if (old.peek() == '\"') { old.get(); std::string value; while (old.get(ch) && ch != '\"') value.push_back(ch); values[key] = value; }
                    else { std::string value; while (old.get(ch) && ch != ',' && ch != '}') value.push_back(ch); values[key] = value; if (ch == '}') break; }
                }
                all[name] = std::move(values);
            }
        }
    }
    auto &values = all[method];
    values["PSNR"] = std::isinf(metrics.psnr) ? "\"Infinity\"" : std::to_string(metrics.psnr);
    values["SSIM"] = std::to_string(metrics.ssim);
    if (metrics.has_lpips) values["LPIPS"] = std::to_string(metrics.lpips); else values.erase("LPIPS");
    auto number = [](std::ostream &out, const std::string &value) {
        if (value == "Infinity" || value == "-Infinity" || value == "NaN") out << '\"' << value << '\"';
        else out << value;
    };
    auto write_json = [&](const fs::path &path, const auto &records, bool per_view) {
        std::ofstream out(path);
        out << std::setprecision(9) << "{\n";
        bool first = true;
        for (const auto &[key, fields] : records) {
            if (!first) out << ",\n"; first = false;
            out << "  \"" << key << "\": {";
            if (per_view) {
                bool first_metric = true;
                for (const auto &[metric, values] : fields) {
                    if (!first_metric) out << ','; first_metric = false;
                    out << "\"" << metric << "\":[";
                    out << "{}";
                    out << ']';
                }
            } else {
                bool first_metric = true;
                for (const auto &[metric, value] : fields) { if (!first_metric) out << ','; first_metric = false; out << "\"" << metric << "\":"; number(out, value); }
            }
            out << '}';
        }
        out << "\n}\n";
        return static_cast<bool>(out);
    };
    if (!write_json(results_path, all, false)) { std::fprintf(stderr, "Cannot write results.json\n"); return 1; }
    std::ofstream per_view(output / "per_view.json");
    per_view << "{\n  \"" << method << "\":{";
    const std::vector<std::pair<const char *, const std::vector<double> *>> vectors = {
        {"SSIM", &metrics.per_view_ssim}, {"PSNR", &metrics.per_view_psnr}, {"LPIPS", &metrics.per_view_lpips}};
    bool first_metric = true;
    for (const auto &[metric, vector] : vectors) {
        if (std::string(metric) == "LPIPS" && !metrics.has_lpips) continue;
        if (!first_metric) per_view << ',';
        first_metric = false;
        per_view << "\n    \"" << metric << "\":{";
        for (std::size_t i = 0; i < metrics.image_names.size(); ++i) {
            if (i) per_view << ',';
            per_view << "\"" << metrics.image_names[i] << "\":";
            number(per_view, std::isinf((*vector)[i]) ? std::string("Infinity") : std::to_string((*vector)[i]));
        }
        per_view << '}';
    }
    per_view << "\n  }\n}\n";
    if (!per_view) { std::fprintf(stderr, "Cannot write per_view.json\n"); return 1; }
    std::printf("[test] %zu views PSNR %.7f SSIM %.7f", metrics.views, metrics.psnr, metrics.ssim);
    if (metrics.has_lpips) std::printf(" LPIPS %.6f", metrics.lpips);
    std::putchar('\n');
    return 0;
}
#endif

int run_scene(const SceneRun &run) {
    const auto &options = run.options;
    const auto &model_path = run.model_path;
    const auto &init_ply = run.init_ply;
    const int resume_iteration = run.resume_iteration;
    try {
        std::string error;
#ifdef INSTANTGS_HAVE_VULKAN
        VulkanContext context;
        if (!context.initialize(error, run.backend)) {
            std::fprintf(stderr, "Vulkan compute unavailable: %s\n", error.c_str());
            return 1;
        }
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(context.physical_device(), &properties);
        const auto type = properties.deviceType;
        const char *device = "other";
        switch (type) {
        case VK_PHYSICAL_DEVICE_TYPE_CPU: device = "cpu"; break;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: device = "integrated_gpu"; break;
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: device = "discrete_gpu"; break;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: device = "virtual_gpu"; break;
        default: break;
        }
        std::printf("Backend: %s (Vulkan compute), device: %s (%s)\n",
                    type == VK_PHYSICAL_DEVICE_TYPE_CPU ? "cpu" : "vulkan", properties.deviceName, device);
        std::fflush(stdout);
        if (run.sparse_only || run.auto_sparse) {
            sfm::ensure_sparse(context, run.root, run.images, run.focal_px);
            if (run.sparse_only) return 0;
        }
#else
        if (run.sparse_only || run.auto_sparse) {
            std::fprintf(stderr, "Sparse generation requires a Vulkan build\n");
            return 3;
        }
#endif
        instantgs::SceneData scene = instantgs::load_colmap_scene(
            run.root, run.images, run.eval, !run.skip_training && init_ply.empty() && resume_iteration == 0);
        gaussian_cloud initial_model;
        if (!run.lpips_weights.empty() && !fs::is_regular_file(run.lpips_weights)) {
            std::fprintf(stderr, "LPIPS weights must be a local regular file\n");
            return 2;
        }
        if (run.eval && (!run.skip_metrics || run.export_images) && scene.metadata.eval_rows.empty()) {
            std::fprintf(stderr, "No held-out views available for evaluation\n");
            return 1;
        }
        if (run.skip_training) {
#ifdef INSTANTGS_HAVE_VULKAN
            const auto path = fs::path(model_path) / "point_cloud" /
                ("iteration_" + std::to_string(options.iterations)) / "point_cloud.ply";
            if (!ply_load_gaussians(path.string(), initial_model, error)) {
                std::fprintf(stderr, "%s: %s\n", path.string().c_str(), error.c_str());
                return 1;
            }
            return evaluate_scene(run, scene, initial_model, context);
#else
            std::fprintf(stderr, "Evaluation requires a Vulkan build\n");
            return 3;
#endif
        }
        if (resume_iteration == 0 &&
            !instantgs::load_initial_model(init_ply, scene, initial_model, error,
                                           options.pcd_init_opacity)) {
            std::fprintf(stderr, "instantgs train: %s\n", error.c_str());
            return 1;
        }
        instantgs::TrainingDataset dataset;
        if (!instantgs::prepare_training_dataset(scene, options, dataset, error)) {
            std::fprintf(stderr, "instantgs train: %s\n", error.c_str());
            return 1;
        }
        std::printf("Prepared %zu cameras, %zu initial Gaussians, %zu iterations.\n",
                    dataset.cameras.size(), initial_model.items.size(),
                    dataset.schedule.settings.size() - 1);

#ifdef INSTANTGS_HAVE_VULKAN
        instantgs::TrainingConfig config;
        config.iterations = options.iterations;
        config.loss.lambda_l1 = 1.0f - options.lambda_dssim;
        config.loss.lambda_dssim = options.lambda_dssim;
        config.loss.lambda_l2 = options.lambda_l2;
        config.adam.beta1 = options.adam_beta1;
        config.adam.beta2 = options.adam_beta2;
        config.adam.epsilon = options.adam_epsilon;
        config.adam.dc_learning_rate = options.feature_lr;
        config.adam.sh_rest_learning_rate = options.feature_rest_lr;
        config.adam.opacity_learning_rate = options.opacity_lr;
        config.adam.scale_learning_rate_initial = options.scaling_lr_init;
        config.adam.scale_learning_rate_final = options.scaling_lr_final;
        config.adam.rotation_learning_rate_initial = options.rotation_lr_init;
        config.adam.rotation_learning_rate_final = options.rotation_lr_final;
        config.adam.position_learning_rate_initial = options.position_lr_init;
        config.adam.position_learning_rate_final = options.position_lr_final;
        config.compact_box_mult = run.compact;
        config.background = run.white_background ? v3(1.0f, 1.0f, 1.0f) : v3(0.0f, 0.0f, 0.0f);
        config.model_path = model_path;
        config.resume_iteration = static_cast<std::uint64_t>(resume_iteration);
        instantgs::Trainer trainer;
        if (!trainer.initialize(std::move(dataset), std::move(initial_model), config, error, std::move(context))) {
            std::fprintf(stderr, "instantgs train: %s\n", error.c_str());
            return 1;
        }
        const int cadence = type == VK_PHYSICAL_DEVICE_TYPE_CPU ? 10 : 100;
        const auto save = [&](int iteration, std::string &message) {
            if (run.metrics_only) return true;
            if (!trainer.save_checkpoint(model_path, iteration, message)) return false;
            std::printf("Saved checkpoint to %s/point_cloud/iteration_%d/point_cloud.ply\n",
                        model_path.c_str(), iteration);
            std::fflush(stdout);
            return true;
        };

        using Clock = std::chrono::steady_clock;
        const int total_updates = config.iterations - 1;
        const auto start = Clock::now();
        auto update_start = start;
        double training_ms = 0;
        int samples = 0;
        const auto *profile_env = std::getenv("INSTANTGS_PROFILE");
        const bool profile = profile_env && std::string_view(profile_env) == "1";
        const auto progress = [&](const TrainingIterationStats &record, std::string &message) {
            const auto now = Clock::now();
            const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - start);
            training_ms += std::chrono::duration<double, std::milli>(now - update_start).count();
            ++samples;
            const auto eta = samples < 2 ? "null" :
                std::to_string(std::llround(training_ms / samples * (total_updates - record.iteration)));
            const auto loss = std::isfinite(record.loss) ? std::to_string(record.loss) : "null";
            std::printf("[TRAIN_PROGRESS] {\"iteration\":%d,\"totalUpdates\":%d,\"loss\":%s,"
                        "\"gaussians\":%zu,\"elapsedMs\":%lld,\"etaMs\":%s,\"deviceType\":\"%s\","
                        "\"checkpointEvery\":%d}\n", record.iteration, total_updates, loss.c_str(),
                        record.gaussians, static_cast<long long>(elapsed.count()), eta.c_str(), device, cadence);
            if (profile)
                std::printf("[TRAIN_PROFILE] iter=%d views=%d asyncViews=%d updateMs=%.2f submitWaitMs=%.2f "
                            "forwardMs=%.2f lossMs=%.2f backwardMs=%.2f optimizerMs=%.2f otherMs=%.2f adamDeferred=%d "
                            "bufferMiB=%.2f deviceLocalMiB=%.2f\n",
                            record.iteration, record.views, record.overlapped_views, record.update_ms, record.submit_ms, record.forward_ms,
                            record.loss_ms, record.backward_ms, record.optimizer_ms,
                            record.update_ms - record.forward_ms - record.loss_ms - record.backward_ms - record.optimizer_ms,
                            int(record.adam_deferred), trainer.context().allocated_bytes / 1048576.0, trainer.context().local_bytes / 1048576.0);
            if (record.iteration % 100 == 0 || record.iteration == 1)
                std::printf("[ITER %d] loss %.6f Gaussians %zu\n", record.iteration, record.loss,
                            record.gaussians);
            std::fflush(stdout);
            if (record.iteration % cadence == 0 && !save(record.iteration, message)) return false;
            update_start = Clock::now(); // Exclude logging and checkpoint I/O from the ETA.
            return true;
        };
        if (!trainer.run_stream(error, progress, cadence) ||
            (resume_iteration != options.iterations && !save(options.iterations, error))) {
            std::fprintf(stderr, "instantgs train: %s\n", error.c_str());
            return 1;
        }
        if (run.eval && (!run.skip_metrics || run.export_images))
            return evaluate_scene(run, scene, trainer.state().model, trainer.context());
        return 0;
#else
        std::fprintf(stderr,
            "instantgs train: this build has no Vulkan support; training cannot run.\n");
        return 3;
#endif
    } catch (const std::exception& exception) {
        std::fprintf(stderr, "instantgs %s: %s\n", run.sparse_only ? "sparse" : "train", exception.what());
        return 1;
    }
}
} // namespace instantgs
