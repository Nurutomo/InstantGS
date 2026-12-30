#include "training_loop.hpp"
#include "evaluate.hpp"
#include "image.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace instantgs;

namespace {

TrainingCamera camera_fixture(int width, int height, bool front, std::uint8_t red,
                              std::uint8_t green, std::uint8_t blue) {
    TrainingCamera camera;
    camera.width = width;
    camera.height = height;
    camera.fov_x = 0.7853981633974483;
    camera.fov_y = 0.7853981633974483;
    camera.image_name = front ? "front" : "back";
    if (front) {
        camera.world_pose = {{{{1.0, 0.0, 0.0, 0.0}},
                              {{0.0, -1.0, 0.0, 0.0}},
                              {{0.0, 0.0, -1.0, 4.0}},
                              {{0.0, 0.0, 0.0, 1.0}}}};
    } else {
        camera.world_pose = {{{{-1.0, 0.0, 0.0, 0.0}},
                              {{0.0, -1.0, 0.0, 0.0}},
                              {{0.0, 0.0, 1.0, -4.0}},
                              {{0.0, 0.0, 0.0, 1.0}}}};
    }
    camera.target_rgb8.resize(static_cast<std::size_t>(width) * height * 3);
    for (std::size_t i = 0; i < static_cast<std::size_t>(width) * height; ++i) {
        camera.target_rgb8[i * 3 + 0] = red;
        camera.target_rgb8[i * 3 + 1] = green;
        camera.target_rgb8[i * 3 + 2] = blue;
    }
    return camera;
}

TrainingDataset dataset_fixture(int iterations = 12, int density_end = -1, double decay = 0.98) {
    TrainingDataset dataset;
    ScheduleOptions options;
    options.iterations = iterations;
    options.densification_interval = 1000;
    options.structure_densification_interval = 1000;
    options.batch_sizes = {2};
    options.batch_size_until_iter.clear();
    options.res_downscales.clear();
    options.res_downscale_until_iter.clear();
    options.sh_degree_iterations = {3, 6, 9};
    options.densify_from_iter = 1;
    options.densify_until_iter = density_end < 0 ? iterations - 1 : density_end;
    options.ema_decay = decay;
    options.densification_interval = 2;
    options.structure_densification_interval = 1000;
    options.prune_iterations.clear();
    dataset.schedule = training_schedule(options).compile(options, 1.0);
    dataset.scene_radius = 1.0;
    dataset.cameras.push_back(camera_fixture(16, 16, true, 220, 60, 60));
    dataset.cameras.push_back(camera_fixture(16, 16, false, 60, 60, 220));
    return dataset;
}

gaussian_cloud model_fixture() {
    gaussian_cloud model;
    for (int i = 0; i < 2; ++i) {
        gaussian g{};
        g.position = v3(i == 0 ? 0.0f : 0.05f, 0.0f, 0.0f);
        g.color = v3(0.5f, 0.5f, 0.5f);
        g.scale = v3(0.3f, 0.3f, 0.3f);
        g.rotation = {1.0f, 0.0f, 0.0f, 0.0f};
        g.opacity = 0.5f;
        model.items.push_back(g);
        model.raw_dc.push_back({{0.0f, 0.0f, 0.0f}});
        model.raw_opacity.push_back(0.0f);
        model.raw_scale.push_back({{std::log(0.3f), std::log(0.3f), std::log(0.3f)}});
        model.raw_rotation.push_back({{1.0f, 0.0f, 0.0f, 0.0f}});
    }
    model.sh_rest.assign(2, {});
    model.sh_rest_exponent.assign(1, {});
    model.sh_rest_exponent[0].fill(-126);
    return model;
}

void test_camera_pose_conversion() {
    TrainingCamera source = camera_fixture(16, 8, true, 0, 0, 0);
    const camera view = make_training_render_camera(source, 8, 4, v3(0.1f, 0.2f, 0.3f));
    assert(view.width == 8 && view.height == 4);
    assert(std::fabs(view.eye.x) < 1e-6f && std::fabs(view.eye.y) < 1e-6f);
    assert(std::fabs(view.eye.z - 4.0f) < 1e-6f);
    assert(std::fabs(view.target.x) < 1e-6f && std::fabs(view.target.y) < 1e-6f);
    assert(std::fabs(view.target.z - 3.0f) < 1e-6f);
    assert(std::fabs(view.up.y - 1.0f) < 1e-6f);
    const vec3 forward = v3normalize(v3sub(view.target, view.eye));
    const vec3 right = v3normalize(v3cross(forward, view.up));
    const vec3 down = v3cross(forward, right);
    assert(std::fabs(right.x - 1.0f) < 1e-6f);
    assert(std::fabs(down.y + 1.0f) < 1e-6f);
}

void test_initialize_rejects_empty_dataset() {
    Trainer trainer;
    TrainingConfig config;
    std::string error;
    TrainingDataset dataset;
    assert(!trainer.initialize(dataset, model_fixture(), config, error));
    assert(!error.empty());
}

void test_camera_batches() {
    auto dataset = dataset_fixture(6);
    dataset.cameras[1] = camera_fixture(24, 20, false, 60, 60, 220);
    Trainer trainer;
    TrainingConfig config;
    config.iterations = 6;
    std::string error;
    assert(trainer.initialize(dataset, model_fixture(), config, error));
    const std::vector<std::size_t> expected_order{0, 1};
    assert(trainer.camera_order() == expected_order);
    assert(trainer.dataset().cameras[0].image_name == "front");
    assert(trainer.dataset().cameras[1].image_name == "back");
    assert(trainer.dataset().eval_camera_count == 0);
    assert(trainer.run(error));
    for (const auto &step : trainer.history()) assert(step.views == 1);
}

void test_camera_lookahead() {
    auto dataset = dataset_fixture(6);
    dataset.schedule.resolution_scales = {2.0};
    dataset.schedule.settings[1].resolution_index = 1;
    TrainingConfig config;
    config.iterations = 6;
    std::string error;
    Trainer serial, overlapped;
    config.prepare_next_view = false;
    config.overlap_gradients = false;
    assert(serial.initialize(dataset, model_fixture(), config, error));
    config.prepare_next_view = true;
    config.overlap_gradients = true;
    assert(overlapped.initialize(dataset, model_fixture(), config, error));
    for (int iteration = 1; iteration < config.iterations; ++iteration) {
        assert(serial.run_iteration(iteration, error));
        assert(overlapped.run_iteration(iteration, error));
        assert(serial.history().back().views == 2);
        const auto &stats = serial.history().back();
        assert(stats.submit_ms > 0 && stats.update_ms >= stats.submit_ms);
        assert(stats.forward_ms > 0 && stats.backward_ms > 0 && stats.optimizer_ms > 0);
        assert(stats.overlapped_views == 0);
        assert(overlapped.history().back().overlapped_views == 1);
        assert(serial.state().densification_gradient_sum == overlapped.state().densification_gradient_sum);
        assert(serial.state().densification_gradient_max == overlapped.state().densification_gradient_max);
        assert(serial.state().model.raw_rotation == overlapped.state().model.raw_rotation);
        assert(serial.state().model.raw_opacity == overlapped.state().model.raw_opacity);
        assert(serial.history().back().loss == overlapped.history().back().loss);
        assert(serial.state().model.raw_dc == overlapped.state().model.raw_dc);
        assert(serial.state().model.raw_scale == overlapped.state().model.raw_scale);
    }
}

void test_resident_training() {
    Trainer reference, stream;
    TrainingConfig config;
    config.iterations = 13;
    std::string error;
    auto dataset = dataset_fixture(13);
    assert(reference.initialize(dataset, model_fixture(), config, error));
    assert(stream.initialize(dataset, model_fixture(), config, error));
    const auto root = std::filesystem::temp_directory_path() /
        ("instantgs_resident_" + std::to_string(std::random_device{}()));
    assert(std::filesystem::create_directory(root));
    bool deferred = false;
    auto compare = [&](const TrainingIterationStats &record, std::string &message) {
        assert(reference.run_iteration(record.iteration, message));
        assert(reference.history().back().loss == record.loss);
        deferred |= record.adam_deferred;
        if (record.iteration == 5) assert(stream.save_checkpoint(root.string(), 5, message));
        if (record.iteration % 5 == 0 || record.iteration == 12) {
            assert(!record.adam_deferred);
            assert(reference.state().model.sh_rest == stream.state().model.sh_rest);
            assert(reference.state().model.raw_scale == stream.state().model.raw_scale);
            for (std::size_t i = 0; i < reference.state().adam.size(); ++i) {
                assert(reference.state().adam[i].opacity.second_moment == stream.state().adam[i].opacity.second_moment);
                assert(reference.state().adam[i].sh_rest[0].first_moment == stream.state().adam[i].sh_rest[0].first_moment);
            }
        }
        return true;
    };
    assert(stream.run_stream(error, compare, 5));
    assert(deferred);
    Trainer interrupted;
    assert(interrupted.initialize(dataset, model_fixture(), config, error));
    assert(!interrupted.run_stream(error, [](const auto &r, auto &) { return !r.adam_deferred; }, 5));
    assert(!interrupted.save_checkpoint(root.string(), 1, error));
    assert(interrupted.load_checkpoint(root.string(), 5, error));
    assert(interrupted.run(error));
    assert(interrupted.state().model.sh_rest == stream.state().model.sh_rest);
    assert(interrupted.state().model.raw_scale == stream.state().model.raw_scale);
    std::filesystem::remove_all(root);
}

void test_frequency_dimensions() {
    TrainingConfig config;
    config.iterations = 4;
    std::string error;
    for (int size : {7, 16, 40, 96}) {
        auto dataset = dataset_fixture(4);
        dataset.cameras = {camera_fixture(size, size, true, 80, 90, 100)};
        dataset.schedule.settings[1].collect_frequency_stats = true;
        Trainer trainer;
        const bool ok = trainer.initialize(dataset, model_fixture(), config, error);
        assert(ok == (size == 40 || size == 96));
        if (!ok) assert(error.find("structure tensor") != std::string::npos);
    }
}

void test_visible_gradient_window() {
    auto dataset = dataset_fixture(6);
    dataset.schedule.density.long_axis.densify_split_threshold = 1e6;
    auto model = model_fixture();
    model.items[1].position.z = 6.0f; // behind the front camera only
    Trainer trainer;
    TrainingConfig config;
    config.iterations = 6;
    std::string error;
    if (!trainer.initialize(dataset, model, config, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        assert(false);
    }
    assert(trainer.run_iteration(1, error));
    const auto &state = trainer.state();
    assert(state.densification_view_count[0] == 2);
    assert(state.densification_view_count[1] == 1);
    // Opposite sides of a centered splat cancel only in the signed gradient.
    assert(state.densification_gradient_max[0] > state.densification_gradient_sum[0]);
    // Both visible views contribute their own norms, even for identical views.
    dataset.cameras.resize(1);
    Trainer single, repeated;
    dataset.schedule.settings[1].use_sparse_adam = false;
    dataset.schedule.settings[1].sh_degree = 1;
    assert(single.initialize(dataset, model, config, error));
    dataset.cameras.push_back(dataset.cameras.front());
    assert(repeated.initialize(dataset, model, config, error));
    assert(single.run_iteration(1, error));
    assert(repeated.run_iteration(1, error));
    const auto &dense = single.state().adam;
    assert(dense[0].dc[0].active && dense[0].dc[0].root_moment_e4m3 != 0);
    assert(dense[1].position[0].active && dense[1].position[0].updated);
    assert(dense[0].sh_rest[0].updated && !dense[1].sh_rest[0].updated);
    assert(single.state().densification_gradient_max[0] > 0);
    assert(repeated.state().densification_gradient_max[0] == 2 * single.state().densification_gradient_max[0]);
    assert(repeated.state().densification_gradient_sum[0] == 2 * single.state().densification_gradient_sum[0]);
    assert(trainer.run_iteration(2, error));
    assert(trainer.history().back().split == 0);
    for (std::size_t i = 0; i < 2; ++i) {
        assert(state.densification_gradient_sum[i] == 0);
        assert(state.densification_gradient_max[i] == 0);
        assert(state.densification_view_count[i] == 0);
        assert(state.adam[i].ever_visible);
    }
}

void test_ema_tail() {
    // With beta=1/8, inverse weights 1,8,64 fit the half residual budget; 512 does not.
    constexpr float beta = 0.125f;
    TrainingConfig config; config.iterations = 7;
    Trainer trainer, control, resumed;
    std::string error;
    if (!trainer.initialize(dataset_fixture(7, 1, beta), model_fixture(), config, error)) {
        std::fprintf(stderr, "%s\n", error.c_str()); assert(false);
    }
    assert(control.initialize(dataset_fixture(7, 1, 0), model_fixture(), config, error));
    assert(trainer.dataset().schedule.density_plan.window_steps == 5);
    std::array<std::array<float, 4>, 2> residual{};
    const auto params = [](const gaussian_cloud &m, int i) {
        return std::array<float, 4>{m.raw_opacity[i], m.raw_scale[i][0], m.raw_scale[i][1], m.raw_scale[i][2]};
    };
    for (int step = 1; step <= 6; ++step) {
        const auto before = control.state().model;
        assert(control.run_iteration(step, error));
        assert(trainer.run_iteration(step, error));
        const auto &state = trainer.state();
        if (step == 3) {
            const auto root = std::filesystem::temp_directory_path() /
                ("instantgs-resume-" + std::to_string(std::random_device{}()));
            assert(std::filesystem::create_directory(root));
            assert(trainer.save_checkpoint(root.string(), step, error));
            config.model_path = root.string();
            config.resume_iteration = step;
            assert(resumed.initialize(dataset_fixture(7, 1, beta), {}, config, error));
            std::filesystem::remove_all(root);
        } else if (step > 3) {
            assert(resumed.run_iteration(step, error));
            assert(resumed.history().back().loss == trainer.history().back().loss);
        }
        if (step >= 3) {
            const auto &other = resumed.state();
            assert(other.ema_opacity_logits == state.ema_opacity_logits && other.ema_log_scale == state.ema_log_scale);
            assert(other.model.raw_opacity == state.model.raw_opacity && other.model.raw_scale == state.model.raw_scale);
            assert(other.model.raw_dc == state.model.raw_dc && other.model.sh_rest == state.model.sh_rest);
            assert(other.adam_step == state.adam_step && other.moment_start_step == state.moment_start_step);
            for (std::size_t i = 0; i < state.adam.size(); ++i)
                assert(other.adam[i].opacity.second_moment == state.adam[i].opacity.second_moment);
        }
        assert(state.ema_opacity_logits.size() == (step == 6 ? 0 : 2));
        assert(state.ema_log_scale.size() == state.ema_opacity_logits.size());
        for (int i = 0; i < 2; ++i) {
            const auto old = params(before, i), raw = params(control.state().model, i), actual = params(state.model, i);
            for (int k = 0; k < 4; ++k) {
                float &r = residual[i][k];
                if (step == 5) r = round_to_half(r / 512.f);
                if (step > 1) r = round_to_half(std::fma(old[k] - raw[k], std::ldexp(1.f, 3*((step-2)%3)), r));
                if (step < 6) {
                    assert(actual[k] == raw[k]);
                    assert((k ? state.ema_log_scale[i][k-1] : state.ema_opacity_logits[i]) == r);
                } else {
                    assert(std::fabs(actual[k] - std::fma(beta*beta, r, raw[k])) < 1e-6f);
                }
            }
        }
    }
    assert(residual[0][0] != 0);
    const auto committed = trainer.state().model;
    assert(trainer.run(error));
    assert(trainer.state().model.raw_opacity == committed.raw_opacity);
    assert(trainer.state().model.raw_scale == committed.raw_scale);
}

void test_trainer_runs_steps_and_checkpoint() {
    Trainer trainer;
    TrainingConfig config;
    config.iterations = 4;
    config.seed = 7;
    std::string error;
    if (!trainer.initialize(dataset_fixture(4), model_fixture(), config, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        assert(false);
    }
    const gaussian_cloud initial = trainer.state().model;
    std::vector<int> updates;
    const auto after_update = [&](const TrainingIterationStats &record, std::string &message) {
        assert(trainer.state().iteration == static_cast<std::uint64_t>(record.iteration));
        assert(trainer.history().back().loss == record.loss);
        updates.push_back(record.iteration);
        if (record.iteration != 2) return true;
        message = "checkpoint failed";
        return false;
    };
    assert(!trainer.run(error, after_update));
    assert(error == "checkpoint failed");
    assert(trainer.state().iteration == 2);
    assert(trainer.run(error, after_update));
    assert((updates == std::vector<int>{1, 2, 3}));
    assert(trainer.history().size() == 3);
    for (const TrainingIterationStats &record : trainer.history()) {
        assert(std::isfinite(record.loss));
        assert(record.loss >= 0.0);
        assert(record.views == 2);
        assert(record.gaussians >= 2);
    }
    bool changed = false;
    for (std::size_t i = 0; i < initial.items.size(); ++i) {
        if (initial.items[i].position.x != trainer.state().model.items[i].position.x ||
            initial.raw_opacity[i] != trainer.state().model.raw_opacity[i] ||
            initial.raw_dc[i] != trainer.state().model.raw_dc[i]) changed = true;
    }
    assert(changed);
    const std::size_t final_count = trainer.state().model.items.size();
    const std::filesystem::path root =
        std::filesystem::temp_directory_path() / "instantgs_training_loop_checkpoint";
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    trainer.state().iteration = 4;
    assert(trainer.save_checkpoint(root.string(), 4, error));
    TrainingModelState loaded;
    assert(training_checkpoint_load(root.string(), 4, loaded, error));
    assert(loaded.iteration == 4);
    assert(loaded.adam_step == trainer.state().adam_step);
    assert(loaded.model.items.size() == final_count);
    assert(loaded.model.raw_opacity == trainer.state().model.raw_opacity);
    assert(loaded.model.raw_scale == trainer.state().model.raw_scale);
    assert(loaded.adam.size() == trainer.state().adam.size());
    assert(loaded.model.sh_rest_exponent == trainer.state().model.sh_rest_exponent);
    std::filesystem::remove_all(root, ec);
}

void test_evaluation_metrics() {
    const std::filesystem::path root =
        std::filesystem::temp_directory_path() / "instantgs_eval_fixture";
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    std::filesystem::create_directories(root / "images");
    const std::uint8_t pixels[] = {128, 128, 128, 128, 128, 128,
                                   128, 128, 128, 128, 128, 128};
    std::string error;
    assert(write_png((root / "images" / "eval.png").string(), pixels, 2, 2, error));
    SceneData scene;
    scene.image_folder = (root / "images").string();
    scene.metadata.eval_rows = {0};
    SceneCamera metadata;
    metadata.name = "eval.png";
    metadata.image_name = "eval";
    metadata.width = 2;
    metadata.height = 2;
    metadata.fov_x = metadata.fov_y = 0.7853981633974483;
    metadata.world_pose = {{{{1.0, 0.0, 0.0, 0.0}},
                            {{0.0, -1.0, 0.0, 0.0}},
                            {{0.0, 0.0, -1.0, 4.0}},
                            {{0.0, 0.0, 0.0, 1.0}}}};
    scene.metadata.cameras.push_back(metadata);
    gaussian_cloud model;
    VulkanContext context;
    VulkanForwardPipeline pipeline;
    assert(context.initialize(error));
    assert(pipeline.initialize(context, error));
    assert(!pipeline.using_cpu_fallback());
    EvaluationMetrics metrics;
    assert(evaluate_views(pipeline, model, scene, v3(128.0f / 255.0f,
        128.0f / 255.0f, 128.0f / 255.0f), 0, metrics, error));
    assert(metrics.views == 1);
    const auto frames = root / "test" / "ours_1";
    metadata.image_name = "a\"\\\n";
    scene.metadata.cameras.push_back(metadata);
    scene.metadata.eval_rows.push_back(1);
    metadata.image_name = "train";
    scene.metadata.cameras.push_back(metadata);
    scene.metadata.train_rows.push_back(2);
    EvaluationMetrics exported;
    assert(evaluate_views(pipeline, model, scene, v3(0,0,0), 0, exported, error, {}, frames.string(), false));
    assert(std::filesystem::is_regular_file(frames / "renders" / "00000.png"));
    assert(std::filesystem::is_regular_file(frames / "gt" / "00000.png"));
    assert(exported.views == 2 && exported.ssim == 0);
    std::ifstream input(frames / "cameras.json");
    assert(input);
    const std::string manifest((std::istreambuf_iterator<char>(input)), {});
    const auto first = manifest.find(R"("name":"a\"\\\u000a")");
    const auto second = manifest.find(R"("name":"eval")");
    const auto train = manifest.find(R"("name":"train")");
    assert(first < manifest.find("gt/00000.png") && manifest.find("renders/00000.png") < second);
    assert(second < manifest.find("gt/00001.png") && manifest.find("renders/00001.png") < train);
    assert(train != std::string::npos && manifest.find(".png", train) == std::string::npos);
    assert(manifest.find(R"("eye":[0,0,4])") != std::string::npos);
    assert(manifest.find(R"("forward":[0,0,-1])") != std::string::npos);
    input.close();
    assert(std::isinf(metrics.psnr));
    assert(std::fabs(metrics.ssim - 1.0) < 1e-5);
    std::filesystem::remove_all(root, ec);
}

void test_training_converges_with_sh() {
    TrainingDataset dataset = dataset_fixture();
    ScheduleOptions options;
    options.iterations = 12;
    options.densify_from_iter = 100;
    options.densify_until_iter = 100;
    options.batch_sizes = {2};
    options.batch_size_until_iter.clear();
    options.res_downscales.clear();
    options.res_downscale_until_iter.clear();
    options.sh_degree_iterations = {3, 6, 9};
    options.prune_iterations.clear();
    dataset.schedule = training_schedule(options).compile(options, 1.0);
    Trainer trainer;
    TrainingConfig config;
    config.iterations = 12;
    config.seed = 11;
    std::string error;
    if (!trainer.initialize(dataset, model_fixture(), config, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        assert(false);
    }
    const auto initial_sh = trainer.state().model.sh_rest[0];
    assert(trainer.run(error));
    assert(trainer.history().size() == 11);
    assert(trainer.history().back().sh_degree == 3);
    assert(trainer.history().back().loss < trainer.history().front().loss);
    bool sh_changed = false;
    for (std::size_t k = 0; k < 45; ++k)
        if (trainer.state().model.sh_rest[0][k] != initial_sh[k]) sh_changed = true;
    assert(sh_changed);
}

} // namespace

int main() {
    VulkanContext probe;
    std::string reason;
    if (!probe.initialize(reason)) {
        std::fprintf(stderr, "%s\n", reason.c_str());
        return 77;
    }
    probe.reset();
#if defined(INSTANTGS_TEST_EVALUATION)
    test_evaluation_metrics();
#elif defined(INSTANTGS_TEST_SH_CONVERGENCE)
    test_training_converges_with_sh();
#else
    test_camera_pose_conversion();
    test_initialize_rejects_empty_dataset();
    test_camera_batches();
    test_camera_lookahead();
    test_resident_training();
    {
        auto dataset = dataset_fixture(10);
        dataset.eval_camera_count = 3;
        dataset.cameras.clear();
        for (int i = 0; i < 7; ++i)
            dataset.cameras.push_back(camera_fixture(i % 2 ? 24 : 16, 16, true, 0, 0, 0));
        Trainer trainer;
        TrainingConfig config;
        config.iterations = 10;
        std::string error;
        assert(trainer.initialize(dataset, model_fixture(), config, error));
        // Seed zero: train shuffle, held-out shuffle, then same-shape stack draws.
        const std::vector<std::vector<std::size_t>> expected{
            {}, {4,2}, {1,5}, {0,6}, {3,5}, {4,2}, {3,1}, {6,0}, {3,5}, {0,6}};
        assert(trainer.camera_batches() == expected);
    }
    test_frequency_dimensions();
    test_visible_gradient_window();
    test_ema_tail();
    test_trainer_runs_steps_and_checkpoint();
#endif
}
