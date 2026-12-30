#include "training_loop.hpp"

#include "image.hpp"
#include "python_random.hpp"
#include "parallel.hpp"
#include "structure_stats.hpp"
#include <cstring>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <map>
#include <future>
#include <chrono>

namespace instantgs {
namespace {

bool fail(std::string &error, const char *message) {
    error = message;
    return false;
}

void add_gradient(GaussianParameterGradient &sum, const GaussianParameterGradient &value) {
    using Mask = GaussianParameterGradient::RenderMask;
    if (sum.render_mask != Mask::Active)
        sum.render_mask = value.render_mask == Mask::Active ? Mask::Active : Mask::Inactive;
    sum.position = v3add(sum.position, value.position);
    sum.dc = v3add(sum.dc, value.dc);
    sum.opacity_logit += value.opacity_logit;
    sum.log_scale = v3add(sum.log_scale, value.log_scale);
    for (std::size_t k = 0; k < sum.sh_rest.size(); ++k) sum.sh_rest[k] += value.sh_rest[k];
    for (std::size_t k = 0; k < sum.rotation.size(); ++k) sum.rotation[k] += value.rotation[k];
}

} // namespace

bool Trainer::initialize(TrainingDataset dataset, gaussian_cloud initial_model,
                         const TrainingConfig &config, std::string &error,
                         VulkanContext context) {
    const CompiledSchedule schedule = dataset.schedule;
    return initialize(std::move(dataset), std::move(initial_model), schedule, config, error, std::move(context));
}

bool Trainer::initialize(TrainingDataset dataset, gaussian_cloud initial_model,
                         const CompiledSchedule &schedule, const TrainingConfig &config,
                         std::string &error, VulkanContext context) {
    initialized_ = false;
    error.clear();
    if (dataset.cameras.empty()) return fail(error, "training requires at least one camera");
    if (config.iterations < 1) return fail(error, "training iterations must be positive");
    if (schedule.settings.size() < 2 || schedule.settings.size() < static_cast<std::size_t>(config.iterations))
        return fail(error, "training schedule has too few iteration settings");
    if (!std::isfinite(dataset.scene_radius) || dataset.scene_radius <= 0.0)
        return fail(error, "training scene radius must be finite and positive");
    if (!std::isfinite(config.background.x) || !std::isfinite(config.background.y) ||
        !std::isfinite(config.background.z))
        return fail(error, "training background must be finite");
    if (config.resume_iteration > 0 && config.resume_iteration > static_cast<std::uint64_t>(config.iterations))
        return fail(error, "resume iteration must not exceed total iterations");

    dataset.schedule = schedule;
    dataset.schedule.density.optimizer_beta2 = config.adam.beta2;
    const double beta = static_cast<float>(schedule.ema_decay);
    if (schedule.density_plan.window_steps > 0) {
        if (!(beta > 0 && beta < 1)) return fail(error, "invalid EMA decay");
        // Limit inverse weights so a residual of 256 fits in FP16.
        ema_segment_steps_ = 1 + static_cast<int>(std::log(65504.0 / 256.0) / -std::log(beta));
    } else ema_segment_steps_ = 1;
    dataset_ = std::move(dataset);
    config_ = config;
    history_.clear();
    target_cache_.clear();
    plan_camera_batches();
    for (int step = 1; step < config.iterations; ++step) {
        const auto &settings = schedule.settings[step];
        if (!settings.collect_frequency_stats) continue;
        double scale;
        if (!view_resolution(settings.resolution_index, scale, error)) return false;
        for (auto index : camera_batches_[step]) {
            const auto &source = dataset_.cameras[index];
            const int w = std::max(1, int(std::nearbyint(source.width / scale)));
            const int h = std::max(1, int(std::nearbyint(source.height / scale)));
            if (!validate_structure_shape(w, h, error)) return false;
        }
    }

    pipeline_.reset();
    optimizer_.reset();
    loss_.reset();
    ema_.reset();
    prune_scorer_.reset();
    context_ = std::move(context);
    if (!context_.ready() && !context_.initialize(error)) {
        error = "Vulkan training backend unavailable: " + error;
        return false;
    }
    if (!pipeline_.initialize(context_, error)) {
        error = "Vulkan training pipeline setup failed: " + error;
        return false;
    }
    if (pipeline_.using_cpu_fallback()) {
        error = "Vulkan training requires a Vulkan compute device; CPU fallback is not used for training: " +
                pipeline_.backend_status();
        pipeline_.reset();
        context_.reset();
        return false;
    }
    pipeline_.compact_box_mult = config.compact_box_mult;
    if (!config_.overlap_gradients.has_value())
        config_.overlap_gradients = device_type() != VK_PHYSICAL_DEVICE_TYPE_CPU;
    if (config_.resume_iteration > 0) {
        if (!training_checkpoint_load(config_.model_path, config_.resume_iteration, state_, error)) {
            pipeline_.reset();
            context_.reset();
            return false;
        }
        if (state_.iteration > config_.resume_iteration ||
            state_.adam_step > state_.iteration ||
            (state_.adam_step != state_.iteration && state_.adam_step + 1 != state_.iteration)) {
            pipeline_.reset();
            context_.reset();
            return fail(error, "optimizer checkpoint counters do not match the resume iteration");
        }
    } else if (!initialize_adam_state(initial_model, state_, error)) {
        pipeline_.reset();
        context_.reset();
        return false;
    }

    if (state_.moment_start_step.size() != state_.model.items.size())
        state_.moment_start_step.assign(state_.model.items.size(), 0);
    if (state_.densification_gradient_sum.size() != state_.model.items.size())
        state_.densification_gradient_sum.assign(state_.model.items.size(), 0.0f);
    if (state_.densification_gradient_max.size() != state_.model.items.size())
        state_.densification_gradient_max.assign(state_.model.items.size(), 0.0f);
    if (state_.densification_view_count.size() != state_.model.items.size())
        state_.densification_view_count.assign(state_.model.items.size(), 0.0f);
    state_.parent_index.resize(state_.model.items.size());
    std::iota(state_.parent_index.begin(), state_.parent_index.end(), 0);
    if (!loss_.emplace().initialize(context_, error) ||
        !optimizer_.emplace().initialize(context_, error) ||
        !prune_scorer_.emplace().initialize(context_, error) ||
        !ema_.initialize(context_, "ema.comp.spv", 12, error)) return false;
    target_cache_.resize(1 + dataset_.schedule.resolution_scales.size());
    initialized_ = true;
    return true;
}

void Trainer::plan_camera_batches() {
    PythonRandom rng(config_.seed);
    camera_order_.resize(dataset_.cameras.size());
    std::iota(camera_order_.begin(), camera_order_.end(), std::size_t{0});
    rng.shuffle(camera_order_);
    // Scene shuffles held-out rows before the first training stack refill.
    for (auto n = dataset_.eval_camera_count; n > 1; --n) rng.randbelow(n);
    std::vector<std::size_t> stack(camera_order_.rbegin(), camera_order_.rend());
    const auto shape = [&](std::size_t row) {
        const auto &camera = dataset_.cameras[row];
        return std::make_pair(camera.width, camera.height);
    };
    std::map<std::pair<int, int>, int> counts;
    for (auto row : camera_order_) ++counts[shape(row)];
    camera_batches_.assign(config_.iterations, {});
    auto refill = [&] {
        auto rows = camera_order_;
        rng.shuffle(rows);
        stack.insert(stack.begin(), rows.rbegin(), rows.rend());
    };
    for (int step = 1; step < config_.iterations; ++step) {
        if (stack.empty()) refill();
        auto &batch = camera_batches_[step];
        batch.push_back(stack.back());
        stack.pop_back();
        const auto key = shape(batch.front());
        const int size = std::min(counts.at(key), dataset_.schedule.settings[step].batch_size);
        while (static_cast<int>(batch.size()) < size) {
            std::size_t match = stack.size();
            for (std::size_t j = stack.size(); j > 0; --j) {
                const auto candidate = stack[j - 1];
                if (shape(candidate) == key &&
                    std::find(batch.begin(), batch.end(), candidate) == batch.end()) {
                    match = j - 1;
                    break;
                }
            }
            if (match == stack.size()) { refill(); continue; }
            batch.push_back(stack[match]);
            stack[match] = stack.back();
            stack.pop_back();
        }
    }
}

bool Trainer::view_resolution(int resolution_index, double &scale, std::string &error) const {
    scale = 1.0;
    if (resolution_index < 0 || resolution_index > static_cast<int>(dataset_.schedule.resolution_scales.size()))
        return fail(error, "training resolution index is outside the schedule");
    if (resolution_index > 0)
        scale = dataset_.schedule.resolution_scales[static_cast<std::size_t>(resolution_index - 1)];
    if (!(scale >= 1.0) || !std::isfinite(scale))
        return fail(error, "training resolution scale is invalid");
    return true;
}

const TrainingCamera *Trainer::camera_at_resolution(std::size_t camera_index,
                                                    int resolution_index, std::string &error) {
    if (camera_index >= dataset_.cameras.size()) {
        fail(error, "training camera index is out of range");
        return nullptr;
    }
    if (resolution_index < 0 || resolution_index >= static_cast<int>(target_cache_.size()))
        return nullptr;
    if (resolution_index == 0) return &dataset_.cameras[camera_index];
    auto &cache = target_cache_[static_cast<std::size_t>(resolution_index)];
    if (cache.empty()) cache.resize(dataset_.cameras.size());
    if (!cache[camera_index].target_rgb8.empty()) return &cache[camera_index];

    const TrainingCamera &source = dataset_.cameras[camera_index];
    TrainingCamera view = source;
    if (resolution_index > 0) {
        double scale = 1.0;
        if (!view_resolution(resolution_index, scale, error)) return nullptr;
        const int width = std::max(1, static_cast<int>(std::nearbyint(source.width / scale)));
        const int height = std::max(1, static_cast<int>(std::nearbyint(source.height / scale)));
        if (width != source.width || height != source.height) {
            rgb_image full;
            full.width = source.width;
            full.height = source.height;
            full.rgb = source.target_rgb8;
            rgb_image resized;
            if (!resize_rgb8(full, width, height, resized, error)) return nullptr;
            view.width = resized.width;
            view.height = resized.height;
            view.target_rgb8 = std::move(resized.rgb);
        }
    }
    cache[camera_index] = std::move(view);
    return &cache[camera_index];
}

bool Trainer::run_iteration(int iteration, std::string &error) {
    return step(iteration, false, error);
}

bool Trainer::step(int iteration, bool stream, std::string &error) {
    error.clear();
    if (!initialized_) return fail(error, "trainer is not initialized");
    if (iteration < 1 || iteration >= config_.iterations)
        return fail(error, "training iteration is outside the compiled schedule");
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const auto elapsed = [](Clock::time_point since) {
        return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
    };
    TrainingIterationStats record;
    context_.submit_ms = 0;
    const IterationSettings &settings = dataset_.schedule.settings[static_cast<std::size_t>(iteration)];
    if (settings.sh_degree < 0 || settings.sh_degree > 3)
        return fail(error, "iteration SH degree is outside the supported range");
    double resolution_scale = 1.0;
    if (!view_resolution(settings.resolution_index, resolution_scale, error)) return false;

    const std::size_t gaussian_count = state_.model.items.size();
    const DensityStep &density_step = dataset_.schedule.density_plan.steps[
        static_cast<std::size_t>(iteration)];
    const bool collect_statistics = settings.collect_densification_stats &&
        iteration <= dataset_.schedule.density.densification_stats_until_iter;
    if (collect_statistics && (state_.densification_gradient_sum.size() != gaussian_count ||
                               state_.densification_gradient_max.size() != gaussian_count ||
                               state_.densification_view_count.size() != gaussian_count)) {
        state_.densification_gradient_sum.assign(gaussian_count, 0.0f);
        state_.densification_gradient_max.assign(gaussian_count, 0.0f);
        state_.densification_view_count.assign(gaussian_count, 0.0f);
        state_.parent_index.resize(gaussian_count);
        std::iota(state_.parent_index.begin(), state_.parent_index.end(), 0);
    }
    const auto &views = camera_batches_[iteration];
    std::vector<GaussianParameterGradient> accumulated(gaussian_count);
    double total_loss = 0.0;
    std::uint64_t draw = 8ull * iteration;
    // Vulkan stays on the submitting thread. One ordered CPU consumer can trail it by one view.
    const float depth_scale = static_cast<float>(dataset_.scene_radius);
    std::future<PreparedProjection> pending;
    std::future<std::string> consumer;
    auto join_consumer = [&] {
        if (consumer.valid()) error = consumer.get();
        return error.empty();
    };
    for (std::size_t index = 0; index < views.size(); ++index) {
        const TrainingCamera *target = camera_at_resolution(views[index], settings.resolution_index, error);
        if (!target) return false;
        const camera view = make_training_render_camera(*target, target->width, target->height,
                                                        config_.background);
        const auto forward_start = Clock::now();
        PreparedProjection prepared;
        if (pending.valid()) prepared = pending.get();
        if (config_.prepare_next_view && index + 1 < views.size() && gaussian_count) {
            const auto *next = camera_at_resolution(views[index + 1], settings.resolution_index, error);
            if (!next) return false;
            const auto next_view = make_training_render_camera(*next, next->width, next->height, config_.background);
            try {
                pending = std::async(std::launch::async, prepare_projection, std::cref(state_.model),
                                     next_view, settings.sh_degree, depth_scale);
            } catch (const std::system_error &) {
                // No worker available: pack inline when this view is reached.
            }
        }
        VulkanForwardRetainedState retained;
        if (!pipeline_.render_training_view(state_.model, view, settings.sh_degree, retained, error,
                                             depth_scale, prepared.inputs.empty() ? nullptr : &prepared))
            return false;
        const std::size_t pixels = static_cast<std::size_t>(target->width) * target->height;
        if (retained.image_chw.size() != pixels * 3 || target->target_rgb8.size() != pixels * 3)
            return fail(error, "rendered image does not match the training target");
        record.forward_ms += elapsed(forward_start);
        const auto loss_start = Clock::now();
        // The reference stores the training image and its backward input in FP16 planes.
        round_to_half_inplace(retained.image_chw);

        float view_loss = 0.0f;

        // The reference scales each view by pixel_gradient_scale(H*W); its 1/views and
        // view-count factors cancel, so views are accumulated without an extra divide.
        TrainingLossConfig loss_config{
            config_.loss, pixel_gradient_scale(target->width * target->height)};
        std::vector<float> pixel_gradient;
        if (!loss_->compute(retained.image_chw, *target, loss_config, pixel_gradient, error, &view_loss))
            return false;
        total_loss += view_loss;
        round_to_half_inplace(pixel_gradient);
        record.loss_ms += elapsed(loss_start);
        const auto backward_start = Clock::now();
        std::vector<ProjectedGradient> partials;
        std::vector<ProjectedSplat> unused;
        if (!pipeline_.backward_projected(state_.model, view, pixel_gradient, settings.sh_degree,
                                          &retained, unused, partials, error)) return false;
        record.backward_ms += elapsed(backward_start);
        if (!join_consumer()) return false;
        // Only host data crosses threads. The next render may overwrite all device scratch.
        auto consume = [&, view, target, retained = std::move(retained), partials = std::move(partials),
                        pixel_gradient = std::move(pixel_gradient)]() -> std::string {
            std::string failure;
            std::vector<GaussianParameterGradient> view_gradient;
            if (!VulkanForwardPipeline::chain_gradients(state_.model, view, settings.sh_degree,
                                                        retained.projected, partials, view_gradient, failure))
                return failure;
            parallel_ranges(gaussian_count, [&](std::size_t begin, std::size_t end) {
                for (std::size_t i = begin; i < end; ++i)
                    add_gradient(accumulated[i], view_gradient[i]);
            });
            if (!settings.use_sparse_adam) {
                for (const auto &splat : retained.projected)
                    if (splat.value.visible)
                        accumulated[splat.source_index].render_mask = GaussianParameterGradient::RenderMask::Active;
            }
            if (settings.entropy_weight > 0) {
                const auto visible = std::count_if(retained.projected.begin(), retained.projected.end(),
                    [](const ProjectedSplat &splat) { return splat.value.visible != 0; });
                if (visible) {
                    const float reciprocal = 1.f / static_cast<float>(visible);
                    for (const auto &splat : retained.projected)
                        if (splat.value.visible) accumulated[splat.source_index].entropy_inverse_counts += reciprocal;
                }
            }
            if (settings.collect_frequency_stats)
                collect_structure_stats(state_, retained, view, target->target_rgb8, pixel_gradient,
                                        dataset_.schedule.density, &view_gradient, config_.seed ^ draw++);
            if (collect_statistics) {
                const float inv_scale = 1.0f / pixel_gradient_scale(target->width * target->height);
                for (const auto &splat : retained.projected) {
                    if (!splat.value.visible) continue;
                    const auto i = splat.source_index;
                    state_.densification_gradient_sum[i] += view_gradient[i].projected_mean_magnitude * inv_scale;
                    // Accumulate absolute-gradient norms, not the peak across views.
                    state_.densification_gradient_max[i] += view_gradient[i].projected_mean_abs_magnitude * inv_scale;
                    state_.densification_view_count[i] += 1.0f;
                    state_.adam[i].ever_visible = true;
                }
            }
            return {};
        };
        if (*config_.overlap_gradients && index + 1 < views.size()) {
            consumer = std::async(std::launch::async | std::launch::deferred, std::move(consume));
            if (consumer.wait_for(std::chrono::seconds(0)) != std::future_status::deferred)
                ++record.overlapped_views;
        } else {
            error = consume();
            if (!error.empty()) return false;
        }
    }
    const auto optimizer_start = Clock::now();
    AdamConfig adam = config_.adam;
    adam.scale_regularization = settings.scale_reg;
    adam.opacity_entropy_weight = static_cast<float>(settings.entropy_weight);
    adam.position_lr_spatial_scale = static_cast<float>(dataset_.scene_radius);
    adam.opacity_prune_min = static_cast<float>(dataset_.schedule.density.long_axis.densify_prune_min_opacity);
    adam.maximum_scale = static_cast<float>(dataset_.schedule.density.prune_max_scale);
    const std::uint64_t total_iterations = static_cast<std::uint64_t>(
        std::max(config_.iterations - 1, iteration));
    // The schedule changes the update mask, not the E4M3 storage format.
    if (!settings.use_sparse_adam) {
        using Mask = GaussianParameterGradient::RenderMask;
        for (auto &g : accumulated)
            if (g.render_mask != Mask::Active) g.render_mask = Mask::MainOnly;
    }
    const auto &plan = dataset_.schedule.density_plan;
    float ema_weight = 0;
    if (!state_.ema_opacity_logits.empty() || !state_.ema_log_scale.empty()) {
        const int offset = iteration - plan.tail_start - 1;
        if (offset < 0 || offset >= plan.window_steps || state_.ema_opacity_logits.size() != gaussian_count ||
            state_.ema_log_scale.size() != gaussian_count)
            return fail(error, "EMA state does not match the scheduled window");
        const int local = offset % ema_segment_steps_;
        if (offset && !local && !ema_step(offset, false, error)) return false;
        ema_weight = static_cast<float>(std::pow(double(float(dataset_.schedule.ema_decay)), -local));
    }
    optimizer_->set_ema_weight(ema_weight);
    // CPU topology changes and layout transitions require a complete moment snapshot.
    const bool defer_moments = stream && !density_step.scheduled && iteration + 1 < config_.iterations &&
        dataset_.schedule.settings[iteration + 1].sh_degree == settings.sh_degree &&
        (state_.ema_opacity_logits.empty() || iteration - plan.tail_start < plan.window_steps);
    if (!optimizer_->update(state_, accumulated, static_cast<std::uint64_t>(iteration), total_iterations,
                     settings.sh_degree, adam, error, defer_moments))
        return false;
    record.adam_deferred = optimizer_->moments_pending();
    if (!state_.ema_opacity_logits.empty() &&
        iteration - dataset_.schedule.density_plan.tail_start >= dataset_.schedule.density_plan.window_steps &&
        !ema_step(iteration - plan.tail_start, true, error)) return false;
    record.optimizer_ms = elapsed(optimizer_start);
    record.iteration = iteration;
    record.sh_degree = settings.sh_degree;
    record.views = static_cast<int>(views.size());
    record.loss = total_loss / static_cast<double>(views.size());
    record.gaussians = gaussian_count;
    if (density_step.scheduled) {
        DensificationResult density_result;
        if (!instantgs::apply_densification_event(state_, density_step, dataset_.schedule.density,
                                 static_cast<float>(dataset_.scene_radius), density_result, error, &*prune_scorer_))
            return false;
        record.pruned = density_result.pruned;
        record.split = density_result.split;
        record.gaussians = density_result.after;
        if (density_step.invalidates_tile_order) {
            for (auto &cache : target_cache_) cache.clear();
        }
        // Each density gather starts a new window even when no parent qualified.
        if (density_step.moves_gaussians) {
            state_.densification_gradient_sum.assign(state_.model.items.size(), 0.0f);
            state_.densification_gradient_max.assign(state_.model.items.size(), 0.0f);
            state_.densification_view_count.assign(state_.model.items.size(), 0.0f);
            state_.parent_index.resize(state_.model.items.size());
            std::iota(state_.parent_index.begin(), state_.parent_index.end(), 0);
        }
    }
    if (density_step.ema_order != EmaOrder::None && dataset_.schedule.density_plan.window_steps > 0) {
        state_.ema_opacity_logits.assign(state_.model.items.size(), 0);
        state_.ema_log_scale.assign(state_.model.items.size(), {});
    }
    record.update_ms = elapsed(start);
    record.submit_ms = context_.submit_ms;
    history_.push_back(record);
    return true;
}

bool Trainer::ema_step(int steps, bool commit, std::string &error) {
    const auto count = state_.model.items.size();
    if (steps < 1 || steps > dataset_.schedule.density_plan.window_steps ||
        state_.ema_opacity_logits.size() != count || state_.ema_log_scale.size() != count)
        return fail(error, "EMA state does not match the scheduled window");
    const int local = 1 + (steps - 1) % ema_segment_steps_;
    const float weight = static_cast<float>(std::pow(double(float(dataset_.schedule.ema_decay)), local));
    struct Push { std::uint32_t count; float weight; std::uint32_t commit; };
    constexpr std::size_t batch = 65535 * 64;
    for (std::size_t base = 0; base < count; base += batch) {
        const auto n = static_cast<std::uint32_t>(std::min(batch, count - base));
        Push push{n, weight, commit};
        std::vector<std::uint32_t> input(n * 8), output(n * 4);
        for (std::size_t j = 0; j < n; ++j) {
            const auto i = base + j;
            auto *row = input.data() + j * 8;
            std::memcpy(row, &state_.model.raw_opacity[i], 4);
            std::memcpy(row + 1, state_.model.raw_scale[i].data(), 12);
            std::memcpy(row + 4, &state_.ema_opacity_logits[i], 4);
            std::memcpy(row + 5, state_.ema_log_scale[i].data(), 12);
        }
        if (!dispatch_words(ema_, input, output, &push, (n + 63) / 64, error)) return false;
        auto &opacity = commit ? state_.model.raw_opacity : state_.ema_opacity_logits;
        auto &scale = commit ? state_.model.raw_scale : state_.ema_log_scale;
        for (std::size_t j = 0; j < n; ++j) {
            const auto i = base + j;
            std::memcpy(&opacity[i], output.data() + 4*j, 4);
            std::memcpy(scale[i].data(), output.data() + 4*j + 1, 12);
            if (commit) {
                state_.model.items[i].opacity = sigmoid_f(opacity[i]);
                state_.model.items[i].scale = v3(std::exp(scale[i][0]), std::exp(scale[i][1]), std::exp(scale[i][2]));
            }
        }
    }
    if (commit) {
        state_.ema_opacity_logits.clear();
        state_.ema_log_scale.clear();
    }
    return true;
}

VkPhysicalDeviceType Trainer::device_type() const noexcept {
    if (!context_.ready()) return VK_PHYSICAL_DEVICE_TYPE_OTHER;
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(context_.physical_device(), &properties);
    return properties.deviceType;
}

bool Trainer::run(std::string &error, const PostUpdate &after_update) {
    return run_stream(error, after_update, after_update ? 1 : config_.iterations);
}

bool Trainer::run_stream(std::string &error, const PostUpdate &after_update, int checkpoint_interval) {
    if (checkpoint_interval < 1) return fail(error, "checkpoint interval must be positive");
    error.clear();
    if (!initialized_) return fail(error, "trainer is not initialized");
    const int start = state_.iteration > 0 ? static_cast<int>(state_.iteration) + 1 : 1;
    for (int iteration = start; iteration < config_.iterations; ++iteration) {
        if (!step(iteration, iteration % checkpoint_interval != 0, error)) return false;
        if (after_update && !after_update(history_.back(), error)) {
            if (error.empty()) error = "training post-update callback failed";
            return false;
        }
    }
    if (state_.iteration == 0 && config_.iterations == 1) state_.iteration = 1;
    if (!state_.ema_opacity_logits.empty() && !ema_step(static_cast<int>(state_.iteration) - dataset_.schedule.density_plan.tail_start, true, error)) return false;
    return true;
}

bool Trainer::load_checkpoint(const std::string &model_path, int iteration,
                              std::string &error) {
    if (!initialized_) return fail(error, "trainer is not initialized");
    if (iteration < 1 || iteration > config_.iterations)
        return fail(error, "resume iteration must be in [1, total iterations]");
    TrainingModelState loaded;
    if (!training_checkpoint_load(model_path, static_cast<std::uint64_t>(iteration), loaded, error))
        return false;
    if (loaded.iteration > static_cast<std::uint64_t>(iteration) ||
        loaded.adam_step > loaded.iteration ||
        (loaded.adam_step != loaded.iteration && loaded.adam_step + 1 != loaded.iteration))
        return fail(error, "optimizer checkpoint is missing matching Adam step state");
    optimizer_->discard_state();
    state_ = std::move(loaded);
    state_.parent_index.resize(state_.model.items.size());
    std::iota(state_.parent_index.begin(), state_.parent_index.end(), 0);
    for (auto &cache : target_cache_) cache.clear();
    history_.clear();
    error.clear();
    return true;
}

bool Trainer::save_checkpoint(const std::string &model_path, int iteration,
                              std::string &error) const {
    if (optimizer_ && optimizer_->moments_pending())
        return fail(error, "checkpoint requires a synchronized Adam step");
    if (iteration < 1) return fail(error, "checkpoint iteration must be positive");
    return training_checkpoint_save(model_path, static_cast<std::uint64_t>(iteration), state_, error);
}

} // namespace instantgs
