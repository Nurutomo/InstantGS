#include "schedule.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

namespace instantgs {
namespace {

void require(bool condition, const char* option, const char* expected) {
    if (!condition) {
        throw std::invalid_argument(std::string("argument ") + option + ": must be " + expected);
    }
}

bool strictly_increasing(const std::vector<int>& values) {
    for (std::size_t i = 1; i < values.size(); ++i)
        if (!(values[i - 1] < values[i])) return false;
    return true;
}

}  // namespace

void validate_schedule_options(const ScheduleOptions& opt) {
    require(opt.iterations >= 1, "--iterations", "at least 1");
    require(opt.freq_stats_interval >= 1, "--freq_stats_interval", "at least 1");
    require(opt.densification_interval >= 1, "--densification_interval", "at least 1");
    require(opt.structure_densification_interval >= 1,
            "--structure_densification_interval", "at least 1");
    require(opt.opacity_entropy_stride >= 1, "--opacity_entropy_stride", "at least 1");
    require(opt.sh_degree_iterations.size() == 3, "--sh_degree_iterations", "3 iterations");
    require(opt.batch_sizes.size() == opt.batch_size_until_iter.size() + 1,
            "--batch_size_until_iter", "one iteration per --batch_sizes value but the last");
    require(std::all_of(opt.batch_sizes.begin(), opt.batch_sizes.end(),
                        [](int size) { return 1 <= size && size <= kMaxBatchSize; }),
            "--batch_sizes", "in [1, 8]");
    require(opt.res_downscales.size() == opt.res_downscale_until_iter.size(),
            "--res_downscale_until_iter", "one iteration per --res_downscales value");
    require(std::all_of(opt.res_downscales.begin(), opt.res_downscales.end(),
                        [](double scale) { return scale >= 1 && std::isfinite(scale); }),
            "--res_downscales", "finite and at least 1");
    if (opt.res_downscales.size() > 1) {
        bool decreasing = true;
        for (std::size_t i = 1; i < opt.res_downscales.size(); ++i)
            decreasing = decreasing && opt.res_downscales[i - 1] > opt.res_downscales[i];
        require(opt.res_downscales.back() > 1 && decreasing,
                "--res_downscales", "strictly decreasing and above 1");
        require(opt.res_downscale_until_iter.back() <= opt.iterations,
                "--res_downscale_until_iter", "at most --iterations");
    }
    require(std::all_of(opt.prune_iterations.begin(), opt.prune_iterations.end(),
                        [&](int i) { return i < opt.iterations; }),
            "--prune_iterations", "below --iterations");
    require(opt.sh_degree_iterations.empty() ||
                (opt.sh_degree_iterations.front() >= 1 && strictly_increasing(opt.sh_degree_iterations)),
            "--sh_degree_iterations", "at least 1 and strictly increasing");
    require(opt.batch_size_until_iter.empty() ||
                (opt.batch_size_until_iter.front() >= 1 && strictly_increasing(opt.batch_size_until_iter)),
            "--batch_size_until_iter", "at least 1 and strictly increasing");
    require(opt.res_downscale_until_iter.empty() ||
                (opt.res_downscale_until_iter.front() >= 1 &&
                 strictly_increasing(opt.res_downscale_until_iter)),
            "--res_downscale_until_iter", "at least 1 and strictly increasing");
    require(opt.prune_iterations.empty() ||
                (opt.prune_iterations.front() >= 1 && strictly_increasing(opt.prune_iterations)),
            "--prune_iterations", "at least 1 and strictly increasing");

    const auto structure = densification_range(opt, opt.structure_densification_interval);
    require(!(opt.optimizer_prune_fraction && !structure.empty() && structure.back() > 32767),
            "--optimizer_prune_fraction", "0 with structure densification after iteration 32767");

    require(std::isfinite(opt.prune_max_scale) && opt.prune_max_scale >= 0,
            "--prune_max_scale", "finite and at least 0");
    require(opt.probe_split_ratio_threshold >= 0 && opt.probe_split_ratio_threshold <= 1,
            "--probe_split_ratio_threshold", "in [0, 1]");
    const double ema_decay = static_cast<double>(static_cast<float>(opt.ema_decay));
    require(ema_decay >= 0 && ema_decay < 1, "--ema_decay", "in [0, 1) as float32");
}

std::vector<int> densification_range(const ScheduleOptions& opt, int interval) {
    if (interval <= 0) throw std::invalid_argument("densification interval must be positive");
    const long long first_raw = static_cast<long long>(opt.densify_from_iter) / interval + 1;
    const long long first = std::max(1LL, first_raw) * interval;
    const int stop = std::min(opt.densify_until_iter, opt.iterations);
    std::vector<int> result;
    for (long long i = first; i < stop && i <= std::numeric_limits<int>::max(); i += interval)
        result.push_back(static_cast<int>(i));
    return result;
}

TrainingSchedule training_schedule(const ScheduleOptions& opt) {
    ScheduleOptions adjusted = opt;
    const bool use_default_schedule = opt.batch_sizes == std::vector<int>({4, 2}) &&
        opt.batch_size_until_iter == std::vector<int>({800}) &&
        opt.res_downscales == std::vector<double>({4.0, 2.0}) &&
        opt.res_downscale_until_iter == std::vector<int>({400, 600}) &&
        opt.sh_degree_iterations == std::vector<int>({150, 350, 550});
    if (use_default_schedule && adjusted.iterations != 1000) {
        adjusted.res_downscales.clear();
        adjusted.res_downscale_until_iter.clear();
        adjusted.batch_sizes = {4};
        adjusted.batch_size_until_iter.clear();
        adjusted.prune_iterations.erase(
            std::remove_if(adjusted.prune_iterations.begin(), adjusted.prune_iterations.end(),
                           [&](int iteration) { return iteration >= adjusted.iterations; }),
            adjusted.prune_iterations.end());
        adjusted.densify_until_iter = std::min(adjusted.densify_until_iter, adjusted.iterations);
    }
    validate_schedule_options(adjusted);
    const ScheduleOptions &options = adjusted;
    TrainingSchedule result;

    if (options.iterations > 1) {
        for (std::size_t i = 0; i < options.res_downscales.size(); ++i) {
            if (options.res_downscales[i] > 1 && options.res_downscale_until_iter[i] > 1)
                result.resolution_schedule.push_back({options.res_downscales[i], options.res_downscale_until_iter[i]});
        }
    }
    std::vector<int> cutoffs;
    cutoffs.reserve(result.resolution_schedule.size());
    for (const auto& entry : result.resolution_schedule) cutoffs.push_back(entry.end);

    for (std::size_t i = 0; i < options.sh_degree_iterations.size(); ++i)
        result.sh_degrees[options.sh_degree_iterations[i]] = static_cast<int>(i + 1);

    const auto structure_values = densification_range(options, options.structure_densification_interval);
    const auto axis_values = densification_range(options, options.densification_interval);
    std::set<int> structure_set(structure_values.begin(), structure_values.end());
    std::set<int> axis_set;
    for (int i : axis_values)
        if (!structure_set.count(i)) axis_set.insert(i);
    std::set<int> reset_set;
    const int delay = options.opacity_reset_after_structure_densify;
    if (delay) {
        const int stop = std::min(options.densify_until_iter, options.iterations);
        for (int i : structure_set) {
            const long long reset_iteration = static_cast<long long>(i) + delay;
            if (reset_iteration < stop) reset_set.insert(static_cast<int>(reset_iteration));
        }
    }
    const std::set<int> prune_set(options.prune_iterations.begin(), options.prune_iterations.end());
    std::set<int> event_iterations = structure_set;
    event_iterations.insert(axis_set.begin(), axis_set.end());
    event_iterations.insert(reset_set.begin(), reset_set.end());
    event_iterations.insert(prune_set.begin(), prune_set.end());
    for (int i : event_iterations) {
        result.density_iterations[i] = DensityEvent{
            structure_set.count(i) != 0,
            axis_set.count(i) != 0,
            reset_set.count(i) != 0,
            prune_set.count(i) != 0,
        };
    }

    std::vector<int> starts;
    starts.push_back(0);
    starts.insert(starts.end(), options.batch_size_until_iter.begin(), options.batch_size_until_iter.end());
    std::vector<int> ends = options.batch_size_until_iter;
    ends.push_back(options.iterations + 1);
    const std::size_t batch_count = std::min(starts.size(), options.batch_sizes.size());
    for (std::size_t b = 0; b < batch_count; ++b) {
        const int end = std::min(ends[b], options.iterations + 1);
        for (int i = starts[b]; i < end; ++i) {
            const auto cutoff = std::upper_bound(cutoffs.begin(), cutoffs.end(), i);
            const std::size_t index = static_cast<std::size_t>(cutoff - cutoffs.begin());
            const int resolution_index =
                (0 < i && i < options.iterations && index < cutoffs.size()) ? static_cast<int>(index) + 1 : 0;
            result.iteration_plan.push_back({options.batch_sizes[b], resolution_index});
        }
    }
    return result;
}

CompiledSchedule TrainingSchedule::compile(const ScheduleOptions& opt, double extent) const {
    int structure_until = -1;
    int densification_until = -1;
    int prune_until = -1;
    bool has_structure = false;
    for (const auto& item : density_iterations) {
        const int iteration = item.first;
        const DensityEvent& event = item.second;
        if (event.structure_densify) {
            structure_until = iteration;
            has_structure = true;
        }
        if (event.structure_densify || event.long_axis_split) densification_until = iteration;
        if (event.prune) prune_until = iteration;
    }

    CompiledSchedule compiled;
    compiled.density.structure.selection = StructureSelection{
        opt.split_ratio_grad_threshold,
        opt.split_ratio_threshold,
        opt.prune_ratio_threshold,
        opt.structure_grad_threshold,
        opt.structure_grad_abs_threshold,
        opt.percent_dense * extent,
        opt.importance_score_threshold,
    };
    compiled.density.structure.probe_split_ratio_threshold = opt.probe_split_ratio_threshold;
    compiled.density.structure.probe_loss_ratio_threshold = opt.probe_loss_ratio_threshold;
    compiled.density.structure.structure_child_opacity_scale = opt.structure_child_opacity_scale;
    compiled.density.structure.structure_child_scale_power = opt.structure_child_scale_power;
    compiled.density.long_axis = LongAxisDensity{
        opt.densify_grad_abs_threshold * opt.densify_grad_consistency_threshold_mult,
        opt.densify_child_shrink,
        opt.densify_child_opacity_scale,
        opt.densify_child_offset,
        opt.densify_prune_min_opacity,
    };
    compiled.density.opacity_reset_decay = opt.opacity_reset_decay;
    compiled.density.structure_stats_until_iter = structure_until;
    compiled.density.densification_stats_until_iter = densification_until;
    compiled.density.prune_min_opacity = opt.prune_min_opacity;
    compiled.density.prune_max_scale = opt.prune_max_scale * extent;
    compiled.density.optimizer_beta2 = opt.adam_beta2;
    compiled.ema_decay = opt.ema_decay;

    const int last_iteration = static_cast<int>(iteration_plan.size()) - 1;
    const int tail = std::max({1, opt.densify_until_iter, prune_until});
    const int tail_start = opt.ema_decay > 0 && tail < last_iteration ? tail : -1;
    compiled.density_plan.tail_start = tail_start;
    compiled.density_plan.window_steps = tail_start >= 0 ? last_iteration - 1 - tail_start : 0;
    compiled.density_plan.last_optimizer_prune = opt.optimizer_prune_fraction ? structure_until : -1;
    const bool optimizer_prune = opt.optimizer_prune_fraction != 0.0;

    if (has_structure && opt.freq_stats_interval <= 0)
        throw std::invalid_argument("freq_stats_interval must be positive");
    if (opt.lambda_opacity_entropy > 0 && has_structure && opt.opacity_entropy_stride <= 0)
        throw std::invalid_argument("opacity_entropy_stride must be positive");

    std::vector<double> entropy_weight(iteration_plan.size(), 0.0);
    if (opt.lambda_opacity_entropy > 0) {
        for (const auto& item : density_iterations) {
            const int iteration = item.first;
            if (!item.second.structure_densify) continue;
            const long long stop = std::min<long long>(
                last_iteration, static_cast<long long>(iteration) + opt.opacity_entropy_window + 1);
            for (long long j = static_cast<long long>(iteration) + 1;
                 j < stop; j += opt.opacity_entropy_stride) {
                if (j >= 0 && j < static_cast<long long>(entropy_weight.size()))
                    entropy_weight[static_cast<std::size_t>(j)] = opt.lambda_opacity_entropy;
            }
        }
    }

    compiled.density_plan.steps.reserve(iteration_plan.size());
    compiled.settings.reserve(iteration_plan.size());
    compiled.resolution_scales.reserve(resolution_schedule.size());
    for (const ResolutionScheduleEntry& entry : resolution_schedule)
        compiled.resolution_scales.push_back(entry.scale);
    bool saw_downscaled = false;
    int downscaled_release_iteration = 0;
    int degree = 0;
    for (std::size_t index = 0; index < iteration_plan.size(); ++index) {
        const int iteration = static_cast<int>(index);
        const IterationPlanEntry& plan_entry = iteration_plan[index];
        const auto found = density_iterations.find(iteration);
        const bool scheduled = found != density_iterations.end();
        const DensityEvent event = scheduled ? found->second : DensityEvent{};

        DensityStep step;
        if (event.structure_densify) {
            step.kind = optimizer_prune ? DensityKind::StructureWithOptimizerPrune : DensityKind::Structure;
        } else if (event.long_axis_split) {
            step.kind = event.prune ? DensityKind::LongAxisWithOpacityGate : DensityKind::LongAxis;
        }
        if (event.reset) {
            if (event.structure_densify)
                step.opacity_decay_placement = OpacityDecayPlacement::AfterStructureCap;
            else if (event.long_axis_split)
                step.opacity_decay_placement = OpacityDecayPlacement::DuringLongAxisRebind;
            else
                step.opacity_decay_placement = OpacityDecayPlacement::Standalone;
        }
        step.opacity_prune = event.prune;
        step.scheduled = scheduled;
        step.moves_gaussians = event.structure_densify || event.long_axis_split || event.prune;
        step.invalidates_tile_order = event.structure_densify || event.prune;
        step.downscaled_target = plan_entry.resolution_index != 0;
        step.reuse_morton_order_if_unchanged = event.structure_densify || event.long_axis_split;
        if (iteration == tail_start)
            step.ema_order = scheduled ? EmaOrder::AfterDensity : EmaOrder::AfterAdamWithoutDensity;
        if (scheduled && !step.downscaled_target && saw_downscaled && !downscaled_release_iteration)
            downscaled_release_iteration = iteration;
        saw_downscaled = saw_downscaled || step.downscaled_target;
        step.optimizer_prune_fraction = event.structure_densify ? opt.optimizer_prune_fraction : 0.0;
        compiled.density_plan.steps.push_back(step);

        const auto sh = sh_degrees.find(iteration);
        if (sh != sh_degrees.end()) degree = sh->second;
        compiled.settings.push_back(IterationSettings{
            plan_entry.batch_size,
            iteration <= structure_until && iteration % opt.freq_stats_interval == 0,
            iteration <= densification_until,
            entropy_weight[index],
            iteration >= opt.sparse_adam_from_iter,
            degree,
            iteration <= opt.densify_until_iter ? opt.lambda_scale_reg : 0.0,
            plan_entry.resolution_index,
        });
    }
    compiled.density_plan.downscaled_release_iteration = downscaled_release_iteration;
    return compiled;
}

}  // namespace instantgs
