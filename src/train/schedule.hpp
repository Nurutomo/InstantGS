/*
 * C++17 port of the pure training-schedule logic from arguments/schedule.py.
 *
 * Models only the Python settings consumed by the schedule/compile logic and
 * the result types produced by it. Defaults mirror arguments/__init__.py.
 * No dependency on Python, CUDA, or the old instantgs sources.
 */
#ifndef INSTANTGS_TRAIN_SCHEDULE_HPP
#define INSTANTGS_TRAIN_SCHEDULE_HPP

#include <map>
#include <vector>

namespace instantgs {

// MAX_BATCH_SIZE from arguments/__init__.py.
constexpr int kMaxBatchSize = 8;

struct DensityEvent {
    bool structure_densify = false;
    bool long_axis_split = false;
    bool reset = false;
    bool prune = false;
};

struct ResolutionScheduleEntry {
    double scale = 0.0;
    int end = 0;
};

struct IterationPlanEntry {
    int batch_size = 0;
    int resolution_index = 0;
};

// Values consumed by training_schedule() and TrainingSchedule::compile().
// Field names follow the Python option names. Defaults match the CLI defaults.
struct ScheduleOptions {
    // Schedule
    int iterations = 1000;
    std::vector<int> sh_degree_iterations = {150, 350, 550};
    std::vector<double> res_downscales = {4.0, 2.0};
    std::vector<int> res_downscale_until_iter = {400, 600};
    std::vector<int> batch_sizes = {4, 2};
    std::vector<int> batch_size_until_iter = {800};

    // Adam / loss
    float position_lr_init = 0.00016f;
    float position_lr_final = 0.000005f;
    float feature_lr = 0.0025f;
    float feature_rest_lr = 0.00065f;
    float opacity_lr = 0.05f;
    float scaling_lr_init = 0.04f;
    float scaling_lr_final = 0.01f;
    float rotation_lr_init = 0.004f;
    float rotation_lr_final = 0.002f;
    float adam_beta1 = 0.6f;
    float adam_beta2 = 0.9985f;
    float adam_epsilon = 1e-8f;
    float lambda_dssim = 0.2f;
    float lambda_l2 = 6.0f;
    float pcd_init_opacity = 0.2f;
    int sparse_adam_from_iter = 0;
    double ema_decay = 0.98;
    double lambda_opacity_entropy = 0.03;
    int opacity_entropy_window = 100;
    int opacity_entropy_stride = 2;
    double lambda_scale_reg = 1e-07;

    // Densification
    int densification_interval = 40;
    int densify_from_iter = 60;
    int densify_until_iter = 700;
    double densify_grad_abs_threshold = 0.0005;
    double densify_grad_consistency_threshold_mult = 1.5;
    double densify_prune_min_opacity = 0.005;
    double densify_child_shrink = 0.45;
    double densify_child_offset = 1.0;
    double densify_child_opacity_scale = 0.8;

    // Structure densification
    int structure_densification_interval = 200;
    int opacity_reset_after_structure_densify = 50;
    double opacity_reset_decay = 0.9;
    double structure_grad_threshold = 0.0002;
    double structure_grad_abs_threshold = 0.0002;
    double percent_dense = 0.001;
    double importance_score_threshold = 0.5;
    double split_ratio_threshold = 0.8;
    double split_ratio_grad_threshold = 1e-05;
    double structure_child_scale_power = 1.0;
    double structure_child_opacity_scale = 1.0;

    // Pruning
    double prune_ratio_threshold = 0.8;
    double prune_min_opacity = 0.05;
    double prune_max_scale = 0.0;
    std::vector<int> prune_iterations = {500, 750};
    double optimizer_prune_fraction = 0.25;

    // Probe
    double probe_split_ratio_threshold = 0.6;
    double probe_loss_ratio_threshold = 0.7;

    // Frequency statistics
    int freq_stats_interval = 20;
};

enum class DensityKind : int {
    None = 0,
    Structure = 1,
    StructureWithOptimizerPrune = 2,
    LongAxis = 3,
    LongAxisWithOpacityGate = 4,
};

enum class OpacityDecayPlacement : int {
    None = 0,
    DuringLongAxisRebind = 1,
    AfterStructureCap = 2,
    Standalone = 3,
};

enum class EmaOrder : int {
    None = 0,
    AfterAdamWithoutDensity = 1,
    AfterDensity = 2,
};

struct DensityStep {
    DensityKind kind = DensityKind::None;
    OpacityDecayPlacement opacity_decay_placement = OpacityDecayPlacement::None;
    bool opacity_prune = false;
    bool scheduled = false;
    bool moves_gaussians = false;
    bool invalidates_tile_order = false;
    bool downscaled_target = false;
    bool reuse_morton_order_if_unchanged = false;
    EmaOrder ema_order = EmaOrder::None;
    double optimizer_prune_fraction = 0.0;
};

struct DensityPlan {
    std::vector<DensityStep> steps;
    int last_optimizer_prune = -1;
    int downscaled_release_iteration = 0;
    int window_steps = 0;
    int tail_start = -1;
};

struct IterationSettings {
    int batch_size = 0;
    bool collect_frequency_stats = false;
    bool collect_densification_stats = false;
    double entropy_weight = 0.0;
    bool use_sparse_adam = false;
    int sh_degree = 0;
    double scale_reg = 0.0;
    int resolution_index = 0;
};

struct StructureSelection {
    double split_ratio_grad_threshold = 0.0;
    double split_ratio_threshold = 0.0;
    double prune_ratio_threshold = 0.0;
    double structure_grad_threshold = 0.0;
    double structure_grad_abs_threshold = 0.0;
    double dense_extent_threshold = 0.0;
    double importance_score_threshold = 0.0;
};

struct StructureDensity {
    StructureSelection selection;
    double probe_split_ratio_threshold = 0.0;
    double probe_loss_ratio_threshold = 0.0;
    double structure_child_opacity_scale = 0.0;
    double structure_child_scale_power = 0.0;
};

struct LongAxisDensity {
    double densify_split_threshold = 0.0;
    double densify_child_shrink = 0.0;
    double densify_child_opacity_scale = 0.0;
    double densify_child_offset = 0.0;
    double densify_prune_min_opacity = 0.0;
};

struct DensitySettings {
    StructureDensity structure;
    LongAxisDensity long_axis;
    double opacity_reset_decay = 0.0;
    int structure_stats_until_iter = -1;
    int densification_stats_until_iter = -1;
    double prune_min_opacity = 0.0;
    double prune_max_scale = 0.0;
    double optimizer_beta2 = 0.9985;
};

struct CompiledSchedule {
    DensityPlan density_plan;
    std::vector<IterationSettings> settings;
    std::vector<double> resolution_scales;
    DensitySettings density;
    double ema_decay = 0.0;
};

struct TrainingSchedule {
    std::vector<ResolutionScheduleEntry> resolution_schedule;
    std::map<int, int> sh_degrees;
    std::map<int, DensityEvent> density_iterations;
    std::vector<IterationPlanEntry> iteration_plan;

    // Port of TrainingSchedule.compile(opt, extent).
    CompiledSchedule compile(const ScheduleOptions& opt, double extent) const;
};

// Rejects settings that the Python validation layer treats as inconsistent
// for the training schedule. Throws std::invalid_argument.
void validate_schedule_options(const ScheduleOptions& opt);

// Port of densification_range(opt, interval).
std::vector<int> densification_range(const ScheduleOptions& opt, int interval);

// Port of training_schedule(opt). Validates opt first.
TrainingSchedule training_schedule(const ScheduleOptions& opt);

}  // namespace instantgs

#endif
