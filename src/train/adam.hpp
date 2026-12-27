#ifndef INSTANTGS_TRAIN_ADAM_HPP
#define INSTANTGS_TRAIN_ADAM_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ply.hpp"

namespace instantgs {

float rounding_uniform(std::uint32_t step, std::uint32_t stream, std::uint32_t gaussian);

struct GaussianParameterGradient {
    vec3 position{};
    vec3 dc{};
    std::array<float, 45> sh_rest{};
    float opacity_logit = 0.0f;
    vec3 log_scale{};
    std::array<float, 4> rotation{};
    float projected_mean_abs_magnitude = 0.0f;
    float projected_mean_magnitude = 0.0f;
    float entropy_inverse_counts = 0.0f;
    // Direct optimizer callers may lack the per-view rasterizer mask.
    enum class RenderMask : std::uint32_t { Unspecified, Inactive, Active, MainOnly };
    RenderMask render_mask = RenderMask::Unspecified;
};

struct AdamConfig {
    float beta1 = 0.6f;
    bool quantized_sparse = true;
    float beta2 = 0.9985f;
    float epsilon = 1e-8f;
    float sparse_gradient_threshold = 1.0e-12f;
    float dc_learning_rate = 0.0025f;
    float sh_rest_learning_rate = 0.00065f;
    float opacity_learning_rate = 0.05f;
    float scale_learning_rate_initial = 0.04f;
    float scale_learning_rate_final = 0.01f;
    float rotation_learning_rate_initial = 0.004f;
    float rotation_learning_rate_final = 0.002f;
    float position_learning_rate_initial = 0.00016f;
    float position_learning_rate_final = 0.000005f;
    float position_lr_spatial_scale = 1.0f;
    float scale_regularization = 0.0f;
    float opacity_entropy_weight = 0.0f;
    float normalized_penalty_limit = 10.0f;
    float entropy_probability_cutoff = 1e-6f;
    float opacity_prune_min = 0.005f;
    float maximum_scale = 0.0f;
};

struct AdamElementState {
    float first_moment = 0.0f;
    float second_moment = 0.0f;
    std::uint8_t first_moment_e4m3 = 0;
    std::uint8_t root_moment_e4m3 = 0;
    std::int8_t first_moment_exponent = -126;
    std::int8_t root_moment_exponent = -126;
    bool active = false;
    bool updated = false;
};

struct GaussianAdamState {
    bool ever_visible = false;
    std::array<AdamElementState, 3> position{};
    std::array<AdamElementState, 3> dc{};
    AdamElementState opacity;
    std::array<AdamElementState, 3> log_scale{};
    std::array<AdamElementState, 4> rotation{};
    std::array<AdamElementState, 45> sh_rest{};
};

struct StructureStats {
    float high = 0, low = 0, importance = 0;
    std::array<std::uint16_t, 3> split_k{};
    std::array<std::uint32_t, 27> probe_high{};
    std::array<float, 27> probe_loss{};
    std::array<std::uint32_t, 27> probe_count{};
};

struct TrainingModelState {
    std::vector<StructureStats> structure_stats;
    gaussian_cloud model;
    std::vector<GaussianAdamState> adam;
    std::vector<std::uint32_t> moment_start_step;
    std::vector<int> parent_index;
    std::uint64_t adam_step = 0;
    std::uint64_t iteration = 0;
    std::uint32_t moments_zeroed_step = 0;
    std::vector<float> ema_opacity_logits;
    std::vector<std::array<float, 3>> ema_log_scale;
    std::vector<float> densification_gradient_sum;
    std::vector<float> densification_gradient_max;
    std::vector<float> densification_view_count;
};

bool initialize_adam_state(const gaussian_cloud &model, TrainingModelState &state,
                           std::string &error);

/* Sparse E4M3 block-quantized Adam prototype; moments remain host-side until GPU residency is ported. */
bool prepare_adam_update(const TrainingModelState &state,
                 const std::vector<GaussianParameterGradient> &gradient,
                 std::uint64_t iteration, std::uint64_t total_iterations,
                 int sh_degree, const AdamConfig &config,
                 float &xyz_lr, float &scale_lr, float &rotation_lr, std::string &error);

bool adam_update(TrainingModelState &state,
                 const std::vector<GaussianParameterGradient> &gradient,
                 std::uint64_t iteration, std::uint64_t total_iterations,
                 int sh_degree, const AdamConfig &config,
                 std::string &error);

bool training_checkpoint_save(const std::string &model_path, std::uint64_t iteration,
                              const TrainingModelState &state, std::string &error);
bool training_checkpoint_load(const std::string &model_path, std::uint64_t iteration,
                              TrainingModelState &state, std::string &error);

} // namespace instantgs

#endif
