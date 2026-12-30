#ifndef INSTANTGS_TRAIN_TRAINING_LOOP_HPP
#define INSTANTGS_TRAIN_TRAINING_LOOP_HPP

#include "vulkan_adam.hpp"
#include "vulkan_prune.hpp"
#include "vulkan_loss.hpp"
#include <optional>
#include "densification.hpp"
#include "trainer.hpp"
#include "vulkan_forward.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace instantgs {

struct TrainingConfig {
    int iterations = 1000;
    LossWeights loss;
    AdamConfig adam;
    float compact_box_mult = 1.0f;
    vec3 background{0.0f, 0.0f, 0.0f};
    std::uint64_t seed = 0;
    std::string model_path;
    std::uint64_t resume_iteration = 0;
    bool prepare_next_view = true;
    std::optional<bool> overlap_gradients;
};

struct TrainingIterationStats {
    int iteration = 0;
    int sh_degree = 0;
    int views = 0, overlapped_views = 0;
    bool adam_deferred = false;
    double loss = 0.0;
    double update_ms = 0, submit_ms = 0, forward_ms = 0, loss_ms = 0, backward_ms = 0, optimizer_ms = 0;
    std::size_t gaussians = 0;
    std::size_t pruned = 0;
    std::size_t split = 0;
};

// Drives the prototype Vulkan differentiable renderer, loss gradient and Adam
// optimizer. There is deliberately no CPU training fallback.
class Trainer {
public:
    bool initialize(TrainingDataset dataset, gaussian_cloud initial_model,
                    const TrainingConfig &config, std::string &error,
                    VulkanContext context = {});
    bool initialize(TrainingDataset dataset, gaussian_cloud initial_model,
                    const CompiledSchedule &schedule, const TrainingConfig &config,
                    std::string &error, VulkanContext context = {});
    bool load_checkpoint(const std::string &model_path, int iteration, std::string &error);
    // Returning false stops training with the completed update intact and propagates error.
    using PostUpdate = std::function<bool(const TrainingIterationStats &, std::string &error)>;
    bool run(std::string &error, const PostUpdate &after_update = {});
    // The progress callback must not access training state on deferred steps.
    bool run_stream(std::string &error, const PostUpdate &progress, int checkpoint_interval);
    VulkanContext &context() noexcept { return context_; }
    VkPhysicalDeviceType device_type() const noexcept;
    bool run_iteration(int iteration, std::string &error);
    bool save_checkpoint(const std::string &model_path, int iteration, std::string &error) const;

    TrainingModelState &state() noexcept { return state_; }
    const TrainingModelState &state() const noexcept { return state_; }
    const TrainingDataset &dataset() const noexcept { return dataset_; }
    const TrainingConfig &config() const noexcept { return config_; }
    const std::vector<TrainingIterationStats> &history() const noexcept { return history_; }
    const std::vector<std::size_t> &camera_order() const noexcept { return camera_order_; }
    const auto &camera_batches() const noexcept { return camera_batches_; }
    const std::string &backend_status() const noexcept { return pipeline_.backend_status(); }

private:
    bool step(int iteration, bool stream, std::string &error);
    TrainingDataset dataset_;
    TrainingConfig config_;
    TrainingModelState state_;
    VulkanContext context_;
    VulkanForwardPipeline pipeline_;
    std::optional<VulkanAdam> optimizer_;
    std::optional<VulkanLoss> loss_;
    VulkanComputePipeline ema_;
    std::optional<VulkanPruneScorer> prune_scorer_;
    int ema_segment_steps_ = 1;
    bool ema_step(int steps, bool commit, std::string &error);
    std::vector<std::size_t> camera_order_;
    std::vector<std::vector<TrainingCamera>> target_cache_;
    std::vector<TrainingIterationStats> history_;
    bool initialized_ = false;

    std::vector<std::vector<std::size_t>> camera_batches_;
    void plan_camera_batches();
    const TrainingCamera *camera_at_resolution(std::size_t camera_index, int resolution_index,
                                               std::string &error);
    bool view_resolution(int resolution_index, double &scale, std::string &error) const;
};

} // namespace instantgs

#endif
