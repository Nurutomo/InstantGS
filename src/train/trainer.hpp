#ifndef INSTANTGS_TRAIN_TRAINER_HPP
#define INSTANTGS_TRAIN_TRAINER_HPP

#include "colmap.hpp"
#include "loss.hpp"
#include "ply.hpp"
#include "renderer.hpp"
#include "schedule.hpp"
#include <limits>
#include <string>
#include <vector>

namespace instantgs {

struct TrainingDataset {
    std::vector<TrainingCamera> cameras;
    std::size_t eval_camera_count = 0;
    CompiledSchedule schedule;
    double scene_radius = 0.0;
    std::vector<std::array<float, 3>> points;
    std::vector<std::array<std::uint8_t, 3>> colors;
    float pcd_init_opacity = 0.2f;
};

struct TrainingLossConfig {
    LossWeights weights;
    float pixel_gradient_scale = 1.0f;
};

bool compute_training_pixel_gradient(const std::vector<float>& rendered,
                                     const TrainingCamera& camera,
                                     const TrainingLossConfig& loss,
                                     std::vector<float>& gradient,
                                     std::string& error, float *value = nullptr);

/* Converts a COLMAP camera-to-world pose into the renderer's view camera at the
   requested (possibly downscaled) resolution. */
camera make_training_render_camera(const TrainingCamera& source, int width, int height,
                                   vec3 background);

/* Loads the compiled schedule, initial point cloud and training RGB targets. */
bool prepare_training_dataset(const SceneData& scene, const ScheduleOptions& options,
                              TrainingDataset& out, std::string& error);
bool load_initial_model(const std::string& path, const SceneData& scene,
                        gaussian_cloud& out, std::string& error,
                        float initial_opacity = 0.2f);

} // namespace instantgs

#endif
