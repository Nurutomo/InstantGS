#ifndef INSTANTGS_TRAIN_EVALUATE_HPP
#define INSTANTGS_TRAIN_EVALUATE_HPP

#include "training_loop.hpp"

#include <string>
#include <vector>

namespace instantgs {

struct EvaluationMetrics {
    std::size_t views = 0;
    double psnr = 0.0;
    double ssim = 0.0;
    double lpips = 0.0;
    bool has_lpips = false;
    std::vector<double> per_view_psnr, per_view_ssim, per_view_lpips;
    std::vector<std::string> image_names;
};

bool evaluate_views(VulkanForwardPipeline &pipeline, const gaussian_cloud &model,
                    const SceneData &scene, vec3 background, int sh_degree,
                    EvaluationMetrics &metrics, std::string &error,
                    const std::string &lpips_weights = {},
                    const std::string &frame_dir = {}, bool score_views = true);

} // namespace instantgs

#endif
