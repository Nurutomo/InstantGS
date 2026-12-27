#include "trainer.hpp"

#include <algorithm>
#include <cmath>
#include <exception>

namespace instantgs {

camera make_training_render_camera(const TrainingCamera& source, int width, int height,
                                   vec3 background) {
    camera result{};
    result.width = width;
    result.height = height;
    result.fov_y = static_cast<float>(source.fov_y);
    result.fov_x = static_cast<float>(source.fov_x);
    result.background = background;
    const auto &pose = source.world_pose;
    result.eye = v3(static_cast<float>(pose[0][3]), static_cast<float>(pose[1][3]),
                    static_cast<float>(pose[2][3]));
    const vec3 up = v3(static_cast<float>(pose[0][1]), static_cast<float>(pose[1][1]),
                       static_cast<float>(pose[2][1]));
    const vec3 backward = v3(static_cast<float>(pose[0][2]), static_cast<float>(pose[1][2]),
                             static_cast<float>(pose[2][2]));
    result.up = v3mul(up, -1.0f);
    result.target = v3add(result.eye, backward);
    return result;
}

bool compute_training_pixel_gradient(const std::vector<float>& rendered,
                                     const TrainingCamera& camera,
                                     const TrainingLossConfig& loss,
                                     std::vector<float>& gradient,
                                     std::string& error, float *value) {
    if (!std::isfinite(loss.pixel_gradient_scale) || loss.pixel_gradient_scale < 0.0f) {
        error = "pixel gradient scale must be finite and non-negative";
        gradient.clear();
        return false;
    }
    const std::size_t pixels = static_cast<std::size_t>(camera.width) * camera.height;
    if (camera.target_rgb8.size() != pixels * 3) {
        gradient.clear();
        error = "training camera RGB buffer has the wrong size";
        return false;
    }
    std::vector<std::uint8_t> planar_target(pixels * 3);
    for (std::size_t i = 0; i < pixels; ++i)
        for (std::size_t channel = 0; channel < 3; ++channel)
            planar_target[channel * pixels + i] = camera.target_rgb8[i * 3 + channel];
    LossWeights weights = loss.weights;
    weights.gradient_scale = loss.pixel_gradient_scale;
    if (value && !loss_value_l1_dssim_l2(rendered, planar_target, camera.width, camera.height,
                                          weights, *value, error)) return false;
    return loss_gradient_l1_dssim_l2(rendered, planar_target,
                                     camera.width, camera.height, weights,
                                     gradient, error);
}

namespace {

constexpr std::size_t kNeighborCount = 3;

float mean_nearest_neighbor_squared_distance(const std::vector<std::array<float, 3>>& points,
                                             std::size_t index) {
    float nearest[kNeighborCount];
    std::fill(std::begin(nearest), std::end(nearest), INFINITY);
    const auto& point = points[index];
    for (std::size_t j = 0; j < points.size(); ++j) {
        if (j == index) continue;
        const float dx = point[0] - points[j][0];
        const float dy = point[1] - points[j][1];
        const float dz = point[2] - points[j][2];
        const float distance2 = dx * dx + dy * dy + dz * dz;
        if (!(distance2 >= 0.0f) || !std::isfinite(distance2)) continue;
        for (std::size_t k = 0; k < kNeighborCount; ++k) {
            if (distance2 < nearest[k]) {
                for (std::size_t move = kNeighborCount - 1; move > k; --move)
                    nearest[move] = nearest[move - 1];
                nearest[k] = distance2;
                break;
            }
        }
    }
    float sum = 0.0f;
    std::size_t count = 0;
    for (float distance2 : nearest) {
        if (!std::isfinite(distance2)) break;
        sum += distance2;
        ++count;
    }
    if (count == 0) return INFINITY;
    return sum / static_cast<float>(count);
}

} // namespace

bool load_initial_model(const std::string& path, const SceneData& scene,
                        gaussian_cloud& out, std::string& error, float initial_opacity) {
    if (!path.empty()) return ply_load_gaussians(path, out, error);
    out = {};
    if (!(initial_opacity > 0.0f && initial_opacity < 1.0f) || !std::isfinite(initial_opacity)) {
        error = "initial opacity must be finite and between zero and one";
        return false;
    }
    if (scene.points.size() != scene.colors.size() || scene.points.size() < 4) {
        error = "point-cloud initialization requires matching arrays and at least four points";
        return false;
    }
    out.items.reserve(scene.points.size());
    out.raw_dc.reserve(scene.points.size());
    out.raw_opacity.reserve(scene.points.size());
    out.raw_scale.reserve(scene.points.size());
    out.raw_rotation.reserve(scene.points.size());
    out.sh_rest.assign(scene.points.size(), {});
    out.sh_rest_exponent.assign((scene.points.size() + 31) / 32, {});
    for (auto &row : out.sh_rest_exponent) row.fill(-126);
    constexpr float kShC0 = 0.2820947918f;
    constexpr float kMinimumDistance2 = 1e-7f;
    for (std::size_t i = 0; i < scene.points.size(); ++i) {
        const float distance2 = mean_nearest_neighbor_squared_distance(scene.points, i);
        if (!std::isfinite(distance2)) {
            error = "point-cloud initialization cannot estimate neighbor distances";
            out = {};
            return false;
        }
        const float log_scale = std::log(std::sqrt(std::max(distance2, kMinimumDistance2)));
        const auto& point = scene.points[i];
        const auto& color = scene.colors[i];
        gaussian value{};
        value.position = v3(point[0], point[1], point[2]);
        value.color = v3(color[0] / 255.0f, color[1] / 255.0f, color[2] / 255.0f);
        value.scale = v3(std::exp(log_scale), std::exp(log_scale), std::exp(log_scale));
        value.rotation = {1.0f, 0.0f, 0.0f, 0.0f};
        value.opacity = initial_opacity;
        out.items.push_back(value);
        out.raw_dc.push_back({{(value.color.x - 0.5f) / kShC0,
                               (value.color.y - 0.5f) / kShC0,
                               (value.color.z - 0.5f) / kShC0}});
        out.raw_opacity.push_back(logit_f(value.opacity));
        out.raw_scale.push_back({{log_scale, log_scale, log_scale}});
        out.raw_rotation.push_back({{1.0f, 0.0f, 0.0f, 0.0f}});
    }
    error.clear();
    return true;
}

bool prepare_training_dataset(const SceneData& scene, const ScheduleOptions& options,
                              TrainingDataset& out, std::string& error) {
    out = {};
    if (scene.metadata.train_rows.empty()) {
        error = "scene has no training cameras";
        return false;
    }
    try {
        out.schedule = training_schedule(options).compile(options, scene.radius);
    } catch (const std::exception& exception) {
        error = exception.what();
        return false;
    }
    if (!load_training_cameras(scene, out.cameras, error)) {
        out = {};
        return false;
    }
    if (out.cameras.empty()) {
        out = {};
        error = "scene has no loadable training images";
        return false;
    }
    out.eval_camera_count = scene.metadata.eval_rows.size();
    out.scene_radius = scene.radius;
    out.points = scene.points;
    out.colors = scene.colors;
    error.clear();
    return true;
}

} // namespace instantgs
