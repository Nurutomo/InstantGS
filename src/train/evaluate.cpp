#include "evaluate.hpp"

#include "image.hpp"
#include "lpips.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>

namespace instantgs {
namespace {

bool fail(std::string &error, const std::string &message) {
    error = message;
    return false;
}

const std::string &camera_name(const SceneCamera &camera) {
    return camera.image_name.empty() ? camera.name : camera.image_name;
}

void append_camera(std::ostream &out, const SceneCamera &camera, std::uint64_t width,
                   std::uint64_t height, const char *frame = nullptr) {
    out << "  {\"name\":\"";
    for (unsigned char ch : camera_name(camera)) {
        if (ch < 32) {
            char escaped[7];
            std::snprintf(escaped, sizeof escaped, "\\u%04x", static_cast<unsigned>(ch));
            out << escaped;
        } else {
            if (ch == '"' || ch == '\\') out << '\\';
            out << ch;
        }
    }
    out << "\",\"split\":\"" << (frame ? "eval" : "train") << "\",\"width\":" << width
        << ",\"height\":" << height << ",\"fovX\":" << camera.fov_x << ",\"fovY\":" << camera.fov_y;
    // COLMAP camera-to-world columns: right, down, forward, center.
    const auto &p = camera.world_pose;
    auto column = [&](int i, int sign) {
        out << '[' << sign * p[0][i] << ',' << sign * p[1][i] << ',' << sign * p[2][i] << ']';
    };
    out << ",\"eye\":"; column(3, 1);
    out << ",\"forward\":"; column(2, 1);
    out << ",\"up\":"; column(1, -1);
    if (frame) out << ",\"original\":\"gt/" << frame << "\",\"render\":\"renders/" << frame << '"';
    out << '}';
}

float ssim_view(const std::vector<float> &prediction, const std::vector<float> &target,
                int width, int height) {
    constexpr float c1 = 0.01f * 0.01f;
    constexpr float c2 = 0.03f * 0.03f;
    constexpr int radius = 5;
    constexpr double sigma = 1.5;
    const auto tap = [sigma](int offset) {
        const double x = static_cast<double>(offset);
        return std::exp(-(x * x) / (2.0 * sigma * sigma));
    };
    double normalization = 0.0;
    for (int offset = -radius; offset <= radius; ++offset) normalization += tap(offset);
    const double normalization2 = normalization * normalization;
    double total = 0.0;
    const std::size_t values = static_cast<std::size_t>(width) * height * 3;
    for (int channel = 0; channel < 3; ++channel) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                double mux = 0.0, muy = 0.0, xx = 0.0, yy = 0.0, xy = 0.0;
                for (int oy = -radius; oy <= radius; ++oy) {
                    const int py = y + oy;
                    if (py < 0 || py >= height) continue;
                    for (int ox = -radius; ox <= radius; ++ox) {
                        const int px = x + ox;
                        if (px < 0 || px >= width) continue;
                        const double weight = tap(oy) * tap(ox) / normalization2;
                        const std::size_t i = (static_cast<std::size_t>(channel) * height + py) * width + px;
                        const double a = prediction[i], b = target[i];
                        mux += weight * a; muy += weight * b;
                        xx += weight * a * a; yy += weight * b * b; xy += weight * a * b;
                    }
                }
                const double vx = xx - mux * mux, vy = yy - muy * muy, cov = xy - mux * muy;
                total += ((2.0 * mux * muy + c1) * (2.0 * cov + c2)) /
                         ((mux * mux + muy * muy + c1) * (vx + vy + c2));
            }
        }
    }
    return static_cast<float>(total / values);
}

} // namespace

bool evaluate_views(VulkanForwardPipeline &pipeline, const gaussian_cloud &model,
                    const SceneData &scene, vec3 background, int sh_degree,
                    EvaluationMetrics &metrics, std::string &error,
                    const std::string &lpips_weights, const std::string &frame_dir, bool score_views) {
    metrics = {};
    error.clear();
    if (sh_degree < 0 || sh_degree > 3) return fail(error, "evaluation SH degree is outside [0, 3]");
    if (!std::isfinite(background.x) || !std::isfinite(background.y) || !std::isfinite(background.z))
        return fail(error, "evaluation background contains a non-finite value");
    const std::filesystem::path frames(frame_dir);
    if (!frame_dir.empty()) {
        std::error_code ec;
        for (auto name : {"renders", "gt"}) {
            std::filesystem::create_directories(frames / name, ec);
            if (ec) return fail(error, "cannot create evaluation directory: " + ec.message());
        }
    }
    Lpips lpips;
    if (!lpips_weights.empty() && !lpips.load(lpips_weights, error)) return false;
    auto eval_rows = scene.metadata.eval_rows;
    std::vector<std::size_t> train_rows;
    std::ostringstream manifest;
    if (!frame_dir.empty()) {
        train_rows = scene.metadata.train_rows;
        manifest.imbue(std::locale::classic());
        manifest << std::setprecision(12) << "{\"version\":1,\"cameras\":[\n";
    }
    const auto &cameras = scene.metadata.cameras;
    for (auto rows : {&eval_rows, &train_rows}) {
        for (auto row : *rows) {
            if (row >= cameras.size()) return fail(error, "camera row is out of range");
            const auto &c = cameras[row];
            if (!std::isfinite(c.fov_x) || !std::isfinite(c.fov_y)) return fail(error, "invalid camera FOV");
            for (const auto &axis : c.world_pose)
                for (double x : axis) if (!std::isfinite(x)) return fail(error, "invalid camera pose");
        }
        std::stable_sort(rows->begin(), rows->end(), [&](std::size_t a, std::size_t b) {
            return camera_name(cameras[a]) < camera_name(cameras[b]);
        });
    }
    for (std::size_t row : eval_rows) {
        const SceneCamera &metadata = scene.metadata.cameras[row];
        const std::filesystem::path path = std::filesystem::path(scene.image_folder) / metadata.name;
        rgb_image target;
        if (!load_scene_image_rgb8(path.string(), target, error)) {
            const std::string detail = error;
            return fail(error, path.string() + ": " + detail);
        }
        TrainingCamera camera_data;
        camera_data.scene_row = row;
        camera_data.width = target.width;
        camera_data.height = target.height;
        camera_data.fov_x = metadata.fov_x;
        camera_data.fov_y = metadata.fov_y;
        camera_data.world_pose = metadata.world_pose;
        camera_data.image_name = metadata.image_name;
        camera_data.target_rgb8 = target.rgb;
        const camera view = make_training_render_camera(camera_data, target.width, target.height, background);
        rgb_image rendered;
        if (!pipeline.run(model, view, sh_degree, rendered, error, static_cast<float>(scene.radius))) return false;
        const std::size_t pixels = static_cast<std::size_t>(target.width) * target.height;
        if (rendered.rgb.size() != pixels * 3) return fail(error, "evaluation render has the wrong image size");
        if (!frame_dir.empty()) {
            char name[32];
            std::snprintf(name, sizeof(name), "%05zu.png", metrics.views);
            if (!write_png((frames / "renders" / name).string(), rendered.rgb.data(), target.width, target.height, error) ||
                !write_png((frames / "gt" / name).string(), target.rgb.data(), target.width, target.height, error)) return false;
            if (metrics.views) manifest << ",\n";
            append_camera(manifest, metadata, target.width, target.height, name);
        }
        ++metrics.views;
        if (!score_views) continue;
        std::vector<float> prediction(pixels * 3), reference(pixels * 3);
        double mse = 0.0;
        for (std::size_t i = 0; i < pixels; ++i) {
            for (int channel = 0; channel < 3; ++channel) {
                const float a = static_cast<float>(rendered.rgb[i * 3 + channel]) / 255.0f;
                const float b = static_cast<float>(target.rgb[i * 3 + channel]) / 255.0f;
                prediction[static_cast<std::size_t>(channel) * pixels + i] = a;
                reference[static_cast<std::size_t>(channel) * pixels + i] = b;
                const double delta = a - b;
                mse += delta * delta;
            }
        }
        mse /= static_cast<double>(pixels * 3);
        double psnr = mse == 0.0 ? std::numeric_limits<double>::infinity() : -10.0 * std::log10(mse);
        double ssim = ssim_view(prediction, reference, target.width, target.height);
        if (!lpips_weights.empty()) {
            double score;
            if (!lpips.distance(prediction, reference, target.width, target.height, score, error)) return false;
            metrics.per_view_lpips.push_back(score);
        }
        metrics.per_view_psnr.push_back(psnr);
        metrics.per_view_ssim.push_back(ssim);
        metrics.image_names.push_back(metadata.image_name.empty() ? metadata.name : metadata.image_name);
        metrics.psnr += psnr;
        metrics.ssim += ssim;
        if (!lpips_weights.empty()) metrics.lpips += metrics.per_view_lpips.back();
    }
    if (!frame_dir.empty()) {
        bool comma = metrics.views != 0;
        for (auto row : train_rows) {
            const auto &c = cameras[row];
            if (comma) manifest << ",\n";
            append_camera(manifest, c, c.width, c.height);
            comma = true;
        }
        std::ofstream file(frames / "cameras.json");
        file << manifest.str() << "\n]}\n";
        file.close();
        if (!file) return fail(error, "cannot write evaluation cameras.json");
    }
    if (score_views && metrics.views != 0) {
        metrics.psnr /= metrics.views;
        metrics.ssim /= metrics.views;
        metrics.has_lpips = !lpips_weights.empty();
        if (metrics.has_lpips) metrics.lpips /= metrics.views;
    }
    error.clear();
    return true;
}

} // namespace instantgs
