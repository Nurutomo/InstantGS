#ifndef INSTANTGS_COLMAP_HPP
#define INSTANTGS_COLMAP_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace instantgs {

enum class CameraModel { SimplePinhole, Pinhole, Other };

struct CameraIntrinsics {
    int32_t id = 0;
    int32_t model_id = 0;
    CameraModel model = CameraModel::SimplePinhole;
    uint64_t width = 0;
    uint64_t height = 0;
    std::vector<double> params;
    double fx = 0.0;
    double fy = 0.0;
};

struct ImageRecord {
    int32_t id = 0;
    std::array<double, 4> qvec{}; /* w, x, y, z */
    std::array<double, 3> tvec{}; /* x, y, z */
    int32_t camera_id = 0;
    std::string name;
};

struct SceneCamera {
    int32_t image_id = 0;
    int32_t camera_id = 0;
    std::string name;       /* image file name from images.bin */
    std::string image_name; /* file name without extension (baseline CameraMetadata.image_name) */
    std::array<double, 4> qvec{};
    std::array<double, 3> tvec{};
    /* Camera-to-world transform [rotation | center; 0 0 0 1]. */
    std::array<std::array<double, 4>, 4> world_pose{};
    double fov_x = 0.0;
    double fov_y = 0.0;
    uint64_t width = 0;
    uint64_t height = 0;
};

struct SceneDescription {
    std::vector<SceneCamera> cameras;
    std::vector<std::size_t> train_rows;
    std::vector<std::size_t> eval_rows;
};

struct SceneData {
    SceneDescription metadata;
    std::string image_folder;
    std::vector<std::array<float, 3>> points;
    std::vector<std::array<std::uint8_t, 3>> colors;
    double radius = 0.0;
};

struct TrainingCamera {
    std::size_t scene_row = 0;
    int width = 0;
    int height = 0;
    double fov_x = 0.0;
    double fov_y = 0.0;
    std::array<std::array<double, 4>, 4> world_pose{};
    std::string image_name;
    std::vector<std::uint8_t> target_rgb8;
};

/* Loads and validates the training split's images in metadata order. */
bool load_training_cameras(const SceneData& scene, std::vector<TrainingCamera>& out,
                           std::string& error);

/* Resolves sparse/0 before sparse, loads camera metadata and points3D.bin. */
SceneData load_colmap_scene(const std::string& root, const std::string& images_folder,
                            bool eval, bool require_point_cloud = true);

/* Standard COLMAP quaternion-to-rotation-matrix conversion. */
std::array<std::array<double, 3>, 3> qvec_to_rotmat(const std::array<double, 4>& qvec);
double focal_to_fov(double focal, uint64_t pixels);

std::vector<CameraIntrinsics> read_colmap_cameras(const std::string& path);
std::vector<ImageRecord> read_colmap_images(const std::string& path);

SceneDescription describe_scene(const std::vector<CameraIntrinsics>& cameras,
                                const std::vector<ImageRecord>& images);
void split_scene(SceneDescription& scene, bool eval);
SceneDescription read_colmap_scene(const std::string& cameras_path,
                                   const std::string& images_path, bool eval);

} // namespace instantgs

#endif
