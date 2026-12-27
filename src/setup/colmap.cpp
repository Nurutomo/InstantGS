#include "colmap.hpp"
#include "image.hpp"
#include "renderer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace instantgs {
namespace {

constexpr uint64_t kCameraHeaderSize = 24;          /* id, model_id, width, height */
constexpr uint64_t kImagePoseSize = 64;             /* id, 7 doubles, camera id */
constexpr uint64_t kPoints2DRecordSize = 24;        /* double x, double y, int64 id */
constexpr uint64_t kMinImageRecordSize = kImagePoseSize + 1 + 8;

const char* model_name(int32_t model_id) {
    switch (model_id) {
    case 0: return "SIMPLE_PINHOLE";
    case 1: return "PINHOLE";
    case 2: return "SIMPLE_RADIAL";
    case 3: return "RADIAL";
    case 4: return "OPENCV";
    case 5: return "OPENCV_FISHEYE";
    case 6: return "FULL_OPENCV";
    case 7: return "FOV";
    case 8: return "SIMPLE_RADIAL_FISHEYE";
    case 9: return "RADIAL_FISHEYE";
    case 10: return "THIN_PRISM_FISHEYE";
    default: return nullptr;
    }
}

class BinaryReader {
public:
    explicit BinaryReader(const std::string& path)
        : path_(path), in_(path, std::ios::binary | std::ios::ate) {
        if (!in_) fail("cannot open file");
        const std::streamoff end = static_cast<std::streamoff>(in_.tellg());
        if (end < 0) fail("cannot determine file size");
        remaining_ = static_cast<uint64_t>(end);
        in_.seekg(0, std::ios::beg);
        if (!in_) fail("cannot seek in file");
    }

    uint64_t remaining() const { return remaining_; }

    uint8_t read_u8() {
        uint8_t value = 0;
        read_bytes(&value, sizeof value);
        return value;
    }

    uint64_t read_u64() {
        uint8_t bytes[8];
        read_bytes(bytes, sizeof bytes);
        uint64_t value = 0;
        for (unsigned i = 0; i < 8; ++i)
            value |= static_cast<uint64_t>(bytes[i]) << (8u * i);
        return value;
    }

    int32_t read_i32() {
        uint8_t bytes[4];
        read_bytes(bytes, sizeof bytes);
        uint32_t value = 0;
        for (unsigned i = 0; i < 4; ++i)
            value |= static_cast<uint32_t>(bytes[i]) << (8u * i);
        if (value <= 0x7fffffffU) return static_cast<int32_t>(value);
        return -1 - static_cast<int32_t>(~value);
    }

    double read_f64() {
        static_assert(sizeof(double) == sizeof(uint64_t), "COLMAP requires 64-bit doubles");
        const uint64_t bits = read_u64();
        double value;
        std::memcpy(&value, &bits, sizeof value);
        return value;
    }

    std::string read_c_string() {
        std::string value;
        for (;;) {
            if (remaining_ == 0) fail("image name is not NUL-terminated");
            const uint8_t c = read_u8();
            if (c == 0) return value;
            value.push_back(static_cast<char>(c));
        }
    }

    void read_bytes(void* dst, std::size_t count) {
        if (count > remaining_) fail("unexpected end of file");
        if (count > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max()))
            fail("read is too large");
        if (count == 0) return;
        in_.read(static_cast<char*>(dst), static_cast<std::streamsize>(count));
        if (!in_) fail("unexpected end of file");
        remaining_ -= count;
    }

    void skip(uint64_t count) {
        if (count > remaining_) fail("unexpected end of file");
        if (count > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max()))
            fail("skip is too large");
        if (count == 0) return;
        in_.seekg(static_cast<std::streamoff>(count), std::ios::cur);
        if (!in_) fail("cannot seek in file");
        remaining_ -= count;
    }

    [[noreturn]] void fail(const std::string& message) const {
        throw std::runtime_error(path_ + ": " + message);
    }

private:
    std::string path_;
    std::ifstream in_;
    uint64_t remaining_ = 0;
};

bool valid_utf8(const std::string& text) {
    const auto at = [&](std::size_t i) {
        return static_cast<unsigned char>(text[i]);
    };
    const std::size_t n = text.size();
    std::size_t i = 0;
    while (i < n) {
        const unsigned char c = at(i);
        if (c < 0x80) {
            ++i;
        } else if (c >= 0xC2 && c <= 0xDF) {
            if (i + 1 >= n || (at(i + 1) & 0xC0) != 0x80) return false;
            i += 2;
        } else if (c == 0xE0) {
            if (i + 2 >= n || at(i + 1) < 0xA0 || at(i + 1) > 0xBF ||
                (at(i + 2) & 0xC0) != 0x80) return false;
            i += 3;
        } else if ((c >= 0xE1 && c <= 0xEC) || (c >= 0xEE && c <= 0xEF)) {
            if (i + 2 >= n || (at(i + 1) & 0xC0) != 0x80 ||
                (at(i + 2) & 0xC0) != 0x80) return false;
            i += 3;
        } else if (c == 0xED) {
            if (i + 2 >= n || at(i + 1) < 0x80 || at(i + 1) > 0x9F ||
                (at(i + 2) & 0xC0) != 0x80) return false;
            i += 3;
        } else if (c == 0xF0) {
            if (i + 3 >= n || at(i + 1) < 0x90 || at(i + 1) > 0xBF ||
                (at(i + 2) & 0xC0) != 0x80 || (at(i + 3) & 0xC0) != 0x80) return false;
            i += 4;
        } else if (c >= 0xF1 && c <= 0xF3) {
            if (i + 3 >= n || (at(i + 1) & 0xC0) != 0x80 ||
                (at(i + 2) & 0xC0) != 0x80 || (at(i + 3) & 0xC0) != 0x80) return false;
            i += 4;
        } else if (c == 0xF4) {
            if (i + 3 >= n || at(i + 1) < 0x80 || at(i + 1) > 0x8F ||
                (at(i + 2) & 0xC0) != 0x80 || (at(i + 3) & 0xC0) != 0x80) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

void validate_image_name(const std::string& path, const std::string& name) {
    if (!valid_utf8(name))
        throw std::runtime_error(path + ": image name is not valid UTF-8");
    if (name.find('/') != std::string::npos || name.find('\\') != std::string::npos) {
        throw std::runtime_error(path + ": image name must be a file name without folders, got '" +
                                 name + "'");
    }
}

/* os.path.splitext(name)[0] for names that contain no path separators. */
std::string image_stem(const std::string& name) {
    const std::size_t dot = name.rfind('.');
    if (dot == std::string::npos) return name;
    std::size_t i = 0;
    while (i < dot && name[i] == '.') ++i;
    return i < dot ? name.substr(0, dot) : name;
}

const char* model_name(CameraModel model) {
    switch (model) {
    case CameraModel::SimplePinhole: return "SIMPLE_PINHOLE";
    case CameraModel::Pinhole: return "PINHOLE";
    default: return "unknown";
    }
}

} // namespace

std::array<std::array<double, 3>, 3> qvec_to_rotmat(const std::array<double, 4>& qvec) {
    const double w = qvec[0], x = qvec[1], y = qvec[2], z = qvec[3];
    std::array<std::array<double, 3>, 3> r{};
    r[0] = {{1.0 - 2.0 * y * y - 2.0 * z * z, 2.0 * x * y - 2.0 * w * z,
             2.0 * z * x + 2.0 * w * y}};
    r[1] = {{2.0 * x * y + 2.0 * w * z, 1.0 - 2.0 * x * x - 2.0 * z * z,
             2.0 * y * z - 2.0 * w * x}};
    r[2] = {{2.0 * z * x - 2.0 * w * y, 2.0 * y * z + 2.0 * w * x,
             1.0 - 2.0 * x * x - 2.0 * y * y}};
    return r;
}

double focal_to_fov(double focal, uint64_t pixels) {
    return 2.0 * std::atan(static_cast<double>(pixels) / (2.0 * focal));
}

std::vector<CameraIntrinsics> read_colmap_cameras(const std::string& path) {
    BinaryReader reader(path);
    const uint64_t count = reader.read_u64();
    if (count > reader.remaining() / kCameraHeaderSize)
        reader.fail("camera count exceeds file size");
    if (count > static_cast<uint64_t>(std::vector<CameraIntrinsics>().max_size()))
        reader.fail("camera count is too large");

    std::vector<CameraIntrinsics> cameras;
    cameras.reserve(static_cast<std::size_t>(count));
    std::unordered_map<int32_t, std::size_t> positions;
    for (uint64_t i = 0; i < count; ++i) {
        CameraIntrinsics camera;
        camera.id = reader.read_i32();
        camera.model_id = reader.read_i32();
        camera.width = reader.read_u64();
        camera.height = reader.read_u64();

        if (camera.model_id != 0 && camera.model_id != 1) {
            const char* name = model_name(camera.model_id);
            const std::string got = name ? std::string(name)
                                         : "model id " + std::to_string(camera.model_id);
            reader.fail("camera model must be PINHOLE or SIMPLE_PINHOLE, got " + got);
        }
        const int32_t num_params = camera.model_id == 0 ? 3 : 4;
        if (reader.remaining() < static_cast<uint64_t>(num_params) * sizeof(double))
            reader.fail("camera parameters are truncated");
        camera.params.resize(static_cast<std::size_t>(num_params));
        for (int32_t j = 0; j < num_params; ++j)
            camera.params[static_cast<std::size_t>(j)] = reader.read_f64();
        camera.model = camera.model_id == 0 ? CameraModel::SimplePinhole : CameraModel::Pinhole;
        camera.fx = camera.params[0];
        camera.fy = camera.model_id == 0 ? camera.params[0] : camera.params[1];

        const auto existing = positions.find(camera.id);
        if (existing == positions.end()) {
            positions.emplace(camera.id, cameras.size());
            cameras.push_back(std::move(camera));
        } else {
            cameras[existing->second] = std::move(camera);
        }
    }
    return cameras;
}

std::vector<ImageRecord> read_colmap_images(const std::string& path) {
    BinaryReader reader(path);
    const uint64_t count = reader.read_u64();
    if (count > reader.remaining() / kMinImageRecordSize)
        reader.fail("image count exceeds file size");
    if (count > static_cast<uint64_t>(std::vector<ImageRecord>().max_size()))
        reader.fail("image count is too large");

    std::vector<ImageRecord> images;
    images.reserve(static_cast<std::size_t>(count));
    std::unordered_map<int32_t, std::size_t> positions;
    for (uint64_t i = 0; i < count; ++i) {
        ImageRecord image;
        image.id = reader.read_i32();
        image.qvec = {{reader.read_f64(), reader.read_f64(), reader.read_f64(),
                       reader.read_f64()}};
        image.tvec = {{reader.read_f64(), reader.read_f64(), reader.read_f64()}};
        image.camera_id = reader.read_i32();
        image.name = reader.read_c_string();

        const uint64_t point_count = reader.read_u64();
        if (point_count > std::numeric_limits<uint64_t>::max() / kPoints2DRecordSize)
            reader.fail("points2D count is too large");
        const uint64_t skip_bytes = point_count * kPoints2DRecordSize;
        if (skip_bytes > reader.remaining())
            reader.fail("points2D data is truncated");
        reader.skip(skip_bytes);
        validate_image_name(path, image.name);

        const auto existing = positions.find(image.id);
        if (existing == positions.end()) {
            positions.emplace(image.id, images.size());
            images.push_back(std::move(image));
        } else {
            images[existing->second] = std::move(image);
        }
    }
    return images;
}

SceneDescription describe_scene(const std::vector<CameraIntrinsics>& cameras,
                                const std::vector<ImageRecord>& images) {
    std::unordered_map<int32_t, const CameraIntrinsics*> by_id;
    for (const auto& camera : cameras) by_id[camera.id] = &camera;

    SceneDescription scene;
    scene.cameras.reserve(images.size());
    std::unordered_map<std::string, std::size_t> stem_counts;
    for (const auto& image : images) {
        const auto found = by_id.find(image.camera_id);
        if (found == by_id.end()) {
            throw std::runtime_error("image '" + image.name +
                                     "' references unknown camera id " +
                                     std::to_string(image.camera_id));
        }
        const CameraIntrinsics& intr = *found->second;
        if (intr.model != CameraModel::SimplePinhole && intr.model != CameraModel::Pinhole) {
            throw std::runtime_error("camera " + std::to_string(intr.id) +
                                     ": camera model must be PINHOLE or SIMPLE_PINHOLE, got " +
                                     model_name(intr.model));
        }
        if (intr.model == CameraModel::SimplePinhole) {
            if (intr.params.size() < 3)
                throw std::runtime_error("camera " + std::to_string(intr.id) +
                                         ": SIMPLE_PINHOLE requires 3 parameters");
        } else if (intr.params.size() < 4) {
            throw std::runtime_error("camera " + std::to_string(intr.id) +
                                     ": PINHOLE requires 4 parameters");
        }

        const double fx = intr.params[0];
        const double fy = intr.model == CameraModel::SimplePinhole ? intr.params[0]
                                                                   : intr.params[1];
        const auto rotation = qvec_to_rotmat(image.qvec);
        std::array<std::array<double, 3>, 3> world_rotation{};
        for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 3; ++col)
                world_rotation[row][col] = rotation[col][row];
        std::array<double, 3> center{};
        for (int row = 0; row < 3; ++row) {
            double value = 0.0;
            for (int col = 0; col < 3; ++col)
                value += world_rotation[row][col] * image.tvec[static_cast<std::size_t>(col)];
            center[static_cast<std::size_t>(row)] = -value;
        }

        SceneCamera camera;
        camera.image_id = image.id;
        camera.camera_id = image.camera_id;
        camera.name = image.name;
        camera.image_name = image_stem(image.name);
        camera.qvec = image.qvec;
        camera.tvec = image.tvec;
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col)
                camera.world_pose[static_cast<std::size_t>(row)]
                                 [static_cast<std::size_t>(col)] =
                    world_rotation[static_cast<std::size_t>(row)]
                                  [static_cast<std::size_t>(col)];
            camera.world_pose[static_cast<std::size_t>(row)][3] =
                center[static_cast<std::size_t>(row)];
        }
        camera.world_pose[3] = {{0.0, 0.0, 0.0, 1.0}};
        camera.fov_x = focal_to_fov(fx, intr.width);
        camera.fov_y = focal_to_fov(fy, intr.height);
        camera.width = intr.width;
        camera.height = intr.height;
        ++stem_counts[camera.image_name];
        scene.cameras.push_back(std::move(camera));
    }
    for (const auto& camera : scene.cameras) {
        const std::size_t count = stem_counts[camera.image_name];
        if (count > 1) {
            throw std::runtime_error("image name stems must be unique, got " +
                                     std::to_string(count) + " images named '" +
                                     camera.image_name + "'");
        }
    }
    split_scene(scene, false);
    return scene;
}

void split_scene(SceneDescription& scene, bool eval) {
    std::vector<std::size_t> rows(scene.cameras.size());
    for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = i;
    std::stable_sort(rows.begin(), rows.end(), [&](std::size_t a, std::size_t b) {
        return scene.cameras[a].image_name < scene.cameras[b].image_name;
    });
    scene.train_rows.clear();
    scene.eval_rows.clear();
    if (!eval) {
        scene.train_rows = rows;
        return;
    }
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (i % 8 == 0)
            scene.eval_rows.push_back(rows[i]);
        else
            scene.train_rows.push_back(rows[i]);
    }
}

SceneDescription read_colmap_scene(const std::string& cameras_path,
                                   const std::string& images_path, bool eval) {
    const auto cameras = read_colmap_cameras(cameras_path);
    const auto images = read_colmap_images(images_path);
    SceneDescription scene = describe_scene(cameras, images);
    split_scene(scene, eval);
    return scene;
}

bool load_training_cameras(const SceneData& scene, std::vector<TrainingCamera>& out,
                           std::string& error) {
    out.clear();
    if (scene.image_folder.empty()) {
        error = "scene image folder is empty";
        return false;
    }
    out.reserve(scene.metadata.train_rows.size());
    for (std::size_t row : scene.metadata.train_rows) {
        if (row >= scene.metadata.cameras.size()) {
            out.clear();
            error = "training camera row is out of range";
            return false;
        }
        const SceneCamera& metadata = scene.metadata.cameras[row];
        if (metadata.width == 0 || metadata.height == 0 || metadata.width > 16384 ||
            metadata.height > 16384 || !(metadata.fov_x > 0.0) || !(metadata.fov_y > 0.0)) {
            out.clear();
            error = metadata.name + ": invalid camera dimensions or field of view";
            return false;
        }
        const std::filesystem::path image_path = std::filesystem::path(scene.image_folder) / metadata.name;
        rgb_image decoded;
        if (!load_image_rgb8(image_path.string(), decoded, error)) {
            out.clear();
            error = image_path.string() + ": " + error;
            return false;
        }
        // Pyramid images preserve field of view; odd dimensions may round either way.
        const auto matches = [&](int factor) {
            const auto scaled = [factor](int pixels, int original) {
                return pixels == original / factor || pixels == (original + factor - 1) / factor;
            };
            return scaled(decoded.width, metadata.width) && scaled(decoded.height, metadata.height);
        };
        if (!matches(1) && !matches(2) && !matches(4) && !matches(8)) {
            out.clear();
            error = image_path.string() + ": decoded dimensions do not match a COLMAP image level";
            return false;
        }
        if (decoded.width > 1600) {
            const double scale = static_cast<double>(decoded.width) / 1600.0;
            const int width = static_cast<int>(decoded.width / scale);
            const int height = std::max(1, static_cast<int>(decoded.height / scale));
            rgb_image capped;
            if (!resize_rgb8(decoded, width, height, capped, error)) {
                out.clear();
                error = image_path.string() + ": " + error;
                return false;
            }
            decoded = std::move(capped);
        }
        TrainingCamera camera;
        camera.scene_row = row;
        camera.width = decoded.width;
        camera.height = decoded.height;
        camera.fov_x = metadata.fov_x;
        camera.fov_y = metadata.fov_y;
        camera.world_pose = metadata.world_pose;
        camera.image_name = metadata.image_name;
        camera.target_rgb8 = std::move(decoded.rgb);
        out.push_back(std::move(camera));
    }
    error.clear();
    return true;
}

SceneData load_colmap_scene(const std::string& root, const std::string& images_folder,
                            bool eval, bool require_point_cloud) {
    const std::filesystem::path base(root);
    const std::filesystem::path sparse =
        std::filesystem::exists(base / "sparse" / "0" / "images.bin")
            ? base / "sparse" / "0"
            : base / "sparse";
    SceneData scene;
    scene.metadata = read_colmap_scene((sparse / "cameras.bin").string(),
                                       (sparse / "images.bin").string(), eval);
    scene.image_folder = (base / images_folder).string();

    const std::filesystem::path point_path = sparse / "points3D.bin";
    if (require_point_cloud && !std::filesystem::exists(point_path))
        throw std::runtime_error(point_path.string() + ": point cloud does not exist");
    if (std::filesystem::exists(point_path)) {
        BinaryReader reader(point_path.string());
        const uint64_t count = reader.read_u64();
        constexpr uint64_t kPointHeaderSize = 8 + 24 + 3 + 8 + 8;
        if (count > reader.remaining() / kPointHeaderSize)
            reader.fail("point count exceeds file size");
        scene.points.reserve(static_cast<std::size_t>(count));
        scene.colors.reserve(static_cast<std::size_t>(count));
        for (uint64_t i = 0; i < count; ++i) {
            reader.read_u64();
            const float x = static_cast<float>(reader.read_f64());
            const float y = static_cast<float>(reader.read_f64());
            const float z = static_cast<float>(reader.read_f64());
            const std::uint8_t red = reader.read_u8();
            const std::uint8_t green = reader.read_u8();
            const std::uint8_t blue = reader.read_u8();
            reader.read_f64();
            const uint64_t track_length = reader.read_u64();
            if (track_length > reader.remaining() / 8)
                reader.fail("point track is truncated");
            reader.skip(track_length * 8);
            scene.points.push_back({{x, y, z}});
            scene.colors.push_back({{red, green, blue}});
        }
    }

    std::array<double, 3> mean{{0.0, 0.0, 0.0}};
    std::size_t center_count = 0;
    for (std::size_t row : scene.metadata.train_rows) {
        const auto& pose = scene.metadata.cameras[row].world_pose;
        for (int axis = 0; axis < 3; ++axis)
            mean[static_cast<std::size_t>(axis)] += pose[static_cast<std::size_t>(axis)][3];
        ++center_count;
    }
    if (center_count) {
        for (double& value : mean) value /= static_cast<double>(center_count);
        for (std::size_t row : scene.metadata.train_rows) {
            const auto& pose = scene.metadata.cameras[row].world_pose;
            double distance = 0.0;
            for (int axis = 0; axis < 3; ++axis) {
                const double delta = pose[static_cast<std::size_t>(axis)][3] -
                                     mean[static_cast<std::size_t>(axis)];
                distance += delta * delta;
            }
            scene.radius = std::max(scene.radius, std::sqrt(distance));
        }
    }
    if (!(scene.radius > 0.0) && !scene.points.empty()) {
        if (!center_count) {
            for (const auto& point : scene.points)
                for (int axis = 0; axis < 3; ++axis)
                    mean[static_cast<std::size_t>(axis)] += point[static_cast<std::size_t>(axis)];
            for (double& value : mean) value /= static_cast<double>(scene.points.size());
        }
        for (const auto& point : scene.points) {
            double distance = 0.0;
            for (int axis = 0; axis < 3; ++axis) {
                const double delta = point[static_cast<std::size_t>(axis)] -
                                     mean[static_cast<std::size_t>(axis)];
                distance += delta * delta;
            }
            scene.radius = std::max(scene.radius, std::sqrt(distance));
        }
    }
    scene.radius *= 1.1;
    return scene;
}

} // namespace instantgs
