#include "../../src/setup/colmap.hpp"
#include "../../src/train/trainer.hpp"
#include "../../src/render/image.hpp"
#include "../../src/render/renderer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace instantgs;

namespace {

constexpr double kEps = 1e-11;
using Bytes = std::vector<unsigned char>;

bool near(double a, double b) {
    return std::abs(a - b) <= kEps * (1.0 + std::max(std::abs(a), std::abs(b)));
}

struct TempFile {
    std::string path;
    TempFile() {
        static std::atomic<unsigned long long> sequence{0};
        path = (std::filesystem::temp_directory_path() /
                ("instantgs-setup-colmap-" + std::to_string(sequence.fetch_add(1)) + ".bin")).string();
        std::ofstream create(path, std::ios::binary | std::ios::trunc);
        assert(create);
    }
    ~TempFile() { std::remove(path.c_str()); }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
};

void put_u32(Bytes& bytes, uint32_t value) {
    for (int i = 0; i < 4; ++i)
        bytes.push_back(static_cast<unsigned char>(value >> (8 * i)));
}

void put_i32(Bytes& bytes, int32_t value) {
    put_u32(bytes, static_cast<uint32_t>(value));
}

void put_u64(Bytes& bytes, uint64_t value) {
    for (int i = 0; i < 8; ++i)
        bytes.push_back(static_cast<unsigned char>(value >> (8 * i)));
}

void put_f64(Bytes& bytes, double value) {
    static_assert(sizeof(double) == sizeof(uint64_t), "64-bit double expected");
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof bits);
    put_u64(bytes, bits);
}

void put_bytes(Bytes& bytes, const std::string& text) {
    for (char c : text) bytes.push_back(static_cast<unsigned char>(c));
}

void put_name(Bytes& bytes, const std::string& name) {
    put_bytes(bytes, name);
    bytes.push_back(0);
}

void write_file(const TempFile& file, const Bytes& bytes) {
    std::ofstream out(file.path, std::ios::binary | std::ios::trunc);
    assert(out);
    if (!bytes.empty())
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    assert(out);
    out.close();
    assert(out);
}

struct RawCamera {
    int32_t id;
    int32_t model_id;
    uint64_t width;
    uint64_t height;
    std::vector<double> params;
};

Bytes cameras_bin(const std::vector<RawCamera>& cameras) {
    Bytes bytes;
    put_u64(bytes, cameras.size());
    for (const RawCamera& camera : cameras) {
        put_i32(bytes, camera.id);
        put_i32(bytes, camera.model_id);
        put_u64(bytes, camera.width);
        put_u64(bytes, camera.height);
        for (double param : camera.params) put_f64(bytes, param);
    }
    return bytes;
}

struct RawImage {
    int32_t id;
    std::array<double, 4> qvec;
    std::array<double, 3> tvec;
    int32_t camera_id;
    std::string name;
    uint64_t point_count = 0;
};

Bytes images_bin(const std::vector<RawImage>& images) {
    Bytes bytes;
    put_u64(bytes, images.size());
    for (const RawImage& image : images) {
        put_i32(bytes, image.id);
        for (double q : image.qvec) put_f64(bytes, q);
        for (double t : image.tvec) put_f64(bytes, t);
        put_i32(bytes, image.camera_id);
        put_name(bytes, image.name);
        put_u64(bytes, image.point_count);
        bytes.insert(bytes.end(),
                     static_cast<std::size_t>(image.point_count) * 24u,
                     static_cast<unsigned char>(0));
    }
    return bytes;
}

Bytes points3d_bin(const std::vector<std::array<double, 3>>& points,
                   const std::vector<std::array<std::uint8_t, 3>>& colors) {
    assert(points.size() == colors.size());
    Bytes bytes;
    put_u64(bytes, points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        put_u64(bytes, i + 1);
        for (double v : points[i]) put_f64(bytes, v);
        for (std::uint8_t v : colors[i]) bytes.push_back(v);
        put_f64(bytes, 0.1);
        put_u64(bytes, 0);
    }
    return bytes;
}

Bytes image_prefix(int32_t camera_id, const std::string& name) {
    Bytes bytes;
    put_u64(bytes, 1);
    put_i32(bytes, 1);
    for (int i = 0; i < 4; ++i) put_f64(bytes, 0.0);
    for (int i = 0; i < 3; ++i) put_f64(bytes, 0.0);
    put_i32(bytes, camera_id);
    put_bytes(bytes, name);
    return bytes;
}

template <typename Fn>
void expect_throw(Fn&& fn) {
    bool thrown = false;
    try {
        fn();
    } catch (const std::runtime_error& error) {
        thrown = true;
        assert(error.what() != nullptr && error.what()[0] != '\0');
    }
    if (!thrown) {
        std::fprintf(stderr, "expected an exception\n");
        std::abort();
    }
}

void test_cameras_bin() {
    TempFile file;
    write_file(file, cameras_bin({
        {5, 1, 800, 600, {400.0, 420.0, 400.0, 300.0}},
        {7, 0, 640, 480, {320.0, 320.0, 240.0}},
    }));
    const auto cameras = read_colmap_cameras(file.path);
    assert(cameras.size() == 2);
    assert(cameras[0].id == 5 && cameras[0].model_id == 1);
    assert(cameras[0].model == CameraModel::Pinhole);
    assert(cameras[0].width == 800 && cameras[0].height == 600);
    assert(cameras[0].params.size() == 4);
    assert(near(cameras[0].params[0], 400.0) && near(cameras[0].params[1], 420.0));
    assert(near(cameras[0].fx, 400.0) && near(cameras[0].fy, 420.0));
    assert(cameras[1].id == 7 && cameras[1].model_id == 0);
    assert(cameras[1].model == CameraModel::SimplePinhole);
    assert(cameras[1].width == 640 && cameras[1].height == 480);
    assert(cameras[1].params.size() == 3);
    assert(near(cameras[1].fx, 320.0) && near(cameras[1].fy, 320.0));

    /* Duplicate id overwrites in place, matching the baseline dict. */
    write_file(file, cameras_bin({
        {1, 0, 10, 10, {5.0, 5.0, 5.0}},
        {2, 1, 20, 20, {10.0, 11.0, 10.0, 11.0}},
        {1, 1, 30, 30, {15.0, 16.0, 15.0, 16.0}},
    }));
    const auto replaced = read_colmap_cameras(file.path);
    assert(replaced.size() == 2);
    assert(replaced[0].id == 1 && replaced[0].model == CameraModel::Pinhole);
    assert(replaced[0].width == 30);
}

void test_cameras_bin_rejects_bad_input() {
    TempFile file;
    write_file(file, cameras_bin({{1, 2, 640, 480, {1.0, 2.0, 3.0, 4.0}}}));
    expect_throw([&] { (void)read_colmap_cameras(file.path); });

    write_file(file, cameras_bin({{1, 99, 640, 480, {}}}));
    expect_throw([&] { (void)read_colmap_cameras(file.path); });

    Bytes truncated = cameras_bin({{1, 1, 800, 600, {400.0, 420.0, 400.0, 300.0}}});
    truncated.pop_back();
    write_file(file, truncated);
    expect_throw([&] { (void)read_colmap_cameras(file.path); });

    Bytes short_header;
    put_u64(short_header, 1);
    put_i32(short_header, 1);
    put_i32(short_header, 1);
    write_file(file, short_header);
    expect_throw([&] { (void)read_colmap_cameras(file.path); });

    write_file(file, Bytes{});
    expect_throw([&] { (void)read_colmap_cameras(file.path); });

    Bytes huge_count;
    put_u64(huge_count, std::numeric_limits<uint64_t>::max());
    write_file(file, huge_count);
    expect_throw([&] { (void)read_colmap_cameras(file.path); });

    std::remove(file.path.c_str());
    expect_throw([&] { (void)read_colmap_cameras(file.path); });
}

void test_images_bin() {
    TempFile file;
    const std::array<double, 4> identity = {{1.0, 0.0, 0.0, 0.0}};
    const std::array<double, 4> rotated = {{0.5, 0.5, 0.5, 0.5}};
    write_file(file, images_bin({
        {10, identity, {{1.0, 2.0, 3.0}}, 5, "b.jpg", 2},
        {11, rotated, {{4.0, 5.0, 6.0}}, 7, "a.e.png", 0},
        {12, identity, {{7.0, 8.0, 9.0}}, 5, ".hidden", 1},
    }));
    const auto images = read_colmap_images(file.path);
    assert(images.size() == 3);
    assert(images[0].id == 10 && images[0].camera_id == 5 && images[0].name == "b.jpg");
    assert(images[0].qvec[0] == 1.0 && images[0].qvec[1] == 0.0);
    assert(images[0].tvec[0] == 1.0 && images[0].tvec[1] == 2.0 && images[0].tvec[2] == 3.0);
    assert(images[1].id == 11 && images[1].name == "a.e.png");
    assert(near(images[1].qvec[1], 0.5) && near(images[1].tvec[2], 6.0));
    assert(images[2].id == 12 && images[2].name == ".hidden");

    /* Duplicate id overwrites in place, matching the baseline dict. */
    write_file(file, images_bin({
        {10, identity, {{0.0, 0.0, 0.0}}, 5, "old.jpg", 0},
        {11, identity, {{1.0, 0.0, 0.0}}, 5, "keep.jpg", 0},
        {10, identity, {{2.0, 0.0, 0.0}}, 5, "new.jpg", 0},
    }));
    const auto replaced = read_colmap_images(file.path);
    assert(replaced.size() == 2);
    assert(replaced[0].id == 10 && replaced[0].name == "new.jpg");
    assert(replaced[1].id == 11 && replaced[1].name == "keep.jpg");
}

void test_images_bin_rejects_bad_input() {
    TempFile file;
    const std::array<double, 4> identity = {{1.0, 0.0, 0.0, 0.0}};
    const std::array<double, 3> zero = {{0.0, 0.0, 0.0}};

    write_file(file, images_bin({{10, identity, zero, 5, "dir/img.jpg", 0}}));
    expect_throw([&] { (void)read_colmap_images(file.path); });

    write_file(file, images_bin({{10, identity, zero, 5, "dir\\img.jpg", 0}}));
    expect_throw([&] { (void)read_colmap_images(file.path); });

    std::string invalid_utf8;
    invalid_utf8.push_back(static_cast<char>(0xff));
    write_file(file, images_bin({{10, identity, zero, 5, invalid_utf8, 0}}));
    expect_throw([&] { (void)read_colmap_images(file.path); });

    write_file(file, image_prefix(5, "unterminated"));
    expect_throw([&] { (void)read_colmap_images(file.path); });

    Bytes truncated_count = images_bin({{10, identity, zero, 5, "img.jpg", 0}});
    truncated_count.pop_back();
    write_file(file, truncated_count);
    expect_throw([&] { (void)read_colmap_images(file.path); });

    Bytes huge_points = images_bin({{10, identity, zero, 5, "img.jpg", 0}});
    for (std::size_t i = huge_points.size() - 8; i < huge_points.size(); ++i)
        huge_points[i] = 0xff;
    write_file(file, huge_points);
    expect_throw([&] { (void)read_colmap_images(file.path); });

    Bytes truncated_points = images_bin({{10, identity, zero, 5, "img.jpg", 1}});
    truncated_points.pop_back();
    write_file(file, truncated_points);
    expect_throw([&] { (void)read_colmap_images(file.path); });

    write_file(file, Bytes{});
    expect_throw([&] { (void)read_colmap_images(file.path); });

    Bytes huge_count;
    put_u64(huge_count, std::numeric_limits<uint64_t>::max());
    write_file(file, huge_count);
    expect_throw([&] { (void)read_colmap_images(file.path); });

    std::remove(file.path.c_str());
    expect_throw([&] { (void)read_colmap_images(file.path); });
}

CameraIntrinsics make_intrinsics(int32_t id, int32_t model_id, uint64_t width,
                                 uint64_t height, std::vector<double> params) {
    CameraIntrinsics intrinsics;
    intrinsics.id = id;
    intrinsics.model_id = model_id;
    intrinsics.model = model_id == 0 ? CameraModel::SimplePinhole : CameraModel::Pinhole;
    intrinsics.width = width;
    intrinsics.height = height;
    intrinsics.params = std::move(params);
    intrinsics.fx = intrinsics.params[0];
    intrinsics.fy = model_id == 0 ? intrinsics.params[0] : intrinsics.params[1];
    return intrinsics;
}

void test_scene_description_and_split() {
    const std::vector<CameraIntrinsics> intrinsics = {
        make_intrinsics(5, 1, 800, 600, {400.0, 420.0, 400.0, 300.0}),
        make_intrinsics(7, 0, 640, 480, {320.0, 320.0, 240.0}),
    };
    std::vector<ImageRecord> images;
    for (int i = 0; i < 18; ++i) {
        ImageRecord image;
        image.id = 100 + i;
        image.qvec = {{1.0, 0.0, 0.0, 0.0}};
        image.tvec = {{static_cast<double>(i), -1.0, 0.5}};
        image.camera_id = (i % 2 == 0) ? 5 : 7;
        char name[32];
        std::snprintf(name, sizeof name, "img%02d.jpg", 17 - i);
        image.name = name;
        images.push_back(image);
    }

    SceneDescription scene = describe_scene(intrinsics, images);
    assert(scene.cameras.size() == 18);
    assert(scene.cameras[0].name == "img17.jpg");
    assert(scene.cameras[0].image_name == "img17");
    assert(scene.cameras[0].image_id == 100 && scene.cameras[0].camera_id == 5);
    assert(near(scene.cameras[0].qvec[0], 1.0));
    assert(near(scene.cameras[0].tvec[0], 0.0) && near(scene.cameras[0].tvec[1], -1.0));
    assert(near(scene.cameras[0].fov_x, 2.0 * std::atan(800.0 / (2.0 * 400.0))));
    assert(near(scene.cameras[0].fov_y, 2.0 * std::atan(600.0 / (2.0 * 420.0))));
    assert(scene.cameras[0].width == 800 && scene.cameras[0].height == 600);
    assert(near(scene.cameras[0].world_pose[0][0], 1.0));
    assert(near(scene.cameras[0].world_pose[1][1], 1.0));
    assert(near(scene.cameras[0].world_pose[2][2], 1.0));
    assert(near(scene.cameras[0].world_pose[0][3], 0.0));
    assert(near(scene.cameras[0].world_pose[1][3], 1.0));
    assert(near(scene.cameras[0].world_pose[2][3], -0.5));
    assert(scene.cameras[0].world_pose[3][3] == 1.0);
    assert(scene.cameras[0].world_pose[3][0] == 0.0);

    assert(scene.cameras[1].camera_id == 7 && scene.cameras[1].name == "img16.jpg");
    assert(scene.cameras[1].width == 640 && scene.cameras[1].height == 480);
    assert(near(scene.cameras[1].fov_x, 2.0 * std::atan(640.0 / (2.0 * 320.0))));
    assert(near(scene.cameras[1].fov_y, 2.0 * std::atan(480.0 / (2.0 * 320.0))));

    assert(scene.eval_rows.empty());
    assert(scene.train_rows.size() == 18);
    for (std::size_t i = 0; i < 18; ++i) assert(scene.train_rows[i] == 17 - i);

    split_scene(scene, true);
    assert(scene.train_rows.size() == 15 && scene.eval_rows.size() == 3);
    assert(scene.eval_rows[0] == 17 && scene.eval_rows[1] == 9 && scene.eval_rows[2] == 1);
    assert(scene.cameras[scene.eval_rows[0]].name == "img00.jpg");
    assert(scene.cameras[scene.eval_rows[1]].name == "img08.jpg");
    assert(scene.cameras[scene.eval_rows[2]].name == "img16.jpg");
    assert(scene.train_rows[0] == 16 && scene.train_rows[6] == 10);
    assert(scene.train_rows[7] == 8 && scene.train_rows.back() == 0);

    split_scene(scene, false);
    assert(scene.eval_rows.empty());
    assert(scene.train_rows.size() == 18);
    assert(scene.train_rows[0] == 17 && scene.train_rows[17] == 0);
}

void test_world_pose_for_rotated_camera() {
    const std::vector<CameraIntrinsics> intrinsics = {
        make_intrinsics(5, 1, 800, 600, {400.0, 420.0, 400.0, 300.0}),
    };
    ImageRecord image;
    image.id = 1;
    image.camera_id = 5;
    image.name = "rot.jpg";
    image.qvec = {{0.5, 0.5, 0.5, 0.5}};
    image.tvec = {{1.0, 2.0, 3.0}};
    const SceneDescription scene = describe_scene(intrinsics, {image});
    assert(scene.cameras.size() == 1);
    const auto& pose = scene.cameras[0].world_pose;
    const double expected_rotation[3][3] = {
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
        {1.0, 0.0, 0.0},
    };
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col)
            assert(near(pose[static_cast<std::size_t>(row)]
                           [static_cast<std::size_t>(col)],
                        expected_rotation[row][col]));
    assert(near(pose[0][3], -2.0));
    assert(near(pose[1][3], -3.0));
    assert(near(pose[2][3], -1.0));
    assert(near(scene.cameras[0].qvec[3], 0.5));
    assert(near(scene.cameras[0].tvec[2], 3.0));
}

void test_scene_rejects_bad_metadata() {
    const std::vector<CameraIntrinsics> intrinsics = {
        make_intrinsics(5, 1, 800, 600, {400.0, 420.0, 400.0, 300.0}),
    };
    ImageRecord first;
    first.id = 1;
    first.camera_id = 5;
    first.name = "same.jpg";
    ImageRecord second = first;
    second.id = 2;
    second.name = "same.png";
    expect_throw([&] { (void)describe_scene(intrinsics, {first, second}); });

    ImageRecord unknown = first;
    unknown.id = 3;
    unknown.name = "unknown.jpg";
    unknown.camera_id = 999;
    expect_throw([&] { (void)describe_scene(intrinsics, {unknown}); });

    std::vector<CameraIntrinsics> unsupported = intrinsics;
    unsupported[0].model = CameraModel::Other;
    expect_throw([&] { (void)describe_scene(unsupported, {first}); });

    std::vector<CameraIntrinsics> short_params = intrinsics;
    short_params[0].params.resize(3);
    expect_throw([&] { (void)describe_scene(short_params, {first}); });
}

void test_knn_model_initialization() {
    SceneData scene;
    scene.points = {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 2, 0}}, {{0, 0, 3}}};
    scene.colors = {{{10, 20, 30}}, {{40, 50, 60}}, {{70, 80, 90}}, {{100, 110, 120}}};
    gaussian_cloud model;
    std::string error;
    assert(load_initial_model("", scene, model, error));
    assert(model.items.size() == 4);
    // Each point's 3 nearest squared distances are averaged before sqrt/log.
    const float expected_first = std::log(std::sqrt((1.0f + 4.0f + 9.0f) / 3.0f));
    assert(std::fabs(model.raw_scale[0][0] - expected_first) < 1e-6f);
    assert(model.raw_scale[0][0] == model.raw_scale[0][1]);
    assert(model.raw_scale[0][1] == model.raw_scale[0][2]);
    assert(model.raw_opacity[0] == logit_f(0.2f));
    assert(model.raw_rotation[0][0] == 1.0f);
    assert(model.raw_dc[0][0] == (10.0f / 255.0f - 0.5f) / 0.2820947918f);
}

void test_load_scene_directory() {
    static std::atomic<unsigned long long> sequence{0};
    const std::string root = (std::filesystem::temp_directory_path() /
        ("instantgs-setup-scene-" + std::to_string(sequence.fetch_add(1)))).string();
    std::filesystem::create_directories(root);
    const std::string sparse = root + "/sparse/0";
    std::filesystem::create_directories(sparse);
    {
        const Bytes bytes = cameras_bin({{5, 1, 2, 1, {1.0, 1.0, 1.0, 0.5}}});
        std::ofstream out(sparse + "/cameras.bin", std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    const std::array<double, 4> identity = {{1.0, 0.0, 0.0, 0.0}};
    {
        const Bytes bytes = images_bin({{7, identity, {{1.0, 0.0, 0.0}}, 5, "a.png", 0}});
        std::ofstream out(sparse + "/images.bin", std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    {
        const Bytes bytes = points3d_bin({{0.0, 0.0, -1.0}}, {{10, 20, 30}});
        std::ofstream out(sparse + "/points3D.bin", std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    std::filesystem::create_directory(root + "/images");
    {
        const unsigned char rgb[] = {10, 20, 30, 40, 50, 60};
        std::string error;
        assert(write_png((root + "/images/a.png"), rgb, 2, 1, error));
    }
    SceneData scene = load_colmap_scene(root, "images", false, true);
    assert(scene.metadata.cameras.size() == 1);
    assert(scene.points.size() == 1);
    assert(std::fabs(scene.points[0][2] + 1.0) < 1e-12);
    assert(scene.colors[0][0] == 10 && scene.colors[0][1] == 20 && scene.colors[0][2] == 30);
    assert(scene.radius > 0.0);
    TrainingDataset dataset;
    std::string error;
    ScheduleOptions options;
    options.iterations = 1000;
    assert(prepare_training_dataset(scene, options, dataset, error));
    assert(dataset.cameras.size() == 1);
    assert(dataset.cameras[0].width == 2 && dataset.cameras[0].height == 1);
    assert(dataset.cameras[0].target_rgb8.size() == 6);
    assert(dataset.cameras[0].target_rgb8[0] == 10 && dataset.cameras[0].target_rgb8[5] == 60);
    assert(dataset.schedule.settings.size() == 1001);
    scene.metadata.cameras.resize(3);
    scene.metadata.eval_rows = {1, 2};
    scene.metadata.cameras[0].width = 8;
    scene.metadata.cameras[0].height = 4;
    assert(prepare_training_dataset(scene, options, dataset, error));
    assert(dataset.cameras[0].width == 2 && dataset.cameras[0].height == 1);
    assert(dataset.eval_camera_count == 2);
    scene.metadata.cameras[0].height = 16;
    TrainingDataset invalid;
    assert(!prepare_training_dataset(scene, options, invalid, error));
    gaussian_cloud initial;
    assert(!load_initial_model("", scene, initial, error));
    assert(initial.items.empty() && !error.empty());
    std::vector<float> rendered(6, 0.5f), gradient;
    TrainingLossConfig loss;
    loss.weights.lambda_l1 = 1.0f;
    loss.weights.lambda_dssim = 0.0f;
    loss.weights.lambda_l2 = 0.0f;
    loss.pixel_gradient_scale = 3.0f;
    assert(compute_training_pixel_gradient(rendered, dataset.cameras[0], loss, gradient, error));
    float reported = -1;
    std::vector<float> matching;
    for (int byte : {10, 40, 20, 50, 30, 60}) matching.push_back(quantize_normalized_byte(byte));
    std::vector<float> zero_grad;
    assert(compute_training_pixel_gradient(matching, dataset.cameras[0], loss, zero_grad, error, &reported));
    assert(reported == 0.0f);
    for (float v : zero_grad) assert(v == 0.0f);
    assert(gradient.size() == 6);
    for (float value : gradient) assert(std::fabs(value - 0.5f) < 1e-6f);
    std::filesystem::remove_all(root);
}

void test_training_scene_loader_rejects_missing_image() {
    SceneData scene;
    scene.image_folder = (std::filesystem::temp_directory_path() / "instantgs-no-such-image-folder").string();
    SceneCamera camera;
    camera.name = "missing.png";
    camera.width = 2;
    camera.height = 2;
    camera.fov_x = camera.fov_y = 0.7;
    scene.metadata.cameras.push_back(camera);
    scene.metadata.train_rows.push_back(0);
    std::vector<TrainingCamera> cameras;
    std::string error;
    assert(!load_training_cameras(scene, cameras, error));
    assert(cameras.empty());
    assert(error.find("missing.png") != std::string::npos);

    ScheduleOptions options;
    TrainingDataset dataset;
    SceneData no_cameras;
    assert(!prepare_training_dataset(no_cameras, options, dataset, error));
    assert(error.find("no training cameras") != std::string::npos);
}

void test_read_scene_files() {
    TempFile cameras_file;
    TempFile images_file;
    const std::array<double, 4> identity = {{1.0, 0.0, 0.0, 0.0}};
    const std::array<double, 3> zero = {{0.0, 0.0, 0.0}};
    write_file(cameras_file, cameras_bin({
        {5, 1, 800, 600, {400.0, 420.0, 400.0, 300.0}},
        {7, 0, 640, 480, {320.0, 320.0, 240.0}},
    }));
    write_file(images_file, images_bin({
        {1, identity, zero, 5, "b.jpg", 0},
        {2, identity, zero, 7, "a.jpg", 0},
    }));
    const SceneDescription scene =
        read_colmap_scene(cameras_file.path, images_file.path, true);
    assert(scene.cameras.size() == 2);
    assert(scene.eval_rows.size() == 1 && scene.train_rows.size() == 1);
    assert(scene.cameras[scene.eval_rows[0]].name == "a.jpg");
    assert(scene.cameras[scene.train_rows[0]].name == "b.jpg");
}

} // namespace

int main() {
    test_cameras_bin();
    test_cameras_bin_rejects_bad_input();
    test_images_bin();
    test_images_bin_rejects_bad_input();
    test_scene_description_and_split();
    test_world_pose_for_rotated_camera();
    test_scene_rejects_bad_metadata();
    test_knn_model_initialization();
    test_load_scene_directory();
    test_training_scene_loader_rejects_missing_image();
    test_read_scene_files();
    return 0;
}
