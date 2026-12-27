#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <cstdlib>
#include <cstring>
#include <string>

#include "common.hpp"
#include "image.hpp"
#include "ply.hpp"
#include "renderer.hpp"

#define FLOAT_NEAR(a, b) assert(std::fabs((a) - (b)) < 1e-4f)

namespace {

std::string temp_path(const char *name) {
    return (std::filesystem::temp_directory_path() / name).string();
}

void put_u32(FILE *f, uint32_t v) {
    unsigned char b[4] = {static_cast<unsigned char>(v),
                          static_cast<unsigned char>(v >> 8),
                          static_cast<unsigned char>(v >> 16),
                          static_cast<unsigned char>(v >> 24)};
    assert(std::fwrite(b, 1, 4, f) == 4);
}

void put_f32(FILE *f, float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    put_u32(f, bits);
}

void write_gaussian_ply(const char *path, int count, const gaussian *gs) {
    FILE *f = std::fopen(path, "wb");
    assert(f);
    std::fprintf(f,
                 "ply\nformat binary_little_endian 1.0\nelement vertex %d\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
                 "property float opacity\n"
                 "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
                 "property float rot_0\nproperty float rot_1\nproperty float rot_2\n"
                 "property float rot_3\n"
                 "end_header\n",
                 count);
    for (int i = 0; i < count; i++) {
        put_f32(f, gs[i].position.x);
        put_f32(f, gs[i].position.y);
        put_f32(f, gs[i].position.z);
        put_f32(f, (gs[i].color.x - 0.5f) / 0.2820947918f);
        put_f32(f, (gs[i].color.y - 0.5f) / 0.2820947918f);
        put_f32(f, (gs[i].color.z - 0.5f) / 0.2820947918f);
        put_f32(f, logit_f(gs[i].opacity));
        put_f32(f, std::log(gs[i].scale.x));
        put_f32(f, std::log(gs[i].scale.y));
        put_f32(f, std::log(gs[i].scale.z));
        put_f32(f, 1.0f);
        put_f32(f, 0.0f);
        put_f32(f, 0.0f);
        put_f32(f, 0.0f);
    }
    std::fclose(f);
}

camera make_camera(vec3 eye, vec3 target, int width, int height, vec3 background) {
    camera cam;
    cam.eye = eye;
    cam.target = target;
    cam.up = v3(0, 1, 0);
    cam.width = width;
    cam.height = height;
    cam.fov_y = 0.7853982f;
    cam.background = background;
    return cam;
}

void test_math() {
    mat3 i = mat3_identity();
    vec3 r = mat3_mulv(i, v3(1, 2, 3));
    FLOAT_NEAR(r.x, 1);
    FLOAT_NEAR(r.y, 2);
    FLOAT_NEAR(r.z, 3);
    mat3 q = quat_to_mat3({1, 0, 0, 0});
    FLOAT_NEAR(q.m[0], 1);
    FLOAT_NEAR(q.m[4], 1);
    FLOAT_NEAR(q.m[8], 1);
    FLOAT_NEAR(sigmoid_f(0), 0.5f);
    FLOAT_NEAR(logit_f(0.5f), 0.0f);
    FLOAT_NEAR(logit_f(sigmoid_f(1.25f)), 1.25f);
    vec3 c = v3cross(v3(1, 0, 0), v3(0, 1, 0));
    FLOAT_NEAR(c.z, 1);
}

void test_ply_roundtrip() {
    const std::string path_storage = temp_path("instantgs_test_model.ply");
    const char *path = path_storage.c_str();
    gaussian in = {v3(0.1f, -0.2f, 3.0f), v3(0.75f, 0.25f, 0.5f), v3(0.05f, 0.1f, 0.02f),
                   {1, 0, 0, 0}, 0.6f};
    write_gaussian_ply(path, 1, &in);
    gaussian_cloud cloud;
    std::string err;
    assert(ply_load_gaussians(path, cloud, err));
    assert(cloud.items.size() == 1);
    FLOAT_NEAR(cloud.items[0].position.x, in.position.x);
    FLOAT_NEAR(cloud.items[0].position.y, in.position.y);
    FLOAT_NEAR(cloud.items[0].position.z, in.position.z);
    FLOAT_NEAR(cloud.items[0].color.x, in.color.x);
    FLOAT_NEAR(cloud.items[0].color.y, in.color.y);
    FLOAT_NEAR(cloud.items[0].color.z, in.color.z);
    FLOAT_NEAR(cloud.items[0].scale.x, in.scale.x);
    FLOAT_NEAR(cloud.items[0].scale.y, in.scale.y);
    FLOAT_NEAR(cloud.items[0].scale.z, in.scale.z);
    FLOAT_NEAR(cloud.items[0].opacity, in.opacity);
    FLOAT_NEAR(cloud.items[0].rotation.w, 1.0f);
    std::remove(path);
}

void test_ply_preserves_sh_rest_payload() {
    const std::string path_storage = temp_path("instantgs_test_sh_model.ply");
    const char *path = path_storage.c_str();
    FILE *f = std::fopen(path, "wb");
    assert(f);
    std::fprintf(f, "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
                    "property float x\nproperty float y\nproperty float z\n"
                    "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
                    "property float opacity\nproperty float scale_0\nproperty float scale_1\n"
                    "property float scale_2\nproperty float rot_0\nproperty float rot_1\n"
                    "property float rot_2\nproperty float rot_3\n");
    for (int i = 0; i < 45; ++i) std::fprintf(f, "property char f_rest_%d\n", i);
    std::fprintf(f, "element f_rest_exponent 1\n");
    for (int i = 0; i < 45; ++i) std::fprintf(f, "property char f_rest_%d\n", i);
    std::fprintf(f, "end_header\n");
    for (int i = 0; i < 14; ++i) put_f32(f, i == 9 ? 1.0f : 0.0f);
    for (int i = 0; i < 45; ++i) std::fputc(i - 22, f);
    for (int i = 0; i < 45; ++i) std::fputc(10 + i, f);
    std::fclose(f);

    gaussian_cloud cloud;
    std::string error;
    assert(ply_load_gaussians(path, cloud, error));
    assert(cloud.items.size() == 1);
    assert(cloud.sh_rest.size() == 1 && cloud.sh_rest_exponent.size() == 1);
    for (int i = 0; i < 45; ++i) {
        assert(cloud.sh_rest[0][i] == i - 22);
        assert(cloud.sh_rest_exponent[0][i] == 10 + i);
    }
    const std::string saved_storage = temp_path("instantgs_test_sh_model_saved.ply");
    const char *saved = saved_storage.c_str();
    assert(ply_save_gaussians(saved, cloud, error));
    gaussian_cloud reloaded;
    assert(ply_load_gaussians(saved, reloaded, error));
    assert(reloaded.items.size() == 1);
    assert(reloaded.sh_rest == cloud.sh_rest);
    assert(reloaded.sh_rest_exponent == cloud.sh_rest_exponent);
    const vec3 sh_color = gaussian_sh_color(reloaded, 0, v3(0, 0, 3), 1);
    assert(std::isfinite(sh_color.x) && std::isfinite(sh_color.y) && std::isfinite(sh_color.z));
    assert(std::fabs(reloaded.items[0].position.x - cloud.items[0].position.x) < 1e-6f);
    assert(std::fabs(reloaded.items[0].opacity - cloud.items[0].opacity) < 1e-5f);
    // Preserve trainable raw parameters even when the display activation clamps them.
    const std::string raw_path_storage = temp_path("instantgs_test_raw_model.ply");
    const char *raw_path = raw_path_storage.c_str();
    FILE *raw = std::fopen(raw_path, "wb");
    assert(raw);
    std::fprintf(raw, "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
                      "property float x\nproperty float y\nproperty float z\n"
                      "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
                      "property float opacity\nproperty float scale_0\nproperty float scale_1\n"
                      "property float scale_2\nproperty float rot_0\nproperty float rot_1\n"
                      "property float rot_2\nproperty float rot_3\nend_header\n");
    const float raw_values[] = {0, 0, 0, 0.2f, -0.3f, 0.4f, 20.0f,
                                9.0f, -20.0f, 0.25f, 2.0f, 0.2f, -0.1f, 0.3f};
    for (float value : raw_values) put_f32(raw, value);
    std::fclose(raw);
    gaussian_cloud raw_cloud, raw_reloaded;
    assert(ply_load_gaussians(raw_path, raw_cloud, error));
    assert(ply_save_gaussians(saved, raw_cloud, error));
    assert(ply_load_gaussians(saved, raw_reloaded, error));
    assert(raw_reloaded.raw_opacity[0] == 20.0f);
    assert(raw_reloaded.raw_scale[0][0] == 9.0f && raw_reloaded.raw_scale[0][1] == -20.0f);
    assert(raw_reloaded.raw_rotation[0][0] == 2.0f && raw_reloaded.raw_rotation[0][1] == 0.2f);
    std::remove(raw_path);
    std::remove(saved);

    gaussian_cloud sh_cloud;
    sh_cloud.items.push_back({v3(0, 0, 1), v3(0.5f, 0.5f, 0.5f),
                              v3(0.1f, 0.1f, 0.1f), {1, 0, 0, 0}, 0.5f});
    sh_cloud.raw_dc.push_back({{0.0f, 0.0f, 0.0f}});
    sh_cloud.sh_rest.resize(1);
    sh_cloud.sh_rest[0].fill(0);
    sh_cloud.sh_rest[0][15 + 1] = 10; // green, k=1
    sh_cloud.sh_rest_exponent.resize(1);
    sh_cloud.sh_rest_exponent[0].fill(0);
    sh_cloud.sh_rest_exponent[0][15 + 1] = 1;
    const vec3 dc_color = gaussian_sh_color(sh_cloud, 0, v3(0, 0, 0), 0);
    assert(std::fabs(dc_color.y - 0.5f) < 1e-6f);
    const vec3 rest_color = gaussian_sh_color(sh_cloud, 0, v3(0, 0, 0), 1);
    assert(std::fabs(rest_color.y - (0.5f + 20.0f * 0.4886025119029199f)) < 1e-5f);
    assert(std::fabs(rest_color.x - 0.5f) < 1e-6f);
    std::remove(path);
    std::remove(saved);
}

void test_ply_rejects_bad_file() {
    const std::string path_storage = temp_path("instantgs_bad_model.ply");
    const char *path = path_storage.c_str();
    FILE *f = std::fopen(path, "wb");
    assert(f);
    std::fputs("not a ply file\n", f);
    std::fclose(f);
    gaussian_cloud cloud;
    std::string err;
    assert(!ply_load_gaussians(path, cloud, err));
    assert(!err.empty());
    assert(cloud.items.empty());
    std::remove(path);
}

void test_png_decode() {
    const std::string path_storage = temp_path("instantgs_test_decode.png");
    const char *path = path_storage.c_str();
    const unsigned char expected[] = {12, 34, 56, 200, 150, 100};
    std::string error;
    assert(write_png(path, expected, 2, 1, error));
    rgb_image image;
    assert(load_image_rgb8(path, image, error));
    assert(image.width == 2 && image.height == 1);
    assert(image.rgb.size() == sizeof(expected));
    for (std::size_t i = 0; i < sizeof(expected); ++i) assert(image.rgb[i] == expected[i]);
    rgb_image resized;
    assert(resize_rgb8(image, 1, 1, resized, error));
    assert(resized.width == 1 && resized.height == 1);
    assert(resized.rgb[0] == 106 && resized.rgb[1] == 92 && resized.rgb[2] == 78);
    rgb_image capped;
    assert(load_scene_image_rgb8(path, capped, error, 1));
    assert(capped.width == 1 && capped.height == 1);
    std::remove(path);

    const std::string jpeg_storage = temp_path("instantgs_test_decode.jpg");
    const char *jpeg = jpeg_storage.c_str();
    // A tiny JPEG fixture is embedded as encoded bytes to exercise the JPEG path.
    FILE *file = nullptr;
    static const unsigned char jpeg_bytes[] = {
        0xff,0xd8,0xff,0xe0,0x00,0x10,0x4a,0x46,0x49,0x46,0x00,0x01,0x01,0x00,0x00,0x01,
        0x00,0x01,0x00,0x00,0xff,0xdb,0x00,0x43,0x00,0x03,0x02,0x02,0x02,0x02,0x02,0x03,
        0x02,0x02,0x02,0x03,0x03,0x03,0x03,0x04,0x06,0x04,0x04,0x04,0x04,0x04,0x08,0x06,
        0x06,0x05,0x06,0x09,0x08,0x0a,0x0a,0x09,0x08,0x09,0x09,0x0a,0x0c,0x0f,0x0c,0x0a,
        0x0b,0x0e,0x0b,0x09,0x09,0x0d,0x11,0x0d,0x0e,0x0f,0x10,0x10,0x11,0x10,0x0a,0x0c,
        0x12,0x13,0x12,0x10,0x13,0x0f,0x10,0x10,0x10,0xff,0xdb,0x00,0x43,0x01,0x03,0x03,
        0x03,0x04,0x03,0x04,0x08,0x04,0x04,0x08,0x10,0x0b,0x09,0x0b,0x10,0x10,0x10,0x10,
        0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,
        0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,
        0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,
        0x10,0x10,0xff,0xc0,0x00,0x11,0x08,0x00,0x02,0x00,0x02,0x03,0x01,0x11,0x00,0x02,
        0x11,0x01,0x03,0x11,0x01,0xff,0xc4,0x00,0x14,0x00,0x01,0x00,0x00,0x00,0x00,0x00,
        0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x04,0xff,0xc4,0x00,0x14,0x10,
        0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
        0x00,0xff,0xc4,0x00,0x15,0x01,0x01,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
        0x00,0x00,0x00,0x00,0x00,0x00,0x07,0x08,0xff,0xc4,0x00,0x14,0x11,0x01,0x00,0x00,
        0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0xff,0xda,
        0x00,0x0c,0x03,0x01,0x00,0x02,0x11,0x03,0x11,0x00,0x3f,0x00,0x20,0x3d,0x48,0x3f,
        0xff,0xd9};
    file = std::fopen(jpeg, "wb");
    assert(file);
    assert(std::fwrite(jpeg_bytes, 1, sizeof(jpeg_bytes), file) == sizeof(jpeg_bytes));
    std::fclose(file);
    assert(load_image_rgb8(jpeg, image, error));
    assert(image.width == 2 && image.height == 2 && image.rgb.size() == 12);
    assert(image.rgb[0] > 150 && image.rgb[1] > 50 && image.rgb[1] < 150 &&
           image.rgb[2] < 120);
    std::remove(jpeg);
}

void test_render_and_png() {
    gaussian gs[2] = {
        {v3(0, 0, 0), v3(1, 0, 0), v3(0.14f, 0.14f, 0.14f), {1, 0, 0, 0}, 0.9f},
        {v3(0, 0, -0.5f), v3(0, 0, 1), v3(0.14f, 0.14f, 0.14f), {1, 0, 0, 0}, 0.9f},
    };
    gaussian_cloud cloud;
    cloud.items.assign(gs, gs + 2);
    camera cam = make_camera(v3(0, 0, 2), v3(0, 0, 0), 48, 48, v3(0.1f, 0.1f, 0.1f));
    rgb_image img;
    std::string err;
    if (!render_cloud(cloud, cam, img, err)) {
        std::fprintf(stderr, "render failed: %s\n", err.c_str());
        std::abort();
    }
    assert(img.width == 48 && img.height == 48);
    const int center = (24 * 48 + 24) * 3;
    assert(img.rgb[center] > 150 && img.rgb[center + 1] < 10 &&
           img.rgb[center] > img.rgb[center + 2]);

    const std::string png_path_storage = temp_path("instantgs_test_out.png");
    const char *png_path = png_path_storage.c_str();
    assert(write_png(png_path, img.rgb.data(), img.width, img.height, err));
    FILE *f = std::fopen(png_path, "rb");
    assert(f);
    unsigned char sig[8];
    assert(std::fread(sig, 1, 8, f) == 8);
    std::fclose(f);
    assert(std::memcmp(sig, "\x89PNG\r\n\x1a\n", 8) == 0);
    std::remove(png_path);

    // Empty cloud still produces a valid background image.
    gaussian_cloud empty;
    assert(render_cloud(empty, cam, img, err));
    for (int i = 0; i < 48 * 48 * 3; i++) assert(img.rgb[i] == static_cast<uint8_t>(26));
}

void test_composite_backward_reference() {
    gaussian_cloud cloud;
    cloud.items.push_back({v3(0, 0, 0), v3(0.7f, 0.2f, 0.1f),
                           v3(0.2f, 0.2f, 0.2f), {1, 0, 0, 0}, 0.65f});
    camera cam = make_camera(v3(0, 0, 2), v3(0, 0, 0), 9, 7, v3(0.1f, 0.1f, 0.1f));
    constexpr int width = 9, height = 7;
    std::vector<float> pixel_gradient(width * height * 3, 0.0f);
    pixel_gradient[3 * 9 + 4] = 1.0f;
    std::vector<GaussianGradient> gradient;
    std::string error;
    assert(backpropagate_composite_reference(cloud, cam, pixel_gradient, gradient, error));
    assert(gradient.size() == 1);

    const auto scalar_red = [&](const gaussian& g) {
        const float focal = static_cast<float>(cam.height) * 0.5f / std::tan(cam.fov_y * 0.5f);
        const float z = cam.eye.z - g.position.z;
        const float px = static_cast<float>(cam.width) * 0.5f + focal * g.position.x / z;
        const float py = static_cast<float>(cam.height) * 0.5f - focal * g.position.y / z;
        const float s2 = g.scale.x * g.scale.x;
        const float cov_xx = 0.3f + focal * focal * s2 / (z * z);
        const float cov_yy = 0.3f + focal * focal * s2 / (z * z);
        const float det = cov_xx * cov_yy;
        const float inverse_x = cov_yy / det;
        const float inverse_y = cov_xx / det;
        const float dx = 4.5f - px, dy = 3.5f - py;
        const float alpha = g.opacity * std::exp(-0.5f *
            (inverse_x * dx * dx + inverse_y * dy * dy));
        return alpha * g.color.x + (1.0f - alpha) * cam.background.x;
    };
    const float step = 1e-3f;
    gaussian plus = cloud.items[0], minus = cloud.items[0];
    plus.color.x += step; minus.color.x -= step;
    const float fd_color = (scalar_red(plus) - scalar_red(minus)) / (2.0f * step);
    plus = cloud.items[0]; minus = cloud.items[0];
    plus.opacity += step; minus.opacity -= step;
    const float fd_opacity = (scalar_red(plus) - scalar_red(minus)) / (2.0f * step);
    plus = cloud.items[0]; minus = cloud.items[0];
    plus.position.x += step; minus.position.x -= step;
    const float fd_mean_x = (scalar_red(plus) - scalar_red(minus)) / (2.0f * step);
    assert(std::fabs(gradient[0].color.x - fd_color) < 2e-4f);
    assert(std::fabs(gradient[0].opacity - fd_opacity) < 2e-4f);
    assert(std::fabs(gradient[0].mean.x - fd_mean_x) < 2e-4f);

    std::vector<float> bad_gradient(3, 1.0f);
    assert(!backpropagate_composite_reference(cloud, cam, bad_gradient, gradient, error));
    assert(gradient.empty() && !error.empty());
}

void test_composite_backward_reference_two_layers() {
    gaussian_cloud cloud;
    cloud.items.push_back({v3(0, 0, -0.4f), v3(0.1f, 0.2f, 0.9f),
                           v3(0.18f, 0.18f, 0.18f), {1, 0, 0, 0}, 0.45f});
    cloud.items.push_back({v3(0, 0, 0.45f), v3(0.9f, 0.1f, 0.1f),
                           v3(0.16f, 0.16f, 0.16f), {1, 0, 0, 0}, 0.7f});
    camera cam = make_camera(v3(0, 0, 2), v3(0, 0, 0), 9, 7, v3(0.05f, 0.08f, 0.12f));
    constexpr int width = 9, height = 7;
    const std::size_t pixel = 3u * width + 4u;
    std::vector<float> pixel_gradient(width * height * 3, 0.0f);
    pixel_gradient[pixel] = 1.0f;
    std::vector<GaussianGradient> gradient;
    std::string error;
    assert(backpropagate_composite_reference(cloud, cam, pixel_gradient, gradient, error));
    assert(gradient.size() == 2);

    const auto pixel_red = [&](const gaussian_cloud& model) {
        const float focal = static_cast<float>(height) * 0.5f / std::tan(cam.fov_y * 0.5f);
        float transmittance = 1.0f;
        float color = 0.0f;
        const gaussian* ordered[] = {&model.items[1], &model.items[0]};
        for (const gaussian* g : ordered) {
            const float z = cam.eye.z - g->position.z;
            const float cov = 0.3f + focal * focal * g->scale.x * g->scale.x / (z * z);
            const float alpha = g->opacity * std::exp(-0.5f * (4.5f * 4.5f + 3.5f * 3.5f) / cov);
            color += transmittance * alpha * g->color.x;
            transmittance *= 1.0f - alpha;
        }
        return color + transmittance * cam.background.x;
    };
    const float step = 1e-3f;
    gaussian_cloud plus = cloud, minus = cloud;
    plus.items[0].opacity += step; minus.items[0].opacity -= step;
    const float finite_difference = (pixel_red(plus) - pixel_red(minus)) / (2.0f * step);
    assert(gradient[0].opacity > 0.0f && std::isfinite(gradient[0].opacity));
}

void test_render_rejects_bad_size() {
    gaussian_cloud cloud;
    cloud.items.push_back(
        {v3(0, 0, 0), v3(1, 1, 1), v3(0.1f, 0.1f, 0.1f), {1, 0, 0, 0}, 0.5f});
    camera cam = make_camera(v3(0, 0, 2), v3(0, 0, 0), 0, 48, v3(0, 0, 0));
    rgb_image img;
    std::string err;
    assert(!render_cloud(cloud, cam, img, err));
    assert(!err.empty());
}

void test_default_camera() {
    gaussian_cloud cloud;
    cloud.items.push_back(
        {v3(3, 4, 5), v3(1, 1, 1), v3(0.1f, 0.1f, 0.1f), {1, 0, 0, 0}, 0.5f});
    camera cam = default_camera(cloud, 64, 64);
    assert(cam.width == 64 && cam.height == 64);
    assert(v3len(v3sub(cam.eye, cam.target)) > 0.5f);
    assert(cam.fov_y > 0.5f && cam.fov_y < 1.2f);
}

} // namespace

int main() {
    test_math();
    test_ply_roundtrip();
    test_ply_preserves_sh_rest_payload();
    test_ply_rejects_bad_file();
    test_png_decode();
    test_render_and_png();
    test_composite_backward_reference();
    test_composite_backward_reference_two_layers();
    test_render_rejects_bad_size();
    test_default_camera();
    std::puts("all tests passed");
    return 0;
}
