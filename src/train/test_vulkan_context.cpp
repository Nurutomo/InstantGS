#include "vulkan_forward.hpp"
#include "tile_walk_reference.hpp"
#include "loss.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>

namespace {

void check_render(instantgs::VulkanForwardPipeline &pipeline, bool expect_cpu_fallback) {
    assert(pipeline.using_cpu_fallback() == expect_cpu_fallback);
    assert(!pipeline.backend_status().empty());
    gaussian_cloud cloud;
    cloud.items.push_back({v3(0, 0, 0), v3(0.7f, 0.1f, 0.1f), v3(0.15f, 0.15f, 0.15f),
                           {1, 0, 0, 0}, 0.9f});
    camera cam = default_camera(cloud, 24, 24);
    rgb_image image;
    std::string error;
    assert(pipeline.run(cloud, cam, image, error));
    assert(image.width == 24 && image.height == 24);
    assert(image.rgb.size() == 24u * 24u * 3u);
    const std::size_t center = (12u * 24u + 12u) * 3u;
    assert(image.rgb[center] > image.rgb[center + 1]);
    assert(image.rgb[center] > image.rgb[center + 2]);
    if (expect_cpu_fallback) {
        assert(pipeline.backend_status().find("CPU reference selected") != std::string::npos);
        assert(error.empty());
    }
}

void check_tile_bins(instantgs::VulkanForwardPipeline &pipeline) {
    gaussian_cloud cloud;
    cloud.items.push_back({v3(-0.7f, 0.5f, 0), v3(0.9f, 0.05f, 0.05f), v3(0.08f, 0.08f, 0.08f),
                           {1, 0, 0, 0}, 0.95f});
    cloud.items.push_back({v3(0.7f, -0.5f, 0), v3(0.05f, 0.1f, 0.95f), v3(0.08f, 0.08f, 0.08f),
                           {1, 0, 0, 0}, 0.95f});
    camera cam = default_camera(cloud, 64, 48);
    cam.eye = v3(0, 0, 3);
    cam.target = v3(0, 0, 0);
    cam.fov_y = 0.7853982f;
    cam.background = v3(0, 0, 0);
    rgb_image image;
    std::string error;
    assert(pipeline.run(cloud, cam, image, error));
    const auto pixel = [&](int x, int y) {
        return image.rgb.data() + (static_cast<std::size_t>(y) * image.width + x) * 3;
    };
    const std::uint8_t *red = pixel(16, 16), *blue = pixel(48, 32);
    assert(red[0] > red[2]);
    assert(blue[2] > blue[0]);
    assert(pixel(48, 16)[0] == 0 && pixel(48, 16)[1] == 0 && pixel(48, 16)[2] == 0);
    assert(pipeline.binning_emit.pipeline != VK_NULL_HANDLE);
    const auto pool = pipeline.projection.command_pool;
    const auto storage = pipeline.projection.scratch[0].memory;
    const auto fence = pipeline.projection.fence;
    assert(pool && storage && fence);
    rgb_image repeated_frame;
    assert(pipeline.run(cloud, cam, repeated_frame, error));
    assert(repeated_frame.rgb == image.rgb);
    assert(pipeline.projection.command_pool == pool);
    assert(pipeline.projection.fence == fence);
    assert(vkGetFenceStatus(pipeline.projection.context->device(), fence) == VK_SUCCESS);
    assert(pipeline.projection.scratch[0].memory == storage);
    {
        std::vector<instantgs::ProjectedSplat> projected;
        assert(pipeline.project(cloud, cam, 0, projected, error));
        std::vector<instantgs::ForwardGaussian> splats;
        for (const auto &entry : projected) splats.push_back(entry.value);
        const auto reference = instantgs::reference_tile_candidates(splats, cam.width, cam.height, 1.0f);
        instantgs::VulkanForwardRetainedState gpu_state;
        std::vector<float> gpu_rgb;
        assert(pipeline.render_float_retained(cloud, cam, 0, gpu_rgb, gpu_state, error));
        std::vector<std::uint32_t> gpu_candidates;
        for (std::size_t tile = 0; tile < gpu_state.tile_index_offset; tile += 3) {
            const auto begin = gpu_state.tile_index_offset + gpu_state.tile_words[tile];
            const auto count = gpu_state.tile_words[tile + 1];
            for (std::uint32_t i = 0; i < count; ++i) gpu_candidates.push_back(gpu_state.tile_words[begin + i]);
        }
        assert(gpu_candidates == reference);
        for (const auto &[width, height, compact] : std::vector<std::tuple<int, int, float>>{
                 {31, 17, 1.0f}, {47, 25, 0.25f}, {64, 48, 0.7f}}) {
            camera edge_cam = cam;
            edge_cam.width = width;
            edge_cam.height = height;
            cloud.items[0].position = v3(-0.45f, 0.3f, 0.1f);
            cloud.items[0].scale = v3(0.5f, 0.12f, 0.25f);
            cloud.items[0].rotation = {0.9238795f, 0.0f, 0.3826834f, 0.0f};
            cloud.items[1].position = v3(0.65f, -0.25f, -0.15f);
            cloud.items[1].scale = v3(0.18f, 0.42f, 0.2f);
            edge_cam.background = v3(0.1f, 0.2f, 0.3f);
            pipeline.compact_box_mult = compact;
            assert(pipeline.project(cloud, edge_cam, 0, projected, error));
            splats.clear();
            for (const auto &entry : projected) splats.push_back(entry.value);
            const auto edge_reference = instantgs::reference_tile_candidates(splats, width, height, compact);
            assert(pipeline.render_float_retained(cloud, edge_cam, 0, gpu_rgb, gpu_state, error));
            gpu_candidates.clear();
            for (std::size_t tile = 0; tile < gpu_state.tile_index_offset; tile += 3) {
                const auto begin = gpu_state.tile_index_offset + gpu_state.tile_words[tile];
                for (std::uint32_t i = 0; i < gpu_state.tile_words[tile + 1]; ++i)
                    gpu_candidates.push_back(gpu_state.tile_words[begin + i]);
            }
            assert(gpu_candidates == edge_reference);
        }
        pipeline.compact_box_mult = 1.0f;
    }
    instantgs::VulkanForwardRetainedState state;
    std::vector<float> rgb;
    const auto repeated = cloud.items.front();
    for (unsigned size : {127u, 128u, 129u, 270u, 1024u, 1025u}) {
        cloud.items.assign(size, repeated);
        assert(pipeline.render_float_retained(cloud, cam, 0, rgb, state, error));
        bool populated = false;
        for (unsigned t = 0; t < state.tile_index_offset; t += 3) {
            const auto start = state.tile_index_offset + state.tile_words[t];
            const auto count = state.tile_words[t + 1];
            if (!count) continue;
            populated = true;
            assert(count == size);
            for (unsigned i = 0; i < count; ++i) assert(state.tile_words[start + i] == i);
        }
        assert(populated);
    }
    cloud.items.resize(1);
    cloud.items[0].scale = v3(0.35f, 0.35f, 0.35f);
    assert(pipeline.render_float_retained(cloud, cam, 0, rgb, state, error));
    const auto full = state.tile_words.size();
    pipeline.compact_box_mult = 0.25f;
    assert(pipeline.render_float_retained(cloud, cam, 0, rgb, state, error));
    assert(state.tile_words.size() < full && state.total_buckets > 0);
    std::vector<instantgs::GaussianParameterGradient> gradients;
    std::vector<float> pixel_gradient(3 * 64 * 48, 1.0f);
    assert(pipeline.backward_parameters_retained(cloud, cam, 0, state, pixel_gradient, gradients, error));
    pipeline.compact_box_mult = 1.0f;
}

float expected_pixel_channel(const std::vector<instantgs::ForwardGaussian> &projected,
                             int x, int y, int channel, float background) {
    float color = 0.0f, transmittance = 128.0f;
    const auto half = [](float value) { return instantgs::round_to_half(value); };
    for (auto it = projected.rbegin(); it != projected.rend(); ++it) {
        const auto &g = *it;
        if (!g.visible) continue;
        const float dx = float(x) + 0.5f - g.mean_x;
        const float dy = float(y) + 0.5f - g.mean_y;
        const float power = -0.5f * (g.conic_a * dx * dx + 2.0f * g.conic_b * dx * dy + g.conic_c * dy * dy);
        if (power < -5.545177444479562f) continue;
        float alpha = std::min(g.opacity * std::exp(power), 0.99609375f);
        if (alpha < 0.00390625f) continue;
        alpha = half(alpha);
        const float components[] = {g.color_r, g.color_g, g.color_b};
        const float weight = half(alpha * transmittance);
        color = half(half(components[channel]) * weight + color);
        transmittance = half(transmittance - weight);
    }
    return half((color + transmittance * background) / 128.0f);
}

void check_depth_order(instantgs::VulkanForwardPipeline &pipeline) {
    gaussian_cloud cloud;
    cloud.items.push_back({v3(0, 0, 0.5f), v3(0.9f, 0.05f, 0.05f), v3(0.2f, 0.2f, 0.2f),
                           {1, 0, 0, 0}, 0.9f});
    cloud.items.push_back({v3(0, 0, -0.5f), v3(0.05f, 0.05f, 0.9f), v3(0.2f, 0.2f, 0.2f),
                           {1, 0, 0, 0}, 0.9f});
    camera cam;
    cam.eye = v3(0, 0, 3);
    cam.target = v3(0, 0, 0);
    cam.up = v3(0, 1, 0);
    cam.width = 24;
    cam.height = 24;
    cam.fov_y = 0.7853982f;
    cam.background = v3(0, 0, 0);
    rgb_image image;
    std::string error;
    assert(pipeline.run(cloud, cam, image, error));
    const std::size_t center = (12u * 24u + 12u) * 3u;
    assert(image.rgb[center] > image.rgb[center + 2]);
}

float composite_objective(const std::vector<instantgs::ForwardGaussian> &splats,
                          std::uint32_t width, std::uint32_t height, vec3 background,
                          const std::vector<float> &pixel_gradient) {
    float objective = 0.0f;
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    for (std::size_t p = 0; p < pixels; ++p) {
        const float x = static_cast<float>(p % width) + 0.5f;
        const float y = static_cast<float>(p / width) + 0.5f;
        float transmittance = 1.0f;
        float color[3] = {0.0f, 0.0f, 0.0f};
        for (std::size_t i = splats.size(); i > 0; --i) {
            const auto &g = splats[i - 1];
            if (!g.visible) continue;
            const float dx = x - g.mean_x, dy = y - g.mean_y;
            if (std::fabs(dx) > g.radius || std::fabs(dy) > g.radius) continue;
            const float power = -0.5f * (g.conic_a * dx * dx + 2.0f * g.conic_b * dx * dy +
                                         g.conic_c * dy * dy);
            if (power < -6.0f) continue;
            const float alpha = g.opacity * std::exp(power);
            if (alpha < 1.0f / 255.0f) continue;
            const float weight = alpha * transmittance;
            color[0] += weight * g.color_r;
            color[1] += weight * g.color_g;
            color[2] += weight * g.color_b;
            transmittance *= 1.0f - alpha;
            if (transmittance < 0.001f) break;
        }
        color[0] += transmittance * background.x;
        color[1] += transmittance * background.y;
        color[2] += transmittance * background.z;
        for (std::size_t channel = 0; channel < 3; ++channel)
            objective += color[channel] * pixel_gradient[channel * pixels + p];
    }
    return objective;
}

void test_composite_backward_finite_difference(instantgs::VulkanContext &context) {
    instantgs::VulkanCompositeBackward backward;
    std::string error;
    assert(backward.initialize(context, error));
    std::vector<instantgs::ForwardGaussian> splats(2);
    auto set_splat = [](instantgs::ForwardGaussian &g, float mean_x, float mean_y,
                        float conic_a, float conic_b, float conic_c, float radius,
                        float opacity, float color_r, float color_g, float color_b) {
        g.mean_x = mean_x; g.mean_y = mean_y;
        g.conic_a = conic_a; g.conic_b = conic_b; g.conic_c = conic_c;
        g.radius = radius; g.opacity = opacity;
        g.color_r = color_r; g.color_g = color_g; g.color_b = color_b;
        g.visible = 1;
    };
    set_splat(splats[0], 0.35f, 0.62f, 0.7f, 0.1f, 0.9f, 4.0f, 0.3f, 0.55f, 0.2f, 0.7f);
    set_splat(splats[1], 1.05f, 0.85f, 0.8f, -0.12f, 0.6f, 4.0f, 0.45f, 0.8f, 0.25f, 0.1f);
    const vec3 background = v3(0.05f, 0.1f, 0.15f);
    const std::vector<float> image_gradient{0.7f, -0.3f, 0.5f, 0.2f,
                                            0.1f, 0.6f, -0.4f, 0.3f,
                                            -0.2f, 0.1f, 0.8f, -0.5f};
    std::vector<instantgs::ProjectedGradient> actual;
    assert(backward.run(splats, 2, 2, background, image_gradient, actual, error));
    for (std::size_t i = 0; i < splats.size(); ++i) {
        float *expected[] = {&actual[i].color_r, &actual[i].color_g, &actual[i].color_b,
                             &actual[i].opacity, &actual[i].mean_x, &actual[i].mean_y,
                             &actual[i].conic_a, &actual[i].conic_b, &actual[i].conic_c};
        float instantgs::ForwardGaussian::*parameters[] = {
            &instantgs::ForwardGaussian::color_r, &instantgs::ForwardGaussian::color_g,
            &instantgs::ForwardGaussian::color_b, &instantgs::ForwardGaussian::opacity,
            &instantgs::ForwardGaussian::mean_x, &instantgs::ForwardGaussian::mean_y,
            &instantgs::ForwardGaussian::conic_a, &instantgs::ForwardGaussian::conic_b,
            &instantgs::ForwardGaussian::conic_c};
        for (std::size_t parameter = 0; parameter < 9; ++parameter) {
            constexpr float step = 0.001f;
            auto plus = splats, minus = splats;
            plus[i].*(parameters[parameter]) += step;
            minus[i].*(parameters[parameter]) -= step;
            const float numeric = (composite_objective(plus, 2, 2, background, image_gradient) -
                                   composite_objective(minus, 2, 2, background, image_gradient)) /
                                  (2.0f * step);
            assert(std::fabs(*expected[parameter] - numeric) < 0.004f);
        }
    }

    for (float center : {15.5f, 16.75f}) {
        instantgs::ForwardGaussian narrow{};
        set_splat(narrow, center, 4.5f, 4, 0, 4, 1.5f, 0.005f, 1, 0, 0);
        std::vector<float> grad(32 * 8 * 3, 0);
        grad[4 * 32 + int(center)] = 1;
        assert(backward.run({narrow}, 32, 8, background, grad, actual, error));
        assert(actual[0].color_r > 0.004f);
    }
    // Force the forward pass to stop after a behind-layer crosses its transmittance cutoff.
    std::vector<instantgs::ForwardGaussian> opaque_splats(3);
    set_splat(opaque_splats[0], 0.5f, 0.5f, 1.0f, 0.0f, 1.0f, 3.0f, 0.9f, 0.1f, 0.8f, 0.2f);
    set_splat(opaque_splats[1], 0.5f, 0.5f, 1.0f, 0.0f, 1.0f, 3.0f, 0.8f, 0.7f, 0.2f, 0.4f);
    set_splat(opaque_splats[2], 0.5f, 0.5f, 1.0f, 0.0f, 1.0f, 3.0f, 0.99f, 0.9f, 0.1f, 0.1f);
    const std::vector<float> one_pixel_gradient{0.8f, -0.35f, 0.25f};
    assert(backward.run(opaque_splats, 1, 1, background, one_pixel_gradient, actual, error));
    for (std::size_t i = 0; i < opaque_splats.size(); ++i) {
        float *expected[] = {&actual[i].color_r, &actual[i].color_g, &actual[i].color_b,
                             &actual[i].opacity, &actual[i].mean_x, &actual[i].mean_y,
                             &actual[i].conic_a, &actual[i].conic_b, &actual[i].conic_c};
        float instantgs::ForwardGaussian::*parameters[] = {
            &instantgs::ForwardGaussian::color_r, &instantgs::ForwardGaussian::color_g,
            &instantgs::ForwardGaussian::color_b, &instantgs::ForwardGaussian::opacity,
            &instantgs::ForwardGaussian::mean_x, &instantgs::ForwardGaussian::mean_y,
            &instantgs::ForwardGaussian::conic_a, &instantgs::ForwardGaussian::conic_b,
            &instantgs::ForwardGaussian::conic_c};
        for (std::size_t parameter = 0; parameter < 9; ++parameter) {
            constexpr float step = 0.0001f;
            auto plus = opaque_splats, minus = opaque_splats;
            plus[i].*(parameters[parameter]) += step;
            minus[i].*(parameters[parameter]) -= step;
            const float numeric = (composite_objective(plus, 1, 1, background, one_pixel_gradient) -
                                   composite_objective(minus, 1, 1, background, one_pixel_gradient)) /
                                  (2.0f * step);
            assert(std::fabs(*expected[parameter] - numeric) < 0.012f);
        }
    }

    // Splats behind a transmittance cutoff receive no gradient from the forward path.
    std::vector<instantgs::ForwardGaussian> occluded_splats(3);
    set_splat(occluded_splats[2], 0.5f, 0.5f, 1.0f, 0.0f, 1.0f, 3.0f, 0.9999f, 0.7f, 0.2f, 0.1f);
    set_splat(occluded_splats[1], 0.5f, 0.5f, 1.0f, 0.0f, 1.0f, 3.0f, 0.5f, 0.1f, 0.8f, 0.2f);
    set_splat(occluded_splats[0], 0.5f, 0.5f, 1.0f, 0.0f, 1.0f, 3.0f, 0.5f, 0.2f, 0.2f, 0.9f);
    occluded_splats[1].opacity = 0.9999f;
    assert(backward.run(occluded_splats, 1, 1, background, one_pixel_gradient, actual, error));
    constexpr float cap = 255.0f / 256.0f;
    assert(std::fabs(actual[2].color_r - cap * 0.8f) < 1e-6f);
    assert(std::fabs(actual[1].color_r - (1.0f - cap) * cap * 0.8f) < 1e-7f);
    assert(actual[0].color_r == 0 && actual[0].opacity == 0);
    assert(actual[0].mean_x == 0 && actual[0].conic_a == 0);
}

gaussian_cloud make_training_model() {
    gaussian_cloud cloud;
    auto add = [&](vec3 position, vec3 log_scale, std::array<float, 4> rotation,
                   float opacity_logit, vec3 dc) {
        gaussian g{};
        g.position = position;
        g.scale = v3(std::exp(log_scale.x), std::exp(log_scale.y), std::exp(log_scale.z));
        g.opacity = 1.0f / (1.0f + std::exp(-opacity_logit));
        g.color = v3(0.5f + 0.2820947918f * dc.x, 0.5f + 0.2820947918f * dc.y,
                     0.5f + 0.2820947918f * dc.z);
        const float norm = std::sqrt(rotation[0] * rotation[0] + rotation[1] * rotation[1] +
                                     rotation[2] * rotation[2] + rotation[3] * rotation[3]);
        g.rotation = {rotation[0] / norm, rotation[1] / norm,
                      rotation[2] / norm, rotation[3] / norm};
        cloud.items.push_back(g);
        cloud.raw_dc.push_back({{dc.x, dc.y, dc.z}});
        cloud.raw_opacity.push_back(opacity_logit);
        cloud.raw_scale.push_back({{log_scale.x, log_scale.y, log_scale.z}});
        cloud.raw_rotation.push_back(rotation);
    };
    add(v3(0.05f, 0.03f, 0.0f), v3(-0.7f, -0.9f, -0.8f), {{1.0f, 0.12f, 0.2f, -0.07f}},
        0.3f, v3(0.4f, -0.2f, 0.1f));
    add(v3(-0.09f, 0.02f, 0.25f), v3(-0.5f, -0.8f, -0.9f), {{0.9f, -0.15f, 0.1f, 0.2f}},
        -0.2f, v3(-0.3f, 0.25f, 0.35f));
    return cloud;
}

float projected_objective(instantgs::VulkanForwardPipeline &pipeline, const gaussian_cloud &cloud,
                          const camera &cam, const std::vector<float> &pixel_gradient,
                          int sh_degree = 0) {
    std::vector<instantgs::ProjectedSplat> projected;
    std::string error;
    assert(pipeline.project(cloud, cam, sh_degree, projected, error));
    std::vector<instantgs::ForwardGaussian> splats;
    splats.reserve(projected.size());
    for (const auto &item : projected) splats.push_back(item.value);
    return composite_objective(splats, static_cast<std::uint32_t>(cam.width),
                               static_cast<std::uint32_t>(cam.height),
                               v3(clamp_f(cam.background.x, 0.0f, 1.0f),
                                  clamp_f(cam.background.y, 0.0f, 1.0f),
                                  clamp_f(cam.background.z, 0.0f, 1.0f)),
                               pixel_gradient);
}

void test_backward_parameters_finite_difference(instantgs::VulkanForwardPipeline &pipeline) {
    gaussian_cloud cloud = make_training_model();
    camera cam;
    cam.eye = v3(0.05f, -0.02f, 3.0f);
    cam.target = v3(0.0f, 0.0f, 0.0f);
    cam.up = v3(0.0f, 1.0f, 0.0f);
    cam.width = 4;
    cam.height = 4;
    cam.fov_y = 0.7853982f;
    cam.background = v3(0.1f, 0.2f, 0.3f);
    std::vector<float> pixel_gradient(3 * 16);
    for (std::size_t i = 0; i < pixel_gradient.size(); ++i)
        pixel_gradient[i] = 0.7f * std::sin(0.9f * static_cast<float>(i) + 0.3f);

    std::vector<instantgs::GaussianParameterGradient> gradient;
    std::string error;
    assert(pipeline.backward_parameters(cloud, cam, pixel_gradient, gradient, error));
    assert(gradient.size() == cloud.items.size());
    // Analytic check only on a positive result; every parameter is FD-checked below.
    bool any_nonzero = false;
    for (const auto &g : gradient)
        any_nonzero = any_nonzero || std::fabs(g.position.x) > 1e-7f ||
                      std::fabs(g.log_scale.z) > 1e-7f || std::fabs(g.rotation[1]) > 1e-7f;
    assert(any_nonzero);

    for (std::size_t i = 0; i < cloud.items.size(); ++i) {
        auto check = [&](const char *name, auto get, auto set, auto get_gradient,
                         float step, float tolerance) {
            gaussian_cloud plus = cloud, minus = cloud;
            const float original = get(cloud, i);
            set(plus, i, original + step);
            set(minus, i, original - step);
            const float numeric = (projected_objective(pipeline, plus, cam, pixel_gradient) -
                                   projected_objective(pipeline, minus, cam, pixel_gradient)) /
                                  (2.0f * step);
            if (std::fabs(get_gradient(gradient[i]) - numeric) >= tolerance) {
                std::fprintf(stderr, "%s gaussian %zu analytic %.9g numeric %.9g\n",
                             name, i, get_gradient(gradient[i]), numeric);
                assert(false);
            }
        };
        check("position.x",
              [](const gaussian_cloud &c, std::size_t k) { return c.items[k].position.x; },
              [](gaussian_cloud &c, std::size_t k, float v) { c.items[k].position.x = v; },
              [](const instantgs::GaussianParameterGradient &g) { return g.position.x; },
              0.0002f, 0.002f);
        check("position.y",
              [](const gaussian_cloud &c, std::size_t k) { return c.items[k].position.y; },
              [](gaussian_cloud &c, std::size_t k, float v) { c.items[k].position.y = v; },
              [](const instantgs::GaussianParameterGradient &g) { return g.position.y; },
              0.0002f, 0.002f);
        check("position.z",
              [](const gaussian_cloud &c, std::size_t k) { return c.items[k].position.z; },
              [](gaussian_cloud &c, std::size_t k, float v) { c.items[k].position.z = v; },
              [](const instantgs::GaussianParameterGradient &g) { return g.position.z; },
              0.0002f, 0.002f);
        check("dc.x",
              [](const gaussian_cloud &c, std::size_t k) { return c.raw_dc[k][0]; },
              [](gaussian_cloud &c, std::size_t k, float v) { c.raw_dc[k][0] = v; },
              [](const instantgs::GaussianParameterGradient &g) { return g.dc.x; },
              0.001f, 1e-4f);
        check("dc.y",
              [](const gaussian_cloud &c, std::size_t k) { return c.raw_dc[k][1]; },
              [](gaussian_cloud &c, std::size_t k, float v) { c.raw_dc[k][1] = v; },
              [](const instantgs::GaussianParameterGradient &g) { return g.dc.y; },
              0.001f, 1e-4f);
        check("dc.z",
              [](const gaussian_cloud &c, std::size_t k) { return c.raw_dc[k][2]; },
              [](gaussian_cloud &c, std::size_t k, float v) { c.raw_dc[k][2] = v; },
              [](const instantgs::GaussianParameterGradient &g) { return g.dc.z; },
              0.001f, 1e-4f);
        check("opacity_logit",
              [](const gaussian_cloud &c, std::size_t k) { return c.raw_opacity[k]; },
              [](gaussian_cloud &c, std::size_t k, float v) { c.raw_opacity[k] = v; },
              [](const instantgs::GaussianParameterGradient &g) { return g.opacity_logit; },
              0.001f, 1e-4f);
        check("log_scale.x",
              [](const gaussian_cloud &c, std::size_t k) { return c.raw_scale[k][0]; },
              [](gaussian_cloud &c, std::size_t k, float v) { c.raw_scale[k][0] = v; },
              [](const instantgs::GaussianParameterGradient &g) { return g.log_scale.x; },
              0.0005f, 0.002f);
        check("log_scale.y",
              [](const gaussian_cloud &c, std::size_t k) { return c.raw_scale[k][1]; },
              [](gaussian_cloud &c, std::size_t k, float v) { c.raw_scale[k][1] = v; },
              [](const instantgs::GaussianParameterGradient &g) { return g.log_scale.y; },
              0.0005f, 0.002f);
        check("log_scale.z",
              [](const gaussian_cloud &c, std::size_t k) { return c.raw_scale[k][2]; },
              [](gaussian_cloud &c, std::size_t k, float v) { c.raw_scale[k][2] = v; },
              [](const instantgs::GaussianParameterGradient &g) { return g.log_scale.z; },
              0.0005f, 0.0008f);
        check("rotation[0]",
              [](const gaussian_cloud &c, std::size_t k) { return c.raw_rotation[k][0]; },
              [](gaussian_cloud &c, std::size_t k, float v) { c.raw_rotation[k][0] = v; },
              [](const instantgs::GaussianParameterGradient &g) { return g.rotation[0]; },
              0.0005f, 0.002f);
        check("rotation[1]",
              [](const gaussian_cloud &c, std::size_t k) { return c.raw_rotation[k][1]; },
              [](gaussian_cloud &c, std::size_t k, float v) { c.raw_rotation[k][1] = v; },
              [](const instantgs::GaussianParameterGradient &g) { return g.rotation[1]; },
              0.0005f, 0.002f);
        check("rotation[2]",
              [](const gaussian_cloud &c, std::size_t k) { return c.raw_rotation[k][2]; },
              [](gaussian_cloud &c, std::size_t k, float v) { c.raw_rotation[k][2] = v; },
              [](const instantgs::GaussianParameterGradient &g) { return g.rotation[2]; },
              0.0005f, 0.002f);
        check("rotation[3]",
              [](const gaussian_cloud &c, std::size_t k) { return c.raw_rotation[k][3]; },
              [](gaussian_cloud &c, std::size_t k, float v) { c.raw_rotation[k][3] = v; },
              [](const instantgs::GaussianParameterGradient &g) { return g.rotation[3]; },
              0.0005f, 0.002f);
    }
}

gaussian_cloud make_sh_model() {
    gaussian_cloud cloud = make_training_model();
    cloud.sh_rest.resize(cloud.items.size());
    for (std::size_t i = 0; i < cloud.items.size(); ++i)
        for (int j = 0; j < 45; ++j)
            cloud.sh_rest[i][j] = static_cast<std::int8_t>(((j * 7 + static_cast<int>(i) * 5) % 9) - 4);
    cloud.sh_rest_exponent.resize(1);
    for (int j = 0; j < 45; ++j) cloud.sh_rest_exponent[0][j] = -5;
    return cloud;
}

void test_projection_preparation_order() {
    constexpr std::size_t count = 8192;
    gaussian_cloud cloud = make_sh_model();
    cloud.items.resize(count);
    cloud.raw_dc.resize(count);
    cloud.raw_opacity.resize(count);
    cloud.raw_scale.resize(count);
    cloud.raw_rotation.resize(count);
    cloud.sh_rest.resize(count);
    cloud.sh_rest_exponent.resize((count + 31) / 32);
    for (std::size_t i = 0; i < count; ++i) {
        const float group = static_cast<float>(i % 16);
        cloud.items[i] = {v3(0.1f * static_cast<float>(i % 7), -0.05f * static_cast<float>(i % 5),
                             1.0f + 50.0f * group),
                          v3(0.5f, 0.5f, 0.5f), v3(0.01f, 0.01f, 0.01f), {1, 0, 0, 0}, 0.5f};
        cloud.sh_rest[i].fill(static_cast<std::int8_t>(static_cast<int>(i % 9) - 4));
    }
    cloud.sh_rest_exponent.assign((count + 31) / 32, {});
    for (auto &exponent : cloud.sh_rest_exponent) exponent.fill(-5);
    camera cam{};
    cam.eye = v3(0.0f, 0.0f, 0.0f);
    cam.target = v3(0.0f, 0.0f, 1.0f);
    cam.up = v3(0.0f, 1.0f, 0.0f);
    cam.width = 32; cam.height = 16; cam.fov_y = 0.7853982f;
    const auto prepared = instantgs::prepare_projection(cloud, cam, 3, 1000.0f);
    assert(prepared.order.size() == count && prepared.inputs.size() == count);
    std::vector<std::size_t> expected(count);
    std::iota(expected.begin(), expected.end(), 0);
    std::sort(expected.begin(), expected.end(), [](std::size_t a, std::size_t b) {
        return a % 16 != b % 16 ? a % 16 > b % 16 : a > b;
    });
    for (std::size_t i = 0; i < count; ++i) {
        assert(prepared.order[i] == expected[i]);
        assert(prepared.inputs[i].position_opacity[0] ==
               0.1f * static_cast<float>(expected[i] % 7));
        assert(prepared.inputs[i].position_opacity[1] ==
               -0.05f * static_cast<float>(expected[i] % 5));
        assert(prepared.inputs[i].position_opacity[2] ==
               1.0f + 50.0f * static_cast<float>(expected[i] % 16));
    }
}

void test_chain_gradient_skips_inactive_splats() {
    gaussian_cloud cloud = make_sh_model();
    camera cam;
    cam.eye = v3(0.25f, -0.15f, 3.0f);
    cam.target = v3(0.0f, 0.0f, 0.0f);
    cam.up = v3(0.0f, 1.0f, 0.0f);
    cam.width = 4; cam.height = 4; cam.fov_y = 0.7853982f;
    std::vector<instantgs::ProjectedSplat> projected(cloud.items.size());
    std::vector<instantgs::ProjectedGradient> partials(cloud.items.size());
    for (std::size_t i = 0; i < projected.size(); ++i) {
        projected[i].source_index = i;
        projected[i].value.visible = 1;
        projected[i].value.opacity = 0.5f;
        projected[i].value.color_r = 0.5f;
        if (i == 0) partials[i].abs_x = 2.0f;
        if (i == 1) partials[i].color_r = 0.25f;
    }
    std::vector<instantgs::GaussianParameterGradient> gradients;
    std::string error;
    assert(instantgs::VulkanForwardPipeline::chain_gradients(cloud, cam, 3, projected, partials, gradients, error));
    assert(gradients.size() == cloud.items.size());
    assert(gradients[0].render_mask == instantgs::GaussianParameterGradient::RenderMask::Inactive);
    assert(gradients[0].position.x == 0.0f && gradients[0].sh_rest[0] == 0.0f);
    assert(gradients[1].render_mask == instantgs::GaussianParameterGradient::RenderMask::Active);
    assert(gradients[1].sh_rest[0] != 0.0f);
    assert(gradients[0].projected_mean_abs_magnitude > 0.0f);
    auto repeated = gradients;
    assert(instantgs::VulkanForwardPipeline::chain_gradients(cloud, cam, 3, projected, partials, gradients, error));
    for (std::size_t i = 0; i < gradients.size(); ++i) {
        assert(gradients[i].render_mask == repeated[i].render_mask);
        assert(gradients[i].position.x == repeated[i].position.x);
        assert(gradients[i].sh_rest == repeated[i].sh_rest);
    }
}

void test_sh_backward_finite_difference(instantgs::VulkanForwardPipeline &pipeline) {
    gaussian_cloud cloud = make_sh_model();
    camera cam;
    cam.eye = v3(0.25f, -0.15f, 3.0f);
    cam.target = v3(0.0f, 0.0f, 0.0f);
    cam.up = v3(0.0f, 1.0f, 0.0f);
    cam.width = 4; cam.height = 4; cam.fov_y = 0.7853982f;
    cam.background = v3(0.1f, 0.2f, 0.3f);
    std::vector<float> pixel_gradient(3 * 16);
    for (std::size_t i = 0; i < pixel_gradient.size(); ++i)
        pixel_gradient[i] = 0.5f * std::cos(0.7f * static_cast<float>(i) - 0.2f);
    for (std::size_t i = 0; i < cloud.items.size(); ++i) {
        const vec3 color = gaussian_sh_color(cloud, i, cam.eye, 3);
        assert(color.x > 0.01f && color.y > 0.01f && color.z > 0.01f);
        assert(color.x < 0.99f && color.y < 0.99f && color.z < 0.99f);
    }
    std::vector<instantgs::GaussianParameterGradient> gradient;
    std::string error;
    assert(pipeline.backward_parameters(cloud, cam, pixel_gradient, 3, gradient, error));
    assert(gradient.size() == cloud.items.size());
    for (std::size_t i = 0; i < cloud.items.size(); ++i) {
        for (int j = 0; j < 3; ++j) {
            gaussian_cloud plus = cloud, minus = cloud;
            const float delta = 0.0002f;
            if (j == 0) { plus.items[i].position.x += delta; minus.items[i].position.x -= delta; }
            if (j == 1) { plus.items[i].position.y += delta; minus.items[i].position.y -= delta; }
            if (j == 2) { plus.items[i].position.z += delta; minus.items[i].position.z -= delta; }
            const float numeric = (projected_objective(pipeline, plus, cam, pixel_gradient, 3) -
                                   projected_objective(pipeline, minus, cam, pixel_gradient, 3)) /
                                  (2.0f * delta);
            const float expected = j == 0 ? gradient[i].position.x :
                                   j == 1 ? gradient[i].position.y : gradient[i].position.z;
            assert(std::fabs(expected - numeric) < 0.004f);
        }
    }

    for (std::size_t i = 0; i < cloud.items.size(); ++i) {
        for (int j = 0; j < 45; ++j) {
            gaussian_cloud plus = cloud, minus = cloud;
            plus.sh_rest[i][j] = static_cast<std::int8_t>(plus.sh_rest[i][j] + 1);
            minus.sh_rest[i][j] = static_cast<std::int8_t>(minus.sh_rest[i][j] - 1);
            const float numeric = (projected_objective(pipeline, plus, cam, pixel_gradient, 3) -
                                   projected_objective(pipeline, minus, cam, pixel_gradient, 3)) / 2.0f;
            const float scale = std::ldexp(1.0f, static_cast<int>(cloud.sh_rest_exponent[0][j]));
            const float expected = gradient[i].sh_rest[j] * scale;
            assert(std::fabs(expected - numeric) < 0.002f);
        }
        for (int axis = 0; axis < 3; ++axis) {
            gaussian_cloud plus = cloud, minus = cloud;
            gaussian &gp = plus.items[i];
            gaussian &gm = minus.items[i];
            if (axis == 0) { gp.position.x += 0.0002f; gm.position.x -= 0.0002f; }
            if (axis == 1) { gp.position.y += 0.0002f; gm.position.y -= 0.0002f; }
            if (axis == 2) { gp.position.z += 0.0002f; gm.position.z -= 0.0002f; }
            const float numeric = (projected_objective(pipeline, plus, cam, pixel_gradient, 3) -
                                   projected_objective(pipeline, minus, cam, pixel_gradient, 3)) /
                                  (2.0f * 0.0002f);
            const float expected = axis == 0 ? gradient[i].position.x :
                                   axis == 1 ? gradient[i].position.y : gradient[i].position.z;
            assert(std::fabs(expected - numeric) < 0.004f);
        }
    }
    assert(!pipeline.backward_parameters(cloud, cam, pixel_gradient, 4, gradient, error));
    assert(gradient.empty() && !error.empty());
}

void test_composite_backward_tiles(instantgs::VulkanContext &context) {
    instantgs::VulkanCompositeBackward backward;
    std::string error;
    assert(backward.initialize(context, error));
    std::vector<instantgs::ForwardGaussian> splats(2);
    for (auto &g : splats) {
        g.conic_a = g.conic_c = 1.0f;
        g.radius = 2.0f;
        g.opacity = 0.4f;
        g.visible = 1;
    }
    splats[0].mean_x = 8.5f; splats[0].mean_y = 4.5f;
    splats[0].color_r = 0.8f;
    splats[1].mean_x = 24.5f; splats[1].mean_y = 4.5f;
    splats[1].color_b = 0.9f;
    std::vector<float> pixel_gradient(32u * 8u * 3u, 0.0f);
    constexpr std::size_t pixel_count = 32u * 8u;
    pixel_gradient[4u * 32u + 8u] = 1.0f;
    pixel_gradient[2u * pixel_count + 4u * 32u + 24u] = 1.0f;
    std::vector<instantgs::ProjectedGradient> gradient;
    assert(backward.run(splats, 32, 8, v3(0, 0, 0), pixel_gradient, gradient, error, 2, 1));
    assert(gradient.size() == 2);
    const float expected_alpha_gradient = 0.4f;
    assert(std::fabs(gradient[0].color_r - expected_alpha_gradient) < 0.001f);
    assert(std::fabs(gradient[0].color_b) < 1e-7f);
    assert(std::fabs(gradient[1].color_b - expected_alpha_gradient) < 0.001f);
    assert(std::fabs(gradient[1].color_r) < 1e-7f);
    for (std::size_t i = 0; i < splats.size(); ++i) {
        constexpr float step = 0.0001f;
        auto plus = splats, minus = splats;
        plus[i].opacity += step;
        minus[i].opacity -= step;
        const float numeric = (composite_objective(plus, 32, 8, v3(0, 0, 0), pixel_gradient) -
                               composite_objective(minus, 32, 8, v3(0, 0, 0), pixel_gradient)) /
                              (2.0f * step);
        assert(std::fabs(gradient[i].opacity - numeric) < 0.001f);
    }
}

void test_composite_backward(instantgs::VulkanContext &context) {
    instantgs::VulkanCompositeBackward backward;
    std::string error;
    assert(backward.initialize(context, error));
    instantgs::ForwardGaussian front{}, back{};
    front.mean_x = back.mean_x = 0.5f;
    front.mean_y = back.mean_y = 0.5f;
    front.conic_a = front.conic_c = back.conic_a = back.conic_c = 1.0f;
    front.radius = back.radius = 3.0f;
    front.opacity = 0.7f; back.opacity = 0.4f;
    front.color_r = 0.9f; front.color_g = 0.2f; front.color_b = 0.1f;
    back.color_r = 0.2f; back.color_g = 0.4f; back.color_b = 0.8f;
    front.visible = back.visible = 1;
    std::vector<instantgs::ForwardGaussian> splats{back, front};
    std::vector<float> pixel_gradient{1.0f, 0.0f, 0.0f};
    std::vector<instantgs::ProjectedGradient> gradients;
    assert(backward.run(splats, 1, 1, v3(0.05f, 0.1f, 0.15f), pixel_gradient, gradients, error));
    assert(gradients.size() == 2);
    assert(std::fabs(gradients[1].color_r - 0.7f) < 0.002f);
    assert(std::fabs(gradients[0].color_r - 0.12f) < 0.002f);
    assert(std::fabs(gradients[0].opacity - 0.045f) < 0.002f);
    assert(std::fabs(gradients[1].opacity - 0.79f) < 0.002f);
    assert(std::fabs(gradients[0].mean_x) < 1e-6f);
    assert(!backward.run(splats, 1, 1, v3(0, 0, 0), {}, gradients, error));
    assert(gradients.empty() && !error.empty());
    const std::vector<float> valid_gradient{1.0f, 0.0f, 0.0f};
    assert(!backward.run(splats, 1, 1, v3(NAN, 0.0f, 0.0f), valid_gradient, gradients, error));
    assert(gradients.empty() && !error.empty());
    assert(!backward.run(splats, UINT32_MAX, 2, v3(0, 0, 0), {}, gradients, error));
    assert(gradients.empty() && !error.empty());
    test_composite_backward_finite_difference(context);
    test_composite_backward_tiles(context);
}

void test_no_device_falls_back_to_cpu() {
    instantgs::VulkanContext unavailable;
    instantgs::VulkanForwardPipeline pipeline;
    std::string status;
    assert(pipeline.initialize(unavailable, status));
    assert(pipeline.using_cpu_fallback());
    assert(status.find("CPU reference selected") != std::string::npos);
    check_render(pipeline, true);
    check_depth_order(pipeline);
}

void test_retained_reverse_buckets(instantgs::VulkanContext &context) {
    instantgs::VulkanCompositeBackward backward;
    std::string error;
    assert(backward.initialize(context, error));
    instantgs::VulkanForwardRetainedState s;
    s.width = s.height = s.tile_cols = s.tile_rows = 1;
    s.background = v3(0, 0, 0.5f);
    s.tile_index_offset = 3;
    s.tile_words = {0, 17, 0};
    std::vector<instantgs::ForwardGaussian> splats(17);
    for (unsigned i = 0; i < 17; ++i) {
        s.tile_words.push_back(16 - i);
        auto &g = splats[i];
        g.visible = 1;
        g.mean_x = g.mean_y = 0.5f;
        g.radius = g.conic_a = g.conic_c = 1;
        g.opacity = (i == 0 || i >= 15) ? 0.5f : 0.001f;
        g.color_b = i == 15 ? 0 : 1;
        s.projected.push_back({i, g});
    }
    // Blue at steps 0, 15, 16: 1, 0, 1. Bucket 1 enters at T=32, B=64.
    s.total_buckets = 2;
    s.bucket_states.resize(512);
    s.bucket_states[0] = 0x5800u;
    s.bucket_states[256] = 0x5000u;
    s.bucket_states[257] = 0x54000000u;
    s.tile_max_contributor = {17};
    s.contributors = {17u | (0x4c00u << 17), 0}; // exit T=16, padded row
    s.image_chw = {0, 0, 0.6875f};
    std::vector<instantgs::ProjectedGradient> grad;
    auto run = [&] {
        assert(backward.run_retained(splats, 1, 1, s.background, {0, 0, 1}, s, grad, error));
    };
    run();
    assert(backward.processed_buckets == 2);
    assert(grad[0].opacity == 0.625f && grad[15].opacity == -0.375f);
    assert(grad[16].color_b == 0.125f && grad[16].opacity == 0.125f);
    // Perturb each seed independently: forward suffix replay ignores both.
    s.image_chw[2] += 0.0625f;
    run();
    assert(grad[0].opacity == 0.5f && grad[15].opacity == -0.5f);
    assert(grad[16].opacity == 0.125f);
    s.contributors[0] = 17u | (0x4800u << 17); // exit T=8
    run();
    assert(grad[16].color_b == 0.0625f && grad[15].color_b == 0.25f);
    // A dead bucket's checkpoint must not seed its predecessor.
    s.bucket_states[256] = s.bucket_states[257] = 0x7e007e00u;
    s.tile_max_contributor[0] = 16;
    s.contributors[0] = 16u | (0x5000u << 17);
    run();
    assert(backward.processed_buckets == 1 && grad[16].color_b == 0);
    assert(backward.queued_buckets == 1);
    assert(grad[15].color_b == 0.25f && std::isfinite(grad[0].opacity));
    s.tile_max_contributor[0] = s.contributors[0] = 0;
    run();
    assert(backward.processed_buckets == 0 && backward.queued_buckets == 0);
    for (const auto &g : grad) assert(g.color_b == 0 && g.opacity == 0);
}

void test_retained_pixel_order(instantgs::VulkanContext &context) {
    instantgs::VulkanCompositeBackward backward;
    std::string error;
    assert(backward.initialize(context, error));
    instantgs::VulkanForwardRetainedState s;
    s.width = 17; s.height = 8;
    s.tile_cols = 2; s.tile_rows = 1;
    s.background = v3(0, 0, 0);
    s.tile_index_offset = 6;
    s.tile_words = {0, 1, 0, 1, 1, 1, 128, 128};
    s.total_buckets = 2;
    s.bucket_states.resize(512);
    s.tile_max_contributor = {1, 1};
    constexpr unsigned pixels = 17 * 8;
    s.contributors.assign(pixels, 1u | (0x5400u << 17)); // exit T=64
    s.image_chw.resize(3 * pixels);
    std::vector<instantgs::ForwardGaussian> splats(129);
    auto &g = splats.back();
    g.visible = 1;
    g.mean_x = g.mean_y = 0.5f;
    g.opacity = 0.5f;
    g.color_b = 1;
    s.projected.resize(splats.size());
    std::vector<float> d(3 * pixels, 1.0f);
    // Tiny terms between opposite large terms disappear only in row-major order.
    d[0] = 512; d[7 * 17 + 15] = -512;
    for (unsigned i = 1; i < 7 * 17 + 15; ++i) d[i] = 1.0f / 65536;
    std::vector<instantgs::ProjectedGradient> grad;
    for (int repeat = 0; repeat < 2; ++repeat) {
        assert(backward.run_retained(splats, 17, 8, s.background, d, s, grad, error));
        assert(backward.processed_buckets == 2);
        const auto &v = grad.back();
        assert(v.color_r == 0.5f + 3.5f / 65536);
        assert(v.color_g == 68 && v.color_b == 68 && v.opacity == 136);
        assert(v.conic_a == -2992 && v.conic_b == -1904 && v.conic_c == -595);
    }
    // Sparse contributors on both sides of 32-pixel boundaries, including lane 127.
    std::fill(s.contributors.begin(), s.contributors.end(), 0u);
    s.tile_max_contributor = {1, 0};
    for (unsigned lane : {0u, 31u, 32u, 95u, 96u, 127u}) {
        unsigned x = lane % 16, y = lane / 16;
        s.contributors[2 * ((y / 2) * 17 + x) + y % 2] = 1u | (0x5400u << 17);
    }
    assert(backward.run_retained(splats, 17, 8, s.background, d, s, grad, error));
    assert(grad.back().color_r == 0 && grad.back().color_g == 3);
}

int test_vulkan_or_visible_cpu_fallback() {
    instantgs::VulkanContext context;
    std::string error;
    instantgs::VulkanForwardPipeline pipeline;
    if (!context.initialize(error)) {
        assert(pipeline.initialize(context, error));
        std::cerr << error << '\n';
        check_render(pipeline, true);
        return 77;
    }
    assert(context.ready());
    assert(context.instance() != VK_NULL_HANDLE);
    assert(context.physical_device() != VK_NULL_HANDLE);
    assert(context.compute_queue() != VK_NULL_HANDLE);
    test_composite_backward(context);
    test_retained_reverse_buckets(context);
    test_retained_pixel_order(context);

    assert(pipeline.initialize(context, error));
    const bool fallback = pipeline.using_cpu_fallback();
    if (fallback) {
        std::cout << pipeline.backend_status() << '\n';
        gaussian_cloud cloud;
        camera cam = default_camera(cloud, 2, 2);
        std::vector<instantgs::ProjectedSplat> projected;
        assert(!pipeline.project(cloud, cam, projected, error));
        assert(projected.empty() && !error.empty());
        std::vector<instantgs::GaussianParameterGradient> parameter_gradient;
        assert(!pipeline.backward_parameters(cloud, cam, {1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0},
                                             parameter_gradient, error));
        assert(parameter_gradient.empty() && !error.empty());
    } else {
        assert(pipeline.backend_status() == "Vulkan compute enabled");
        gaussian_cloud model;
        model.items.push_back({v3(0, 0, 0.5f), v3(0.9f, 0.05f, 0.05f), v3(0.2f, 0.2f, 0.2f),
                               {1, 0, 0, 0}, 0.9f});
        model.items.push_back({v3(0, 0, -0.5f), v3(0.05f, 0.05f, 0.9f), v3(0.2f, 0.2f, 0.2f),
                               {1, 0, 0, 0}, 0.9f});
        camera cam;
        cam.eye = v3(0, 0, 3); cam.target = v3(0, 0, 0); cam.up = v3(0, 1, 0);
        cam.width = 24; cam.height = 24; cam.fov_y = 0.7853982f;
        cam.background = v3(0, 0, 0);
        std::vector<instantgs::ProjectedSplat> projected;
        assert(pipeline.project(model, cam, projected, error));
        assert(projected.size() == 2);
        assert(projected[0].source_index == 1 && projected[1].source_index == 0);
        assert(projected[0].value.visible == 1 && projected[1].value.visible == 1);
        assert(projected[0].value.depth > projected[1].value.depth);
        assert(std::fabs(projected[1].value.color_r - 0.9f) < 0.01f);
        const float focal = 12.0f / std::tan(cam.fov_y * 0.5f);
        const float unfiltered = std::pow(0.2f * focal / 2.5f, 2.0f);
        const float filtered = unfiltered + 0.1f;
        assert(std::fabs(projected[1].value.mean_x - 12.0f) < 1e-5f);
        assert(std::fabs(projected[1].value.mean_y - 12.0f) < 1e-5f);
        assert(std::fabs(projected[1].value.depth - 2.5f) < 1e-5f);
        assert(std::fabs(projected[1].value.conic_a - 1.0f / filtered) < 1e-4f);
        assert(std::fabs(projected[1].value.conic_c - 1.0f / filtered) < 1e-4f);
        assert(std::fabs(projected[1].value.opacity_factor - unfiltered / filtered) < 1e-4f);
        rgb_image image;
        assert(pipeline.run(model, cam, image, error));
        std::vector<instantgs::ForwardGaussian> projected_values;
        for (const auto &entry : projected) projected_values.push_back(entry.value);
        const std::size_t center = (12u * 24u + 12u) * 3u;
        const float expected_red = expected_pixel_channel(projected_values, 12, 12, 0, 0.0f);
        const float expected_blue = expected_pixel_channel(projected_values, 12, 12, 2, 0.0f);
        const auto expected_byte = [](float value) {
            return static_cast<int>(std::floor(std::clamp(value, 0.0f, 1.0f) * 255.0f + 0.5f));
        };
        assert(std::abs(int(image.rgb[center]) - expected_byte(expected_red)) <= 1);
        assert(std::abs(int(image.rgb[center + 2]) - expected_byte(expected_blue)) <= 1);
        cam.fov_x = 1.2f;
        model.items[0].position.x = 0.25f;
        assert(pipeline.project(model, cam, projected, error));
        const auto front = std::find_if(projected.begin(), projected.end(),
            [](const auto &splat) { return splat.source_index == 0; });
        assert(front != projected.end());
        assert(front->value.mean_x > 12.0f && front->value.mean_x < 16.0f);
        cam.fov_x = 0.0f;
        model.items[0].position.x = 0.0f;
        auto off_axis = model;
        off_axis.items[0].position.x = 6.0f;
        assert(pipeline.project(off_axis, cam, projected, error));
        assert(projected.size() == 2);
        const auto source_zero = [&] {
            return std::find_if(projected.begin(), projected.end(),
                [](const auto &splat) { return splat.source_index == 0; });
        };
        assert(source_zero() != projected.end() && !source_zero()->value.visible);
        off_axis.items[0].position.x = 0.5f;
        off_axis.items[0].scale = v3(0.12f, 0.12f, 0.12f);
        pipeline.compact_box_mult = 0.25f;
        assert(pipeline.project(off_axis, cam, projected, error));
        assert(source_zero() != projected.end() && source_zero()->value.visible);
        pipeline.compact_box_mult = 1.0f;
        test_backward_parameters_finite_difference(pipeline);
        test_sh_backward_finite_difference(pipeline);
        instantgs::VulkanForwardRetainedState retained;
        std::vector<float> retained_image;
        assert(pipeline.render_float_retained(model, cam, 0, retained_image, retained, error));
        assert(retained.projected.size() == model.items.size());
        assert(retained.bucket_states.size() > 0);
        assert(retained.image_chw.size() == retained_image.size());
        std::vector<float> image_gradient(3u * static_cast<std::size_t>(cam.width) * cam.height, 0.0f);
        image_gradient[image_gradient.size() / 3 + image_gradient.size() / 6] = 1.0f;
        assert(retained.tile_words.size() >= retained.tile_index_offset);
        assert(retained.bucket_states.size() ==
               static_cast<std::size_t>(retained.total_buckets) * 128u * 2u);
        const auto half_to_float = [](std::uint16_t half) {
            const std::uint32_t sign = static_cast<std::uint32_t>(half & 0x8000u) << 16;
            std::uint32_t exponent = (half >> 10) & 0x1fu;
            std::uint32_t mantissa = half & 0x3ffu;
            std::uint32_t bits = 0;
            if (exponent == 0) {
                if (mantissa == 0) bits = sign;
                else {
                    int shift = 0;
                    while ((mantissa & 0x400u) == 0) { mantissa <<= 1; ++shift; }
                    mantissa &= 0x3ffu;
                    bits = sign | (static_cast<std::uint32_t>(127 - 15 - shift) << 23) |
                           (mantissa << 13);
                }
            } else if (exponent == 31) {
                bits = sign | 0x7f800000u | (mantissa << 13);
            } else {
                bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
            }
            float value = 0.0f;
            std::memcpy(&value, &bits, sizeof(value));
            return value;
        };
        const std::size_t first_bucket = retained.tile_words[2];
        const std::uint32_t pair_count = retained.tile_words[1];
        assert(pair_count > 0);
        const std::uint32_t local_pixel = 4u * 16u + 12u;
        const std::uint32_t swizzled = (local_pixel & ~31u) |
                                       ((local_pixel << 1u) & 30u) |
                                       ((local_pixel >> 4u) & 1u);
        const std::size_t packed_base = (static_cast<std::size_t>(first_bucket) * 128u + swizzled) * 2u;
        const std::uint32_t packed_tr = retained.bucket_states[packed_base];
        const std::uint32_t packed_gb = retained.bucket_states[packed_base + 1];
        assert(std::fabs(half_to_float(static_cast<std::uint16_t>(packed_tr)) - 128.0f) < 1e-3f);
        const std::size_t pixel_count = static_cast<std::size_t>(cam.width) * cam.height;
        const std::size_t image_pixel = static_cast<std::size_t>(4) * cam.width + 12u;
        const float checkpoint_r = half_to_float(static_cast<std::uint16_t>(packed_tr >> 16)) / 128.0f;
        const float checkpoint_g = half_to_float(static_cast<std::uint16_t>(packed_gb)) / 128.0f;
        const float checkpoint_b = half_to_float(static_cast<std::uint16_t>(packed_gb >> 16)) / 128.0f;
        // Bucket entry precedes all blends, including the valid tail beyond 3 sigma.
        assert(checkpoint_r == 0 && checkpoint_g == 0 && checkpoint_b == 0);
        const auto &near = retained.projected[1].value;
        const float dy = 4.5f - near.mean_y;
        assert(std::fabs(dy) > near.radius);
        const float alpha = near.opacity * std::exp(-0.5f * (near.conic_a * 0.25f + near.conic_c * dy * dy));
        assert(alpha >= 1.0f / 256 && std::fabs(retained.image_chw[image_pixel] - alpha * near.color_r) < 1e-5f);
        assert(retained.image_chw[pixel_count + image_pixel] > 0);
        for (std::size_t i = 0; i < retained.projected.size(); ++i) {
            const std::size_t source = retained.projected[i].source_index;
            assert(source < model.items.size());
            assert(retained.projected[i].value.visible <= 1u);
            assert(std::isfinite(retained.projected[i].value.mean_x));
        }
        std::vector<instantgs::GaussianParameterGradient> retained_gradient;
        auto no_suffix_render = retained;
        no_suffix_render.image_chw.clear();
        assert(!pipeline.backward_parameters_retained(model, cam, 0, no_suffix_render, image_gradient,
                                                      retained_gradient, error));
        assert(pipeline.backward_parameters_retained(model, cam, 0, retained, image_gradient,
                                                     retained_gradient, error));
        assert(retained_gradient.size() == model.items.size());
        std::vector<instantgs::GaussianParameterGradient> recomputed_gradient;
        assert(pipeline.backward_parameters(model, cam, image_gradient, 0,
                                            recomputed_gradient, error));
        assert(recomputed_gradient.size() == retained_gradient.size());
        for (std::size_t i = 0; i < retained_gradient.size(); ++i) {
            assert(std::fabs(retained_gradient[i].position.x - recomputed_gradient[i].position.x) < 1e-5f);
            assert(std::fabs(retained_gradient[i].opacity_logit - recomputed_gradient[i].opacity_logit) < 1e-5f);
            assert(std::fabs(retained_gradient[i].dc.x - recomputed_gradient[i].dc.x) < 1e-5f);
        }
        // Equal-depth ties blend lower source IDs first. At the center, two
        // nearly opaque hits cross the cutoff but the four-member group finishes.
        gaussian_cloud stack;
        stack.items.assign(17, model.items.front());
        for (auto &g : stack.items) { g.opacity = 0.97f; g.scale = v3(5, 5, 5); }
        cam.width = 3; cam.height = 3;
        assert(pipeline.render_float_retained(stack, cam, 0, retained_image, retained, error));
        assert(retained.projected.back().source_index == 0);
        assert(retained.contributors.size() == 12);
        assert((retained.contributors[3] & 0x1ffffu) == 4);
        assert(retained.contributors[9] == 0);
        assert(retained.total_buckets == 2);
        std::vector<float> center_gradient(27, 0);
        center_gradient[4] = 1;
        assert(pipeline.backward_parameters_retained(stack, cam, 0, retained, center_gradient, retained_gradient, error));
        assert(retained_gradient[2].dc.x > 0 && retained_gradient[4].dc.x == 0);
        // Dead buckets must not be read even when their entry checkpoint is nonzero.
        assert(retained.tile_max_contributor.size() == 1 && retained.tile_max_contributor[0] == 4);
        retained.tile_max_contributor[0] = 3;
        assert(!pipeline.backward_parameters_retained(stack, cam, 0, retained, center_gradient, retained_gradient, error));
        retained.tile_max_contributor[0] = 4;
        retained.contributors.pop_back();
        assert(!pipeline.backward_parameters_retained(stack, cam, 0, retained, center_gradient, retained_gradient, error));
        for (auto &g : stack.items) g.opacity = 0.05f;
        assert(pipeline.render_float_retained(stack, cam, 0, retained_image, retained, error));
        assert((retained.contributors[3] & 0x1ffffu) == 17);
        assert(pipeline.backward_parameters_retained(stack, cam, 0, retained, center_gradient, retained_gradient, error));
        assert(retained_gradient[16].dc.x > 0);
        const auto expected = retained_gradient;
        instantgs::VulkanForwardRetainedState device_view;
        assert(pipeline.render_training_view(stack, cam, 0, device_view, error, 1.0f, nullptr));
        assert(pipeline.composite.scratch[1].usage & VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        assert(context.local_bytes >= pipeline.composite.scratch[1].size);
        assert(context.allocated_bytes >= context.local_bytes);
        assert(device_view.bucket_states.empty() && device_view.image_chw == retained.image_chw);
        assert(pipeline.backward_parameters_retained(stack, cam, 0, device_view, center_gradient, retained_gradient, error));
        for (std::size_t i = 0; i < expected.size(); ++i) {
            assert(expected[i].dc.x == retained_gradient[i].dc.x);
            assert(expected[i].opacity_logit == retained_gradient[i].opacity_logit);
        }
        // Training borrows projection storage instead of uploading another 14 floats per splat.
        assert(pipeline.composite_backward.pipeline.scratch[0].size < stack.items.size() * 14 * sizeof(float));
        assert(pipeline.project(stack, cam, projected, error));
        assert(!pipeline.backward_parameters_retained(stack, cam, 0, device_view, center_gradient, retained_gradient, error));
        assert(pipeline.render_training_view(stack, cam, 0, device_view, error, 1.0f, nullptr));
        assert(pipeline.render_float(stack, cam, 0, retained_image, error));
        assert(!pipeline.backward_parameters_retained(stack, cam, 0, device_view, center_gradient, retained_gradient, error));
        retained.tile_words.push_back(0);
        assert(!pipeline.backward_parameters_retained(stack, cam, 0, retained, center_gradient, retained_gradient, error));
        gaussian_cloud empty;
        assert(pipeline.project(empty, cam, projected, error));
        assert(projected.empty());
        // Distinct raw depths that quantize to the same CUDA packed depth key
        // tie-break by source ID, not by the nearer raw depth.
        {
            gaussian_cloud tied;
            tied.items.assign(2, stack.items.front());
            tied.items[0].position = v3(0, 0, 0);          // lower ID, slightly farther
            tied.items[1].position = v3(0, 0, 5e-7f);      // higher ID, slightly nearer
            tied.items[0].color = v3(1, 0, 0);
            tied.items[1].color = v3(0, 0, 1);
            tied.items[0].opacity = tied.items[1].opacity = 0.5f;
            tied.raw_dc = {{{0.5f / 0.2820947918f, -0.5f / 0.2820947918f, -0.5f / 0.2820947918f}},
                           {{-0.5f / 0.2820947918f, -0.5f / 0.2820947918f, 0.5f / 0.2820947918f}}};
            tied.raw_opacity = {0.0f, 0.0f};
            tied.raw_scale.assign(2, {{std::log(0.2f), std::log(0.2f), std::log(0.2f)}});
            tied.raw_rotation.assign(2, {{1, 0, 0, 0}});
            camera tie_cam = cam;
            tie_cam.width = 3; tie_cam.height = 3;
            assert(pipeline.render_float_retained(tied, tie_cam, 0, retained_image, retained, error, 1e6f));
            const std::size_t center = 4 * 3;
            assert(retained.projected.size() == 2);
            assert(retained.projected[0].source_index == 1);
            assert(retained.projected[1].source_index == 0);
            // Source 0 (red) blends first, so it keeps the larger front weight.
            assert(retained_image[center] > retained_image[center + 2]);
        }
    }
    check_render(pipeline, fallback);
    check_depth_order(pipeline);
    if (!fallback) check_tile_bins(pipeline);

    if (!fallback) {
        gaussian_cloud cloud;
        cloud.items.push_back({v3(0, 0, 0), v3(0.7f, 0.1f, 0.1f), v3(0.15f, 0.15f, 0.15f),
                               {1, 0, 0, 0}, 0.9f});
        camera cam = default_camera(cloud, 24, 24);
        cam.eye = v3(cam.eye.x - 0.5f, cam.eye.y, cam.eye.z);
        cam.target = v3(cam.target.x - 0.5f, cam.target.y, cam.target.z);
        rgb_image image;
        assert(pipeline.run(cloud, cam, image, error));
        assert(image.rgb[(12u * 24u + 15u) * 3u] > image.rgb[(12u * 24u + 8u) * 3u]);
        assert(pipeline.run(cloud, cam, image, error));
        std::cout << "Vulkan projection and compositing passed\n";
    }
    return fallback ? 1 : 0;
}

} // namespace

int main() {
    using instantgs::Backend;
    using instantgs::matches_backend;
    using instantgs::device_priority;
    assert(device_priority(Backend::Vulkan, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) >
           device_priority(Backend::Vulkan, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU));
    assert(device_priority(Backend::Default, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ==
           device_priority(Backend::Default, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU));
    assert(matches_backend(Backend::Default, VK_PHYSICAL_DEVICE_TYPE_CPU, "llvmpipe"));
    assert(matches_backend(Backend::Cpu, VK_PHYSICAL_DEVICE_TYPE_CPU, "software"));
    assert(!matches_backend(Backend::Cpu, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, "GPU"));
    assert(!matches_backend(Backend::Vulkan, VK_PHYSICAL_DEVICE_TYPE_CPU, "software"));
    assert(!matches_backend(Backend::Vulkan, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, "Mesa LLVMpipe"));
    assert(!matches_backend(Backend::Vulkan, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, "LavaPipe"));
    assert(!matches_backend(Backend::Vulkan, VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU, "virtual"));
    assert(matches_backend(Backend::Vulkan, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, "GPU"));
    assert(matches_backend(Backend::Vulkan, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, "GPU"));
    test_no_device_falls_back_to_cpu();
    test_projection_preparation_order();
    test_chain_gradient_skips_inactive_splats();
    return test_vulkan_or_visible_cpu_fallback();
}
