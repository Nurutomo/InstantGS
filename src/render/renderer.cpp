#include "renderer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

constexpr float kMinDepth = 1e-3f;
constexpr float kMaxSigma = 3.0f;
constexpr int kMaxSplatRadius = 512;
constexpr std::size_t kMaxPixels = 16u * 1024u * 1024u;

bool fail(std::string &error, const char *message) {
    error = message;
    return false;
}

void cloud_bounds(const gaussian_cloud &cloud, vec3 &lo, vec3 &hi) {
    lo = hi = v3(0, 0, 0);
    if (cloud.items.empty()) return;
    lo = hi = cloud.items[0].position;
    for (std::size_t i = 1; i < cloud.items.size(); ++i) {
        const vec3 p = cloud.items[i].position;
        lo.x = p.x < lo.x ? p.x : lo.x;
        lo.y = p.y < lo.y ? p.y : lo.y;
        lo.z = p.z < lo.z ? p.z : lo.z;
        hi.x = p.x > hi.x ? p.x : hi.x;
        hi.y = p.y > hi.y ? p.y : hi.y;
        hi.z = p.z > hi.z ? p.z : hi.z;
    }
}

struct DepthKey {
    float depth;
    std::size_t index;
};

} // namespace

void fit_camera(const gaussian_cloud &cloud, camera &cam) {
    vec3 lo, hi;
    cloud_bounds(cloud, lo, hi);
    cam.target = v3mul(v3add(lo, hi), 0.5f);
    const vec3 extent = v3mul(v3sub(hi, lo), 0.5f);
    const int width = cam.width > 0 ? cam.width : 1;
    const int height = cam.height > 0 ? cam.height : 1;
    const float aspect = static_cast<float>(width) / static_cast<float>(height);
    const float tan_y = std::tan(clamp_f(cam.fov_y, 0.01f, 3.1f) * 0.5f);
    const float tan_x = tan_y * aspect;
    float distance = std::fmax(extent.y / tan_y, extent.x / tan_x) * 1.15f + extent.z;
    if (!(distance > 1e-4f) || !std::isfinite(distance)) distance = 2.2f / tan_y;
    cam.eye = v3add(cam.target, v3(0, 0, distance));
    if (cam.eye.z == cam.target.z) cam.eye.z = std::nextafter(cam.target.z, INFINITY);
}

camera default_camera(const gaussian_cloud &cloud, int width, int height) {
    camera cam;
    cam.up = v3(0, 1, 0);
    cam.width = width;
    cam.height = height;
    cam.fov_y = 0.7853982f; // 45 degrees
    cam.background = v3(0.05f, 0.05f, 0.06f);
    fit_camera(cloud, cam);
    return cam;
}

bool render_cloud(const gaussian_cloud &cloud, const camera &cam, rgb_image &out,
                  std::string &error) {
    out.width = 0;
    out.height = 0;
    out.rgb.clear();
    if (cam.width <= 0 || cam.height <= 0 || cam.width > 8192 || cam.height > 8192 ||
        static_cast<std::size_t>(cam.width) * static_cast<std::size_t>(cam.height) > kMaxPixels)
        return fail(error, "image must be at most 8192 pixels per side and 16 megapixels");
    if (!(cam.fov_y > 0.0f) || !(cam.fov_y < 3.1415f))
        return fail(error, "vertical field of view must be between 0 and pi");
    const vec3 view_dir = v3sub(cam.target, cam.eye);
    if (!(v3len(view_dir) > 0.0f)) return fail(error, "camera has no viewing direction");

    const int w = cam.width;
    const int h = cam.height;
    const std::size_t pixels = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    if (pixels > std::numeric_limits<std::size_t>::max() / 3)
        return fail(error, "image is too large");

    unsigned char bg[3];
    for (int i = 0; i < 3; ++i) {
        const float channel = i == 0 ? cam.background.x
                                     : i == 1 ? cam.background.y : cam.background.z;
        if (!std::isfinite(channel)) return fail(error, "background color must be finite");
        bg[i] = static_cast<unsigned char>(clamp_f(channel, 0, 1) * 255.0f + 0.5f);
    }

    out.width = w;
    out.height = h;
    out.rgb.assign(pixels * 3, 0);
    for (std::size_t i = 0; i < pixels; ++i) std::copy(bg, bg + 3, out.rgb.begin() + i * 3);
    if (cloud.items.empty()) return true;

    const std::size_t count = cloud.items.size();
    std::vector<float> accum(pixels * 3, 0.0f);
    std::vector<float> trans(pixels, 1.0f);
    std::vector<DepthKey> keys(count);

    const vec3 f = v3normalize(view_dir);
    const vec3 r = v3normalize(v3cross(f, cam.up));
    const vec3 d = v3cross(f, r);
    if (!(v3dot(r, r) > 0.0f) || !(v3dot(d, d) > 0.0f))
        return fail(error, "camera up vector is parallel to the viewing direction");
    const float tan_y = std::tan(cam.fov_y * 0.5f);
    const float focal_y = static_cast<float>(h) * 0.5f / tan_y;
    const float focal_x = focal_y; // square pixels
    const float hw = static_cast<float>(w) * 0.5f;
    const float hh = static_cast<float>(h) * 0.5f;

    for (std::size_t i = 0; i < count; ++i) {
        keys[i] = {v3dot(v3sub(cloud.items[i].position, cam.eye), f), i};
    }
    std::sort(keys.begin(), keys.end(), [](const DepthKey &a, const DepthKey &b) {
        if (a.depth != b.depth) return a.depth < b.depth;
        return a.index < b.index;
    });

    for (const DepthKey &key : keys) {
        const gaussian &g = cloud.items[key.index];
        const vec3 color = gaussian_sh_color(cloud, key.index, cam.eye, 3);
        const float opacity = clamp_f(g.opacity, 0.0f, 1.0f);
        if (!(opacity > 1.0f / 255.0f)) continue;
        const vec3 rel = v3sub(g.position, cam.eye);
        const float x = v3dot(rel, r);
        const float y = v3dot(rel, d);
        const float z = key.depth;
        if (!(z > kMinDepth)) continue;
        const float inv_z = 1.0f / z;
        const float px = hw + focal_x * x * inv_z;
        const float py = hh + focal_y * y * inv_z;
        if (!std::isfinite(px) || !std::isfinite(py)) continue;

        // 2x3 Jacobian rows T0, T1 of the perspective projection in view space.
        const vec3 t0 = v3sub(v3mul(r, focal_x * inv_z), v3mul(f, focal_x * x * inv_z * inv_z));
        const vec3 t1 = v3sub(v3mul(d, focal_y * inv_z), v3mul(f, focal_y * y * inv_z * inv_z));
        const mat3 rot = quat_to_mat3(g.rotation);
        float axes[2][3];
        for (int j = 0; j < 3; ++j) {
            axes[0][j] = t0.x * rot.m[j] + t0.y * rot.m[3 + j] + t0.z * rot.m[6 + j];
            axes[1][j] = t1.x * rot.m[j] + t1.y * rot.m[3 + j] + t1.z * rot.m[6 + j];
        }
        const float s2[3] = {g.scale.x * g.scale.x, g.scale.y * g.scale.y,
                             g.scale.z * g.scale.z};
        if (!std::isfinite(s2[0]) || !std::isfinite(s2[1]) || !std::isfinite(s2[2])) continue;
        double c00 = 0.3, c01 = 0.0, c11 = 0.3; // low-pass keeps tiny splats visible
        for (int j = 0; j < 3; ++j) {
            c00 += static_cast<double>(axes[0][j]) * axes[0][j] * s2[j];
            c01 += static_cast<double>(axes[0][j]) * axes[1][j] * s2[j];
            c11 += static_cast<double>(axes[1][j]) * axes[1][j] * s2[j];
        }
        const double det = c00 * c11 - c01 * c01;
        if (!(det > 1e-8) || !std::isfinite(det) || !(c00 > 0.0)) continue;
        const float inv_det = static_cast<float>(1.0 / det);
        const float a = static_cast<float>(c11) * inv_det;
        const float b = static_cast<float>(-c01) * inv_det;
        const float c = static_cast<float>(c00) * inv_det;
        const double disc =
            std::sqrt(std::fmax((c00 - c11) * (c00 - c11) + 4.0 * c01 * c01, 0.0));
        const double radius_f = kMaxSigma * std::sqrt(0.5 * (c00 + c11 + disc));
        if (!(radius_f > 0.0) || !std::isfinite(radius_f)) continue;
        const float radius = radius_f > kMaxSplatRadius ? static_cast<float>(kMaxSplatRadius)
                                                         : static_cast<float>(std::ceil(radius_f));
        if (!(radius > 0.0f)) continue;
        const float x0f = std::floor(px - radius);
        const float x1f = std::ceil(px + radius);
        const float y0f = std::floor(py - radius);
        const float y1f = std::ceil(py + radius);
        if (!std::isfinite(x0f) || !std::isfinite(x1f) || !std::isfinite(y0f) ||
            !std::isfinite(y1f))
            continue;
        if (x1f < 0.0f || y1f < 0.0f || x0f >= static_cast<float>(w) ||
            y0f >= static_cast<float>(h))
            continue;
        const int x0 = static_cast<int>(std::fmax(x0f, 0.0f));
        const int x1 = static_cast<int>(std::fmin(x1f, static_cast<float>(w - 1)));
        const int y0 = static_cast<int>(std::fmax(y0f, 0.0f));
        const int y1 = static_cast<int>(std::fmin(y1f, static_cast<float>(h - 1)));

        for (int iy = y0; iy <= y1; ++iy) {
            const float dy = static_cast<float>(iy) + 0.5f - py;
            for (int ix = x0; ix <= x1; ++ix) {
                const float dx = static_cast<float>(ix) + 0.5f - px;
                const float power = -0.5f * (a * dx * dx + 2.0f * b * dx * dy + c * dy * dy);
                if (power < -6.0f) continue;
                const std::size_t idx = static_cast<std::size_t>(iy) * w + ix;
                const float alpha = opacity * std::exp(power);
                if (alpha < 1.0f / 255.0f) continue;
                const float weight = alpha * trans[idx];
                accum[idx * 3 + 0] += weight * color.x;
                accum[idx * 3 + 1] += weight * color.y;
                accum[idx * 3 + 2] += weight * color.z;
                trans[idx] *= 1.0f - alpha;
            }
        }
    }

    for (std::size_t i = 0; i < pixels; ++i) {
        const float t = trans[i];
        for (int ch = 0; ch < 3; ++ch) {
            const float background = ch == 0 ? cam.background.x
                                             : ch == 1 ? cam.background.y : cam.background.z;
            const float value = accum[i * 3 + ch] + t * clamp_f(background, 0, 1);
            out.rgb[i * 3 + ch] =
                static_cast<unsigned char>(clamp_f(value, 0, 1) * 255.0f + 0.5f);
        }
    }
    return true;
}

bool backpropagate_composite_reference(const gaussian_cloud &cloud, const camera &cam,
                                       const std::vector<float> &pixel_gradient_chw,
                                       std::vector<GaussianGradient> &gradient,
                                       std::string &error) {
    gradient.clear();
    if (cam.width <= 0 || cam.height <= 0 ||
        static_cast<std::size_t>(cam.width) > std::numeric_limits<std::size_t>::max() /
                                              static_cast<std::size_t>(cam.height))
        return fail(error, "gradient camera dimensions are invalid");
    const std::size_t pixels = static_cast<std::size_t>(cam.width) * cam.height;
    if (pixels > std::numeric_limits<std::size_t>::max() / 3 ||
        pixel_gradient_chw.size() != pixels * 3)
        return fail(error, "pixel gradient must contain planar RGB matching the camera size");
    for (float value : pixel_gradient_chw)
        if (!std::isfinite(value)) return fail(error, "pixel gradient contains a non-finite value");
    if (!(cam.fov_y > 0.0f && cam.fov_y < 3.1415f))
        return fail(error, "gradient camera field of view is invalid");
    const vec3 forward = v3normalize(v3sub(cam.target, cam.eye));
    const vec3 right = v3normalize(v3cross(forward, cam.up));
    const vec3 down = v3cross(forward, right);
    if (!(v3dot(right, right) > 0.0f) || !(v3dot(down, down) > 0.0f))
        return fail(error, "gradient camera up vector is parallel to view direction");
    const float tan_y = std::tan(cam.fov_y * 0.5f);
    const float focal_y = static_cast<float>(cam.height) * 0.5f / tan_y;
    const float focal_x = focal_y;
    const float half_width = static_cast<float>(cam.width) * 0.5f;
    const float half_height = static_cast<float>(cam.height) * 0.5f;
    struct Projected {
        vec2 mean;
        float inverse_x, inverse_y, inverse_cross;
        float opacity;
        vec3 color;
        float depth;
        bool visible;
    };
    std::vector<Projected> projected(cloud.items.size());
    std::vector<std::size_t> order(cloud.items.size());
    for (std::size_t i = 0; i < cloud.items.size(); ++i) {
        order[i] = i;
        const gaussian &g = cloud.items[i];
        const vec3 rel = v3sub(g.position, cam.eye);
        const float x = v3dot(rel, right), y = v3dot(rel, down), z = v3dot(rel, forward);
        Projected p{};
        p.depth = z;
        p.visible = false;
        if (z > kMinDepth && std::isfinite(z) && g.opacity > 1.0f / 255.0f) {
            const float px = half_width + focal_x * x / z;
            const float py = half_height + focal_y * y / z;
            if (std::isfinite(px) && std::isfinite(py)) {
                const vec3 t0 = v3sub(v3mul(right, focal_x / z),
                                     v3mul(forward, focal_x * x / (z * z)));
                const vec3 t1 = v3sub(v3mul(down, focal_y / z),
                                     v3mul(forward, focal_y * y / (z * z)));
                const mat3 rotation = quat_to_mat3(g.rotation);
                float u0[3], u1[3];
                for (int axis = 0; axis < 3; ++axis) {
                    u0[axis] = t0.x * rotation.m[axis] + t0.y * rotation.m[3 + axis] +
                               t0.z * rotation.m[6 + axis];
                    u1[axis] = t1.x * rotation.m[axis] + t1.y * rotation.m[3 + axis] +
                               t1.z * rotation.m[6 + axis];
                }
                const float scales[3] = {g.scale.x, g.scale.y, g.scale.z};
                double c00 = 0.3, c01 = 0.0, c11 = 0.3;
                for (int axis = 0; axis < 3; ++axis) {
                    const double s2 = static_cast<double>(scales[axis]) * scales[axis];
                    c00 += u0[axis] * u0[axis] * s2;
                    c01 += u0[axis] * u1[axis] * s2;
                    c11 += u1[axis] * u1[axis] * s2;
                }
                const double det = c00 * c11 - c01 * c01;
                if (det > 1e-8 && std::isfinite(det)) {
                    p.mean = {px, py};
                    p.inverse_x = static_cast<float>(c11 / det);
                    p.inverse_cross = static_cast<float>(-c01 / det);
                    p.inverse_y = static_cast<float>(c00 / det);
                    p.opacity = clamp_f(g.opacity, 0.0f, 1.0f);
                    p.color = gaussian_sh_color(cloud, i, cam.eye, 3);
                    p.visible = true;
                }
            }
        }
        projected[i] = p;
    }
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return projected[a].depth < projected[b].depth;
    });
    gradient.resize(cloud.items.size());
    std::vector<float> trans(pixels, 1.0f);
    std::vector<std::vector<float>> before(cloud.items.size());
    std::vector<std::vector<float>> alpha_values(cloud.items.size());
    for (std::size_t index : order) {
        const Projected &p = projected[index];
        if (!p.visible) continue;
        before[index].resize(pixels, 0.0f);
        alpha_values[index].resize(pixels, 0.0f);
        const int x0 = std::max(0, static_cast<int>(std::floor(p.mean.x - kMaxSplatRadius)));
        const int x1 = std::min(cam.width - 1, static_cast<int>(std::ceil(p.mean.x + kMaxSplatRadius)));
        const int y0 = std::max(0, static_cast<int>(std::floor(p.mean.y - kMaxSplatRadius)));
        const int y1 = std::min(cam.height - 1, static_cast<int>(std::ceil(p.mean.y + kMaxSplatRadius)));
        for (int y = y0; y <= y1; ++y) for (int x = x0; x <= x1; ++x) {
            const float dx = x + 0.5f - p.mean.x, dy = y + 0.5f - p.mean.y;
            const float power = -0.5f * (p.inverse_x * dx * dx + 2.0f * p.inverse_cross * dx * dy + p.inverse_y * dy * dy);
            if (power < -6.0f) continue;
            const std::size_t pixel = static_cast<std::size_t>(y) * cam.width + x;
            const float alpha = p.opacity * std::exp(power);
            if (alpha < 1.0f / 255.0f) continue;
            before[index][pixel] = trans[pixel];
            alpha_values[index][pixel] = alpha;
            trans[pixel] *= 1.0f - alpha;
        }
    }
    const float bg[3] = {cam.background.x, cam.background.y, cam.background.z};
    std::vector<std::vector<std::array<float, 3>>> suffix_after(
        cloud.items.size(), std::vector<std::array<float, 3>>(pixels));
    for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
        float suffix[3] = {bg[0], bg[1], bg[2]};
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            const std::size_t index = *it;
            const Projected &p = projected[index];
            suffix_after[index][pixel] = {{suffix[0], suffix[1], suffix[2]}};
            if (p.visible && !alpha_values[index].empty()) {
                const float alpha = alpha_values[index][pixel];
                const float color[3] = {p.color.x, p.color.y, p.color.z};
                for (int channel = 0; channel < 3; ++channel)
                    suffix[channel] = alpha * color[channel] + (1.0f - alpha) * suffix[channel];
            }
        }
    }
    for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
        const int x = static_cast<int>(pixel % static_cast<std::size_t>(cam.width));
        const int y = static_cast<int>(pixel / static_cast<std::size_t>(cam.width));
        const float sample_x = x + 0.5f, sample_y = y + 0.5f;
        const float d_pixel[3] = {
            pixel_gradient_chw[pixel],
            pixel_gradient_chw[pixels + pixel],
            pixel_gradient_chw[2 * pixels + pixel]};
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            const std::size_t index = *it;
            const Projected &p = projected[index];
            if (!p.visible || alpha_values[index].empty()) continue;
            const float alpha = alpha_values[index][pixel];
            if (alpha > 0.0f) {
                GaussianGradient &g = gradient[index];
                const float trans_before = before[index][pixel];
                float d_alpha = 0.0f;
                float *dcolor[] = {&g.color.x, &g.color.y, &g.color.z};
                const float color[3] = {p.color.x, p.color.y, p.color.z};
                for (int channel = 0; channel < 3; ++channel) {
                    *dcolor[channel] += d_pixel[channel] * trans_before * alpha;
                    const float suffix_value = suffix_after[index][pixel][channel];
                    d_alpha += d_pixel[channel] * trans_before * (color[channel] - suffix_value);
                }
                g.opacity += d_alpha * (alpha / p.opacity);
                const float delta_x = sample_x - p.mean.x;
                const float delta_y = sample_y - p.mean.y;
                const float d_power = d_alpha * alpha;
                const float dmean_x = d_power * (p.inverse_x * delta_x + p.inverse_cross * delta_y);
                const float dmean_y = d_power * (p.inverse_cross * delta_x + p.inverse_y * delta_y);
                const gaussian &source = cloud.items[index];
                const float z = p.depth;
                const float view_x = v3dot(v3sub(source.position, cam.eye), right);
                const float view_y = v3dot(v3sub(source.position, cam.eye), down);
                const float d_view[3] = {
                    dmean_x * focal_x / z,
                    dmean_y * focal_y / z,
                    -dmean_x * focal_x * view_x / (z * z) -
                    dmean_y * focal_y * view_y / (z * z)};
                g.mean = v3add(g.mean, v3add(v3mul(right, d_view[0]),
                    v3add(v3mul(down, d_view[1]), v3mul(forward, d_view[2]))));
            }
        }
    }
    error.clear();
    return true;
}
