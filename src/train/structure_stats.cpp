#include "structure_stats.hpp"
#include "loss.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace instantgs {
namespace {

struct Image {
    int w, h;
    std::vector<vec3> data;
    Image() : w(0), h(0) {}
    Image(int w, int h) : w(w), h(h), data(std::size_t(w) * h) {}
    vec3 at(int x, int y) const { return data[y * w + x]; }
};

int reflect(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
    return i;
}

Image blur(const Image &src, double sigma, int radius = -1) {
    if (radius < 0)
        radius = std::max(0, std::min({int(8 * sigma + 1) / 2, src.w - 2, src.h - 2}));
    std::vector<float> weights(2 * radius + 1);
    double total = 0;
    for (int i = -radius; i <= radius; ++i) {
        const double v = std::exp(-i * i / (2 * sigma * sigma));
        weights[i + radius] = float(v);
        total += v;
    }
    for (auto &v : weights) v = float(v / total);
    Image tmp(src.w, src.h), out(src.w, src.h);
    for (int pass = 0; pass < 2; ++pass) {
        const auto &in = pass ? tmp : src;
        auto &dst = pass ? out : tmp;
        for (int y = 0; y < src.h; ++y) for (int x = 0; x < src.w; ++x) {
            vec3 sum{};
            for (int k = -radius; k <= radius; ++k) {
                const vec3 v = pass ? in.at(x, reflect(y + k, src.h)) : in.at(reflect(x + k, src.w), y);
                sum = v3add(sum, v3mul(v, weights[k + radius]));
            }
            dst.data[y * src.w + x] = sum;
        }
    }
    return out;
}

Image resize(const Image &src, int w, int h) {
    Image out(w, h);
    auto mix = [](vec3 a, vec3 b, float t) { return v3add(v3mul(a, 1 - t), v3mul(b, t)); };
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
        const float u = std::max(0.f, float(src.w) / w * (x + 0.5f) - 0.5f);
        const float v = std::max(0.f, float(src.h) / h * (y + 0.5f) - 0.5f);
        const int x0 = int(u), y0 = int(v), x1 = std::min(x0 + 1, src.w - 1), y1 = std::min(y0 + 1, src.h - 1);
        out.data[y*w+x] = mix(mix(src.at(x0,y0), src.at(x1,y0), u-x0),
                              mix(src.at(x0,y1), src.at(x1,y1), u-x0), v-y0);
    }
    return out;
}

Image downsample_blur(const Image &src, double sigma) {
    const int step = std::min({int(sigma), src.h / 4, src.w / 4});
    if (step <= 1) return {};
    const int h = src.h / step;
    return blur(resize(src, src.w / step, h), sigma * h / src.h);
}

Image sobel_tensor(const Image &smooth) {
    Image products(smooth.w, smooth.h);
    for (int y = 0; y < smooth.h; ++y) for (int x = 0; x < smooth.w; ++x) {
        vec3 gx{}, gy{};
        for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
            if (x+dx < 0 || x+dx >= smooth.w || y+dy < 0 || y+dy >= smooth.h) continue;
            const auto rgb = smooth.at(x+dx, y+dy);
            gx = v3add(gx, v3mul(rgb, dx * (dy ? 1.f : 2.f)));
            gy = v3add(gy, v3mul(rgb, dy * (dx ? 1.f : 2.f)));
        }
        products.data[y*smooth.w+x] = {v3dot(gx,gx), v3dot(gx,gy), v3dot(gy,gy)};
    }
    auto tensor = blur(products, 1, 4);
    float peak = 0;
    for (auto t : tensor.data) peak = std::max(peak, t.x + t.z);
    for (auto &t : tensor.data) t = v3mul(t, 1 / (peak + 1e-6f));
    return tensor;
}

std::vector<float> frequency_map(const std::vector<std::uint8_t> &target, int w, int h) {
    if (w < 8 || h < 8) return {};
    Image current(w,h), sum(w,h);
    const int n = w*h;
    for (int i = 0; i < n; ++i)
        current.data[i] = {quantize_normalized_byte(target[3*i]), quantize_normalized_byte(target[3*i+1]),
                           quantize_normalized_byte(target[3*i+2])};
    std::vector<float> weights(n);
    Image next = blur(current, 1, 4);
    const auto base = sobel_tensor(next);
    // Integrate the same base tensor at four scales; weight by cubed RGB band energy.
    constexpr double scales[] = {1, 1.5, 2.25, 3.375};
    for (int level = 0; level < 4; ++level) {
        const double s = scales[level];
        if (level) {
            const double sigma = std::sqrt(s*s - scales[level-1]*scales[level-1]);
            next = level == 3 ? resize(downsample_blur(current, sigma), w, h) : blur(current, sigma);
        }
        for (int i = 0; i < n; ++i) current.data[i] = {v3len(v3sub(current.data[i], next.data[i])), 0, 0};
        if (level) current = resize(downsample_blur(current, 2*s), w, h);
        const auto tensor = resize(downsample_blur(base, 3*s), w, h);
        for (int i = 0; i < n; ++i) {
            const vec3 t = tensor.data[i];
            const float b = current.data[i].x, weight = b*b*b;
            weights[i] += weight;
            sum.data[i] = v3add(sum.data[i], v3mul(t, weight * float(1/(s*s)) / (t.x+t.z+1e-6f)));
        }
        current = std::move(next);
    }
    for (int i = 0; i < n; ++i) {
        const vec3 t = v3mul(sum.data[i], 1 / (weights[i]+1e-6f));
        const float mid = (t.x+t.z)*0.5f, det = t.x*t.z - t.y*t.y;
        weights[i] = round_to_half(std::sqrt(mid + std::sqrt(std::max(0.f, mid*mid-det))));
    }
    return weights;
}

std::uint32_t pcg(std::uint32_t x) {
    const auto state = x * 747796405u + 2891336453u;
    const auto word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

vec2 sample_offset(const ForwardGaussian &p, std::uint32_t index, std::uint64_t seed) {
    const auto low = static_cast<std::uint32_t>(seed), high = static_cast<std::uint32_t>(seed >> 32);
    const auto key0 = pcg(low), key1 = pcg(low ^ 0x9e3779b9u ^ pcg(high));
    const auto uniform = [index](std::uint32_t key) { return (pcg(index ^ key) >> 8) * 0x1p-24f; };
    const float r = std::sqrt(-2 * std::log(1 - uniform(key0)));
    const float angle = 6.283185307f * uniform(key1);
    const float x = r * std::cos(angle), y = r * std::sin(angle);
    const float det = p.conic_a*p.conic_c - p.conic_b*p.conic_b;
    if (!(det > 0)) return {};
    const float l11 = std::sqrt(std::max(p.conic_c / det, 1e-6f));
    const float l21 = -p.conic_b / det / l11;
    const float l22 = std::sqrt(std::max(p.conic_a / det - l21*l21, 1e-6f));
    return {l11*x, l21*x + l22*y};
}

// Reconstruct the backward max-T flag from the retained far-to-near tile lists.
std::vector<bool> transmission_hits(const VulkanForwardRetainedState &view) {
    const auto &words = view.tile_words;
    std::vector<bool> hits(view.projected.size(), words.empty());
    if (words.empty() || !view.tile_cols) return hits;
    for (std::size_t tile = 0; tile < std::size_t(view.tile_cols)*view.tile_rows; ++tile) {
        if (3*tile+2 >= words.size()) break;
        const std::size_t start = std::size_t(view.tile_index_offset) + words[3*tile];
        const auto count = words[3*tile+1];
        if (start + count > words.size()) continue;
        const unsigned x0 = tile % view.tile_cols * 16, y0 = tile / view.tile_cols * 8;
        for (unsigned y = y0; y < std::min(view.height,y0+8); ++y)
            for (unsigned x = x0; x < std::min(view.width,x0+16); ++x) {
                float t = 1;
                for (auto j = count; j && t > 0.9f; --j) {
                    const auto i = words[start+j-1];
                    if (i >= hits.size()) continue;
                    const auto &p = view.projected[i].value;
                    const float dx = x+0.5f-p.mean_x, dy = y+0.5f-p.mean_y;
                    const float power = -0.5f*(p.conic_a*dx*dx + 2*p.conic_b*dx*dy + p.conic_c*dy*dy);
                    if (!p.visible || power < -5.54517744f) continue;
                    const float alpha = p.opacity * std::exp(power);
                    if (alpha < 1.f/256) continue;
                    hits[i] = true;
                    t = round_to_half(t - round_to_half(t * round_to_half(alpha)));
                }
            }
    }
    return hits;
}

} // namespace

bool validate_structure_shape(int w, int h, std::string &error) {
    const auto shape = std::to_string(w) + "x" + std::to_string(h);
    if (w < 8 || h < 8) {
        error = "structure tensor requires at least 8x8 pixels, got " + shape;
        return false;
    }
    const double scales[] = {1.0, 1.5, 2.25, 3.375};
    const auto taps = [&](double sigma) {
        const int step = std::min({int(sigma), h / 4, w / 4});
        if (step <= 1) return 0;
        const int down_h = h / step, down_w = w / step;
        const double sigma_down = sigma / (static_cast<double>(h) / down_h);
        const int kernel = int(8 * sigma_down + 1) | 1;
        return std::min({kernel, 2 * down_h - 3, 2 * down_w - 3});
    };
    for (double scale : scales)
        if (taps(scale * 3) <= 0) {
            error = "structure tensor downsampled blur requires at least 8x8 pixels, got " + shape;
            return false;
        }
    for (std::size_t i = 1; i < std::size(scales); ++i) {
        const double sigma = std::sqrt(scales[i] * scales[i] - scales[i - 1] * scales[i - 1]);
        const int response_taps = taps(scales[i] * 2);
        if ((i + 1 == std::size(scales) && taps(sigma) <= 0) ||
            (response_taps != 9 && response_taps != 11)) {
            error = "structure tensor band requires 9 or 11 taps, got " + std::to_string(response_taps) + " for " + shape;
            return false;
        }
    }
    return true;
}

void collect_structure_stats(TrainingModelState &state, const VulkanForwardRetainedState &view,
                             const camera &cam, const std::vector<std::uint8_t> &target_rgb8,
                             const std::vector<float> &pixel_gradient, const DensitySettings &settings,
                             const std::vector<GaussianParameterGradient> *view_gradient,
                             std::uint64_t draw_seed) {
    const int w = cam.width, h = cam.height;
    if (w <= 0 || h <= 0 || w > std::numeric_limits<int>::max()/3/h ||
        view.width != unsigned(w) || view.height != unsigned(h) || !(cam.fov_y > 0) ||
        target_rgb8.size() != 3ull*w*h || pixel_gradient.size() != target_rgb8.size()) return;
    state.structure_stats.resize(state.model.items.size());
    if (view.projected.empty()) return;
    const auto hits = transmission_hits(view);
    const auto map = frequency_map(target_rgb8, w, h);
    if (map.empty()) return;
    const int pixels = w*h;
    const float grad_scale = pixel_gradient_scale(pixels);
    const auto sample = [&](float x, float y, float *loss = nullptr) {
        float f = 1e-5f;
        if (!(x > -1 && y > -1 && x < w && y < h)) return f;
        const int x0 = int(std::floor(x)), y0 = int(std::floor(y));
        for (int j = y0; j <= y0+1; ++j) for (int i = x0; i <= x0+1; ++i) {
            if (i < 0 || i >= w || j < 0 || j >= h) continue;
            const float weight = (1-std::fabs(x-i))*(1-std::fabs(y-j));
            f += weight * map[j*w+i];
            if (loss) for (int c = 0; c < 3; ++c)
                *loss += weight * std::fabs(pixel_gradient[c*pixels+j*w+i]);
        }
        return f;
    };
    const vec3 forward = v3normalize(v3sub(cam.target,cam.eye));
    const vec3 right = v3normalize(v3cross(forward,cam.up)), down = v3cross(forward,right);
    const float focal = h*0.5f / std::tan(cam.fov_y*0.5f);
    const float cx = (w-1)*0.5f, cy = (h-1)*0.5f;
    const float limx = 0.65f*w/focal, limy = 0.65f*h/focal;
    for (std::size_t i = 0; i < view.projected.size(); ++i) {
        const auto &[id,p] = view.projected[i];
        if (!hits[i] || !p.visible || !(p.depth > 0.2f) || id >= state.model.items.size()) continue;
        const auto &g = state.model.items[id];
        if (!(g.opacity > 0.4f)) continue;
        if (view_gradient && (id >= view_gradient->size() || !((*view_gradient)[id].projected_mean_magnitude >
                0.1f * settings.structure.selection.structure_grad_threshold * grad_scale))) continue;
        auto &stats = state.structure_stats[id];
        const mat3 rot = quat_to_mat3(g.rotation);
        const auto axis = [&](vec3 local) {
            const vec3 v = mat3_mulv(rot,local);
            return v3(v3dot(right,v),v3dot(down,v),v3dot(forward,v));
        };
        const vec3 axes[] = {axis({g.scale.x,0,0}),axis({0,g.scale.y,0}),axis({0,0,g.scale.z})};
        const auto eta = [&](vec3 pos, float freq, bool parent) {
            const float u = std::clamp(pos.x/pos.z,-limx,limx), v = std::clamp(pos.y/pos.z,-limy,limy);
            float peak = 0;
            for (int j = 0; j < 3; ++j) {
                const auto a = axes[j];
                const float dx = focal/pos.z*(a.x-u*a.z), dy = focal/pos.z*(a.y-v*a.z);
                const float value = std::sqrt(dx*dx+dy*dy+1e-8f)*freq;
                peak = std::max(peak,value);
                if (parent) {
                    const float k = std::ceil(std::sqrt(std::max(1.f,value)));
                    stats.split_k[j] = std::max(stats.split_k[j], std::uint16_t(std::min(k,65535.f)));
                }
            }
            return peak;
        };
        // Vulkan means use half-integer pixel centers; the structure map uses integers.
        const float mx = p.mean_x-0.5f, my = p.mean_y-0.5f;
        const vec3 center{(mx-cx)*p.depth/focal,(my-cy)*p.depth/focal,p.depth};
        const auto offset = sample_offset(p,id,draw_seed);
        const float value = eta(center,sample(mx+offset.x,my+offset.y),true);
        ++stats.importance;
        if (value > 0.75f) ++stats.high;
        else if (value <= 0.1f) ++stats.low;
        if (settings.structure.probe_split_ratio_threshold <= 0) continue;
        for (int k = 0; k < 27; ++k) {
            vec3 pos = v3add(center,v3mul(axes[0],k/9-1));
            pos = v3add(pos,v3mul(axes[1],k/3%3-1));
            pos = v3add(pos,v3mul(axes[2],k%3-1));
            if (!(pos.z > 0.2f)) continue;
            const float x = focal*pos.x/pos.z+cx, y = focal*pos.y/pos.z+cy;
            if (!(x >= 0 && x < w && y >= 0 && y < h)) continue;
            float loss = 0;
            const float freq = sample(x,y,&loss);
            ++stats.probe_count[k];
            if (eta(pos,freq,false) > 0.75f) ++stats.probe_high[k];
            stats.probe_loss[k] += loss * (pixels/3.f/grad_scale);
        }
    }
}

} // namespace instantgs
