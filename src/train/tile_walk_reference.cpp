#include "tile_walk_reference.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace instantgs {
namespace {
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kCutoffMarginBase = 0.0625f;
constexpr float kCutoffMarginTerms = 1.0f / 262144.0f;
constexpr int kTileWidth = 16;
constexpr int kTileHeight = 8;

struct Geometry {
    bool valid = false, along_y = false;
    float disc = 0, t = 0, inv_a_v = 0;
    float lo[2]{}, hi[2]{};
    float u_at_v_lo = 0, u_at_v_hi = 0;
    int rect_lo[2]{}, rect_hi[2]{}, cut_lo[2]{}, cut_hi[2]{};
};

void intersect(float a, float b, float c, const Geometry &g, const float p[2], float u,
                float out[2]) {
    const float h = u - (g.along_y ? p[1] : p[0]);
    const float a_v = g.along_y ? a : c;
    const float root = std::sqrt(std::max(0.0f, g.disc * h * h + g.t * a_v));
    const float p_v = g.along_y ? p[0] : p[1];
    out[0] = (-b * h - root) * g.inv_a_v + p_v;
    out[1] = (-b * h + root) * g.inv_a_v + p_v;
}

Geometry prepare(float x, float y, float conic_a, float conic_b, float conic_c, float opacity,
                 int width, int height, int cols, int rows, float compact) {
    Geometry g;
    const float p[2] = {x - 0.5f, y - 0.5f};
    const float a = 0.5f * kLog2e * conic_a;
    const float b = 0.5f * kLog2e * conic_b;
    const float c = 0.5f * kLog2e * conic_c;
    g.disc = b * b - a * c;
    const float full_t = std::log2(opacity * 256.0f);
    g.t = compact * full_t;
    if (!(a > 0 && g.disc < 0 && std::isfinite(g.disc) && g.t >= 0 && std::isfinite(g.t))) return g;
    const float inverse = 1.0f / -g.disc;
    const float radius_x = std::sqrt(g.t * inverse * c);
    const float radius_y = std::sqrt(g.t * inverse * a);
    const float lo[2] = {p[0] - radius_x, p[1] - radius_y};
    const float hi[2] = {p[0] + radius_x, p[1] + radius_y};
    const int rect_lo[2] = {
        std::clamp(static_cast<int>(lo[0] / kTileWidth), 0, cols),
        std::clamp(static_cast<int>(lo[1] / kTileHeight), 0, rows)};
    const int rect_hi[2] = {
        std::clamp(static_cast<int>(hi[0] / kTileWidth + 1), 0, cols),
        std::clamp(static_cast<int>(hi[1] / kTileHeight + 1), 0, rows)};
    if (rect_hi[0] <= rect_lo[0] || rect_hi[1] <= rect_lo[1]) return g;
    const float cut_t = full_t + kCutoffMarginBase + kCutoffMarginTerms *
        (8 * a * c * inverse * full_t + 256 * a + 64 * c);
    const float half_x = std::sqrt(cut_t * c * inverse);
    const float half_y = std::sqrt(cut_t * a * inverse);
    const int pix_min[2] = {static_cast<int>(std::max(std::ceil(p[0] - half_x), 0.0f)),
                            static_cast<int>(std::max(std::ceil(p[1] - half_y), 0.0f))};
    const int pix_max[2] = {static_cast<int>(std::min(std::floor(p[0] + half_x), float(width-1))),
                            static_cast<int>(std::min(std::floor(p[1] + half_y), float(height-1)))};
    const int cut_lo[2] = {std::max(rect_lo[0], pix_min[0] >> 4),
                           std::max(rect_lo[1], pix_min[1] >> 3)};
    int cut_hi[2] = {std::min(rect_hi[0], (pix_max[0] >> 4) + 1),
                     std::min(rect_hi[1], (pix_max[1] >> 3) + 1)};
    if (pix_min[0] > pix_max[0] || pix_min[1] > pix_max[1]) cut_hi[0] = cut_lo[0];
    g.along_y = rect_hi[1] - rect_lo[1] < rect_hi[0] - rect_lo[0];
    const float u = g.along_y ? p[1] : p[0];
    const float radius_v = g.along_y ? radius_x : radius_y;
    const float shift = b * radius_v / (g.along_y ? c : a);
    g.inv_a_v = 1.0f / (g.along_y ? a : c);
    g.u_at_v_lo = u + shift;
    g.u_at_v_hi = u - shift;
    for (int i = 0; i < 2; ++i) {
        g.lo[i] = g.along_y ? lo[1-i] : lo[i];
        g.hi[i] = g.along_y ? hi[1-i] : hi[i];
        g.rect_lo[i] = rect_lo[g.along_y ? 1-i : i];
        g.rect_hi[i] = rect_hi[g.along_y ? 1-i : i];
        g.cut_lo[i] = cut_lo[g.along_y ? 1-i : i];
        g.cut_hi[i] = cut_hi[g.along_y ? 1-i : i];
    }
    g.valid = true;
    return g;
}

} // namespace

std::vector<std::uint32_t> reference_tile_candidates(const std::vector<ForwardGaussian> &splats,
                                                     std::uint32_t width, std::uint32_t height,
                                                     float compact_box_mult) {
    const int cols = static_cast<int>((width + kTileWidth - 1) / kTileWidth);
    const int rows = static_cast<int>((height + kTileHeight - 1) / kTileHeight);
    std::vector<std::vector<std::uint32_t>> tiles(static_cast<std::size_t>(cols) * rows);
    for (std::uint32_t id = 0; id < splats.size(); ++id) {
        const auto &s = splats[id];
        if (!s.visible || s.opacity < 1.0f / 256.0f) continue;
        Geometry g = prepare(s.mean_x, s.mean_y, s.conic_a, s.conic_b, s.conic_c,
                             s.opacity, static_cast<int>(width), static_cast<int>(height), cols, rows, compact_box_mult);
        if (!g.valid) continue;
        const float p[2] = {s.mean_x - 0.5f, s.mean_y - 0.5f};
        const float a = 0.5f * kLog2e * s.conic_a;
        const float b = 0.5f * kLog2e * s.conic_b;
        const float c = 0.5f * kLog2e * s.conic_c;
        const float tile_u = g.along_y ? kTileHeight : kTileWidth;
        const float inv_tile_v = 1.0f / (g.along_y ? kTileWidth : kTileHeight);
        const float empty[2] = {g.hi[1], g.lo[1]};
        float u0 = g.cut_lo[0] * tile_u;
        float lower[2] = {empty[0], empty[1]}, upper[2] = {empty[0], empty[1]};
        if (g.lo[0] <= u0) intersect(a,b,c,g,p,u0,lower);
        for (int u = g.cut_lo[0]; u < g.cut_hi[0]; ++u) {
            const float u1 = u0 + tile_u;
            if (u1 <= g.hi[0]) intersect(a,b,c,g,p,u1,upper);
            const bool low_extreme = u0 <= g.u_at_v_lo && g.u_at_v_lo < u1;
            const bool high_extreme = u0 <= g.u_at_v_hi && g.u_at_v_hi < u1;
            const float v_lo = low_extreme ? g.lo[1] : std::min(lower[0], upper[0]);
            const float v_hi = high_extreme ? g.hi[1] : std::max(lower[1], upper[1]);
            const int begin = std::max(g.cut_lo[1], std::min(g.cut_hi[1], int(v_lo * inv_tile_v)));
            const int end = std::min(g.cut_hi[1], std::max(g.cut_lo[1], int(v_hi * inv_tile_v + 1)));
            for (int v = begin; v < end; ++v) {
                const auto tile = g.along_y ? std::uint32_t(u * cols + v) : std::uint32_t(v * cols + u);
                tiles[tile].push_back(id);
            }
            lower[0] = upper[0]; lower[1] = upper[1]; u0 = u1;
        }
    }
    std::vector<std::uint32_t> result;
    for (auto &tile : tiles) {
        std::sort(tile.begin(), tile.end());
        result.insert(result.end(), tile.begin(), tile.end());
    }
    return result;
}

} // namespace instantgs
