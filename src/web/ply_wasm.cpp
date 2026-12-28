#include "render/ply.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#define IGS_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define IGS_EXPORT
#endif


// Decode into one caller-owned 14-float-per-Gaussian SoA block.
extern "C" IGS_EXPORT int igs_parse_ply(const std::uint8_t *bytes, std::uint32_t size,
                                          std::uint32_t *data_ptr, std::uint32_t *count,
                                          double *bounds) {
    if (!bytes || !size || !data_ptr || !count || !bounds) return 1;
    *data_ptr = 0;
    *count = 0;
    std::memset(bounds, 0, sizeof(double) * 6);
    const char *path = "/instantgs-input.ply";
    FILE *file = std::fopen(path, "wb");
    if (!file) return 2;
    const bool wrote = std::fwrite(bytes, 1, size, file) == size;
    const bool closed = std::fclose(file) == 0;
    if (!wrote || !closed) { std::remove(path); return 2; }

    try {
        gaussian_cloud cloud;
        std::string error;
        if (!ply_load_gaussians(path, cloud, error)) { std::remove(path); return 3; }
        std::remove(path);
        if (cloud.items.empty() || cloud.items.size() > UINT32_MAX / (14 * sizeof(float))) return 4;
        const std::uint32_t n = static_cast<std::uint32_t>(cloud.items.size());
        const std::size_t floats = static_cast<std::size_t>(n) * 14;
        auto *output = static_cast<float *>(std::malloc(floats * sizeof(float)));
        if (!output) return 5;
        float *positions = output;
        float *colors = positions + n * 3;
        float *scales = colors + n * 3;
        float *opacities = scales + n * 3;
        float *rotations = opacities + n;
        double minimum[3] = {INFINITY, INFINITY, INFINITY};
        double maximum[3] = {-INFINITY, -INFINITY, -INFINITY};
        for (std::uint32_t i = 0; i < n; ++i) {
            const gaussian &g = cloud.items[i];
            const float p[3] = {g.position.x, g.position.y, g.position.z};
            const float c[3] = {g.color.x, g.color.y, g.color.z};
            const float s[3] = {g.scale.x, g.scale.y, g.scale.z};
            for (int axis = 0; axis < 3; ++axis) {
                positions[i * 3 + axis] = p[axis];
                colors[i * 3 + axis] = c[axis];
                scales[i * 3 + axis] = s[axis];
                if (p[axis] < minimum[axis]) minimum[axis] = p[axis];
                if (p[axis] > maximum[axis]) maximum[axis] = p[axis];
            }
            opacities[i] = g.opacity;
            rotations[i * 4] = g.rotation.w;
            rotations[i * 4 + 1] = g.rotation.x;
            rotations[i * 4 + 2] = g.rotation.y;
            rotations[i * 4 + 3] = g.rotation.z;
        }
        for (int axis = 0; axis < 3; ++axis) {
            bounds[axis] = minimum[axis];
            bounds[axis + 3] = maximum[axis];
        }
        *data_ptr = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(output));
        *count = n;
        return 0;
    } catch (...) {
        std::remove(path);
        return 5;
    }
}
