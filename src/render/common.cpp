#include "common.hpp"

#include <algorithm>

vec3 v3cross(vec3 a, vec3 b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

mat3 mat3_zero() {
    mat3 r{};
    return r;
}

mat3 mat3_identity() {
    mat3 r = mat3_zero();
    r.m[0] = r.m[4] = r.m[8] = 1.0f;
    return r;
}

mat3 mat3_mul(mat3 a, mat3 b) {
    mat3 r;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            float s = 0.0f;
            for (int k = 0; k < 3; k++) s += a.m[i * 3 + k] * b.m[k * 3 + j];
            r.m[i * 3 + j] = s;
        }
    return r;
}

mat3 mat3_transpose(mat3 a) {
    mat3 r;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) r.m[i * 3 + j] = a.m[j * 3 + i];
    return r;
}

vec3 mat3_mulv(mat3 a, vec3 v) {
    return v3(a.m[0] * v.x + a.m[1] * v.y + a.m[2] * v.z,
              a.m[3] * v.x + a.m[4] * v.y + a.m[5] * v.z,
              a.m[6] * v.x + a.m[7] * v.y + a.m[8] * v.z);
}

float clamp_f(float x, float lo, float hi) { return std::clamp(x, lo, hi); }

float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

float logit_f(float p) {
    p = clamp_f(p, 1e-6f, 1.0f - 1e-6f);
    return std::log(p / (1.0f - p));
}

quat quat_normalize(quat q) {
    float scale = std::max(std::max(std::fabs(q.w), std::fabs(q.x)), std::max(std::fabs(q.y), std::fabs(q.z)));
    if (!(scale > 0.0f) || !std::isfinite(scale)) return {1.0f, 0.0f, 0.0f, 0.0f};
    q.w /= scale; q.x /= scale; q.y /= scale; q.z /= scale;
    float inv = 1.0f / std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    return {q.w * inv, q.x * inv, q.y * inv, q.z * inv};
}

quat quat_mul(quat a, quat b) {
    return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}

mat3 quat_to_mat3(quat q) {
    q = quat_normalize(q);
    float w = q.w, x = q.x, y = q.y, z = q.z;
    mat3 r;
    r.m[0] = 1.0f - 2.0f * (y * y + z * z);
    r.m[1] = 2.0f * (x * y - w * z);
    r.m[2] = 2.0f * (x * z + w * y);
    r.m[3] = 2.0f * (x * y + w * z);
    r.m[4] = 1.0f - 2.0f * (x * x + z * z);
    r.m[5] = 2.0f * (y * z - w * x);
    r.m[6] = 2.0f * (x * z - w * y);
    r.m[7] = 2.0f * (y * z + w * x);
    r.m[8] = 1.0f - 2.0f * (x * x + y * y);
    return r;
}
