#ifndef INSTANTGS_COMMON_H
#define INSTANTGS_COMMON_H

#include <cmath>
#include <cstddef>
#include <cstdint>

struct vec2 { float x, y; };
struct vec3 { float x, y, z; };
struct quat { float w, x, y, z; };
struct mat3 { float m[9]; };

inline vec2 v2(float x, float y) { return {x, y}; }
inline vec3 v3(float x, float y, float z) { return {x, y, z}; }
inline vec3 v3add(vec3 a, vec3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
inline vec3 v3sub(vec3 a, vec3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
inline vec3 v3mul(vec3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
inline float v3dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float v3len(vec3 a) { return std::sqrt(v3dot(a, a)); }
inline vec3 v3normalize(vec3 a) {
    const float length = v3len(a);
    return length > 0.0f ? v3mul(a, 1.0f / length) : a;
}

vec3 v3cross(vec3 a, vec3 b);
mat3 mat3_zero();
mat3 mat3_identity();
mat3 mat3_mul(mat3 a, mat3 b);
mat3 mat3_transpose(mat3 a);
vec3 mat3_mulv(mat3 a, vec3 v);
float clamp_f(float x, float lo, float hi);
float sigmoid_f(float x);
float logit_f(float p);
quat quat_normalize(quat q);
quat quat_mul(quat a, quat b);
mat3 quat_to_mat3(quat q);

#endif
