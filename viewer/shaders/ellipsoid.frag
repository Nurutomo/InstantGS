#version 450
layout(push_constant) uniform Frame {
    mat4 view;
    vec4 projection;
    vec2 pixel;
} u;
layout(location=0) flat in vec3 center;
layout(location=1) flat in mat3 inverse_axes;
layout(location=4) flat in vec3 color;
layout(location=0) out vec4 out_color;
void main() {
    // The ray parameter is camera-space z. Use the closest point in unit-sphere
    // space to avoid subtracting nearly equal squared distances for small splats.
    vec3 ray = vec3((gl_FragCoord.xy * u.pixel - 1.0) / u.projection.xy, 1);
    vec3 d = inverse_axes * ray;
    float inv_len2 = 1.0 / dot(d, d);
    float t = dot(d, inverse_axes * center) * inv_len2;
    vec3 closest = inverse_axes * fma(ray, vec3(t), -center);
    float h = 1.0 - dot(closest, closest);
    if (h < 0.0) discard;
    float dt = sqrt(h * inv_len2);
    float near_z = -u.projection.w / u.projection.z;
    float z = t - dt;
    if (z < near_z) z = t + dt;
    if (!(z >= near_z)) discard;
    gl_FragDepth = u.projection.z + u.projection.w / z;
    vec3 normal = normalize(transpose(inverse_axes) * (closest + d * (z - t)));
    float light = 0.35 + 0.65 * abs(dot(normal, normalize(ray)));
    out_color = vec4(color * light, 1);
}
