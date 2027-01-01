#include "camera.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace igs {
namespace {

// The default -r -1 limits the loaded width to 1600 pixels.
constexpr int kMaxWidth = 1600;
constexpr double kMinPoleSine = 0.1;

Mat3 mul(const Mat3& a, const Mat3& b) {
    Mat3 r{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r[i * 3 + j] = a[i * 3 + 0] * b[0 * 3 + j] + a[i * 3 + 1] * b[1 * 3 + j] + a[i * 3 + 2] * b[2 * 3 + j];
    return r;
}

Mat3 axis_rotation(const Vec3& a, double angle) {
    const double c = std::cos(angle), s = std::sin(angle), t = 1 - c;
    return {t * a[0] * a[0] + c,        t * a[0] * a[1] - s * a[2], t * a[0] * a[2] + s * a[1],
            t * a[0] * a[1] + s * a[2], t * a[1] * a[1] + c,        t * a[1] * a[2] - s * a[0],
            t * a[0] * a[2] - s * a[1], t * a[1] * a[2] + s * a[0], t * a[2] * a[2] + c};
}

Vec3 column(const Mat3& m, int j) { return {m[j], m[3 + j], m[6 + j]}; }

double dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

void orthonormalize(Mat3& m) {
    Vec3 z = column(m, 2), x = column(m, 0);
    auto norm = [](Vec3& v) {
        const double n = std::sqrt(dot(v, v));
        for (double& c : v) c /= n;
    };
    norm(z);
    const double d = dot(x, z);
    for (int k = 0; k < 3; ++k) x[k] -= d * z[k];
    norm(x);
    const Vec3 y = {z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]};
    for (int k = 0; k < 3; ++k) { m[k * 3 + 0] = x[k]; m[k * 3 + 1] = y[k]; m[k * 3 + 2] = z[k]; }
}

std::array<double, 4> quat_of(const Mat3& m) {
    std::array<double, 4> q{};   // w, x, y, z
    const double tr = m[0] + m[4] + m[8];
    if (tr > 0) {
        const double s = std::sqrt(tr + 1.0) * 2;
        q = {0.25 * s, (m[7] - m[5]) / s, (m[2] - m[6]) / s, (m[3] - m[1]) / s};
    } else if (m[0] > m[4] && m[0] > m[8]) {
        const double s = std::sqrt(1.0 + m[0] - m[4] - m[8]) * 2;
        q = {(m[7] - m[5]) / s, 0.25 * s, (m[1] + m[3]) / s, (m[2] + m[6]) / s};
    } else if (m[4] > m[8]) {
        const double s = std::sqrt(1.0 + m[4] - m[0] - m[8]) * 2;
        q = {(m[2] - m[6]) / s, (m[1] + m[3]) / s, 0.25 * s, (m[5] + m[7]) / s};
    } else {
        const double s = std::sqrt(1.0 + m[8] - m[0] - m[4]) * 2;
        q = {(m[3] - m[1]) / s, (m[2] + m[6]) / s, (m[5] + m[7]) / s, 0.25 * s};
    }
    return q;
}

Mat3 mat_of(std::array<double, 4> q) {
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (double& c : q) c /= n;
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    return {1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y),
            2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)};
}

std::array<double, 4> slerp(std::array<double, 4> a, std::array<double, 4> b, double t) {
    double d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if (d < 0) { for (double& c : b) c = -c; d = -d; }
    if (d > 0.9995) {
        std::array<double, 4> r{};
        for (int k = 0; k < 4; ++k) r[k] = a[k] + t * (b[k] - a[k]);
        return r;
    }
    const double th = std::acos(d), s = std::sin(th);
    const double wa = std::sin((1 - t) * th) / s, wb = std::sin(t * th) / s;
    return {wa * a[0] + wb * b[0], wa * a[1] + wb * b[1], wa * a[2] + wb * b[2], wa * a[3] + wb * b[3]};
}

// The right axis's angle from horizontal about the view axis; near the pole the right axis itself counts as level.
double roll_of(const Mat3& m, const Vec3& up) {
    const Vec3 x = column(m, 0), y = column(m, 1), f = column(m, 2);
    const Vec3 level = {f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2], f[0] * up[1] - f[1] * up[0]};
    if (dot(level, level) < kMinPoleSine * kMinPoleSine) return 0;
    return std::atan2(-dot(level, y), dot(level, x));
}

}  // namespace

Pose pose_of_entry(const CameraEntry& e) {
    Pose p;
    p.rotation = e.rotation;
    p.position = e.position;
    p.tan_fovy = e.height / (2 * e.fy);
    p.tan_fovx = e.width / (2 * e.fx);
    const double scale = std::max((double)e.width / kMaxWidth, 1.0);
    p.native_w = (int)(e.width / scale);
    p.native_h = (int)(e.height / scale);
    return p;
}

void FreeCamera::reset(const std::vector<CameraEntry>& cameras, double extent) {
    pose = pose_of_entry(cameras.at(0));
    // World up as the mean of the training cameras' up axes: hand-held captures average to level.
    Vec3 s{};
    for (const CameraEntry& e : cameras)
        for (int k = 0; k < 3; ++k) s[k] -= e.rotation[k * 3 + 1];
    const double n = std::sqrt(dot(s, s));
    Mat3 start = pose.rotation;
    orthonormalize(start);
    for (int k = 0; k < 3; ++k) up[k] = n > 1e-9 ? s[k] / n : -start[k * 3 + 1];
    roll = roll_of(pose.rotation, up);
    speed = 0.25 * extent;
}

void FreeCamera::set_pose(const Pose& p) {
    pose = p;
    orthonormalize(pose.rotation);
    roll = roll_of(pose.rotation, up);
}

void FreeCamera::look(double dx_pixels, double dy_pixels) {
    constexpr double kRadPerPixel = 0.003;
    const Mat3 level = mul(pose.rotation, axis_rotation({0, 0, 1}, -roll));
    const double elevation = std::asin(std::clamp(dot(column(level, 2), up), -1.0, 1.0));
    // A pose that starts beyond the limit may only move back toward level.
    const double limit = std::acos(kMinPoleSine);
    const double pitch = std::clamp(elevation - dy_pixels * kRadPerPixel, std::min(-limit, elevation),
                                    std::max(limit, elevation)) - elevation;
    pose.rotation = mul(mul(axis_rotation(up, -dx_pixels * kRadPerPixel), level), axis_rotation({1, 0, 0}, pitch));
    pose.rotation = mul(pose.rotation, axis_rotation({0, 0, 1}, roll));
    orthonormalize(pose.rotation);
}

void FreeCamera::roll_by(double radians) {
    // Roll about the view axis, kept as an angle from level so looking does not undo it.
    constexpr double kTurn = 6.283185307179586;
    roll = std::remainder(roll + radians, kTurn);
    pose.rotation = mul(pose.rotation, axis_rotation({0, 0, 1}, radians));
    orthonormalize(pose.rotation);
}

void FreeCamera::move(double forward, double right, double upward, double seconds, bool fast) {
    const Vec3 f = column(pose.rotation, 2), r = column(pose.rotation, 0);
    Vec3 v;
    for (int k = 0; k < 3; ++k) v[k] = forward * f[k] + right * r[k] + upward * up[k];
    const double step = speed * seconds * (fast ? 4.0 : 1.0) / std::max(1.0, std::sqrt(dot(v, v)));
    for (int k = 0; k < 3; ++k) pose.position[k] += step * v[k];
}

void FreeCamera::scale_speed(double wheel_steps) {
    speed = std::clamp(speed * std::pow(1.2, wheel_steps), 1e-6, 1e6);
}

IgsCamera camera_of(const Pose& p, int width, int height) {
    constexpr float kZnear = 0.01f;
    const bool native = p.tan_fovx > 0 && width == p.native_w && height == p.native_h;
    const double tan_fovx = native ? p.tan_fovx : p.tan_fovy * width / height;
    IgsCamera cam{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) cam.view[i * 4 + j] = (float)p.rotation[i * 3 + j];
        cam.view[3 * 4 + i] = (float)-dot(column(p.rotation, i), p.position);
        cam.campos[i] = (float)p.position[i];
    }
    cam.view[15] = 1.f;
    cam.tan_fovx = (float)tan_fovx;
    cam.tan_fovy = (float)p.tan_fovy;
    cam.projection[0] = (float)(1.0 / tan_fovx);
    cam.projection[1] = (float)(1.0 / p.tan_fovy);
    cam.projection[2] = 1.f;
    cam.projection[3] = -kZnear;
    return cam;
}

void FollowCamera::build(const std::vector<CameraEntry>& cameras, double extent) {
    for (const CameraEntry& e : cameras) {
        exact_keys_.push_back(pose_of_entry(e));
        keys_.push_back(exact_keys_.back());
        orthonormalize(keys_.back().rotation);
    }
    const size_t n = keys_.size();
    cumulative_.assign(1, 0.0);
    Vec3 prev = at(0.0).position;
    for (size_t seg = 0; seg < n; ++seg)
        for (int k = 1; k <= kSamplesPerSegment; ++k) {
            const Vec3 p = at(seg + (double)k / kSamplesPerSegment).position;
            const Vec3 step = {p[0] - prev[0], p[1] - prev[1], p[2] - prev[2]};
            cumulative_.push_back(cumulative_.back() + std::sqrt(dot(step, step)));
            prev = p;
        }
    if (!(length() > 0)) throw std::runtime_error("training camera positions must be at least 2, got 1");
    speed = 0.1 * extent;
}

void FollowCamera::advance(double seconds) {
    if (paused) return;
    distance = std::fmod(distance + speed * seconds, length());
}

void FollowCamera::jump_to(size_t i) {
    pinned_ = (long)(i % keys_.size());
    distance = distance_of(pinned_);
    paused = true;
}

void FollowCamera::step(int direction) {
    const long key = at_key();
    size_t i = key < 0 ? key_before() : (size_t)key;
    if (direction > 0) ++i;
    else if (key >= 0) i = i == 0 ? keys_.size() - 1 : i - 1;
    jump_to(i);
}

void FollowCamera::snap_nearest(const Pose& pose) {
    // Compare position and viewing direction by rank so scene units do not change the tradeoff.
    std::vector<size_t> index(keys_.size()), score(keys_.size());
    std::iota(index.begin(), index.end(), 0);
    for (bool angle : {false, true}) {
        auto distance = [&](size_t i) {
            const Pose& p = keys_[i];
            double sum = 0;
            for (int k = 0; k < 3; ++k) {
                const double d = angle ? p.rotation[3 * k + 2] - pose.rotation[3 * k + 2]
                                       : p.position[k] - pose.position[k];
                sum += d * d;
            }
            return sum;
        };
        std::stable_sort(index.begin(), index.end(), [&](size_t a, size_t b) { return distance(a) < distance(b); });
        size_t rank = 0;
        for (size_t j = 0; j < index.size(); ++j) {
            if (j && distance(index[j]) != distance(index[j - 1])) rank = j;
            score[index[j]] += rank;
        }
    }
    jump_to(std::min_element(score.begin(), score.end()) - score.begin());
}

long FollowCamera::at_key() const {
    if (at_pinned()) return pinned_;
    for (size_t i = 0; i < keys_.size(); ++i)
        if (distance_of(i) == distance) return (long)i;
    return -1;
}

size_t FollowCamera::key_before() const {
    const auto it = std::upper_bound(cumulative_.begin(), cumulative_.end(), distance);
    const size_t j = it == cumulative_.begin() ? 0 : (size_t)(it - cumulative_.begin()) - 1;
    return std::min(j / kSamplesPerSegment, keys_.size() - 1);
}

Pose FollowCamera::at(double u) const {
    const size_t n = keys_.size();
    const double base = std::floor(u);
    const double t = u - base;
    const size_t i1 = (size_t)((long long)base % (long long)n);
    if (t == 0) return exact_keys_[i1];
    const size_t i0 = (i1 + n - 1) % n, i2 = (i1 + 1) % n, i3 = (i1 + 2) % n;
    Pose out;
    const double t2 = t * t, t3 = t2 * t;
    for (int k = 0; k < 3; ++k) {
        const double p0 = keys_[i0].position[k], p1 = keys_[i1].position[k], p2 = keys_[i2].position[k],
                     p3 = keys_[i3].position[k];
        out.position[k] = 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                                 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3);
    }
    out.rotation = mat_of(slerp(quat_of(keys_[i1].rotation), quat_of(keys_[i2].rotation), t));
    out.tan_fovy = keys_[i1].tan_fovy + t * (keys_[i2].tan_fovy - keys_[i1].tan_fovy);
    return out;
}

Pose FollowCamera::pose() const {
    if (at_pinned()) return exact_keys_[pinned_];
    const auto it = std::upper_bound(cumulative_.begin(), cumulative_.end(), distance);
    const size_t j = std::min((size_t)(it - cumulative_.begin()), cumulative_.size() - 1);
    const size_t i = j == 0 ? 0 : j - 1;
    const double span = cumulative_[j] - cumulative_[i];
    const double f = span > 0 ? (distance - cumulative_[i]) / span : 0;
    return at((i + f * (j - i)) / kSamplesPerSegment);
}

}  // namespace igs
