#include "sfm.hpp"
#include <Eigen/Geometry>
#include <cassert>
#include <cmath>
#include <cstdio>

using namespace instantgs::sfm;
using Eigen::Vector3d;

static Eigen::Vector2d project(const Frame &f, const Point &p, double focal) {
    Eigen::Quaterniond q(f.q[0], f.q[1], f.q[2], f.q[3]);
    Vector3d v = q * Vector3d::Map(p.xyz.data()) + Vector3d::Map(f.t.data());
    return focal * v.hnormalized() + Eigen::Vector2d(320, 240);
}

int main() {
    Scene truth;
    truth.width = 640;
    truth.height = 480;
    truth.focal = 500;
    truth.frames.resize(5);
    for (int c = 0; c < 4; ++c) {
        auto &f = truth.frames[c];
        f.registered = true;
        double a = (c - 1) * 0.11;
        f.q = {std::cos(a), 0, std::sin(a), 0};
        f.t = {1.0 - c, c == 3 ? 0.4 : 0, 0};
    }
    for (int i = 0; i < 80; ++i) {
        Point p;
        p.xyz = {(i % 10 - 4.5) * 0.3, (i / 10 - 3.5) * 0.3, 4 + (i % 7) * 0.4};
        for (int c = 0; c < 4; ++c) {
            auto &f = truth.frames[c];
            auto uv = project(f, p, truth.focal);
            f.features.push_back({uv.x(), uv.y()});
            p.track.push_back({c, i});
        }
        truth.points.push_back(p);
    }
    for (bool free_focal : {false, true}) {
        Scene s = truth;
        if (free_focal) s.focal = 470;
        s.frames[0].features[0].x += 300;
        s.frames[2].q = {std::cos(0.12), 0, std::sin(0.12), 0};
        s.frames[3].t[1] += 0.09;
        for (auto &p : s.points) p.xyz[0] += 0.04;
        refine(s, 1, 2, free_focal);
        assert(s.frames[1].q == truth.frames[1].q && s.frames[1].t == truth.frames[1].t);
        assert(std::abs(Vector3d::Map(s.frames[2].t.data()).norm() - 1) < 1e-9);
        assert(s.frames[4].q == truth.frames[4].q && s.frames[4].t == truth.frames[4].t);
        assert(free_focal ? std::abs(s.focal - 500) < 2 : s.focal == 500);
        assert(s.points.size() == truth.points.size());
        double sum = 0;
        for (size_t i = 0; i < s.points.size(); ++i) {
            const auto &p = s.points[i];
            assert(p.track == truth.points[i].track);
            for (auto [c, k] : p.track) {
                const auto &f = truth.frames[c].features[k];
                sum += (project(s.frames[c], p, s.focal) - Eigen::Vector2d(f.x, f.y)).squaredNorm();
            }
        }
        assert(std::sqrt(sum / 320) < 0.1);
    }
    std::puts("refine test passed");
}
