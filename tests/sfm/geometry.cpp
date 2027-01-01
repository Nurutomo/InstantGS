#include "sfm.hpp"
#include <Eigen/Geometry>
#include <random>
#include <stdexcept>
#include <set>

using namespace instantgs::sfm;
using Eigen::Vector3d;

static Scene fixture(double baseline) {
    Scene s;
    s.width = 800;
    s.height = 600;
    s.focal = 800;
    s.frames.resize(5); // Last camera has no matches.
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> random(-1, 1);
    for (int i = 0; i < 160; ++i) {
        Vector3d X(1.3 * random(rng), random(rng), 6 + 1.5 * random(rng));
        for (int j = 0; j < 4; ++j) {
            auto R = Eigen::AngleAxisd(0.04*j, Vector3d::UnitY());
            Vector3d p = R * (X - Vector3d(j*baseline, 0, 0));
            s.frames[j].features.push_back({400 + s.focal*p.x()/p.z() + 0.2*random(rng),
                                            300 + s.focal*p.y()/p.z() + 0.2*random(rng)});
        }
    }
    for (int j = 0; j < 3; ++j) {
        Pair pair{j,j+1,{}};
        for (int i = 0; i < 160; ++i)
            pair.matches.push_back({i, i < 120 ? i : 120 + (i+7)%40});
        s.pairs.push_back(pair);
    }
    return s;
}

int main() {
    auto s = fixture(0.45);
    reconstruct(s);
    if (s.focal != 800 || s.frames[4].registered || s.points.size() < 100)
        throw std::runtime_error("unexpected reconstruction size or calibration");
    // Remove the global similarity ambiguity using the first two camera centers.
    auto center = [&](int i) -> Vector3d {
        const auto &f = s.frames[i];
        return Eigen::Quaterniond(f.q[0],f.q[1],f.q[2],f.q[3]).conjugate() * -Vector3d(f.t.data());
    };
    const Vector3d step = center(1) - center(0);
    for (int i = 2; i < 4; ++i)
        if (!((center(i) - center(0) - i*step).norm() < 0.1*step.norm()))
            throw std::runtime_error("camera positions diverged from known baseline");
    std::set<std::array<int,2>> seen;
    int complete = 0;
    for (const auto &point : s.points) {
        complete += point.track.size() == 4;
        double error = 0;
        std::set<int> views;
        for (auto obs : point.track) {
            auto [j,k] = obs;
            const auto &f = s.frames.at(j);
            const auto &uv = f.features.at(k);
            Eigen::Quaterniond q(f.q[0], f.q[1], f.q[2], f.q[3]);
            Vector3d p = q * Vector3d(point.xyz.data()) + Vector3d(f.t.data());
            double e = std::hypot(400+s.focal*p.x()/p.z()-uv.x, 300+s.focal*p.y()/p.z()-uv.y);
            if (!f.registered || !views.insert(j).second || !seen.insert(obs).second ||
                !(p.z() > 0 && e < 4 && std::abs(q.norm()-1) < 1e-8))
                throw std::runtime_error("invalid track or camera");
            error += e;
        }
        if (views.size() < 2 || !(std::abs(error/views.size()-point.error) < 1e-6))
            throw std::runtime_error("incorrect point error");
    }
    if (complete < 90) throw std::runtime_error("failed incremental registration");
    auto unknown = fixture(0.45);
    unknown.focal = 0;
    reconstruct(unknown);
    if (!(unknown.focal > 0 && std::isfinite(unknown.focal)) || unknown.points.size() < 90)
        throw std::runtime_error("failed unknown-focal reconstruction");
    auto rotation = fixture(0);
    try { reconstruct(rotation); }
    catch (const std::runtime_error &) { return 0; }
    throw std::runtime_error("accepted pure rotation");
}
