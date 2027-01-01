#include "sfm.hpp"
#include <Eigen/Geometry>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace instantgs::sfm {
namespace {
using Eigen::Vector3d;
using Eigen::Matrix3d;
using Eigen::Quaterniond;
using Eigen::VectorXd;
using Sparse = Eigen::SparseMatrix<double>;

struct Camera {
    Quaterniond q;
    Vector3d center;
    int offset = -1;
};
struct State {
    std::vector<Camera> cameras;
    std::vector<Vector3d> points;
    double focal;
};
struct Observation {
    int camera, point;
    Eigen::Vector2d pixel;
};

// Project center increments onto the tangent plane of the fixed baseline sphere.
Matrix3d tangent(const Vector3d &baseline) {
    Vector3d n = baseline.normalized();
    return Matrix3d::Identity() - n * n.transpose();
}
} // namespace

void refine(Scene &scene, int anchor, int second, bool optimize_focal) {
    const int count = static_cast<int>(scene.frames.size());
    if (anchor < 0 || anchor >= count || second < 0 || second >= count || anchor == second ||
        !scene.frames[anchor].registered || !scene.frames[second].registered || !(scene.focal > 0))
        throw std::runtime_error("Invalid bundle adjustment gauge or focal length");

    State state;
    state.focal = scene.focal;
    state.cameras.resize(count);
    int variables = 3 * static_cast<int>(scene.points.size());
    for (int i = 0; i < count; ++i) {
        const auto &f = scene.frames[i];
        if (!f.registered) continue;
        auto &cam = state.cameras[i];
        cam.q = Quaterniond(f.q[0], f.q[1], f.q[2], f.q[3]).normalized();
        cam.center = cam.q.conjugate() * (-Vector3d::Map(f.t.data()));
        if (i != anchor) {
            cam.offset = variables;
            variables += 6;
        }
    }
    const Vector3d origin = state.cameras[anchor].center;
    const double length = (state.cameras[second].center - origin).norm();
    if (!(length > 0)) throw std::runtime_error("Zero bundle adjustment baseline");
    if (optimize_focal) ++variables;

    std::vector<Observation> observations;
    for (const auto &p : scene.points) {
        int index = static_cast<int>(state.points.size());
        state.points.push_back(Vector3d::Map(p.xyz.data()));
        for (auto [i, k] : p.track) {
            const auto &frame = scene.frames.at(i);
            if (!frame.registered) continue;
            const auto &cam = state.cameras[i];
            if ((cam.q * (state.points.back() - cam.center)).z() <= 0) continue;
            const auto &f = frame.features.at(k);
            observations.push_back({i, index, {f.x - scene.width * 0.5, f.y - scene.height * 0.5}});
        }
    }
    if (observations.empty()) return;

    // Cauchy loss on 2D pixel residuals, with a fixed observation set across trials.
    VectorXd residual(2 * observations.size());
    auto evaluate = [&](const State &s, Sparse *jacobian) {
        std::vector<Eigen::Triplet<double>> entries;
        if (jacobian) entries.reserve(20 * observations.size());
        double cost = 0;
        int row = 0;
        for (const auto &obs : observations) {
            const auto &cam = s.cameras[obs.camera];
            const Vector3d v = cam.q * (s.points[obs.point] - cam.center);
            if (!(v.z() > 0)) return std::numeric_limits<double>::infinity();
            const Eigen::Vector2d uv = s.focal * v.hnormalized();
            const Eigen::Vector2d r = uv - obs.pixel;
            const double scaled = r.squaredNorm() / 9.0;
            cost += std::log1p(scaled);
            if (!jacobian) continue;
            const double w = 1 / std::sqrt(1 + scaled);
            residual.segment<2>(row) = w * r;
            auto insert = [&](int col, const auto &block) {
                for (int j = 0; j < block.cols(); ++j)
                    for (int i = 0; i < 2; ++i)
                        entries.emplace_back(row + i, col + j, block(i, j));
            };
            Eigen::Matrix<double, 2, 3> projection;
            projection << s.focal, 0, -uv.x(), 0, s.focal, -uv.y();
            projection *= w / v.z();
            const auto world = (projection * cam.q.toRotationMatrix()).eval();
            insert(3 * obs.point, world);
            if (cam.offset >= 0) {
                Matrix3d rotation;
                rotation << 0, v.z(), -v.y(), -v.z(), 0, v.x(), v.y(), -v.x(), 0;
                insert(cam.offset, (projection * rotation).eval());
                if (obs.camera == second)
                    insert(cam.offset + 3, (-world * tangent(cam.center - origin)).eval());
                else
                    insert(cam.offset + 3, -world);
            }
            if (optimize_focal) insert(variables - 1, w * uv);
            row += 2;
        }
        if (jacobian) jacobian->setFromTriplets(entries.begin(), entries.end());
        return cost;
    };

    double damping = 1e-3;
    for (int iteration = 0; iteration < 30; ++iteration) {
        Sparse jacobian(residual.size(), variables);
        const double cost = evaluate(state, &jacobian);
        if (!std::isfinite(cost) || cost < 1e-14) break;
        Sparse normal = jacobian.transpose() * jacobian;
        const VectorXd rhs = -(jacobian.transpose() * residual);
        const VectorXd diagonal = normal.diagonal();
        bool accepted = false;
        for (int attempt = 0; attempt < 8; ++attempt, damping *= 10) {
            for (int j = 0; j < variables; ++j)
                normal.coeffRef(j, j) = diagonal[j] + damping * std::max(1e-8, diagonal[j]);
            Eigen::SimplicialLDLT<Sparse> solver(normal);
            if (solver.info() != Eigen::Success) continue;
            const VectorXd step = solver.solve(rhs);
            if (!step.allFinite()) continue;
            State trial = state;
            if (optimize_focal) trial.focal *= std::exp(step[variables - 1]);
            if (!(trial.focal > 0) || !std::isfinite(trial.focal)) continue;
            for (size_t i = 0; i < trial.points.size(); ++i)
                trial.points[i] += step.segment<3>(3 * i);
            for (int i = 0; i < count; ++i) {
                auto &cam = trial.cameras[i];
                if (cam.offset < 0) continue;
                const Vector3d angle = step.segment<3>(cam.offset);
                if (angle.norm() > 0)
                    cam.q = (Eigen::AngleAxisd(angle.norm(), angle.normalized()) * cam.q).normalized();
                const Vector3d delta = step.segment<3>(cam.offset + 3);
                if (i == second) {
                    const Vector3d b = cam.center - origin;
                    cam.center = origin + length * (b + tangent(b) * delta).normalized();
                } else {
                    cam.center += delta;
                }
            }
            const double next = evaluate(trial, nullptr);
            if (!(next < cost)) continue;
            state = std::move(trial);
            damping = std::max(1e-10, damping / 3);
            accepted = cost - next > 1e-10 * cost;
            break;
        }
        if (!accepted) break;
    }
    scene.focal = state.focal;
    for (int i = 0; i < count; ++i) {
        const auto &cam = state.cameras[i];
        if (cam.offset < 0) continue;
        auto &f = scene.frames[i];
        f.q = {cam.q.w(), cam.q.x(), cam.q.y(), cam.q.z()};
        Vector3d::Map(f.t.data()) = -(cam.q * cam.center);
    }
    for (size_t i = 0; i < state.points.size(); ++i)
        Vector3d::Map(scene.points[i].xyz.data()) = state.points[i];
}
} // namespace instantgs::sfm
