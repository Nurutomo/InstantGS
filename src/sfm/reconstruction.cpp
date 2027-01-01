#include "sfm.hpp"
#include <Eigen/Geometry>
#include <Eigen/SVD>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

namespace instantgs::sfm {

namespace {
using namespace Eigen;
using Obs = std::array<int, 2>;
using Track = std::vector<Obs>;
using Indices = std::vector<int>;
using Vec = Vector3d;
using Mat = Matrix3d;
constexpr double max_error = 4.0;
constexpr double min_sine = 0.01745; // one degree

struct Pose {
    Mat R = Mat::Identity();
    Vec t = Vec::Zero();
    Vec center() const { return -R.transpose()*t; }
};

Vec ray(const Scene &s, Obs o) {
    const auto &p = s.frames.at(o[0]).features.at(o[1]);
    return {(p.x - s.width*0.5)/s.focal, (p.y - s.height*0.5)/s.focal, 1};
}

double error(const Pose &pose, const Vec &X, const Vec &uv) {
    Vec p = pose.R*X + pose.t;
    return p.z() > 1e-8 ? (p.hnormalized()-uv.head<2>()).norm() : INFINITY;
}

// Closest points on the two unit rays, rejecting weak or reversed intersections.
bool intersect(Vec a, Vec b, Vec baseline, Vec &X) {
    double c = a.dot(b), det = 1-c*c;
    if (det < min_sine*min_sine) return false;
    double u = baseline.dot(a), v = baseline.dot(b);
    double x = (u-c*v)/det, y = (c*u-v)/det;
    if (x <= 0 || y <= 0) return false;
    X = (x*a + baseline + y*b)*0.5;
    return true;
}

// Fit on minimal samples, then polish the consensus. Stop at 99.9% confidence.
template<class Model, class Fit, class Residual>
Indices ransac(int n, int sample, double threshold, std::mt19937 &rng,
               Model &model, Fit fit, Residual residual) {
    if (n < sample) return {};
    Indices ids(n), best, current;
    std::iota(ids.begin(), ids.end(), 0);
    double best_cost = n;
    auto attempt = [&](const Indices &subset) {
        Model candidate;
        if (!fit(subset, candidate)) return false;
        current.clear();
        double cost = 0;
        for (int i = 0; i < n; ++i) {
            double r = residual(candidate,i)/threshold;
            if (r < 1) current.push_back(i);
            cost += std::min(1., r*r);
        }
        if (cost >= best_cost || int(current.size()) < sample) return false;
        best_cost = cost;
        best.swap(current);
        model = candidate;
        return true;
    };
    int limit = 1200;
    for (int i = 0; i < limit; ++i) {
        for (int j = 0; j < sample; ++j)
            std::swap(ids[j], ids[std::uniform_int_distribution<int>(j,n-1)(rng)]);
        if (!attempt(Indices(ids.begin(),ids.begin()+sample))) continue;
        for (int j = 0; j < 3 && attempt(best); ++j) {}
        double p = std::pow(double(best.size())/n, sample);
        limit = std::clamp(std::ceil(std::log(0.001)/std::log1p(-p)), 32., 1200.);
    }
    return best;
}

struct Correspondence { Vec a,b; };
using Matches = std::vector<Correspondence>;

// Hartley normalization keeps small image regions well conditioned.
Mat normalize(const Matches &m, const Indices &ids, bool second) {
    Vec mean = Vec::Zero();
    for (int i : ids) mean += second ? m[i].b : m[i].a;
    mean /= ids.size();
    double sum = 0;
    for (int i : ids) sum += ((second ? m[i].b : m[i].a)-mean).squaredNorm();
    double scale = std::sqrt(2*ids.size()/std::max(sum,1e-12));
    Mat T = Mat::Identity();
    T(0,0) = T(1,1) = scale;
    T.topRightCorner<2,1>() = -scale*mean.head<2>();
    return T;
}

bool eight_point(const Matches &m, const Indices &ids, Mat &E) {
    Mat A = normalize(m,ids,false), B = normalize(m,ids,true);
    MatrixXd D(ids.size(),9);
    int row = 0;
    for (int i : ids) {
        Vec a = A*m[i].a, b = B*m[i].b;
        for (int j = 0; j < 3; ++j) D.row(row).segment<3>(3*j) = b[j]*a.transpose();
        ++row;
    }
    JacobiSVD<MatrixXd> fit(D,ComputeFullV);
    if (fit.singularValues()[7] < 1e-8) return false;
    Mat F = Map<const Mat>(fit.matrixV().col(8).data()).transpose();
    JacobiSVD<Mat> svd(F,ComputeFullU|ComputeFullV);
    Vec d = svd.singularValues();
    d.z() = 0;
    // Delay the equal singular value constraint until pose recovery: on noisy
    // minimal samples it can move epipolar lines many pixels off the data.
    E = B.transpose()*svd.matrixU()*d.asDiagonal()*svd.matrixV().transpose()*A;
    return E.allFinite();
}

struct Seed {
    int a = -1, b = -1;
    Pose pose;
    double score = 0;
};

void verify(const Scene &s, Pair &pair, Seed &seed, std::mt19937 &rng) {
    Matches m;
    for (auto [i,j] : pair.matches)
        m.push_back({ray(s,{pair.a,i}),ray(s,{pair.b,j})});
    Mat E;
    auto ids = ransac(m.size(),8,1.75/s.focal,rng,E,
        [&](const Indices &idx, Mat &e) { return eight_point(m,idx,e); },
        [&](const Mat &e,int i) {
            Vec l = e*m[i].a, r = e.transpose()*m[i].b;
            return std::abs(l.dot(m[i].b))/std::sqrt(l.head<2>().squaredNorm()+r.head<2>().squaredNorm());
        });
    Track verified;
    if (ids.size() >= 12 && ids.size()*5 >= m.size()) {
        for (int i : ids) verified.push_back(pair.matches[i]);
        JacobiSVD<Mat> svd(E,ComputeFullU|ComputeFullV);
        Mat W;
        W << 0,-1,0, 1,0,0, 0,0,1;
        for (int k = 0; k < 2; ++k) {
            Mat R = svd.matrixU()*W*svd.matrixV().transpose();
            W.transposeInPlace();
            if (R.determinant() < 0) R = -R;
            for (int sign : {-1,1}) {
                Pose p{R,sign*svd.matrixU().col(2)};
                Vec C = p.center();
                std::vector<double> angles;
                for (int i : ids) {
                    Vec a = m[i].a.normalized(), b = R.transpose()*m[i].b.normalized(), X;
                    if (intersect(a,b,C,X) && error({},X,m[i].a)*s.focal < max_error &&
                        error(p,X,m[i].b)*s.focal < max_error)
                        angles.push_back(a.cross(b).norm());
                }
                if (angles.size() < 12 || angles.size()*2 < ids.size()) continue;
                auto mid = angles.begin()+angles.size()/2;
                std::nth_element(angles.begin(),mid,angles.end());
                double score = angles.size()*std::min(*mid,0.25);
                if (*mid > 2*min_sine && score > seed.score) seed = {pair.a,pair.b,p,score};
            }
        }
    }
    pair.matches.swap(verified);
}

// Merge strongest pairs first, never joining two features from the same view.
std::vector<Track> tracks(const Scene &s) {
    std::vector<const Pair*> edges;
    for (const auto &p : s.pairs) if (!p.matches.empty()) edges.push_back(&p);
    std::stable_sort(edges.begin(),edges.end(),[](auto a,auto b) {
        return a->matches.size() > b->matches.size();
    });
    std::vector<Indices> owner;
    for (const auto &f : s.frames) owner.emplace_back(f.features.size(),-1);
    std::vector<Track> result;
    auto find = [&](int j,int k) {
        int &id = owner[j][k];
        if (id < 0) {
            id = result.size();
            result.push_back({{j,k}});
        }
        return id;
    };
    for (auto p : edges) for (auto [i,j] : p->matches) {
        int a = find(p->a,i), b = find(p->b,j);
        if (a == b) continue;
        if (result[a].size() < result[b].size()) std::swap(a,b);
        bool conflict = false;
        for (auto x : result[b]) for (auto y : result[a]) conflict |= x[0] == y[0];
        if (conflict) continue;
        for (auto o : result[b]) {
            owner[o[0]][o[1]] = a;
            result[a].push_back(o);
        }
        result[b].clear();
    }
    result.erase(std::remove_if(result.begin(),result.end(),[](const Track &t) {
        return t.size() < 2;
    }),result.end());
    return result;
}

Mat skew(Vec v) {
    Mat K;
    K << 0,-v.z(),v.y(), v.z(),0,-v.x(), -v.y(),v.x(),0;
    return K;
}

// Calibrated six-point DLT followed by pose-only Gauss-Newton.
bool pnp(const Matches &m, const Indices &ids, Pose &p) {
    MatrixXd D = MatrixXd::Zero(2*ids.size(),12);
    int row = 0;
    for (int i : ids) {
        auto [X,uv] = m[i];
        for (int k = 0; k < 2; ++k) {
            D.row(row).segment<4>(4*k) = X.homogeneous().transpose();
            D.row(row).tail<4>() = -uv[k]*X.homogeneous().transpose();
            ++row;
        }
    }
    JacobiSVD<MatrixXd> fit(D,ComputeFullV);
    if (fit.singularValues()[10] < 1e-9) return false;
    Matrix<double,3,4> P = Map<const Matrix<double,4,3>>(fit.matrixV().col(11).data()).transpose();
    if (P.leftCols<3>().determinant() < 0) P = -P;
    JacobiSVD<Mat> svd(P.leftCols<3>(),ComputeFullU|ComputeFullV);
    p.R = svd.matrixU()*svd.matrixV().transpose();
    p.t = P.col(3)/svd.singularValues().mean();
    for (int iter = 0; iter < 8; ++iter) {
        MatrixXd H = MatrixXd::Zero(6,6);
        VectorXd g = VectorXd::Zero(6);
        for (int i : ids) {
            Vec x = p.R*m[i].a+p.t;
            if (!(x.z() > 1e-8)) return false;
            Matrix<double,2,3> J;
            J << 1,0,-x.x()/x.z(),0,1,-x.y()/x.z();
            J /= x.z();
            Matrix<double,2,6> A;
            A << -J*skew(x), J;
            H.noalias() += A.transpose()*A;
            g.noalias() += A.transpose()*(m[i].b.head<2>()-x.hnormalized());
        }
        VectorXd step = H.ldlt().solve(g);
        if (!step.allFinite()) return false;
        Vec w = step.head<3>();
        Mat dR = AngleAxisd(w.norm(),w.normalized()).toRotationMatrix();
        p.R = dR*p.R;
        p.t = dR*p.t + step.tail<3>();
        if (step.norm() < 1e-8) break;
    }
    return true;
}

void triangulate(const Scene &s, const std::vector<Pose> &poses, const Track &track, Point &point) {
    Track active;
    std::vector<Vec> dirs;
    for (auto o : track) if (s.frames[o[0]].registered) {
        active.push_back(o);
        dirs.push_back(poses[o[0]].R.transpose()*ray(s,o).normalized());
    }
    if (active.size() < 2) return;
    // Test the newest observation against previous views; retain a better
    // existing consensus if the new feature is an outlier.
    int j = int(active.size())-1;
    Vec C = poses[active[j][0]].center();
    auto score = [&](const Vec &X) {
        Track good;
        double sum = 0;
        for (auto o : active) {
            double e = error(poses[o[0]],X,ray(s,o))*s.focal;
            if (e < max_error) { good.push_back(o); sum += e; }
        }
        if (good.size() < 2 || good.size() < point.track.size()) return;
        sum /= good.size();
        if (good.size() == point.track.size() && sum >= point.error) return;
        point = {{X.x(),X.y(),X.z()},sum,std::move(good)};
    };
    if (!point.track.empty()) score(Vec(point.xyz.data()));
    for (int i = 0; i < j && point.track.size() < active.size(); ++i) {
        Vec X;
        if (intersect(dirs[j],dirs[i],poses[active[i][0]].center()-C,X)) score(C+X);
    }
    if (point.track.size() < 2) return;
    Mat H = Mat::Zero();
    Vec g = Vec::Zero();
    for (auto o : point.track) {
        const Pose &p = poses[o[0]];
        Vec d = p.R.transpose()*ray(s,o).normalized();
        Mat A = Mat::Identity()-d*d.transpose();
        H += A;
        g += A*p.center();
    }
    score(H.ldlt().solve(g));
}
} // namespace

void reconstruct(Scene &s) {
    if (s.width <= 0 || s.height <= 0 || !(s.focal >= 0) || !std::isfinite(s.focal))
        throw std::runtime_error("SfM: invalid camera intrinsics");
    bool optimize = s.focal == 0;
    if (optimize) s.focal = 1.2*std::max(s.width,s.height);
    s.points.clear();
    for (auto &f : s.frames) f.registered = false;
    std::mt19937 rng(12345);
    Seed seed;
    for (auto &p : s.pairs) verify(s,p,seed,rng);
    if (seed.a < 0) throw std::runtime_error("SfM: no verified seed pair with sufficient parallax");
    auto all = tracks(s);
    std::vector<Point> points(all.size());
    std::vector<Pose> poses(s.frames.size());
    std::vector<std::vector<Obs>> by_frame(s.frames.size());
    for (int i = 0; i < int(all.size()); ++i)
        for (auto [j,k] : all[i]) by_frame[j].push_back({i,k});
    auto add = [&](int j, const Pose &p) {
        poses[j] = p;
        auto &f = s.frames[j];
        f.registered = true;
        Quaterniond q(p.R);
        f.q = {q.w(),q.x(),q.y(),q.z()};
        f.t = {p.t.x(),p.t.y(),p.t.z()};
        for (auto [i,k] : by_frame[j]) {
            auto &t = all[i];
            std::iter_swap(std::find(t.begin(),t.end(),Obs{j,k}),t.end()-1);
            triangulate(s,poses,t,points[i]);
        }
    };
    add(seed.a,{});
    add(seed.b,seed.pose);
    while (true) {
        std::vector<std::pair<int,int>> candidates;
        for (int j = 0; j < int(s.frames.size()); ++j) if (!s.frames[j].registered) {
            int count = 0;
            for (auto obs : by_frame[j]) count += !points[obs[0]].track.empty();
            if (count >= 8) candidates.emplace_back(count,j);
        }
        std::sort(candidates.rbegin(),candidates.rend());
        bool progress = false;
        for (auto [count,j] : candidates) {
            Matches m;
            for (auto [i,k] : by_frame[j]) if (!points[i].track.empty())
                m.push_back({Vec(points[i].xyz.data()),ray(s,{j,k})});
            Pose pose;
            auto ids = ransac(count,6,max_error/s.focal,rng,pose,
                [&](const Indices &idx,Pose &p) { return pnp(m,idx,p); },
                [&](const Pose &p,int i) { return error(p,m[i].a,m[i].b); });
            if (ids.size() < 8 || ids.size()*4 < m.size()) continue;
            add(j,pose);
            progress = true;
            break;
        }
        if (!progress) break;
    }
    for (auto &p : points) if (!p.track.empty()) s.points.push_back(std::move(p));
    if (s.points.size() < 8) throw std::runtime_error("SfM: insufficient triangulated tracks");
    refine(s,seed.a,seed.b,optimize);
    for (int i = 0; i < int(s.frames.size()); ++i) {
        const auto &f = s.frames[i];
        poses[i] = {Quaterniond(f.q[0],f.q[1],f.q[2],f.q[3]).toRotationMatrix(),Vec(f.t.data())};
    }
    for (auto &p : s.points) {
        double sum = 0;
        p.track.erase(std::remove_if(p.track.begin(),p.track.end(),[&](Obs o) {
            double e = error(poses[o[0]],Vec(p.xyz.data()),ray(s,o))*s.focal;
            if (!(e < max_error)) return true;
            sum += e;
            return false;
        }),p.track.end());
        if (!p.track.empty()) p.error = sum/p.track.size();
    }
    s.points.erase(std::remove_if(s.points.begin(),s.points.end(),[](const Point &p) {
        return p.track.size() < 2;
    }),s.points.end());
    if (s.points.size() < 8) throw std::runtime_error("SfM: too few points after refinement");
}
} // namespace instantgs::sfm
