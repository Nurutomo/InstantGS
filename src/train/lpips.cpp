#include "lpips.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>

namespace instantgs {
namespace {
using Tensor = std::vector<float>;
constexpr int channels[] = {64, 128, 256, 512, 512};
constexpr int depth[] = {2, 2, 3, 3, 3};

void preprocess(Tensor &image, std::size_t pixels) {
    constexpr float shift[] = {-.030f, -.088f, -.188f};
    constexpr float scale[] = {.458f, .448f, .450f};
    for (int c = 0; c < 3; ++c) {
        for (std::size_t i = 0; i < pixels; ++i) {
            float &v = image[c * pixels + i];
            v = (v - shift[c]) / scale[c];
        }
    }
}

Tensor conv_relu(const Tensor &src, int w, int h, const Tensor &weights, const Tensor &bias) {
    const std::size_t pixels = std::size_t(w) * h;
    const std::size_t inputs = src.size() / pixels;
    Tensor dst(bias.size() * pixels);
    for (std::size_t o = 0; o < bias.size(); ++o) {
        float *plane = dst.data() + o * pixels;
        std::fill_n(plane, pixels, bias[o]);
        for (std::size_t c = 0; c < inputs; ++c) {
            const float *kernel = weights.data() + (o * inputs + c) * 9;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const float k = kernel[(dy + 1) * 3 + dx + 1];
                    if (k == 0) continue;
                    // Clip each shifted row to implement zero padding.
                    for (int y = std::max(0, -dy); y < h - std::max(0, dy); ++y) {
                        const float *in = src.data() + c * pixels + std::size_t(y + dy) * w;
                        float *out = plane + std::size_t(y) * w;
                        for (int x = std::max(0, -dx); x < w - std::max(0, dx); ++x)
                            out[x] += k * in[x + dx];
                    }
                }
            }
        }
        for (std::size_t i = 0; i < pixels; ++i) plane[i] = std::max(plane[i], 0.f);
    }
    return dst;
}

void pool(Tensor &src, int w, int h, int count) {
    std::size_t dest = 0;
    for (int c = 0; c < count; ++c) {
        for (int y = 0; y < h - 1; y += 2) {
            for (int x = 0; x < w - 1; x += 2) {
                const float *p = src.data() + (std::size_t(c) * h + y) * w + x;
                src[dest++] = std::max({p[0], p[1], p[w], p[std::size_t(w) + 1]});
            }
        }
    }
    src.resize(dest);
}

double tap(const Tensor &a, const Tensor &b, const Tensor &linear) {
    const std::size_t pixels = a.size() / linear.size();
    double sum = 0;
    for (std::size_t i = 0; i < pixels; ++i) {
        float aa = 0, bb = 0;
        for (std::size_t j = i; j < a.size(); j += pixels) {
            aa += a[j] * a[j];
            bb += b[j] * b[j];
        }
        aa = std::sqrt(aa) + 1e-10f;
        bb = std::sqrt(bb) + 1e-10f;
        for (std::size_t c = 0; c < linear.size(); ++c) {
            const std::size_t j = i + c * pixels;
            const float d = a[j] / aa - b[j] / bb;
            sum += linear[c] * (d * d);
        }
    }
    return sum / pixels;
}
} // namespace

bool Lpips::load(const std::string &path, std::string &error) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    loaded_ = false;
    const std::uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char *>(&one) != 1) {
        error = "LPIPS requires a little-endian host";
        return false;
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        error = "LPIPS weights must be a local regular file: " + path;
        return false;
    }
    std::ifstream input(path, std::ios::binary);
    char magic[8];
    error = "Invalid or unreadable IGLPIPS1 weights: " + path;
    if (!input.read(magic, 8) || std::string(magic, 8) != "IGLPIPS1") return false;
    // All sizes come from the architecture, never from the file.
    auto read = [&](Tensor &v, std::size_t size) {
        v.resize(size);
        return input.read(reinterpret_cast<char *>(v.data()), size * sizeof(float)) &&
               std::all_of(v.begin(), v.end(), [](float f) { return std::isfinite(f); });
    };
    int in = 3, layer = 0;
    for (std::size_t block = 0; block < linear_.size(); ++block) {
        const int out = channels[block];
        for (int n = 0; n < depth[block]; ++n) {
            auto &conv = layers_[layer++];
            if (!read(conv.weights, out * in * 9) || !read(conv.bias, out)) return false;
            in = out;
        }
    }
    for (std::size_t i = 0; i < linear_.size(); ++i)
        if (!read(linear_[i], channels[i])) return false;
    if (input.peek() != std::char_traits<char>::eof() || input.bad()) return false;
    loaded_ = true;
    error.clear();
    return true;
}

bool Lpips::distance(const Tensor &x, const Tensor &y, int width, int height,
                     double &score, std::string &error) const {
    if (!loaded_) {
        error = "LPIPS weights not loaded";
        return false;
    }
    if (width < 16 || height < 16 || std::size_t(width) > x.max_size() / 64 / height ||
        x.size() != std::size_t(width) * height * 3 || y.size() != x.size()) {
        error = "LPIPS requires two matching RGB images of at least 16x16";
        return false;
    }
    Tensor a = x, b = y;
    preprocess(a, x.size() / 3);
    preprocess(b, y.size() / 3);
    double total = 0;
    int layer = 0;
    for (std::size_t block = 0; block < linear_.size(); ++block) {
        for (int n = 0; n < depth[block]; ++n) {
            const auto &conv = layers_[layer++];
            a = conv_relu(a, width, height, conv.weights, conv.bias);
            b = conv_relu(b, width, height, conv.weights, conv.bias);
        }
        total += tap(a, b, linear_[block]);
        if (!std::isfinite(total)) {
            error = "Non-finite LPIPS result";
            return false;
        }
        if (block + 1 < linear_.size()) {
            pool(a, width, height, channels[block]);
            pool(b, width, height, channels[block]);
            width /= 2;
            height /= 2;
        }
    }
    score = total;
    error.clear();
    return true;
}
} // namespace instantgs
