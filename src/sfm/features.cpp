#include "sfm.hpp"
#include "image.hpp"
#include "vulkan_forward.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <chrono>
#include <iostream>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace instantgs::sfm {
namespace {
namespace fs = std::filesystem;
using Words = std::vector<uint32_t>;
using Push = std::array<uint32_t, 3>;
constexpr uint32_t max_features = 1536;

struct Kernel : VulkanComputePipeline {
    Kernel(VulkanContext &context, const char *name) {
        std::string error;
        if (!initialize(context, name, sizeof(Push), error)) throw std::runtime_error(error);
    }
    Words run(Words &input, size_t size, Push push, uint32_t groups, uint32_t rows = 1) {
        Words output(size);
        std::string error;
        if (!dispatch_words(*this, input, output, push.data(), groups, error, rows))
            throw std::runtime_error(error);
        return output;
    }
};

struct Extractor {
    Kernel scale, extrema, orientation, descriptor;

    void extract(const rgb_image &original, Frame &frame) {
        rgb_image resized;
        const double factor = std::max(original.width, original.height) / 1600.0;
        if (factor > 1) {
            std::string error;
            if (!resize_rgb8(original, std::max(1, int(std::round(original.width/factor))),
                             std::max(1, int(std::round(original.height/factor))), resized, error))
                throw std::runtime_error(error);
        }
        const auto &image = factor > 1 ? resized : original;
        const uint32_t w = image.width, h = image.height, n = w*h;
        const uint32_t groups = (n+127)/128;
        Words gray(n);
        for (uint32_t i = 0; i < n; ++i) {
            const auto *rgb = image.rgb.data()+3*i;
            float value = 0.299f*rgb[0] + 0.587f*rgb[1] + 0.114f*rgb[2];
            std::memcpy(&gray[i], &value, sizeof value);
        }
        auto horizontal = scale.run(gray, 6*n, {w,h,0}, groups, 6);
        auto planes = scale.run(horizontal, 6*n, {w,h,1}, groups, 6);
        auto scores = extrema.run(planes, 3*n, {w,h,0}, groups, 3);
        // Positive float bit patterns sort like unsigned integers. Tie-break by pixel.
        Words keys;
        for (uint32_t i = 0; i < scores.size(); ++i)
            if (scores[i]) keys.push_back(i+n);
        if (keys.empty()) return;
        const uint32_t count = std::min<size_t>(keys.size(), max_features);
        std::partial_sort(keys.begin(), keys.begin()+count, keys.end(), [&](uint32_t a, uint32_t b) {
            return scores[a-n] == scores[b-n] ? a < b : scores[a-n] > scores[b-n];
        });
        // Both passes read Gaussian planes followed by key offsets and then orientations.
        planes.insert(planes.end(), keys.begin(), keys.begin()+count);
        auto angles = orientation.run(planes, count, {w,h,count}, (count+63)/64);
        planes.insert(planes.end(), angles.begin(), angles.end());
        auto bins = descriptor.run(planes, 32*count, {w,h,count}, count);
        frame.features.resize(count);
        for (uint32_t i = 0; i < count; ++i) {
            auto &f = frame.features[i];
            f.x = (keys[i]%w + 0.5)*original.width/w;
            f.y = ((keys[i]%n)/w + 0.5)*original.height/h;
            const size_t pixel = size_t(f.y)*original.width + size_t(f.x);
            std::copy_n(original.rgb.data()+3*pixel, 3, f.color.begin());
            std::memcpy(f.descriptor.data(), &bins[32*i], 128);
        }
    }
};

void match_frames(Kernel &matcher, Scene &scene, int a, int b) {
    const auto &left = scene.frames[a].features, &right = scene.frames[b].features;
    const uint32_t na = left.size(), nb = right.size();
    if (na < 2 || nb < 2) return;
    Words descriptors(32*(na+nb));
    for (uint32_t i = 0; i < na+nb; ++i) {
        const auto &feature = i < na ? left[i] : right[i-na];
        std::memcpy(&descriptors[32*i], feature.descriptor.data(), 128);
    }
    auto nearest = matcher.run(descriptors, na+nb, {na,nb,0}, (na+63)/64 + (nb+63)/64);
    Pair pair{a,b,{}};
    for (uint32_t i = 0; i < na; ++i) {
        uint32_t j = nearest[i];
        if (j < nb && nearest[na+j] == i) pair.matches.push_back({int(i),int(j)});
    }
    if (!pair.matches.empty()) scene.pairs.push_back(std::move(pair));
}
} // namespace

void extract_and_match(VulkanContext &context, const fs::path &images, Scene &scene) {
    std::vector<fs::path> paths;
    for (const auto &entry : fs::recursive_directory_iterator(images)) {
        if (!entry.is_regular_file()) continue;
        auto ext = entry.path().extension().string();
        for (char &c : ext) c = char(std::tolower(static_cast<unsigned char>(c)));
        if (ext == ".png" || ext == ".jpg" || ext == ".jpeg") paths.push_back(entry.path());
    }
    if (paths.size() < 2) throw std::runtime_error("SfM requires at least two JPEG or PNG images");
    std::sort(paths.begin(), paths.end());
    Scene result;
    result.focal = scene.focal;
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    Extractor extractor{{context,"scale_space.comp.spv"}, {context,"extrema.comp.spv"},
                        {context,"orientation.comp.spv"}, {context,"descriptor.comp.spv"}};
    for (const auto &path : paths) {
        rgb_image image;
        std::string error;
        if (!load_image_rgb8(path.string(), image, error)) throw std::runtime_error(path.string()+": "+error);
        if (!result.frames.empty() && (image.width != result.width || image.height != result.height))
            throw std::runtime_error("SfM requires equal image dimensions: "+path.string());
        result.width = image.width;
        result.height = image.height;
        auto &frame = result.frames.emplace_back();
        frame.name = path.lexically_relative(images).generic_string();
        extractor.extract(image, frame);
    }
    const auto extracted = Clock::now();
    Kernel matcher(context, "match.comp.spv");
    const int count = int(result.frames.size());
    const int window = count <= 30 ? count : 8;
    for (int a = 0; a < count; ++a)
        for (int b = a+1; b < count && b <= a+window; ++b)
            match_frames(matcher, result, a, b);
    const auto matched = Clock::now();
    using Ms = std::chrono::duration<double, std::milli>;
    std::cout << "[SFM] images=" << count << " extractionMs=" << Ms(extracted-start).count()
              << " matchingMs=" << Ms(matched-extracted).count() << std::endl;
    scene = std::move(result);
}
} // namespace instantgs::sfm
