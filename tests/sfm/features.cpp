#include "sfm.hpp"
#include "image.hpp"
#include "vulkan_forward.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>

using namespace instantgs;
using namespace instantgs::sfm;
namespace fs = std::filesystem;

static int nearest(const Feature &query, const Frame &frame) {
    int best = 10000000, second = best, index = -1;
    for (size_t j = 0; j < frame.features.size(); ++j) {
        int distance = 0;
        for (int k = 0; k < 128; ++k) {
            int d = query.descriptor[k] - frame.features[j].descriptor[k];
            distance += d*d;
        }
        if (distance < best) {
            second = best;
            best = distance;
            index = int(j);
        } else second = std::min(second, distance);
    }
    return best*25 < second*16 ? index : -1;
}

// A vertical ramp has a single +Y peak, then only bin zero after rotation.
static void check_ramp(VulkanContext &context) {
    VulkanComputePipeline orientation, descriptor;
    std::string error;
    uint32_t push[] = {64,64,1};
    assert(orientation.initialize(context, "orientation.comp.spv", sizeof push, error));
    assert(descriptor.initialize(context, "descriptor.comp.spv", sizeof push, error));
    std::vector<uint32_t> data(6*4096), angle(1), bins(32);
    for (size_t i = 0; i < data.size(); ++i) {
        float value = float((i/64)%64);
        std::memcpy(&data[i], &value, 4);
    }
    data.push_back(4096 + 32*64 + 32);
    assert(dispatch_words(orientation, data, angle, push, 1, error));
    assert(angle[0] == 9);
    data.push_back(angle[0]);
    assert(dispatch_words(descriptor, data, bins, push, 1, error));
    for (int cell = 0; cell < 16; ++cell) {
        assert(bins[cell*2] == 128 && bins[cell*2+1] == 0);
    }
}

int main() {
    VulkanContext context;
    std::string error;
    if (!context.initialize(error)) { std::cerr << error; return 77; }
    check_ramp(context);
    // Two identical candidates across a tile boundary must fail the ratio test.
    VulkanComputePipeline matcher;
    uint32_t push[] = {2,65,0};
    assert(matcher.initialize(context, "match.comp.spv", sizeof push, error));
    std::vector<uint32_t> data(67*32, 0x10101010u), nearest_ids(67);
    data[32] = data[3*32] = 0xffffffffu;
    assert(dispatch_words(matcher, data, nearest_ids, push, 3, error));
    assert(nearest_ids[0] == UINT32_MAX && nearest_ids[1] == 1 && nearest_ids[3] == 1);
    assert(nearest_ids[66] == 0);
    const auto dir = fs::temp_directory_path() / ("igs_features_" + std::to_string(std::random_device{}()));
    assert(fs::create_directory(dir));
    constexpr int w = 160, h = 128;
    for (int shift : {7,0}) {
        std::vector<uint8_t> rgb(w*h*3, 80);
        std::mt19937 rng(72);
        for (int y = 10; y < 118; y += 4) for (int x = 10; x < 138; x += 4) {
            uint8_t gray = uint8_t(rng());
            for (int j = 0; j < 4; ++j)
                std::fill_n(rgb.begin()+3*((y+j)*w+x+shift), 12, gray);
        }
        assert(write_png((dir / (shift ? "b.PNG" : "a.png")).string(), rgb.data(), w, h, error));
    }
    Scene s;
    s.focal = 170;
    extract_and_match(context, dir, s);
    fs::remove_all(dir);
    assert(s.width == w && s.height == h && s.focal == 170);
    assert(s.frames.size() == 2 && s.frames[0].name == "a.png" && s.frames[1].name == "b.PNG");
    const auto &a = s.frames[0], &b = s.frames[1];
    assert(s.pairs.size() == 1 && s.pairs[0].a == 0 && s.pairs[0].b == 1);
    std::vector<std::array<int,2>> expected;
    int correct = 0;
    for (size_t i = 0; i < a.features.size(); ++i) {
        const auto &f = a.features[i];
        int j = nearest(f, b);
        if (j < 0 || nearest(b.features[j], a) != int(i)) continue;
        expected.push_back({int(i),j});
        const auto &g = b.features[j];
        correct += g.x == f.x + 7 && g.y == f.y && g.color == f.color;
    }
    assert(correct > 40 && expected == s.pairs[0].matches);
}
