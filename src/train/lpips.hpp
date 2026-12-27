#pragma once

#include <array>
#include <string>
#include <vector>

namespace instantgs {

class Lpips {
public:
    // IGLPIPS1 (8 ASCII bytes), then little-endian float32, no padding:
    // VGG16 features convs in order (OIHW weights then O bias for each),
    // followed by lin0..4 channel weights (64,128,256,512,512). No classifier.
    bool load(const std::string &path, std::string &error);
    // Unit RGB, planar CHW, both dimensions >= 16.
    bool distance(const std::vector<float> &x, const std::vector<float> &y,
                  int width, int height, double &score, std::string &error) const;

private:
    struct Conv {
        std::vector<float> weights, bias;
    };
    std::array<Conv, 13> layers_;
    std::array<std::vector<float>, 5> linear_;
    bool loaded_ = false;
};

} // namespace instantgs
