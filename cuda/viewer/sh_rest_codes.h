#pragma once

#include "model.h"
#include "common/formats.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace igs {

template <typename Fill>
std::vector<signed char> sh_rest_records(size_t P, const Fill& fill) {
    std::vector<signed char> records(kShRestRows * wholeExponentBlocks(P), 0);
    for (size_t first = 0; first < P; first += kExponentBlockGaussians) {
        signed char* const codes = &records[kShRestRows * first];
        for (int j = 0; j < kShRestCoefficients; ++j)
            for (int k = 0; k < kShChannels; ++k) {
                const int byte = kShChannels * j + k, word = byte / 4;
                codes[kShRestValues * kExponentBlockGaussians + 4 * j + k]
                    = fill(k * kShRestCoefficients + j, first, std::min<size_t>(kExponentBlockGaussians, P - first),
                           codes + 4 * word * kExponentBlockGaussians + byte % 4, word < kShRestWords ? 4 : 1);
            }
    }
    return records;
}

inline auto pack_sh_rest(const signed char* f_rest, const signed char* exponents, size_t P) {
    return sh_rest_records(P, [=](int column, size_t first, size_t count, signed char* codes, int stride) {
        for (size_t i = 0; i < count; ++i) codes[stride * i] = f_rest[(first + i) * kShRestValues + column];
        return exponents[first / kExponentBlockGaussians * kShRestValues + column];
    });
}

inline auto quantize_sh_rest(const float* f_rest, size_t P) {
    return sh_rest_records(P, [=](int column, size_t first, size_t count, signed char* codes, int stride) {
        const float* const values = f_rest + first * kShRestValues + column;
        float amax = 0.0f;
        for (size_t i = 0; i < count; ++i) amax = std::max(amax, std::fabs(values[i * kShRestValues]));
        uint32_t bits;
        std::memcpy(&bits, &amax, sizeof(bits));
        const int exponent = shRestExponent(bits);
        for (size_t i = 0; i < count; ++i)
            codes[stride * i] = (signed char)std::nearbyint(std::ldexp(values[i * kShRestValues], -exponent));
        return (signed char)exponent;
    });
}

inline auto sh_rest_records(const PlyGaussians& g) {
    const size_t P = (size_t)g.count;
    return g.f_rest.empty() ? pack_sh_rest(g.f_rest_codes.data(), g.f_rest_exponents.data(), P)
                            : quantize_sh_rest(g.f_rest.data(), P);
}

}  // namespace igs
