#include "python_random.hpp"

namespace instantgs {
namespace {
constexpr std::uint32_t kMatrix = 0x9908b0dfu;
constexpr std::uint32_t kUpper = 0x80000000u;
constexpr std::uint32_t kLower = 0x7fffffffu;
}

PythonRandom::PythonRandom(std::uint64_t seed) {
    const std::uint32_t key[] = {std::uint32_t(seed), std::uint32_t(seed >> 32)};
    state_[0] = 19650218u;
    for (std::size_t i = 1; i < 624; ++i)
        state_[i] = 1812433253u * (state_[i - 1] ^ (state_[i - 1] >> 30)) +
                    static_cast<std::uint32_t>(i);
    std::size_t i = 1;
    for (std::size_t k = 624; k > 0; --k) {
        const unsigned j = key[1] ? (k & 1u) : 0;
        state_[i] = (state_[i] ^ ((state_[i - 1] ^ (state_[i - 1] >> 30)) * 1664525u)) + key[j] + j;
        ++i;
        if (i >= 624) { state_[0] = state_[623]; i = 1; }
    }
    for (std::size_t k = 623; k > 0; --k) {
        state_[i] = (state_[i] ^ ((state_[i - 1] ^ (state_[i - 1] >> 30)) * 1566083941u)) -
                    static_cast<std::uint32_t>(i);
        ++i;
        if (i >= 624) { state_[0] = state_[623]; i = 1; }
    }
    state_[0] = 0x80000000u;
}

std::uint32_t PythonRandom::next() {
    if (index_ >= 624) {
        std::size_t k = 0;
        for (; k < 624 - 397; ++k) {
            const std::uint32_t y = (state_[k] & kUpper) | (state_[k + 1] & kLower);
            state_[k] = state_[k + 397] ^ (y >> 1) ^ ((y & 1u) ? kMatrix : 0u);
        }
        for (; k < 623; ++k) {
            const std::uint32_t y = (state_[k] & kUpper) | (state_[k + 1] & kLower);
            state_[k] = state_[k + (397 - 624)] ^ (y >> 1) ^ ((y & 1u) ? kMatrix : 0u);
        }
        const std::uint32_t y = (state_[623] & kUpper) | (state_[0] & kLower);
        state_[623] = state_[396] ^ (y >> 1) ^ ((y & 1u) ? kMatrix : 0u);
        index_ = 0;
    }
    std::uint32_t y = state_[index_++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return y;
}

std::size_t PythonRandom::randbelow(std::size_t upper) {
    if (!upper) return 0;
    unsigned bits = 0;
    for (auto n = upper; n; n >>= 1) ++bits;
    std::uint64_t value;
    do {
        value = next();
        if (bits <= 32) value >>= 32 - bits;
        else value |= std::uint64_t(next() >> (64 - bits)) << 32;
    } while (value >= upper);
    return static_cast<std::size_t>(value);
}

} // namespace instantgs
