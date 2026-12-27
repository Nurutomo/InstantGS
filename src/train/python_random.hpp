#ifndef INSTANTGS_TRAIN_PYTHON_RANDOM_HPP
#define INSTANTGS_TRAIN_PYTHON_RANDOM_HPP

#include <cstdint>
#include <utility>
#include <vector>

namespace instantgs {

// CPython-compatible integer-seeded MT19937 subset used by random.shuffle.
class PythonRandom {
public:
    explicit PythonRandom(std::uint64_t seed);
    std::size_t randbelow(std::size_t upper);
    template <class T> void shuffle(std::vector<T> &rows) {
        for (std::size_t i = rows.size(); i > 1; --i)
            std::swap(rows[i - 1], rows[randbelow(i)]);
    }

private:
    std::uint32_t next();
    std::uint32_t state_[624]{};
    std::size_t index_ = 624;
};

} // namespace instantgs
#endif
