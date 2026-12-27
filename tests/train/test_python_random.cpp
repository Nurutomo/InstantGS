#include "python_random.hpp"

#include <cassert>
#include <vector>

int main() {
    instantgs::PythonRandom wide((1ULL << 40) + 7);
    std::vector<int> wide_rows{0,1,2,3,4,5,6};
    wide.shuffle(wide_rows);
    assert((wide_rows == std::vector<int>{2,0,1,3,6,5,4}));
    instantgs::PythonRandom rng(0);
    std::vector<int> rows(10);
    for (int i = 0; i < 10; ++i) rows[i] = i;
    rng.shuffle(rows);
    assert((rows == std::vector<int>{7, 8, 1, 5, 3, 4, 2, 0, 9, 6}));
    rows.resize(7);
    for (int i = 0; i < 7; ++i) rows[i] = i;
    rng.shuffle(rows);
    assert((rows == std::vector<int>{6, 0, 3, 5, 1, 4, 2}));
}
