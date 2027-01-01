#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include "training/storage/tensors.h"

namespace instantgs {

inline int64_t storageCapacity(int64_t rows, int64_t need, int64_t largest = INT64_MAX)
{
  const int64_t capacity = std::max(std::min(static_cast<int64_t>(std::ceil(1.5 * rows)), largest), need);
  return (capacity + 127) / 128 * 128;
}

// The order of a growth, which replaces one tensor after the other: old ones take the least memory beside a new one.
// `bytes` gives -1 for a tensor that is not there.
template <class Bytes>
std::vector<STORAGE::StorageTensor> growthOrder(const Bytes& bytes)
{
  std::vector<STORAGE::StorageTensor> order;
  for (int slot = 0; slot < STORAGE::kStorageTensorCount; ++slot)
    if (bytes(static_cast<STORAGE::StorageTensor>(slot)) >= 0)
      order.push_back(static_cast<STORAGE::StorageTensor>(slot));
  std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return bytes(a) > bytes(b); });
  return order;
}

}
