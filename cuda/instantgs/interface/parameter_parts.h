#pragma once
#include <algorithm>
#include <cstdint>
#include <c10/util/FunctionRef.h>
#include "training/storage/tensors.h"

namespace instantgs {

// `words`: the rows of the part in each tensor of the parameters.
using ParameterPart = c10::function_ref<void(size_t first, size_t count, uint32_t* const* words)>;

constexpr size_t parameterBytes(size_t gaussians)
{
  size_t sum = 0;
  for (int slot = 0; slot < STORAGE::kParameterCount; ++slot)
    sum += STORAGE::tensorBytes(STORAGE::StorageTensor(slot), gaussians);
  return sum;
}

// A model moves between host and device in parts, each through one block of host memory.
struct ParameterPlan
{
  static constexpr size_t kPart = kExponentBlockGaussians * ((4 << 20) / parameterBytes(kExponentBlockGaussians));
  size_t gaussians;

  size_t parts() const { return (gaussians + kPart - 1) / kPart; }
  size_t largest() const { return parameterBytes(std::min(gaussians, kPart)); }

  void visit(size_t k, void* host, ParameterPart work) const
  {
    uint32_t* words[STORAGE::kParameterCount];
    const size_t first = k * kPart, count = std::min(kPart, gaussians - first);
    uint32_t* at = static_cast<uint32_t*>(host);
    for (int slot = 0; slot < STORAGE::kParameterCount; ++slot)
    {
      words[slot] = at;
      at += STORAGE::tensorBytes(STORAGE::StorageTensor(slot), count) / 4;
    }
    work(first, count, words);
  }
};

inline int8_t* shRestCode(uint32_t* sh_rest, size_t gaussian, int k)
{
  const size_t lane = gaussian % kExponentBlockGaussians;
  return reinterpret_cast<int8_t*>(sh_rest) + (gaussian - lane) * kShRestRows + kExponentBlockGaussians * (k & ~3)
      + (k / 4 < kShRestWords ? 4 : 1) * lane + k % 4;
}

inline int8_t* shRestExponents(uint32_t* sh_rest, size_t first, int c)
{
  return shRestCode(sh_rest, first, kShRestValues - 1) + kExponentBlockGaussians + 4 * c;
}
}
