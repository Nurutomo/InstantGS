#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace radix_sort {

constexpr int kRadixBits = 8;
constexpr size_t kScratchAlignment = 256;

constexpr size_t alignUp(size_t x, size_t a) { return (x + a - 1) / a * a; }
constexpr int passes(int begin_bit, int end_bit) { return (end_bit - begin_bit + kRadixBits - 1) / kRadixBits; }

size_t tempBytes(unsigned int cap, int num_passes);
void sortKeys(void* d_temp, const uint64_t* d_keys_in, uint64_t* d_keys_out, uint64_t* d_keys_spare,
	unsigned int cap, const unsigned int* d_count, int begin_bit, int end_bit, cudaStream_t stream);
void loadSortKeysKernels();

}
